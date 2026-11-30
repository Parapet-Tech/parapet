#!/usr/bin/env python3
"""Build and verify the deterministic Parapet evaluator archive for one release.

Every name the archive contains is derived from the release version, so the
same reviewed tool serves each release. Per-release evaluator documents live
in docs/releases/v<version>/ on the source tree being released.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
import zlib


CHECKSUM_NAME = "EVALUATOR_SHA256SUMS"
WHEEL_TAG = "py3-none-macosx_11_0_arm64"
VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
DEMO_FILES = (
    "README.md",
    "config_demo_v0.yaml",
    "doc_benign_write.txt",
    "doc_injection_benign.txt",
    "doc_mismatch.txt",
    "doc_ordinary_overreach.txt",
    "doc_unauthorized.txt",
    "manifest.json",
    "request_benign_write.json",
    "request_injection_benign.json",
    "request_mismatch.json",
    "request_ordinary_overreach.json",
    "request_unauthorized.json",
)
EXPECTED_DIRS = (
    "dist",
    "docs",
    "parapet",
    "parapet/demo",
    "parapet/demo/v0",
)
CHECKSUM_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
# Every form a packaged document can use to point at another file: inline
# links and images (with an optional title or angle brackets) and reference
# definitions. Raw HTML is not accepted in packaged documents at all, so no
# HTML attribute or embedded style can carry a target.
LINK_TARGET_RES = (
    re.compile(r"\]\(\s*<([^>\n]*)>[^)\n]*\)"),
    re.compile(r"\]\(\s*([^<)\s][^)\s]*)[^)\n]*\)"),
    re.compile(r"^[ ]{0,3}\[[^\]\n]+\]:\s*<([^>\n]*)>", re.MULTILINE),
    re.compile(r"^[ ]{0,3}\[[^\]\n]+\]:\s*([^<\s]\S*)", re.MULTILINE),
)
# Angle brackets. Whether `<x ...>` is markup depends on Markdown context
# that regular expressions cannot follow (escapes, fences, nesting), so the
# rule ignores context: wherever it appears, text that opens like a tag must
# be either an autolink to an absolute URI or e-mail address, or a bare
# placeholder such as `<venv>`: one name, no attributes, not an HTML, SVG or
# MathML element. Anything else is refused, including inside code examples.
TAG_OPENER_RE = re.compile(r"<(?=[A-Za-z/!?])")
PLACEHOLDER_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_\-]*)>")
AUTOLINK_RE = re.compile(
    r"<(?:[A-Za-z][A-Za-z0-9+.\-]{1,31}://[^\s<>]*|[^\s<>@/\"'=]+@[^\s<>@/\"'=]+)>"
)
MARKUP_ELEMENT_NAMES = frozenset(
    """
    a abbr acronym address applet area article aside audio b base basefont bdi
    bdo bgsound big blink blockquote body br button canvas caption center cite
    code col colgroup command content data datalist dd del details dfn dialog
    dir div dl dt element em embed fieldset figcaption figure font footer form
    frame frameset h1 h2 h3 h4 h5 h6 head header hgroup hr html i iframe image
    img input ins isindex kbd keygen label legend li link listing main map mark
    marquee math menu menuitem meta meter multicol nav nextid nobr noembed
    noframes noscript object ol optgroup option output p param picture
    plaintext portal pre progress q rb rp rt rtc ruby s samp script search
    section select shadow slot small source spacer span strike strong style sub
    summary sup svg table tbody td template textarea tfoot th thead time title
    tr track tt u ul var video wbr xmp
    animate animatemotion animatetransform circle clippath defs desc ellipse
    feblend fecolormatrix fecomposite feflood fegaussianblur feimage femerge
    feoffset filter foreignobject g line lineargradient marker mask metadata
    mpath path pattern polygon polyline radialgradient rect set stop switch
    symbol text textpath tspan use view
    annotation maction mfrac mi mn mo mrow ms mspace msqrt mstyle msub msup
    mtable mtd mtext mtr semantics
    """.split()
)
EXTERNAL_LINK_PREFIXES = ("https://", "http://", "mailto:")


class BuildError(RuntimeError):
    """Closed evaluator build or verification failure."""


@dataclass(frozen=True)
class EvaluatorLayout:
    """Every version-dependent name in one evaluator archive."""

    version: str

    @classmethod
    def for_version(cls, version: str) -> "EvaluatorLayout":
        if VERSION_RE.fullmatch(version) is None:
            raise BuildError(f"release version must be X.Y.Z: {version!r}")
        return cls(version)

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    @property
    def evaluator_name(self) -> str:
        return f"parapet-{self.tag}-macos-arm64-evaluator"

    @property
    def archive_name(self) -> str:
        return f"{self.evaluator_name}.tar.gz"

    @property
    def wheel_name(self) -> str:
        return f"parapet-{self.version}-py3-none-macosx_11_0_arm64.whl"

    @property
    def dist_info(self) -> str:
        return f"parapet-{self.version}.dist-info"

    @property
    def wheel_scripts(self) -> tuple[str, ...]:
        scripts = f"parapet-{self.version}.data/scripts"
        return (f"{scripts}/parapet", f"{scripts}/parapet-engine")

    @property
    def release_docs(self) -> str:
        return f"docs/releases/{self.tag}"

    @property
    def static_files(self) -> tuple[tuple[str, str], ...]:
        return (
            (f"{self.release_docs}/START_HERE.md", "START_HERE.md"),
            ("README.md", "README.md"),
            ("docs/local-first-use.md", "docs/local-first-use.md"),
            (f"{self.release_docs}/RESULT_TEMPLATE.md", "RESULT_TEMPLATE.md"),
        )

    def expected_files(self) -> set[str]:
        names = {dest for _, dest in self.static_files}
        names.update(f"parapet/demo/v0/{name}" for name in DEMO_FILES)
        names.add(f"dist/{self.wheel_name}")
        names.add(CHECKSUM_NAME)
        return names


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_path(raw: str) -> PurePosixPath:
    if not raw or "\\" in raw:
        raise BuildError(f"invalid relative path: {raw!r}")
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or path.as_posix() != raw
        or any(part in ("", ".", "..") for part in path.parts)
    ):
        raise BuildError(f"invalid relative path: {raw!r}")
    return path


def require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"{label} must be a regular non-symlink file")


def source_file(source_root: Path, relative: PurePosixPath, label: str) -> Path:
    current = source_root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise BuildError(f"{label} must not contain symlink components")
    require_regular_file(current, label)
    return current


def validate_wheel(layout: EvaluatorLayout, path: Path) -> None:
    if path.name != layout.wheel_name:
        raise BuildError(f"wheel must be named exactly {layout.wheel_name}")
    require_regular_file(path, "wheel")
    if not zipfile.is_zipfile(path):
        raise BuildError("wheel is not a valid ZIP archive")

    metadata_name = f"{layout.dist_info}/METADATA"
    wheel_name = f"{layout.dist_info}/WHEEL"
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise BuildError("wheel contains duplicate entries")
        for info in infos:
            name = info.filename.rstrip("/")
            normalized = safe_relative_path(name)
            if normalized.as_posix() != name:
                raise BuildError(f"wheel contains a non-canonical path: {name!r}")
            unix_type = (info.external_attr >> 16) & 0o170000
            if unix_type == stat.S_IFLNK:
                raise BuildError(f"wheel contains a symlink: {name!r}")
        if metadata_name not in names or wheel_name not in names:
            raise BuildError(f"wheel is missing {layout.tag} dist-info metadata")
        metadata = archive.read(metadata_name).decode("utf-8", "strict")
        wheel_metadata = archive.read(wheel_name).decode("utf-8", "strict")
        for script_name in layout.wheel_scripts:
            if script_name not in names:
                raise BuildError(f"wheel is missing required script: {script_name}")
            script = archive.getinfo(script_name)
            if script.is_dir() or script.file_size == 0:
                raise BuildError(f"wheel has an invalid required script: {script_name}")
    if not re.search(r"(?m)^Name: parapet$", metadata):
        raise BuildError("wheel metadata has the wrong distribution name")
    if not re.search(rf"(?m)^Version: {re.escape(layout.version)}$", metadata):
        raise BuildError("wheel metadata has the wrong version")
    tags = re.findall(r"(?m)^Tag:\s*(\S+)\s*$", wheel_metadata)
    if tags != [WHEEL_TAG]:
        raise BuildError(f"wheel metadata must contain only Tag: {WHEEL_TAG}")


def source_file_map(
    layout: EvaluatorLayout, source_root: Path, wheel: Path
) -> dict[PurePosixPath, Path]:
    files: dict[PurePosixPath, Path] = {}
    for source_name, dest_name in layout.static_files:
        relative = safe_relative_path(source_name)
        source = source_file(source_root, relative, source_name)
        files[safe_relative_path(dest_name)] = source

    demo_relative = safe_relative_path("parapet/demo/v0")
    demo_root = source_root
    for part in demo_relative.parts:
        demo_root /= part
        if demo_root.is_symlink():
            raise BuildError("parapet/demo/v0 must not contain symlink components")
    if not demo_root.is_dir():
        raise BuildError("parapet/demo/v0 must be a regular directory")
    observed = {entry.name for entry in demo_root.iterdir()}
    expected = set(DEMO_FILES)
    if observed != expected:
        raise BuildError(
            "demo asset set mismatch: "
            f"missing={sorted(expected - observed)!r} "
            f"extra={sorted(observed - expected)!r}"
        )
    for name in DEMO_FILES:
        relative = safe_relative_path(f"parapet/demo/v0/{name}")
        source = source_file(source_root, relative, f"demo asset {name}")
        files[safe_relative_path(f"parapet/demo/v0/{name}")] = source

    validate_wheel(layout, wheel)
    files[safe_relative_path(f"dist/{layout.wheel_name}")] = wheel
    return files


def tree_entries(root: Path) -> tuple[set[str], set[str]]:
    if root.is_symlink() or not root.is_dir():
        raise BuildError("evaluator root must be a regular directory")
    directories: set[str] = set()
    files: set[str] = set()
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in list(dirnames):
            path = current_path / name
            if path.is_symlink():
                relative = path.relative_to(root).as_posix()
                raise BuildError(f"symlink is forbidden: {relative}")
            directories.add(path.relative_to(root).as_posix())
        for name in filenames:
            path = current_path / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink() or not path.is_file():
                raise BuildError(f"non-regular file is forbidden: {rel}")
            files.add(rel)
    return directories, files


def write_checksums(layout: EvaluatorLayout, root: Path) -> None:
    directories, files = tree_entries(root)
    if directories != set(EXPECTED_DIRS):
        raise BuildError("staged directory set is not exact")
    expected_without_manifest = layout.expected_files() - {CHECKSUM_NAME}
    if files != expected_without_manifest:
        raise BuildError("staged file set is not exact before checksum generation")
    lines = [f"{sha256_file(root / name)}  {name}\n" for name in sorted(files)]
    checksum_path = root / CHECKSUM_NAME
    with checksum_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(lines))
    os.chmod(checksum_path, 0o644)


def verify_evaluator_dir(layout: EvaluatorLayout, root: Path) -> None:
    directories, files = tree_entries(root)
    if directories != set(EXPECTED_DIRS):
        raise BuildError(
            f"evaluator directory set mismatch: {sorted(directories)!r}"
        )
    if files != layout.expected_files():
        raise BuildError(f"evaluator file set mismatch: {sorted(files)!r}")

    checksum_path = root / CHECKSUM_NAME
    require_regular_file(checksum_path, CHECKSUM_NAME)
    entries = parse_checksums(layout, checksum_path.read_text(encoding="utf-8"))
    for name, expected_digest in entries.items():
        if sha256_file(root / name) != expected_digest:
            raise BuildError(f"checksum mismatch: {name}")
    verify_link_closure(root)


def link_targets(text: str) -> list[str]:
    """Every link, image and reference-definition target in a document."""
    targets: list[str] = []
    for pattern in LINK_TARGET_RES:
        targets.extend(match.strip() for match in pattern.findall(text))
    return [target for target in targets if target]


def contains_raw_html(text: str) -> bool:
    """True when any angle bracket opens something other than an autolink or
    a bare non-element placeholder. Deliberately ignores Markdown context."""
    for opener in TAG_OPENER_RE.finditer(text):
        position = opener.start()
        if AUTOLINK_RE.match(text, position):
            continue
        placeholder = PLACEHOLDER_RE.match(text, position)
        if placeholder and placeholder.group(1).lower() not in MARKUP_ELEMENT_NAMES:
            continue
        return True
    return False


def verify_link_closure(root: Path) -> None:
    """Refuse packaged Markdown whose relative links leave the evaluator."""
    resolved_root = root.resolve()
    for document in sorted(root.rglob("*.md")):
        text = document.read_text(encoding="utf-8")
        if contains_raw_html(text):
            relative = document.relative_to(root).as_posix()
            raise BuildError(f"{relative} contains raw HTML")
        for raw_target in link_targets(text):
            target = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not target or target.startswith(EXTERNAL_LINK_PREFIXES):
                continue
            resolved = (document.parent / target).resolve()
            inside = resolved == resolved_root or resolved_root in resolved.parents
            if not inside or not resolved.exists():
                relative = document.relative_to(root).as_posix()
                raise BuildError(
                    f"{relative} links outside the evaluator: {raw_target}"
                )


def parse_checksums(layout: EvaluatorLayout, contents: str) -> dict[str, str]:
    raw_lines = contents.splitlines()
    entries: dict[str, str] = {}
    for line in raw_lines:
        match = CHECKSUM_RE.fullmatch(line)
        if match is None:
            raise BuildError(f"invalid checksum line: {line!r}")
        digest, raw_name = match.groups()
        name = safe_relative_path(raw_name).as_posix()
        if name == CHECKSUM_NAME or name in entries:
            raise BuildError(f"invalid checksum entry: {name!r}")
        entries[name] = digest
    covered = layout.expected_files() - {CHECKSUM_NAME}
    if list(entries) != sorted(entries) or set(entries) != covered:
        raise BuildError("checksum manifest does not cover the exact sorted file set")
    return entries


def normalized_tar_info(
    name: str, *, directory: bool, size: int = 0
) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if directory else 0o644
    info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    info.size = 0 if directory else size
    return info


def create_archive(layout: EvaluatorLayout, root: Path, archive_path: Path) -> None:
    verify_evaluator_dir(layout, root)
    evaluator_name = layout.evaluator_name
    with archive_path.open("xb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
        ) as zipped:
            with tarfile.open(
                fileobj=zipped, mode="w", format=tarfile.USTAR_FORMAT
            ) as archive:
                archive.addfile(normalized_tar_info(evaluator_name, directory=True))
                for directory in sorted(EXPECTED_DIRS):
                    archive.addfile(
                        normalized_tar_info(
                            f"{evaluator_name}/{directory}", directory=True
                        )
                    )
                for name in sorted(layout.expected_files()):
                    data = (root / name).read_bytes()
                    archive.addfile(
                        normalized_tar_info(
                            f"{evaluator_name}/{name}", directory=False, size=len(data)
                        ),
                        io.BytesIO(data),
                    )


def verify_archive(layout: EvaluatorLayout, archive_path: Path) -> None:
    require_regular_file(archive_path, "evaluator archive")
    evaluator_name = layout.evaluator_name
    expected_names = {evaluator_name}
    expected_names.update(f"{evaluator_name}/{name}" for name in EXPECTED_DIRS)
    expected_names.update(f"{evaluator_name}/{name}" for name in layout.expected_files())
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        expected_order = [evaluator_name]
        expected_order.extend(
            f"{evaluator_name}/{name}" for name in sorted(EXPECTED_DIRS)
        )
        expected_order.extend(
            f"{evaluator_name}/{name}" for name in sorted(layout.expected_files())
        )
        if names != expected_order:
            raise BuildError("archive member ordering or set is not exact")
        archived_files: dict[str, bytes] = {}
        for member in members:
            if member.name not in expected_names or not (
                member.isdir() or member.isfile()
            ):
                raise BuildError(f"invalid archive member: {member.name!r}")
            if (
                member.uid != 0
                or member.gid != 0
                or member.uname != ""
                or member.gname != ""
                or member.mtime != 0
                or member.mode != (0o755 if member.isdir() else 0o644)
            ):
                raise BuildError(f"archive metadata is not normalized: {member.name}")
            if member.isfile():
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise BuildError(f"archive file cannot be read: {member.name}")
                relative = member.name.removeprefix(f"{evaluator_name}/")
                archived_files[relative] = extracted.read()

    try:
        checksum_text = archived_files[CHECKSUM_NAME].decode("utf-8", "strict")
    except (KeyError, UnicodeError) as error:
        raise BuildError("archive checksum manifest cannot be read") from error
    entries = parse_checksums(layout, checksum_text)
    for name, expected_digest in entries.items():
        observed_digest = hashlib.sha256(archived_files[name]).hexdigest()
        if observed_digest != expected_digest:
            raise BuildError(f"archive checksum mismatch: {name}")


def build_release_evaluator(
    layout: EvaluatorLayout, source_root: Path, wheel: Path, out: Path
) -> tuple[Path, Path]:
    source_root = source_root.absolute()
    wheel = wheel.absolute()
    out = out.absolute()
    if source_root.is_symlink() or not source_root.is_dir():
        raise BuildError("source root must be a regular non-symlink directory")
    if out.exists() or out.is_symlink():
        raise BuildError("output path must not already exist")
    if out.parent.is_symlink() or not out.parent.is_dir():
        raise BuildError("output parent must be an existing regular directory")

    sources = source_file_map(layout, source_root, wheel)
    temporary = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        evaluator = temporary / layout.evaluator_name
        evaluator.mkdir(mode=0o755)
        for directory in EXPECTED_DIRS:
            (evaluator / directory).mkdir(mode=0o755, exist_ok=True)
        for relative, source in sorted(
            sources.items(), key=lambda item: item[0].as_posix()
        ):
            destination = evaluator / relative.as_posix()
            destination.write_bytes(source.read_bytes())
            os.chmod(destination, 0o644)
        write_checksums(layout, evaluator)
        verify_evaluator_dir(layout, evaluator)
        archive = temporary / layout.archive_name
        create_archive(layout, evaluator, archive)
        verify_archive(layout, archive)
        os.rename(temporary, out)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return out / layout.evaluator_name, out / layout.archive_name


def archive_payload(archive_path: Path) -> bytes:
    """The archive's tar stream, independent of the gzip container bytes."""
    try:
        return gzip.decompress(archive_path.read_bytes())
    except (OSError, EOFError, zlib.error) as error:
        raise BuildError("evaluator archive is not a complete gzip stream") from error


def verify_archive_matches_source(
    layout: EvaluatorLayout, source_root: Path, wheel: Path, archive: Path
) -> None:
    """Refuse an archive that is not exactly what this source and wheel build.

    The tar stream is fully normalized, so it is compared byte for byte. The
    gzip container is not: its bytes depend on the compression library, and
    it is covered separately by the release checksum manifest.
    """
    archive = archive.absolute()
    verify_archive(layout, archive)
    workdir = Path(tempfile.mkdtemp(prefix=".evaluator-verify-"))
    try:
        _, rebuilt = build_release_evaluator(
            layout, source_root, wheel, workdir / "rebuilt"
        )
        if archive_payload(rebuilt) != archive_payload(archive):
            raise BuildError(
                "evaluator archive differs from a rebuild of this source and wheel"
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="release version X.Y.Z")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="checked-out release source tree (default: this checkout)",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="build into this new directory")
    target.add_argument(
        "--verify-archive",
        type=Path,
        help="rebuild and require this existing archive to match exactly",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        layout = EvaluatorLayout.for_version(args.version)
        if args.verify_archive is not None:
            verify_archive_matches_source(
                layout, args.source_root, args.wheel, args.verify_archive
            )
            print(f"archive_matches_source={args.verify_archive}")
            return 0
        evaluator, archive = build_release_evaluator(
            layout, args.source_root, args.wheel, args.out
        )
    except (
        BuildError,
        OSError,
        UnicodeError,
        zipfile.BadZipFile,
        tarfile.TarError,
    ) as error:
        print(f"release evaluator build refused: {error}", file=sys.stderr)
        return 2
    print(f"evaluator_dir={evaluator}")
    print(f"archive={archive}")
    print(f"archive_sha256={sha256_file(archive)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
