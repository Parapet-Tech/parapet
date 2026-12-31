#!/usr/bin/env python3
"""Compute the reviewed inputs for one release workflow dispatch.

Prints every input the workflow binds, then the exact dispatch command,
rendered through `scripts/publisher_gh.sh` so it can only run as the verified
publisher account. It never dispatches, pushes, tags, or edits anything: each hash is
recomputed with the same definition the workflow verifies, so a reviewer can
compare the printed values before the dispatch is made by hand.

    release_dispatch_inputs.py pretag --tag v1.2.3
    release_dispatch_inputs.py pypi --tag v1.2.3 --build-run-id N --wheels-dir DIR
    release_dispatch_inputs.py npm --tag v1.2.3
    release_dispatch_inputs.py github-release --tag v1.2.3 --assets-dir DIR

The authorization phrase is printed for the operator to type. It is never
placed in the command for them.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib
from typing import Protocol, Sequence


DEFAULT_REPOSITORY = "Parapet-Tech/parapet"
CONTROL_BRANCH = "main"
AUTHORIZATION_VARIABLE = "PARAPET_RELEASE_AUTHORIZATION"
TAG_RE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA1_RE = re.compile(r"[0-9a-f]{40}")
MANIFEST_LINE_RE = re.compile(r"([0-9a-f]{64})  ([^/]+)")
# The five wheel classes the workflows accept; manylinux aliases in any order.
WHEEL_CLASSES = {
    frozenset({"manylinux_2_17_x86_64", "manylinux2014_x86_64"}): "linux-x86_64",
    frozenset({"manylinux_2_17_aarch64", "manylinux2014_aarch64"}): "linux-aarch64",
    frozenset({"macosx_11_0_arm64"}): "macos-arm64",
    frozenset({"macosx_10_12_x86_64"}): "macos-x86_64",
    frozenset({"win_amd64"}): "windows-amd64",
}
# The GitHub release publisher pins these exact filenames.
RELEASE_WHEEL_PLATFORMS = (
    "manylinux2014_x86_64.manylinux_2_17_x86_64",
    "manylinux2014_aarch64.manylinux_2_17_aarch64",
    "macosx_11_0_arm64",
    "macosx_10_12_x86_64",
    "win_amd64",
)


class DispatchInputError(RuntimeError):
    """A binding could not be computed or does not hold. Nothing was changed."""


class CommandRunner(Protocol):
    """Execution boundary: the live runner and deterministic test doubles."""

    def run(self, args: Sequence[str], stdin: bytes | None = None) -> bytes: ...


class SubprocessRunner:
    def run(self, args: Sequence[str], stdin: bytes | None = None) -> bytes:
        result = subprocess.run(args, input=stdin, capture_output=True, check=False)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip()
            raise DispatchInputError(f"{' '.join(args[:3])} failed: {detail}")
        return result.stdout


@dataclass(frozen=True)
class WorkflowSpec:
    filename: str
    authorization_prefix: str

    @property
    def path(self) -> str:
        return f".github/workflows/{self.filename}"


WORKFLOWS = {
    "pretag": WorkflowSpec("py-sdk-wheels.yml", "BUILD PRETAG"),
    "pypi": WorkflowSpec("py-sdk-publish.yml", "PUBLISH PYPI"),
    "npm": WorkflowSpec("ts-sdk-publish.yml", "PUBLISH NPM"),
    "github-release": WorkflowSpec(
        "github-release-publish.yml", "PUBLISH GITHUB RELEASE"
    ),
}


@dataclass(frozen=True)
class ReleaseNames:
    """Every name derived from one release tag."""

    tag: str

    @classmethod
    def for_tag(cls, tag: str) -> "ReleaseNames":
        if TAG_RE.fullmatch(tag) is None:
            raise DispatchInputError(f"release tag must be vX.Y.Z: {tag!r}")
        return cls(tag)

    @property
    def version(self) -> str:
        return self.tag[1:]

    @property
    def branch(self) -> str:
        return f"release/{self.tag}"

    @property
    def manifest(self) -> str:
        return f"parapet-{self.tag}-RELEASE_SHA256SUMS"

    @property
    def release_wheels(self) -> frozenset[str]:
        return frozenset(
            f"parapet-{self.version}-py3-none-{platform}.whl"
            for platform in RELEASE_WHEEL_PLATFORMS
        )

    @property
    def release_payloads(self) -> frozenset[str]:
        return self.release_wheels | {
            f"parapet-{self.tag}-macos-arm64-evaluator.tar.gz",
            f"parapet-{self.tag}-release-evidence.tar.gz",
        }

    def authorization(self, workflow: WorkflowSpec) -> str:
        return f"{workflow.authorization_prefix} {self.tag}"


class SourceReader(Protocol):
    """Read-only view of the local repository."""

    def object_type(self, ref: str) -> str: ...
    def resolve(self, ref: str) -> str: ...
    def archive_sha256(self, commit: str) -> str: ...
    def blob(self, commit: str, path: str) -> bytes: ...


class GitSource:
    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner

    def _text(self, *args: str) -> str:
        return self._runner.run(["git", *args]).decode().strip()

    def object_type(self, ref: str) -> str:
        return self._text("cat-file", "-t", ref)

    def resolve(self, ref: str) -> str:
        value = self._text("rev-parse", "--verify", ref)
        if SHA1_RE.fullmatch(value) is None:
            raise DispatchInputError(f"{ref} did not resolve to an object ID")
        return value

    def archive_sha256(self, commit: str) -> str:
        # Same bytes the workflows hash: git archive --format=tar <commit>.
        return sha256(
            self._runner.run(["git", "archive", "--format=tar", commit])
        ).hexdigest()

    def blob(self, commit: str, path: str) -> bytes:
        return self._runner.run(["git", "cat-file", "blob", f"{commit}:{path}"])


class RemoteReader(Protocol):
    """Read-only view of the hosted repository."""

    def ref_object(self, ref: str) -> str: ...
    def workflow_id(self, filename: str) -> str: ...
    def release_text_sha256(self, tag: str) -> str: ...


class GhRemote:
    def __init__(self, runner: CommandRunner, repository: str) -> None:
        self._runner = runner
        self._repository = repository

    def _api(self, endpoint: str, query: str) -> str:
        return (
            self._runner.run(
                ["gh", "api", f"repos/{self._repository}/{endpoint}", "--jq", query]
            )
            .decode()
            .strip()
        )

    def ref_object(self, ref: str) -> str:
        value = self._api(f"git/ref/{ref}", ".object.sha")
        if SHA1_RE.fullmatch(value) is None:
            raise DispatchInputError(f"remote {ref} did not resolve")
        return value

    def workflow_id(self, filename: str) -> str:
        value = self._api(f"actions/workflows/{filename}", ".id")
        if not value.isdigit():
            raise DispatchInputError(f"workflow {filename} has no numeric ID")
        return value

    def release_text_sha256(self, tag: str) -> str:
        # Same projection the publisher hashes: jq -S -c '{name,body}' | sha256sum.
        release = self._runner.run(
            ["gh", "release", "view", tag, "--repo", self._repository,
             "--json", "name,body"]
        )
        return sha256(
            self._runner.run(["jq", "-S", "-c", "{name,body}"], stdin=release)
        ).hexdigest()


def regular_files(directory: Path, label: str) -> dict[str, Path]:
    if directory.is_symlink() or not directory.is_dir():
        raise DispatchInputError(f"{label} must be a regular directory")
    entries = list(directory.iterdir())
    if any(entry.is_symlink() or not entry.is_file() for entry in entries):
        raise DispatchInputError(f"{label} contains a non-regular entry")
    return {entry.name: entry for entry in entries}


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def wheel_set_digest(lines: Sequence[str]) -> str:
    """SHA-256 of the sorted `<sha256>  <name>` lines, newline terminated."""
    return sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()


def wheel_set_sha256(wheels_dir: Path, names: ReleaseNames) -> str:
    """Wheel-set hash over a directory holding exactly the five built wheels."""
    files = regular_files(wheels_dir, "wheel directory")
    observed: set[str] = set()
    for name in files:
        stem, dot, suffix = name.rpartition(".")
        parts = stem.split("-")
        if dot != "." or suffix != "whl" or len(parts) != 5 or tuple(parts[:4]) != (
            "parapet", names.version, "py3", "none"
        ):
            raise DispatchInputError(f"unexpected wheel identity: {name}")
        platform_tags = parts[4].split(".")
        kind = WHEEL_CLASSES.get(frozenset(platform_tags))
        if kind is None or kind in observed or len(platform_tags) != len(
            set(platform_tags)
        ):
            raise DispatchInputError(f"unexpected or duplicate platform: {name}")
        observed.add(kind)
    if observed != set(WHEEL_CLASSES.values()):
        raise DispatchInputError("wheel directory is not the exact five-wheel set")
    return wheel_set_digest(
        [f"{file_sha256(path)}  {name}" for name, path in files.items()]
    )


def release_asset_hashes(assets_dir: Path, names: ReleaseNames) -> tuple[str, str]:
    """Return (manifest SHA-256, wheel-set SHA-256) for a staged draft's assets."""
    files = regular_files(assets_dir, "asset directory")
    if set(files) != names.release_payloads | {names.manifest}:
        raise DispatchInputError("release asset set mismatch")
    entries: dict[str, str] = {}
    for line in files[names.manifest].read_text().splitlines():
        match = MANIFEST_LINE_RE.fullmatch(line)
        if match is None:
            raise DispatchInputError(f"invalid checksum line: {line!r}")
        digest, name = match.groups()
        if name == names.manifest or name in entries:
            raise DispatchInputError(f"invalid checksum entry: {name!r}")
        entries[name] = digest
    if set(entries) != names.release_payloads:
        raise DispatchInputError("manifest does not cover the exact asset set")
    for name, digest in entries.items():
        if file_sha256(files[name]) != digest:
            raise DispatchInputError(f"checksum mismatch: {name}")
    wheel_lines = [
        f"{entries[name]}  {name}" for name in names.release_wheels
    ]
    return file_sha256(files[names.manifest]), wheel_set_digest(wheel_lines)


def require_source_version(
    source: SourceReader, commit: str, names: ReleaseNames
) -> None:
    project = tomllib.loads(source.blob(commit, "parapet-py/pyproject.toml").decode())
    observed = project.get("project", {}).get("version")
    if observed != names.version:
        raise DispatchInputError(
            f"source version {observed!r} at {commit} is not {names.version!r}"
        )


def candidate_inputs(
    source: SourceReader, remote: RemoteReader, names: ReleaseNames
) -> dict[str, str]:
    """The release branch head, before any tag exists."""
    commit = remote.ref_object(f"heads/{names.branch}")
    if source.resolve(f"{commit}^{{commit}}") != commit:
        raise DispatchInputError(f"fetch {names.branch}: {commit} is not local")
    require_source_version(source, commit, names)
    return {
        "commit": commit,
        "tree": source.resolve(f"{commit}^{{tree}}"),
        "archive_sha256": source.archive_sha256(commit),
    }


def tagged_inputs(
    source: SourceReader, remote: RemoteReader, names: ReleaseNames
) -> dict[str, str]:
    """The annotated tag, bound to the remote tag and the release branch head."""
    tag_ref = f"refs/tags/{names.tag}"
    if source.object_type(tag_ref) != "tag":
        raise DispatchInputError(f"{names.tag} is not an annotated tag")
    if remote.ref_object(f"tags/{names.tag}") != source.resolve(tag_ref):
        raise DispatchInputError(f"local {names.tag} differs from the remote tag")
    commit = source.resolve(f"{tag_ref}^{{}}")
    if remote.ref_object(f"heads/{names.branch}") != commit:
        raise DispatchInputError(f"{names.branch} head is not the tagged commit")
    require_source_version(source, commit, names)
    return {
        "commit": commit,
        "tree": source.resolve(f"{commit}^{{tree}}"),
        "archive_sha256": source.archive_sha256(commit),
    }


def control_inputs(
    source: SourceReader, remote: RemoteReader, workflow: WorkflowSpec
) -> dict[str, str]:
    """The control commit: the remote default branch head and its workflow bytes."""
    commit = remote.ref_object(f"heads/{CONTROL_BRANCH}")
    if source.resolve(f"{commit}^{{commit}}") != commit:
        raise DispatchInputError(f"fetch {CONTROL_BRANCH}: {commit} is not local")
    return {
        "control_commit": commit,
        "control_tree": source.resolve(f"{commit}^{{tree}}"),
        "workflow_id": remote.workflow_id(workflow.filename),
        "workflow_sha256": sha256(source.blob(commit, workflow.path)).hexdigest(),
    }


def require_release_is_control(
    remote: RemoteReader, commit: str, names: ReleaseNames
) -> None:
    """The released commit must be the protected control branch head itself.

    The workflows refuse anything else. Checking here keeps an unreviewed
    release branch or tag from ever being turned into a dispatch command.
    """
    if remote.ref_object(f"heads/{CONTROL_BRANCH}") != commit:
        raise DispatchInputError(
            f"{names.branch} is not the {CONTROL_BRANCH} head; a release is cut "
            f"from {CONTROL_BRANCH} and {CONTROL_BRANCH} stays frozen until it is published"
        )


def pretag_inputs(
    source: SourceReader, remote: RemoteReader, names: ReleaseNames
) -> dict[str, str]:
    candidate = candidate_inputs(source, remote, names)
    require_release_is_control(remote, candidate["commit"], names)
    return {
        "tag": names.tag,
        "candidate_commit": candidate["commit"],
        "candidate_tree": candidate["tree"],
        "candidate_archive_sha256": candidate["archive_sha256"],
    }


def pypi_inputs(
    source: SourceReader,
    remote: RemoteReader,
    names: ReleaseNames,
    build_run_id: str,
    wheels_dir: Path,
) -> dict[str, str]:
    if not build_run_id.isdigit():
        raise DispatchInputError("build run ID must be numeric")
    tagged = tagged_inputs(source, remote, names)
    require_release_is_control(remote, tagged["commit"], names)
    return {
        "tag": names.tag,
        "build_run_id": build_run_id,
        "expected_commit": tagged["commit"],
        "expected_tree": tagged["tree"],
        "expected_archive_sha256": tagged["archive_sha256"],
        "wheel_set_sha256": wheel_set_sha256(wheels_dir, names),
        **control_inputs(source, remote, WORKFLOWS["pypi"]),
    }


def require_npm_source_version(
    source: SourceReader, commit: str, names: ReleaseNames
) -> None:
    try:
        pkg = json.loads(source.blob(commit, "parapet-ts/package.json").decode())
        lock = json.loads(source.blob(commit, "parapet-ts/package-lock.json").decode())
    except (json.JSONDecodeError, UnicodeError) as error:
        raise DispatchInputError(f"invalid parapet-ts manifest at {commit}: {error}")
    if pkg.get("name") != "@parapet-tech/parapet" or pkg.get("version") != names.version:
        raise DispatchInputError(
            f"parapet-ts/package.json identity at {commit} is not @parapet-tech/parapet@{names.version}"
        )
    root_lock = lock.get("packages", {}).get("", {})
    if lock.get("version") != names.version or root_lock.get("version") != names.version:
        raise DispatchInputError(
            f"parapet-ts/package-lock.json version at {commit} is not {names.version!r}"
        )


def npm_inputs(
    source: SourceReader, remote: RemoteReader, names: ReleaseNames
) -> dict[str, str]:
    tagged = tagged_inputs(source, remote, names)
    require_release_is_control(remote, tagged["commit"], names)
    require_npm_source_version(source, tagged["commit"], names)
    return {
        "tag": names.tag,
        "expected_commit": tagged["commit"],
        "expected_tree": tagged["tree"],
        "expected_archive_sha256": tagged["archive_sha256"],
        **control_inputs(source, remote, WORKFLOWS["npm"]),
    }


def github_release_inputs(
    source: SourceReader, remote: RemoteReader, names: ReleaseNames, assets_dir: Path
) -> dict[str, str]:
    tagged = tagged_inputs(source, remote, names)
    require_release_is_control(remote, tagged["commit"], names)
    manifest_sha256, wheel_set = release_asset_hashes(assets_dir, names)
    return {
        "tag": names.tag,
        "expected_commit": tagged["commit"],
        "expected_tree": tagged["tree"],
        "expected_archive_sha256": tagged["archive_sha256"],
        "wheel_set_sha256": wheel_set,
        "release_manifest_sha256": manifest_sha256,
        **control_inputs(source, remote, WORKFLOWS["github-release"]),
        "release_text_sha256": remote.release_text_sha256(names.tag),
    }


PUBLISHER_CLI = "scripts/publisher_gh.sh"


def render_command(
    repository: str, workflow: WorkflowSpec, inputs: dict[str, str]
) -> str:
    """The exact dispatch, with the authorization left for the operator to type."""
    # Rendered through the publisher launcher, never a bare CLI call: the
    # dispatch must be made by the verified publisher token.
    args = [PUBLISHER_CLI, "workflow", "run", workflow.filename, "--repo", repository,
            "--ref", CONTROL_BRANCH]
    for name, value in inputs.items():
        args.extend(["-f", f"{name}={value}"])
    return f'{shlex.join(args)} -f "authorization=${AUTHORIZATION_VARIABLE}"'


def render_report(
    repository: str, workflow: WorkflowSpec, names: ReleaseNames, inputs: dict[str, str]
) -> str:
    lines = [f"{name}={value}" for name, value in inputs.items()]
    lines += [
        "",
        "# Not dispatched. Compare every value above with the review record.",
        "# Dispatch from the publisher identity only, after typing the phrase:",
        f"#   {AUTHORIZATION_VARIABLE}='{names.authorization(workflow)}'",
        render_command(repository, workflow, inputs),
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workflow", choices=sorted(WORKFLOWS))
    parser.add_argument("--tag", required=True, help="release tag vX.Y.Z")
    parser.add_argument("--repo", default=DEFAULT_REPOSITORY)
    parser.add_argument("--build-run-id", help="pypi: the tag wheel run ID")
    parser.add_argument("--wheels-dir", type=Path, help="pypi: that run's five wheels")
    parser.add_argument(
        "--assets-dir", type=Path, help="github-release: the draft's downloaded assets"
    )
    return parser.parse_args(argv)


def compute(
    args: argparse.Namespace, source: SourceReader, remote: RemoteReader
) -> str:
    names = ReleaseNames.for_tag(args.tag)
    workflow = WORKFLOWS[args.workflow]
    if args.workflow == "pretag":
        inputs = pretag_inputs(source, remote, names)
    elif args.workflow == "pypi":
        if args.build_run_id is None or args.wheels_dir is None:
            raise DispatchInputError("pypi needs --build-run-id and --wheels-dir")
        inputs = pypi_inputs(
            source, remote, names, args.build_run_id, args.wheels_dir
        )
    elif args.workflow == "npm":
        inputs = npm_inputs(source, remote, names)
    else:
        if args.assets_dir is None:
            raise DispatchInputError("github-release needs --assets-dir")
        inputs = github_release_inputs(source, remote, names, args.assets_dir)
    return render_report(args.repo, workflow, names, inputs)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    runner = SubprocessRunner()
    try:
        report = compute(args, GitSource(runner), GhRemote(runner, args.repo))
    except (DispatchInputError, OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        print(f"release dispatch inputs refused: {error}", file=sys.stderr)
        return 2
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
