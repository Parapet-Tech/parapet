from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/build_release_evaluator.py"
SPEC = importlib.util.spec_from_file_location("build_release_evaluator", SCRIPT)
assert SPEC and SPEC.loader
builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)

# Synthetic identity: no test depends on a version that was actually released.
VERSION = "9.8.7"
LAYOUT = builder.EvaluatorLayout.for_version(VERSION)
MACOS_TAG = "py3-none-macosx_11_0_arm64"


class EvaluatorLayoutTests(unittest.TestCase):
    def test_every_name_follows_the_version(self) -> None:
        self.assertEqual(LAYOUT.tag, "v9.8.7")
        self.assertEqual(LAYOUT.evaluator_name, "parapet-v9.8.7-macos-arm64-evaluator")
        self.assertEqual(
            LAYOUT.archive_name, "parapet-v9.8.7-macos-arm64-evaluator.tar.gz"
        )
        self.assertEqual(
            LAYOUT.wheel_name, "parapet-9.8.7-py3-none-macosx_11_0_arm64.whl"
        )
        self.assertEqual(
            LAYOUT.wheel_scripts,
            (
                "parapet-9.8.7.data/scripts/parapet",
                "parapet-9.8.7.data/scripts/parapet-engine",
            ),
        )
        self.assertIn(
            ("docs/releases/v9.8.7/START_HERE.md", "START_HERE.md"),
            LAYOUT.static_files,
        )
        other = builder.EvaluatorLayout.for_version("9.8.8")
        self.assertTrue(
            LAYOUT.expected_files().isdisjoint(
                {f"dist/{other.wheel_name}"}
            )
        )

    def test_malformed_versions_are_refused(self) -> None:
        for version in (
            "",
            "v9.8.7",
            "9.8",
            "9.8.7.1",
            "09.8.7",
            "9.8.7-rc1",
            "9.8.7.dev0",
            "9.8.7\n",
            "../9.8.7",
            "9.8.x",
        ):
            with self.subTest(version=version):
                with self.assertRaisesRegex(builder.BuildError, "must be X.Y.Z"):
                    builder.EvaluatorLayout.for_version(version)

    def test_pinned_demo_set_matches_the_repository(self) -> None:
        observed = {entry.name for entry in (ROOT / "parapet/demo/v0").iterdir()}
        self.assertEqual(observed, set(builder.DEMO_FILES))


class ReleaseAssetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self._write_source_fixture()
        self.wheel = self.base / LAYOUT.wheel_name
        self._write_wheel(self.wheel)

    def _write_source_fixture(self) -> None:
        documents = {
            f"{LAYOUT.release_docs}/START_HERE.md": (
                "# Start\n\nSee the [demo](parapet/demo/v0/README.md) and the "
                "[result template](RESULT_TEMPLATE.md).\n"
            ),
            f"{LAYOUT.release_docs}/RESULT_TEMPLATE.md": "# Result\n",
            "README.md": (
                "# Fixture\n\n[guide](docs/local-first-use.md) "
                "[site](https://example.com/) [top](#fixture)\n"
            ),
            "docs/local-first-use.md": "# Guide\n\n[back](../README.md)\n",
        }
        for name, text in documents.items():
            destination = self.source / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text)
        demo = self.source / "parapet/demo/v0"
        demo.mkdir(parents=True)
        for name in builder.DEMO_FILES:
            (demo / name).write_text(f"fixture {name}\n")

    def _write_wheel(
        self,
        path: Path,
        *,
        distribution: str = "parapet",
        version: str = VERSION,
        tag: str = MACOS_TAG,
        extra_tags: tuple[str, ...] = (),
        include_scripts: bool = True,
    ) -> None:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("parapet/__init__.py", "")
            archive.writestr(
                f"{LAYOUT.dist_info}/METADATA",
                f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n",
            )
            archive.writestr(
                f"{LAYOUT.dist_info}/WHEEL",
                "Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
                + "".join(f"Tag: {item}\n" for item in (tag, *extra_tags)),
            )
            if include_scripts:
                for script_name in LAYOUT.wheel_scripts:
                    archive.writestr(script_name, b"fixture-binary\n")

    def _build(self, name: str = "out") -> tuple[Path, Path]:
        return builder.build_release_evaluator(
            LAYOUT, self.source, self.wheel, self.base / name
        )

    def test_positive_layout_checksum_archive_and_repeat_determinism(self) -> None:
        evaluator_a, archive_a = self._build("out-a")
        evaluator_b, archive_b = self._build("out-b")
        builder.verify_evaluator_dir(LAYOUT, evaluator_a)
        builder.verify_evaluator_dir(LAYOUT, evaluator_b)
        builder.verify_archive(LAYOUT, archive_a)
        builder.verify_archive(LAYOUT, archive_b)
        self.assertEqual(archive_a.name, LAYOUT.archive_name)
        self.assertEqual(archive_a.read_bytes(), archive_b.read_bytes())

        directories, files = builder.tree_entries(evaluator_a)
        self.assertEqual(directories, set(builder.EXPECTED_DIRS))
        self.assertEqual(files, LAYOUT.expected_files())
        checksum_lines = (
            (evaluator_a / builder.CHECKSUM_NAME).read_text().splitlines()
        )
        checksum_names = [line.split("  ", 1)[1] for line in checksum_lines]
        self.assertEqual(checksum_names, sorted(checksum_names))
        self.assertNotIn(builder.CHECKSUM_NAME, checksum_names)
        shasum = shutil.which("shasum")
        if shasum is not None:
            completed = subprocess.run(
                [shasum, "-a", "256", "-c", builder.CHECKSUM_NAME],
                cwd=evaluator_a,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

        with tarfile.open(archive_a, "r:gz") as archive:
            members = archive.getmembers()
        self.assertTrue(
            all(member.uid == member.gid == member.mtime == 0 for member in members)
        )
        self.assertTrue(
            all(not member.issym() and not member.islnk() for member in members)
        )
        self.assertTrue(
            all(
                member.name.split("/", 1)[0] == LAYOUT.evaluator_name
                for member in members
            )
        )

    def test_archive_of_one_version_fails_another_versions_verification(self) -> None:
        _, archive = self._build()
        other = builder.EvaluatorLayout.for_version("9.8.8")
        with self.assertRaisesRegex(builder.BuildError, "ordering or set"):
            builder.verify_archive(other, archive)

    def _run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            cwd=self.base,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_cli_builds_the_named_version_from_a_source_tree(self) -> None:
        output = self.base / "cli-out"
        completed = self._run_cli(
            "--version", VERSION,
            "--source-root", str(self.source),
            "--wheel", str(self.wheel),
            "--out", str(output),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn(f"archive={output / LAYOUT.archive_name}", completed.stdout)
        builder.verify_evaluator_dir(LAYOUT, output / LAYOUT.evaluator_name)

    def test_cli_refuses_a_version_the_inputs_do_not_carry(self) -> None:
        for version in ("9.8.8", "v9.8.7", "9.8"):
            with self.subTest(version=version):
                output = self.base / f"cli-refused-{version}"
                completed = self._run_cli(
                    "--version", version,
                    "--source-root", str(self.source),
                    "--wheel", str(self.wheel),
                    "--out", str(output),
                )
                self.assertEqual(completed.returncode, 2, completed.stdout)
                self.assertIn("release evaluator build refused", completed.stderr)
                self.assertFalse(output.exists())

    def test_missing_referenced_path_fails_closed(self) -> None:
        (self.source / "README.md").unlink()
        with self.assertRaisesRegex(builder.BuildError, "regular non-symlink"):
            self._build()
        self.assertFalse((self.base / "out").exists())

    def test_missing_release_documents_fail_closed(self) -> None:
        shutil.rmtree(self.source / LAYOUT.release_docs)
        with self.assertRaisesRegex(builder.BuildError, "regular non-symlink"):
            self._build()

    def test_extra_demo_path_fails_closed(self) -> None:
        (self.source / "parapet/demo/v0/extra.txt").write_text("extra")
        with self.assertRaisesRegex(builder.BuildError, "demo asset set mismatch"):
            self._build()

    def test_wrong_wheel_filename_and_internal_tag_fail_closed(self) -> None:
        wrong_name = self.base / f"parapet-{VERSION}-py3-none-win_amd64.whl"
        self._write_wheel(wrong_name)
        with self.assertRaisesRegex(builder.BuildError, "named exactly"):
            builder.build_release_evaluator(
                LAYOUT, self.source, wrong_name, self.base / "bad-name"
            )

        self.wheel.unlink()
        self._write_wheel(self.wheel, tag="py3-none-macosx_10_9_x86_64")
        with self.assertRaisesRegex(builder.BuildError, "must contain only Tag"):
            self._build("bad-tag")

        self.wheel.unlink()
        self._write_wheel(self.wheel, version="9.8.6")
        with self.assertRaisesRegex(builder.BuildError, "wrong version"):
            self._build("bad-version")

        # A dot in the version must not act as a wildcard.
        self.wheel.unlink()
        self._write_wheel(self.wheel, version="9x8x7")
        with self.assertRaisesRegex(builder.BuildError, "wrong version"):
            self._build("bad-version-wildcard")

    def test_extra_wheel_tag_and_missing_scripts_fail_closed(self) -> None:
        self.wheel.unlink()
        self._write_wheel(self.wheel, extra_tags=("py3-none-win_amd64",))
        with self.assertRaisesRegex(builder.BuildError, "must contain only Tag"):
            self._build("extra-tag")

        self.wheel.unlink()
        self._write_wheel(self.wheel, include_scripts=False)
        with self.assertRaisesRegex(builder.BuildError, "missing required script"):
            self._build("missing-scripts")

    def test_changed_byte_and_stale_checksum_fail_closed(self) -> None:
        evaluator, _ = self._build()
        readme = evaluator / "README.md"
        readme.write_bytes(readme.read_bytes() + b"changed\n")
        with self.assertRaisesRegex(builder.BuildError, "checksum mismatch: README.md"):
            builder.verify_evaluator_dir(LAYOUT, evaluator)

    def test_link_targets_cover_every_document_link_form(self) -> None:
        text = (
            "[a](one.md) ![b](two.png) [c](three.md \"title\") [d](<./four five.md>)\n"
            "[e][ref] [f][other]\n\n[ref]: six.md\n  [other]: <./seven eight.md> 'title'\n"
        )
        self.assertEqual(
            sorted(builder.link_targets(text)),
            sorted(["one.md", "two.png", "three.md", "./four five.md", "six.md",
                    "./seven eight.md"]),
        )

    def test_tag_like_text_is_refused_wherever_it_appears(self) -> None:
        refused = (
            '<a href="x.md">x</a>',
            "<img src=x.png>",
            '<meta http-equiv="refresh" content="0; url=../outside.md">',
            '<p style="background-image:url(../outside.png)">x</p>',
            '<object data="../outside.bin"></object>',
            "<!-- comment -->",
            "</div>",
            "<?php x ?>",
            # Bare element names carry no attributes but are still markup.
            "<script>", "<style>", "<base>", "<SVG>", "<a>",
            # Context cannot excuse it: escaped backticks are not a code span,
            # and a link destination needs a link.
            '\\`<meta http-equiv="refresh" content="0; url=../outside.md">\\`',
            '](<meta http-equiv="refresh" content="0; url=../outside.md">)',
            "`<b>inline code</b>`",
            "```\n<b>fenced code</b>\n```\n",
            "[angle](<docs/a b.md>)",
            "<placeholder with spaces>",
            # Any tag name is markup to a renderer, standard or not.
            "<x-foo>", "<fencedframe>", "<unreviewed>", "generic `Vec<T>`",
            # Reviewed names are exact: no other case, no attributes, no slash.
            "<VENV>", "<Venv>", "<venv/>", "</venv>", "<venv class=x>", "<venv >",
            "<name attr=1>",
            "<javascript:alert(1)>",
        )
        for text in refused:
            with self.subTest(refused=text):
                self.assertTrue(builder.contains_raw_html(text))
        accepted = (
            "plain [link](docs/a.md) and ![image](a.png)",
            "<https://example.com/x> and <person@example.com>",
            "a < b and 1 <2 and x <= y",
            "python3 -m venv <venv> && <venv>/bin/python -m pip install <path-to-parapet-wheel>",
            "effective_raw: <score>\nthreshold: <threshold>\nrun_id: <run-id> <model_id>",
            "next: send one request, then parapet restore --state-dir <state-dir>",
        )
        for text in accepted:
            with self.subTest(accepted=text):
                self.assertFalse(builder.contains_raw_html(text))

    def test_reviewed_placeholders_are_inert_names_the_repository_uses(self) -> None:
        html = {
            "a", "b", "p", "i", "s", "u", "q", "base", "body", "data", "form",
            "head", "html", "img", "link", "main", "map", "meta", "nav", "object",
            "path", "script", "select", "slot", "source", "style", "svg", "math",
            "template", "text", "time", "title", "track", "use", "var", "view",
            "set", "line", "image", "embed", "frame", "iframe", "input", "label",
        }
        for name in builder.REVIEWED_PLACEHOLDERS:
            with self.subTest(name=name):
                self.assertNotIn(name.lower(), html)
                self.assertRegex(name, r"\A[A-Za-z][A-Za-z0-9_\-]*\Z")
        # Every placeholder the shipped documents use is on the list, and the
        # shipped documents contain nothing else that opens like a tag.
        root = Path(__file__).resolve().parents[2]
        documents = [
            root / "README.md",
            root / "docs" / "local-first-use.md",
            *sorted((root / "parapet" / "demo" / "v0").glob("*.md")),
            *sorted((root / "docs" / "releases").glob("*/START_HERE.md")),
            *sorted((root / "docs" / "releases").glob("*/RESULT_TEMPLATE.md")),
        ]
        self.assertGreaterEqual(len(documents), 4)
        for document in documents:
            with self.subTest(document=document.name):
                self.assertFalse(builder.contains_raw_html(document.read_text()))

    def test_archive_matching_its_source_and_wheel_verifies(self) -> None:
        _, archive = self._build()
        builder.verify_archive_matches_source(LAYOUT, self.source, self.wheel, archive)
        # The gzip container may differ between compression libraries; the
        # normalized tar stream is what must match.
        recompressed = self.base / "recompressed" / archive.name
        recompressed.parent.mkdir()
        recompressed.write_bytes(
            gzip.compress(gzip.decompress(archive.read_bytes()), compresslevel=1, mtime=0)
        )
        self.assertNotEqual(recompressed.read_bytes(), archive.read_bytes())
        builder.verify_archive_matches_source(
            LAYOUT, self.source, self.wheel, recompressed
        )

    def test_archive_from_other_source_or_wheel_bytes_is_refused(self) -> None:
        _, archive = self._build()
        # Unreviewed documentation: same names, different bytes.
        guide = self.source / "docs/local-first-use.md"
        original = guide.read_text()
        guide.write_text(original + "\nunreviewed line\n")
        with self.assertRaisesRegex(builder.BuildError, "differs from a rebuild"):
            builder.verify_archive_matches_source(
                LAYOUT, self.source, self.wheel, archive
            )
        guide.write_text(original)
        # A different wheel with the same filename and metadata.
        other = self.base / "other" / LAYOUT.wheel_name
        other.parent.mkdir()
        self._write_wheel(other)
        with zipfile.ZipFile(other, "a") as extra:
            extra.writestr("parapet/unreviewed.py", "x = 1\n")
        with self.assertRaisesRegex(builder.BuildError, "differs from a rebuild"):
            builder.verify_archive_matches_source(LAYOUT, self.source, other, archive)
        builder.verify_archive_matches_source(LAYOUT, self.source, self.wheel, archive)

    def test_incomplete_archive_is_refused_by_verification(self) -> None:
        _, archive = self._build()
        broken = self.base / "broken" / archive.name
        broken.parent.mkdir()
        broken.write_bytes(archive.read_bytes()[:-20])
        with self.assertRaises((builder.BuildError, tarfile.TarError, EOFError, OSError)):
            builder.verify_archive_matches_source(
                LAYOUT, self.source, self.wheel, broken
            )

    def test_cli_verify_mode_accepts_a_match_and_refuses_a_mismatch(self) -> None:
        _, archive = self._build()
        arguments = ["--version", VERSION, "--source-root", str(self.source),
                     "--wheel", str(self.wheel), "--verify-archive", str(archive)]
        self.assertEqual(builder.main(arguments), 0)
        (self.source / "README.md").write_text("# Fixture changed\n")
        self.assertEqual(builder.main(arguments), 2)

    def test_packaged_link_leaving_the_evaluator_fails_closed(self) -> None:
        cases = {
            "missing": "[gone](docs/not-packaged.md)",
            "outside": "[up](../outside.md)",
            "absolute": "[abs](/etc/hosts)",
            "reference": "[up][r]\n\n[r]: ../outside.md",
            "image": "![up](../outside.md)",
            "titled": '[up](../outside.md "title")',
            "angle": "[up](<../outside.md>)",
            "angle reference": "[up][r]\n\n[r]: <../outside.md>",
        }
        (self.base / "outside.md").write_text("outside\n")
        for label, link in cases.items():
            with self.subTest(case=label):
                readme = self.source / "README.md"
                original = readme.read_text()
                readme.write_text(original + f"\n{link}\n")
                try:
                    with self.assertRaisesRegex(
                        builder.BuildError, "links outside the evaluator"
                    ):
                        self._build(f"bad-link-{label}")
                    self.assertFalse((self.base / f"bad-link-{label}").exists())
                finally:
                    readme.write_text(original)

    def test_packaged_document_with_raw_html_fails_closed(self) -> None:
        cases = {
            "anchor": '<a href="docs/local-first-use.md">inside</a>',
            "meta refresh": '<meta http-equiv="refresh" content="0; url=../outside.md">',
            "style url": '<p style="background-image:url(../outside.png)">x</p>',
            "object": '<object data="../outside.bin"></object>',
            "escaped backticks": '\\`<meta http-equiv="refresh" content="0; url=../outside.md">\\`',
            "orphan destination": '](<meta http-equiv="refresh" content="0; url=../outside.md">)',
            "bare element": "<style>",
            "custom element": "<x-foo>",
            "unreviewed placeholder": "python3 -m venv <my-venv>",
        }
        for label, markup in cases.items():
            with self.subTest(case=label):
                readme = self.source / "README.md"
                original = readme.read_text()
                readme.write_text(original + f"\n{markup}\n")
                try:
                    with self.assertRaisesRegex(builder.BuildError, "contains raw HTML"):
                        self._build(f"raw-html-{label.replace(' ', '-')}")
                finally:
                    readme.write_text(original)

    def test_symlink_source_fails_closed(self) -> None:
        target = self.source / "README.target"
        source = self.source / "README.md"
        source.rename(target)
        try:
            source.symlink_to(target.name)
        except OSError as error:
            self.skipTest(f"symlink unavailable: {error}")
        with self.assertRaisesRegex(builder.BuildError, "symlink"):
            self._build()

    def test_symlinked_source_component_and_wheel_fail_closed(self) -> None:
        real_docs = self.source / "real-docs"
        (self.source / "docs").rename(real_docs)
        try:
            (self.source / "docs").symlink_to(real_docs.name, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"symlink unavailable: {error}")
        with self.assertRaisesRegex(builder.BuildError, "symlink components"):
            self._build("bad-source-component")

        (self.source / "docs").unlink()
        real_docs.rename(self.source / "docs")
        real_wheel = self.base / "real" / LAYOUT.wheel_name
        real_wheel.parent.mkdir()
        self.wheel.rename(real_wheel)
        self.wheel.symlink_to(real_wheel)
        with self.assertRaisesRegex(builder.BuildError, "regular non-symlink"):
            self._build("bad-wheel-symlink")

    def test_checksum_traversal_fails_closed(self) -> None:
        evaluator, _ = self._build()
        checksum = evaluator / builder.CHECKSUM_NAME
        lines = checksum.read_text().splitlines()
        digest, _ = lines[0].split("  ", 1)
        lines[0] = f"{digest}  ../escape"
        checksum.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(builder.BuildError, "invalid relative path"):
            builder.verify_evaluator_dir(LAYOUT, evaluator)

        absolute_evaluator, _ = self._build("absolute-out")
        absolute_checksum = absolute_evaluator / builder.CHECKSUM_NAME
        absolute_lines = absolute_checksum.read_text().splitlines()
        digest, _ = absolute_lines[0].split("  ", 1)
        absolute_lines[0] = f"{digest}  /escape"
        absolute_checksum.write_text("\n".join(absolute_lines) + "\n")
        with self.assertRaisesRegex(builder.BuildError, "invalid relative path"):
            builder.verify_evaluator_dir(LAYOUT, absolute_evaluator)

    def test_extra_staged_path_fails_closed(self) -> None:
        evaluator, _ = self._build()
        (evaluator / "unexpected.txt").write_text("unexpected")
        with self.assertRaisesRegex(builder.BuildError, "file set mismatch"):
            builder.verify_evaluator_dir(LAYOUT, evaluator)

    def test_existing_output_refused_without_changes(self) -> None:
        output = self.base / "existing"
        output.mkdir()
        marker = output / "caller.marker"
        marker.write_bytes(b"caller-owned\n")
        with self.assertRaisesRegex(builder.BuildError, "must not already exist"):
            builder.build_release_evaluator(LAYOUT, self.source, self.wheel, output)
        self.assertEqual(marker.read_bytes(), b"caller-owned\n")
        self.assertEqual([entry.name for entry in output.iterdir()], ["caller.marker"])


class ReleaseDocumentTests(unittest.TestCase):
    """Each committed release directory names its own version's artifacts."""

    def release_layouts(self):
        root = ROOT / "docs/releases"
        layouts = []
        for entry in sorted(root.iterdir()):
            if entry.is_dir():
                self.assertTrue(entry.name.startswith("v"), entry.name)
                layouts.append(builder.EvaluatorLayout.for_version(entry.name[1:]))
        self.assertGreater(len(layouts), 0)
        return layouts

    def test_release_directories_are_complete_and_self_identifying(self) -> None:
        for layout in self.release_layouts():
            with self.subTest(release=layout.tag):
                directory = ROOT / layout.release_docs
                self.assertEqual(
                    {entry.name for entry in directory.iterdir()},
                    {"RELEASE_NOTES.md", "RESULT_TEMPLATE.md", "START_HERE.md"},
                )
                start = (directory / "START_HERE.md").read_text()
                result = (directory / "RESULT_TEMPLATE.md").read_text()
                notes = (directory / "RELEASE_NOTES.md").read_text()
                for text in (start, result, notes):
                    self.assertIn(layout.tag, text)
                self.assertIn(layout.wheel_name, start)
                self.assertIn("Known issues and limitations", notes)
                for field in (
                    "Result:",
                    "Elapsed time:",
                    "Wheel SHA-256:",
                    "Deviations",
                    "Cleanup result",
                ):
                    self.assertIn(field, result)


if __name__ == "__main__":
    unittest.main()
