from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release_dispatch_inputs.py"
SPEC = importlib.util.spec_from_file_location("release_dispatch_inputs", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
dispatch = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = dispatch
SPEC.loader.exec_module(dispatch)

# Synthetic identity: nothing here depends on a version that was released.
TAG = "v9.8.7"
NAMES = dispatch.ReleaseNames.for_tag(TAG)
COMMIT = "c" * 40
TREE = "d" * 40
TAG_OBJECT = "e" * 40
# A release is cut from the control branch head: one commit plays both roles.
CONTROL = COMMIT
CONTROL_TREE = TREE
OTHER_MAIN = "a" * 40
ARCHIVE = b"canonical archive bytes"
WORKFLOW_BYTES = b"reviewed workflow bytes\n"
PYPROJECT = b'[project]\nname = "parapet"\nversion = "9.8.7"\n'
TS_PACKAGE = b'{"name": "@parapet-tech/parapet", "version": "9.8.7"}\n'
TS_LOCK = (
    b'{"name": "@parapet-tech/parapet", "version": "9.8.7", '
    b'"packages": {"": {"name": "@parapet-tech/parapet", "version": "9.8.7"}}}\n'
)


class FakeSource:
    """In-memory repository: an annotated tag on the release head, plus main."""

    def __init__(
        self,
        *,
        tag_type: str = "tag",
        pyproject: bytes = PYPROJECT,
        ts_package: bytes = TS_PACKAGE,
        ts_lock: bytes = TS_LOCK,
    ):
        self.tag_type = tag_type
        self.pyproject = pyproject
        self.ts_package = ts_package
        self.ts_lock = ts_lock
        self.refs = {
            f"refs/tags/{TAG}": TAG_OBJECT,
            f"refs/tags/{TAG}^{{}}": COMMIT,
            f"{COMMIT}^{{commit}}": COMMIT,
            f"{COMMIT}^{{tree}}": TREE,
            f"{CONTROL}^{{commit}}": CONTROL,
            f"{CONTROL}^{{tree}}": CONTROL_TREE,
        }

    def object_type(self, ref: str) -> str:
        return self.tag_type

    def resolve(self, ref: str) -> str:
        try:
            return self.refs[ref]
        except KeyError:
            raise dispatch.DispatchInputError(f"unknown ref {ref}") from None

    def archive_sha256(self, commit: str) -> str:
        return hashlib.sha256(ARCHIVE + commit.encode()).hexdigest()

    def blob(self, commit: str, path: str) -> bytes:
        if path == "parapet-py/pyproject.toml":
            return self.pyproject
        if path == "parapet-ts/package.json":
            return self.ts_package
        if path == "parapet-ts/package-lock.json":
            return self.ts_lock
        return WORKFLOW_BYTES + path.encode()


class FakeRemote:
    def __init__(self, **overrides: str):
        self.refs = {
            "heads/main": CONTROL,
            f"heads/release/{TAG}": COMMIT,
            f"tags/{TAG}": TAG_OBJECT,
            **overrides,
        }

    def ref_object(self, ref: str) -> str:
        return self.refs[ref]

    def workflow_id(self, filename: str) -> str:
        return {
            "py-sdk-wheels.yml": "11",
            "py-sdk-publish.yml": "22",
            "ts-sdk-publish.yml": "23",
            "github-release-publish.yml": "33",
        }[filename]

    def release_text_sha256(self, tag: str) -> str:
        return hashlib.sha256(f"text {tag}".encode()).hexdigest()


class ScriptedRunner:
    """Command double: returns canned bytes and records every invocation."""

    def __init__(self, replies: dict[tuple[str, ...], bytes]):
        self.replies = replies
        self.calls: list[tuple[tuple[str, ...], bytes | None]] = []

    def run(self, args, stdin=None) -> bytes:
        self.calls.append((tuple(args), stdin))
        return self.replies[tuple(args)]


def write_wheel(root: Path, version: str, platform_tag: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    wheel = root / f"parapet-{version}-py3-none-{platform_tag}.whl"
    dist_info = f"parapet-{version}.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: parapet\nVersion: {version}\n",
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\n"
            + "".join(f"Tag: py3-none-{tag}\n" for tag in platform_tag.split(".")),
        )
    return wheel


def write_five_wheels(root: Path, version: str) -> list[Path]:
    return [
        write_wheel(root, version, platform)
        for platform in dispatch.RELEASE_WHEEL_PLATFORMS
    ]


def stage_assets(root: Path, names) -> None:
    wheels = write_five_wheels(root, names.version)
    payloads = [
        root / name for name in sorted(names.release_payloads - names.release_wheels)
    ]
    for index, payload in enumerate(payloads):
        payload.write_bytes(f"asset-{index}".encode())
    (root / names.manifest).write_text(
        "".join(
            f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item.name}\n"
            for item in wheels + payloads
        )
    )


def workflow_text(filename: str) -> str:
    return (ROOT / ".github" / "workflows" / filename).read_text()


def declared_inputs(filename: str) -> list[str]:
    header = workflow_text(filename).split("\npermissions:", 1)[0]
    header = header.split("workflow_dispatch:", 1)[1]
    return re.findall(r"^      ([a-z0-9_]+):(?:\n| )", header, re.MULTILINE)


def workflow_python(filename: str, step: str) -> str:
    workflow = workflow_text(filename)
    start = workflow.index(f"      - name: {step}\n")
    end = workflow.find("\n      - ", start + 1)
    segment = workflow[start:] if end == -1 else workflow[start:end]
    match = re.search(
        r"^          python3 - <<'PY'\n(?P<body>.*?)^          PY$",
        segment,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None
    return textwrap.dedent(match.group("body"))


class ReleaseNamesTests(unittest.TestCase):
    def test_names_follow_the_tag(self):
        self.assertEqual(NAMES.version, "9.8.7")
        self.assertEqual(NAMES.branch, "release/v9.8.7")
        self.assertEqual(NAMES.manifest, "parapet-v9.8.7-RELEASE_SHA256SUMS")
        self.assertEqual(len(NAMES.release_wheels), 5)
        self.assertEqual(len(NAMES.release_payloads), 7)
        self.assertEqual(
            [NAMES.authorization(dispatch.WORKFLOWS[kind])
             for kind in ("pretag", "pypi", "npm", "github-release")],
            ["BUILD PRETAG v9.8.7", "PUBLISH PYPI v9.8.7",
             "PUBLISH NPM v9.8.7", "PUBLISH GITHUB RELEASE v9.8.7"],
        )

    def test_malformed_tags_are_refused(self):
        for tag in ("", "9.8.7", "v9.8", "v9.8.7.1", "v09.8.7", "v9.8.7-rc1",
                    "v9.8.7\n", "V9.8.7", "release/v9.8.7", "v9.8.7 --ref x"):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(dispatch.DispatchInputError, "vX.Y.Z"):
                    dispatch.ReleaseNames.for_tag(tag)

    def test_authorization_phrases_match_what_the_workflows_test(self):
        variables = {
            "pretag": "$RELEASE_TAG",
            "pypi": "$TAG",
            "npm": "$TAG",
            "github-release": "$TAG",
        }
        for kind, spec in dispatch.WORKFLOWS.items():
            with self.subTest(workflow=kind):
                self.assertIn(
                    f'= "{spec.authorization_prefix} {variables[kind]}"',
                    workflow_text(spec.filename),
                )


class InputComputationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_each_workflow_receives_exactly_its_declared_inputs(self):
        stage_assets(self.base / "assets", NAMES)
        write_five_wheels(self.base / "wheels", NAMES.version)
        computed = {
            "pretag": dispatch.pretag_inputs(FakeSource(), FakeRemote(), NAMES),
            "pypi": dispatch.pypi_inputs(
                FakeSource(), FakeRemote(), NAMES, "4242", self.base / "wheels"
            ),
            "npm": dispatch.npm_inputs(FakeSource(), FakeRemote(), NAMES),
            "github-release": dispatch.github_release_inputs(
                FakeSource(), FakeRemote(), NAMES, self.base / "assets"
            ),
        }
        for kind, inputs in computed.items():
            with self.subTest(workflow=kind):
                declared = declared_inputs(dispatch.WORKFLOWS[kind].filename)
                self.assertEqual(
                    sorted([*inputs, "authorization"]), sorted(declared)
                )
                self.assertTrue(all(inputs.values()))

    def test_release_commit_that_is_not_the_main_head_is_refused(self):
        # An unreviewed release branch or tag must never become a dispatch.
        stage_assets(self.base / "assets", NAMES)
        write_five_wheels(self.base / "wheels", NAMES.version)
        moved = {"heads/main": OTHER_MAIN}
        attempts = {
            "pretag": lambda: dispatch.pretag_inputs(
                FakeSource(), FakeRemote(**moved), NAMES
            ),
            "pypi": lambda: dispatch.pypi_inputs(
                FakeSource(), FakeRemote(**moved), NAMES, "4242", self.base / "wheels"
            ),
            "npm": lambda: dispatch.npm_inputs(
                FakeSource(), FakeRemote(**moved), NAMES
            ),
            "github-release": lambda: dispatch.github_release_inputs(
                FakeSource(), FakeRemote(**moved), NAMES, self.base / "assets"
            ),
        }
        for kind, attempt in attempts.items():
            with self.subTest(workflow=kind):
                with self.assertRaisesRegex(
                    dispatch.DispatchInputError, "is not the main head"
                ):
                    attempt()

    def test_tagged_and_control_bindings(self):
        write_five_wheels(self.base / "wheels", NAMES.version)
        inputs = dispatch.pypi_inputs(
            FakeSource(), FakeRemote(), NAMES, "4242", self.base / "wheels"
        )
        self.assertEqual(inputs["expected_commit"], COMMIT)
        self.assertEqual(inputs["expected_tree"], TREE)
        self.assertEqual(
            inputs["expected_archive_sha256"],
            hashlib.sha256(ARCHIVE + COMMIT.encode()).hexdigest(),
        )
        self.assertEqual(inputs["control_commit"], CONTROL)
        self.assertEqual(inputs["control_tree"], CONTROL_TREE)
        self.assertEqual(inputs["workflow_id"], "22")
        self.assertEqual(
            inputs["workflow_sha256"],
            hashlib.sha256(
                WORKFLOW_BYTES + b".github/workflows/py-sdk-publish.yml"
            ).hexdigest(),
        )

    def test_npm_inputs_verify_ts_manifests_and_launcher_accepts_command(self):
        inputs = dispatch.npm_inputs(FakeSource(), FakeRemote(), NAMES)
        self.assertEqual(inputs["tag"], TAG)
        self.assertEqual(inputs["expected_commit"], COMMIT)
        self.assertEqual(inputs["workflow_id"], "23")
        self.assertEqual(
            inputs["workflow_sha256"],
            hashlib.sha256(
                WORKFLOW_BYTES + b".github/workflows/ts-sdk-publish.yml"
            ).hexdigest(),
        )

        report = dispatch.render_report(
            "Parapet-Tech/parapet", dispatch.WORKFLOWS["npm"], NAMES, inputs
        )
        command = report.strip().splitlines()[-1]
        self.assertNotIn("PUBLISH NPM", command)
        launcher_spec = importlib.util.spec_from_file_location(
            "publisher_gh_for_npm_dispatch", ROOT / "scripts" / "publisher_gh.py"
        )
        assert launcher_spec is not None and launcher_spec.loader is not None
        launcher = importlib.util.module_from_spec(launcher_spec)
        sys.modules[launcher_spec.name] = launcher
        launcher_spec.loader.exec_module(launcher)
        self.assertIsNone(launcher.command_problem(shlex.split(command)[1:]))

        bad_sources = {
            "wrong package name": FakeSource(
                ts_package=b'{"name": "parapet", "version": "9.8.7"}\n'
            ),
            "wrong package version": FakeSource(
                ts_package=b'{"name": "@parapet-tech/parapet", "version": "9.8.6"}\n'
            ),
            "wrong lockfile root version": FakeSource(
                ts_lock=b'{"name": "@parapet-tech/parapet", "version": "9.8.6", "packages": {"": {"version": "9.8.7"}}}\n'
            ),
            "wrong lockfile packages root version": FakeSource(
                ts_lock=b'{"name": "@parapet-tech/parapet", "version": "9.8.7", "packages": {"": {"version": "9.8.6"}}}\n'
            ),
            "malformed json": FakeSource(ts_package=b"{not json"),
        }
        for label, source in bad_sources.items():
            with self.subTest(case=label):
                with self.assertRaises(dispatch.DispatchInputError):
                    dispatch.npm_inputs(source, FakeRemote(), NAMES)

    def test_refuses_when_a_binding_does_not_hold(self):
        cases = {
            "lightweight tag": (FakeSource(tag_type="commit"), FakeRemote()),
            "remote tag moved": (FakeSource(), FakeRemote(**{f"tags/{TAG}": "f" * 40})),
            "branch head moved": (
                FakeSource(), FakeRemote(**{f"heads/release/{TAG}": "f" * 40})
            ),
            "source is another version": (
                FakeSource(pyproject=b'[project]\nversion = "9.8.6"\n'), FakeRemote()
            ),
            "source is a dev version": (
                FakeSource(pyproject=b'[project]\nversion = "9.8.7.dev0"\n'),
                FakeRemote(),
            ),
            "control commit not fetched": (
                FakeSource(), FakeRemote(**{"heads/main": "9" * 40})
            ),
        }
        write_five_wheels(self.base / "wheels", NAMES.version)
        for label, (source, remote) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(dispatch.DispatchInputError):
                    dispatch.pypi_inputs(
                        source, remote, NAMES, "4242", self.base / "wheels"
                    )
        with self.assertRaisesRegex(dispatch.DispatchInputError, "numeric"):
            dispatch.pypi_inputs(
                FakeSource(), FakeRemote(), NAMES, "42; id", self.base / "wheels"
            )

    def test_pretag_binds_the_release_branch_head_without_a_tag(self):
        source = FakeSource()
        del source.refs[f"refs/tags/{TAG}"]
        del source.refs[f"refs/tags/{TAG}^{{}}"]
        remote = FakeRemote()
        del remote.refs[f"tags/{TAG}"]
        inputs = dispatch.pretag_inputs(source, remote, NAMES)
        self.assertEqual(
            inputs,
            {
                "tag": TAG,
                "candidate_commit": COMMIT,
                "candidate_tree": TREE,
                "candidate_archive_sha256": hashlib.sha256(
                    ARCHIVE + COMMIT.encode()
                ).hexdigest(),
            },
        )


class AssetHashTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def run_validator(self, code: str, env: dict[str, str]):
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.base,
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_wheel_set_hash_is_the_one_the_pypi_publisher_accepts(self):
        write_five_wheels(self.base / "dist", NAMES.version)
        digest = dispatch.wheel_set_sha256(self.base / "dist", NAMES)
        result = self.run_validator(
            workflow_python("py-sdk-publish.yml", "Validate exact wheel bytes"),
            {"RELEASE_TAG": TAG, "EXPECTED_WHEEL_SET_SHA256": digest},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        refused = self.run_validator(
            workflow_python("py-sdk-publish.yml", "Validate exact wheel bytes"),
            {"RELEASE_TAG": TAG, "EXPECTED_WHEEL_SET_SHA256": "0" * 64},
        )
        self.assertNotEqual(refused.returncode, 0)

    def test_asset_hashes_are_the_ones_the_release_publisher_accepts(self):
        stage_assets(self.base / "release-assets", NAMES)
        manifest, wheel_set = dispatch.release_asset_hashes(
            self.base / "release-assets", NAMES
        )
        result = self.run_validator(
            workflow_python(
                "github-release-publish.yml",
                "Verify exact detached manifest and asset bytes",
            ),
            {
                "RELEASE_TAG": TAG,
                "EXPECTED_RELEASE_MANIFEST_SHA256": manifest,
                "EXPECTED_WHEEL_SET_SHA256": wheel_set,
            },
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # One wheel set, one hash: both publishers must be given the same value.
        self.assertEqual(
            wheel_set, dispatch.wheel_set_sha256(self.wheels_only(), NAMES)
        )

    def wheels_only(self) -> Path:
        target = self.base / "wheels-only"
        target.mkdir()
        for name in NAMES.release_wheels:
            (target / name).write_bytes(
                (self.base / "release-assets" / name).read_bytes()
            )
        return target

    def test_wheel_directory_must_be_the_exact_set_for_this_version(self):
        wheels = self.base / "dist"
        write_five_wheels(wheels, NAMES.version)
        (wheels / f"parapet-{NAMES.version}-py3-none-win_amd64.whl").unlink()
        with self.assertRaisesRegex(dispatch.DispatchInputError, "five-wheel set"):
            dispatch.wheel_set_sha256(wheels, NAMES)

        write_wheel(wheels, "9.8.6", "win_amd64")
        with self.assertRaisesRegex(dispatch.DispatchInputError, "wheel identity"):
            dispatch.wheel_set_sha256(wheels, NAMES)

        other = self.base / "other"
        write_five_wheels(other, NAMES.version)
        (other / "notes.txt").write_text("stray")
        with self.assertRaisesRegex(dispatch.DispatchInputError, "wheel identity"):
            dispatch.wheel_set_sha256(other, NAMES)

    def test_release_assets_refuse_drift_from_the_manifest(self):
        assets = self.base / "release-assets"
        stage_assets(assets, NAMES)
        evidence = assets / f"parapet-{TAG}-release-evidence.tar.gz"
        evidence.write_bytes(b"changed after the manifest was written")
        with self.assertRaisesRegex(dispatch.DispatchInputError, "checksum mismatch"):
            dispatch.release_asset_hashes(assets, NAMES)

        (assets / "extra.txt").write_text("stray")
        with self.assertRaisesRegex(dispatch.DispatchInputError, "asset set mismatch"):
            dispatch.release_asset_hashes(assets, NAMES)

        with self.assertRaisesRegex(dispatch.DispatchInputError, "asset set mismatch"):
            dispatch.release_asset_hashes(
                assets, dispatch.ReleaseNames.for_tag("v9.8.8")
            )

    def test_symlinked_asset_is_refused(self):
        assets = self.base / "release-assets"
        stage_assets(assets, NAMES)
        target = assets / f"parapet-{TAG}-release-evidence.tar.gz"
        real = self.base / "real-evidence"
        target.rename(real)
        try:
            target.symlink_to(real)
        except OSError as error:
            self.skipTest(f"symlink unavailable: {error}")
        with self.assertRaisesRegex(dispatch.DispatchInputError, "non-regular"):
            dispatch.release_asset_hashes(assets, NAMES)


class CommandBoundaryTests(unittest.TestCase):
    """The live readers issue the commands whose output the workflows hash."""

    def test_archive_and_workflow_bytes_use_the_workflow_definitions(self):
        runner = ScriptedRunner(
            {
                ("git", "archive", "--format=tar", COMMIT): ARCHIVE,
                ("git", "cat-file", "blob", f"{CONTROL}:.github/workflows/x.yml"):
                    WORKFLOW_BYTES,
                ("git", "rev-parse", "--verify", "HEAD"): COMMIT.encode() + b"\n",
                ("git", "cat-file", "-t", "refs/tags/v9.8.7"): b"tag\n",
            }
        )
        source = dispatch.GitSource(runner)
        self.assertEqual(
            source.archive_sha256(COMMIT), hashlib.sha256(ARCHIVE).hexdigest()
        )
        self.assertEqual(
            source.blob(CONTROL, ".github/workflows/x.yml"), WORKFLOW_BYTES
        )
        self.assertEqual(source.resolve("HEAD"), COMMIT)
        self.assertEqual(source.object_type("refs/tags/v9.8.7"), "tag")
        for filename in (
            "py-sdk-publish.yml",
            "ts-sdk-publish.yml",
            "github-release-publish.yml",
        ):
            self.assertIn(
                'git archive --format=tar "$EXPECTED_COMMIT" | sha256sum',
                workflow_text(filename),
            )

    def test_unresolved_object_is_refused(self):
        runner = ScriptedRunner({("git", "rev-parse", "--verify", "HEAD"): b"HEAD\n"})
        with self.assertRaisesRegex(dispatch.DispatchInputError, "object ID"):
            dispatch.GitSource(runner).resolve("HEAD")

    def test_release_text_uses_the_publisher_projection(self):
        release = b'{"body":"notes","name":"Parapet v9.8.7"}\n'
        projected = b'{"body":"notes","name":"Parapet v9.8.7"}\n'
        runner = ScriptedRunner(
            {
                ("gh", "release", "view", TAG, "--repo", "example/repo",
                 "--json", "name,body"): release,
                ("jq", "-S", "-c", "{name,body}"): projected,
                ("gh", "api", "repos/example/repo/git/ref/heads/main",
                 "--jq", ".object.sha"): CONTROL.encode() + b"\n",
                ("gh", "api", "repos/example/repo/actions/workflows/x.yml",
                 "--jq", ".id"): b"77\n",
            }
        )
        remote = dispatch.GhRemote(runner, "example/repo")
        self.assertEqual(
            remote.release_text_sha256(TAG), hashlib.sha256(projected).hexdigest()
        )
        self.assertEqual(runner.calls[-1], (("jq", "-S", "-c", "{name,body}"), release))
        self.assertEqual(remote.ref_object("heads/main"), CONTROL)
        self.assertEqual(remote.workflow_id("x.yml"), "77")
        self.assertIn(
            "jq -S -c '{name,body}' <<<\"$release_json\" | sha256sum",
            workflow_text("github-release-publish.yml"),
        )

    def test_a_full_computation_issues_only_read_commands(self):
        repository = "example/repo"
        runner = ScriptedRunner(
            {
                ("gh", "api", f"repos/{repository}/git/ref/heads/release/{TAG}",
                 "--jq", ".object.sha"): COMMIT.encode() + b"\n",
                ("gh", "api", f"repos/{repository}/git/ref/heads/main",
                 "--jq", ".object.sha"): COMMIT.encode() + b"\n",
                ("git", "rev-parse", "--verify", f"{COMMIT}^{{commit}}"):
                    COMMIT.encode() + b"\n",
                ("git", "cat-file", "blob", f"{COMMIT}:parapet-py/pyproject.toml"):
                    PYPROJECT,
                ("git", "rev-parse", "--verify", f"{COMMIT}^{{tree}}"):
                    TREE.encode() + b"\n",
                ("git", "archive", "--format=tar", COMMIT): ARCHIVE,
            }
        )
        args = dispatch.parse_args(["pretag", "--tag", TAG, "--repo", repository])
        report = dispatch.compute(
            args, dispatch.GitSource(runner), dispatch.GhRemote(runner, repository)
        )
        self.assertIn(f"candidate_commit={COMMIT}\n", report)
        self.assertIn(
            f"candidate_archive_sha256={hashlib.sha256(ARCHIVE).hexdigest()}\n", report
        )
        read_only = {
            ("git", "rev-parse"), ("git", "cat-file"), ("git", "archive"), ("gh", "api"),
        }
        self.assertEqual(len(runner.calls), 6)
        for args_issued, _ in runner.calls:
            self.assertIn(args_issued[:2], read_only)
            self.assertNotIn("--method", args_issued)
            self.assertNotIn("-X", args_issued)
            self.assertNotIn("-f", args_issued)


class ReportTests(unittest.TestCase):
    def test_command_is_exact_and_leaves_the_authorization_to_the_operator(self):
        inputs = {"tag": TAG, "expected_commit": COMMIT}
        workflow = dispatch.WORKFLOWS["pypi"]
        report = dispatch.render_report("Parapet-Tech/parapet", workflow, NAMES, inputs)
        command = report.strip().splitlines()[-1]
        self.assertEqual(
            shlex.split(command),
            ["scripts/publisher_gh.sh", "workflow", "run", "py-sdk-publish.yml",
             "--repo", "Parapet-Tech/parapet",
             "--ref", "main", "-f", f"tag={TAG}", "-f", f"expected_commit={COMMIT}",
             "-f", "authorization=$PARAPET_RELEASE_AUTHORIZATION"],
        )
        self.assertIn('-f "authorization=$PARAPET_RELEASE_AUTHORIZATION"', command)
        self.assertNotIn("PUBLISH PYPI", command)
        # The official dispatch path goes through the actor-bound launcher,
        # and the launcher accepts exactly this command.
        launcher_spec = importlib.util.spec_from_file_location(
            "publisher_gh_for_dispatch", ROOT / "scripts" / "publisher_gh.py"
        )
        assert launcher_spec is not None and launcher_spec.loader is not None
        launcher = importlib.util.module_from_spec(launcher_spec)
        sys.modules[launcher_spec.name] = launcher
        launcher_spec.loader.exec_module(launcher)
        self.assertIsNone(launcher.command_problem(shlex.split(command)[1:]))
        self.assertIn("# Not dispatched.", report)
        self.assertIn(f"expected_commit={COMMIT}\n", report)

    def test_cli_refuses_without_side_effects(self):
        for argv in (
            ["pypi", "--tag", "v9.8"],
            ["pypi", "--tag", TAG],
            ["github-release", "--tag", TAG],
        ):
            with self.subTest(argv=argv):
                args = dispatch.parse_args(argv)
                with self.assertRaises(dispatch.DispatchInputError):
                    dispatch.compute(args, FakeSource(), FakeRemote())

    def test_main_reports_refusal_with_exit_code_two(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = dispatch.main(["pretag", "--tag", "not-a-tag"])
        self.assertEqual(code, 2)
        self.assertIn("release dispatch inputs refused", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
