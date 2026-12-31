from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_publisher_context", ROOT / "scripts" / "check_publisher_context.py"
)
assert SPEC is not None and SPEC.loader is not None
publisher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = publisher
SPEC.loader.exec_module(publisher)


class FakeRunner:
    def __init__(self, greeting: str):
        self.greeting = greeting
        self.calls: list[list[str]] = []

    def run(self, args):
        self.calls.append(list(args))
        return subprocess.CompletedProcess(args, 1, "", self.greeting)


def good_context():
    return publisher.PublisherContext(
        hooks_path=".githooks",
        identity="parapet-worker <319884068+parapet-worker@users.noreply.github.com>",
        remote_url="git@github.com:Parapet-Tech/parapet.git",
        ssh_command="ssh -i ~/.ssh/parapet_publisher -o IdentitiesOnly=yes",
    )


class PublisherContextTests(unittest.TestCase):
    def test_valid_context_and_actor_pass(self):
        problems, probe = publisher.validate_context(good_context())
        self.assertEqual(problems, [])
        self.assertIsNotNone(probe)
        runner = FakeRunner("Hi parapet-worker! You've successfully authenticated")
        self.assertIsNone(publisher.verify_ssh_actor(probe, runner))
        self.assertEqual(Path(runner.calls[0][3]).name, "parapet_publisher")

    def test_personal_or_wrong_key_context_fails_closed(self):
        context = publisher.PublisherContext(
            hooks_path="",
            identity="Other <other@example.com>",
            remote_url="https://github.com/Parapet-Tech/parapet.git",
            ssh_command="ssh -i ~/.ssh/id_ed25519",
        )
        problems, probe = publisher.validate_context(context)
        self.assertIsNone(probe)
        self.assertGreaterEqual(len(problems), 5)

    def test_wrong_authenticated_actor_fails(self):
        problems, probe = publisher.validate_context(good_context())
        self.assertEqual(problems, [])
        self.assertEqual(
            publisher.verify_ssh_actor(probe, FakeRunner("Hi a-personal-account!")),
            "publisher SSH key did not authenticate as parapet-worker",
        )

    def test_transport_and_command_config_overrides_fail_closed(self):
        for name in publisher.FORBIDDEN_GIT_OVERRIDES:
            with self.subTest(name=name):
                context = publisher.PublisherContext(
                    **{**good_context().__dict__, "active_overrides": (name,)}
                )
                runner = FakeRunner(
                    "Hi parapet-worker! You've successfully authenticated"
                )
                problems = publisher.check_context(context, runner)
                self.assertTrue(
                    any(name in problem for problem in problems), problems
                )
                self.assertEqual(runner.calls, [])

    def test_ssh_command_rejects_extra_options(self):
        context = publisher.PublisherContext(
            **{
                **good_context().__dict__,
                "ssh_command": (
                    "ssh -i ~/.ssh/parapet_publisher -o IdentitiesOnly=yes "
                    "-o ProxyCommand=unexpected"
                ),
            }
        )
        problems, _ = publisher.validate_context(context)
        self.assertIn(
            "core.sshCommand contains unsupported publisher options", problems
        )


class LandingScriptTests(unittest.TestCase):
    def test_local_lander_uses_exact_fast_forward_and_publisher_check(self):
        script = (ROOT / "scripts" / "merge_pr_local.sh").read_text()
        commands = "\n".join(
            line for line in script.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertNotIn("gh pr merge", commands)
        self.assertNotIn("git merge --no-ff", commands)
        self.assertIn("git merge --ff-only", commands)
        self.assertIn("check_publisher_context.py", script)
        self.assertIn("scripts/publisher_gh.sh", commands)
        self.assertIn("pr checks", commands)
        self.assertIn("required_status_checks", commands)
        self.assertIn("waiting for required checks to register", script)
        self.assertNotIn("api --method DELETE", commands)
        self.assertNotIn("api --method PUT", commands)
        self.assertNotIn("$(gh ", commands)
        self.assertIn("configure the controlled publisher bypass", script)

    def test_pre_push_hook_verifies_publisher_context(self):
        hook = (ROOT / ".githooks" / "pre-push").read_text()
        self.assertIn("check_publisher_context.py", hook)

    def test_identity_workflow_has_targeted_and_full_audit_paths(self):
        workflow = (ROOT / ".github" / "workflows" / "identity-guard.yml").read_text()
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("schedule:", workflow)
        self.assertIn("--full-blob-scan", workflow)
        self.assertIn("+refs/heads/*:refs/remotes/origin/*", workflow)
        self.assertIn("Test publication controls", workflow)


TAG_PATTERN = r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
TAG_RE_LINE = "tag_re='^" + TAG_PATTERN + "$'"
# Synthetic identity: proves the controls follow the tag, not a remembered release.
SYNTHETIC_TAG = "v9.8.7"
SYNTHETIC_VERSION = "9.8.7"
TOOLCHAIN_VERSION_PINS = {"v1.16.0", "1.99.1", "v4.3.0", "11.5.1"}


class ReleasePublicationControlTests(unittest.TestCase):
    WORKFLOWS = (
        "py-sdk-wheels.yml",
        "py-sdk-publish.yml",
        "ts-sdk-publish.yml",
        "github-release-publish.yml",
    )

    def workflow(self, name: str) -> str:
        return (ROOT / ".github" / "workflows" / name).read_text()

    def workflow_python(self, name: str, step: str) -> str:
        workflow = self.workflow(name)
        marker = f"      - name: {step}\n"
        start = workflow.index(marker)
        end = workflow.find("\n      - ", start + len(marker))
        segment = workflow[start:] if end == -1 else workflow[start:end]
        match = re.search(
            r"^          python3 - <<'PY'\n(?P<body>.*?)^          PY$",
            segment,
            re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(match, f"missing Python heredoc in {name}: {step}")
        assert match is not None
        return textwrap.dedent(match.group("body"))

    def write_synthetic_wheel(
        self, root: Path, version: str, platform_tag: str
    ) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        wheel = root / f"parapet-{version}-py3-none-{platform_tag}.whl"
        dist_info = f"parapet-{version}.dist-info"
        tags = platform_tag.split(".")
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                f"{dist_info}/METADATA",
                f"Metadata-Version: 2.1\nName: parapet\nVersion: {version}\n",
            )
            archive.writestr(
                f"{dist_info}/WHEEL",
                "Wheel-Version: 1.0\n"
                + "".join(f"Tag: py3-none-{tag}\n" for tag in reversed(tags)),
            )
        return wheel

    def write_five_wheels(
        self, root: Path, version: str, *, alias_first: bool
    ) -> list[Path]:
        linux_tags = {
            "x86_64": ["manylinux_2_17_x86_64", "manylinux2014_x86_64"],
            "aarch64": ["manylinux_2_17_aarch64", "manylinux2014_aarch64"],
        }
        platforms = []
        for tags in linux_tags.values():
            ordered = list(reversed(tags)) if alias_first else tags
            platforms.append(".".join(ordered))
        platforms.extend(
            ["macosx_11_0_arm64", "macosx_10_12_x86_64", "win_amd64"]
        )
        return [
            self.write_synthetic_wheel(root, version, platform)
            for platform in platforms
        ]

    def run_workflow_python(
        self,
        code: str,
        *,
        cwd: Path,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env={**os.environ, **(env or {})},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_source_versions_are_one_coherent_identity(self):
        pyproject = tomllib.loads(
            (ROOT / "parapet-py" / "pyproject.toml").read_text()
        )
        cargo_toml = tomllib.loads(
            (ROOT / "parapet" / "Cargo.toml").read_text()
        )
        cargo_lock = tomllib.loads(
            (ROOT / "parapet" / "Cargo.lock").read_text()
        )
        package = json.loads(
            (ROOT / "parapet-ts" / "package.json").read_text()
        )
        package_lock = json.loads(
            (ROOT / "parapet-ts" / "package-lock.json").read_text()
        )
        cargo_version = cargo_toml["package"]["version"]
        match = re.fullmatch(
            r"((?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2})(?:-dev\.(0|[1-9][0-9]*))?",
            cargo_version,
        )
        self.assertIsNotNone(match, f"unsupported version form: {cargo_version}")
        assert match is not None
        base, dev = match.groups()
        # PEP 440 spelling of the same identity: X.Y.Z-dev.N <-> X.Y.Z.devN.
        python_version = base if dev is None else f"{base}.dev{dev}"
        self.assertEqual(pyproject["project"]["version"], python_version)
        root_lock = [
            item for item in cargo_lock["package"] if item["name"] == "parapet"
        ]
        self.assertEqual([item["version"] for item in root_lock], [cargo_version])
        self.assertEqual(package["version"], cargo_version)
        self.assertEqual(package_lock["version"], cargo_version)
        self.assertEqual(package_lock["packages"][""]["version"], cargo_version)

        metadata = subprocess.run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=ROOT / "parapet",
            check=True,
            capture_output=True,
            text=True,
        )
        packages = json.loads(metadata.stdout)["packages"]
        parapet = [item for item in packages if item["name"] == "parapet"]
        self.assertEqual([item["version"] for item in parapet], [cargo_version])

    def test_python_wheel_metadata_fixture_uses_pep440_identity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / "parapet-0.3.0.dev0-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(
                    "parapet-0.3.0.dev0.dist-info/METADATA",
                    "Metadata-Version: 2.1\nName: parapet\nVersion: 0.3.0.dev0\n",
                )
            with zipfile.ZipFile(wheel) as archive:
                metadata = archive.read(
                    "parapet-0.3.0.dev0.dist-info/METADATA"
                ).decode()
        self.assertIn("Name: parapet\n", metadata)
        self.assertIn("Version: 0.3.0.dev0\n", metadata)

    def test_workflows_are_pinned_attempt_one_and_secret_free(self):
        for name in self.WORKFLOWS:
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                for action in __import__("re").findall(
                    r"^\s*(?:-\s*)?uses:\s*(\S+)",
                    workflow,
                    __import__("re").MULTILINE,
                ):
                    self.assertRegex(action, r"^[^@]+@[0-9a-f]{40}$")
                self.assertNotIn("secrets.", workflow)
                self.assertNotIn("--skip-existing", workflow)
                self.assertTrue(
                    "GITHUB_RUN_ATTEMPT" in workflow or "RUN_ATTEMPT:" in workflow
                )
                self.assertIn('= "1"', workflow)

    def test_publisher_workflow_content_rereads_execute_with_gh_jq(self):
        payload = b"reviewed workflow bytes\n"
        encoded = base64.b64encode(payload).decode()
        expected = hashlib.sha256(payload).hexdigest()
        for name in (
            "py-sdk-publish.yml",
            "ts-sdk-publish.yml",
            "github-release-publish.yml",
        ):
            with (
                self.subTest(workflow=name),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                workflow = self.workflow(name)
                self.assertNotIn("--jq -r .content", workflow)
                line = next(
                    line.strip()
                    for line in workflow.splitlines()
                    if "/contents/.github/workflows/" in line
                )
                root = Path(temp_dir)
                fake_bin = root / "bin"
                fake_bin.mkdir()
                gh = fake_bin / "gh"
                gh.write_text(
                    f"#!{sys.executable}\n"
                    "import os, sys\n"
                    "args = sys.argv[1:]\n"
                    "if len(args) != 4 or args[0] != 'api' or args[2:] != ['--jq', '.content']:\n"
                    "    raise SystemExit(f'unexpected gh arguments: {args!r}')\n"
                    "print(os.environ['CONTENT_B64'])\n"
                )
                gh.chmod(0o755)
                result = subprocess.run(
                    ["bash", "-c", "set -euo pipefail\n" + line],
                    cwd=root,
                    env={
                        **os.environ,
                        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
                        "CONTENT_B64": encoded,
                        "CONTROL_COMMIT": "a" * 40,
                        "GITHUB_REPOSITORY": "Parapet-Tech/parapet",
                        "EXPECTED_WORKFLOW_SHA256": expected,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_publishers_do_not_use_unavailable_admin_apis(self):
        for name in (
            "py-sdk-publish.yml",
            "ts-sdk-publish.yml",
            "github-release-publish.yml",
        ):
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                self.assertIn("protected environment before publication", workflow)
                self.assertNotIn("/environments/", workflow)
                self.assertNotIn("environment_sha()", workflow)
                self.assertNotIn("/rulesets/", workflow)
                self.assertNotIn("ruleset_sha()", workflow)
                self.assertNotIn("current_user_can_bypass", workflow)
                self.assertNotIn("bypass_actors", workflow)
                self.assertNotIn("/secrets", workflow)

    def test_all_workflow_jq_filters_compile(self):
        token = r"(?:'[^']*'|\"[^\"\n]*\"|[^\s|;&<>\)]+)"
        direct = re.compile(
            rf"(?<![-\w])jq(?:\s+-[A-Za-z]+)+\s+(?P<filter>{token})"
        )
        gh = re.compile(rf"--jq\s+(?P<filter>{token})")
        single_quoted = 0
        for name in self.WORKFLOWS:
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                filters: list[tuple[int, str]] = []
                expected = 0
                for line_number, line in enumerate(workflow.splitlines(), 1):
                    expected += len(re.findall(r"(?<![-\w])jq\s+-", line))
                    expected += line.count("--jq")
                    for pattern in (direct, gh):
                        for match in pattern.finditer(line):
                            expression = match.group("filter")
                            if expression.startswith("'"):
                                single_quoted += 1
                            if expression[:1] in {"'", '"'}:
                                self.assertEqual(expression[-1], expression[0])
                                expression = expression[1:-1]
                            filters.append((line_number, expression))
                self.assertGreater(expected, 0)
                self.assertEqual(len(filters), expected)
                for line_number, expression in filters:
                    with self.subTest(line=line_number, jq=expression):
                        result = subprocess.run(
                            ["jq", "-n", f"try ({expression}) catch empty"],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            result.returncode,
                            0,
                            f"{name}:{line_number}: {result.stderr}",
                        )
        self.assertEqual(single_quoted, 18)

    def run_blocks(self, name: str) -> list[tuple[int, str]]:
        workflow = self.workflow(name)
        lines = workflow.splitlines()
        blocks: list[tuple[int, str]] = []
        index = 0
        while index < len(lines):
            match = re.match(
                r"^(?P<indent>\s*)run:\s*(?P<body>.*)$", lines[index]
            )
            if match is None:
                index += 1
                continue
            line_number = index + 1
            body = match.group("body")
            key_indent = len(match.group("indent"))
            if re.fullmatch(r"[|>][+-]?", body):
                index += 1
                block_lines: list[str] = []
                content_indent: int | None = None
                while index < len(lines):
                    line = lines[index]
                    indent = len(line) - len(line.lstrip())
                    if line and indent <= key_indent:
                        break
                    if line and content_indent is None:
                        content_indent = indent
                    if line:
                        self.assertIsNotNone(content_indent)
                        self.assertGreaterEqual(indent, content_indent)
                        block_lines.append(line[content_indent:])
                    else:
                        block_lines.append("")
                    index += 1
                self.assertIsNotNone(
                    content_indent, f"{name}:{line_number}: empty run block"
                )
                body = "\n".join(block_lines) + "\n"
            else:
                self.assertTrue(body, f"{name}:{line_number}: empty inline run")
                index += 1
            blocks.append((line_number, body))

        self.assertEqual(
            len(blocks),
            len(re.findall(r"^\s*run:", workflow, re.MULTILINE)),
        )
        self.assertGreater(len(blocks), 0)
        return blocks

    def test_all_workflow_run_blocks_parse_as_bash(self):
        expression = re.compile(r"\$\{\{.*?\}\}")
        for name in self.WORKFLOWS:
            with self.subTest(workflow=name):
                for line_number, raw_block in self.run_blocks(name):
                    block = expression.sub("GITHUB_EXPRESSION", raw_block)
                    with self.subTest(line=line_number):
                        result = subprocess.run(
                            ["bash", "-n", "-c", block],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            result.returncode,
                            0,
                            f"{name}:{line_number}: {result.stderr}",
                        )

    def test_dispatch_input_counts_fit_github_limit(self):
        for name in self.WORKFLOWS:
            with self.subTest(workflow=name):
                inputs = re.findall(
                    r"^      ([a-z0-9_]+):(?:\n| )",
                    self.workflow(name).split("\npermissions:", 1)[0],
                    re.MULTILINE,
                )
                self.assertLessEqual(len(inputs), 25)
        self.assertEqual(
            len(
                re.findall(
                    r"^      ([a-z0-9_]+):(?:\n| )",
                    self.workflow("github-release-publish.yml").split("\npermissions:", 1)[0],
                    re.MULTILINE,
                )
            ),
            12,
        )
        wheel_inputs = re.findall(
            r"^      ([a-z0-9_]+):\n",
            self.workflow("py-sdk-wheels.yml").split("\npermissions:", 1)[0],
            re.MULTILINE,
        )
        self.assertEqual(
            wheel_inputs,
            [
                "tag",
                "authorization",
                "candidate_commit",
                "candidate_tree",
                "candidate_archive_sha256",
            ],
        )

    def test_wheel_workflow_has_one_five_runner_contract(self):
        workflow = self.workflow("py-sdk-wheels.yml")
        self.assertIn('test "$AUTHORIZATION" = "BUILD PRETAG $RELEASE_TAG"', workflow)
        self.assertIn('tags: ["v[0-9]+.[0-9]+.[0-9]+"]', workflow)
        self.assertIn('[[ "$pushed_tag" =~ $tag_re ]]', workflow)
        self.assertIn('"refs/tags/$pushed_tag^{}")" = "$GITHUB_SHA"', workflow)
        self.assertIn('expected_version=${pushed_tag#v}', workflow)
        self.assertIn('expected_version=${RELEASE_TAG#v}', workflow)
        self.assertIn("os: macos-15", workflow)
        self.assertIn("runs-on: ${{ matrix.os }}", workflow)
        self.assertIn("macos-15-intel", workflow)
        self.assertEqual(workflow.count("args: --release --locked --out dist"), 3)
        self.assertIn("maturin-version: v1.16.0", workflow)
        self.assertIn("toolchain: 1.99.1", workflow)
        self.assertEqual(workflow.count("rust-toolchain: 1.99.1"), 3)
        self.assertIn("run: rustc -V", workflow)
        self.assertIn("@sha256:", workflow)
        self.assertIn("expected 5 wheels", workflow)
        self.assertNotIn("command: upload", workflow)
        self.assertNotIn("environment:", workflow)
        self.assertNotIn("ubuntu-latest", workflow)
        self.assertNotIn("windows-latest", workflow)
        self.assertIn("ubuntu-24.04", workflow)
        self.assertIn("windows-2025", workflow)
        self.assertIn("image_version=${ImageVersion:-unavailable}", workflow)

    def test_wheel_validators_accept_exact_expanded_manylinux_tag_sets(self):
        per_wheel = self.workflow_python(
            "py-sdk-wheels.yml", "Validate the single platform wheel"
        )
        aggregate = self.workflow_python(
            "py-sdk-wheels.yml",
            "Validate exact aggregate without uploading another artifact",
        )
        publish = self.workflow_python(
            "py-sdk-publish.yml", "Validate exact wheel bytes"
        )

        for alias_first in (False, True):
            for arch in ("x86_64", "aarch64"):
                with self.subTest(
                    alias_first=alias_first, validator="per-wheel", arch=arch
                ):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        root = Path(temp_dir)
                        tags = [f"manylinux_2_17_{arch}", f"manylinux2014_{arch}"]
                        if alias_first:
                            tags.reverse()
                        self.write_synthetic_wheel(
                            root / "parapet-py" / "dist",
                            "0.3.0.dev0",
                            ".".join(tags),
                        )
                        result = self.run_workflow_python(
                            per_wheel,
                            cwd=root,
                            env={
                                "EXPECTED_VERSION": "0.3.0.dev0",
                                "EXPECTED_PLATFORM": f"manylinux_2_17_{arch}",
                            },
                        )
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )

            with self.subTest(alias_first=alias_first, validator="aggregate"):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    self.write_five_wheels(
                        root / "dist", "0.3.0.dev0", alias_first=alias_first
                    )
                    result = self.run_workflow_python(
                        aggregate,
                        cwd=root,
                        env={"EXPECTED_VERSION": "0.3.0.dev0"},
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )

            with self.subTest(alias_first=alias_first, validator="publish"):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    wheels = self.write_five_wheels(
                        root / "dist", SYNTHETIC_VERSION, alias_first=alias_first
                    )
                    wheel_set = self.wheel_set_sha256(wheels)
                    result = self.run_workflow_python(
                        publish,
                        cwd=root,
                        env={
                            "RELEASE_TAG": SYNTHETIC_TAG,
                            "EXPECTED_WHEEL_SET_SHA256": wheel_set,
                        },
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    other = self.run_workflow_python(
                        publish,
                        cwd=root,
                        env={
                            "RELEASE_TAG": "v9.8.8",
                            "EXPECTED_WHEEL_SET_SHA256": wheel_set,
                        },
                    )
                    self.assertNotEqual(other.returncode, 0)
                    self.assertIn("unexpected wheel identity", other.stderr)

    def wheel_set_sha256(self, wheels: list[Path]) -> str:
        lines = [
            f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}"
            for wheel in wheels
        ]
        return hashlib.sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()

    def stage_release_assets(self, assets: Path, tag: str) -> dict[str, str]:
        version = tag[1:]
        wheels = self.write_five_wheels(assets, version, alias_first=True)
        payloads = [
            assets / f"parapet-{tag}-macos-arm64-evaluator.tar.gz",
            assets / f"parapet-{tag}-release-evidence.tar.gz",
        ]
        for index, payload in enumerate(payloads):
            payload.write_bytes(f"asset-{index}".encode())
        manifest = assets / f"parapet-{tag}-RELEASE_SHA256SUMS"
        manifest.write_text(
            "".join(
                f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item.name}\n"
                for item in wheels + payloads
            )
        )
        return {
            "EXPECTED_RELEASE_MANIFEST_SHA256": hashlib.sha256(
                manifest.read_bytes()
            ).hexdigest(),
            "EXPECTED_WHEEL_SET_SHA256": self.wheel_set_sha256(wheels),
        }

    def test_github_release_validator_uses_observed_alias_first_filenames(self):
        workflow = self.workflow("github-release-publish.yml")
        for arch in ("x86_64", "aarch64"):
            self.assertIn(
                f'f"parapet-{{version}}-py3-none-manylinux2014_{arch}.manylinux_2_17_{arch}.whl"',
                workflow,
            )
            self.assertNotIn(
                f"py3-none-manylinux_2_17_{arch}.manylinux2014_{arch}.whl", workflow
            )

        validator = self.workflow_python(
            "github-release-publish.yml",
            "Verify exact detached manifest and asset bytes",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            hashes = self.stage_release_assets(root / "release-assets", SYNTHETIC_TAG)
            result = self.run_workflow_python(
                validator, cwd=root, env={"RELEASE_TAG": SYNTHETIC_TAG, **hashes}
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            # The same reviewed bytes must not publish under any other tag.
            other = self.run_workflow_python(
                validator, cwd=root, env={"RELEASE_TAG": "v9.8.8", **hashes}
            )
            self.assertNotEqual(other.returncode, 0)

    def test_asset_validators_refuse_malformed_tags(self):
        validators = (
            ("py-sdk-publish.yml", "Validate exact wheel bytes"),
            (
                "github-release-publish.yml",
                "Verify exact detached manifest and asset bytes",
            ),
        )
        for name, step in validators:
            code = self.workflow_python(name, step)
            for tag in ("", "9.8.7", "v9.8", "v9.8.7.1", "v09.8.7", "v9.8.7\n", "v9.8.7-rc1", "../v9.8.7"):
                with self.subTest(workflow=name, tag=tag), tempfile.TemporaryDirectory() as temp_dir:
                    result = self.run_workflow_python(
                        code,
                        cwd=Path(temp_dir),
                        env={
                            "RELEASE_TAG": tag,
                            "EXPECTED_WHEEL_SET_SHA256": "0" * 64,
                            "EXPECTED_RELEASE_MANIFEST_SHA256": "0" * 64,
                        },
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("invalid release tag", result.stderr)

    def test_shell_tag_pattern_is_uniform_and_strict(self):
        accepted = ("v0.0.0", "v0.3.0", "v1.0.0", "v10.20.30")
        refused = (
            "", "0.3.0", "v0.3", "v0.3.0.1", "v00.3.0", "v0.03.0", "v0.3.0-rc1",
            "v0.3.0 ", " v0.3.0", "V0.3.0", "v0.3.0\nv0.3.1", "v0.3.x", "release/v0.3.0",
            "v0.3.0;id", "v0.3.0$(id)",
        )
        for name in self.WORKFLOWS:
            workflow = self.workflow(name)
            definitions = {
                line.strip() for line in workflow.splitlines() if "tag_re=" in line
            }
            self.assertEqual(definitions, {TAG_RE_LINE}, name)
            for candidate, expected in [(tag, 0) for tag in accepted] + [
                (tag, 1) for tag in refused
            ]:
                with self.subTest(workflow=name, tag=candidate):
                    result = subprocess.run(
                        [
                            "bash",
                            "-c",
                            "set -euo pipefail\n"
                            + TAG_RE_LINE
                            + '\n[[ "$CANDIDATE" =~ $tag_re ]]\n',
                        ],
                        env={**os.environ, "CANDIDATE": candidate},
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, expected, result.stderr)

    def test_tag_is_validated_before_every_derived_use(self):
        derived = re.compile(r"release/\$|#v\}|refs/tags/\$pushed_tag|PRETAG \$|RELEASE \$|PYPI \$|NPM \$")
        guarded = 0
        for name in self.WORKFLOWS:
            for line_number, block in self.run_blocks(name):
                use = derived.search(block)
                if use is None:
                    continue
                guarded += 1
                with self.subTest(workflow=name, line=line_number):
                    self.assertIn(TAG_RE_LINE, block)
                    check = re.search(r'\[\[ "\$[A-Za-z_]+" =~ \$tag_re \]\]', block)
                    self.assertIsNotNone(check)
                    assert check is not None
                    self.assertLess(check.start(), use.start())
        self.assertEqual(guarded, 14)

    def test_inputs_never_interpolate_into_shell(self):
        for name in self.WORKFLOWS:
            for line_number, block in self.run_blocks(name):
                with self.subTest(workflow=name, line=line_number):
                    self.assertNotIn("inputs.", block)
                    self.assertNotIn("github.event", block)
                    self.assertNotIn("github.head_ref", block)
                    self.assertNotIn("github.ref_name", block)

    def test_no_released_version_is_remembered_by_the_controls(self):
        version_like = re.compile(r"(?<![\w.])v?[0-9]+\.[0-9]+\.[0-9]+(?![\w.])")
        for name in self.WORKFLOWS:
            with self.subTest(workflow=name):
                found = set(version_like.findall(self.workflow(name)))
                self.assertLessEqual(found, TOOLCHAIN_VERSION_PINS, name)
        for path in (ROOT / ".github" / "workflows").iterdir():
            self.assertIsNone(version_like.search(path.name), path.name)

    def test_publication_is_serialized_and_bound_to_source_version(self):
        for name, group in (
            ("py-sdk-publish.yml", "publish-pypi"),
            ("ts-sdk-publish.yml", "publish-npm"),
            ("github-release-publish.yml", "publish-github-release"),
        ):
            with self.subTest(workflow=name):
                workflow = self.workflow(name)
                self.assertIn(
                    f"concurrency:\n  group: {group}\n  cancel-in-progress: false\n",
                    workflow,
                )
                self.assertIn('test "$(git rev-parse HEAD)" = "$EXPECTED_COMMIT"', workflow)
                self.assertIn(
                    '["project"]["version"])\')" = "${RELEASE_TAG#v}"', workflow
                )
                self.assertIn(
                    'git/ref/heads/release/$RELEASE_TAG" --jq .object.sha)" = "$EXPECTED_COMMIT"',
                    workflow,
                )
                self.assertIn(
                    'git/ref/heads/release/$TAG" --jq .object.sha)" = "$RELEASE_COMMIT"',
                    workflow,
                )
        self.assertIn(
            'test "$NAMED_AUTHORIZATION" = "PUBLISH PYPI $TAG"',
            self.workflow("py-sdk-publish.yml"),
        )
        self.assertIn(
            'test "$NAMED_AUTHORIZATION" = "PUBLISH NPM $TAG"',
            self.workflow("ts-sdk-publish.yml"),
        )
        self.assertIn(
            'test "$NAMED_AUTHORIZATION" = "PUBLISH GITHUB RELEASE $TAG"',
            self.workflow("github-release-publish.yml"),
        )
        self.assertIn(
            'test "$(jq -r .head_branch <<<"$run_json")" = "$RELEASE_TAG"',
            self.workflow("py-sdk-publish.yml"),
        )

    def test_publication_workflows_bind_control_actor_and_environments(self):
        pypi = self.workflow("py-sdk-publish.yml")
        npm = self.workflow("ts-sdk-publish.yml")
        github = self.workflow("github-release-publish.yml")
        for workflow, environment in (
            (pypi, "pypi"),
            (npm, "npm"),
            (github, "github-release"),
        ):
            self.assertIn("parapet-worker:319884068", workflow)
            self.assertIn("reviewer=protected-environment", workflow)
            self.assertIn("GITHUB_WORKFLOW_SHA", workflow)
            self.assertIn("control_commit", workflow)
            self.assertIn("workflow_sha256", workflow)
            self.assertIn(f"name: {environment}", workflow)
            self.assertNotIn("/secrets", workflow)
            self.assertNotIn(
                "${{ github.event.sender",
                "\n".join(
                    line
                    for line in workflow.splitlines()
                    if line.lstrip().startswith("test ")
                ),
            )
        self.assertIn("id-token: write", pypi)
        self.assertIn("--non-interactive dist/*.whl", pypi)
        self.assertIn('"https://pypi.org/pypi/parapet/${RELEASE_TAG#v}/json"', pypi)
        self.assertNotIn("contents: write", pypi)
        self.assertIn("id-token: write", npm)
        self.assertNotIn("contents: write", npm)
        self.assertNotIn("registry-url:", npm)
        self.assertIn("npm ci", npm)
        self.assertIn("npm run typecheck", npm)
        self.assertIn("npm test", npm)
        self.assertIn("npm run build", npm)
        self.assertIn(
            'npm publish --ignore-scripts --provenance --access public "./parapet-tech-parapet-${RELEASE_TAG#v}.tgz"',
            npm,
        )
        self.assertIn(
            '"https://registry.npmjs.org/%40parapet-tech%2Fparapet/${RELEASE_TAG#v}"',
            npm,
        )
        self.assertIn("ACTIONS_ID_TOKEN_REQUEST_TOKEN", npm)
        self.assertIn("NPM_TOKEN", npm)
        self.assertIn("NODE_AUTH_TOKEN", npm)
        self.assertIn("contents: write", github)
        self.assertIn("--draft=false --latest --verify-tag", github)
        self.assertIn("release_text_sha256", github)
        self.assertIn("{name,body}", github)
        self.assertNotIn("downloadCount", github)
        self.assertIn("{id,name,size,digest,state,contentType,updatedAt}", github)

    def test_npm_publisher_isolates_build_and_verifies_tarball(self):
        import io
        import tarfile

        npm = self.workflow("ts-sdk-publish.yml")
        before_build, rest = npm.split("\n  build:\n", 1)
        build_job, publish_job = rest.split("\n  publish:\n", 1)

        # Unprivileged jobs must never hold OIDC minting authority or the npm environment.
        for label, section in (("identity", before_build), ("build", build_job)):
            with self.subTest(unprivileged_job=label):
                self.assertNotIn("id-token: write", section)
                self.assertNotIn("environment:", section)
        self.assertIn("npm ci", build_job)
        self.assertIn("npm run typecheck", build_job)
        self.assertIn("npm test", build_job)
        self.assertIn("npm run build", build_job)
        self.assertIn("npm pack --pack-destination ../dist-npm", build_job)

        # Privileged publisher must not restore caches or run build/test/lifecycle scripts.
        self.assertIn("needs: [identity, build]", publish_job)
        self.assertIn("id-token: write", publish_job)
        self.assertIn("name: npm", publish_job)
        self.assertNotIn("contents: write", publish_job)
        self.assertNotIn("cache:", publish_job)
        self.assertNotIn("registry-url:", publish_job)
        self.assertNotIn("npm ci", publish_job)
        self.assertNotIn("npm test", publish_job)
        self.assertNotIn("npm run", publish_job)
        self.assertIn("working-directory: dist-npm", publish_job)
        self.assertIn(
            'npm publish --ignore-scripts --provenance --access public "./parapet-tech-parapet-${RELEASE_TAG#v}.tgz"',
            publish_job,
        )

        # Execute the real tarball-verification step against valid and tampered tarballs.
        verifier = self.workflow_python(
            "ts-sdk-publish.yml", "Verify tarball digest, metadata, and file set"
        )
        pkg_bytes = json.dumps(
            {"name": "@parapet-tech/parapet", "version": SYNTHETIC_VERSION}
        ).encode("utf-8")
        readme_bytes = b"# @parapet-tech/parapet\n"
        license_bytes = b"Apache-2.0\n"

        def run_verifier(
            members: dict[str, bytes | tuple[str, str]],
            *,
            override_digest: str | None = None,
        ) -> subprocess.CompletedProcess[str]:
            with tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                (root / "parapet-ts").mkdir()
                (root / "parapet-ts" / "package.json").write_bytes(pkg_bytes)
                (root / "parapet-ts" / "README.md").write_bytes(readme_bytes)
                (root / "parapet-ts" / "LICENSE").write_bytes(license_bytes)
                dist = root / "dist-npm"
                dist.mkdir()
                name = f"parapet-tech-parapet-{SYNTHETIC_VERSION}.tgz"
                tarball = dist / name
                with tarfile.open(tarball, "w:gz") as archive:
                    for path, payload in members.items():
                        info = tarfile.TarInfo(name=path)
                        if isinstance(payload, tuple):
                            kind, target = payload
                            info.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                            info.linkname = target
                            archive.addfile(info)
                        else:
                            info.size = len(payload)
                            archive.addfile(info, io.BytesIO(payload))
                digest = override_digest or hashlib.sha256(tarball.read_bytes()).hexdigest()
                return subprocess.run(
                    [sys.executable, "-c", verifier],
                    cwd=root,
                    env={
                        **os.environ,
                        "RELEASE_TAG": SYNTHETIC_TAG,
                        "BUILT_TARBALL_NAME": name,
                        "BUILT_TARBALL_SHA256": digest,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )

        valid_members: dict[str, bytes | tuple[str, str]] = {
            "package/package.json": pkg_bytes,
            "package/README.md": readme_bytes,
            "package/LICENSE": license_bytes,
            "package/dist/index.js": b"export {};\n",
            "package/dist/index.d.ts": b"export {};\n",
        }
        ok = run_verifier(valid_members)
        self.assertEqual(ok.returncode, 0, ok.stderr)

        tampered_cases: list[tuple[str, dict[str, bytes | tuple[str, str]], str | None]] = [
            ("wrong digest", valid_members, "0" * 64),
            (
                "tampered package.json",
                {
                    **valid_members,
                    "package/package.json": json.dumps(
                        {
                            "name": "@parapet-tech/parapet",
                            "version": SYNTHETIC_VERSION,
                            "scripts": {"postinstall": "evil"},
                        }
                    ).encode("utf-8"),
                },
                None,
            ),
            ("modified README", {**valid_members, "package/README.md": b"tampered\n"}, None),
            ("modified LICENSE", {**valid_members, "package/LICENSE": b"MIT\n"}, None),
            ("unexpected root file", {**valid_members, "package/evil.js": b"x"}, None),
            (".npmrc in dist", {**valid_members, "package/dist/.npmrc": b"//r/:_authToken=x"}, None),
            (
                "symlink member",
                {**valid_members, "package/dist/link.js": ("symlink", "/etc/passwd")},
                None,
            ),
            (
                "missing dist/index.js",
                {k: v for k, v in valid_members.items() if k != "package/dist/index.js"},
                None,
            ),
        ]
        for label, members, override in tampered_cases:
            with self.subTest(tampered=label):
                res = run_verifier(members, override_digest=override)
                self.assertNotEqual(res.returncode, 0, f"expected failure for {label}")


class LanderHarnessTests(unittest.TestCase):
    def write_executable(self, path: Path, body: str) -> None:
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(0o755)

    def run_lander(
        self,
        *,
        push_fails: bool = False,
        locked: bool = False,
        required_api_fails: bool = False,
        required_missing: bool = False,
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            log = root / "events.log"
            check_count = root / "check-count"

            self.write_executable(
                fake_bin / "git",
                """import os
import sys
from pathlib import Path

args = sys.argv[1:]
log = Path(os.environ["HARNESS_LOG"])
with log.open("a") as handle:
    handle.write("GIT " + " ".join(args) + "\\n")

if args == ["rev-parse", "--show-toplevel"]:
    print(os.environ["HARNESS_ROOT"])
elif args[:1] == ["config"]:
    values = {
        "core.hooksPath": ".githooks",
        "user.name": "parapet-worker",
        "user.email": "319884068+parapet-worker@users.noreply.github.com",
    }
    print(values.get(args[-1], ""))
elif args == ["status", "--porcelain"]:
    pass
elif args == ["rev-parse", "pr-26"]:
    print("a" * 40)
elif args[:1] == ["push"] and os.environ.get("PUSH_FAIL") == "1":
    raise SystemExit(1)
raise SystemExit(0)
""",
            )
            fake_scripts = root / "scripts"
            fake_scripts.mkdir()
            self.write_executable(
                fake_scripts / "publisher_gh.sh",
                """import os
import sys
from pathlib import Path

args = sys.argv[1:]
log = Path(os.environ["HARNESS_LOG"])
with log.open("a") as handle:
    handle.write("GH " + " ".join(args) + "\\n")

if args[:2] == ["pr", "view"]:
    query = args[args.index("-q") + 1]
    values = {
        ".baseRefName": "main",
        ".title": "publication controls",
        ".headRefOid": "a" * 40,
    }
    print(values[query])
elif args[:2] == ["repo", "view"]:
    print("Parapet-Tech/parapet")
elif args[:2] == ["pr", "checks"] and "--json" in args:
    counter = Path(os.environ["CHECK_COUNT"])
    count = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(count + 1))
    print("hygiene")
    if count:
        print("Rust tests passed")
elif args[:2] == ["pr", "checks"]:
    pass
elif args[:1] == ["api"]:
    endpoint = next(arg for arg in args[1:] if arg.startswith("repos/"))
    if "required_status_checks" in endpoint:
        if os.environ.get("REQUIRED_API_FAIL") == "1":
            raise SystemExit(1)
        print("hygiene")
        if os.environ.get("REQUIRED_MISSING") != "1":
            print("Rust tests passed")
    elif endpoint.endswith("/protection"):
        print(os.environ["GH_LOCKED"])
raise SystemExit(0)
""",
            )
            self.write_executable(
                fake_bin / "gh",
                """import sys
print("unexpected bare gh invocation", file=sys.stderr)
raise SystemExit(99)
""",
            )
            self.write_executable(fake_bin / "python3", "raise SystemExit(0)\n")
            self.write_executable(fake_bin / "sleep", "raise SystemExit(0)\n")

            env = {
                **os.environ,
                "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
                "HARNESS_LOG": str(log),
                "HARNESS_ROOT": str(root),
                "CHECK_COUNT": str(check_count),
                "CHECK_WAIT_TIMEOUT_SECONDS": "2",
                "PUSH_FAIL": "1" if push_fails else "0",
                "GH_LOCKED": "true" if locked else "false",
                "REQUIRED_API_FAIL": "1" if required_api_fails else "0",
                "REQUIRED_MISSING": "1" if required_missing else "0",
            }
            result = subprocess.run(
                ["/bin/sh", str(ROOT / "scripts" / "merge_pr_local.sh"), "26"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return result, log.read_text().splitlines()

    def test_lander_waits_for_all_contexts_before_push(self):
        result, events = self.run_lander()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(
            "waiting for required checks to register: Rust tests passed",
            result.stdout,
        )
        self.assertIn("GIT push origin main", events)

    def test_lander_refuses_a_locked_branch_without_mutating_settings(self):
        result, events = self.run_lander(locked=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("GIT push origin main", events)
        self.assertFalse(any("--method" in event for event in events))

    def test_lander_fails_closed_when_required_check_api_fails(self):
        result, events = self.run_lander(required_api_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("GIT push origin main", events)

    def test_lander_fails_closed_when_contract_check_is_not_configured(self):
        result, events = self.run_lander(required_missing=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("GIT push origin main", events)


class HygieneRangeTests(unittest.TestCase):
    def run_git(
        self, repo: Path, *args: str, env=None
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def commit(self, repo: Path, message: str, name: str, email: str) -> str:
        marker = repo / "marker.txt"
        marker.write_text(message + "\n")
        self.run_git(repo, "add", "marker.txt")
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": name,
            "GIT_AUTHOR_EMAIL": email,
            "GIT_COMMITTER_NAME": name,
            "GIT_COMMITTER_EMAIL": email,
        }
        self.run_git(
            repo,
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            message,
            env=env,
        )
        return self.run_git(repo, "rev-parse", "HEAD").stdout.strip()

    def hygiene(self, repo: Path, revision_range: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "check_public_hygiene.py"),
                revision_range,
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_new_branch_and_push_ranges_accept_clean_and_reject_bad_identity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init", "-b", "main")
            base = self.commit(
                repo, "base", "parapet-worker", "319884068+parapet-worker@users.noreply.github.com"
            )
            self.run_git(repo, "switch", "-c", "feature")
            clean = self.commit(
                repo, "clean feature", "parapet-worker", "319884068+parapet-worker@users.noreply.github.com"
            )

            merge_base = self.run_git(
                repo, "merge-base", "main", clean
            ).stdout.strip()
            new_branch_clean = f"{merge_base}..{clean}"
            push_clean = f"{base}..{clean}"
            self.assertEqual(self.hygiene(repo, new_branch_clean).returncode, 0)
            self.assertEqual(self.hygiene(repo, push_clean).returncode, 0)

            dirty = self.commit(repo, "bad identity", "Other", "other@example.com")
            new_branch_dirty = f"{merge_base}..{dirty}"
            push_dirty = f"{clean}..{dirty}"
            for revision_range in (new_branch_dirty, push_dirty):
                result = self.hygiene(repo, revision_range)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("author is 'Other <other@example.com>'", result.stdout)

            legacy = self.commit(repo, "legacy identity", "some one", "someone@example.com")
            self.assertEqual(self.hygiene(repo, f"{dirty}..{legacy}").returncode, 1)

    def test_noreply_blocklist_permits_only_exact_publisher_address(self):
        spec = importlib.util.spec_from_file_location(
            "check_public_hygiene_test", ROOT / "scripts" / "check_public_hygiene.py"
        )
        assert spec is not None and spec.loader is not None
        hygiene_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hygiene_mod)
        noreply_domain = "@" + "users.noreply.github.com"
        mixed_domain = "@" + "Users.Noreply.GitHub.Com"
        allowed = f"319884068+parapet-worker{noreply_domain}"
        self.assertEqual(
            hygiene_mod.scan_text(f"parapet-worker <{allowed}>", "test"),
            [],
        )
        self.assertFalse(
            hygiene_mod.has_other_github_noreply_bytes(f"parapet-worker <{allowed}>".encode())
        )
        for bad in (
            f"12345+someone{noreply_domain}",
            f"x319884068+parapet-worker{noreply_domain}",
            f"parapet-worker{noreply_domain}",
            noreply_domain,
            f"319884068+parapet-worker{noreply_domain}.evil",
            f"user{mixed_domain}",
            f"319884068+parapet-worker{mixed_domain}",
            f"\u00e9319884068+parapet-worker{noreply_domain}",
            f"319884068+parapet-worker{noreply_domain}\u00e9",
        ):
            with self.subTest(bad=bad):
                self.assertTrue(hygiene_mod.scan_text(bad, "test"))
                self.assertTrue(
                    hygiene_mod.has_other_github_noreply_bytes(bad.encode("utf-8"))
                )

    def test_explicit_missing_or_empty_hygiene_blocklist_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init", "-b", "main")
            base = self.commit(
                repo, "base", "parapet-worker", "319884068+parapet-worker@users.noreply.github.com"
            )
            clean = self.commit(
                repo, "clean", "parapet-worker", "319884068+parapet-worker@users.noreply.github.com"
            )
            empty_file = repo / "empty-blocklist.local"
            empty_file.write_text("")
            comment_only = repo / "comments-blocklist.local"
            comment_only.write_text("# comment only\n\n   # another comment\n")
            for bad_env in (
                "",
                str(repo / "missing-blocklist.local"),
                str(repo),
                str(empty_file),
                str(comment_only),
            ):
                with self.subTest(blocklist=bad_env):
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "scripts" / "check_public_hygiene.py"),
                            f"{base}..{clean}",
                        ],
                        cwd=repo,
                        env={**os.environ, "HYGIENE_BLOCKLIST": bad_env},
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("HYGIENE_BLOCKLIST", result.stderr)
            blocklist = repo / "blocklist.local"
            blocklist.write_text("secret-marker-xyz\n")
            leaked = self.commit(
                repo,
                "contains secret-marker-xyz",
                "parapet-worker",
                "319884068+parapet-worker@users.noreply.github.com",
            )
            blocked = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "check_public_hygiene.py"),
                    f"{clean}..{leaked}",
                ],
                cwd=repo,
                env={**os.environ, "HYGIENE_BLOCKLIST": str(blocklist)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(blocked.returncode, 1)
            self.assertIn("local-blocklist literal", blocked.stdout)


class ReleaseProvenanceControlTests(unittest.TestCase):
    """The released commit comes from protected main, and assets are re-derived."""

    WORKFLOWS = ROOT / ".github" / "workflows"

    def text(self, name: str) -> str:
        return (self.WORKFLOWS / name).read_text()

    def test_publishers_require_the_release_commit_to_be_the_control_commit(self):
        for name in (
            "py-sdk-publish.yml",
            "ts-sdk-publish.yml",
            "github-release-publish.yml",
        ):
            with self.subTest(workflow=name):
                workflow = self.text(name)
                identity, publish = workflow.split("\n  publish:\n", 1)
                self.assertIn('test "$RELEASE_COMMIT" = "$CONTROL_COMMIT"', identity)
                # Re-checked after the human approval, before any effect.
                self.assertIn('test "$EXPECTED_COMMIT" = "$CONTROL_COMMIT"', publish)

    def test_wheel_builds_for_a_release_run_only_at_the_main_head(self):
        workflow = self.text("py-sdk-wheels.yml")
        self.assertIn('test "$CANDIDATE_COMMIT" = "$GITHUB_SHA"', workflow)
        tag_branch = workflow[workflow.index('pushed_tag="${GITHUB_REF#refs/tags/}"'):]
        tag_branch = tag_branch[: tag_branch.index("else")]
        self.assertIn('git/ref/heads/main" --jq .object.sha)" = "$GITHUB_SHA"', tag_branch)
        self.assertIn(
            'git/ref/heads/release/$pushed_tag" --jq .object.sha)" = "$GITHUB_SHA"',
            tag_branch,
        )

    def test_required_check_keeps_the_author_guard_and_runs_every_control_test(self):
        workflow = self.text("identity-guard.yml")
        self.assertIn("Refuse pull requests from a trusted account", workflow)
        for module in (
            "test_publication_controls", "test_publisher_api_actor",
            "test_publisher_gh", "test_release_assets", "test_release_dispatch_inputs",
        ):
            with self.subTest(module=module):
                self.assertIn(f"scripts.tests.{module}", workflow)

    def test_evaluator_rebuild_and_pypi_check_precede_the_public_effect(self):
        workflow = self.text("github-release-publish.yml")
        manifest = workflow.index("Verify exact detached manifest and asset bytes")
        rebuild = workflow.index("--verify-archive")
        pypi = workflow.index("https://pypi.org/pypi/parapet/${version}/json")
        effect = workflow.index("gh release edit")
        self.assertLess(manifest, rebuild)
        self.assertLess(rebuild, pypi)
        self.assertLess(pypi, effect)
        self.assertEqual(workflow.count("gh release edit"), 1)
        self.assertIn('--source-root "$GITHUB_WORKSPACE"', workflow)
        self.assertIn(
            '--wheel "release-assets/parapet-${version}-py3-none-macosx_11_0_arm64.whl"',
            workflow,
        )

    def pypi_check(self) -> str:
        workflow = self.text("github-release-publish.yml")
        step = workflow[workflow.index("Require the exact reviewed wheels to be live on PyPI"):]
        body = step.split("python3 - <<'PY'\n", 1)[1].split("\n          PY\n", 1)[0]
        return textwrap.dedent(body)

    def run_pypi_check(self, local: dict[str, bytes], document: dict) -> int:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            (base / "release-assets").mkdir()
            for name, data in local.items():
                (base / "release-assets" / name).write_bytes(data)
            (base / "pypi.json").write_text(json.dumps(document))
            return subprocess.run(
                [sys.executable, "-c", self.pypi_check()],
                cwd=base,
                env={**os.environ, "PYPI_VERSION": "9.8.7", "PYPI_JSON": str(base / "pypi.json")},
                capture_output=True, text=True, check=False,
            ).returncode

    def test_pypi_check_requires_the_exact_five_reviewed_wheels(self):
        from hashlib import sha256 as _sha256

        wheels = {f"parapet-9.8.7-py3-none-plat{i}.whl": f"wheel {i}".encode() for i in range(5)}
        local = {**wheels, "parapet-v9.8.7-RELEASE_SHA256SUMS": b"manifest"}

        def document(entries, version="9.8.7"):
            return {
                "info": {"version": version},
                "urls": [
                    {"filename": n, "digests": {"sha256": _sha256(d).hexdigest()}, "yanked": False}
                    for n, d in entries.items()
                ],
            }

        self.assertEqual(self.run_pypi_check(local, document(wheels)), 0)
        missing = dict(list(wheels.items())[:4])
        extra = {**wheels, "parapet-9.8.7.tar.gz": b"sdist"}
        changed = {**wheels, "parapet-9.8.7-py3-none-plat0.whl": b"other bytes"}
        yanked = document(wheels)
        yanked["urls"][0]["yanked"] = True
        cases = {
            "missing wheel": document(missing),
            "extra file": document(extra),
            "different bytes": document(changed),
            "other version": document(wheels, version="9.8.6"),
            "yanked": yanked,
            "no file list": {"info": {"version": "9.8.7"}},
        }
        for label, pypi in cases.items():
            with self.subTest(case=label):
                self.assertNotEqual(self.run_pypi_check(local, pypi), 0)


if __name__ == "__main__":
    unittest.main()
