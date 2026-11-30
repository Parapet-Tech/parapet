"""The publisher context separates SSH pushes from the keyring-backed CLI launcher."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_publisher_context_api", ROOT / "scripts" / "check_publisher_context.py"
)
assert SPEC is not None and SPEC.loader is not None
publisher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = publisher
SPEC.loader.exec_module(publisher)

SSH_OK = "Hi parapet-worker! You've successfully authenticated"


class ScriptedRunner:
    """Answers the SSH probe and the launcher-backed API probe independently."""

    def __init__(self, ssh_greeting: str, api_stdout: str, api_code: int = 0):
        self.ssh_greeting = ssh_greeting
        self.api_stdout = api_stdout
        self.api_code = api_code
        self.calls: list[list[str]] = []

    def run(self, args):
        self.calls.append(list(args))
        if Path(args[0]).name == "publisher_gh.sh":
            return subprocess.CompletedProcess(args, self.api_code, self.api_stdout, "")
        return subprocess.CompletedProcess(args, 1, "", self.ssh_greeting)


def good_context():
    return publisher.PublisherContext(
        hooks_path=".githooks",
        identity="parapet-worker <319884068+parapet-worker@users.noreply.github.com>",
        remote_url="git@github.com:Parapet-Tech/parapet.git",
        ssh_command="ssh -i ~/.ssh/parapet_publisher -o IdentitiesOnly=yes",
    )


class ApiActorTests(unittest.TestCase):
    def test_push_context_checks_ssh_only_and_ignores_ambient_cli_login(self):
        # A personal global `gh` login must not block SSH pushes under the
        # dedicated publisher key.
        runner = ScriptedRunner(SSH_OK, "a-personal-account:12345\n")
        self.assertEqual(publisher.check_context(good_context(), runner), [])
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(Path(runner.calls[0][0]).name, "ssh")

    def test_api_only_probe_passes_for_exact_publisher_actor(self):
        runner = ScriptedRunner(SSH_OK, "parapet-worker:319884068\n")
        self.assertIsNone(publisher.verify_api_actor(runner))

    def test_api_only_probe_refuses_personal_account(self):
        runner = ScriptedRunner(SSH_OK, "a-personal-account:12345\n")
        self.assertEqual(
            publisher.verify_api_actor(runner),
            "publisher GitHub CLI login is not parapet-worker",
        )

    def test_matching_login_with_wrong_numeric_id_is_refused(self):
        runner = ScriptedRunner(SSH_OK, "parapet-worker:1\n")
        self.assertIsNotNone(publisher.verify_api_actor(runner))

    def test_login_must_match_exactly(self):
        for stdout in (
            "parapet-worker:3198840680\n",
            "xparapet-worker:319884068\n",
            "parapet-worker:319884068\nextra\n",
            "",
        ):
            with self.subTest(stdout=stdout):
                self.assertIsNotNone(
                    publisher.verify_api_actor(ScriptedRunner(SSH_OK, stdout))
                )

    def test_failed_or_missing_launcher_fails_closed(self):
        for code in (1, 4, 127):
            with self.subTest(code=code):
                runner = ScriptedRunner(SSH_OK, "parapet-worker:319884068\n", code)
                self.assertIsNotNone(publisher.verify_api_actor(runner))

    def test_api_probe_routes_through_publisher_launcher_not_bare_gh(self):
        probe = list(publisher.API_ACTOR_PROBE)
        self.assertEqual(Path(probe[0]).name, "publisher_gh.sh")
        self.assertEqual(probe[1:3], ["api", "user"])

    def test_missing_executable_is_a_failed_probe(self):
        result = publisher.SubprocessRunner().run(["parapet-no-such-executable"])
        self.assertNotEqual(result.returncode, 0)


class WiringTests(unittest.TestCase):
    def test_push_and_landing_paths_run_context_check_and_lander_uses_publisher_gh(self):
        for relative in (".githooks/pre-push", "scripts/merge_pr_local.sh"):
            with self.subTest(path=relative):
                text = (ROOT / relative).read_text()
                self.assertIn("check_publisher_context.py", text)
                self.assertNotIn("--api-only", text)
        lander = (ROOT / "scripts" / "merge_pr_local.sh").read_text()
        commands = "\n".join(
            line for line in lander.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertIn("scripts/publisher_gh.sh", commands)
        self.assertNotIn("$(gh ", commands)
        self.assertNotIn("\ngh ", "\n" + commands)

    def test_identity_workflow_runs_these_tests(self):
        workflow = (ROOT / ".github" / "workflows" / "identity-guard.yml").read_text()
        self.assertIn("scripts.tests.test_publisher_api_actor", workflow)
        self.assertIn("scripts.tests.test_publisher_gh", workflow)
        self.assertNotIn("pull_request_target", workflow)


if __name__ == "__main__":
    unittest.main()
