"""The publisher context must bind the GitHub CLI actor, not only the SSH key."""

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
    """Answers the SSH probe and the API probe independently."""

    def __init__(self, ssh_greeting: str, api_stdout: str, api_code: int = 0):
        self.ssh_greeting = ssh_greeting
        self.api_stdout = api_stdout
        self.api_code = api_code
        self.calls: list[list[str]] = []

    def run(self, args):
        self.calls.append(list(args))
        if Path(args[0]).name == "gh":
            return subprocess.CompletedProcess(args, self.api_code, self.api_stdout, "")
        return subprocess.CompletedProcess(args, 1, "", self.ssh_greeting)


def good_context():
    return publisher.PublisherContext(
        hooks_path=".githooks",
        identity="some one <someone@example.com>",
        remote_url="git@github.com:Parapet-Tech/parapet.git",
        ssh_command="ssh -i ~/.ssh/parapet_publisher -o IdentitiesOnly=yes",
    )


class ApiActorTests(unittest.TestCase):
    def test_publisher_ssh_and_api_actor_pass(self):
        runner = ScriptedRunner(SSH_OK, "parapet-worker:319884068\n")
        self.assertEqual(publisher.check_context(good_context(), runner), [])
        self.assertEqual(len(runner.calls), 2)

    def test_correct_ssh_key_with_personal_cli_account_is_refused(self):
        # The exact failure this guards: the push is clean, the CLI is not.
        runner = ScriptedRunner(SSH_OK, "a-personal-account:12345\n")
        self.assertEqual(
            publisher.check_context(good_context(), runner),
            ["GitHub CLI is not acting as parapet-worker"],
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

    def test_failed_or_missing_cli_fails_closed(self):
        for code in (1, 4, 127):
            with self.subTest(code=code):
                runner = ScriptedRunner(SSH_OK, "parapet-worker:319884068\n", code)
                self.assertIsNotNone(publisher.verify_api_actor(runner))

    def test_probe_pins_the_public_host(self):
        probe = list(publisher.API_ACTOR_PROBE)
        self.assertEqual(probe[:2], ["gh", "api"])
        self.assertEqual(probe[probe.index("--hostname") + 1], "github.com")

    def test_missing_executable_is_a_failed_probe(self):
        result = publisher.SubprocessRunner().run(["parapet-no-such-executable"])
        self.assertNotEqual(result.returncode, 0)


class WiringTests(unittest.TestCase):
    def test_wrapper_checks_the_actor_before_running_the_cli(self):
        script = (ROOT / "scripts" / "publisher_gh.sh").read_text()
        check = script.index("check_publisher_context.py\" --api-only")
        self.assertLess(check, script.index('exec gh "$@"'))
        self.assertIn("set -eu", script)

    def test_push_and_landing_paths_run_the_full_context_check(self):
        for relative in (".githooks/pre-push", "scripts/merge_pr_local.sh"):
            with self.subTest(path=relative):
                text = (ROOT / relative).read_text()
                self.assertIn("check_publisher_context.py", text)
                self.assertNotIn("--api-only", text)

    def test_workflow_refuses_repository_branch_prs_from_other_accounts(self):
        workflow = (ROOT / ".github" / "workflows" / "identity-guard.yml").read_text()
        self.assertIn('"$HEAD_REPO" = "$GITHUB_REPOSITORY"', workflow)
        self.assertIn('"$PR_AUTHOR:$PR_AUTHOR_ID" != "parapet-worker:319884068"', workflow)
        # Event fields reach the shell through env, never by interpolation.
        guard = workflow[workflow.index("Refuse repository-branch") : workflow.index("actions/checkout")]
        self.assertNotIn("${{", guard.split("run: |")[1])
        self.assertIn("scripts.tests.test_publisher_api_actor", workflow)


if __name__ == "__main__":
    unittest.main()
