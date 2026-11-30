"""A publisher CLI command must run with the same token that was verified."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


launcher = _load("publisher_gh_under_test", "publisher_gh.py")
context = _load("check_publisher_context_for_gh", "check_publisher_context.py")

WORKER_TOKEN = "token-worker"
OTHER_TOKEN = "token-other"
ACTORS = {WORKER_TOKEN: "parapet-worker:319884068", OTHER_TOKEN: "a-personal-account:12345"}


class ScriptedRunner:
    """A CLI double whose stored login can change between calls."""

    def __init__(self, stored_token: str, switch_after_probe: str | None = None):
        self.stored_token = stored_token
        self.switch_after_probe = switch_after_probe
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def run(self, args, env):
        self.calls.append((list(args), dict(env)))
        if list(args[1:3]) == ["auth", "token"]:
            return subprocess.CompletedProcess(args, 0, self.stored_token + "\n", "")
        token = env.get("GH_TOKEN", self.stored_token)
        if self.switch_after_probe:
            self.stored_token = self.switch_after_probe
        return subprocess.CompletedProcess(args, 0, ACTORS.get(token, "") + "\n", "")


class CommandAllowlistTests(unittest.TestCase):
    def test_publisher_commands_are_accepted(self):
        for args in (
            ["pr", "create", "--fill"],
            ["pr", "comment", "61", "--body", "x"],
            ["release", "create", "v1.2.3", "--draft"],
            ["workflow", "run", "py-sdk-publish.yml", "-f", "tag=v1.2.3"],
            ["api", "repos/o/r/rulesets", "--method", "POST", "--input", "f.json"],
            ["pr", "view", "3"],
        ):
            with self.subTest(args=args):
                self.assertIsNone(launcher.command_problem(args))

    def test_credential_alias_extension_and_unknown_commands_are_refused(self):
        for args in (
            [],
            ["auth", "switch"],
            ["auth", "token"],
            ["config", "set", "git_protocol", "https"],
            ["alias", "set", "x", "pr create"],
            ["extension", "install", "o/r"],
            ["some-alias"],
            ["-R", "o/r", "pr", "create"],
            ["pr"],
            ["release", "delete", "v1.2.3"],
            ["run", "rerun", "1"],
            ["secret", "set", "X"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))

    def test_merging_and_deployment_approval_are_refused(self):
        for args in (
            ["pr", "merge", "3"],
            ["api", "--method", "PUT", "repos/o/r/pulls/3/merge"],
            ["api", "-X", "POST", "repos/o/r/merges", "-f", "base=main"],
            ["api", "-X", "POST", "repos/o/r/actions/runs/9/pending_deployments"],
            ["api", "-X", "POST", "repos/o/r/actions/runs/9/deployment_protection_rule"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))


class TokenBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.profile = self.tmp / "gh-parapet"
        self.profile.mkdir()
        self.gh = str(self.tmp / "gh")

    def bind(self, runner, ambient=None, args=("pr", "create", "--fill")):
        return launcher.bound_invocation(
            list(args), self.gh, self.profile, ambient or {"PATH": "/usr/bin"}, runner
        )

    def test_verified_token_is_the_token_the_command_runs_with(self):
        command, env = self.bind(ScriptedRunner(WORKER_TOKEN))
        self.assertEqual(command, [self.gh, "pr", "create", "--fill"])
        self.assertEqual(env["GH_TOKEN"], WORKER_TOKEN)
        self.assertEqual(env["GH_CONFIG_DIR"], str(self.profile))

    def test_stored_login_switched_after_the_probe_does_not_change_the_actor(self):
        # The failure the review named: the stored active account changes
        # between the check and the effect.
        runner = ScriptedRunner(WORKER_TOKEN, switch_after_probe=OTHER_TOKEN)
        command, env = self.bind(runner)
        self.assertEqual(runner.stored_token, OTHER_TOKEN)
        self.assertEqual(env["GH_TOKEN"], WORKER_TOKEN)

    def test_profile_holding_another_account_is_refused(self):
        outcome = self.bind(ScriptedRunner(OTHER_TOKEN))
        self.assertIsInstance(outcome, str)

    def test_ambient_credential_selectors_never_reach_the_cli(self):
        ambient = {name: "ambient" for name in launcher.SCRUBBED_ENVIRONMENT}
        ambient["PATH"] = "/usr/bin"
        runner = ScriptedRunner(WORKER_TOKEN)
        command, env = self.bind(runner, ambient=ambient)
        token_env = runner.calls[0][1]
        for name in launcher.SCRUBBED_ENVIRONMENT:
            if name != "GH_CONFIG_DIR":
                self.assertNotIn(name, token_env)
        self.assertEqual(token_env["GH_CONFIG_DIR"], str(self.profile))
        self.assertEqual(env["GH_TOKEN"], WORKER_TOKEN)
        self.assertNotIn("GH_HOST", env)

    def test_every_call_uses_the_one_resolved_executable_and_public_host(self):
        runner = ScriptedRunner(WORKER_TOKEN)
        command, _ = self.bind(runner)
        self.assertEqual({call[0][0] for call in runner.calls}, {self.gh})
        self.assertEqual(command[0], self.gh)
        for args, _env in runner.calls:
            self.assertEqual(args[args.index("--hostname") + 1], "github.com")

    def test_missing_executable_profile_or_token_fail_closed(self):
        runner = ScriptedRunner(WORKER_TOKEN)
        self.assertIsInstance(
            launcher.bound_invocation(["pr", "view", "1"], None, self.profile, {}, runner), str
        )
        self.assertIsInstance(
            launcher.bound_invocation(["pr", "view", "1"], "gh", self.profile, {}, runner), str
        )
        self.assertIsInstance(
            launcher.bound_invocation(
                ["pr", "view", "1"], self.gh, self.tmp / "absent", {}, runner
            ),
            str,
        )
        self.assertIsInstance(self.bind(ScriptedRunner("")), str)
        self.assertIsInstance(self.bind(ScriptedRunner("two words")), str)

    def test_refused_command_makes_no_cli_call(self):
        runner = ScriptedRunner(WORKER_TOKEN)
        self.assertIsInstance(self.bind(runner, args=("auth", "switch")), str)
        self.assertEqual(runner.calls, [])

    def test_expected_actor_matches_the_context_checker(self):
        self.assertEqual(launcher.EXPECTED_API_ACTOR, context.EXPECTED_API_ACTOR)


FAKE_GH = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    # Stand-in CLI with a stored login that another process can switch.
    import json, os, sys
    state = os.path.join(os.environ["GH_CONFIG_DIR"], "active")
    actors = json.loads(os.environ["FAKE_ACTORS"])
    args = sys.argv[1:]
    stored = open(state).read().strip()
    if args[:2] == ["auth", "token"]:
        print(stored)
    elif args[:1] == ["api"]:
        print(actors.get(os.environ.get("GH_TOKEN", stored), ""))
        # Simulate a concurrent `auth switch` landing right after the probe.
        open(state, "w").write(os.environ["FAKE_SWITCH_TO"])
    else:
        with open(os.environ["FAKE_EFFECT_LOG"], "w") as log:
            json.dump({"args": args, "token": os.environ.get("GH_TOKEN", stored)}, log)
    """
)


class EndToEndBindingTests(unittest.TestCase):
    """Runs the real launcher against a stand-in CLI executable."""

    def test_effect_uses_the_verified_token_after_a_stored_account_switch(self):
        tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-e2e-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        repo = tmp / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        profile = repo / ".git" / "gh-parapet"
        profile.mkdir()
        (profile / "active").write_text(WORKER_TOKEN)
        bindir = tmp / "bin"
        bindir.mkdir()
        fake = bindir / "gh"
        fake.write_text(FAKE_GH)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        effect = tmp / "effect.json"
        env = {
            "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp),
            "FAKE_ACTORS": json.dumps(ACTORS),
            "FAKE_SWITCH_TO": OTHER_TOKEN,
            "FAKE_EFFECT_LOG": str(effect),
            # Ambient selectors pointing at the wrong account must be ignored.
            "GH_TOKEN": OTHER_TOKEN,
            "GH_CONFIG_DIR": str(tmp / "ambient"),
        }
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "publisher_gh.py"), "pr", "create", "--fill"],
            cwd=repo, env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((profile / "active").read_text(), OTHER_TOKEN)
        recorded = json.loads(effect.read_text())
        self.assertEqual(recorded, {"args": ["pr", "create", "--fill"], "token": WORKER_TOKEN})

    def test_shell_launcher_delegates_to_the_bound_launcher(self):
        script = (ROOT / "scripts" / "publisher_gh.sh").read_text()
        commands = [l for l in script.splitlines() if l and not l.startswith("#")]
        self.assertEqual(commands[-1], 'exec python3 "$ROOT/scripts/publisher_gh.py" "$@"')
        self.assertNotIn("exec gh", script)


class PullRequestAuthorStepTests(unittest.TestCase):
    """Executes the workflow step's shell against event field combinations."""

    @classmethod
    def setUpClass(cls):
        workflow = (ROOT / ".github" / "workflows" / "identity-guard.yml").read_text()
        step = workflow[
            workflow.index("Refuse pull requests from a trusted account") :
            workflow.index("      - uses: actions/checkout@")
        ]
        cls.step = step
        body = step.split("        run: |\n", 1)[1]
        cls.script = textwrap.dedent(body)

    def run_step(self, author, author_id, association, head_repo):
        env = {
            "PATH": os.environ["PATH"],
            "GITHUB_REPOSITORY": "Parapet-Tech/parapet",
            "PR_AUTHOR": author,
            "PR_AUTHOR_ID": author_id,
            "PR_ASSOCIATION": association,
            "HEAD_REPO": head_repo,
        }
        return subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", self.script],
            env=env, capture_output=True, text=True, check=False,
        ).returncode

    def test_publisher_passes_from_branch_or_fork(self):
        for head in ("Parapet-Tech/parapet", "parapet-worker/parapet"):
            self.assertEqual(self.run_step("parapet-worker", "319884068", "COLLABORATOR", head), 0)

    def test_outside_contributor_from_a_fork_passes(self):
        for association in ("CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "NONE"):
            with self.subTest(association=association):
                self.assertEqual(self.run_step("outsider", "7", association, "outsider/parapet"), 0)

    def test_trusted_account_is_refused_from_branch_and_from_fork(self):
        for association in ("OWNER", "MEMBER", "COLLABORATOR"):
            for head in ("Parapet-Tech/parapet", "someone/parapet"):
                with self.subTest(association=association, head=head):
                    self.assertNotEqual(self.run_step("someone", "12345", association, head), 0)

    def test_unclassifiable_events_are_refused(self):
        self.assertNotEqual(self.run_step("outsider", "7", "NONE", ""), 0)
        self.assertNotEqual(self.run_step("outsider", "7", "", "outsider/parapet"), 0)
        self.assertNotEqual(self.run_step("outsider", "7", "MANNEQUIN", "outsider/parapet"), 0)
        self.assertNotEqual(self.run_step("outsider", "7", "NONE", "Parapet-Tech/parapet"), 0)

    def test_publisher_login_with_another_numeric_id_is_not_the_publisher(self):
        self.assertNotEqual(
            self.run_step("parapet-worker", "1", "COLLABORATOR", "Parapet-Tech/parapet"), 0
        )

    def test_event_fields_reach_the_shell_only_through_env(self):
        self.assertNotIn("${{", self.script)
        self.assertNotIn("pull_request_target", self.step)


if __name__ == "__main__":
    unittest.main()
