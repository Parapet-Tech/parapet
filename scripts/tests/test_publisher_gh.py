"""A publisher CLI command must run with the same token that was verified."""

from __future__ import annotations

import hashlib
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
            ["api", "repos/Parapet-Tech/parapet/rulesets", "--method", "POST", "--input", "f.json"],
            ["api", "--method", "DELETE", "repos/Parapet-Tech/parapet/rulesets/123"],
            ["api", "repos/o/r/branches/main/protection", "--jq", ".x"],
            ["api", "-X", "GET", "repos/o/r/pulls?state=open&per_page=5", "--paginate"],
            ["api", "user"],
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
            ["api", "-X", "POST", "repos/o/r/merges", "--input", "f.json"],
            ["api", "-X", "POST", "repos/o/r/actions/runs/9/pending_deployments", "--input", "f.json"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))

    def test_api_is_not_a_general_escape_hatch(self):
        # GraphQL can merge or change anything; request bodies and method
        # overrides are how a "read" becomes a write.
        for args in (
            ["api", "graphql", "-f", "query=mutation { mergePullRequest }"],
            ["api", "graphql", "--input", "mutation.json"],
            ["api", "/graphql"],
            ["api", "-X", "POST", "graphql", "--input", "m.json"],
            ["api", "repos/o/r/pulls", "-f", "title=x"],
            ["api", "repos/o/r/pulls", "-F", "draft=true"],
            ["api", "repos/o/r/pulls", "--field", "title=x"],
            ["api", "repos/o/r/pulls", "--raw-field", "title=x"],
            ["api", "repos/o/r/pulls", "--input", "body.json"],
            ["api", "repos/o/r/pulls", "--input=body.json"],
            ["api", "repos/o/r/pulls", "--method=POST"],
            ["api", "repos/o/r/pulls", "-XPOST"],
            ["api", "repos/o/r/pulls", "-H", "X-HTTP-Method-Override: DELETE"],
            ["api", "repos/o/r/pulls", "--hostname", "example.com"],
            ["api", "-X", "GET", "-X", "POST", "repos/o/r/pulls"],
            ["api", "https://api.github.com/graphql"],
            ["api", "user", "repos/o/r"],
            ["api"],
            ["api", "-X", "PATCH", "repos/Parapet-Tech/parapet"],
            ["api", "-X", "DELETE", "repos/Parapet-Tech/parapet/git/refs/tags/v1.2.3"],
            ["api", "-X", "POST", "repos/Parapet-Tech/parapet/rulesets"],
            ["api", "-X", "POST", "repos/Parapet-Tech/parapet/rulesets", "--input", "-"],
            ["api", "-X", "POST", "repos/other/repo/rulesets", "--input", "f.json"],
            ["api", "-X", "DELETE", "repos/Parapet-Tech/parapet/rulesets/1/../../x"],
            ["api", "-X", "DELETE", "repos/Parapet-Tech/parapet/rulesets/1", "--input", "f.json"],
            ["api", "-X", "PUT", "repos/Parapet-Tech/parapet/rulesets/1", "--input", "f.json"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))


class ExecutablePolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-exe-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tmp.chmod(0o755)
        self.exe = self.tmp / "gh"
        self.exe.write_bytes(b"#!/bin/sh\nexit 0\n")
        self.exe.chmod(0o755)
        self.pin = hashlib.sha256(self.exe.read_bytes()).hexdigest()

    def test_pinned_owner_only_writable_executable_is_selected(self):
        selected, problem = launcher.select_executable([str(self.exe)], self.pin)
        self.assertEqual((selected, problem), (os.path.realpath(self.exe), ""))

    def test_executable_with_other_bytes_is_refused(self):
        # A stand-in placed where the CLI is expected does not carry the pin.
        self.exe.write_bytes(b"#!/bin/sh\necho parapet-worker:319884068\n")
        selected, problem = launcher.select_executable([str(self.exe)], self.pin)
        self.assertIsNone(selected)
        self.assertIn("pinned digest", problem)

    def test_missing_or_malformed_pin_fails_closed(self):
        for pin in ("", "abc", self.pin.upper(), self.pin + "0"):
            with self.subTest(pin=pin):
                selected, problem = launcher.select_executable([str(self.exe)], pin)
                self.assertIsNone(selected)
                self.assertIn("pinned", problem)

    def test_group_or_world_writable_executable_or_directory_is_refused(self):
        self.exe.chmod(0o775)
        self.assertIsNone(launcher.select_executable([str(self.exe)], self.pin)[0])
        self.exe.chmod(0o755)
        self.tmp.chmod(0o777)
        self.assertIsNone(launcher.select_executable([str(self.exe)], self.pin)[0])

    def test_symlink_is_resolved_and_its_target_is_what_is_checked(self):
        link = self.tmp / "link"
        link.symlink_to(self.exe)
        selected, _ = launcher.select_executable([str(link)], self.pin)
        self.assertEqual(selected, os.path.realpath(self.exe))

    def test_only_listed_absolute_locations_are_considered(self):
        self.assertIsNone(launcher.select_executable([], self.pin)[0])
        self.assertIsNone(launcher.select_executable(["gh"], self.pin)[0])
        self.assertIsNone(
            launcher.select_executable([str(self.tmp / "absent")], self.pin)[0]
        )
        for candidate in launcher.GH_CANDIDATES:
            self.assertTrue(os.path.isabs(candidate))

    def test_launcher_never_consults_path(self):
        source = (ROOT / "scripts" / "publisher_gh.py").read_text()
        self.assertNotIn("shutil.which", source)
        self.assertNotIn("import shutil", source)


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
    """Runs the real launcher entry point against a pinned stand-in CLI."""

    def stage(self):
        tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-e2e-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tmp.chmod(0o755)
        repo = tmp / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        profile = repo / ".git" / "gh-parapet"
        profile.mkdir()
        (profile / "active").write_text(WORKER_TOKEN)
        bindir = tmp / "bin"
        bindir.mkdir(mode=0o755)
        fake = bindir / "gh"
        fake.write_text(FAKE_GH)
        fake.chmod(0o755)
        return tmp, repo, profile, fake

    def launch(self, tmp, repo, fake, extra_path=None):
        effect = tmp / "effect.json"
        driver = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('l', {str(ROOT / 'scripts' / 'publisher_gh.py')!r})\n"
            "l = importlib.util.module_from_spec(spec); sys.modules['l'] = l\n"
            "spec.loader.exec_module(l)\n"
            f"raise SystemExit(l.main(['pr', 'create', '--fill'], candidates=[{str(fake)!r}]))\n"
        )
        path = os.environ["PATH"]
        if extra_path:
            path = f"{extra_path}{os.pathsep}{path}"
        env = {
            "PATH": path,
            "HOME": str(tmp),
            "FAKE_ACTORS": json.dumps(ACTORS),
            "FAKE_SWITCH_TO": OTHER_TOKEN,
            "FAKE_EFFECT_LOG": str(effect),
            # Ambient selectors pointing at the wrong account must be ignored.
            "GH_TOKEN": OTHER_TOKEN,
            "GH_CONFIG_DIR": str(tmp / "ambient"),
        }
        result = subprocess.run(
            [sys.executable, "-c", driver],
            cwd=repo, env=env, capture_output=True, text=True, check=False,
        )
        return result, effect

    def pin(self, repo, digest):
        subprocess.run(
            ["git", "-C", str(repo), "config", "--local",
             launcher.GH_PIN_CONFIG, digest],
            check=True,
        )

    def test_effect_uses_the_verified_token_after_a_stored_account_switch(self):
        tmp, repo, profile, fake = self.stage()
        self.pin(repo, hashlib.sha256(fake.read_bytes()).hexdigest())
        result, effect = self.launch(tmp, repo, fake)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((profile / "active").read_text(), OTHER_TOKEN)
        recorded = json.loads(effect.read_text())
        self.assertEqual(recorded, {"args": ["pr", "create", "--fill"], "token": WORKER_TOKEN})

    def test_unpinned_or_replaced_executable_never_runs(self):
        tmp, repo, _profile, fake = self.stage()
        result, effect = self.launch(tmp, repo, fake)
        self.assertEqual(result.returncode, 1)
        self.assertIn("pinned", result.stderr)
        self.assertFalse(effect.exists())
        self.pin(repo, hashlib.sha256(fake.read_bytes()).hexdigest())
        fake.write_text(FAKE_GH + "# replaced after the pin\n")
        result, effect = self.launch(tmp, repo, fake)
        self.assertEqual(result.returncode, 1)
        self.assertIn("pinned digest", result.stderr)
        self.assertFalse(effect.exists())

    def test_a_stand_in_first_on_path_is_never_used(self):
        tmp, repo, _profile, fake = self.stage()
        self.pin(repo, hashlib.sha256(fake.read_bytes()).hexdigest())
        shadow = tmp / "shadow"
        shadow.mkdir()
        marker = tmp / "shadow-ran"
        (shadow / "gh").write_text(f"#!/bin/sh\ntouch {marker}\n")
        (shadow / "gh").chmod(0o755)
        result, effect = self.launch(tmp, repo, fake, extra_path=str(shadow))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(marker.exists())
        self.assertTrue(effect.exists())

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
