"""A publisher CLI command must run as the verified parapet-worker keyring account without tokens in env."""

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

WORKER_ACTOR = "parapet-worker:319884068"
OTHER_ACTOR = "a-personal-account:12345"
PR_CREATE = ["pr", "create", "--title", "t", "--body", "b", "--base", "main", "--head", "x"]


class ScriptedRunner:
    """A CLI double that resolves /user from the selector's hosts.yml + simulated keyring."""

    def __init__(self, keyring_actors: dict[str, str], active_fallback: str = OTHER_ACTOR):
        self.keyring_actors = dict(keyring_actors)
        self.active_fallback = active_fallback
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def run(self, args, env):
        self.calls.append((list(args), dict(env)))
        config_dir = Path(env["GH_CONFIG_DIR"])
        hosts = (config_dir / "hosts.yml").read_text()
        selected_user = ""
        for line in hosts.splitlines():
            stripped = line.strip()
            if stripped.startswith("user:"):
                selected_user = stripped.split(":", 1)[1].strip()
                break
        actor = self.keyring_actors.get(selected_user, self.active_fallback)
        return subprocess.CompletedProcess(args, 0, actor + "\n", "")


class CommandPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-policy-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.notes = self.tmp / "notes.md"
        self.notes.write_text("notes\n")

    def test_publisher_commands_are_accepted(self):
        notes = str(self.notes)
        for args in (
            PR_CREATE,
            ["pr", "create", "-t", "t", "-F", notes, "-B", "main", "-H", "x", "--draft"],
            ["pr", "comment", "61", "--body", "x"],
            ["pr", "close", "61", "--comment", "superseded"],
            ["pr", "view", "3", "--json", "author"],
            ["pr", "checks", "3", "--required"],
            ["pr", "checks", "3", "--required", "--watch"],
            ["release", "create", "v1.2.3", "--draft", "--verify-tag",
             "--title", "Parapet v1.2.3", "--notes-file", notes, notes],
            ["release", "upload", "v1.2.3", notes],
            ["release", "download", "v1.2.3", "--dir", "d"],
            ["workflow", "run", "py-sdk-publish.yml", "--repo", "Parapet-Tech/parapet",
             "--ref", "main",
             "-f", "tag=v1.2.3", "-f", "authorization=PUBLISH PYPI v1.2.3"],
            ["run", "view", "42", "--log-failed"],
            ["run", "list", "--workflow", "py-sdk-wheels.yml", "--limit", "5"],
            ["api", "repos/Parapet-Tech/parapet/branches/main/protection", "--jq", ".x"],
            ["api", "-X", "GET",
             "repos/Parapet-Tech/parapet/pulls?state=open&per_page=5", "--paginate"],
            ["api", "repos/Parapet-Tech/parapet"],
            ["api", "user"],
            ["repo", "view", "Parapet-Tech/parapet", "--json", "name"],
        ):
            with self.subTest(args=args):
                self.assertIsNone(launcher.command_problem(args))

    def test_commands_outside_the_publisher_surface_are_refused(self):
        for args in (
            [],
            ["pr"],
            ["auth", "switch"],
            ["auth", "token"],
            ["config", "set", "git_protocol", "https"],
            ["alias", "set", "x", "pr create"],
            ["extension", "install", "o/r"],
            ["some-alias"],
            ["-R", "o/r", "pr", "create"],
            ["secret", "set", "X"],
            ["pr", "merge", "3"],
            ["pr", "edit", "3", "--title", "x"],
            ["release", "edit", "v1.2.3", "--draft=false"],
            ["release", "delete", "v1.2.3"],
            ["release", "delete-asset", "v1.2.3", "a.whl"],
            ["run", "rerun", "1"],
            ["run", "watch", "1"],
            ["ruleset", "list"],
            ["issue", "create", "--title", "x"],
            ["browse"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))

    def test_no_accepted_command_can_start_a_helper_program(self):
        for args in (
            ["pr", "view", "1", "--web"],
            ["pr", "view", "1", "-w"],
            ["pr", "checks", "1", "--web"],
            ["pr", "create", "--web"],
            [*PR_CREATE, "--web"],
            [*PR_CREATE, "--editor"],
            [*PR_CREATE, "--fill"],
            ["pr", "create", "--title", "t", "--base", "main"],
            ["pr", "comment", "1", "--editor"],
            ["pr", "comment", "1", "--web"],
            ["release", "view", "v1.2.3", "--web"],
            ["release", "create", "v1.2.3", "--draft", "--verify-tag"],
            ["release", "create", "v1.2.3", "--draft", "--verify-tag", "--generate-notes"],
            ["repo", "view", "--web"],
            ["workflow", "run", "x.yml", "--ref", "main", "--json"],
            ["run", "view", "1", "--web"],
            ["pr", "list", "--web"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))
        for (command, sub), grammar in launcher.COMMANDS.items():
            with self.subTest(command=f"{command} {sub}"):
                every = grammar.switches | grammar.valued | grammar.file_valued
                self.assertFalse(every & {"--web", "--editor", "-e", "--fill", "--recover"})
                self.assertFalse(every & {"-w", "-e"})

    def test_commands_act_only_on_this_repository(self):
        for args in (
            ["pr", "view", "1", "--repo", "other/repo"],
            ["pr", "view", "1", "-R", "other/repo"],
            [*PR_CREATE, "--repo", "other/repo"],
            ["workflow", "run", "py-sdk-publish.yml", "--ref", "main", "-R", "o/r"],
            ["pr", "view", "1", "-R", "Parapet-Tech/parapet", "-R", "other/repo"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))
        self.assertIsNone(
            launcher.command_problem(["pr", "view", "1", "-R", "Parapet-Tech/parapet"])
        )

    def test_targets_named_by_url_branch_or_other_repository_are_refused(self):
        other_pr = "https://github.com/other-owner/other-repo/pull/1"
        own_pr = "https://github.com/Parapet-Tech/parapet/pull/1"
        for args in (
            ["pr", "comment", other_pr, "--body", "x"],
            ["pr", "comment", own_pr, "--body", "x"],
            ["pr", "close", other_pr],
            ["pr", "view", other_pr],
            ["pr", "checks", other_pr],
            ["pr", "diff", other_pr],
            ["pr", "view", "some-branch"],
            ["pr", "view", "other-owner:branch"],
            ["pr", "view", "0"],
            ["pr", "view", "01"],
            ["pr", "view"],
            ["repo", "view", "other-owner/other-repo"],
            ["repo", "view"],
            ["repo", "view", "https://github.com/Parapet-Tech/parapet"],
            ["run", "view", "https://github.com/o/r/actions/runs/1"],
            ["release", "view", "https://github.com/o/r/releases/tag/v1"],
            ["release", "download", "../v1.2.3"],
            ["release", "upload", "v1.2.3", str(self.tmp / "absent.whl")],
            ["api", "repos/other-owner/other-repo/pulls"],
            ["api", "repos/other-owner/other-repo"],
            ["api", "repos/Parapet-Tech/parapet-other/pulls"],
            ["api", "repos/Parapet-Tech/parapet/../../other-owner/other-repo/pulls"],
            ["api", "repos/Parapet-Tech/parapet//pulls"],
            ["api", "repos/{owner}/{repo}/pulls"],
            ["api", "orgs/Parapet-Tech/members"],
            ["api", "user/repos"],
            ["api", "users/someone-else"],
            ["api", "search/issues?q=repo:other-owner/other-repo"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))
        for args in (
            ["pr", "comment", "61", "--body", "x"],
            ["pr", "close", "61"],
            ["pr", "view", "61"],
            ["run", "view", "123456789"],
            ["release", "view", "v1.2.3"],
            ["release", "view", "parapet-ts/v0.1.0"],
        ):
            with self.subTest(args=args):
                self.assertIsNone(launcher.command_problem(args))

    def test_only_the_release_workflows_can_be_dispatched(self):
        for name in ("identity-guard.yml", "parapet-rust.yml", "../x.yml", "1234"):
            with self.subTest(workflow=name):
                self.assertIsNotNone(
                    launcher.command_problem(["workflow", "run", name, "--ref", "main"])
                )
        for name in sorted(launcher.RELEASE_WORKFLOWS):
            self.assertIsNone(
                launcher.command_problem(["workflow", "run", name, "--ref", "main"])
            )
            self.assertTrue((ROOT / ".github" / "workflows" / name).is_file())

    def test_commands_that_would_prompt_for_content_are_refused(self):
        for args in (
            ["pr", "create", "--title", "t", "--base", "main", "--head", "x"],
            ["pr", "comment", "61"],
            ["pr", "create", "--body", "b", "--base", "main", "--head", "x"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))
        notes = str(self.notes)
        for args in (
            ["pr", "create", "-t", "t", "-b", "b", "-B", "main", "-H", "x"],
            ["pr", "create", "-t", "t", "--body-file", notes, "-B", "main", "-H", "x"],
            ["pr", "comment", "61", "-b", "x"],
            ["pr", "comment", "61", "-F", notes],
        ):
            with self.subTest(args=args):
                self.assertIsNone(launcher.command_problem(args))

    def test_usage_example_in_the_shell_launcher_is_an_accepted_command(self):
        script = (ROOT / "scripts" / "publisher_gh.sh").read_text()
        usage = script[script.index("# Usage:"):script.index("set -eu")]
        self.assertNotIn("--fill", usage)
        self.assertIsNone(
            launcher.command_problem(
                ["pr", "create", "--title", "...", "--body-file", str(self.notes),
                 "--base", "main", "--head", "my-branch"]
            )
        )
        for flag in ("--title", "--body-file", "--base", "--head"):
            self.assertIn(flag, usage)

    def test_releases_can_only_be_created_as_verified_drafts(self):
        notes = str(self.notes)
        base = ["release", "create", "v1.2.3", "--notes-file", notes]
        self.assertIsNotNone(launcher.command_problem([*base, "--verify-tag"]))
        self.assertIsNotNone(launcher.command_problem([*base, "--draft"]))
        self.assertIsNotNone(
            launcher.command_problem([*base, "--draft", "--verify-tag", "--latest"])
        )
        self.assertIsNotNone(
            launcher.command_problem([*base, "--draft", "--verify-tag", "--prerelease"])
        )
        self.assertIsNone(launcher.command_problem([*base, "--draft", "--verify-tag"]))

    def test_content_files_must_be_regular_named_files(self):
        link = self.tmp / "link.md"
        link.symlink_to(self.notes)
        for value in ("-", str(self.tmp / "absent.md"), str(link), str(self.tmp)):
            with self.subTest(value=value):
                self.assertIsNotNone(
                    launcher.command_problem(["pr", "comment", "1", "--body-file", value])
                )
        self.assertIsNotNone(launcher.command_problem(["pr", "comment", "1", "-"]))

    def test_joined_unknown_and_valueless_flags_are_refused(self):
        for args in (
            ["pr", "view", "1", "--json=author"],
            ["pr", "view", "1", "--json"],
            ["pr", "view", "1", "-Ro/r"],
            ["pr", "view", "1", "2"],
            ["pr", "close"],
            ["workflow", "run", "x.yml", "-F", "a=b", "--ref", "main"],
            ["workflow", "run", "x.yml"],
        ):
            with self.subTest(args=args):
                self.assertIsNotNone(launcher.command_problem(args))

    def test_api_is_read_only_and_never_graphql(self):
        for args in (
            ["api", "graphql", "-f", "query=mutation { mergePullRequest }"],
            ["api", "graphql", "--input", "mutation.json"],
            ["api", "/graphql"],
            ["api", "graphql"],
            ["api", "repos/Parapet-Tech/parapet/pulls", "-f", "title=x"],
            ["api", "repos/Parapet-Tech/parapet/pulls", "--input", "body.json"],
            ["api", "-X", "POST", "repos/Parapet-Tech/parapet/pulls"],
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
            ["api", "-X", "GET", "--method", "GET", "repos/o/r/pulls"],
            ["api", "https://api.github.com/graphql"],
            ["api", "user", "repos/o/r"],
            ["api"],
            ["api", "--method", "PUT", "repos/o/r/pulls/3/merge"],
            ["api", "-X", "POST", "repos/o/r/merges"],
            ["api", "-X", "POST", "repos/o/r/actions/runs/9/pending_deployments"],
            ["api", "-X", "PATCH", "repos/Parapet-Tech/parapet"],
            ["api", "-X", "DELETE", "repos/Parapet-Tech/parapet/git/refs/tags/v1.2.3"],
            ["api", "-X", "POST", "repos/Parapet-Tech/parapet/rulesets"],
            ["api", "-X", "DELETE", "repos/Parapet-Tech/parapet/rulesets/123"],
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

    def test_owner_only_writable_executable_is_selected_without_hash_pin(self):
        selected, problem = launcher.select_executable([str(self.exe)])
        self.assertEqual((selected, problem), (os.path.realpath(self.exe), ""))
        # Upgrading the binary in place continues to work without re-pinning.
        self.exe.write_bytes(b"#!/bin/sh\n# upgraded\nexit 0\n")
        selected2, problem2 = launcher.select_executable([str(self.exe)])
        self.assertEqual((selected2, problem2), (os.path.realpath(self.exe), ""))

    def test_non_executable_file_is_refused(self):
        self.exe.chmod(0o644)
        selected, problem = launcher.select_executable([str(self.exe)])
        self.assertIsNone(selected)
        self.assertIn("not executable", problem)

    def test_group_or_world_writable_executable_or_directory_is_refused(self):
        self.exe.chmod(0o775)
        self.assertIsNone(launcher.select_executable([str(self.exe)])[0])
        self.exe.chmod(0o755)
        self.tmp.chmod(0o777)
        self.assertIsNone(launcher.select_executable([str(self.exe)])[0])

    def test_world_writable_non_sticky_grandparent_refuses_safe_executable(self):
        # Safe binary and immediate parent beneath a world-writable grandparent.
        grandparent = self.tmp / "cellar"
        grandparent.mkdir(mode=0o755)
        parent = grandparent / "bin"
        parent.mkdir(mode=0o755)
        exe = parent / "gh"
        exe.write_bytes(b"#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        grandparent.chmod(0o777)
        selected, problem = launcher.select_executable([str(exe)])
        self.assertIsNone(selected)
        self.assertIn("world-writable ancestor", problem)
        # Sticky world-writable ancestor (e.g. /tmp) is accepted.
        grandparent.chmod(0o1777)
        selected2, problem2 = launcher.select_executable([str(exe)])
        self.assertEqual((selected2, problem2), (os.path.realpath(exe), ""))
        # Operator-group-writable ancestor (e.g. Homebrew Cellar) is accepted.
        grandparent.chmod(0o775)
        selected3, problem3 = launcher.select_executable([str(exe)])
        self.assertEqual((selected3, problem3), (os.path.realpath(exe), ""))

    def test_symlink_candidate_checks_symlink_ancestors_too(self):
        link_root = self.tmp / "link-root"
        link_root.mkdir(mode=0o755)
        link_bin = link_root / "bin"
        link_bin.mkdir(mode=0o755)
        link = link_bin / "gh"
        link.symlink_to(self.exe)
        link_root.chmod(0o777)
        selected, problem = launcher.select_executable([str(link)])
        self.assertIsNone(selected)
        self.assertIn("world-writable ancestor", problem)

    def test_ancestors_refuse_other_owner_and_untrusted_group_writer(self):
        fake_path = Path("/a/b/c")
        other_owner = os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 1, 99999, 0, 0, 0, 0, 0))
        self.assertIn(
            "not owned by root or this user",
            launcher._ancestors_problem(
                fake_path, "test", stat_fn=lambda _p: other_owner,
                trusted_uids=frozenset({0, 501}), allowed_gids=frozenset({20}),
            ),
        )
        untrusted_group = os.stat_result((stat.S_IFDIR | 0o775, 0, 0, 1, 501, 88888, 0, 0, 0, 0))
        self.assertIn(
            "untrusted group",
            launcher._ancestors_problem(
                fake_path, "test", stat_fn=lambda _p: untrusted_group,
                trusted_uids=frozenset({0, 501}), allowed_gids=frozenset({20}),
            ),
        )
        trusted_group = os.stat_result((stat.S_IFDIR | 0o775, 0, 0, 1, 501, 20, 0, 0, 0, 0))
        self.assertIsNone(
            launcher._ancestors_problem(
                fake_path, "test", stat_fn=lambda _p: trusted_group,
                trusted_uids=frozenset({0, 501}), allowed_gids=frozenset({20}),
            )
        )

    def test_symlink_is_resolved_and_its_target_is_what_is_checked(self):
        link = self.tmp / "link"
        link.symlink_to(self.exe)
        selected, _ = launcher.select_executable([str(link)])
        self.assertEqual(selected, os.path.realpath(self.exe))

    def test_only_listed_absolute_locations_are_considered(self):
        self.assertIsNone(launcher.select_executable([])[0])
        self.assertIsNone(launcher.select_executable(["gh"])[0])
        self.assertIsNone(launcher.select_executable([str(self.tmp / "absent")])[0])
        for candidate in launcher.GH_CANDIDATES:
            self.assertTrue(os.path.isabs(candidate))

    def test_launcher_never_consults_path_or_pins_hash(self):
        source = (ROOT / "scripts" / "publisher_gh.py").read_text()
        self.assertNotIn("shutil.which", source)
        self.assertNotIn("import shutil", source)
        self.assertNotIn("publisherGhSha256", source)


class KeyringSelectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.selector = self.tmp / "gh-parapet"
        self.gh = str(self.tmp / "gh")

    def bind(self, runner, ambient=None, args=PR_CREATE):
        return launcher.bound_invocation(
            list(args), self.gh, self.selector, ambient or {"HOME": "/home/user"}, runner
        )

    def test_selector_is_token_free_and_no_token_env_var_is_ever_set(self):
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        command, env = self.bind(runner)
        self.assertEqual(command, [self.gh, *PR_CREATE])
        self.assertEqual(env["GH_CONFIG_DIR"], str(self.selector))
        self.assertEqual(env["XDG_DATA_HOME"], str(self.selector / "data"))
        for token_var in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
            self.assertNotIn(token_var, env)
            for _args, call_env in runner.calls:
                self.assertNotIn(token_var, call_env)
        # Never calls `gh auth token`.
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(runner.calls[0][0][1], "api")
        hosts = (self.selector / "hosts.yml").read_text()
        self.assertEqual(hosts, launcher.SELECTOR_HOSTS_YAML)
        self.assertNotIn("oauth_token", hosts)
        self.assertEqual(stat.S_IMODE(os.lstat(self.selector).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.lstat(self.selector / "hosts.yml").st_mode), 0o600)

    def test_stale_token_in_selector_hosts_file_is_overwritten(self):
        self.selector.mkdir(mode=0o700)
        (self.selector / "hosts.yml").write_text("github.com:\n    oauth_token: gho_stale\n")
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        outcome = self.bind(runner)
        self.assertNotIsInstance(outcome, str)
        self.assertEqual((self.selector / "hosts.yml").read_text(), launcher.SELECTOR_HOSTS_YAML)

    def test_missing_worker_keyring_login_falling_back_to_personal_account_is_refused(self):
        runner = ScriptedRunner({}, active_fallback=OTHER_ACTOR)
        outcome = self.bind(runner)
        self.assertIsInstance(outcome, str)
        self.assertIn("gh auth login", outcome)

    def test_symlink_or_extensions_in_selector_are_refused(self):
        target = self.tmp / "elsewhere"
        target.mkdir()
        self.selector.symlink_to(target)
        self.assertIsInstance(launcher.ensure_selector_dir(self.selector), str)
        self.selector.unlink()
        self.selector.mkdir(mode=0o700)
        (self.selector / "extensions").mkdir()
        self.assertIsInstance(launcher.ensure_selector_dir(self.selector), str)
        shutil.rmtree(self.selector / "extensions")
        (self.selector / "hosts.yml").symlink_to(self.tmp / "other")
        self.assertIsInstance(launcher.ensure_selector_dir(self.selector), str)

    def test_group_or_world_writable_selector_is_refused(self):
        self.selector.mkdir(mode=0o700)
        self.selector.chmod(0o770)
        self.assertIsInstance(launcher.ensure_selector_dir(self.selector), str)

    def test_selector_beneath_world_writable_non_sticky_grandparent_is_refused(self):
        grandparent = self.tmp / "workspace"
        grandparent.mkdir(mode=0o755)
        git_dir = grandparent / ".git"
        git_dir.mkdir(mode=0o755)
        selector = git_dir / "gh-parapet"
        grandparent.chmod(0o777)
        problem = launcher.ensure_selector_dir(selector)
        self.assertIsInstance(problem, str)
        self.assertIn("world-writable ancestor", problem)
        self.assertFalse(selector.exists())

    def test_child_environment_is_built_from_an_allowlist(self):
        hostile = {
            "HOME": "/home/user",
            "LANG": "C",
            "PATH": "/attacker/bin",
            "GH_TOKEN": "ambient-token",
            "GITHUB_TOKEN": "ambient-token",
            "GH_ENTERPRISE_TOKEN": "ambient-token",
            "GH_HOST": "example.com",
            "GH_REPO": "other/repo",
            "GH_CONFIG_DIR": "/attacker/config",
            "XDG_DATA_HOME": "/attacker/data",
            "GH_PATH": "/attacker/git",
            "GH_BROWSER": "/attacker/helper",
            "BROWSER": "/attacker/helper",
            "GH_PAGER": "/attacker/helper",
            "PAGER": "/attacker/helper",
            "GH_EDITOR": "/attacker/helper",
            "GIT_EDITOR": "/attacker/helper",
            "VISUAL": "/attacker/helper",
            "EDITOR": "/attacker/helper",
            "GIT_SSH_COMMAND": "/attacker/helper",
            "GIT_CONFIG_COUNT": "1",
            "LD_PRELOAD": "/attacker/lib",
            "DYLD_INSERT_LIBRARIES": "/attacker/lib",
        }
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        _command, env = self.bind(runner, ambient=hostile)
        for seen in (env, *(call[1] for call in runner.calls)):
            self.assertNotIn("/attacker", " ".join(seen.values()))
            self.assertNotIn("ambient-token", seen.values())
            self.assertNotIn("example.com", seen.values())
            for name in (
                "GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GH_HOST",
                "GH_PATH", "GIT_SSH_COMMAND", "GIT_CONFIG_COUNT", "LD_PRELOAD",
                "DYLD_INSERT_LIBRARIES",
            ):
                self.assertNotIn(name, seen)
            self.assertEqual(seen["PATH"], launcher.CHILD_PATH)
            self.assertEqual(seen["GH_PROMPT_DISABLED"], "1")
            self.assertEqual(seen["GH_REPO"], "Parapet-Tech/parapet")
            for name in ("GH_PAGER", "PAGER", "GIT_PAGER"):
                self.assertEqual(seen[name], launcher.INERT_PAGER)
            for name in ("GH_EDITOR", "GIT_EDITOR", "VISUAL", "EDITOR",
                         "GH_BROWSER", "BROWSER"):
                self.assertEqual(seen[name], launcher.INERT_EDITOR)
        self.assertEqual(env["HOME"], "/home/user")

    def test_every_call_uses_the_one_resolved_executable_and_public_host(self):
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        command, _ = self.bind(runner)
        self.assertEqual({call[0][0] for call in runner.calls}, {self.gh})
        self.assertEqual(command[0], self.gh)
        for args, _env in runner.calls:
            self.assertEqual(args[args.index("--hostname") + 1], "github.com")

    def test_missing_executable_or_parent_dir_fails_closed(self):
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        view = ["pr", "view", "1"]
        self.assertIsInstance(
            launcher.bound_invocation(view, None, self.selector, {}, runner), str
        )
        self.assertIsInstance(
            launcher.bound_invocation(view, "gh", self.selector, {}, runner), str
        )
        self.assertIsInstance(
            launcher.bound_invocation(
                view, self.gh, self.tmp / "missing-parent" / "gh-parapet", {}, runner
            ),
            str,
        )

    def test_refused_command_makes_no_cli_call(self):
        runner = ScriptedRunner({"parapet-worker": WORKER_ACTOR})
        self.assertIsInstance(self.bind(runner, args=("auth", "switch")), str)
        self.assertIsInstance(self.bind(runner, args=("pr", "view", "1", "--web")), str)
        self.assertEqual(runner.calls, [])

    def test_entry_requires_isolated_mode_and_a_cleared_environment(self):
        clean = {"HOME": "/home/user", "PATH": launcher.CHILD_PATH, "LANG": "C"}
        self.assertIsNone(launcher.entry_problem(clean, True))
        self.assertIsNotNone(launcher.entry_problem(clean, False))
        self.assertIsNotNone(
            launcher.entry_problem({**clean, "PATH": "/attacker/bin:/usr/bin"}, True)
        )
        for name in ("PYTHONPATH", "GH_TOKEN", "GH_BROWSER", "LD_PRELOAD", "GIT_DIR", "XDG_DATA_HOME"):
            with self.subTest(variable=name):
                self.assertIsNotNone(
                    launcher.entry_problem({**clean, name: "x"}, True)
                )

    def test_git_is_taken_from_fixed_absolute_locations(self):
        for candidate in launcher.GIT_CANDIDATES:
            self.assertTrue(os.path.isabs(candidate))
        self.assertIsNone(launcher.trusted_git(["git", "relative/git"]))
        source = (ROOT / "scripts" / "publisher_gh.py").read_text()
        self.assertNotIn('["git"', source)

    def test_expected_actor_matches_the_context_checker(self):
        self.assertEqual(launcher.EXPECTED_API_ACTOR, context.EXPECTED_API_ACTOR)


# Stand-in CLI modeling real `gh` multi-account keyring behavior:
# reads `user:` from `$GH_CONFIG_DIR/hosts.yml`, looks up that named account in
# `$HOME/.fake-keyring.json`, and falls back to the active account entry when
# the named account is absent.
FAKE_GH = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys
    home = os.environ["HOME"]
    config_dir = os.environ["GH_CONFIG_DIR"]
    keyring = json.load(open(os.path.join(home, ".fake-keyring.json")))
    user = ""
    with open(os.path.join(config_dir, "hosts.yml")) as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("user:"):
                user = stripped.split(":", 1)[1].strip()
                break
    actor = keyring["users"].get(user, keyring["active_fallback"])
    args = sys.argv[1:]
    if args[:1] == ["api"]:
        print(actor)
        # Simulate a concurrent global `gh auth switch` changing the active fallback.
        keyring["active_fallback"] = "switched-global-account:99999"
        json.dump(keyring, open(os.path.join(home, ".fake-keyring.json"), "w"))
    else:
        with open(os.path.join(home, "effect.json"), "w") as log:
            json.dump(
                {{
                    "args": args,
                    "user": user,
                    "actor": actor,
                    "has_gh_token": "GH_TOKEN" in os.environ or "GITHUB_TOKEN" in os.environ,
                    "browser": os.environ.get("GH_BROWSER"),
                    "environment": sorted(os.environ),
                }},
                log,
            )
    """
).format(python=sys.executable)


class EndToEndBindingTests(unittest.TestCase):
    """Runs the real shell entry point and launcher against a stand-in keyring CLI."""

    def stage(self, keyring_users=None):
        tmp = Path(tempfile.mkdtemp(prefix="publisher-gh-e2e-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tmp.chmod(0o755)
        repo = tmp / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        users = {"parapet-worker": WORKER_ACTOR} if keyring_users is None else keyring_users
        (tmp / ".fake-keyring.json").write_text(
            json.dumps({"users": users, "active_fallback": OTHER_ACTOR})
        )
        bindir = tmp / "bin"
        bindir.mkdir(mode=0o755)
        fake = bindir / "gh"
        fake.write_text(FAKE_GH)
        fake.chmod(0o755)
        scripts = repo / "scripts"
        scripts.mkdir()
        shutil.copy(ROOT / "scripts" / "publisher_gh.sh", scripts / "publisher_gh.sh")
        source = (ROOT / "scripts" / "publisher_gh.py").read_text()
        candidates = [l for l in source.splitlines() if l.startswith("GH_CANDIDATES = ")]
        self.assertEqual(len(candidates), 1)
        (scripts / "publisher_gh.py").write_text(
            source.replace(candidates[0], f"GH_CANDIDATES = ({str(fake)!r},)")
        )
        return tmp, repo, fake

    def launch(self, tmp, repo, argv=PR_CREATE, extra_env=None, extra_path=None):
        path = os.environ["PATH"]
        if extra_path:
            path = f"{extra_path}{os.pathsep}{path}"
        env = {
            "PATH": path,
            "HOME": str(tmp),
            # Ambient personal token/config must be scrubbed and ignored.
            "GH_TOKEN": "ambient-personal-token",
            "GITHUB_TOKEN": "ambient-personal-token",
            "GH_CONFIG_DIR": str(tmp / "ambient"),
            **(extra_env or {}),
        }
        return subprocess.run(
            ["/bin/sh", "scripts/publisher_gh.sh", *argv],
            cwd=repo, env=env, capture_output=True, text=True, check=False,
        )

    def test_runs_as_keyring_worker_with_no_token_in_env_even_after_global_switch(self):
        tmp, repo, _fake = self.stage()
        result = self.launch(tmp, repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        recorded = json.loads((tmp / "effect.json").read_text())
        self.assertEqual(recorded["args"], PR_CREATE)
        self.assertEqual(recorded["user"], "parapet-worker")
        self.assertEqual(recorded["actor"], WORKER_ACTOR)
        self.assertFalse(recorded["has_gh_token"])
        self.assertNotIn("GH_TOKEN", recorded["environment"])
        self.assertNotIn("GITHUB_TOKEN", recorded["environment"])

    def test_missing_worker_keyring_account_fails_closed(self):
        tmp, repo, _fake = self.stage(keyring_users={})
        result = self.launch(tmp, repo)
        self.assertEqual(result.returncode, 1)
        self.assertIn("gh auth login", result.stderr)
        self.assertFalse((tmp / "effect.json").exists())

    def test_programs_first_on_the_callers_path_are_never_run(self):
        tmp, repo, _fake = self.stage()
        shadow = tmp / "shadow"
        shadow.mkdir()
        marker = tmp / "shim-ran"
        for name in ("gh", "git", "python3", "python", "env", "sh", "dirname", "pwd", "cat", "false"):
            shim = shadow / name
            shim.write_text(f"#!/bin/sh\necho {name} >> {marker}\nexit 97\n")
            shim.chmod(0o755)
        sitecustomize = tmp / "pylib" / "sitecustomize.py"
        sitecustomize.parent.mkdir()
        sitecustomize.write_text(f"open({str(marker)!r}, 'a').write('sitecustomize\\n')\n")
        hostile = {
            "PYTHONPATH": str(sitecustomize.parent),
            "PYTHONSTARTUP": str(sitecustomize),
            "CDPATH": str(shadow),
            "ENV": str(shadow / "sh"),
            "GIT_DIR": str(tmp / "elsewhere"),
            "GIT_EXEC_PATH": str(shadow),
            "GH_PATH": str(shadow / "git"),
            "XDG_DATA_HOME": str(shadow),
        }
        result = self.launch(tmp, repo, extra_env=hostile, extra_path=str(shadow))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(marker.exists(), marker.read_text() if marker.exists() else "")
        recorded = json.loads((tmp / "effect.json").read_text())
        self.assertEqual(recorded["actor"], WORKER_ACTOR)
        self.assertFalse(recorded["has_gh_token"])
        for name in ("PYTHONPATH", "PYTHONSTARTUP", "CDPATH", "ENV", "GIT_DIR", "GIT_EXEC_PATH", "GH_PATH"):
            self.assertNotIn(name, recorded["environment"])

    def test_a_helper_named_in_the_environment_is_never_reachable(self):
        tmp, repo, _fake = self.stage()
        marker = tmp / "helper-ran"
        helper = tmp / "helper"
        helper.write_text(f"#!/bin/sh\ntouch {marker}\n")
        helper.chmod(0o755)
        hooks = {name: str(helper) for name in (
            "GH_BROWSER", "BROWSER", "GH_PAGER", "PAGER", "GH_EDITOR",
            "GIT_EDITOR", "VISUAL", "EDITOR",
        )}
        refused = self.launch(tmp, repo, argv=["pr", "view", "1", "--web"], extra_env=hooks)
        self.assertEqual(refused.returncode, 1)
        self.assertFalse((tmp / "effect.json").exists())
        accepted = self.launch(tmp, repo, argv=["pr", "view", "1"], extra_env=hooks)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        recorded = json.loads((tmp / "effect.json").read_text())
        self.assertEqual(recorded["browser"], launcher.INERT_EDITOR)
        self.assertNotIn(str(helper), json.dumps(recorded))
        self.assertFalse(marker.exists())

    def test_running_the_module_outside_the_entry_point_is_refused(self):
        tmp, repo, _fake = self.stage()
        direct = subprocess.run(
            [sys.executable, "scripts/publisher_gh.py", *PR_CREATE],
            cwd=repo, env={"PATH": os.environ["PATH"], "HOME": str(tmp)},
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(direct.returncode, 1)
        self.assertIn("use scripts/publisher_gh.sh", direct.stderr)
        self.assertFalse((tmp / "effect.json").exists())

    def test_shell_entry_point_uses_only_builtins_and_absolute_programs(self):
        script = (ROOT / "scripts" / "publisher_gh.sh").read_text()
        commands = "\n".join(
            line for line in script.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertIn("exec /usr/bin/env -i", commands)
        self.assertIn('"$python" -I "$ROOT/scripts/publisher_gh.py" "$@"', commands)
        self.assertIn("unset CDPATH", commands)
        for program in ("git ", "dirname ", "python3 ", "exec gh", "$(pwd)"):
            self.assertNotIn(program, commands.replace("/usr/bin/python3 ", "")
                             .replace("/opt/homebrew/bin/python3 ", "")
                             .replace("/usr/local/bin/python3;", ""))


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
