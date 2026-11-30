#!/usr/bin/env python3
"""Run one GitHub CLI command bound to the verified publisher token.

The CLI authenticates separately from git's SSH transport, and its stored
login can change between two invocations. Checking the account and then
running the command as a second, independently authenticated process is an
observation, not a binding. This launcher therefore:

1. resolves the CLI executable once and uses that path for every call;
2. reads one token from the clone's isolated publisher profile
   (`<git-common-dir>/gh-parapet`), ignoring the ambient login and any token
   or host override in the environment;
3. asks the API who that exact token is and requires the publisher account by
   login and numeric ID;
4. replaces itself with the requested command, passing that same token as
   GH_TOKEN, which the CLI prefers over every stored credential.

Only an allowlist of built-in commands is accepted, so aliases, extensions
and credential or configuration commands cannot run between the check and the
effect. Merging and approving a deployment are refused here on purpose:
landing is `scripts/merge_pr_local.sh`, and environment approval belongs to a
human reviewer.

This binds the actor for commands sent through it. It cannot stop a process
that calls the CLI directly with some other credential; keep credentials for
other accounts out of the publisher's environment.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Protocol, Sequence


EXPECTED_API_ACTOR = "parapet-worker:319884068"
HOSTNAME = "github.com"
PROFILE_DIRNAME = "gh-parapet"
# Anything here could redirect the CLI to another credential or host.
SCRUBBED_ENVIRONMENT = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
    "GH_HOST",
    "GH_CONFIG_DIR",
)
ALLOWED_COMMANDS: Mapping[str, frozenset[str] | None] = {
    "api": None,
    "pr": frozenset(
        {"create", "comment", "close", "edit", "ready", "reopen",
         "view", "list", "checks", "diff", "status"}
    ),
    "issue": frozenset(
        {"create", "comment", "close", "edit", "reopen", "view", "list", "status"}
    ),
    "release": frozenset(
        {"create", "upload", "edit", "delete-asset", "view", "list", "download"}
    ),
    "workflow": frozenset({"run", "view", "list"}),
    "run": frozenset({"view", "list", "watch", "download"}),
    "repo": frozenset({"view"}),
    "ruleset": frozenset({"view", "list", "check"}),
}
REFUSED_API_PATHS = (
    (re.compile(r"/pulls/[^/\s]+/merge(?:[/?\s]|$)"), "merging through the API"),
    (re.compile(r"/merges(?:[/?\s]|$)"), "merging through the API"),
    (re.compile(r"/merge-upstream(?:[/?\s]|$)"), "merging through the API"),
    (re.compile(r"pending_deployments"), "approving a deployment"),
    (re.compile(r"/deployment_protection_rule(?:[/?\s]|$)"), "approving a deployment"),
)


class EnvRunner(Protocol):
    """Execution boundary: one command, one explicit environment."""

    def run(
        self, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]: ...


class SubprocessEnvRunner:
    def run(
        self, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                list(args), env=dict(env), capture_output=True, text=True, check=False
            )
        except OSError as error:
            return subprocess.CompletedProcess(list(args), 127, "", str(error))


def command_problem(args: Sequence[str]) -> str | None:
    """Accept only allowlisted built-in commands; everything else is refused."""
    if not args:
        return "no command given"
    command = args[0]
    if command not in ALLOWED_COMMANDS:
        return f"`{command}` is not an allowed publisher command"
    subcommands = ALLOWED_COMMANDS[command]
    if subcommands is None:
        for argument in args[1:]:
            for pattern, what in REFUSED_API_PATHS:
                if pattern.search(argument):
                    return f"{what} is not a publisher CLI action"
        return None
    if len(args) < 2 or args[1] not in subcommands:
        shown = args[1] if len(args) > 1 else ""
        return f"`{command} {shown}`".rstrip() + " is not an allowed publisher command"
    return None


def base_environment(
    ambient: Mapping[str, str], profile: Path
) -> dict[str, str]:
    """Ambient environment with every credential selector replaced."""
    env = {k: v for k, v in ambient.items() if k not in SCRUBBED_ENVIRONMENT}
    env["GH_CONFIG_DIR"] = str(profile)
    env["GH_PROMPT_DISABLED"] = "1"
    return env


def read_token(gh: str, env: Mapping[str, str], runner: EnvRunner) -> str | None:
    result = runner.run([gh, "auth", "token", "--hostname", HOSTNAME], env)
    token = result.stdout.strip()
    if result.returncode != 0 or not token or any(c.isspace() for c in token):
        return None
    return token


def token_actor_problem(
    gh: str, token: str, env: Mapping[str, str], runner: EnvRunner
) -> str | None:
    """Require that this exact token is the publisher, by login and numeric ID."""
    probe_env = {**env, "GH_TOKEN": token}
    result = runner.run(
        [gh, "api", "--hostname", HOSTNAME, "user", "--jq", '.login+":"+(.id|tostring)'],
        probe_env,
    )
    if result.returncode != 0 or result.stdout.strip() != EXPECTED_API_ACTOR:
        return "the publisher profile token is not the parapet-worker account"
    return None


def bound_invocation(
    args: Sequence[str],
    gh: str | None,
    profile: Path,
    ambient: Mapping[str, str],
    runner: EnvRunner,
) -> tuple[list[str], dict[str, str]] | str:
    """Return the exact argv and environment to execute, or a refusal."""
    problem = command_problem(args)
    if problem:
        return problem
    if not gh or not os.path.isabs(gh):
        return "the GitHub CLI executable was not found"
    if not profile.is_dir():
        return "this clone has no isolated publisher CLI profile"
    env = base_environment(ambient, profile)
    token = read_token(gh, env, runner)
    if token is None:
        return "the publisher profile holds no usable token"
    problem = token_actor_problem(gh, token, env, runner)
    if problem:
        return problem
    return [gh, *args], {**env, "GH_TOKEN": token}


def publisher_profile() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return Path(os.devnull)
    return Path(result.stdout.strip()) / PROFILE_DIRNAME


def main(argv: Sequence[str]) -> int:
    outcome = bound_invocation(
        list(argv), shutil.which("gh"), publisher_profile(), os.environ,
        SubprocessEnvRunner(),
    )
    if isinstance(outcome, str):
        print(f"publisher gh: REFUSED: {outcome}", file=sys.stderr)
        return 1
    command, env = outcome
    os.execve(command[0], command, env)
    return 1  # unreachable


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
