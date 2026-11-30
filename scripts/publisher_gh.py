#!/usr/bin/env python3
"""Run one GitHub CLI command bound to the verified publisher token.

The CLI authenticates separately from git's SSH transport, and its stored
login can change between two invocations. Checking the account and then
running the command as a second, independently authenticated process is an
observation, not a binding. This launcher therefore:

1. takes the CLI executable only from a fixed list of install locations
   (never from PATH), requires it to be a regular file that only its owner
   can write, and requires its SHA-256 to equal the digest the operator
   pinned for this clone (`git config --local parapet.publisherGhSha256`);
2. reads one token from the clone's isolated publisher profile
   (`<git-common-dir>/gh-parapet`), ignoring the ambient login and any token
   or host override in the environment;
3. asks the API who that exact token is and requires the publisher account by
   login and numeric ID;
4. replaces itself with the requested command, passing that same token as
   GH_TOKEN, which the CLI prefers over every stored credential.

Only an allowlist of built-in commands is accepted, so aliases, extensions
and credential or configuration commands cannot run between the check and the
effect. `api` is not a general escape hatch: it accepts GET requests with no
request body, never GraphQL, and otherwise only the exact method and endpoint
pairs listed in API_WRITE_SCHEMAS. Merging and approving a deployment are
therefore unreachable here on purpose: landing is `scripts/merge_pr_local.sh`,
and environment approval belongs to a human reviewer.

Limits. This binds the actor for commands sent through it, on a machine where
the pinned executable and this clone's git config are not attacker-writable.
A process running as the same OS user can rewrite either, and can call any
CLI directly with any credential it can read. Making wrong attribution
impossible therefore also requires that no credential for another account is
readable from the publisher's environment (a separate OS user, session or
container for the publisher).
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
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
# Operator-managed install locations. PATH is never consulted.
GH_CANDIDATES = ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", "/usr/bin/gh")
GH_PIN_CONFIG = "parapet.publisherGhSha256"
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
# `api` reads: flags that cannot change the method or add a request body.
API_READ_FLAGS_WITH_VALUE = frozenset({"--jq", "-q", "--template", "-t", "--cache"})
API_READ_FLAGS = frozenset({"--paginate", "--slurp", "--include", "-i", "--silent"})
# `api` writes: exact method and endpoint pairs, each with a JSON body file.
# These are the one-time repository settings RELEASING.md requires.
API_WRITE_SCHEMAS = (
    ("POST", re.compile(r"repos/Parapet-Tech/parapet/rulesets")),
    ("DELETE", re.compile(r"repos/Parapet-Tech/parapet/rulesets/[0-9]+")),
)
API_ENDPOINT_RE = re.compile(r"[A-Za-z0-9_.\-/{}]+(?:\?[A-Za-z0-9_.\-=&%+,:]*)?")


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
        return api_problem(args[1:])
    if len(args) < 2 or args[1] not in subcommands:
        shown = args[1] if len(args) > 1 else ""
        return f"`{command} {shown}`".rstrip() + " is not an allowed publisher command"
    return None


def api_problem(args: Sequence[str]) -> str | None:
    """Accept a body-less GET, or one exact write schema; nothing else."""
    method = "GET"
    method_given = False
    body_file: str | None = None
    endpoints: list[str] = []
    index = 0
    while index < len(args):
        argument = args[index]
        if argument in ("-X", "--method", "--input") or argument in API_READ_FLAGS_WITH_VALUE:
            if index + 1 >= len(args):
                return f"`api` flag {argument} has no value"
            value = args[index + 1]
            if argument in ("-X", "--method"):
                if method_given:
                    return "`api` method given more than once"
                method, method_given = value.upper(), True
            elif argument == "--input":
                if body_file is not None or value == "-":
                    return "`api` body must be one named file"
                body_file = value
            index += 2
        elif argument in API_READ_FLAGS:
            index += 1
        elif argument.startswith("-"):
            return f"`api` flag {argument.split('=', 1)[0]} is not allowed"
        else:
            endpoints.append(argument)
            index += 1
    if len(endpoints) != 1:
        return "`api` takes exactly one endpoint"
    endpoint = endpoints[0].lstrip("/")
    if not API_ENDPOINT_RE.fullmatch(endpoint):
        return "`api` endpoint is not a plain repository path"
    path = endpoint.split("?", 1)[0]
    if path == "graphql" or path.startswith("graphql/"):
        return "GraphQL is not available through the publisher CLI"
    if method == "GET":
        if body_file is not None:
            return "`api` GET takes no request body"
        return None
    for allowed_method, pattern in API_WRITE_SCHEMAS:
        if method == allowed_method and pattern.fullmatch(endpoint):
            if (body_file is None) != (method == "DELETE"):
                return f"`api` {method} {endpoint} has the wrong request body"
            return None
    return f"`api` {method} {path} is not an allowed publisher request"


def executable_problem(path: str, pinned_sha256: str) -> str | None:
    """Require a regular, owner-only-writable file with the pinned digest."""
    if not re.fullmatch(r"[0-9a-f]{64}", pinned_sha256):
        return (
            "no CLI digest is pinned for this clone; the operator sets "
            f"`git config --local {GH_PIN_CONFIG} <sha256 of the CLI executable>`"
        )
    try:
        resolved = os.path.realpath(path, strict=True)
        for location in (resolved, os.path.dirname(resolved)):
            status = os.stat(location)
            if status.st_uid not in (0, os.geteuid()):
                return "the CLI executable is not owned by root or this user"
            if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return "the CLI executable is writable by other users"
        if not stat.S_ISREG(os.stat(resolved).st_mode):
            return "the CLI executable is not a regular file"
        with open(resolved, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return "the CLI executable cannot be read"
    if digest != pinned_sha256:
        return "the CLI executable does not match the pinned digest"
    return None


def select_executable(
    candidates: Sequence[str], pinned_sha256: str
) -> tuple[str | None, str]:
    """The first installed candidate, fully resolved, or why none qualifies."""
    for candidate in candidates:
        if not os.path.isabs(candidate) or not os.path.exists(candidate):
            continue
        problem = executable_problem(candidate, pinned_sha256)
        if problem:
            return None, problem
        return os.path.realpath(candidate), ""
    return None, "the GitHub CLI executable was not found in a trusted location"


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


def pinned_digest() -> str:
    result = subprocess.run(
        ["git", "config", "--local", "--get", GH_PIN_CONFIG],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def main(argv: Sequence[str], candidates: Sequence[str] = GH_CANDIDATES) -> int:
    problem = command_problem(list(argv))
    gh, executable_refusal = (None, "") if problem else select_executable(
        candidates, pinned_digest()
    )
    if problem or gh is None:
        print(f"publisher gh: REFUSED: {problem or executable_refusal}", file=sys.stderr)
        return 1
    outcome = bound_invocation(
        list(argv), gh, publisher_profile(), os.environ, SubprocessEnvRunner()
    )
    if isinstance(outcome, str):
        print(f"publisher gh: REFUSED: {outcome}", file=sys.stderr)
        return 1
    command, env = outcome
    os.execve(command[0], command, env)
    return 1  # unreachable


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
