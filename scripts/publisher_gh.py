#!/usr/bin/python3 -I
"""Run one GitHub CLI command bound to the verified publisher token.

Start it through `scripts/publisher_gh.sh`. That entry point clears the
environment, sets a fixed PATH and starts a fixed interpreter in isolated
mode before any of this code runs; this module refuses to run otherwise.

The CLI authenticates separately from git's SSH transport, and its stored
login can change between two invocations. Checking the account and then
running the command as a second, independently authenticated process is an
observation, not a binding. This launcher therefore:

1. takes the CLI executable only from a fixed list of install locations
   (never from PATH), requires it to be a regular file that only its owner
   can write, and requires its SHA-256 to equal the digest the operator
   pinned for this clone (`git config --local parapet.publisherGhSha256`);
2. reads one token from the clone's isolated publisher profile
   (`<git-common-dir>/gh-parapet`), ignoring the ambient login;
3. asks the API who that exact token is and requires the publisher account by
   login and numeric ID;
4. replaces itself with the requested command, passing that same token as
   GH_TOKEN, which the CLI prefers over every stored credential.

Every program in that chain (interpreter, git, CLI) is named by an absolute
path from a fixed list. Nothing is looked up on the caller's PATH.

Command policy. Each accepted command has an explicit flag grammar (see
COMMANDS). Nothing that makes the CLI start another program or wait for
input is accepted: no browser, editor or pager modes, no aliases or
extensions, no credential or configuration commands, and content always
comes from the command line or a named regular file. Commands act only on
this repository: a pull request or run is named by number and a release by
tag, never by URL, the repository is fixed through GH_REPO, and `api` reads
only this repository's endpoints. The child environment is built from a short allowlist, with
the pager, editor and browser fixed to inert programs. `api` accepts a GET
with no request body and never GraphQL. There is no command here that merges,
approves a deployment, publishes or edits a release, or changes repository
settings: landing is `scripts/merge_pr_local.sh`, publication is the reviewed
workflows, environment approval belongs to a human reviewer, and repository
administration is not a publisher CLI action.

Limits. This binds the actor for commands sent through it, on a machine where
the pinned executable, the fixed program locations, this script and this
clone's git config are not attacker-writable. A process running as the same
OS user can rewrite them, and can call any CLI directly with any credential
it can read. Making wrong attribution impossible therefore also requires that
no credential for another account is readable from the publisher's
environment (a separate OS user, session or container for the publisher).
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence


EXPECTED_API_ACTOR = "parapet-worker:319884068"
REPOSITORY = "Parapet-Tech/parapet"
HOSTNAME = "github.com"
PROFILE_DIRNAME = "gh-parapet"
# Operator-managed install locations. PATH is never consulted.
GH_CANDIDATES = ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", "/usr/bin/gh")
GIT_CANDIDATES = ("/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git")
GH_PIN_CONFIG = "parapet.publisherGhSha256"
# The only ambient variables the entry point passes and the CLI receives.
INHERITED_ENVIRONMENT = ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM")
CHILD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
SELECTOR_PREFIXES = ("PYTHON", "GH_", "GITHUB_", "GIT_", "LD_", "DYLD_", "SSH_")
INERT_PAGER = "cat"
INERT_EDITOR = "false"
RELEASE_WORKFLOWS = frozenset(
    {"py-sdk-wheels.yml", "py-sdk-publish.yml", "github-release-publish.yml"}
)
API_ENDPOINT_RE = re.compile(r"[A-Za-z0-9_.\-/]+(?:\?[A-Za-z0-9_.\-=&%+,:]*)?")
# The only endpoints outside this repository: who the token is.
API_GLOBAL_READS = frozenset({"user", "users/parapet-worker"})
# How a positional argument may name its target. A pull request or run is a
# plain number and a release is a plain tag, so the repository always comes
# from the fixed GH_REPO and never from a URL or an owner/name in the argument.
POSITIONAL_KINDS = {
    "number": re.compile(r"[1-9][0-9]{0,11}"),
    "tag": re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*(?:/[A-Za-z0-9][A-Za-z0-9._\-]*)*"),
    "repository": re.compile(re.escape(REPOSITORY)),
    "workflow": re.compile("|".join(re.escape(name) for name in sorted(RELEASE_WORKFLOWS))),
}


@dataclass(frozen=True)
class Grammar:
    """What one command accepts.

    `required` is a tuple of groups; at least one spelling from every group
    must be present, so a group can name a flag's short and long form or a
    set of alternatives such as body or body file.
    """

    switches: frozenset = frozenset()
    valued: frozenset = frozenset()
    file_valued: frozenset = frozenset()
    required: tuple = ()
    min_positionals: int = 0
    max_positionals: int = 0
    first: str = ""


def _grammar(
    switches: str = "",
    valued: str = "",
    file_valued: str = "",
    required: str = "",
    positionals: tuple = (0, 0),
    first: str = "",
) -> Grammar:
    return Grammar(
        frozenset(switches.split()),
        frozenset(valued.split()),
        frozenset(file_valued.split()),
        tuple(frozenset(group.split("|")) for group in required.split()),
        positionals[0],
        positionals[1],
        first,
    )


_READ = "--json --jq -q --repo -R"
_BODY = "--body|-b|--body-file|-F"
# No entry accepts --web, --editor, a pager flag, or interactive input.
COMMANDS: Mapping[tuple, Grammar] = {
    ("pr", "create"): _grammar(
        switches="--draft -d",
        valued="--title -t --body -b --base -B --head -H --repo -R",
        file_valued="--body-file -F",
        required=f"--title|-t --base|-B --head|-H {_BODY}",
    ),
    ("pr", "comment"): _grammar(
        valued="--body -b --repo -R", file_valued="--body-file -F",
        required=_BODY, positionals=(1, 1), first="number",
    ),
    ("pr", "close"): _grammar(
        valued="--comment -c --repo -R", positionals=(1, 1), first="number"
    ),
    ("pr", "view"): _grammar(
        switches="--comments -c", valued=_READ, positionals=(1, 1), first="number"
    ),
    ("pr", "list"): _grammar(
        valued=_READ + " --state -s --limit -L --head -H --base -B --author -A"
    ),
    ("pr", "checks"): _grammar(
        switches="--required", valued=_READ, positionals=(1, 1), first="number"
    ),
    ("pr", "diff"): _grammar(
        switches="--name-only", valued="--repo -R", positionals=(1, 1), first="number"
    ),
    ("release", "create"): _grammar(
        switches="--draft -d --verify-tag",
        valued="--title -t --target --repo -R",
        file_valued="--notes-file -F",
        required="--draft|-d --verify-tag --notes-file|-F",
        positionals=(1, 16), first="tag",
    ),
    ("release", "upload"): _grammar(
        valued="--repo -R", positionals=(2, 16), first="tag"
    ),
    ("release", "view"): _grammar(valued=_READ, positionals=(1, 1), first="tag"),
    ("release", "list"): _grammar(valued=_READ + " --limit -L"),
    ("release", "download"): _grammar(
        valued="--repo -R --dir -D --pattern -p", positionals=(1, 1), first="tag"
    ),
    ("workflow", "run"): _grammar(
        valued="--repo -R --ref -r --raw-field -f", required="--ref|-r",
        positionals=(1, 1), first="workflow",
    ),
    ("workflow", "list"): _grammar(valued=_READ + " --limit -L"),
    ("run", "view"): _grammar(
        switches="--log --log-failed", valued=_READ + " --job -j --attempt -a",
        positionals=(1, 1), first="number",
    ),
    ("run", "list"): _grammar(
        valued=_READ + " --limit -L --workflow --branch --event --commit"
    ),
    ("run", "download"): _grammar(
        valued="--repo -R --dir -D --name -n --pattern -p", positionals=(1, 1),
        first="number",
    ),
    ("repo", "view"): _grammar(
        valued="--json --jq -q", positionals=(1, 1), first="repository"
    ),
}
API_GRAMMAR = _grammar(
    switches="--paginate --slurp --include -i --silent",
    valued="--jq -q --template -t --cache --method -X",
    positionals=(1, 1),
)


class EnvRunner(Protocol):
    """Execution boundary: one command, one explicit environment."""

    def run(
        self, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess: ...


class SubprocessEnvRunner:
    def run(
        self, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                list(args), env=dict(env), capture_output=True, text=True, check=False
            )
        except OSError as error:
            return subprocess.CompletedProcess(list(args), 127, "", str(error))


def parse_arguments(label: str, args: Sequence[str], grammar: Grammar):
    """Split arguments by the grammar; return (flags, positionals) or a refusal."""
    flags: dict = {}
    positionals: list = []
    index = 0
    while index < len(args):
        argument = args[index]
        index += 1
        if argument == "-":
            return f"`{label}` does not read standard input"
        if not argument.startswith("-"):
            positionals.append(argument)
            continue
        if argument in grammar.switches:
            flags.setdefault(argument, []).append("")
            continue
        if argument in grammar.valued or argument in grammar.file_valued:
            if index >= len(args):
                return f"`{label}` flag {argument} has no value"
            value = args[index]
            index += 1
            if argument in grammar.file_valued and (
                value == "-" or not os.path.isfile(value) or os.path.islink(value)
            ):
                return f"`{label}` flag {argument} must name a regular file"
            flags.setdefault(argument, []).append(value)
            continue
        # Joined forms (--flag=value, -Xvalue) and every unknown flag.
        return f"`{label}` flag {argument.split('=', 1)[0]} is not allowed"
    if not grammar.min_positionals <= len(positionals) <= grammar.max_positionals:
        return f"`{label}` has the wrong number of arguments"
    if grammar.first:
        # The target is named in one plain form; never a URL, a branch, or
        # another repository. Any further positionals are files to attach.
        if not POSITIONAL_KINDS[grammar.first].fullmatch(positionals[0]):
            return f"`{label}` target must be a plain {grammar.first}"
        for attachment in positionals[1:]:
            if not os.path.isfile(attachment) or os.path.islink(attachment):
                return f"`{label}` attachment must be a regular file"
    for group in grammar.required:
        if not group & set(flags):
            return f"`{label}` requires {' or '.join(sorted(group))}"
    for spelling in ("--repo", "-R"):
        if any(value != REPOSITORY for value in flags.get(spelling, [])):
            return f"`{label}` acts only on {REPOSITORY}"
    return flags, positionals


def api_problem(args: Sequence[str]):
    """Accept a GET with no request body on one plain endpoint; nothing else."""
    parsed = parse_arguments("api", args, API_GRAMMAR)
    if isinstance(parsed, str):
        return parsed
    flags, positionals = parsed
    methods = flags.get("--method", []) + flags.get("-X", [])
    if len(methods) > 1 or any(method.upper() != "GET" for method in methods):
        return "`api` accepts only GET through the publisher CLI"
    endpoint = positionals[0].lstrip("/")
    if not API_ENDPOINT_RE.fullmatch(endpoint):
        return "`api` endpoint is not a plain repository path"
    path = endpoint.split("?", 1)[0]
    if path == "graphql" or path.startswith("graphql/"):
        return "GraphQL is not available through the publisher CLI"
    segments = path.split("/")
    if "" in segments or "." in segments or ".." in segments:
        return "`api` endpoint is not a plain repository path"
    own = f"repos/{REPOSITORY}"
    if path not in API_GLOBAL_READS and path != own and not path.startswith(own + "/"):
        return f"`api` reads only {REPOSITORY}"
    return None


def command_problem(args: Sequence[str]):
    """Accept only commands whose every argument fits an explicit grammar."""
    if not args:
        return "no command given"
    if args[0] == "api":
        return api_problem(args[1:])
    if len(args) < 2 or (args[0], args[1]) not in COMMANDS:
        shown = " ".join(args[:2])
        return f"`{shown}` is not an allowed publisher command"
    label = f"{args[0]} {args[1]}"
    parsed = parse_arguments(label, args[2:], COMMANDS[(args[0], args[1])])
    if isinstance(parsed, str):
        return parsed
    return None


def executable_problem(path: str, pinned_sha256: str):
    """Require a regular, owner-only-writable file with the pinned digest."""
    if not re.fullmatch(r"[0-9a-f]{64}", pinned_sha256):
        return (
            "no CLI digest is pinned for this clone; the operator sets "
            f"`git config --local {GH_PIN_CONFIG} <sha256 of the CLI executable>`"
        )
    try:
        resolved = os.path.realpath(path)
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


def select_executable(candidates: Sequence[str], pinned_sha256: str):
    """The first installed candidate, fully resolved, or why none qualifies."""
    for candidate in candidates:
        if not os.path.isabs(candidate) or not os.path.exists(candidate):
            continue
        problem = executable_problem(candidate, pinned_sha256)
        if problem:
            return None, problem
        return os.path.realpath(candidate), ""
    return None, "the GitHub CLI executable was not found in a trusted location"


def base_environment(ambient: Mapping[str, str], profile: Path) -> dict:
    """A minimal environment built from an allowlist, never inherited whole."""
    env = {name: ambient[name] for name in INHERITED_ENVIRONMENT if name in ambient}
    env.update(
        {
            "PATH": CHILD_PATH,
            "GH_CONFIG_DIR": str(profile),
            # Every command targets this repository, whatever the working
            # directory's remotes say.
            "GH_REPO": REPOSITORY,
            "GH_PROMPT_DISABLED": "1",
            "GH_NO_UPDATE_NOTIFIER": "1",
            "GH_PAGER": INERT_PAGER,
            "PAGER": INERT_PAGER,
            "GIT_PAGER": INERT_PAGER,
            "GH_EDITOR": INERT_EDITOR,
            "GIT_EDITOR": INERT_EDITOR,
            "VISUAL": INERT_EDITOR,
            "EDITOR": INERT_EDITOR,
            "GH_BROWSER": INERT_EDITOR,
            "BROWSER": INERT_EDITOR,
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return env


def read_token(gh: str, env: Mapping[str, str], runner: EnvRunner):
    result = runner.run([gh, "auth", "token", "--hostname", HOSTNAME], env)
    token = result.stdout.strip()
    if result.returncode != 0 or not token or any(c.isspace() for c in token):
        return None
    return token


def token_actor_problem(gh: str, token: str, env: Mapping[str, str], runner: EnvRunner):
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
    gh,
    profile: Path,
    ambient: Mapping[str, str],
    runner: EnvRunner,
):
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


def entry_problem(ambient: Mapping[str, str], isolated: bool):
    """Refuse unless started the way scripts/publisher_gh.sh starts it."""
    if not isolated:
        return "the interpreter is not in isolated mode; use scripts/publisher_gh.sh"
    # The entry point passes a fixed PATH and a handful of plain variables.
    # A platform interpreter shim may add toolchain variables of its own, so
    # the test is for the selector families that must never be present.
    unexpected = [name for name in ambient if name.startswith(SELECTOR_PREFIXES)]
    if unexpected or ambient.get("PATH") != CHILD_PATH:
        return "the environment was not cleared; use scripts/publisher_gh.sh"
    return None


def trusted_git(candidates: Sequence[str] = GIT_CANDIDATES):
    for candidate in candidates:
        if os.path.isabs(candidate) and os.path.isfile(candidate):
            return candidate
    return None


def git_value(git, env: Mapping[str, str], *args: str) -> str:
    if git is None:
        return ""
    try:
        result = subprocess.run(
            [git, *args], env=dict(env), capture_output=True, text=True, check=False
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def main(argv: Sequence[str], candidates: Sequence[str] = GH_CANDIDATES) -> int:
    def refuse(reason: str) -> int:
        print(f"publisher gh: REFUSED: {reason}", file=sys.stderr)
        return 1

    problem = entry_problem(os.environ, bool(sys.flags.isolated)) or command_problem(
        list(argv)
    )
    if problem:
        return refuse(problem)
    git = trusted_git()
    git_env = {name: os.environ[name] for name in INHERITED_ENVIRONMENT if name in os.environ}
    git_env["PATH"] = CHILD_PATH
    gh, executable_refusal = select_executable(
        candidates, git_value(git, git_env, "config", "--local", "--get", GH_PIN_CONFIG)
    )
    if gh is None:
        return refuse(executable_refusal)
    common = git_value(git, git_env, "rev-parse", "--path-format=absolute", "--git-common-dir")
    profile = Path(common) / PROFILE_DIRNAME if common else Path(os.devnull)
    outcome = bound_invocation(
        list(argv), gh, profile, os.environ, SubprocessEnvRunner()
    )
    if isinstance(outcome, str):
        return refuse(outcome)
    command, env = outcome
    os.execve(command[0], command, env)
    return 1  # unreachable


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
