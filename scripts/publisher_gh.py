#!/usr/bin/python3 -I
"""Run one GitHub CLI command as the verified publisher account from the keyring.

Start it through `scripts/publisher_gh.sh`. That entry point clears the
environment, sets a fixed PATH and starts a fixed interpreter in isolated
mode before any of this code runs; this module refuses to run otherwise.

The GitHub CLI authenticates separately from git's SSH transport, and its
subcommands (`pr create`, `release create`, `workflow run`, `api`) do not
accept a `--user` flag. Rather than requiring tokens in environment variables
or switching the operator's global active `gh` login, the operator adds
`parapet-worker` once as a second account in `gh` (`gh auth login`), stored in
the OS credential store (keyring), and keeps their personal account active for
other repositories. This launcher then:

1. takes the CLI executable only from a fixed list of install locations
   (never from PATH), requires the resolved file and its immediate parent to
   be owned by root or the current user and writable only by their owner, and
   checks every path ancestor up to `/` against untrusted owners, non-sticky
   world-writable directories, and untrusted-group-writable directories;
2. writes a token-free `GH_CONFIG_DIR` selector under `<git-common-dir>/gh-parapet`
   after checking the selector's path ancestors up to `/`, naming only
   `parapet-worker` (with empty aliases and an isolated `XDG_DATA_HOME` so
   global aliases and extensions are unreachable), while scrubbing `GH_TOKEN`
   and `GITHUB_TOKEN` from the environment;
3. asks the API who that keyring login resolves to (`gh api user`) and requires
   the publisher account by exact login and numeric ID (`parapet-worker:319884068`),
   which also catches the `gh` quirk of falling back to the active account's
   legacy keyring entry when `parapet-worker` has not been logged in;
4. replaces itself (`os.execve`) with the requested command under that same
   minimal, token-free environment so `gh` reads `parapet-worker`'s token
   directly from the OS keyring.

Every program in that chain (interpreter, git, CLI) is named by an absolute
path from a fixed list. Nothing is looked up on the caller's PATH. No token is
ever read into Python, written to disk, or placed in an environment variable.

Command policy. Each accepted command has an explicit flag grammar (see
COMMANDS). Nothing that makes the CLI start another program or wait for
input is accepted: no browser, editor or pager modes, no aliases or
extensions, no credential or configuration commands, and content always
comes from the command line or a named regular file. Commands act only on
this repository: a pull request or run is named by number and a release by
tag, never by URL, the repository is fixed through GH_REPO, and `api` reads
only this repository's endpoints. The child environment is built from a short
allowlist, with the pager, editor and browser fixed to inert programs. `api`
accepts a GET with no request body and never GraphQL. There is no command here
that merges, approves a deployment, publishes or edits a release, or changes
repository settings: landing is `scripts/merge_pr_local.sh`, publication is
the reviewed workflows, environment approval is a manual browser step, and
repository administration is not a publisher CLI action.

Limits. This launcher operates under a single-operator workstation trust
boundary. Global `gh auth switch` in another shell does not change which
account this launcher selects, because `gh` looks up the named `parapet-worker`
entry in the OS keyring via the selector's `hosts.yml` rather than
`~/.config/gh`. However, root, the current OS user, and any account belonging
to a group with write permission on an ancestor of the installed CLI or clone
path (for example, macOS `admin` on `/opt/homebrew/Cellar` or `staff` on the
operator's workspace parent) are inside the accepted workstation trust
boundary: they can replace executables, scripts, or the selector, or invoke
`gh` directly. Non-sticky world-writable ancestors, ancestors owned by other
users, and ancestors writable by non-member groups are refused. Making wrong
attribution impossible against untrusted local accounts requires a separate OS
user, session, or container holding only the publisher credentials.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence


EXPECTED_API_ACTOR = "parapet-worker:319884068"
EXPECTED_LOGIN = "parapet-worker"
REPOSITORY = "Parapet-Tech/parapet"
HOSTNAME = "github.com"
SELECTOR_DIRNAME = "gh-parapet"
# Token-free selector: tells `gh` to look up `parapet-worker` in the OS keyring.
SELECTOR_HOSTS_YAML = (
    f"{HOSTNAME}:\n"
    "    git_protocol: ssh\n"
    f"    user: {EXPECTED_LOGIN}\n"
    "    users:\n"
    f"        {EXPECTED_LOGIN}:\n"
)
SELECTOR_CONFIG_YAML = (
    'version: "1"\n'
    "git_protocol: ssh\n"
    "prompt: disabled\n"
    "pager: cat\n"
    "editor: false\n"
    "browser: false\n"
    "aliases: {}\n"
)
# Operator-managed install locations. PATH is never consulted.
GH_CANDIDATES = ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", "/usr/bin/gh")
GIT_CANDIDATES = ("/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git")
# The only ambient variables the entry point passes and the CLI receives.
INHERITED_ENVIRONMENT = ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM")
CHILD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
SELECTOR_PREFIXES = ("PYTHON", "GH_", "GITHUB_", "GIT_", "LD_", "DYLD_", "SSH_", "XDG_")
INERT_PAGER = "cat"
INERT_EDITOR = "false"
RELEASE_WORKFLOWS = frozenset(
    {
        "py-sdk-wheels.yml",
        "py-sdk-publish.yml",
        "ts-sdk-publish.yml",
        "github-release-publish.yml",
    }
)
API_ENDPOINT_RE = re.compile(r"[A-Za-z0-9_.\-/]+(?:\?[A-Za-z0-9_.\-=&%+,:]*)?")
# The only endpoints outside this repository: who the active keyring login is.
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
        switches="--required --watch", valued=_READ, positionals=(1, 1), first="number"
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


def _ancestors_problem(
    start: Path,
    label: str,
    *,
    stat_fn=os.stat,
    trusted_uids: frozenset[int] | None = None,
    allowed_gids: frozenset[int] | None = None,
):
    """Refuse ancestors owned by another user, world-writable, or untrusted-group-writable.

    Sticky directories (such as `/tmp`) are accepted because non-owners cannot
    rename entries they do not own. Group-writable ancestors whose group is one
    of the operator's own groups (for example macOS `admin` on Homebrew Cellar
    or `staff` on a workspace parent) are accepted under the documented
    single-operator workstation trust boundary.
    """
    uids = trusted_uids if trusted_uids is not None else frozenset({0, os.geteuid()})
    gids = (
        allowed_gids
        if allowed_gids is not None
        else frozenset({os.getegid(), *os.getgroups()})
    )
    for ancestor in (start, *start.parents):
        try:
            status = stat_fn(ancestor)
        except OSError:
            return f"{label} ancestor cannot be read"
        if status.st_uid not in uids:
            return f"{label} has an ancestor not owned by root or this user"
        mode = status.st_mode
        if mode & stat.S_ISVTX:
            continue
        if mode & stat.S_IWOTH:
            return f"{label} has a world-writable ancestor"
        if (mode & stat.S_IWGRP) and status.st_gid not in gids:
            return f"{label} has an ancestor writable by an untrusted group"
    return None


def executable_problem(path: str):
    """Require a regular, executable, owner-only-writable file under trusted ancestors."""
    try:
        resolved = Path(os.path.realpath(path))
        for location in (resolved, resolved.parent):
            status = os.stat(location)
            if status.st_uid not in (0, os.geteuid()):
                return "the CLI executable is not owned by root or this user"
            if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return "the CLI executable is writable by other users"
        exe_status = os.stat(resolved)
        if not stat.S_ISREG(exe_status.st_mode):
            return "the CLI executable is not a regular file"
        if not os.access(resolved, os.X_OK):
            return "the CLI executable is not executable"
    except OSError:
        return "the CLI executable cannot be read"
    problem = _ancestors_problem(resolved.parent.parent, "the CLI executable")
    if problem:
        return problem
    candidate_parent = Path(os.path.realpath(os.path.dirname(path)))
    if candidate_parent != resolved.parent:
        problem = _ancestors_problem(candidate_parent, "the CLI executable")
        if problem:
            return problem
    return None


def select_executable(candidates: Sequence[str]):
    """The first installed candidate, fully resolved, or why none qualifies."""
    for candidate in candidates:
        if not os.path.isabs(candidate) or not os.path.exists(candidate):
            continue
        problem = executable_problem(candidate)
        if problem:
            return None, problem
        return os.path.realpath(candidate), ""
    return None, "the GitHub CLI executable was not found in a trusted location"


def _ensure_private_dir(path: Path, label: str):
    if path.is_symlink():
        return f"{label} must not be a symlink"
    try:
        if not path.exists():
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        status = os.lstat(path)
    except OSError:
        return f"{label} could not be created"
    if not stat.S_ISDIR(status.st_mode):
        return f"{label} is not a directory"
    if status.st_uid != os.geteuid():
        return f"{label} is not owned by this user"
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"{label} is writable by other users"
    return None


def _write_private_file(path: Path, content: str, label: str):
    if path.is_symlink():
        return f"{label} must not be a symlink"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, content.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        return f"{label} could not be written"
    return None


def ensure_selector_dir(selector_dir: Path):
    """Write the token-free `GH_CONFIG_DIR` selector naming only parapet-worker."""
    if not selector_dir.parent.is_dir():
        return "could not locate git common directory for publisher CLI selector"
    problem = _ancestors_problem(
        Path(os.path.realpath(selector_dir.parent)), "publisher CLI selector"
    )
    if problem:
        return problem
    problem = _ensure_private_dir(selector_dir, "publisher CLI selector")
    if problem:
        return problem
    if os.path.lexists(selector_dir / "extensions"):
        return "publisher CLI selector must not contain extensions"
    data_dir = selector_dir / "data"
    problem = _ensure_private_dir(data_dir, "publisher CLI data directory")
    if problem:
        return problem
    if os.path.lexists(data_dir / "gh" / "extensions"):
        return "publisher CLI data directory must not contain extensions"
    problem = _write_private_file(
        selector_dir / "hosts.yml", SELECTOR_HOSTS_YAML, "publisher hosts.yml"
    )
    if problem:
        return problem
    return _write_private_file(
        selector_dir / "config.yml", SELECTOR_CONFIG_YAML, "publisher config.yml"
    )


def base_environment(ambient: Mapping[str, str], selector_dir: Path) -> dict:
    """A minimal, token-free environment built from an allowlist."""
    env = {name: ambient[name] for name in INHERITED_ENVIRONMENT if name in ambient}
    env.update(
        {
            "PATH": CHILD_PATH,
            "GH_CONFIG_DIR": str(selector_dir),
            "XDG_DATA_HOME": str(selector_dir / "data"),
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


def actor_problem(gh: str, env: Mapping[str, str], runner: EnvRunner):
    """Require the keyring account selected by GH_CONFIG_DIR to be parapet-worker."""
    result = runner.run(
        [gh, "api", "--hostname", HOSTNAME, "user", "--jq", '.login+":"+(.id|tostring)'],
        env,
    )
    if result.returncode != 0 or result.stdout.strip() != EXPECTED_API_ACTOR:
        return (
            "GitHub CLI keyring login for parapet-worker is missing or invalid; "
            "add parapet-worker with `gh auth login`"
        )
    return None


def bound_invocation(
    args: Sequence[str],
    gh,
    selector_dir: Path,
    ambient: Mapping[str, str],
    runner: EnvRunner,
):
    """Return the exact argv and token-free environment to execute, or a refusal."""
    problem = command_problem(args)
    if problem:
        return problem
    if not gh or not os.path.isabs(gh):
        return "the GitHub CLI executable was not found"
    problem = ensure_selector_dir(selector_dir)
    if problem:
        return problem
    env = base_environment(ambient, selector_dir)
    problem = actor_problem(gh, env, runner)
    if problem:
        return problem
    return [gh, *args], env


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
    gh, executable_refusal = select_executable(candidates)
    if gh is None:
        return refuse(executable_refusal)
    git = trusted_git()
    git_env = {name: os.environ[name] for name in INHERITED_ENVIRONMENT if name in os.environ}
    git_env["PATH"] = CHILD_PATH
    common = git_value(git, git_env, "rev-parse", "--path-format=absolute", "--git-common-dir")
    selector_dir = Path(common) / SELECTOR_DIRNAME if common else Path(os.devnull)
    outcome = bound_invocation(
        list(argv), gh, selector_dir, os.environ, SubprocessEnvRunner()
    )
    if isinstance(outcome, str):
        return refuse(outcome)
    command, env = outcome
    os.execve(command[0], command, env)
    return 1  # unreachable


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
