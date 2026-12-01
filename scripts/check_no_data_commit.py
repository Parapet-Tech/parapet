#!/usr/bin/env python3
"""Fail if staged changes include non-versioned data corpus paths.

Usage:
  python scripts/check_no_data_commit.py
  python scripts/check_no_data_commit.py --all
  python scripts/check_no_data_commit.py --range "<rev-list args>"

Default mode checks staged files only (ACMR). Use --all to audit tracked files.
Use --range to check every path added or modified by any commit selected by
the given rev-list arguments, e.g. "base..tip" or "tip --not --remotes=origin"
(as a pre-push hook does). A path added in one commit and deleted in a later
one is still reported, because the push publishes both commits.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

# Never commit these corpus/output paths to GitHub.
BLOCKED_PREFIXES = (
    "schema/eval/staging/",
    "schema/eval/benign/",
    "schema/eval/malicious/",
    "schema/eval/training/",
    "schema/eval/challenges/",
    "schema/eval/heuristic_staged/",
    "TheWall/",
    "curated/",
    "parapet-data/curated/",
    "parapet-data/curated_",
    "parapet-runner/runs/",
)


def _run_git(args: list[str]) -> list[str]:
    """Run git and return NUL-separated paths verbatim.

    Every caller passes -z so git emits raw path bytes: no C-quoting of
    non-ASCII or special characters, and no trimming of spaces.
    """
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr.decode("utf-8", "replace").strip(), file=sys.stderr)
        raise SystemExit(proc.returncode)
    out = proc.stdout.decode("utf-8", "surrogateescape")
    return [p.replace("\\", "/") for p in out.replace("\n", "\0").split("\0") if p]


def _collect_paths(all_tracked: bool, rev_range: str | None = None) -> list[str]:
    if rev_range is not None:
        revs = rev_range.split()
        if not revs:
            raise SystemExit("--range needs at least one revision")
        return _run_git(["log", "-z", "-m", "--format=", "--name-only", "--no-renames", "--diff-filter=AM", *revs])
    if all_tracked:
        tracked = set(_run_git(["ls-files", "-z"]))
        staged_deleted = set(_run_git(["diff", "-z", "--cached", "--name-only", "--diff-filter=D"]))
        return sorted(tracked - staged_deleted)
    return _run_git(["diff", "-z", "--cached", "--name-only", "--diff-filter=ACMR"])


def _blocked(paths: list[str]) -> list[str]:
    bad: list[str] = []
    for p in paths:
        for prefix in BLOCKED_PREFIXES:
            if p.startswith(prefix):
                bad.append(p)
                break
    return sorted(set(bad))


def main() -> int:
    parser = argparse.ArgumentParser(description="Block commits of staged corpus/output data files.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="Audit all tracked files instead of staged files.",
    )
    mode.add_argument(
        "--range",
        metavar="REVS",
        help="Audit paths added or modified by the commits these rev-list arguments select.",
    )
    args = parser.parse_args()

    paths = _collect_paths(all_tracked=args.all, rev_range=args.range)
    bad = _blocked(paths)

    if args.range is not None:
        scope = f"commits {args.range}"
    else:
        scope = "tracked files" if args.all else "staged changes"
    if not bad:
        print(f"OK: no blocked data paths in {scope}.")
        return 0

    print(f"ERROR: blocked data paths found in {scope}:", file=sys.stderr)
    for p in bad:
        print(f"  - {p}", file=sys.stderr)

    print(
        "\nMove data under ignored paths or keep it local. "
        "Do not commit corpora/run artifacts.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
