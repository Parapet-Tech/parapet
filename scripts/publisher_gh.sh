#!/bin/sh
# Run a GitHub CLI command only as the controlled publisher API actor.
#
# git pushes are bound to the publisher by the pre-push hook, but `gh` has its
# own credential store. Anything `gh` creates (pull requests, comments,
# releases, workflow dispatches) is attributed to whichever account that store
# holds. Route every publisher `gh` command through this wrapper so a wrong
# account fails before anything is created.
#
# Usage: scripts/publisher_gh.sh pr create --fill
set -eu

ROOT=$(git rev-parse --show-toplevel)
python3 "$ROOT/scripts/check_publisher_context.py" --api-only >&2
exec gh "$@"
