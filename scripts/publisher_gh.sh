#!/bin/sh
# Run a GitHub CLI command bound to the verified publisher token.
#
# git pushes are bound to the publisher by the pre-push hook, but the CLI has
# its own credential store. Anything it creates (pull requests, comments,
# releases, workflow dispatches) is attributed to whichever account it used.
# Route every publisher CLI command through this launcher; see
# scripts/publisher_gh.py for what it binds and what it refuses.
#
# Usage: scripts/publisher_gh.sh pr create --fill
set -eu

ROOT=$(git rev-parse --show-toplevel)
exec python3 "$ROOT/scripts/publisher_gh.py" "$@"
