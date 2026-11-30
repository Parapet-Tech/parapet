#!/bin/sh
# Run a GitHub CLI command as the verified publisher account from the keyring.
#
# git pushes are bound to the publisher by the pre-push hook, but the CLI has
# its own credential store. Anything it creates (pull requests, comments,
# releases, workflow dispatches) is attributed to whichever account it used.
# Route every publisher CLI command through this launcher; see
# scripts/publisher_gh.py for how it selects `parapet-worker` from the OS
# keyring without tokens in env and what commands it accepts.
#
# This entry point runs nothing from the caller's PATH. It uses shell
# builtins only, then replaces itself with a fixed interpreter in isolated
# mode under a cleared environment and a fixed PATH.
#
# Usage:
#   scripts/publisher_gh.sh pr create --title "..." --body-file notes.md \
#     --base main --head my-branch
set -eu
unset CDPATH

case "$0" in
*/*) here=${0%/*} ;;
*) here=. ;;
esac
ROOT=$(cd "$here/.." && pwd -P)

python=
for candidate in /usr/bin/python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if [ -x "$candidate" ]; then
        python=$candidate
        break
    fi
done
[ -n "$python" ] || {
    echo "publisher gh: REFUSED: no interpreter in a trusted location" >&2
    exit 1
}

exec /usr/bin/env -i \
    HOME="${HOME:-/}" \
    USER="${USER:-}" \
    LANG="${LANG:-C}" \
    TMPDIR="${TMPDIR:-/tmp}" \
    TERM="${TERM:-dumb}" \
    PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin \
    "$python" -I "$ROOT/scripts/publisher_gh.py" "$@"
