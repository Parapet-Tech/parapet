# Releasing Parapet

One procedure for every `vX.Y.Z`. No workflow, test, or setting is edited per
release: everything version-specific is derived from the tag.

A release publishes, from one reviewed commit:

- five platform wheels of the `parapet` Python package to PyPI;
- the `@parapet-tech/parapet` TypeScript SDK package to npm (via OIDC Trusted
  Publishing);
- a GitHub release carrying the same five wheels, the macOS arm64 evaluator
  archive, a release evidence archive, and a detached
  `parapet-vX.Y.Z-RELEASE_SHA256SUMS` manifest.

## Roles

- **Publisher account** (`parapet-worker`): the single operator account for
  this repository. It pushes, tags, creates the draft release, dispatches
  workflows through `scripts/publisher_gh.sh`, and approves each publish job
  manually in the browser on the `pypi`, `npm`, and `github-release`
  environments after comparing the run's inputs with the review record. The
  workflows refuse any other actor, and `scripts/publisher_gh.sh` blocks
  programmatic approvals.

## One-time repository settings

These are prerequisites. The workflows do not and cannot check them (the
workflow token has no access to administration endpoints), so they are
verified by the operator.

| Setting | Required state |
|---------|----------------|
| Tag ruleset on `refs/tags/v*` | Blocks update and deletion, no bypass actors. A release tag never moves once pushed. |
| Branch ruleset on `refs/heads/release/v*` | Blocks update, deletion, and non-fast-forward, no bypass actors. A release branch is created once, at the reviewed candidate, and never moves. |
| Environments `pypi`, `npm`, and `github-release` | Required reviewer is `parapet-worker` with self-review allowed (single-account manual browser confirmation gate), administrators cannot bypass, deployment branch policy limited to `main`. |
| PyPI Trusted Publisher | Bound to this repository, workflow `py-sdk-publish.yml`, environment `pypi`. No PyPI token exists as a secret anywhere. |
| npm Trusted Publisher | Bound to `@parapet-tech/parapet`, repository `Parapet-Tech/parapet`, workflow `ts-sdk-publish.yml`, environment `npm`, with direct `npm publish` explicitly allowed (new npm Trusted Publisher entries default to staged publishing only). No npm token exists as a secret anywhere. |
| `main` protection | Required checks include `hygiene` and `Rust tests passed`; pushes restricted to the publisher account. |

Because a release branch cannot move after creation, a candidate that needs a
source change is abandoned and the fix ships as the next patch version.

The released commit is always the `main` head. Every workflow refuses a
release branch or tag at any other commit, so nothing can be published that
did not land on `main` through its review and required checks. `main` stays
frozen from the candidate until both publications are done. A fix to a
release workflow during that window is also a new commit on `main`, so it
too abandons the candidate and ships as the next patch version.

## Publisher CLI

Every GitHub CLI command in this procedure (the draft release, asset uploads,
workflow dispatches, and `scripts/merge_pr_local.sh`) runs through
`scripts/publisher_gh.sh <command>`, never as a bare CLI call. The dispatch
commands printed by `scripts/release_dispatch_inputs.py` are already in that
form.

One-time machine setup: add `parapet-worker` as a second account in `gh` CLI
using the OS credential store (keyring), then switch your global default back
to your personal account if you use one for other repositories:

```sh
gh auth login --hostname github.com --git-protocol ssh --skip-ssh-key --web
gh auth switch
```

No token is placed in environment variables or on disk, and no per-clone CLI
hash pin is required. `scripts/publisher_gh.sh` selects `gh` from fixed
install paths, verifies permissions on the binary, selector, and their path
ancestors, maintains a token-free `GH_CONFIG_DIR` selector under
`<git-common-dir>/gh-parapet` that selects `parapet-worker` from the keyring,
scrubs `GH_TOKEN`/`GITHUB_TOKEN`, and verifies `/user` returns
`parapet-worker:319884068` before running the command. Verify the setup with
`python3 scripts/check_publisher_context.py --api-only`. This launcher assumes
a single-operator workstation trust boundary: root, the current OS user, and
accounts in groups with write access to the CLI install or clone ancestor
paths (for example macOS `admin` on `/opt/homebrew/Cellar` or `staff` on the
workspace parent) are trusted; non-sticky world-writable, other-owner, and
untrusted-group-writable ancestors are refused.

## Version identity

`X.Y.Z` is three non-negative integers without leading zeros. The tag is
`vX.Y.Z`, the branch is `release/vX.Y.Z`. Development versions on `main` are
`X.Y.Z-dev.N` for Cargo and npm and `X.Y.Z.devN` for Python.

The version is written in:

- `parapet-py/pyproject.toml`
- `parapet/Cargo.toml` and `parapet/Cargo.lock`
- `parapet-ts/package.json` and `parapet-ts/package-lock.json` (two entries)
- `parapet/tests/fixtures/cli_v0/golden_outputs.json` (CLI identity output)

`scripts/tests/test_publication_controls.py` fails if the package manifests and
lock files disagree. The CLI golden outputs are checked by the Rust CLI tests.

## Procedure

Run every script from the repository root. `TAG=vX.Y.Z` throughout.

### 1. Prepare the candidate on `main`

Open one pull request that:

1. sets the version to `X.Y.Z` in every file listed above;
2. adds `docs/releases/vX.Y.Z/` with `RELEASE_NOTES.md`, `START_HERE.md`, and
   `RESULT_TEMPLATE.md`, starting from the previous release's directory;
3. makes `README.md` and `docs/local-first-use.md` correct for someone who
   has only the evaluator archive. Every relative link in them (inline
   links and images, and reference definitions) must resolve inside the
   archive, and they must contain no raw HTML, or the evaluator build
   refuses. That rule ignores Markdown context: any text that opens like
   a tag is refused, even inside code examples, except an autolink or one
   of the exact placeholder names listed as `REVIEWED_PLACEHOLDERS` in
   `scripts/build_release_evaluator.py` (the CLI prints several of them, and
   the documents quote its output). A new placeholder is a reviewed change
   to that list.

The pull request builds all five wheels in CI. Land it with
`scripts/merge_pr_local.sh` once it is reviewed and green. The resulting
`main` commit is the candidate. Land nothing else on `main` until step 7.

### 2. Create the release branch

```sh
git push origin "<candidate commit>:refs/heads/release/$TAG"
```

The branch is frozen from this moment.

### 3. Build the candidate before tagging

```sh
python3 scripts/release_dispatch_inputs.py pretag --tag "$TAG"
```

Review the printed values, type the authorization phrase it names, and run
the printed command. All five platform jobs and the aggregate check must pass
on the first attempt. A failed or re-run attempt is not acceptable evidence:
fix the cause and dispatch a new run.

### 4. Tag

Create an annotated tag on the candidate under the repository identity, with
the message `Parapet vX.Y.Z`, and push it:

```sh
git tag -a "$TAG" -m "Parapet $TAG" "<candidate commit>"
git push origin "refs/tags/$TAG"
```

The tag push starts the wheel build that publication binds to. Record its run
ID. It must succeed on attempt 1. That run refuses unless the tagged commit is
both the `main` head and the release branch head, so the branch from step 2
must exist before the tag is pushed.

### 5. Stage the draft release

1. Download the five wheels from the tag run into an empty directory.
2. Build the evaluator archive from the tagged source and the macOS arm64
   wheel:

   ```sh
   python3 scripts/build_release_evaluator.py --version X.Y.Z \
     --wheel <wheels>/parapet-X.Y.Z-py3-none-macosx_11_0_arm64.whl \
     --out <new directory>
   ```

3. Run the evaluator journey in `START_HERE.md` on a clean machine and record
   the result with `RESULT_TEMPLATE.md`.
4. Assemble `parapet-vX.Y.Z-release-evidence.tar.gz` from the verification
   record: the pretag and tag run identities, the evaluator result, and the
   reviewed hashes.
5. Write `parapet-vX.Y.Z-RELEASE_SHA256SUMS` with one `sha256sum` line for
   each of the seven payloads (five wheels, evaluator archive, evidence
   archive) and nothing else.
6. Create a **draft**, non-prerelease GitHub release for the existing tag,
   passing `--target <candidate commit>`, named `Parapet vX.Y.Z`, with the
   release notes as its body, and upload the eight files.

### 6. Publish

Publish to PyPI first. A PyPI version can never be replaced, so the GitHub
release is published only after the wheels are live. The GitHub publisher
enforces this: it refuses unless PyPI serves exactly the five reviewed wheels
for the version, with the same SHA-256 digests as the draft's wheel assets.

```sh
python3 scripts/release_dispatch_inputs.py pypi --tag "$TAG" \
  --build-run-id <tag run ID> --wheels-dir <the five wheels>
```

To publish `@parapet-tech/parapet` to npm from the same reviewed commit (also
using OIDC Trusted Publishing via Node 24 / npm >= 11.5.1, with no stored
token):

```sh
python3 scripts/release_dispatch_inputs.py npm --tag "$TAG"
```

Download the draft's assets into an empty directory and compute the GitHub
release dispatch from what the draft actually holds:

```sh
python3 scripts/release_dispatch_inputs.py github-release --tag "$TAG" \
  --assets-dir <downloaded draft assets>
```

For each dispatch: review the printed inputs, type the authorization phrase,
run the printed command from the publisher account. Then sign in as
`parapet-worker` in the browser, compare the run summary with the review
record, and approve the environment. Both publishers refuse a second attempt
and refuse if `main` or the release branch moved or differ from each other.
The PyPI publisher refuses if PyPI already has the version.

The GitHub publisher does not trust the uploaded evaluator archive. It
rebuilds the evaluator from the tagged checkout and the validated macOS arm64
wheel asset and refuses unless the draft's archive unpacks to exactly the
same bytes. An evaluator built from a modified tree or a different wheel
cannot be published.

The script only reads. It refuses if the tag is lightweight, if the local tag
differs from the remote tag, if the release branch head is not the tagged
commit, if that commit is not the `main` head, if the source version is not
the tag's version, or if any asset differs from the manifest.

### 7. Return `main` to development

Open a pull request that sets the next development version in every file
listed under "Version identity", and land it.

## What each control binds

| Control | Bound to |
|---------|----------|
| Tag | Strict `vX.Y.Z` pattern, checked before any derived use; annotated; peeled commit equals the reviewed commit |
| Source | Commit, tree, and SHA-256 of `git archive --format=tar`; package version in the tagged source equals the tag |
| Release branch | `release/vX.Y.Z` head equals the reviewed commit and the `main` head, re-read after approval |
| Evaluator archive | Rebuilt in the publisher from the tagged source and the validated wheel; tar stream compared byte for byte |
| PyPI before GitHub | The GitHub publisher requires the exact five reviewed wheels, by SHA-256, to be live on PyPI |
| Control | `main` head, its tree, the workflow's numeric ID, and the SHA-256 of the workflow file at that commit, re-read after approval |
| Actor | Publisher login and numeric ID as actor, triggering actor, and sender |
| Intent | The typed phrase `BUILD PRETAG`, `PUBLISH PYPI`, `PUBLISH NPM`, or `PUBLISH GITHUB RELEASE` followed by the tag |
| Attempt | Run attempt 1 only, for the publisher and for the wheel run it consumes |
| Wheels | Exactly five wheels of this version, one per platform class; SHA-256 over the sorted digest list |
| Release assets | Exact asset set; manifest bytes; every payload digest; draft name and body; assets unchanged across publication |
| Approval | Protected environment with manual browser approval by `parapet-worker` |

## Known limits

- Because a single operator account (`parapet-worker`) dispatches and approves
  in the browser, environment approval is a manual browser confirmation gate
  rather than two-person separation of duties.
- The release evidence archive is assembled by hand. Its contents are bound
  by the manifest, but nothing builds or validates it.
- The tag wheel build runs the workflow file from the tagged commit, so a
  release must be cut from a commit that already contains these workflows.
- The GitHub release is always marked latest. Publishing a patch for an older
  line after a newer one exists needs a deliberate change first.
- Publish runs for different versions queue behind each other.
