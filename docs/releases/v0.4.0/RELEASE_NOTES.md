# Parapet v0.4.0 Release Notes

Parapet v0.4.0 delivers five platform-specific Python wheels bundling the
`parapet` and `parapet-engine` executables, adding Google Gemini provider
support, Anthropic Messages system-turn compatibility fixes, consistent L1
threshold defaults, and improved signal-log capture and replay diagnostics.

This remains a research release. It is not stable or production-ready.

## What is new in v0.4.0

### Anthropic compatibility

- Fixed Anthropic `messages` system-turn parsing so clients sending a system
  turn inside `messages` are accepted instead of failing with HTTP 400. In
  paired live Claude Code sessions, startup HTTP 400 errors dropped from 18 to
  0 across six paired tasks (four benign and two canary), and both canary L1
  raw scores remained identical.

### Google Gemini (`generateContent` and Interactions)

- Added inbound scanning (L0, L1, L2a, L3-inbound, L4) and outbound function-
  call and output checks (L3-outbound, L5a) for Gemini JSON
  (`:generateContent`), SSE (`:streamGenerateContent?alt=sse`), and
  Interactions (`/v1beta/interactions`,
  `/v1beta/interactions:createPerUserQuota`).
- Fails closed (HTTP 400, no upstream request) on unscannable inputs including
  inline or file media, server-side context or tools, streams missing
  `alt=sse`, unknown fields, and duplicate JSON keys.
- Routes only to `https://generativelanguage.googleapis.com` (or the explicit
  `PARAPET_GENERATIVELANGUAGE_GOOGLEAPIS_COM_BASE_URL` override); other
  `x-parapet-original-host` values and unsupported Gemini API paths are refused.

### L1 configuration and shadow behavior

- An explicit `layers.L1` block that omits `threshold` now uses `0.0` (matching
  the shipped default when `layers` is omitted; previously `0.5`). Set
  `threshold: 0.5` explicitly to keep the previous boundary.
- In L1 shadow mode, an input emptied by L0 normalization now records
  `no_result` and forwards; block mode continues to refuse it.
- L1 classifier weights (`l1-generalist-2026-04-17`) are unchanged.

### Signal logging and `parapet-replay` diagnostics

- Keyed message references allow counting distinct and repeated content within
  a signal-log directory even when `capture_bodies` is `false`.
- Warning: `signal_log.capture_bodies` defaults to `false`. Enabling it
  persists request content (including message text) on disk for replay. The
  logger masks matching email addresses in the saved copy while leaving the
  live request unchanged, but other sensitive content can remain; enable
  capture only for operator-selected runs.
- Replaying a masked record scores the saved copy, reports `comparable: false`,
  and exits with status 3 even when decisions match.
- `parapet-replay report` now reports masked record and address counts,
  distinct-content counts, `--l1-threshold` comparisons, and
  `recompute_mismatches`.
- `parapet-replay` is built from the Rust crate (`cargo build --bin
  parapet-replay` with the same toolchain, target, profile, and features as
  `parapet-engine`) and is not bundled in the Python wheel, which ships
  `parapet` and `parapet-engine`.

## Install

Use an explicit compatible-version constraint:

```bash
python -m pip install "parapet>=0.4.0,<0.5"
```

Exact reproducibility uses `parapet==0.4.0`. The supported wheel platforms are
Linux x86_64, Linux arm64, macOS arm64, macOS x86_64, and Windows x86_64.

## Reviewed assets

- five `parapet-0.4.0-py3-none-<platform>.whl` files from one successful
  attempt-1 tag workflow run;
- `parapet-v0.4.0-macos-arm64-evaluator.tar.gz`;
- `parapet-v0.4.0-release-evidence.tar.gz`;
- `parapet-v0.4.0-RELEASE_SHA256SUMS`.

The evaluator archive is a deterministic local witness package. The detached
manifest covers exactly the five wheels, evaluator archive, and evidence
archive.

Publication uses GitHub OIDC Trusted Publishing. No PyPI API token or other
upload password is stored as a repository, organization, or environment
secret.

## TypeScript/npm status

TypeScript source metadata is aligned to `0.4.0`, but this release does
**not** publish `@parapet-tech/parapet@0.4.0` to npm. Do not infer npm 0.4.0
availability from the Git tag or GitHub release.

## Known issues and limitations

- This release is a research artifact, not a production support commitment.
- Only the five named wheel platforms are supported.
- Ordinary `Root:` labels (such as in coding prompts or Hermes 1.0.0 sessions)
  still trigger the unchanged public L3-inbound rule (HTTP 403); this is a
  known compatibility limitation to be addressed separately. General Hermes
  compatibility and live Google Gemini service validation are not claimed
  (Gemini clients were exercised against loopback fixtures).
- Gemini is not available under the `RequiredOpenCode` profile or the
  file-effect runtime, and model discovery (`/v1/models`) plus non-generation
  Gemini endpoints remain refused.
- Verified-carrier (projected) requests on the Responses route do not scan
  tool definitions; the public `RequiredOpenCode` route rejects Responses.
- `parapet-replay` is a Rust crate binary and is not bundled inside the
  Python wheel.
- The bundled evaluator uses deterministic local fixtures and no real model;
  it is not an independent usability validation.
