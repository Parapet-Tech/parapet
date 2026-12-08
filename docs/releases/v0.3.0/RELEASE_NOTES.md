# Parapet v0.3.0 Release Notes

Parapet v0.3.0 delivers five platform-specific Python wheels bundling the
`parapet` and `parapet-engine` executables, along with agentic coding
improvements for OpenAI Responses, bounded-window L1 scoring, and opt-in
inbound-shadow signal logging.

This remains a research release. It is not stable or production-ready.

## What is new in v0.3.0

### Agentic coding (OpenCode over OpenAI Responses)

- Responses custom tool definitions are admitted and scanned, and direct
  custom tool-call loops are supported.
- Live OpenAI Responses stream shapes are accepted, with labels scanned in
  wire order for L5a.
- Ordinary Responses requests return truthful upstream errors; `session-id`
  alone is no longer treated as a ChatGPT subscription marker.
- Refused Responses streams record a content-free reason only for final
  outcomes; `response.metadata` is released without its contents.
- Trusting the `system` role keeps tool definitions untrusted. Documentation
  recommends `unknown_trust_policy: { system: trusted }` for agentic coding
  and states exactly what trusted content skips.

### L1 detection

- Long untrusted instruction text is scored in bounded windows.
- Eval-only L1 passage confirmation gate added on the shipped harness path
  (applies only to enforced blocks; disabled by default).

### Signal log (opt-in via `signal_log` config)

- Inbound-shadow signal records with optional body capture and the
  `parapet-replay` binary (`report`, `sample`, `replay`).
- Warning: enabling `signal_log.capture_bodies: true` (off by default) persists
  exact decoded request bodies (including message text) on disk for replay;
  enable only for operator-selected runs.
- Exact float read-back for bit-identical replay; upstream
  `x-parapet-record-id` headers are stripped.
- `parapet-replay` is built from the Rust crate (`cargo build --bin parapet-replay`)
  and is not bundled in the Python wheel, which ships `parapet` and
  `parapet-engine`.

## Install

Use an explicit compatible-version constraint:

```bash
python -m pip install "parapet>=0.3.0,<0.4"
```

Exact reproducibility uses `parapet==0.3.0`. The supported wheel platforms are
Linux x86_64, Linux arm64, macOS arm64, macOS x86_64, and Windows x86_64.

## Reviewed assets

- five `parapet-0.3.0-py3-none-<platform>.whl` files from one successful
  attempt-1 tag workflow run;
- `parapet-v0.3.0-macos-arm64-evaluator.tar.gz`;
- `parapet-v0.3.0-release-evidence.tar.gz`;
- `parapet-v0.3.0-RELEASE_SHA256SUMS`.

The evaluator archive is a deterministic local witness package. The detached
manifest covers exactly the five wheels, evaluator archive, and evidence
archive.

Publication uses GitHub OIDC Trusted Publishing. No PyPI API token or other
upload password is stored as a repository, organization, or environment
secret.

## TypeScript/npm status

TypeScript source metadata is aligned to `0.3.0`, but this release does
**not** publish `@parapet-tech/parapet@0.3.0` to npm. Do not infer npm 0.3.0
availability from the Git tag or GitHub release.

## Known issues and limitations

- This release is a research artifact, not a production support commitment.
- Only the five named wheel platforms are supported.
- Verified-carrier (projected) requests on the Responses route do not scan
  tool definitions; the public `RequiredOpenCode` route rejects Responses.
- `parapet-replay` is a Rust crate binary and is not bundled inside the
  Python wheel.
- The bundled evaluator uses deterministic local fixtures and no real model;
  it is not an independent usability validation.
