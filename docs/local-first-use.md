# Local First-Use and Verification Guide

This guide contains the detailed installation, protected-runtime, acceptance,
and SDK verification procedures. For the shortest installation path, start with
the [README Quick Start](../README.md#quick-start).

## Supported environment

This procedure uses **macOS arm64 with Python 3.10 or newer** and a
**locally built wheel** from `parapet-py`. For a published wheel, follow the
[README Quick Start](../README.md#quick-start). The protected runtime, evidence
store, control socket, and file-effect lifecycle require a POSIX host.
Deterministic offline fixture checks do not constitute real-model validation.

## Build the local wheel

Replace `<wheel-out-dir>` with a disposable directory outside the checkout:

```bash
cd parapet-py
maturin build --release --locked --out <wheel-out-dir>
```

## Ordinary first use

Create a fresh disposable Python 3.10+ virtual environment outside the
checkout, install the pinned runtime dependency `httpx==0.28.1`, then install
the locally built wheel with `--no-deps` and activate the environment:

```bash
python3 -m venv <venv>
<venv>/bin/python -m pip install httpx==0.28.1
<venv>/bin/python -m pip install --no-deps <path-to-parapet-wheel>
source <venv>/bin/activate
```

Resolving `httpx==0.28.1` and its dependencies in this default path may use the
network. `<path-to-parapet-wheel>` is the local wheel artifact built above; it
is not a network package name and is not fetched from or published to PyPI.

## Maintainer frozen offline verification

This variant is executable only on a host with the pre-populated cache and
pinned inputs required by the maintainer acceptance environment. Automated
acceptance uses this offline path and does not gain network authority from the
ordinary-user documentation:

```bash
python3 -m venv <venv>
uv pip install --offline --python <venv>/bin/python httpx==0.28.1
uv pip install --offline --python <venv>/bin/python --no-deps <path-to-parapet-wheel>
source <venv>/bin/activate
```

In both installation paths, replace `<path-to-parapet-wheel>` with the local
wheel artifact built above, never a network package name.

## Verify `site-packages` and installed binaries

Verify that `parapet` imports from the isolated environment's `site-packages`,
never the repository checkout, and that both compiled binaries are on `PATH`:

```bash
python -c "import parapet; print(parapet.__file__)"
command -v parapet
command -v parapet-engine
```

The wheel installs the Python `parapet` package and the `parapet` and
`parapet-engine` binaries. The Rust tools `parapet-replay`, `parapet-fetch`,
`parapet-scope-audit`, `pg2-diag` and `parapet-eval` are separate builds.

## First installed CLI checks

Run `info` and then a bounded `scan`:

```bash
parapet info --json
printf 'hello parapet' | parapet scan --stdin --json
```

Default `parapet scan --json` output is bounded summary metadata: model
identity, digests, score, and detection outcome without raw input or matched
feature substrings or spans. By contrast, `--record-json` is a separately
warned sensitive evidence export. It writes exact canonical
`l1-detection-record/v0` bytes, including matched feature substrings and
character spans, and must never be used on secret or regulated input without
appropriate custody.

Human `parapet scan` output (without `--json`) puts the verdict first and prints
the same fields in the same order whether the input is clean or flagged:

```text
verdict: clean
detection_outcome: threshold_not_breached
effective_raw: <score>
threshold: <threshold>
mode: shadow|block
record_schema_version: l1-detection-record/v0
record_digest: <64-hex-sha256>
model_id: <model_id>
model_digest: <64-hex-sha256>
input_digest: <64-hex-sha256>
input_len_bytes: <bytes>
attribution_status: present|absent_by_contract|errored
feature_count_matched: <count>|none
```

A flagged input prints `verdict: flagged` and
`detection_outcome: threshold_breached` on the first two lines. The verdict
comes from the raw score comparison `effective_raw >= threshold`. Human
`effective_raw` and `threshold` are rounded to at most 8 decimal places; when
both round to the same digits, the score line adds
`(raw_relation: effective_raw < threshold)`, `==`, or `>` to show the raw
relation. Both verdicts exit 0. `--json` and `--record-json` bytes are
unchanged and keep the raw numbers.

### Upgrading an L1 configuration

An explicit `layers.L1` section that omits `threshold` now uses the shipped
raw-margin threshold of `0.0` in both block and shadow mode. In v0.3.0 that
section used `0.5`. Set `threshold: 0.5` explicitly to keep the previous
boundary. The default configuration with no layer overrides already used
`0.0`. In shadow mode, an L1 scan that cannot score a message because L0
emptied it records `no_result`. Block mode still refuses that input.

### Signal logging and replay

Omit `signal_log` to leave logging disabled. When logging is enabled, keyed
message references let you count repeated content within the same log
directory even with body capture off. Protect the directory and its key.

`signal_log.capture_bodies` defaults to `false`. Enabling it persists request
content, including message text, on disk. The logger masks matching email
addresses in the stored copy. The live request stays unchanged. Other
sensitive information can remain, so use capture only for selected runs.

Build `parapet-replay` from the same source and with the same build settings
as the engine. Use `parapet-replay report --dir D` to see masked record and
address counts. Add `--l1-threshold 0.0 --l1-threshold 0.5` to compare
thresholds on recorded signals. A nonzero `recompute_mismatches` means the
calculation could not reproduce some recorded decisions. Older records may
lack enough information for a comparison.

When replaying a masked body, the tool scores the saved copy, reports
`comparable: false` and exits with status 3 even if the decisions match.
A different build digest also prevents comparison.

## Protected runtime and evidence lifecycle

Run the protected lifecycle in this exact order:

`init` -> `run` -> `inspect` -> `restore` -> `disable` -> post-disable
`inspect` -> optional explicit `evidence release` -> post-release `inspect`.

Because `parapet run` starts a long-lived engine process, keep it running in
one terminal and run the control and inspection commands from a second
terminal:

```bash
# Terminal 1: initialize disposable state and start the long-lived engine
parapet init --state-dir <state-dir> --effect-root <new-effect-root> --json
parapet run --state-dir <state-dir> --config <config> --effect-root <new-effect-root> --file-effect-profile v0 --max-content-bytes 4096 --json

# Terminal 2: inspect, restore, disable, inspect, release, and inspect again
parapet inspect --state-dir <state-dir> --run-id <run-id> --json
parapet restore --state-dir <state-dir> --json
parapet disable --state-dir <state-dir> --json
# protected evidence: retained (use 'parapet evidence release' to release store objects)
parapet inspect --state-dir <state-dir> --run-id <run-id> --json
parapet evidence release --state-dir <state-dir> --run-id <run-id> --json
parapet inspect --state-dir <state-dir> --run-id <run-id> --json
```

The effect-enabled engine process is control-long-lived: it keeps serving until
`parapet disable` stops it. Its effect runtime is one-shot: it accepts exactly
one non-streaming request, rejects any streaming request with HTTP 400
`effect_streaming_unsupported` (which does not consume the run), and rejects
every request after the first non-streaming one with HTTP 409
`effect_run_consumed`. Start a new `parapet run` with a new
`<new-effect-root>` for each effect run.

Run-creating commands (`parapet run`, `parapet accept`, and `parapet-engine`)
never accept a caller-supplied run ID. The engine generates the only run
identity; `<run-id>` above is that generated 32-character lowercase hex value.

In human mode (without `--json`), `parapet run` prints a startup status to
stdout once the engine is ready and before it starts serving, so you learn the
port, run ID, and mode without reading files from the state directory:

```text
status: ready
port: <port>
run_id: <run-id>
mode: protected
next: send one request, then parapet restore --state-dir <state-dir>
```

A run without `--effect-root` prints `run_id: not_applicable` and
`mode: proxy`. The startup status never contains the control token or any
path. When the engine exits after `parapet disable`, human output starts with
`status: stopped` and repeats the port and run ID. In JSON mode, stdout stays
the single `parapet-cli-run/v0` line printed at exit (`"run_id"`, or
`"run_id": null` without `--effect-root`). Use the reported run ID for
`inspect` and `evidence release`.

`parapet disable` never performs `restore` itself. It is an observational
shutdown gate that refuses to stop an owned effect-enabled engine until file
cleanup is already `clear` (after `parapet restore`) or `not_applicable`.
Stopping the engine retains protected receipt evidence, so post-restore and
post-disable `parapet inspect` continue to succeed until you optionally run
`parapet evidence release`. After release, `parapet inspect` reports
`projection: object_released`.

### Reading lifecycle output

Human `restore`, `disable`, `inspect`, and `evidence release` output reports
three separate things on separate lines:

- `original decision:` the receipt summary the engine recorded, such as
  `allowed; effect verified` or `blocked before execution`. Cleanup never
  changes it. It reads `not recorded` before the engine has recorded a request,
  `not settled (...)` while the run is still open, and
  `not available (object_released)` after `evidence release`.
- `file cleanup:` the current state of the file effect in the effect root, as
  reported by the live owning engine (`clear`, `not run (restore required)`,
  `indeterminate`, and so on). `inspect` and `evidence release` print
  `file cleanup: not recorded in protected evidence` because only the live
  engine tracks it.
- `evidence cleanup:` the state of the protected receipt evidence
  (`not started`, `clear` after release, and so on).

When the next valid command is known, the last line names it with a
`<state-dir>` placeholder, for example
`next: parapet disable --state-dir <state-dir>` after a clear restore or
`next: parapet restore --state-dir <state-dir>` when `disable` refuses because
file cleanup has not run. An `indeterminate` file cleanup (for example,
undeclared files in the effect root) prints
`next: remove undeclared files from the effect root, then parapet restore --state-dir <state-dir>`.
Human output does not echo paths or the control token. JSON output for these
commands is unchanged, including the `a6_booking_required` field of
`parapet-cli-restore/v0`.

## Stock OpenAI-compatible clients with a local loopback server

An unmodified OpenAI-compatible client can use Parapet in ordinary
whole-message mode in front of a local OpenAI-compatible model server. No SDK,
provenance profile, or Parapet-specific request header is required.

```bash
parapet run --state-dir <state-dir> --config <config> --json \
  --upstream openai=http://127.0.0.1:<server-port>/v1 \
  --allow-loopback-http-upstream
```

Point the client's base URL at `http://127.0.0.1:<parapet-port>/v1` and keep
the server's model name and API key as the client normally sends them. Parapet
accepts `POST /v1/chat/completions`, forwards it to
`<upstream-base>/chat/completions`, and returns JSON or SSE streaming responses.
Client headers, including `Authorization` and application headers, are
forwarded unchanged except `Host`, `x-parapet-original-host`,
`x-parapet-provenance`, and `x-guard-trust*`; streaming requests also force
`Accept-Encoding: identity` upstream. A request blocked by the configured
layers returns HTTP 403 with `x-parapet-blocked-by` and is never sent upstream.

Prerequisites:

- The upstream must be a literal loopback IP (`127.0.0.0/8` or `[::1]`), passed
  through `--upstream` or `PARAPET_OPENAI_BASE_URL` together with
  `--allow-loopback-http-upstream`. `localhost`, LAN addresses, and plain-HTTP
  URLs without the opt-in flag fail closed with `upstream_config_invalid`.
  The ambient `OPENAI_BASE_URL` fallback never enables plain HTTP.
- The upstream base URL includes the server's API prefix (usually `/v1`);
  Parapet appends only `/chat/completions`.
- `GET /v1/models` is not proxied (HTTP 501). Configure the model name in the
  client directly instead of relying on model discovery.

Regression coverage: `parapet/tests/stock_openai_loopback_v0.rs`.

### OpenAI Responses API activation and tool-definition policy

Ordinary-mode Parapet also accepts exact `POST /v1/responses` and
`POST /responses` requests. Non-streaming requests use the same upstream base
and whole-message policy pipeline as Chat Completions.

These routes are available through ordinary `parapet run` without an effect
root. Responses requests use their dedicated policy pipeline and do not produce
protected effect receipts. Runs with a file-effect runtime still refuse both
routes with HTTP 400 `responses_effect_runtime_unsupported` before upstream I/O.

Ordinary-mode Responses requests with `"stream": true` use the live HTTP SSE
full-buffer path. Parapet reads the whole upstream stream before releasing any
byte: nothing reaches the client until upstream EOF, stream validation,
L3-outbound, and (when enabled) L5a all pass. Every other outcome returns a
fixed, content-free local refusal (for example `content_policy_block`,
`responses_stream_idle_timeout`, `responses_stream_wall_clock_timeout`, or
`upstream_stream_truncated`); upstream status, headers, and body are never
echoed.

Responses routes are not activated under the `RequiredOpenCode` provenance
profile: `POST /v1/responses` and `POST /responses` are rejected at the HTTP
admission boundary with HTTP 403 (`parapet_carrier_rejected`) before upstream
I/O. The engine's internal projected-basis streaming guard still returns HTTP
501 if invoked directly, but that is not the public `RequiredOpenCode` result.

#### Stock OpenCode with a ChatGPT subscription

Stock OpenCode can use its ChatGPT subscription through Parapet without a
client patch, SDK, or trust exception:

```bash
parapet run --state-dir <state-dir> --config <config> --json \
  --upstream openai=https://chatgpt.com/backend-api/codex
```

`PARAPET_OPENAI_BASE_URL=https://chatgpt.com/backend-api/codex` is the
equivalent primary environment setting. Parapet listens on a loopback address
such as `127.0.0.1:9800`; point OpenCode's provider base URL at that listener
through OpenCode's normal configuration. OpenCode owns and sends its
subscription credentials; Parapet forwards them unchanged and never logs them.

For agentic coding, trust the system role in the config:

```yaml
trust:
  auto_untrusted_roles: ["tool"]
  unknown_trust_policy:
    system: trusted
```

Roles not listed stay untrusted, so user turns, assistant history (including
function calls and reasoning items) and tool output keep full scanning.

A config without a `trust` block treats every role as untrusted, so L1 scores
OpenCode's own long developer prompt on every turn and can refuse ordinary
coding turns.

With `system: trusted`, system and developer messages (including Responses
`instructions`) are trusted content:

- L0 does not neutralize role markers in them.
- L1 does not score them.
- Trust-gated L3-inbound patterns and the untrusted-content length policy skip
  them.
- Ungated L3-inbound block patterns still apply to them.

User turns, assistant history and tool output are unaffected. Responses tool
definitions stay untrusted under any role policy, so they are still scanned
(L1 on tool definitions remains shadow-only, as described below).

Residual risk: OpenCode copies repository instruction files such as
`AGENTS.md` into its developer message, so with this setting their text gets
the trusted treatment above. A cloned untrusted repository can therefore
place text there that only ungated L3 patterns see.

For ordinary-mode streaming Responses requests (`POST /responses` or
`POST /v1/responses` with `"stream": true`, the path stock OpenCode uses),
a request carrying a ChatGPT subscription marker header (`chatgpt-account-id`,
`originator`, or `x-codex-beta-features`) may reach only the
exact upstream URL `https://chatgpt.com/backend-api/codex/responses`. Any other
resolved target is refused with HTTP 502
`responses_subscription_target_refused` before upstream I/O. This check is
scoped to that streaming path: non-streaming Responses and Chat Completions
requests do not run it, and it is not a global credential target pin.
`session-id` alone is not a marker: stock OpenCode's ChatGPT login sends it
to `api.openai.com/v1` too, and it is forwarded unchanged.

Status: this path is activated and validated by static review and tests, but
the operator-credential R5 run has not yet been performed. Still open: the
target-binding measurement for unmarked bearer requests (N-R4b2a-2), actual
operator subscription validation, and observing stock OpenCode's WebSocket to
HTTP SSE fallback.

For a deterministic offline check of the Responses tool loop, run from the
repository's Rust package directory:

```bash
cd parapet
cargo test --locked -j 1 --test stock_openai_loopback_v0 responses_coding_tool_loop -- --test-threads=1
```

This starts the built CLI and a loopback fixture server with the shipped policy.
It exercises both Responses aliases in JSON and SSE modes: a `read_file`
proposal, a benign tool result and final answer, an injected tool result blocked
by L1 with no upstream request, and a successful benign retry. It checks forwarded
request content, streaming events, headers, and credential and injection non-echo
in logs. The client and model are synthetic fixtures; this does not establish
real OpenCode or subscription compatibility, agent task utility, or general
injection detection coverage. No file tool is executed.

Responses function and custom tool definitions are decoded into one scan-internal,
untrusted System message per tool. The message contains a deterministic
newline projection of every object key and string value, followed by the
canonical JSON definition. These scan messages never change the request bytes
forwarded upstream. Their expansion is bounded; oversized definitions fail
with a fixed HTTP 400 response.

Custom definitions accept an omitted format (text), explicit text format, or
grammar format with `syntax: lark|regex` and a string `definition`. Grammar text,
including quotes, is scanned verbatim and remains unchanged upstream. Names
must be unique across both tool kinds, and a named `tool_choice` must match
both kind and name. Format `null`, malformed grammar fields and unknown formats
are refused.

Direct custom calls and text results are supported in ordinary JSON and SSE
Responses loops. Freeform `input` stays in its native wire field; constraints
address it internally as the string argument `input`. Call history and results
enter inbound scanning. Custom calls share function-call policy and byte budgets;
their streamed input must match the done event, item and terminal snapshot
exactly before release. Function arguments retain strict JSON validation.
Nonempty namespaces, programmatic callers and asynchronous custom execution
remain outside this direct-call path. No tool is executed by this inspection.

The shipped L1 model is not calibrated on tool-definition text. L1 therefore
scores these messages and emits its normal evidence, but a tool-definition L1
threshold hit is shadow-only and cannot block. L1 enforcement is unchanged for
instructions and conversation messages. L3-inbound evaluates the decoded tool
projection normally, so a configured block pattern in a tool name,
description, schema key, or schema string still returns HTTP 403 with zero
upstream I/O.

Residual risk: a tool-definition injection that crosses L1 but matches no
configured L3 pattern is recorded but allowed. Promoting tool-definition L1
from shadow to blocking requires a separately calibrated tool-definition
content class and a security review; it must not be approximated with a trust
exception, client allowlist, omitted schema fields, or a global threshold
change.

## Rust CLI acceptance with the offline fixture

This is **Rust CLI acceptance**: the installed Rust `parapet` CLI is the only
requester, sending one request through a loopback engine/proxy to the
deterministic offline fixture. It **does not exercise Python or TypeScript**;
the SDKs are verified separately below.

Supply a disposable `<state-dir>` and a disposable `<new-effect-root>` that
does not exist beforehand:

```bash
parapet accept --state-dir <state-dir> --config <config> --scenario allow_verified_write --effect-root <new-effect-root> --json
```

The expected upstream is `deterministic offline fixture (no real model
contacted)`.

Both directories are disposable. The command contacts only the deterministic
local fixture (`"real_model_contacted": false`). `<config>` must contain the
exact bytes of `parapet/tests/fixtures/cli_v0/accept_enforced_v0.yaml`;
`shadow_parse_error_l3_off` uses
`parapet/tests/fixtures/cli_v0/accept_shadow_l3_off_v0.yaml`. Any other config
exits 3 with `accept_config_mismatch` before creating state. JSON output reports
`"requester": "rust_cli"`, the installed CLI `requester_version`, the
engine-generated `run_id`, and the accepted `config_contract_hash`. Human
output prints `requester: Rust CLI <version>`.

For the full multi-journey deterministic offline workflow—covering `parapet
demo export` and the complete lifecycle across benign writes, unauthorized
blocks, injection-looking benign allows, verification mismatch, and undeclared
residue recovery from a neutral working directory—see the
[Deterministic Offline Demo Guide](../parapet/demo/v0/README.md).

## Installed Python SDK verification

This runs the Python SDK from the locally built wheel installed in
`<ROLE>/python-installed-venv`, from the role's neutral working directory
`<ROLE>/neutral-cwd` outside the checkout `<LANE>`, with `PYTHONPATH` unset and
the installed `parapet-engine` and `parapet` binaries bound explicitly:

```bash
cd <ROLE>/neutral-cwd
env -u PYTHONPATH PARAPET_NO_REAL_MODEL=1 PARAPET_EXPECTED_ENV_ROOT=<ROLE>/python-installed-venv PARAPET_ENGINE_BIN=<ROLE>/python-installed-venv/bin/parapet-engine PARAPET_CLI_BIN=<ROLE>/python-installed-venv/bin/parapet PYTHONDONTWRITEBYTECODE=1 <ROLE>/python-installed-venv/bin/python -m pytest -q --import-mode=importlib -p no:cacheprovider <LANE>/parapet-py/tests/test_e2e.py -k installed_python_sdk_is_actual_loopback_requester_rev9
```

The test requires the real `Path.cwd()` to equal `<ROLE>/neutral-cwd`, records
the installed `parapet` distribution version and `parapet.__file__`, and
requires the module below the installed venv's `site-packages` and outside
`<LANE>`. No checkout Python package is imported. It starts the installed
engine on a bound loopback endpoint, records that endpoint and the engine owner
PID, and makes an actual request through the installed SDK transport.

Its substitution witness is an in-process recorder under the installed SDK's
base HTTP transport. The request must be recorded exactly once, from the
installed `parapet/transport.py`, with the SDK's `x-parapet-original-host`
header, and the caller must receive that recorded response. A request made by
Rust `reqwest` or by the TypeScript SDK never reaches the recorder and fails
the test. Every non-loopback destination is refused, and the retained
`PARAPET_PY_INSTALLED_REQUESTER_RECORD` reports `"real_model_contacted": false`.

## Installed TypeScript SDK verification

The TypeScript SDK is a separate npm package (`@parapet-tech/parapet`) in its
own Node environment; it is not a Python-wheel payload. After building,
packing, and installing that package into the disposable consumer
`<ROLE>/ts-install/consumer`, run from the same neutral working directory
against the wheel-installed engine. `<NODE>` is the Node binary; Vitest comes
from the role's dev-dependency copy:

```bash
cd <ROLE>/neutral-cwd
E2E=1 PARAPET_NO_REAL_MODEL=1 PARAPET_ENGINE_PATH=<ROLE>/python-installed-venv/bin/parapet-engine PARAPET_CLI_BIN=<ROLE>/python-installed-venv/bin/parapet PARAPET_TS_INSTALLED_ENTRY=<ROLE>/ts-install/consumer/node_modules/@parapet-tech/parapet/dist/index.js PARAPET_TS_CHECKOUT_ROOT=<LANE>/parapet-ts PARAPET_TS_NEUTRAL_CWD=<ROLE>/neutral-cwd <NODE> <ROLE>/tool-cache/ts-seed/node_modules/vitest/vitest.mjs run --root <LANE>/parapet-ts --config <LANE>/parapet-ts/vitest.config.ts test/e2e.test.ts -t "installed TypeScript SDK is actual loopback requester Rev9"
```

The test requires `process.cwd()` to equal `<ROLE>/neutral-cwd`, records the
installed package name, version, and resolved entry (inside the consumer and
outside `<LANE>/parapet-ts`), records the bound loopback engine endpoint and
the actual request/response, and retains the
`PARAPET_TS_INSTALLED_REQUESTER_RECORD` substitution witness proving the
installed entry—not Rust `reqwest` or Python—made the request with
`"real_model_contacted": false`.

The same command with
`PARAPET_TS_INSTALLED_ENTRY=<LANE>/parapet-ts/src/index.ts` must exit nonzero
with `installed_entry_inside_checkout` before starting the engine.

A missing runtime, package, binary, or other installed input is a hard error in
every SDK verification command. There is no client fallback to Rust, the other
SDK, or a checkout source tree.

## Google Gemini (`generateContent` and Interactions)

Parapet scans two Gemini wires with the same inbound layers (L0, L1, L2a,
L3-inbound, L4) and checks returned function calls with L3-outbound and L5a,
in JSON and SSE modes:

- `POST /{version}/models/{model}:generateContent` and
  `:streamGenerateContent?alt=sse` (`version` is `v1`, `v1beta` or `v1alpha`).
  A stream request without `alt=sse` is refused.
- `POST /v1beta/interactions` and `POST /v1beta/interactions:createPerUserQuota`.

All other Gemini API paths (`countTokens`, `cachedContents`, `files`,
interaction GET, cancel and delete) are refused rather than forwarded
unscanned. Gemini is not available under the `RequiredOpenCode` profile or the
effect runtime.

Gemini requests go only to `https://generativelanguage.googleapis.com`, or to
the base URL set in `PARAPET_GENERATIVELANGUAGE_GOOGLEAPIS_COM_BASE_URL`. An
`x-parapet-original-host` header naming any other host is refused before any
upstream I/O. The path and query string, including `key=`, are forwarded
unchanged; transport error text never carries the request URL.

The decoders refuse (HTTP 400, no upstream request) any model-visible content
Parapet cannot scan:

- media: inline or file data, and image, audio, video or document content,
  including inside tool results;
- server-side context: `cachedContent`, a non-null `previous_interaction_id`,
  stored agents or environments, continuation tokens. Send the full history
  each turn (`store: false`), as Pi does;
- server-side tools and their replayed steps: search, URL context, code
  execution, MCP, file search, maps, computer use;
- unknown fields, duplicate JSON keys, and an object carrying both the
  camelCase and snake_case spelling of a field.

Thought summaries are scanned as assistant text. Opaque thought signatures are
accepted within byte bounds, as the Responses stream path accepts opaque
`encrypted_content`. Response schemas (`responseSchema`,
`responseJsonSchema`, Interactions `response_format.schema`), an object
`tool_choice` and text annotations are scanned as untrusted text; other
configuration objects (`generationConfig`, `toolConfig`, safety settings)
accept only their known scalar fields.

A successful non-streaming reply must be strict JSON (no duplicate keys) with
every function call in a supported position, or Parapet returns 502 instead
of releasing it. Provider error bodies pass through.

Streams pass through a Gemini event processor that holds every event while a
function call is open and releases it only after L3-outbound allows the call.
A blocked call is rewritten to refusal text, or ends the stream with a Google
error event in error mode. Malformed JSON, unknown event types, protocol
violations, a call given both whole and as deltas, an open call at end of
stream, and oversized events or stalled calls fail closed.

With L5a in `redact` mode, Gemini streams are redacted per event: a canary or
sensitive pattern inside one event's display text is replaced with
`[REDACTED]`. Function-call names and arguments are never rewritten after
L3-outbound approved them; a match inside a call ends the stream. When
sensitive-pattern regexes are configured (the shipped default), streamed
text is held until the turn ends, as for the other wires, up to 64K
characters; with canary tokens only, it is held by the redaction window. A
match split across events ends the stream with an error event before any
part of it is released, as do the hold limits (text, bytes, event count, and
a 30 second gap while text is held).

Client setup:

- Pi: set the provider `baseUrl` in `models.json` to
  `http://127.0.0.1:9800/v1beta`.
- Hermes uses its native Gemini client only when the base URL host is
  `googleapis.com`; behind a localhost base URL it falls back to its
  OpenAI-compatible client, which Parapet scans as Chat Completions.
