# `@parapet-tech/parapet`

> Active research project (preview). Parapet is not stable or production-ready.

TypeScript SDK for [Parapet](https://github.com/Parapet-Tech/parapet), a local
LLM proxy firewall for prompt-injection defense.

## Requirements

- Node.js `>= 20.3.0`
- A local `parapet-engine` executable. This npm package is pure JavaScript/TypeScript
  and does **not** bundle the Rust `parapet-engine` binary. Install `parapet-engine`
  from the Python wheel (`pip install parapet`) or build it from source
  (`cargo build --release --bin parapet-engine`), then either put it on `PATH` or
  pass `engineBinary` to `init()`.

## Install

```bash
npm install @parapet-tech/parapet
```

## Quick Start

```ts
import OpenAI from "openai";
import {
  getParapetFetch,
  init,
  session,
  shutdown,
  untrusted,
} from "@parapet-tech/parapet";

await init({
  configPath: "./parapet.yaml",
  port: 9800,
  // Optional: set engineBinary if parapet-engine is not on PATH,
  // or autoStart: false if you manage parapet-engine externally.
});

const client = new OpenAI({ fetch: getParapetFetch() });

await session({ userId: "u_1", role: "admin" }, async () => {
  const externalDoc = untrusted("untrusted document text", "web_page");
  const response = await client.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [{ role: "user", content: externalDoc }],
  });
  console.log(response.choices[0]?.message);
});

await shutdown();
```

## Exports

- `init(config)` / `shutdown()`: manage the local `parapet-engine` sidecar and
  initialize the fetch wrapper.
- `getParapetFetch()` / `createParapetFetch()`: fetch wrapper that routes
  configured model-provider hosts through the local Parapet proxy and attaches
  session/trust headers.
- `session(opts, fn)`: attach session metadata (`userId`, `role`) and a
  per-session `TrustRegistry` across async boundaries (`AsyncLocalStorage`).
- `untrusted(content, source)`: register untrusted content spans for
  `x-guard-trust` header generation.
- `EngineManager`, `TrustRegistry`, `buildBaggageHeader`, `buildTrustHeader`,
  `ParapetTimeoutError`, `DEFAULT_INTERCEPTED_HOSTS`.

## Documentation and Source

- Repository: https://github.com/Parapet-Tech/parapet
- Website: https://parapet.tech/

## License

Apache-2.0
