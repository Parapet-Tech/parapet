// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! L5a output redaction for Gemini streams, applied to whole events.
//!
//! The generic SSE redactor understands only OpenAI and Anthropic deltas and
//! fails closed on any other shape. This stage runs after
//! [`super::gemini::process_gemini_stream`], which releases exactly one
//! complete SSE event per item:
//!
//! - Every display string in an event (except structural fields and opaque
//!   signatures) is scanned and redacted in place. Function-call names and
//!   arguments are never rewritten after L3-outbound validated them: a match
//!   inside a call ends the stream.
//! - With sensitive-pattern regexes enabled (unbounded match width), all
//!   streamed text is held until the turn ends, as the generic redactor
//!   does, within [`MAX_L5A_HELD_TEXT_CHARS`]; otherwise text is held by the
//!   canary window.
//! - Held events are bounded in bytes, count and idle time; exceeding any
//!   bound fails closed.
//! - Streamed text (generateContent `parts[].text`; Interactions `text`,
//!   `thought_summary` and `arguments_delta` deltas) is held until at least
//!   `window` characters of later text exist, and the released tail plus all
//!   held text is rescanned on each event. A match that spans events cannot
//!   be redacted in place without rewriting several events, so it ends the
//!   stream with an error event before any part of it is released.
//! - Terminal events (`interaction.completed`, `error`, `[DONE]`) and EOF
//!   release everything held.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde_json::Value;

use crate::config::Config;
use crate::layers::l5a::OutputScanner;
use crate::provider::gemini::GeminiWire;

const BLOCKED_MESSAGE: &str = "response blocked by output policy";
const UNVERIFIABLE_MESSAGE: &str = "Parapet could not verify the upstream stream";

/// Most streamed text held at once (same cap as the generic redactor).
pub const MAX_L5A_HELD_TEXT_CHARS: usize = 64 * 1024;
/// Most event bytes held at once.
pub const MAX_L5A_HELD_BYTES: usize = 16 * 1024 * 1024;
/// Longest gap between events while text is held.
pub const L5A_HOLD_IDLE: Duration = Duration::from_secs(super::types::TOOL_CALL_DELTA_TIMEOUT_SECS);
/// Most events held at once.
pub const MAX_L5A_HELD_EVENTS: usize = 16 * 1024;

/// String fields that are structure or opaque tokens, not model text.
const SKIP_KEYS: &[&str] = &[
    "event_type",
    "type",
    "id",
    "call_id",
    "role",
    "status",
    "signature",
    "thoughtSignature",
    "thought_signature",
    "finishReason",
    "finish_reason",
    "model",
    "modelVersion",
    "responseId",
    "mimeType",
    "mime_type",
];

struct HeldEvent {
    bytes: Bytes,
    text: String,
}

/// Synchronous L5a state for one Gemini stream.
pub struct GeminiL5aState {
    scanner: Arc<dyn OutputScanner>,
    config: Arc<Config>,
    window: usize,
    interactions: bool,
    held: VecDeque<HeldEvent>,
    held_chars: usize,
    held_bytes: usize,
    /// Hold all text until the turn ends (unbounded regex patterns active).
    full_buffer: bool,
    /// Last `window` characters of released stream text.
    tail: String,
    done: bool,
    redactions: usize,
}

impl GeminiL5aState {
    pub fn new(
        wire: GeminiWire,
        scanner: Arc<dyn OutputScanner>,
        config: Arc<Config>,
        window: usize,
    ) -> Self {
        let full_buffer = config
            .policy
            .sensitive_patterns
            .iter()
            .any(|p| !p.pattern.is_empty());
        Self {
            scanner,
            config,
            window: window.max(1),
            interactions: wire.is_interactions(),
            held: VecDeque::new(),
            held_chars: 0,
            held_bytes: 0,
            full_buffer,
            tail: String::new(),
            done: false,
            redactions: 0,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// True while any streamed text is held back.
    pub fn is_holding(&self) -> bool {
        self.held_chars > 0
    }

    /// Number of in-place redactions performed so far.
    #[cfg(test)]
    pub fn redactions(&self) -> usize {
        self.redactions
    }

    /// Feed one complete SSE event; returns events to release in order.
    pub fn push(&mut self, event: Bytes) -> Vec<Bytes> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        let (bytes, text, terminal) = match event_data(&event) {
            None => (event, String::new(), false),
            Some(data) if data.trim() == "[DONE]" => (event, String::new(), true),
            Some(data) => match serde_json::from_str::<Value>(&data) {
                // The Gemini processor validated framing and JSON; anything
                // else here is one of its own error events.
                Err(_) => (event, String::new(), true),
                Ok(mut json) => {
                    let mut changed = 0;
                    let mut call_hit = false;
                    redact_leaves(
                        &mut json,
                        None,
                        false,
                        &*self.scanner,
                        &self.config,
                        &mut changed,
                        &mut call_hit,
                    );
                    if call_hit {
                        return self.fail(out, true);
                    }
                    self.redactions += changed;
                    let text = stream_text(&json, self.interactions);
                    let terminal = matches!(
                        json.get("event_type").and_then(Value::as_str),
                        Some("interaction.completed" | "error")
                    ) || json.get("error").is_some();
                    let bytes = if changed > 0 {
                        data_event(&json)
                    } else {
                        event
                    };
                    (bytes, text, terminal)
                }
            },
        };
        let chars = text.chars().count();
        let has_text = chars > 0;
        self.held_bytes += bytes.len();
        self.held.push_back(HeldEvent { bytes, text });
        self.held_chars += chars;
        if self.held_chars > MAX_L5A_HELD_TEXT_CHARS
            || self.held_bytes > MAX_L5A_HELD_BYTES
            || self.held.len() > MAX_L5A_HELD_EVENTS
        {
            return self.fail(out, false);
        }
        if has_text && self.spans_events() {
            return self.fail(out, true);
        }
        if terminal {
            self.release_all(&mut out);
        } else {
            self.release_ready(&mut out);
        }
        out
    }

    /// Upstream ended: release everything still held.
    pub fn finish(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if !self.done {
            self.release_all(&mut out);
            self.done = true;
        }
        out
    }

    /// True when the released tail plus held text contains a match. Every
    /// match inside a single value was already redacted, so any match left
    /// crosses an event boundary.
    fn spans_events(&self) -> bool {
        let mut joined = self.tail.clone();
        for h in &self.held {
            joined.push_str(&h.text);
        }
        !self
            .scanner
            .scan_and_redact(&joined, &self.config)
            .redactions
            .is_empty()
    }

    fn release_one(&mut self, out: &mut Vec<Bytes>) {
        if let Some(h) = self.held.pop_front() {
            let chars = h.text.chars().count();
            self.held_chars -= chars;
            self.held_bytes -= h.bytes.len();
            if chars > 0 {
                self.tail.push_str(&h.text);
                let excess = self.tail.chars().count().saturating_sub(self.window);
                if excess > 0 {
                    let cut = self
                        .tail
                        .char_indices()
                        .nth(excess)
                        .map_or(self.tail.len(), |(i, _)| i);
                    self.tail.drain(..cut);
                }
            }
            out.push(h.bytes);
        }
    }

    /// Release the oldest events whose text is followed by at least
    /// `window` characters of held text.
    fn release_ready(&mut self, out: &mut Vec<Bytes>) {
        while let Some(front) = self.held.front() {
            let front_chars = front.text.chars().count();
            let ready = !self.full_buffer && self.held_chars - front_chars >= self.window;
            if front_chars == 0 || ready {
                self.release_one(out);
            } else {
                break;
            }
        }
    }

    fn release_all(&mut self, out: &mut Vec<Bytes>) {
        while !self.held.is_empty() {
            self.release_one(out);
        }
    }

    /// End the stream: drop everything held and emit one error event.
    /// `blocked` is a sensitive-output verdict; otherwise a bound was hit.
    pub fn fail(&mut self, mut out: Vec<Bytes>, blocked: bool) -> Vec<Bytes> {
        tracing::warn!(
            layer = "L5a",
            provider = "gemini",
            blocked,
            "Gemini stream ended by L5a"
        );
        self.held.clear();
        self.held_chars = 0;
        self.held_bytes = 0;
        self.done = true;
        let message = if blocked {
            BLOCKED_MESSAGE
        } else {
            UNVERIFIABLE_MESSAGE
        };
        let body = if self.interactions {
            serde_json::json!({
                "event_type": "error",
                "error": {
                    "code": if blocked { "permission_denied" } else { "unavailable" },
                    "message": message,
                }
            })
        } else {
            serde_json::json!({
                "error": {
                    "code": if blocked { 403 } else { 502 },
                    "message": message,
                    "status": if blocked { "PERMISSION_DENIED" } else { "UNAVAILABLE" },
                }
            })
        };
        out.push(data_event(&body));
        out
    }
}

/// The joined `data:` payload of one SSE event, if it has any.
fn event_data(event: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(event).ok()?;
    let mut data: Option<String> = None;
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let Some(value) = line.strip_prefix("data:") else {
            continue;
        };
        let value = value.strip_prefix(' ').unwrap_or(value);
        match &mut data {
            Some(d) => {
                d.push('\n');
                d.push_str(value);
            }
            None => data = Some(value.to_string()),
        }
    }
    data
}

fn data_event(json: &Value) -> Bytes {
    let body = serde_json::to_string(json).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("data: {body}\n\n"))
}

/// True for an object that is (or carries) an executable function call.
fn is_call_object(map: &serde_json::Map<String, Value>) -> bool {
    matches!(
        map.get("type").and_then(Value::as_str),
        Some("function_call" | "arguments_delta")
    )
}

/// Redact display strings in place. Inside a function call nothing is
/// rewritten; a match there sets `call_hit`.
fn redact_leaves(
    value: &mut Value,
    key: Option<&str>,
    in_call: bool,
    scanner: &dyn OutputScanner,
    config: &Config,
    changed: &mut usize,
    call_hit: &mut bool,
) {
    match value {
        Value::String(s) => {
            if key.is_some_and(|k| SKIP_KEYS.contains(&k)) {
                return;
            }
            let r = scanner.scan_and_redact(s, config);
            if !r.redactions.is_empty() {
                if in_call {
                    *call_hit = true;
                } else {
                    *changed += r.redactions.len();
                    *s = r.content;
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_leaves(item, key, in_call, scanner, config, changed, call_hit);
            }
        }
        Value::Object(map) => {
            let in_call = in_call || is_call_object(map);
            for (k, v) in map.iter_mut() {
                let child_in_call =
                    in_call || matches!(k.as_str(), "functionCall" | "function_call");
                redact_leaves(
                    v,
                    Some(k.as_str()),
                    child_in_call,
                    scanner,
                    config,
                    changed,
                    call_hit,
                );
            }
        }
        _ => {}
    }
}

/// The incremental model text an event adds to the stream.
fn stream_text(json: &Value, interactions: bool) -> String {
    let mut out = String::new();
    if interactions {
        if json.get("event_type").and_then(Value::as_str) == Some("step.delta") {
            if let Some(delta) = json.get("delta") {
                for v in [
                    delta.get("text"),
                    delta.get("content").and_then(|c| c.get("text")),
                    delta.get("arguments"),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(s) = v.as_str() {
                        out.push_str(s);
                    }
                }
            }
        }
    } else if let Some(candidates) = json.get("candidates").and_then(Value::as_array) {
        for c in candidates {
            let parts = c
                .get("content")
                .and_then(|x| x.get("parts"))
                .and_then(Value::as_array);
            for p in parts.into_iter().flatten() {
                if let Some(s) = p.get("text").and_then(Value::as_str) {
                    out.push_str(s);
                }
            }
        }
    }
    out
}

/// Apply L5a to a stream of whole Gemini SSE events. While text is held,
/// a gap longer than `hold_idle` between events fails closed.
pub fn apply_gemini_l5a(
    input: Pin<Box<dyn Stream<Item = Bytes> + Send>>,
    state: GeminiL5aState,
    hold_idle: Duration,
) -> Pin<Box<dyn Stream<Item = Bytes> + Send>> {
    let s = futures_util::stream::unfold(
        (input, state, false),
        move |(mut input, mut state, ended)| async move {
            if ended {
                return None;
            }
            loop {
                let next = if state.is_holding() {
                    match tokio::time::timeout(hold_idle, input.next()).await {
                        Ok(item) => item,
                        Err(_) => {
                            let out = state.fail(Vec::new(), false);
                            return Some((out, (input, state, true)));
                        }
                    }
                } else {
                    input.next().await
                };
                match next {
                    Some(event) => {
                        let out = state.push(event);
                        if state.is_done() {
                            return Some((out, (input, state, true)));
                        }
                        if !out.is_empty() {
                            return Some((out, (input, state, false)));
                        }
                    }
                    None => {
                        let out = state.finish();
                        return Some((out, (input, state, true)));
                    }
                }
            }
        },
    )
    .flat_map(futures_util::stream::iter);
    Box::pin(s)
}

#[cfg(test)]
#[path = "gemini_l5a_tests.rs"]
mod tests;
