// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Event-level stream enforcement for the Gemini wires.
//!
//! Unlike the line-oriented [`super::StreamProcessor`], this processor frames
//! whole SSE events (including their blank-line terminator) and decides per
//! event, so a released event is always byte-identical to what upstream sent
//! (or a whole replacement event):
//!
//! - `streamGenerateContent?alt=sse`: each event is one complete
//!   `GenerateContentResponse`. An event carrying `functionCall` parts is
//!   validated before release; Gemini may resend full arguments in later
//!   events, and each resend is validated again.
//! - Interactions: `step.start` of a `function_call` step opens a call,
//!   `arguments_delta` deltas append, `step.stop` completes it. From the first
//!   open call until every open call has been validated, all events are held,
//!   so no function-call byte reaches the client before validation.
//!
//! Anything this processor cannot verify fails closed: malformed JSON,
//! unknown event, step or delta types, delta before start, duplicate or
//! mismatched indices, calls still open at completion or EOF, bounds, a
//! transport error, a hold that outlasts the idle limit, or a 2xx body that is
//! not SSE. Failing closed emits one error event and ends the stream.

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde_json::Value;

use super::types::{
    ToolCallBlockMode, ToolCallValidator, ValidationResult, MAX_TOOL_CALL_BUFFER_BYTES,
    TOOL_CALL_DELTA_TIMEOUT_SECS,
};
use crate::message::ToolCall;
use crate::provider::gemini::{check_call_coverage, rewrite_function_calls, GeminiWire};
use crate::provider::responses::{JsonParser, StrictJsonParser};

/// Largest single SSE event accepted (a generateContent event may carry
/// inline media output).
pub const MAX_GEMINI_EVENT_BYTES: usize = 16 * 1024 * 1024;
/// Largest total of events held while function calls are open.
pub const MAX_GEMINI_HELD_BYTES: usize = 16 * 1024 * 1024;

const BLOCKED_MESSAGE: &str = "request blocked by content policy";
const UNVERIFIABLE_MESSAGE: &str = "Parapet could not verify the upstream stream";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialect {
    GenerateContent,
    Interactions,
}

/// Why the stream was ended early.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeminiStreamFault {
    /// L3-outbound blocked a call in `error` mode.
    Blocked,
    /// The stream could not be verified (shape, bounds, transport, timeout).
    Unverifiable(&'static str),
}

struct OpenCall {
    id: String,
    name: String,
    initial_args: Option<Value>,
    args: String,
}

/// One held event, tagged with the call index it belongs to (if any).
struct Held {
    bytes: Bytes,
    call_index: Option<u64>,
}

/// Synchronous Gemini stream state machine: feed upstream bytes, get the
/// bytes to release.
pub struct GeminiStreamState {
    dialect: Dialect,
    validator: Arc<dyn ToolCallValidator>,
    mode: ToolCallBlockMode,
    buf: Vec<u8>,
    /// Open steps by wire index; `Some` for function calls.
    open: BTreeMap<u64, Option<OpenCall>>,
    held: VecDeque<Held>,
    held_bytes: usize,
    done: bool,
    fault: Option<GeminiStreamFault>,
}

impl GeminiStreamState {
    pub fn new(
        wire: GeminiWire,
        validator: Arc<dyn ToolCallValidator>,
        mode: ToolCallBlockMode,
    ) -> Self {
        Self {
            dialect: if wire.is_interactions() {
                Dialect::Interactions
            } else {
                Dialect::GenerateContent
            },
            validator,
            mode,
            buf: Vec::new(),
            open: BTreeMap::new(),
            held: VecDeque::new(),
            held_bytes: 0,
            done: false,
            fault: None,
        }
    }

    /// The fault that ended the stream, if any.
    #[cfg(test)]
    pub fn fault(&self) -> Option<&GeminiStreamFault> {
        self.fault.as_ref()
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// True while events are being held for an open function call.
    pub fn is_holding(&self) -> bool {
        self.open.values().any(Option::is_some)
    }

    /// Feed upstream bytes; returns bytes to release in order.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<Bytes> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        self.buf.extend_from_slice(chunk);
        while let Some(end) = find_event_end(&self.buf) {
            // Bound every event, terminated or not, before parsing it.
            if end > MAX_GEMINI_EVENT_BYTES {
                return self.fail(GeminiStreamFault::Unverifiable("event_too_large"), out);
            }
            let raw: Vec<u8> = self.buf.drain(..end).collect();
            if let Err(fault) = self.on_event(raw, &mut out) {
                return self.fail(fault, out);
            }
            if self.done {
                return out;
            }
        }
        if self.buf.len() > MAX_GEMINI_EVENT_BYTES {
            return self.fail(GeminiStreamFault::Unverifiable("event_too_large"), out);
        }
        out
    }

    /// Upstream ended. Processes an unterminated final event, then fails
    /// closed if any call is still open.
    pub fn finish(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        if !self.buf.iter().all(u8::is_ascii_whitespace) {
            let mut raw = std::mem::take(&mut self.buf);
            raw.extend_from_slice(b"\n\n");
            if let Err(fault) = self.on_event(raw, &mut out) {
                return self.fail(fault, out);
            }
        }
        if self.is_holding() {
            return self.fail(GeminiStreamFault::Unverifiable("eof_with_open_call"), out);
        }
        self.done = true;
        out
    }

    /// End the stream with a fault: drop held events and emit one error event.
    pub fn fail(&mut self, fault: GeminiStreamFault, mut out: Vec<Bytes>) -> Vec<Bytes> {
        self.held.clear();
        self.held_bytes = 0;
        self.buf.clear();
        self.done = true;
        let message = match &fault {
            GeminiStreamFault::Blocked => BLOCKED_MESSAGE,
            GeminiStreamFault::Unverifiable(_) => UNVERIFIABLE_MESSAGE,
        };
        let blocked = matches!(fault, GeminiStreamFault::Blocked);
        let body = match self.dialect {
            Dialect::GenerateContent => serde_json::json!({
                "error": {
                    "code": if blocked { 403 } else { 502 },
                    "message": message,
                    "status": if blocked { "PERMISSION_DENIED" } else { "UNAVAILABLE" },
                }
            }),
            Dialect::Interactions => serde_json::json!({
                "event_type": "error",
                "error": {
                    "code": if blocked { "permission_denied" } else { "unavailable" },
                    "message": message,
                }
            }),
        };
        out.push(data_event(&body));
        self.fault = Some(fault);
        out
    }

    fn emit(
        &mut self,
        bytes: Bytes,
        call_index: Option<u64>,
        out: &mut Vec<Bytes>,
    ) -> Result<(), GeminiStreamFault> {
        if self.is_holding() || !self.held.is_empty() {
            self.held_bytes = self.held_bytes.saturating_add(bytes.len());
            if self.held_bytes > MAX_GEMINI_HELD_BYTES {
                return Err(GeminiStreamFault::Unverifiable("held_too_large"));
            }
            self.held.push_back(Held { bytes, call_index });
            if !self.is_holding() {
                self.flush(out);
            }
        } else {
            out.push(bytes);
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Vec<Bytes>) {
        while let Some(h) = self.held.pop_front() {
            out.push(h.bytes);
        }
        self.held_bytes = 0;
    }

    fn validate(&self, call: Result<ToolCall, String>) -> Option<String> {
        match call {
            Err(e) => Some(format!("invalid tool call: {e}")),
            Ok(tc) => match self.validator.validate(&tc) {
                ValidationResult::Allow => None,
                ValidationResult::Block(reason) => {
                    Some(format!("tool '{}' blocked: {reason}", tc.name))
                }
            },
        }
    }

    fn on_event(&mut self, raw: Vec<u8>, out: &mut Vec<Bytes>) -> Result<(), GeminiStreamFault> {
        let text =
            std::str::from_utf8(&raw).map_err(|_| GeminiStreamFault::Unverifiable("not_utf8"))?;
        let mut data: Option<String> = None;
        for line in text.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let (field, value) = match line.split_once(':') {
                Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
                None => (line, ""),
            };
            match field {
                "data" => match &mut data {
                    Some(d) => {
                        d.push('\n');
                        d.push_str(value);
                    }
                    None => data = Some(value.to_string()),
                },
                "event" | "id" | "retry" => {}
                _ => return Err(GeminiStreamFault::Unverifiable("unknown_sse_field")),
            }
        }
        let raw = Bytes::from(raw);
        let Some(data) = data else {
            // Comment or keep-alive only.
            return self.emit(raw, None, out);
        };
        if data.trim() == "[DONE]" {
            if self.is_holding() {
                return Err(GeminiStreamFault::Unverifiable("done_with_open_call"));
            }
            return self.emit(raw, None, out);
        }
        let mut json = StrictJsonParser
            .parse(data.as_bytes())
            .map_err(|_| GeminiStreamFault::Unverifiable("malformed_json"))?;
        if !json.is_object() {
            return Err(GeminiStreamFault::Unverifiable("event_not_object"));
        }
        match self.dialect {
            Dialect::GenerateContent => self.whole_event(raw, &mut json, None, out),
            Dialect::Interactions => self.interactions_event(raw, json, out),
        }
    }

    /// Validate every function call in a self-contained event; release it
    /// unchanged, rewritten, or fail.
    fn whole_event(
        &mut self,
        raw: Bytes,
        json: &mut Value,
        call_index: Option<u64>,
        out: &mut Vec<Bytes>,
    ) -> Result<(), GeminiStreamFault> {
        if check_call_coverage(json).is_err() {
            return Err(GeminiStreamFault::Unverifiable("unsupported_call_shape"));
        }
        let validator = self.validator.clone();
        let replaced = rewrite_function_calls(json, &mut |call| match call {
            Err(e) => Some(format!("invalid tool call: {e}")),
            Ok(tc) => match validator.validate(&tc) {
                ValidationResult::Allow => None,
                ValidationResult::Block(reason) => {
                    Some(format!("tool '{}' blocked: {reason}", tc.name))
                }
            },
        });
        if replaced.is_empty() {
            return self.emit(raw, call_index, out);
        }
        match self.mode {
            ToolCallBlockMode::Error => Err(GeminiStreamFault::Blocked),
            ToolCallBlockMode::Rewrite => self.emit(data_event(json), call_index, out),
        }
    }

    fn interactions_event(
        &mut self,
        raw: Bytes,
        mut json: Value,
        out: &mut Vec<Bytes>,
    ) -> Result<(), GeminiStreamFault> {
        let event_type = json
            .get("event_type")
            .and_then(Value::as_str)
            .ok_or(GeminiStreamFault::Unverifiable("missing_event_type"))?
            .to_string();
        match event_type.as_str() {
            "interaction.created" | "interaction.status_update" => {
                self.whole_event(raw, &mut json, None, out)
            }
            "interaction.completed" => {
                if self.is_holding() {
                    return Err(GeminiStreamFault::Unverifiable("completed_with_open_call"));
                }
                self.whole_event(raw, &mut json, None, out)
            }
            "error" => self.emit(raw, None, out),
            "step.start" => {
                let index = event_index(&json)?;
                if self.open.contains_key(&index) {
                    return Err(GeminiStreamFault::Unverifiable("duplicate_step_index"));
                }
                let step = json
                    .get("step")
                    .and_then(Value::as_object)
                    .ok_or(GeminiStreamFault::Unverifiable("missing_step"))?;
                let step_type = step
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or(GeminiStreamFault::Unverifiable("missing_step_type"))?;
                if step_type == "function_call" {
                    let name = step
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|n| !n.is_empty())
                        .ok_or(GeminiStreamFault::Unverifiable(
                            "function_call_without_name",
                        ))?
                        .to_string();
                    let id = match step.get("id") {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(s)) => s.clone(),
                        Some(_) => return Err(GeminiStreamFault::Unverifiable("bad_call_id")),
                    };
                    let initial_args = match step.get("arguments") {
                        None | Some(Value::Null) => None,
                        Some(v @ Value::Object(m)) if !m.is_empty() => Some(v.clone()),
                        Some(Value::Object(_)) => None,
                        Some(_) => {
                            return Err(GeminiStreamFault::Unverifiable("bad_call_arguments"))
                        }
                    };
                    self.open.insert(
                        index,
                        Some(OpenCall {
                            id,
                            name,
                            initial_args,
                            args: String::new(),
                        }),
                    );
                    self.emit(raw, Some(index), out)
                } else if is_known_step_type(step_type) {
                    self.open.insert(index, None);
                    self.emit(raw, None, out)
                } else {
                    Err(GeminiStreamFault::Unverifiable("unknown_step_type"))
                }
            }
            "step.delta" => {
                let index = event_index(&json)?;
                let delta = json
                    .get("delta")
                    .and_then(Value::as_object)
                    .ok_or(GeminiStreamFault::Unverifiable("missing_delta"))?;
                let delta_type = delta
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or(GeminiStreamFault::Unverifiable("missing_delta_type"))?;
                match self.open.get_mut(&index) {
                    None => Err(GeminiStreamFault::Unverifiable("delta_before_start")),
                    Some(Some(call)) => {
                        match delta_type {
                            "arguments_delta" => {
                                let piece = delta.get("arguments").and_then(Value::as_str).ok_or(
                                    GeminiStreamFault::Unverifiable("bad_arguments_delta"),
                                )?;
                                call.args.push_str(piece);
                                if call.args.len() > MAX_TOOL_CALL_BUFFER_BYTES {
                                    return Err(GeminiStreamFault::Unverifiable("call_too_large"));
                                }
                            }
                            "thought_signature" => {}
                            _ => {
                                return Err(GeminiStreamFault::Unverifiable(
                                    "unexpected_call_delta",
                                ))
                            }
                        }
                        self.emit(raw, Some(index), out)
                    }
                    Some(None) => {
                        if delta_type == "arguments_delta" || !is_known_delta_type(delta_type) {
                            return Err(GeminiStreamFault::Unverifiable("unknown_delta_type"));
                        }
                        self.emit(raw, None, out)
                    }
                }
            }
            "step.stop" => {
                let index = event_index(&json)?;
                let Some(entry) = self.open.remove(&index) else {
                    return Err(GeminiStreamFault::Unverifiable("stop_without_start"));
                };
                let Some(call) = entry else {
                    return self.emit(raw, None, out);
                };
                // Arguments come either whole at start or as deltas. Both
                // at once has no single value to validate: refuse it.
                if call.initial_args.is_some() && !call.args.trim().is_empty() {
                    return Err(GeminiStreamFault::Unverifiable("mixed_call_arguments"));
                }
                let arguments = if call.args.trim().is_empty() {
                    Ok(call
                        .initial_args
                        .unwrap_or_else(|| Value::Object(Default::default())))
                } else {
                    match StrictJsonParser.parse(call.args.as_bytes()) {
                        Ok(v @ Value::Object(_)) => Ok(v),
                        _ => Err("arguments are not a JSON object".to_string()),
                    }
                };
                let verdict = self.validate(arguments.map(|arguments| ToolCall {
                    id: call.id,
                    name: call.name,
                    arguments,
                }));
                match verdict {
                    None => self.emit(raw, Some(index), out),
                    Some(reason) => match self.mode {
                        ToolCallBlockMode::Error => Err(GeminiStreamFault::Blocked),
                        ToolCallBlockMode::Rewrite => {
                            // Replace the call's span in place: the refusal
                            // step takes the position of the call's start.
                            let at = self
                                .held
                                .iter()
                                .position(|h| h.call_index == Some(index))
                                .unwrap_or(self.held.len());
                            self.held.retain(|h| h.call_index != Some(index));
                            for (k, bytes) in refusal_step(index, &reason).into_iter().enumerate() {
                                self.held.insert(
                                    at + k,
                                    Held {
                                        bytes,
                                        call_index: None,
                                    },
                                );
                            }
                            self.held_bytes = self.held.iter().map(|h| h.bytes.len()).sum();
                            if self.held_bytes > MAX_GEMINI_HELD_BYTES {
                                return Err(GeminiStreamFault::Unverifiable("held_too_large"));
                            }
                            if !self.is_holding() {
                                self.flush(out);
                            }
                            Ok(())
                        }
                    },
                }
            }
            _ => Err(GeminiStreamFault::Unverifiable("unknown_event_type")),
        }
    }
}

fn event_index(json: &Value) -> Result<u64, GeminiStreamFault> {
    json.get("index")
        .and_then(Value::as_u64)
        .ok_or(GeminiStreamFault::Unverifiable("missing_index"))
}

fn is_known_step_type(t: &str) -> bool {
    matches!(
        t,
        "model_output"
            | "thought"
            | "code_execution_call"
            | "code_execution_result"
            | "google_search_call"
            | "google_search_result"
            | "url_context_call"
            | "url_context_result"
            | "file_search_call"
            | "file_search_result"
            | "google_maps_call"
            | "google_maps_result"
            | "mcp_server_tool_call"
            | "mcp_server_tool_result"
            | "tool_search_call"
            | "tool_search_result"
            | "processing_call"
            | "processing_result"
    )
}

fn is_known_delta_type(t: &str) -> bool {
    is_known_step_type(t)
        || matches!(
            t,
            "text"
                | "thought_summary"
                | "thought_signature"
                | "audio"
                | "image"
                | "video"
                | "document"
                | "text_annotation_delta"
                | "image_annotation_delta"
        )
}

/// A blocked streamed call becomes a text step at the same index.
fn refusal_step(index: u64, reason: &str) -> [Bytes; 3] {
    [
        data_event(&serde_json::json!({
            "event_type": "step.start", "index": index, "step": {"type": "model_output"}
        })),
        data_event(&serde_json::json!({
            "event_type": "step.delta", "index": index, "delta": {"type": "text", "text": reason}
        })),
        data_event(&serde_json::json!({ "event_type": "step.stop", "index": index })),
    ]
}

fn data_event(json: &Value) -> Bytes {
    let body = serde_json::to_string(json).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("data: {body}\n\n"))
}

/// Index just past the first SSE event terminator (blank line), if any.
fn find_event_end(buf: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < buf.len() {
        if buf[i] == b'\n' {
            if buf.get(i + 1) == Some(&b'\n') {
                return Some(i + 2);
            }
            if buf.get(i + 1) == Some(&b'\r') && buf.get(i + 2) == Some(&b'\n') {
                return Some(i + 3);
            }
        }
        i += 1;
    }
    None
}

/// Upstream byte stream item: bytes or a transport error (already formatted
/// without the request URL).
pub type GeminiUpstreamItem = Result<Bytes, String>;

/// Run [`GeminiStreamState`] over an upstream stream.
///
/// `ok_sse` is false when the upstream answered 2xx without SSE framing (or
/// with a compressed body): the stream then fails closed before any byte.
/// Non-2xx responses must not be passed here; they carry no model output and
/// are forwarded as-is by the caller.
pub fn process_gemini_stream(
    state: GeminiStreamState,
    upstream: Pin<Box<dyn Stream<Item = GeminiUpstreamItem> + Send>>,
    ok_sse: bool,
) -> Pin<Box<dyn Stream<Item = Bytes> + Send>> {
    process_gemini_stream_with_idle(
        state,
        upstream,
        ok_sse,
        Duration::from_secs(TOOL_CALL_DELTA_TIMEOUT_SECS),
    )
}

pub(crate) fn process_gemini_stream_with_idle(
    mut state: GeminiStreamState,
    upstream: Pin<Box<dyn Stream<Item = GeminiUpstreamItem> + Send>>,
    ok_sse: bool,
    hold_idle: Duration,
) -> Pin<Box<dyn Stream<Item = Bytes> + Send>> {
    if !ok_sse {
        let out = state.fail(GeminiStreamFault::Unverifiable("not_sse"), Vec::new());
        return Box::pin(futures_util::stream::iter(out));
    }
    let s = futures_util::stream::unfold(
        (state, upstream, false),
        move |(mut state, mut upstream, ended)| async move {
            if ended {
                return None;
            }
            loop {
                let next = if state.is_holding() {
                    match tokio::time::timeout(hold_idle, upstream.next()).await {
                        Ok(item) => item,
                        Err(_) => {
                            let out = state
                                .fail(GeminiStreamFault::Unverifiable("hold_timeout"), Vec::new());
                            return Some((out, (state, upstream, true)));
                        }
                    }
                } else {
                    upstream.next().await
                };
                let out = match next {
                    Some(Ok(bytes)) => state.push(&bytes),
                    Some(Err(_)) => state.fail(
                        GeminiStreamFault::Unverifiable("transport_error"),
                        Vec::new(),
                    ),
                    None => {
                        let out = state.finish();
                        return Some((out, (state, upstream, true)));
                    }
                };
                if state.is_done() {
                    return Some((out, (state, upstream, true)));
                }
                if !out.is_empty() {
                    return Some((out, (state, upstream, false)));
                }
            }
        },
    )
    .flat_map(futures_util::stream::iter);
    Box::pin(s)
}

#[cfg(test)]
#[path = "gemini_tests.rs"]
mod tests;
