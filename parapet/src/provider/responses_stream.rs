// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

// OpenAI Responses API SSE event decoder -- D-0027 Stage 2C1
//
// Responsibilities:
// - Decode ONE already-framed Responses SSE event (optional `event:` name plus
//   one `data:` JSON payload) through the strict duplicate-rejecting
//   [`JsonParser`] into a closed [`StreamEventKind`]
// - Require the payload `type` to equal the SSE event name when one is given
// - Validate every event against a closed per-event field allowlist; nested
//   response/item/part objects reuse the non-stream closed validators
// - Fail closed without echoing payload bytes on `[DONE]`, unknown event
//   types, hosted-tool/audio/image/file events, `obfuscation` padding, and
//   any unexpected model-visible field
// - Decode the reasoning-summary wrapper pair (OA-R2b2a): a closed
//   `summary_text` part, and on `.done` an optional `status` that is absent
//   or exactly `incomplete`. The status is validated, never exposed; the
//   original payload keeps it
// - Decode `content_part.*` parts as a closed message part (`output_text`,
//   `refusal`) or a closed `{type: "reasoning_text", text}` reasoning
//   content part (OA-3); item-kind binding is left to the assembler
// - Apply an injected [`EncryptedReasoningPolicy`] to reasoning
//   `encrypted_content` on output items and terminal snapshots (OA-R2b1).
//   The default accepts capped opaque strings: an item event records
//   presence only, a terminal snapshot withholds each value as its
//   continuation authority, and no value ever becomes text
//
// Not in scope: SSE framing, cross-event state (delta assembly, index/id
// continuity, sequence ordering), L5a/L3-outbound policy, rewriting,
// passthrough, and route activation. Nothing here makes a stream safe on its
// own; a later state machine must consume these events.

use super::responses::{
    allow_keys, empty_array_or_absent, invalid, optional_string, required_string, JsonParseError,
    JsonParser, StrictJsonParser,
};
use super::responses_output::{
    decode_message_part, decode_response_value, item_phase, non_empty_string,
    DecodedResponse, EncryptedReasoningPolicy, OpaqueReasoningLimits, OutputItemKind, OutputView,
    ResponseStatus, TextSegment, TextSegmentKind,
};
use super::responses_refusal::{DecodeFault, DecodePlace};
use super::{responses_labels, ProviderError};
use crate::message::ToolCall;
use serde_json::{Map, Value};

/// Decodes one framed Responses SSE event.
pub trait StreamEventDecoder: Send + Sync {
    /// `event_name` is the SSE `event:` field, if the frame had one; `data`
    /// is the single `data:` payload.
    fn decode_event(
        &self,
        event_name: Option<&str>,
        data: &[u8],
    ) -> Result<StreamEvent, ProviderError>;
}

/// One decoded event: its provider sequence number plus the closed payload.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamEvent {
    pub sequence_number: u64,
    pub kind: StreamEventKind,
}

/// Whether an `*.added` or `*.done` event opened or closed its object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Added,
    Done,
}

/// Closed set of accepted Responses stream events. Every field is decoder
/// validated; provider error text never appears here.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEventKind {
    /// `response.created`: status `queued` or `in_progress`, empty `output`.
    ResponseCreated { response: DecodedResponse },
    /// `response.in_progress`: same shape as `response.created`, kept
    /// distinct so lifecycle ordering can be enforced.
    ResponseInProgress { response: DecodedResponse },
    /// `response.completed`: full closed response object.
    ResponseCompleted { response: DecodedResponse },
    /// `response.incomplete`: full closed response object.
    ResponseIncomplete { response: DecodedResponse },
    /// `response.failed`: shape validated, contents withheld.
    ResponseFailed,
    /// `response.output_item.added` / `.done`.
    OutputItem {
        phase: Phase,
        output_index: usize,
        item: StreamItem,
    },
    /// `response.content_part.added` / `.done`: an `output_text` / `refusal`
    /// part (message items) or a `reasoning_text` part (reasoning items).
    ContentPart {
        phase: Phase,
        item_id: String,
        output_index: usize,
        content_index: usize,
        kind: TextSegmentKind,
        text: String,
    },
    /// `response.reasoning_summary_part.added` / `.done` on a reasoning item.
    /// `text` is the closed `summary_text` part's text. The optional `.done`
    /// `status` (absent or `incomplete`) is validated and not carried.
    ReasoningSummaryPart {
        phase: Phase,
        item_id: String,
        output_index: usize,
        summary_index: usize,
        text: String,
    },
    /// `response.{output_text,refusal,reasoning_summary_text,reasoning_text}.delta`.
    /// `part_index` is `summary_index` for [`TextSegmentKind::ReasoningSummary`]
    /// and `content_index` otherwise.
    TextDelta {
        kind: TextSegmentKind,
        item_id: String,
        output_index: usize,
        part_index: usize,
        delta: String,
    },
    /// `response.{output_text,refusal,reasoning_summary_text,reasoning_text}.done`.
    TextDone {
        kind: TextSegmentKind,
        item_id: String,
        output_index: usize,
        part_index: usize,
        text: String,
    },
    /// `response.function_call_arguments.delta`.
    FunctionCallArgumentsDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    /// `response.function_call_arguments.done`. `arguments` is the exact wire
    /// string, unparsed, for later strict assembly checks.
    FunctionCallArgumentsDone {
        item_id: String,
        output_index: usize,
        name: Option<String>,
        arguments: String,
    },
    /// Incremental freeform input for a custom tool call.
    CustomToolCallInputDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    /// Complete freeform input; never parsed as JSON.
    CustomToolCallInputDone {
        item_id: String,
        output_index: usize,
        input: String,
    },
    /// `response.metadata`: the contents of `metadata` are not carried and
    /// are never released.
    ResponseMetadata { response_id: String },
    /// Top-level `error` event: shape validated, contents withheld.
    Error,
}

impl StreamEventKind {
    /// The payload `type` this event was decoded from.
    pub fn wire_type(&self) -> &'static str {
        use StreamEventKind::*;
        let text = |kind: &TextSegmentKind, done: bool| {
            let (delta, done_ty) = match kind {
                TextSegmentKind::OutputText => {
                    ("response.output_text.delta", "response.output_text.done")
                }
                TextSegmentKind::Refusal => ("response.refusal.delta", "response.refusal.done"),
                TextSegmentKind::ReasoningSummary => (
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_summary_text.done",
                ),
                TextSegmentKind::ReasoningContent => (
                    "response.reasoning_text.delta",
                    "response.reasoning_text.done",
                ),
            };
            if done {
                done_ty
            } else {
                delta
            }
        };
        match self {
            ResponseCreated { .. } => "response.created",
            ResponseInProgress { .. } => "response.in_progress",
            ResponseCompleted { .. } => "response.completed",
            ResponseIncomplete { .. } => "response.incomplete",
            ResponseFailed => "response.failed",
            OutputItem {
                phase: Phase::Added,
                ..
            } => "response.output_item.added",
            OutputItem {
                phase: Phase::Done, ..
            } => "response.output_item.done",
            ContentPart {
                phase: Phase::Added,
                ..
            } => "response.content_part.added",
            ContentPart {
                phase: Phase::Done, ..
            } => "response.content_part.done",
            ReasoningSummaryPart {
                phase: Phase::Added,
                ..
            } => "response.reasoning_summary_part.added",
            ReasoningSummaryPart {
                phase: Phase::Done, ..
            } => "response.reasoning_summary_part.done",
            TextDelta { kind, .. } => text(kind, false),
            TextDone { kind, .. } => text(kind, true),
            FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            FunctionCallArgumentsDone { .. } => "response.function_call_arguments.done",
            CustomToolCallInputDelta { .. } => "response.custom_tool_call_input.delta",
            CustomToolCallInputDone { .. } => "response.custom_tool_call_input.done",
            ResponseMetadata { .. } => "response.metadata",
            Error => "error",
        }
    }
}

/// A validated `output_item.added` / `.done` item.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamItem {
    pub kind: OutputItemKind,
    pub id: String,
    /// Text segments carried by the item, addressed at the event's
    /// `output_index`.
    pub texts: Vec<TextSegment>,
    /// Present for function/custom call items. Function arguments are strict
    /// JSON; custom input is exposed as the named string argument `input`.
    pub tool_call: Option<ToolCall>,
    /// Exact function `arguments` or custom `input` wire string, unparsed,
    /// for later byte-equality checks against the streamed deltas.
    pub arguments: Option<String>,
    /// Whether a reasoning item carried a non-null `encrypted_content`
    /// (`""` included). Presence only: item-event values may rotate and are
    /// never retained here; the payload keeps them.
    pub has_encrypted_content: bool,
    /// Validated message `phase`; null counts as absent.
    pub message_phase: Option<&'static str>,
}

/// Decoder for OpenAI Responses SSE event payloads.
pub struct OpenAiResponsesStreamDecoder<P: JsonParser = StrictJsonParser> {
    parser: P,
    encrypted_policy: EncryptedReasoningPolicy,
}

impl OpenAiResponsesStreamDecoder {
    /// Strict parser; opaque `encrypted_content` accepted within
    /// [`OpaqueReasoningLimits::default`].
    pub fn new() -> Self {
        Self::with_parser(StrictJsonParser)
    }
}

impl<P: JsonParser> OpenAiResponsesStreamDecoder<P> {
    pub fn with_parser(parser: P) -> Self {
        Self::with_policy(
            parser,
            EncryptedReasoningPolicy::AcceptOpaque(OpaqueReasoningLimits::default()),
        )
    }

    pub fn with_policy(parser: P, encrypted_policy: EncryptedReasoningPolicy) -> Self {
        Self {
            parser,
            encrypted_policy,
        }
    }
}

impl Default for OpenAiResponsesStreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Text event families: (type prefix, segment kind, index field, done field).
const TEXT_EVENTS: &[(&str, TextSegmentKind, &str, &str)] = &[
    (
        "response.output_text",
        TextSegmentKind::OutputText,
        "content_index",
        "text",
    ),
    (
        "response.refusal",
        TextSegmentKind::Refusal,
        "content_index",
        "refusal",
    ),
    (
        "response.reasoning_summary_text",
        TextSegmentKind::ReasoningSummary,
        "summary_index",
        "text",
    ),
    (
        "response.reasoning_text",
        TextSegmentKind::ReasoningContent,
        "content_index",
        "text",
    ),
];

impl<P: JsonParser> StreamEventDecoder for OpenAiResponsesStreamDecoder<P> {
    fn decode_event(
        &self,
        event_name: Option<&str>,
        data: &[u8],
    ) -> Result<StreamEvent, ProviderError> {
        if data.trim_ascii() == b"[DONE]" {
            return Err(invalid("[DONE] is not a Responses stream event"));
        }
        let root = self.parser.parse(data).map_err(|e| match e {
            JsonParseError::Syntax(msg) => ProviderError::InvalidJson(msg),
            JsonParseError::DuplicateKey => invalid("event contains a duplicate object key"),
        })?;
        let Value::Object(mut obj) = root else {
            return Err(invalid("event must be a JSON object"));
        };
        let event_type = required_string(&obj, "type", "event")?.to_string();
        if event_name.is_some_and(|name| name != event_type) {
            return Err(invalid("event name does not match event type"));
        }
        let sequence_number = index_u64(&obj, "sequence_number")?;
        let mut kind = self.decode_kind(&event_type, &mut obj)?;
        order_labels(&mut kind, data)?;
        Ok(StreamEvent {
            sequence_number,
            kind,
        })
    }
}

impl<P: JsonParser> OpenAiResponsesStreamDecoder<P> {
    fn decode_kind(
        &self,
        event_type: &str,
        obj: &mut Map<String, Value>,
    ) -> Result<StreamEventKind, ProviderError> {
        let lifecycle = match event_type {
            "response.created" => Some(Lifecycle::Created),
            "response.in_progress" => Some(Lifecycle::InProgress),
            "response.completed" => Some(Lifecycle::Completed),
            "response.incomplete" => Some(Lifecycle::Incomplete),
            "response.failed" => Some(Lifecycle::Failed),
            _ => None,
        };
        if let Some(lifecycle) = lifecycle {
            return self.decode_lifecycle(obj, lifecycle);
        }
        let added_done = |prefix: &str| match event_type.strip_prefix(prefix) {
            Some(".added") => Some(Phase::Added),
            Some(".done") => Some(Phase::Done),
            _ => None,
        };
        if let Some(phase) = added_done("response.output_item") {
            return self.decode_output_item(obj, phase);
        }
        if let Some(phase) = added_done("response.content_part") {
            return decode_content_part(obj, phase);
        }
        if let Some(phase) = added_done("response.reasoning_summary_part") {
            return decode_summary_part(obj, phase);
        }
        for &(prefix, kind, index_key, done_key) in TEXT_EVENTS {
            match event_type.strip_prefix(prefix) {
                Some(".delta") => return decode_text_delta(obj, kind, index_key),
                Some(".done") => return decode_text_done(obj, kind, index_key, done_key),
                _ => {}
            }
        }
        match event_type {
            "response.function_call_arguments.delta" => decode_arguments_delta(obj),
            "response.function_call_arguments.done" => decode_arguments_done(obj),
            "response.custom_tool_call_input.delta" => decode_custom_input(obj, false),
            "response.custom_tool_call_input.done" => decode_custom_input(obj, true),
            "response.metadata" => decode_metadata(obj),
            "error" => decode_error(obj),
            _ => Err(invalid("event has an unsupported type")),
        }
    }

    fn decode_lifecycle(
        &self,
        obj: &mut Map<String, Value>,
        lifecycle: Lifecycle,
    ) -> Result<StreamEventKind, ProviderError> {
        allow_keys(obj, &["type", "sequence_number", "response"], "event")?;
        let root = obj
            .remove("response")
            .ok_or_else(|| ProviderError::MissingField("event.response".to_string()))?;
        let status = match lifecycle {
            Lifecycle::Created | Lifecycle::InProgress => ResponseStatus::Pending,
            Lifecycle::Completed => ResponseStatus::Completed,
            Lifecycle::Incomplete => ResponseStatus::Incomplete,
            Lifecycle::Failed => ResponseStatus::Failed,
        };
        let response = decode_response_value(&self.parser, root, status, self.encrypted_policy)?;
        Ok(match lifecycle {
            Lifecycle::Created => StreamEventKind::ResponseCreated { response },
            Lifecycle::InProgress => StreamEventKind::ResponseInProgress { response },
            Lifecycle::Completed => StreamEventKind::ResponseCompleted { response },
            Lifecycle::Incomplete => StreamEventKind::ResponseIncomplete { response },
            Lifecycle::Failed => StreamEventKind::ResponseFailed,
        })
    }

    fn decode_output_item(
        &self,
        obj: &Map<String, Value>,
        phase: Phase,
    ) -> Result<StreamEventKind, ProviderError> {
        allow_keys(
            obj,
            &["type", "sequence_number", "output_index", "item"],
            "event",
        )?;
        let output_index = index(obj, "output_index")?;
        let item = obj
            .get("item")
            .ok_or_else(|| ProviderError::MissingField("event.item".to_string()))?;
        let mut view = OutputView::new(self.encrypted_policy);
        let kind = view.decode_item(&self.parser, item, output_index)?;
        let obj = item.as_object().expect("decode_item accepted an object");
        // Stream items are addressed by `item_id` in later events.
        let id = non_empty_string(obj, "id", "event.item")?.to_string();
        let arguments = match kind {
            OutputItemKind::FunctionCall => {
                Some(required_string(obj, "arguments", "event.item")?.to_string())
            }
            OutputItemKind::CustomToolCall => {
                Some(required_string(obj, "input", "event.item")?.to_string())
            }
            _ => None,
        };
        Ok(StreamEventKind::OutputItem {
            phase,
            output_index,
            item: StreamItem {
                kind,
                id,
                texts: view.texts,
                tool_call: view.tool_calls.pop(),
                arguments,
                has_encrypted_content: !view.encrypted.is_empty(),
                message_phase: match kind {
                    OutputItemKind::Message => item_phase(obj),
                    _ => None,
                },
            },
        })
    }
}

/// Put an event's labels in the order the released bytes carry them. The
/// raw walk must find exactly the labels the decoder validated.
fn order_labels(kind: &mut StreamEventKind, data: &[u8]) -> Result<(), ProviderError> {
    use StreamEventKind::*;
    let (labels, shape) = match kind {
        ResponseCreated { response }
        | ResponseInProgress { response }
        | ResponseCompleted { response }
        | ResponseIncomplete { response } => (response.labels_mut(), responses_labels::LIFECYCLE),
        _ => return Ok(()),
    };
    let ordered = responses_labels::wire_order(data, shape)
        .ok_or_else(|| invalid("event labels could not be ordered"))?;
    let (mut found, mut validated) = (ordered.clone(), labels.clone());
    found.sort();
    validated.sort();
    if found != validated {
        return Err(invalid("event labels could not be ordered"));
    }
    *labels = ordered;
    Ok(())
}

/// Which lifecycle event a `response.*` payload arrived as.
#[derive(Clone, Copy)]
enum Lifecycle {
    Created,
    InProgress,
    Completed,
    Incomplete,
    Failed,
}

/// `response.metadata`: closed on the outside. The contents of `metadata` are
/// provider-defined and change often, so they are not read here and never
/// released; the collector writes an empty object in their place.
fn decode_metadata(obj: &Map<String, Value>) -> Result<StreamEventKind, ProviderError> {
    use DecodeFault::*;
    use DecodePlace as P;
    only_keys(
        obj,
        &["type", "sequence_number", "response_id", "metadata"],
        P::Event,
    )?;
    let response_id = non_empty_string(obj, "response_id", "event")
        .map_err(|_| ProviderError::RefusedAt(P::MetadataResponseId, WrongShape))?
        .to_string();
    if !obj.get("metadata").is_some_and(Value::is_object) {
        return Err(ProviderError::RefusedAt(P::Metadata, WrongShape));
    }
    Ok(StreamEventKind::ResponseMetadata { response_id })
}

fn only_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    place: DecodePlace,
) -> Result<(), ProviderError> {
    if obj.keys().all(|k| allowed.contains(&k.as_str())) {
        Ok(())
    } else {
        Err(ProviderError::RefusedAt(place, DecodeFault::UnsupportedKey))
    }
}

fn decode_content_part(
    obj: &Map<String, Value>,
    phase: Phase,
) -> Result<StreamEventKind, ProviderError> {
    allow_keys(
        obj,
        &[
            "type",
            "sequence_number",
            "item_id",
            "output_index",
            "content_index",
            "part",
        ],
        "event",
    )?;
    let part = obj
        .get("part")
        .ok_or_else(|| ProviderError::MissingField("event.part".to_string()))?;
    let (kind, text) = match part.get("type").and_then(Value::as_str) {
        Some("reasoning_text") => (
            TextSegmentKind::ReasoningContent,
            decode_reasoning_text_part(part)?,
        ),
        _ => {
            let (kind, _, text) = decode_message_part(part, "event.part")?;
            (kind, text)
        }
    };
    Ok(StreamEventKind::ContentPart {
        phase,
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        content_index: index(obj, "content_index")?,
        kind,
        text: text.to_string(),
    })
}

/// Reasoning-content wrapper part (OA-3): exactly `{type: "reasoning_text",
/// text}`. Which item kind may carry it is the assembler's concern.
fn decode_reasoning_text_part(part: &Value) -> Result<&str, ProviderError> {
    let part = part
        .as_object()
        .ok_or_else(|| invalid("event.part must be an object"))?;
    allow_keys(part, &["type", "text"], "event.part")?;
    required_string(part, "text", "event.part")
}

/// Reasoning-summary wrapper. `part` is exactly `{type: "summary_text",
/// text}`; `.done` may add `status`, absent or exactly `incomplete`.
fn decode_summary_part(
    obj: &Map<String, Value>,
    phase: Phase,
) -> Result<StreamEventKind, ProviderError> {
    let mut allowed = vec![
        "type",
        "sequence_number",
        "item_id",
        "output_index",
        "summary_index",
        "part",
    ];
    if phase == Phase::Done {
        allowed.push("status");
    }
    allow_keys(obj, &allowed, "event")?;
    match obj.get("status") {
        None => {}
        Some(Value::String(s)) if s == "incomplete" => {}
        Some(_) => return Err(invalid("event.status must be absent or \"incomplete\"")),
    }
    let part = obj
        .get("part")
        .ok_or_else(|| ProviderError::MissingField("event.part".to_string()))?
        .as_object()
        .ok_or_else(|| invalid("event.part must be an object"))?;
    allow_keys(part, &["type", "text"], "event.part")?;
    if required_string(part, "type", "event.part")? != "summary_text" {
        return Err(invalid("event.part has an unsupported type"));
    }
    Ok(StreamEventKind::ReasoningSummaryPart {
        phase,
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        summary_index: index(obj, "summary_index")?,
        text: required_string(part, "text", "event.part")?.to_string(),
    })
}

fn decode_text_delta(
    obj: &Map<String, Value>,
    kind: TextSegmentKind,
    index_key: &str,
) -> Result<StreamEventKind, ProviderError> {
    let mut allowed = vec![
        "type",
        "sequence_number",
        "item_id",
        "output_index",
        index_key,
        "delta",
    ];
    if kind == TextSegmentKind::OutputText {
        allowed.push("logprobs");
    }
    allow_keys(obj, &allowed, "event")?;
    empty_array_or_absent(obj, "logprobs", "event")?;
    Ok(StreamEventKind::TextDelta {
        kind,
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        part_index: index(obj, index_key)?,
        delta: required_string(obj, "delta", "event")?.to_string(),
    })
}

fn decode_text_done(
    obj: &Map<String, Value>,
    kind: TextSegmentKind,
    index_key: &str,
    done_key: &str,
) -> Result<StreamEventKind, ProviderError> {
    let mut allowed = vec![
        "type",
        "sequence_number",
        "item_id",
        "output_index",
        index_key,
        done_key,
    ];
    if kind == TextSegmentKind::OutputText {
        allowed.push("logprobs");
    }
    allow_keys(obj, &allowed, "event")?;
    empty_array_or_absent(obj, "logprobs", "event")?;
    Ok(StreamEventKind::TextDone {
        kind,
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        part_index: index(obj, index_key)?,
        text: required_string(obj, done_key, "event")?.to_string(),
    })
}

fn decode_arguments_delta(obj: &Map<String, Value>) -> Result<StreamEventKind, ProviderError> {
    allow_keys(
        obj,
        &[
            "type",
            "sequence_number",
            "item_id",
            "output_index",
            "delta",
        ],
        "event",
    )?;
    Ok(StreamEventKind::FunctionCallArgumentsDelta {
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        delta: required_string(obj, "delta", "event")?.to_string(),
    })
}

fn decode_arguments_done(obj: &Map<String, Value>) -> Result<StreamEventKind, ProviderError> {
    allow_keys(
        obj,
        &[
            "type",
            "sequence_number",
            "item_id",
            "output_index",
            "name",
            "arguments",
        ],
        "event",
    )?;
    let name = match obj.get("name") {
        None => None,
        Some(_) => Some(non_empty_string(obj, "name", "event")?.to_string()),
    };
    Ok(StreamEventKind::FunctionCallArgumentsDone {
        item_id: non_empty_string(obj, "item_id", "event")?.to_string(),
        output_index: index(obj, "output_index")?,
        name,
        arguments: required_string(obj, "arguments", "event")?.to_string(),
    })
}

fn decode_custom_input(
    obj: &Map<String, Value>,
    done: bool,
) -> Result<StreamEventKind, ProviderError> {
    let field = if done { "input" } else { "delta" };
    allow_keys(
        obj,
        &["type", "sequence_number", "item_id", "output_index", field],
        "event",
    )?;
    let item_id = non_empty_string(obj, "item_id", "event")?.to_owned();
    let output_index = index(obj, "output_index")?;
    let raw = required_string(obj, field, "event")?.to_owned();
    Ok(if done {
        StreamEventKind::CustomToolCallInputDone {
            item_id,
            output_index,
            input: raw,
        }
    } else {
        StreamEventKind::CustomToolCallInputDelta {
            item_id,
            output_index,
            delta: raw,
        }
    })
}

/// Top-level `error`: validate shape, expose nothing.
fn decode_error(obj: &Map<String, Value>) -> Result<StreamEventKind, ProviderError> {
    allow_keys(
        obj,
        &["type", "sequence_number", "code", "message", "param"],
        "event",
    )?;
    optional_string(obj, "code", "event")?;
    optional_string(obj, "param", "event")?;
    required_string(obj, "message", "event")?;
    Ok(StreamEventKind::Error)
}

/// Required non-negative integer. Negative, fractional, exponent, and
/// beyond-u64 forms all fail.
fn index_u64(obj: &Map<String, Value>, key: &str) -> Result<u64, ProviderError> {
    match obj.get(key) {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| invalid(format!("event.{key} must be a non-negative integer"))),
        None => Err(ProviderError::MissingField(format!("event.{key}"))),
    }
}

fn index(obj: &Map<String, Value>, key: &str) -> Result<usize, ProviderError> {
    usize::try_from(index_u64(obj, key)?)
        .map_err(|_| invalid(format!("event.{key} is out of range")))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MARKER: &str = "ATTACKER_BYTES_7f3a";

    const RESPONSE_PENDING: &str = r#"{"id":"resp_1","object":"response","created_at":1761650000,"status":"in_progress","error":null,"incomplete_details":null,"model":"gpt-test-2026","output":[],"tools":[],"tool_choice":"auto","usage":null,"metadata":{}}"#;

    /// Exact raw payload for every accepted event type.
    fn accepted_fixtures() -> Vec<(&'static str, String)> {
        let completed = r#"{"id":"resp_1","object":"response","status":"completed","error":null,"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hi","annotations":[],"logprobs":[]}]},{"type":"function_call","id":"fc_1","status":"completed","call_id":"call_1","name":"get","arguments":"{\"a\":1}"}],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}"#;
        let incomplete = r#"{"id":"resp_1","object":"response","status":"incomplete","error":null,"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","id":"msg_1","status":"incomplete","role":"assistant","content":[{"type":"output_text","text":"Hi"}]}]}"#;
        let failed = r#"{"id":"resp_1","object":"response","status":"failed","error":{"code":"server_error","message":"boom"},"output":[]}"#;
        vec![
            ("response.created", format!(r#"{{"type":"response.created","sequence_number":0,"response":{RESPONSE_PENDING}}}"#)),
            ("response.in_progress", format!(r#"{{"type":"response.in_progress","sequence_number":1,"response":{}}}"#, RESPONSE_PENDING.replace("in_progress", "queued"))),
            ("response.completed", format!(r#"{{"type":"response.completed","sequence_number":20,"response":{completed}}}"#)),
            ("response.incomplete", format!(r#"{{"type":"response.incomplete","sequence_number":20,"response":{incomplete}}}"#)),
            ("response.failed", format!(r#"{{"type":"response.failed","sequence_number":20,"response":{failed}}}"#)),
            ("response.output_item.added", r#"{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"type":"message","id":"msg_1","status":"in_progress","role":"assistant","content":[]}}"#.to_string()),
            ("response.output_item.done", r#"{"type":"response.output_item.done","sequence_number":9,"output_index":1,"item":{"type":"function_call","id":"fc_1","status":"completed","call_id":"call_1","name":"get","arguments":"{\"a\":1}"}}"#.to_string()),
            ("response.content_part.added", r#"{"type":"response.content_part.added","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}"#.to_string()),
            ("response.content_part.done", r#"{"type":"response.content_part.done","sequence_number":6,"item_id":"msg_1","output_index":0,"content_index":1,"part":{"type":"refusal","refusal":"No."}}"#.to_string()),
            ("response.output_text.delta", r#"{"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"Hi","logprobs":[]}"#.to_string()),
            ("response.output_text.done", r#"{"type":"response.output_text.done","sequence_number":5,"item_id":"msg_1","output_index":0,"content_index":0,"text":"Hi","logprobs":[]}"#.to_string()),
            ("response.refusal.delta", r#"{"type":"response.refusal.delta","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":1,"delta":"No"}"#.to_string()),
            ("response.refusal.done", r#"{"type":"response.refusal.done","sequence_number":5,"item_id":"msg_1","output_index":0,"content_index":1,"refusal":"No."}"#.to_string()),
            ("response.reasoning_summary_part.added", r#"{"type":"response.reasoning_summary_part.added","sequence_number":3,"item_id":"rs_1","output_index":0,"summary_index":2,"part":{"type":"summary_text","text":""}}"#.to_string()),
            ("response.reasoning_summary_part.done", r#"{"type":"response.reasoning_summary_part.done","sequence_number":6,"item_id":"rs_1","output_index":0,"summary_index":2,"part":{"type":"summary_text","text":"S1"}}"#.to_string()),
            ("response.reasoning_summary_text.delta", r#"{"type":"response.reasoning_summary_text.delta","sequence_number":4,"item_id":"rs_1","output_index":0,"summary_index":2,"delta":"S"}"#.to_string()),
            ("response.reasoning_summary_text.done", r#"{"type":"response.reasoning_summary_text.done","sequence_number":5,"item_id":"rs_1","output_index":0,"summary_index":2,"text":"S1"}"#.to_string()),
            ("response.reasoning_text.delta", r#"{"type":"response.reasoning_text.delta","sequence_number":4,"item_id":"rs_1","output_index":0,"content_index":0,"delta":"R"}"#.to_string()),
            ("response.reasoning_text.done", r#"{"type":"response.reasoning_text.done","sequence_number":5,"item_id":"rs_1","output_index":0,"content_index":0,"text":"R1"}"#.to_string()),
            ("response.function_call_arguments.delta", r#"{"type":"response.function_call_arguments.delta","sequence_number":7,"item_id":"fc_1","output_index":1,"delta":"{\"a\""}"#.to_string()),
            ("response.function_call_arguments.done", r#"{"type":"response.function_call_arguments.done","sequence_number":8,"item_id":"fc_1","output_index":1,"name":"get","arguments":"{\"a\":1}"}"#.to_string()),
            ("error", r#"{"type":"error","sequence_number":3,"code":"rate_limit_exceeded","message":"slow down","param":null}"#.to_string()),
        ]
    }

    fn decode(name: Option<&str>, data: &str) -> Result<StreamEvent, ProviderError> {
        OpenAiResponsesStreamDecoder::new().decode_event(name, data.as_bytes())
    }

    #[test]
    fn custom_lifecycle_input_events_accept_freeform_text() {
        for payload in [
            serde_json::json!({"type": "response.custom_tool_call_input.delta", "sequence_number": 1,
                "item_id": "ctc_read", "output_index": 0, "delta": "not JSON {literal}"}),
            serde_json::json!({"type": "response.custom_tool_call_input.done", "sequence_number": 2,
                "item_id": "ctc_read", "output_index": 0, "input": "not JSON {literal}"}),
        ] {
            assert!(decode(None, &payload.to_string()).is_ok());
        }
    }

    fn decode_value(name: &str, data: &Value) -> Result<StreamEvent, ProviderError> {
        decode(Some(name), &serde_json::to_string(data).unwrap())
    }

    fn fixture(name: &str) -> String {
        accepted_fixtures()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no fixture {name}"))
            .1
    }

    fn fixture_value(name: &str) -> Value {
        serde_json::from_str(&fixture(name)).unwrap()
    }

    fn assert_fails_without_echo(result: Result<StreamEvent, ProviderError>, label: &str) {
        let err = match result {
            Ok(ev) => panic!("{label}: expected fail-closed decode, got {ev:?}"),
            Err(e) => e,
        };
        assert!(
            !err.to_string().contains(MARKER) && !format!("{err:?}").contains(MARKER),
            "{label}: error echoes payload bytes: {err}"
        );
    }

    #[test]
    fn every_accepted_event_decodes_with_and_without_event_name() {
        for (name, data) in accepted_fixtures() {
            let named = decode(Some(name), &data).unwrap_or_else(|e| panic!("{name}: {e}"));
            let unnamed = decode(None, &data).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(named, unnamed, "{name}");
            assert_eq!(named.kind.wire_type(), name);
        }
    }

    #[test]
    fn accepted_events_expose_decoder_owned_fields() {
        use StreamEventKind::*;
        use TextSegmentKind::*;
        let ev = |name: &str| decode(Some(name), &fixture(name)).unwrap();

        let created = ev("response.created");
        assert_eq!(created.sequence_number, 0);
        let ResponseCreated { response } = created.kind else {
            panic!("created")
        };
        assert!(response.texts().is_empty() && response.tool_calls().is_empty());
        assert!(matches!(
            ev("response.in_progress").kind,
            ResponseInProgress { .. }
        ));

        let ResponseCompleted { response } = ev("response.completed").kind else {
            panic!("completed")
        };
        assert_eq!(response.texts()[0].text(), "Hi");
        assert_eq!(response.tool_calls()[0].arguments, json!({"a": 1}));
        assert!(matches!(
            ev("response.incomplete").kind,
            ResponseIncomplete { .. }
        ));
        assert_eq!(ev("response.failed").kind, ResponseFailed);
        assert_eq!(ev("error").kind, Error);

        let added = ev("response.output_item.added");
        assert_eq!(
            added.kind,
            OutputItem {
                phase: Phase::Added,
                output_index: 0,
                item: StreamItem {
                    kind: OutputItemKind::Message,
                    id: "msg_1".into(),
                    texts: vec![],
                    tool_call: None,
                    arguments: None,
                    has_encrypted_content: false,
                    message_phase: None,
                },
            }
        );
        let OutputItem {
            phase,
            output_index,
            item,
        } = ev("response.output_item.done").kind
        else {
            panic!("item done")
        };
        assert_eq!(
            (phase, output_index, item.kind),
            (Phase::Done, 1, OutputItemKind::FunctionCall)
        );
        assert_eq!(
            item.tool_call,
            Some(ToolCall {
                id: "call_1".into(),
                name: "get".into(),
                arguments: json!({"a": 1}),
            })
        );
        assert_eq!(item.arguments.as_deref(), Some("{\"a\":1}"));

        assert_eq!(
            ev("response.content_part.done").kind,
            ContentPart {
                phase: Phase::Done,
                item_id: "msg_1".into(),
                output_index: 0,
                content_index: 1,
                kind: Refusal,
                text: "No.".into(),
            }
        );
        assert!(matches!(
            ev("response.content_part.added").kind,
            ContentPart {
                phase: Phase::Added,
                kind: OutputText,
                ..
            }
        ));

        let delta = |kind, item: &str, part_index, s: &str| TextDelta {
            kind,
            item_id: item.into(),
            output_index: 0,
            part_index,
            delta: s.into(),
        };
        let done = |kind, item: &str, part_index, s: &str| TextDone {
            kind,
            item_id: item.into(),
            output_index: 0,
            part_index,
            text: s.into(),
        };
        assert_eq!(
            ev("response.output_text.delta").kind,
            delta(OutputText, "msg_1", 0, "Hi")
        );
        assert_eq!(
            ev("response.output_text.done").kind,
            done(OutputText, "msg_1", 0, "Hi")
        );
        assert_eq!(
            ev("response.refusal.delta").kind,
            delta(Refusal, "msg_1", 1, "No")
        );
        assert_eq!(
            ev("response.refusal.done").kind,
            done(Refusal, "msg_1", 1, "No.")
        );
        let summary_part = |phase, s: &str| ReasoningSummaryPart {
            phase,
            item_id: "rs_1".into(),
            output_index: 0,
            summary_index: 2,
            text: s.into(),
        };
        assert_eq!(
            ev("response.reasoning_summary_part.added").kind,
            summary_part(Phase::Added, "")
        );
        assert_eq!(
            ev("response.reasoning_summary_part.done").kind,
            summary_part(Phase::Done, "S1")
        );
        assert_eq!(
            ev("response.reasoning_summary_text.delta").kind,
            delta(ReasoningSummary, "rs_1", 2, "S")
        );
        assert_eq!(
            ev("response.reasoning_summary_text.done").kind,
            done(ReasoningSummary, "rs_1", 2, "S1")
        );
        assert_eq!(
            ev("response.reasoning_text.delta").kind,
            delta(ReasoningContent, "rs_1", 0, "R")
        );
        assert_eq!(
            ev("response.reasoning_text.done").kind,
            done(ReasoningContent, "rs_1", 0, "R1")
        );
        assert_eq!(
            ev("response.function_call_arguments.delta").kind,
            FunctionCallArgumentsDelta {
                item_id: "fc_1".into(),
                output_index: 1,
                delta: "{\"a\"".into(),
            }
        );
    }

    #[test]
    fn output_item_keeps_exact_function_arguments_wire_string() {
        let raw = " { \"b\" : [1, 2] , \"a\" : \"\\u0041\" } ";
        let mut v = fixture_value("response.output_item.done");
        v["item"]["arguments"] = json!(raw);
        let StreamEventKind::OutputItem { item, .. } =
            decode_value("response.output_item.done", &v).unwrap().kind
        else {
            panic!("item")
        };
        assert_eq!(item.arguments.as_deref(), Some(raw));
        assert_eq!(
            item.tool_call.unwrap().arguments,
            json!({"a": "A", "b": [1, 2]})
        );

        let StreamEventKind::OutputItem { item, .. } = decode(
            Some("response.output_item.added"),
            &fixture("response.output_item.added"),
        )
        .unwrap()
        .kind
        else {
            panic!("item")
        };
        assert_eq!(item.arguments, None, "message items carry no arguments");
    }

    #[test]
    fn function_arguments_done_preserves_exact_wire_string() {
        // Whitespace, key order, escapes, and even non-JSON survive verbatim;
        // strict parsing belongs to the later assembly stage.
        for args in [
            "{\"a\":1}",
            " { \"b\" : [1, 2] , \"a\" : \"\\u0041\\n\" } ",
            "{\"a\":1,\"a\":2}",
            "",
            "{\"unterminated\"",
        ] {
            let mut v = fixture_value("response.function_call_arguments.done");
            v["arguments"] = json!(args);
            v.as_object_mut().unwrap().remove("name");
            let ev = decode_value("response.function_call_arguments.done", &v).unwrap();
            assert_eq!(
                ev.kind,
                StreamEventKind::FunctionCallArgumentsDone {
                    item_id: "fc_1".into(),
                    output_index: 1,
                    name: None,
                    arguments: args.to_string(),
                }
            );
        }
    }

    #[test]
    fn deltas_preserve_newlines_quotes_and_escapes() {
        let raw = r#"{"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"line1\nline2 \"q\" \\ é \r\n\n"}"#;
        let ev = decode(Some("response.output_text.delta"), raw).unwrap();
        let StreamEventKind::TextDelta { delta, .. } = ev.kind else {
            panic!()
        };
        assert_eq!(delta, "line1\nline2 \"q\" \\ \u{e9} \r\n\n");
    }

    #[test]
    fn event_name_must_equal_type() {
        let data = fixture("response.output_text.delta");
        for name in [
            "response.output_text.done",
            "",
            "response.output_text.delta ",
            "RESPONSE.OUTPUT_TEXT.DELTA",
            MARKER,
        ] {
            let result = decode(Some(name), &data);
            let msg = result
                .as_ref()
                .err()
                .map(ToString::to_string)
                .unwrap_or_default();
            assert!(msg.contains("does not match"), "{name:?}: {msg}");
            assert_fails_without_echo(result, name);
        }
    }

    #[test]
    fn done_sentinel_and_non_events_fail_closed() {
        let truncated = format!("{{\"type\":\"{MARKER}\"");
        let trailing = format!("{} {MARKER}", fixture("response.refusal.delta"));
        let two_payloads = format!(
            "{}\n{}",
            fixture("response.refusal.delta"),
            fixture("response.refusal.done")
        );
        let array = format!("[{}]", fixture("response.refusal.delta"));
        for data in [
            "[DONE]",
            " [DONE]\n",
            "",
            "null",
            "\"response.created\"",
            truncated.as_str(),
            trailing.as_str(),
            two_payloads.as_str(),
            array.as_str(),
        ] {
            assert_fails_without_echo(decode(None, data), data);
        }
        assert!(decode(None, "[DONE]")
            .unwrap_err()
            .to_string()
            .contains("[DONE]"));
    }

    #[test]
    fn unknown_and_unsupported_event_types_fail_closed() {
        let types = [
            "response.queued",
            "response.output_audio.delta",
            "response.output_audio.done",
            "response.output_audio_transcript.delta",
            "response.audio.delta",
            "response.audio.transcript.delta",
            "response.image_generation_call.partial_image",
            "response.image_generation_call.completed",
            "response.web_search_call.in_progress",
            "response.file_search_call.searching",
            "response.code_interpreter_call_code.delta",
            "response.mcp_call_arguments.delta",
            "response.mcp_list_tools.completed",
            "response.custom_tool_call_input.delta",
            "response.output_text.annotation.added",
            "response.reasoning_summary_part.delta",
            "response.reasoning_summary_part",
            "response.output_text",
            "response.output_text.added",
            "response.output_item.delta",
            "response.function_call_arguments.added",
            "response.output_text.delta.extra",
            "Response.Completed",
            MARKER,
        ];
        for t in types {
            let data = json!({"type": t, "sequence_number": 1, "item_id": "x",
                "output_index": 0, "content_index": 0, "delta": MARKER});
            assert_fails_without_echo(decode_value(t, &data), t);
        }
        for bad in [
            json!({}),
            json!({"type": 1, "sequence_number": 0}),
            json!({"type": null}),
        ] {
            assert_fails_without_echo(decode(None, &bad.to_string()), "bad type");
        }
    }

    #[test]
    fn duplicate_keys_including_escaped_aliases_fail_closed() {
        let cases = [
            format!(
                r#"{{"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"ok","delta":"{MARKER}"}}"#
            ),
            format!(
                r#"{{"type":"response.output_text.delta","type":"error","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"{MARKER}"}}"#
            ),
            format!(
                r#"{{"type":"response.content_part.added","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"part":{{"type":"output_text","text":"","text":"{MARKER}"}}}}"#
            ),
            format!(
                r#"{{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{{"type":"message","id":"msg_1","role":"assistant","content":[],"role":"{MARKER}"}}}}"#
            ),
            format!(
                r#"{{"type":"response.created","sequence_number":0,"response":{{"object":"response","status":"queued","output":[],"output":["{MARKER}"]}}}}"#
            ),
        ];
        for data in cases {
            serde_json::from_str::<Value>(&data).unwrap();
            let result = decode(None, &data);
            let msg = result
                .as_ref()
                .err()
                .map(ToString::to_string)
                .unwrap_or_default();
            assert!(msg.contains("duplicate"), "{msg}");
            assert_fails_without_echo(result, "duplicate");
        }
    }

    #[test]
    fn indexes_must_be_non_negative_integers() {
        let base = fixture("response.output_text.delta");
        let bad = [
            "-1",
            "1.5",
            "1.0",
            "1e2",
            "18446744073709551616",
            "\"0\"",
            "null",
            "true",
            "[0]",
        ];
        for key in ["sequence_number", "output_index", "content_index"] {
            for value in bad {
                let mut v: Value = serde_json::from_str(&base).unwrap();
                v[key] = json!(0);
                let raw = serde_json::to_string(&v)
                    .unwrap()
                    .replace(&format!("\"{key}\":0"), &format!("\"{key}\":{value}"));
                assert_fails_without_echo(decode(None, &raw), &format!("{key}={value}"));
            }
            let mut v: Value = serde_json::from_str(&base).unwrap();
            v.as_object_mut().unwrap().remove(key);
            assert_fails_without_echo(decode(None, &v.to_string()), &format!("missing {key}"));
        }
        let mut v = fixture_value("response.output_text.delta");
        v["sequence_number"] = json!(u64::MAX);
        v["output_index"] = json!(0);
        assert_eq!(
            decode(None, &v.to_string()).unwrap().sequence_number,
            u64::MAX
        );
    }

    #[test]
    fn ids_and_names_must_be_non_empty_strings() {
        let cases: Vec<(&str, &str, Value)> = vec![
            ("response.output_text.delta", "/item_id", json!("")),
            ("response.output_text.delta", "/item_id", json!(1)),
            ("response.refusal.done", "/item_id", json!(null)),
            ("response.content_part.added", "/item_id", json!("")),
            (
                "response.reasoning_summary_part.added",
                "/item_id",
                json!(""),
            ),
            (
                "response.reasoning_summary_part.done",
                "/item_id",
                json!(null),
            ),
            (
                "response.function_call_arguments.delta",
                "/item_id",
                json!(""),
            ),
            (
                "response.function_call_arguments.done",
                "/item_id",
                json!(""),
            ),
            ("response.function_call_arguments.done", "/name", json!("")),
            (
                "response.function_call_arguments.done",
                "/name",
                json!(null),
            ),
            ("response.output_item.added", "/item/id", json!("")),
            ("response.output_item.added", "/item/id", json!(null)),
            ("response.output_item.done", "/item/name", json!("")),
            ("response.output_item.done", "/item/call_id", json!("")),
        ];
        for (name, path, value) in cases {
            let mut v = fixture_value(name);
            *v.pointer_mut(path).unwrap() = value;
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} {path}"));
        }
        let mut v = fixture_value("response.output_item.added");
        v["item"].as_object_mut().unwrap().remove("id");
        assert_fails_without_echo(decode_value("response.output_item.added", &v), "item id");
    }

    #[test]
    fn non_string_text_fields_fail_closed() {
        let cases = [
            ("response.output_text.delta", "/delta"),
            ("response.output_text.done", "/text"),
            ("response.refusal.delta", "/delta"),
            ("response.refusal.done", "/refusal"),
            ("response.reasoning_summary_text.done", "/text"),
            ("response.reasoning_text.delta", "/delta"),
            ("response.function_call_arguments.delta", "/delta"),
            ("response.function_call_arguments.done", "/arguments"),
            ("response.content_part.added", "/part/text"),
            ("response.reasoning_summary_part.added", "/part/text"),
            ("response.reasoning_summary_part.done", "/part/text"),
            ("error", "/message"),
        ];
        for (name, path) in cases {
            for value in [json!({"v": MARKER}), json!([MARKER]), json!(null), json!(1)] {
                let mut v = fixture_value(name);
                *v.pointer_mut(path).unwrap() = value;
                assert_fails_without_echo(decode_value(name, &v), &format!("{name} {path}"));
            }
            let mut v = fixture_value(name);
            let (parent, key) = path.rsplit_once('/').unwrap();
            v.pointer_mut(parent)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(key);
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} missing {path}"));
        }
    }

    #[test]
    fn obfuscation_and_logprob_content_fail_closed() {
        for name in [
            "response.output_text.delta",
            "response.refusal.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.function_call_arguments.delta",
        ] {
            let mut v = fixture_value(name);
            v["obfuscation"] = json!(MARKER);
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} obfuscation"));
        }
        for name in ["response.output_text.delta", "response.output_text.done"] {
            let mut v = fixture_value(name);
            v["logprobs"] = json!([{"token": MARKER, "logprob": -0.1}]);
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} logprobs"));
        }
        for name in ["response.refusal.delta", "response.reasoning_text.done"] {
            let mut v = fixture_value(name);
            v["logprobs"] = json!([]);
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} logprobs"));
        }
        let mut v = fixture_value("response.content_part.added");
        v["part"]["annotations"] = json!([{"type": "url_citation", "url": MARKER}]);
        assert_fails_without_echo(
            decode_value("response.content_part.added", &v),
            "annotations",
        );
    }

    #[test]
    fn unsupported_items_and_parts_fail_closed() {
        for t in [
            "web_search_call",
            "file_search_call",
            "image_generation_call",
            "code_interpreter_call",
            "computer_call",
            "mcp_call",
            "custom_tool_call",
            MARKER,
        ] {
            let mut v = fixture_value("response.output_item.added");
            v["item"] = json!({"type": t, "id": "x", "status": "in_progress", "result": MARKER});
            assert_fails_without_echo(decode_value("response.output_item.added", &v), t);
        }
        let mut v = fixture_value("response.output_item.done");
        v["item"] = json!({"type": "reasoning", "id": "rs_1", "summary": [],
            "encrypted_content": format!("{MARKER}!")});
        assert_fails_without_echo(decode_value("response.output_item.done", &v), "encrypted");

        for part in [
            json!({"type": "output_audio", "data": MARKER, "transcript": MARKER}),
            json!({"type": "output_image", "image_url": MARKER}),
            json!({"type": "output_file", "file_id": MARKER}),
            json!({"type": "summary_text", "text": MARKER}),
            json!({"type": MARKER, "text": MARKER}),
            json!(MARKER),
        ] {
            let mut v = fixture_value("response.content_part.added");
            v["part"] = part;
            assert_fails_without_echo(decode_value("response.content_part.added", &v), "part");
        }
    }

    // -- reasoning content wrapper (OA-3) ------------------------------------

    #[test]
    fn reasoning_text_content_part_decodes_closed() {
        for (name, phase) in [
            ("response.content_part.added", Phase::Added),
            ("response.content_part.done", Phase::Done),
        ] {
            let mut v = fixture_value(name);
            v["item_id"] = json!("rs_1");
            v["part"] = json!({"type": "reasoning_text", "text": "R1"});
            assert_eq!(
                decode_value(name, &v).unwrap().kind,
                StreamEventKind::ContentPart {
                    phase,
                    item_id: "rs_1".into(),
                    output_index: 0,
                    content_index: v["content_index"].as_u64().unwrap() as usize,
                    kind: TextSegmentKind::ReasoningContent,
                    text: "R1".into(),
                }
            );
            for part in [
                json!({"type": "reasoning_text"}),
                json!({"type": "reasoning_text", "text": null}),
                json!({"type": "reasoning_text", "text": 1}),
                json!({"type": "reasoning_text", "text": MARKER, "annotations": []}),
                json!({"type": "reasoning_text", "text": MARKER, "logprobs": []}),
                json!({"type": "reasoning_text", "text": MARKER, "obfuscation": MARKER}),
                json!({"type": "reasoning_text", "refusal": MARKER}),
                json!({"type": "Reasoning_Text", "text": MARKER}),
            ] {
                let mut v = fixture_value(name);
                v["part"] = part.clone();
                assert_fails_without_echo(decode_value(name, &v), &format!("{name} {part}"));
            }
            // The message-part forms stay closed to their own fields.
            let mut v = fixture_value(name);
            v["part"] = json!({"type": "output_text", "text": MARKER, "obfuscation": MARKER});
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} output_text"));
        }
    }

    // -- reasoning summary wrapper (OA-R2b2a) -------------------------------

    #[test]
    fn summary_part_done_status_is_absent_or_incomplete_only() {
        let name = "response.reasoning_summary_part.done";
        let base = decode_value(name, &fixture_value(name)).unwrap();
        let mut v = fixture_value(name);
        v["status"] = json!("incomplete");
        // Validated, not carried: the decoded event equals the status-free one.
        assert_eq!(decode_value(name, &v).unwrap(), base);
        for status in [
            json!(null),
            json!("completed"),
            json!("in_progress"),
            json!("Incomplete"),
            json!("incomplete "),
            json!(""),
            json!(MARKER),
            json!(1),
            json!(true),
            json!(["incomplete"]),
            json!({"v": "incomplete"}),
        ] {
            let mut v = fixture_value(name);
            v["status"] = status.clone();
            assert_fails_without_echo(decode_value(name, &v), &format!("status {status}"));
        }
        // `.added` carries no status at all.
        let added = "response.reasoning_summary_part.added";
        let mut v = fixture_value(added);
        v["status"] = json!("incomplete");
        assert_fails_without_echo(decode_value(added, &v), "added status");
    }

    #[test]
    fn summary_part_shape_is_closed() {
        for name in [
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_part.done",
        ] {
            let parts = [
                json!({"type": "reasoning_text", "text": MARKER}),
                json!({"type": "output_text", "text": MARKER}),
                json!({"type": "Summary_Text", "text": MARKER}),
                json!({"text": MARKER}),
                json!({"type": null, "text": MARKER}),
                json!({"type": "summary_text", "text": MARKER, "annotations": []}),
                json!({"type": "summary_text", "text": MARKER, "obfuscation": MARKER}),
                json!(MARKER),
                json!([MARKER]),
                json!(null),
            ];
            for part in parts {
                let mut v = fixture_value(name);
                v["part"] = part.clone();
                assert_fails_without_echo(decode_value(name, &v), &format!("{name} {part}"));
            }
            for key in ["part", "item_id", "output_index", "summary_index"] {
                let mut v = fixture_value(name);
                v.as_object_mut().unwrap().remove(key);
                assert_fails_without_echo(decode_value(name, &v), &format!("{name} -{key}"));
            }
            for (key, value) in [
                ("summary_index", json!(-1)),
                ("summary_index", json!("0")),
                ("output_index", json!(1.5)),
                ("content_index", json!(0)),
                ("delta", json!(MARKER)),
                ("text", json!(MARKER)),
            ] {
                let mut v = fixture_value(name);
                v[key] = value;
                assert_fails_without_echo(decode_value(name, &v), &format!("{name} {key}"));
            }
        }
    }

    // -- opaque encrypted_content -------------------------------------------

    fn reasoning_item_event(name: &str, enc: Value) -> Value {
        json!({"type": name, "sequence_number": 2, "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": [],
                "encrypted_content": enc}})
    }

    fn decoded_item(v: &Value, name: &str) -> StreamItem {
        match decode_value(name, v).unwrap().kind {
            StreamEventKind::OutputItem { item, .. } => item,
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn reasoning_item_events_record_opaque_presence_only() {
        for name in ["response.output_item.added", "response.output_item.done"] {
            for (enc, present) in [
                (json!(MARKER), true),
                (json!(""), true),
                (json!(null), false),
            ] {
                let item = decoded_item(&reasoning_item_event(name, enc), name);
                assert_eq!(item.has_encrypted_content, present, "{name}");
                assert!(item.texts.is_empty());
                assert!(!format!("{item:?}").contains(MARKER), "{name} Debug");
            }
            let mut missing = reasoning_item_event(name, json!(null));
            missing["item"]
                .as_object_mut()
                .unwrap()
                .remove("encrypted_content");
            assert!(!decoded_item(&missing, name).has_encrypted_content);
        }
    }

    #[test]
    fn refuse_policy_keeps_stream_decoder_inert() {
        let decoder = OpenAiResponsesStreamDecoder::with_policy(
            StrictJsonParser,
            EncryptedReasoningPolicy::Refuse,
        );
        for enc in [json!(MARKER), json!("")] {
            let v = reasoning_item_event("response.output_item.done", enc);
            let result = decoder.decode_event(None, v.to_string().as_bytes());
            assert_fails_without_echo(result, "refuse policy");
        }
    }

    #[test]
    fn injected_opaque_limits_bound_each_item_occurrence() {
        let limits = OpaqueReasoningLimits {
            max_field_bytes: 4,
            max_total_bytes: 4,
        };
        let decoder = OpenAiResponsesStreamDecoder::with_policy(
            StrictJsonParser,
            EncryptedReasoningPolicy::AcceptOpaque(limits),
        );
        let name = "response.output_item.added";
        let at = |enc: &str| {
            decoder.decode_event(
                None,
                reasoning_item_event(name, json!(enc))
                    .to_string()
                    .as_bytes(),
            )
        };
        assert!(at("AAAA").is_ok(), "exact field bound");
        assert_fails_without_echo(at("AAAAA"), "+1 field");
        assert_fails_without_echo(at(&format!("{MARKER}.")), "charset");
        for enc in [
            json!(1),
            json!([MARKER]),
            json!({"v": MARKER}),
            json!(false),
        ] {
            let result =
                decoder.decode_event(None, reasoning_item_event(name, enc).to_string().as_bytes());
            assert_fails_without_echo(result, "non-string");
        }
    }

    #[test]
    fn opaque_outside_reasoning_output_items_fails_closed() {
        let pending = |name: &str| {
            let mut v = fixture_value(name);
            v["response"]["output"] = json!([{"type": "reasoning", "id": "rs_1",
                "summary": [], "encrypted_content": MARKER}]);
            v
        };
        let mut top_level = fixture_value("response.created");
        top_level["response"]["encrypted_content"] = json!(MARKER);
        let mut on_event = reasoning_item_event("response.output_item.added", json!(null));
        on_event["encrypted_content"] = json!(MARKER);
        let mut on_message = fixture_value("response.output_item.added");
        on_message["item"]["encrypted_content"] = json!(MARKER);
        let mut on_call = fixture_value("response.output_item.done");
        on_call["item"]["encrypted_content"] = json!(MARKER);
        let mut on_part = fixture_value("response.content_part.added");
        on_part["part"]["encrypted_content"] = json!(MARKER);
        let mut on_delta = fixture_value("response.reasoning_summary_text.delta");
        on_delta["encrypted_content"] = json!(MARKER);
        let mut on_message_snapshot = fixture_value("response.completed");
        on_message_snapshot["response"]["output"][0]["encrypted_content"] = json!(MARKER);
        for (label, v) in [
            ("created output", pending("response.created")),
            ("in_progress output", pending("response.in_progress")),
            ("created top level", top_level),
            ("event top level", on_event),
            ("message item", on_message),
            ("function_call item", on_call),
            ("content part", on_part),
            ("summary delta", on_delta),
            ("terminal message", on_message_snapshot),
        ] {
            let name = v["type"].as_str().unwrap().to_string();
            assert_fails_without_echo(decode_value(&name, &v), label);
        }
    }

    #[test]
    fn terminal_snapshot_withholds_opaque_as_continuation() {
        let mut v = fixture_value("response.completed");
        v["response"]["output"] = json!([{"type": "reasoning", "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "S"}], "encrypted_content": MARKER}]);
        let StreamEventKind::ResponseCompleted { response } =
            decode_value("response.completed", &v).unwrap().kind
        else {
            panic!("completed")
        };
        assert_eq!(
            response
                .encrypted_continuation(0)
                .map(|c| c.expose_ciphertext()),
            Some(MARKER)
        );
        assert_eq!(response.texts()[0].text(), "S");
        assert!(!format!("{response:?}").contains(MARKER));
        assert!(!String::from_utf8(response.to_json_bytes())
            .unwrap()
            .contains(MARKER));
    }

    #[test]
    fn lifecycle_response_shapes_fail_closed() {
        let item = json!({"type": "message", "id": "m", "role": "assistant",
            "content": [{"type": "output_text", "text": MARKER}]});
        let cases: Vec<(&str, &str, Value)> = vec![
            ("response.created", "/response/output", json!([item])),
            ("response.in_progress", "/response/output", json!([item])),
            ("response.created", "/response/status", json!("completed")),
            (
                "response.created",
                "/response/error",
                json!({"code": "x", "message": MARKER}),
            ),
            (
                "response.completed",
                "/response/status",
                json!("incomplete"),
            ),
            ("response.completed", "/response/status", json!("failed")),
            (
                "response.completed",
                "/response/error",
                json!({"code": "x", "message": MARKER}),
            ),
            (
                "response.completed",
                "/response/output/1",
                json!({"type": "web_search_call", "id": "w", "action": {"query": MARKER}}),
            ),
            (
                "response.completed",
                "/response/output/0/content/0/annotations",
                json!([{"type": "url_citation", "title": MARKER}]),
            ),
            (
                "response.completed",
                "/response/output/1/arguments",
                json!(format!("{{\"a\":1,\"a\":\"{MARKER}\"}}")),
            ),
            (
                "response.incomplete",
                "/response/status",
                json!("completed"),
            ),
            ("response.failed", "/response/status", json!("completed")),
            ("response.failed", "/response/error", json!(null)),
            ("response.failed", "/response/error", json!(MARKER)),
            (
                "response.failed",
                "/response/error/message",
                json!({"v": MARKER}),
            ),
            ("response.failed", "/response/error/code", json!([MARKER])),
            ("response.completed", "/response", json!(MARKER)),
            ("response.completed", "/response", json!(null)),
        ];
        for (name, path, value) in cases {
            let mut v = fixture_value(name);
            *v.pointer_mut(path)
                .unwrap_or_else(|| panic!("{name} {path}")) = value;
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} {path}"));
        }
        for (name, key) in [
            ("response.created", "status"),
            ("response.completed", "status"),
            ("response.failed", "error"),
            ("response.completed", "output"),
        ] {
            let mut v = fixture_value(name);
            v["response"].as_object_mut().unwrap().remove(key);
            assert_fails_without_echo(decode_value(name, &v), &format!("{name} missing {key}"));
        }
        let mut v = fixture_value("response.completed");
        v.as_object_mut().unwrap().remove("response");
        assert_fails_without_echo(decode_value("response.completed", &v), "missing response");
    }

    #[test]
    fn failed_and_error_events_never_expose_provider_text() {
        let mut failed = fixture_value("response.failed");
        failed["response"]["error"] = json!({"code": MARKER, "message": MARKER});
        let mut error = fixture_value("error");
        error["code"] = json!(MARKER);
        error["message"] = json!(MARKER);
        error["param"] = json!(MARKER);
        for (name, v) in [("response.failed", failed), ("error", error)] {
            let ev = decode_value(name, &v).unwrap();
            assert!(!format!("{ev:?}").contains(MARKER), "{name}");
        }
    }

    /// Mutation sweep: inject a model-visible-looking field at every object
    /// boundary of every accepted fixture; each must fail closed without echo.
    #[test]
    fn unexpected_fields_at_every_object_boundary_fail_closed() {
        fn object_pointers(v: &Value, at: String, out: &mut Vec<String>) {
            match v {
                Value::Object(obj) => {
                    for (k, child) in obj {
                        object_pointers(child, format!("{at}/{k}"), out);
                    }
                    out.push(at);
                }
                Value::Array(items) => {
                    for (i, child) in items.iter().enumerate() {
                        object_pointers(child, format!("{at}/{i}"), out);
                    }
                }
                _ => {}
            }
        }
        // Free-form maps whose keys are caller data, not schema.
        let open_maps = ["/response/metadata"];
        let mut swept = 0;
        for (name, data) in accepted_fixtures() {
            let base: Value = serde_json::from_str(&data).unwrap();
            let mut boundaries = Vec::new();
            object_pointers(&base, String::new(), &mut boundaries);
            for at in boundaries
                .iter()
                .filter(|p| !open_maps.contains(&p.as_str()))
            {
                for field in ["smuggled", "obfuscation", "transcript", "text_extra"] {
                    let mut v = base.clone();
                    v.pointer_mut(at)
                        .unwrap()
                        .as_object_mut()
                        .unwrap()
                        .insert(field.to_string(), json!(MARKER));
                    assert_fails_without_echo(
                        decode_value(name, &v),
                        &format!("{name}: {field} at {at:?}"),
                    );
                    swept += 1;
                }
            }
        }
        assert!(swept > 100, "sweep covered only {swept} boundaries");
    }

    struct RecordingParser(std::sync::Mutex<Vec<Vec<u8>>>);

    impl JsonParser for RecordingParser {
        fn parse(&self, bytes: &[u8]) -> Result<Value, JsonParseError> {
            self.0.lock().unwrap().push(bytes.to_vec());
            StrictJsonParser.parse(bytes)
        }
    }

    #[test]
    fn decoder_reads_payload_and_nested_arguments_through_injected_parser() {
        let decoder =
            OpenAiResponsesStreamDecoder::with_parser(RecordingParser(Default::default()));
        let data = fixture("response.output_item.done");
        decoder
            .decode_event(Some("response.output_item.done"), data.as_bytes())
            .unwrap();
        // Arguments-done stays unparsed: only the payload goes through.
        let args_done = fixture("response.function_call_arguments.done");
        decoder.decode_event(None, args_done.as_bytes()).unwrap();
        let seen = decoder.parser.0.lock().unwrap();
        assert_eq!(
            *seen,
            vec![
                data.into_bytes(),
                b"{\"a\":1}".to_vec(),
                args_done.into_bytes()
            ]
        );
    }

    struct RefusingParser;

    impl JsonParser for RefusingParser {
        fn parse(&self, _: &[u8]) -> Result<Value, JsonParseError> {
            Err(JsonParseError::DuplicateKey)
        }
    }

    #[test]
    fn injected_parser_verdict_is_authoritative() {
        let decoder = OpenAiResponsesStreamDecoder::with_parser(RefusingParser);
        let err = decoder
            .decode_event(None, fixture("response.refusal.delta").as_bytes())
            .unwrap_err();
        assert!(err.to_string().contains("duplicate"));
    }
}
