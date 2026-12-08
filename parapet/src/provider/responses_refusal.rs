// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Content-free reason for refusing an upstream Responses stream.
//!
//! A record is written as fixed labels and numbers only. Operational errors are
//! turned into labels by exhaustive matches, so a new error variant does not
//! compile until someone chooses its label here.

use super::responses_sse::SseCollectError;
use super::responses_stream_state::{StreamLimit, StreamStateError};
use super::ProviderError;
use serde::ser::{SerializeStruct, Serializer};
use serde::Serialize;

/// Event a decode failure belongs to. Unlisted names are `Unknown`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Created,
    InProgress,
    Completed,
    Incomplete,
    Failed,
    OutputItem,
    ContentPart,
    ReasoningSummaryPart,
    OutputText,
    Refusal,
    ReasoningSummaryText,
    ReasoningText,
    FunctionCallArguments,
    CustomToolCallInput,
    Metadata,
    Error,
    Unknown,
}

impl EventKind {
    /// Classify a wire event type; the text itself is not kept.
    pub fn classify(wire_type: &str) -> Self {
        match wire_type {
            "response.created" => Self::Created,
            "response.in_progress" => Self::InProgress,
            "response.completed" => Self::Completed,
            "response.incomplete" => Self::Incomplete,
            "response.failed" => Self::Failed,
            "response.output_item.added" | "response.output_item.done" => Self::OutputItem,
            "response.content_part.added" | "response.content_part.done" => Self::ContentPart,
            "response.reasoning_summary_part.added" | "response.reasoning_summary_part.done" => {
                Self::ReasoningSummaryPart
            }
            "response.output_text.delta" | "response.output_text.done" => Self::OutputText,
            "response.refusal.delta" | "response.refusal.done" => Self::Refusal,
            "response.reasoning_summary_text.delta" | "response.reasoning_summary_text.done" => {
                Self::ReasoningSummaryText
            }
            "response.reasoning_text.delta" | "response.reasoning_text.done" => Self::ReasoningText,
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                Self::FunctionCallArguments
            }
            "response.custom_tool_call_input.delta" | "response.custom_tool_call_input.done" => {
                Self::CustomToolCallInput
            }
            "response.metadata" => Self::Metadata,
            "error" => Self::Error,
            _ => Self::Unknown,
        }
    }
}

/// Where a decode check failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodePlace {
    /// Not narrowed further than the event.
    Event,
    Metadata,
    MetadataResponseId,
}

/// What was wrong there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeFault {
    Syntax,
    MissingField,
    InvalidRole,
    /// A check outside the metadata event, not narrowed further.
    InvalidFormat,
    WrongShape,
    UnsupportedKey,
}

/// A failed decode check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DecodeRefusal {
    pub event: EventKind,
    pub place: DecodePlace,
    pub fault: DecodeFault,
}

impl DecodeRefusal {
    /// Read only the error's variant; its text is never looked at.
    pub(super) fn new(event: EventKind, err: &ProviderError) -> Self {
        let (place, fault) = match err {
            ProviderError::InvalidJson(_) => (DecodePlace::Event, DecodeFault::Syntax),
            ProviderError::MissingField(_) => (DecodePlace::Event, DecodeFault::MissingField),
            ProviderError::InvalidRole(_) => (DecodePlace::Event, DecodeFault::InvalidRole),
            ProviderError::InvalidFormat(_) => (DecodePlace::Event, DecodeFault::InvalidFormat),
            ProviderError::RefusedAt(place, fault) => (*place, *fault),
        };
        Self {
            event,
            place,
            fault,
        }
    }
}

/// Why one stream was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamRefusal {
    pub reason: SseCollectError,
    /// Set only when `reason` is a decode failure.
    pub decode: Option<DecodeRefusal>,
    /// 1-based number of the last event frame reached; 0 before the first.
    pub frame: u64,
}

impl Serialize for StreamRefusal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let state = match self.reason {
            SseCollectError::Assembly(state) => Some(state),
            _ => None,
        };
        let limit = match state {
            Some(StreamStateError::LimitExceeded(limit)) => Some(limit),
            _ => None,
        };
        let mut out = serializer.serialize_struct("StreamRefusal", 5)?;
        out.serialize_field("reason", reason_label(self.reason))?;
        out.serialize_field("state", &state.map(state_label))?;
        out.serialize_field("limit", &limit.map(limit_label))?;
        out.serialize_field("decode", &self.decode)?;
        out.serialize_field("frame", &self.frame)?;
        out.end()
    }
}

fn reason_label(reason: SseCollectError) -> &'static str {
    match reason {
        SseCollectError::Poisoned => "poisoned",
        SseCollectError::StreamTooLarge => "stream_too_large",
        SseCollectError::FrameTooLarge => "frame_too_large",
        SseCollectError::BareCarriageReturn => "bare_carriage_return",
        SseCollectError::MalformedFieldName => "malformed_field_name",
        SseCollectError::InvalidEventName => "invalid_event_name",
        SseCollectError::DuplicateEvent => "duplicate_event",
        SseCollectError::UnsupportedField => "unsupported_field",
        SseCollectError::MissingData => "missing_data",
        SseCollectError::EmptyData => "empty_data",
        SseCollectError::Decode => "decode",
        SseCollectError::Assembly(_) => "assembly",
        SseCollectError::AfterTerminal => "after_terminal",
        SseCollectError::Truncated => "truncated",
        SseCollectError::NoTerminal => "no_terminal",
        SseCollectError::UpstreamFailed => "upstream_failed",
        SseCollectError::UpstreamError => "upstream_error",
    }
}

fn state_label(state: StreamStateError) -> &'static str {
    match state {
        StreamStateError::Poisoned => "poisoned",
        StreamStateError::NotTerminal => "not_terminal",
        StreamStateError::AfterTerminal => "after_terminal",
        StreamStateError::LimitExceeded(_) => "limit_exceeded",
        StreamStateError::SequenceOutOfOrder => "sequence_out_of_order",
        StreamStateError::SequenceExhausted => "sequence_exhausted",
        StreamStateError::LifecycleNotStarted => "lifecycle_not_started",
        StreamStateError::LifecycleOrder => "lifecycle_order",
        StreamStateError::MissingResponseId => "missing_response_id",
        StreamStateError::ResponseIdMismatch => "response_id_mismatch",
        StreamStateError::UnknownItem => "unknown_item",
        StreamStateError::OutputIndexMismatch => "output_index_mismatch",
        StreamStateError::OutputIndexGap => "output_index_gap",
        StreamStateError::DuplicateItem => "duplicate_item",
        StreamStateError::ItemKindMismatch => "item_kind_mismatch",
        StreamStateError::AfterDone => "after_done",
        StreamStateError::ChildrenOpen => "children_open",
        StreamStateError::PartIndexGap => "part_index_gap",
        StreamStateError::UnknownPart => "unknown_part",
        StreamStateError::PartKindMismatch => "part_kind_mismatch",
        StreamStateError::PartTextOpen => "part_text_open",
        StreamStateError::ItemsOpen => "items_open",
        StreamStateError::SnapshotIdentityMismatch => "snapshot_identity_mismatch",
        StreamStateError::MetadataRepeated => "metadata_repeated",
        StreamStateError::MessagePhaseMismatch => "message_phase_mismatch",
        StreamStateError::ItemAddedTextNotEmpty => "item_added_text_not_empty",
        StreamStateError::PartAddedTextNotEmpty => "part_added_text_not_empty",
        StreamStateError::TextDoneMismatch => "text_done_mismatch",
        StreamStateError::PartDoneMismatch => "part_done_mismatch",
        StreamStateError::ItemDoneTextMismatch => "item_done_text_mismatch",
        StreamStateError::SnapshotTextMismatch => "snapshot_text_mismatch",
        StreamStateError::ItemAddedArgumentsNotEmpty => "item_added_arguments_not_empty",
        StreamStateError::ArgumentsDoneMismatch => "arguments_done_mismatch",
        StreamStateError::ArgumentsInvalid => "arguments_invalid",
        StreamStateError::FunctionNameMismatch => "function_name_mismatch",
        StreamStateError::CallIdMismatch => "call_id_mismatch",
        StreamStateError::ItemDoneArgumentsMismatch => "item_done_arguments_mismatch",
        StreamStateError::SnapshotFunctionCallMismatch => "snapshot_function_call_mismatch",
        StreamStateError::EncryptedPresenceMismatch => "encrypted_presence_mismatch",
    }
}

fn limit_label(limit: StreamLimit) -> &'static str {
    match limit {
        StreamLimit::Events => "events",
        StreamLimit::Items => "items",
        StreamLimit::Parts => "parts",
        StreamLimit::TextBytes => "text_bytes",
        StreamLimit::ArgumentBytes => "argument_bytes",
        StreamLimit::SnapshotBytes => "snapshot_bytes",
    }
}
