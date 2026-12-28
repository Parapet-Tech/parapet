// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! `signal_record.v1`: one inbound record per request plus one linked
//! completion record per response body.
//!
//! Records hold scores, decisions and per-message metadata. Message text is
//! never in a record; with `capture_bodies` the decoded request body is
//! stored beside the records under a keyed name (`body_ref`) so the request
//! can be replayed. Email addresses in the stored copy are masked first
//! (`body_redactions` counts them); a masked record replays the masked copy
//! and is reported not comparable.
//!
//! Each message also carries `content_ref`, written even when bodies are not
//! captured: HMAC-SHA256 of the message text under a subkey derived from the
//! directory's key, so reports can count distinct flagged content. It is
//! pseudonymous, not content-free. Anyone holding the directory, records and
//! key, can test a guessed text and link equal messages across records and
//! restarts; a record copied without the key cannot be tested. Refs from
//! different directories (different keys) are not comparable.
//!
//! There is no in-place key rotation. The key also names and verifies
//! captured bodies, a running sink keeps the key it loaded, and records carry
//! no key epoch. Deleting the key file therefore does nothing until restart
//! and then makes every retained body unreplayable and mixes refs from two
//! keys in one directory. To rotate, point the signal log at a new directory
//! and keep or delete the old directory as a whole.

use serde::{Deserialize, Serialize};

use crate::layers::l1_harness::L1Signal;
use crate::layers::l1_passage_gate::GateReport;

pub const SCHEMA: &str = "signal_record.v1";

/// Headers whose values are kept for replay. Every other header is kept by
/// name only (its value is never recorded) and replayed with a placeholder.
pub const REPLAY_HEADER_VALUES: &[&str] = &[
    "accept",
    "content-type",
    "openai-beta",
    "anthropic-version",
    "anthropic-beta",
];

/// Header-name prefixes whose values are kept for replay (trust spans).
pub const REPLAY_HEADER_VALUE_PREFIXES: &[&str] = &["x-guard-trust"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    Inbound,
    Completion,
    /// Queue drops since the previous record in the same day file.
    Drops,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum InboundAction {
    /// Inbound stages passed; the request went to the upstream stage.
    Forwarded,
    /// Refused before upstream by an inbound stage (see `refused_by`).
    Refused,
    /// The request future was dropped before the pipeline returned.
    Abandoned,
    /// The pipeline returned a transport error.
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LayerState {
    /// Not configured.
    #[default]
    Disabled,
    /// Configured and produced a result recorded here.
    Ran,
    /// Configured but no result reached the record: an open failure, a
    /// skipped scan (for example no L2a permit), or a projected-basis result
    /// that is not recorded in v1.
    NoResult,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HeaderRecord {
    pub name: String,
    /// `None` when the value is not kept (only the name is recorded).
    pub value: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageMeta {
    pub index: usize,
    pub role: String,
    pub trust: String,
    pub chars: usize,
    pub scan_class: String,
    /// Keyed fingerprint of the message text as decoded, before L0. Equal
    /// within one log directory for equal text. Report-only: replay does
    /// not compare it. `None` in older records and when the sink has no key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_ref: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct L1Record {
    pub state: LayerState,
    pub mode: String,
    pub threshold: f64,
    /// An enforceable (non tool-definition) message breached the threshold,
    /// before any passage gate.
    pub would_block: bool,
    /// The first enforceable breach, which drives the decision.
    pub breach_message_index: Option<usize>,
    /// Every enforceable breaching message, in message order. Written only
    /// on the harness path, which scores every message. `None` on the
    /// ensemble (legacy) path, which stops at its first block and so knows
    /// only `breach_message_index`, and in records older than this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breach_message_indexes: Option<Vec<usize>>,
    pub breach_score: Option<f64>,
    /// The verdict after the passage gate, if a gate ran.
    pub gate_released: Option<bool>,
    /// Harness path: one signal per scored message (both views folded as the
    /// harness folds them).
    pub signals: Vec<L1Signal>,
    /// Legacy ensemble path: per-message scores.
    pub legacy_scores: Vec<LegacyL1Score>,
    pub gate: Option<GateReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LegacyL1Score {
    pub message_index: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct L2aRecord {
    pub state: LayerState,
    pub mode: String,
    pub block_threshold: f64,
    pub would_block: bool,
    pub signals: Vec<SignalRecordEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SignalRecordEntry {
    pub layer: String,
    pub kind: String,
    pub category: Option<String>,
    pub score: f32,
    pub confidence: f32,
    pub message_index: Option<usize>,
    pub raw_model_score: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct L3InboundRecord {
    pub state: LayerState,
    pub mode: String,
    pub would_block: bool,
    pub block_message_index: Option<usize>,
    pub matches: Vec<L3MatchRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct L3MatchRecord {
    pub pattern_index: usize,
    pub message_index: usize,
    pub role: String,
    pub source: String,
    pub action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct L4Record {
    pub state: LayerState,
    pub mode: String,
    pub would_block: bool,
    pub risk_score: f64,
    pub categories: Vec<String>,
    pub flagged_turns: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LayersRecord {
    pub l0_mode: Option<String>,
    pub l1: L1Record,
    pub l2a: L2aRecord,
    pub l3_inbound: L3InboundRecord,
    pub l4: L4Record,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombinerRecord {
    pub action: String,
    pub composite_score: f32,
    pub contributing: Vec<ContributionRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContributionRecord {
    pub layer: String,
    pub category: Option<String>,
    pub raw_score: f32,
    pub weighted_score: f32,
}

/// One JSONL line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalRecord {
    pub schema: String,
    pub kind: RecordKind,
    /// Parapet-assigned UUID; echoed to the client as `x-parapet-record-id`.
    pub record_id: String,
    pub unix_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inbound: Option<InboundRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion: Option<CompletionRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InboundRecord {
    pub engine_version: String,
    /// Fail-closed digest of the producing build's compiled inputs and
    /// compilation identity (see `build.rs` and `build_identity.rs`); replay
    /// requires an exact match for comparability.
    #[serde(default)]
    pub build_digest: String,
    /// Git commit of the producing build when known (informational).
    #[serde(default)]
    pub build_commit: String,
    pub contract_hash: String,
    pub provider: String,
    pub model: String,
    pub method: String,
    pub path: String,
    /// "whole_message" or "projected".
    pub basis: String,
    /// Caller-supplied `x-request-id`, bounded and sanitized; never used as
    /// an identity.
    pub caller_request_id: Option<String>,
    pub headers: Vec<HeaderRecord>,
    pub body_bytes: usize,
    /// Keyed name of the captured body, when `capture_bodies` is on.
    pub body_ref: Option<String>,
    /// Email addresses replaced in the captured body before it was stored
    /// (see `builder::redact_emails`). The live request is unchanged.
    #[serde(default)]
    pub body_redactions: usize,
    /// Capture was on but the body could not be written; `body_ref` is
    /// then absent and the record is not replayable.
    #[serde(default)]
    pub body_capture_failed: bool,
    /// Last pipeline stage reached (see `Stage`).
    pub stage: String,
    pub messages: Vec<MessageMeta>,
    pub layers: LayersRecord,
    pub combiner: Option<CombinerRecord>,
    /// Layers whose detector would have blocked, whatever their mode.
    pub would_block: Vec<String>,
    pub inbound_action: Option<InboundAction>,
    /// `x-parapet-blocked-by` of an inbound refusal.
    pub refused_by: Option<String>,
    pub status: Option<u16>,
    /// Response headers `x-parapet-blocked-by` / `x-parapet-error` as returned.
    pub response_blocked_by: Option<String>,
    pub response_error: Option<String>,
    pub elapsed_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CompletionOutcome {
    /// The response body ended normally.
    End,
    /// The response body produced an error.
    Error,
    /// The response body was dropped before it ended (client went away).
    Dropped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRecord {
    pub outcome: CompletionOutcome,
    /// Response status the client received.
    #[serde(default)]
    pub status: u16,
    pub body_bytes_sent: u64,
    pub elapsed_ms: u64,
}

/// Pipeline stages, in order. The record keeps the last one reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Received,
    Decoded,
    Normalized,
    InboundScanned,
    Upstream,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Received => "received",
            Stage::Decoded => "decoded",
            Stage::Normalized => "normalized",
            Stage::InboundScanned => "inbound_scanned",
            Stage::Upstream => "upstream",
        }
    }
}

/// Bounded, sanitized copy of a caller-supplied identifier: at most 128
/// characters from `[A-Za-z0-9._:-]`; anything else yields `None`.
pub fn sanitize_caller_id(raw: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(raw).ok()?;
    if s.is_empty() || s.len() > 128 {
        return None;
    }
    if s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        Some(s.to_string())
    } else {
        None
    }
}

/// Header records for replay: allowlisted values kept, other names only.
/// Header names are lowercase in `http`.
pub fn header_records(headers: &axum::http::HeaderMap) -> Vec<HeaderRecord> {
    let mut out: Vec<HeaderRecord> = headers
        .iter()
        .map(|(name, value)| {
            let n = name.as_str();
            let keep = REPLAY_HEADER_VALUES.contains(&n)
                || REPLAY_HEADER_VALUE_PREFIXES.iter().any(|p| n.starts_with(p));
            HeaderRecord {
                name: n.to_string(),
                value: if keep {
                    value.to_str().ok().map(str::to_string)
                } else {
                    None
                },
            }
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_id_is_bounded_and_sanitized() {
        assert_eq!(sanitize_caller_id(b"req-1.a_b:c"), Some("req-1.a_b:c".into()));
        assert_eq!(sanitize_caller_id(b""), None);
        assert_eq!(sanitize_caller_id(b"user name"), None);
        assert_eq!(sanitize_caller_id(b"a/b"), None);
        assert_eq!(sanitize_caller_id(&[b'a'; 129]), None);
        assert_eq!(sanitize_caller_id(&[0xff, 0xfe]), None);
    }

    #[test]
    fn header_records_keep_only_allowlisted_values() {
        let mut h = axum::http::HeaderMap::new();
        h.insert("authorization", "Bearer sk-secret".parse().unwrap());
        h.insert("cookie", "a=b".parse().unwrap());
        h.insert("accept", "text/event-stream".parse().unwrap());
        h.insert("x-guard-trust", "span".parse().unwrap());
        h.insert("chatgpt-account-id", "acct".parse().unwrap());
        let recs = header_records(&h);
        let get = |n: &str| recs.iter().find(|r| r.name == n).unwrap().value.clone();
        assert_eq!(get("authorization"), None);
        assert_eq!(get("cookie"), None);
        assert_eq!(get("chatgpt-account-id"), None);
        assert_eq!(get("accept"), Some("text/event-stream".into()));
        assert_eq!(get("x-guard-trust"), Some("span".into()));
        let json = serde_json::to_string(&recs).unwrap();
        assert!(!json.contains("sk-secret"));
        assert!(!json.contains("acct"));
    }
}
