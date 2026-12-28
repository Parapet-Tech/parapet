// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Engine side of `signal_log`: copies hoisted layer results into a
//! `RecordBuilder` and finalizes it around `run_pipeline`. Nothing here
//! changes a decision; it only reads values the pipeline already computed.

use std::sync::Arc;

use crate::config::Config;
use crate::layers::l1::L1Result;
use crate::layers::l1_harness::L1Signal;
use crate::layers::l1_passage_gate::GateReport;
use crate::layers::l3_inbound::{InboundResult, InboundVerdict};
use crate::layers::l4::{L4Result, L4Verdict};
use crate::message::Message;
use crate::provider::responses::ScanContentClass;
use crate::proxy::{ProxyError, ProxyRequest, ProxyResponse};
use crate::signal::{Signal, Verdict};
use crate::signal_log::builder::{RequestFacts, RECORD_ID_HEADER};
use crate::signal_log::record::{
    CombinerRecord, ContributionRecord, L3MatchRecord, LayerState, LegacyL1Score, MessageMeta,
    SignalRecordEntry,
};
use crate::signal_log::{RecordBuilder, SignalRecordSink};

fn lower_debug<T: std::fmt::Debug>(v: &T) -> String {
    format!("{v:?}").to_lowercase()
}

pub(crate) fn start(
    sink: Option<&Arc<dyn SignalRecordSink>>,
    config: &Config,
    request: &ProxyRequest,
) -> Option<RecordBuilder> {
    let sink = sink?;
    let started = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RecordBuilder::new(
            Arc::clone(sink),
            RequestFacts {
                method: request.method.as_str(),
                path: request.uri.path(),
                headers: &request.headers,
                body: &request.body,
                engine_version: env!("CARGO_PKG_VERSION"),
                contract_hash: &config.contract_hash,
            },
        )
    }));
    started.ok()
}

/// Finalize the record from the pipeline result, echo the record id and
/// track the response body for the completion record.
pub(crate) fn finish(
    record: Option<RecordBuilder>,
    mut result: Result<ProxyResponse, ProxyError>,
) -> Result<ProxyResponse, ProxyError> {
    // The record id header is Parapet's alone: drop any copy the upstream
    // sent, whether or not a record is kept for this request.
    if let Ok(resp) = &mut result {
        resp.headers.remove(RECORD_ID_HEADER);
    }
    let Some(mut record) = record else {
        return result;
    };
    match &mut result {
        Ok(resp) => {
            let status = resp.status.as_u16();
            // The id is returned only when the inbound record was admitted;
            // the completion record is tracked either way.
            if record.finalize_response(status, &resp.headers) {
                if let Ok(v) = record.record_id().parse() {
                    resp.headers.insert(RECORD_ID_HEADER, v);
                }
            }
            let body = std::mem::take(&mut resp.body);
            resp.body = record.track_body(body, status);
        }
        Err(_) => {
            let _ = record.finalize_error();
        }
    }
    result
}

pub(crate) fn messages_meta(
    messages: &[Message],
    scan_classes: &[ScanContentClass],
) -> Vec<MessageMeta> {
    messages
        .iter()
        .enumerate()
        .map(|(index, m)| MessageMeta {
            index,
            role: lower_debug(&m.role),
            trust: lower_debug(&m.trust),
            chars: m.content.chars().count(),
            scan_class: scan_classes
                .get(index)
                .map(lower_debug)
                .unwrap_or_else(|| "conversation".into()),
            content_ref: None,
        })
        .collect()
}

fn signal_entry(s: &Signal) -> SignalRecordEntry {
    SignalRecordEntry {
        layer: s.layer.to_string(),
        kind: lower_debug(&s.kind),
        category: s.category.clone(),
        score: s.score,
        confidence: s.confidence,
        message_index: s.message_index,
        raw_model_score: s.raw_model_score,
    }
}

/// Hoisted inbound results at the combiner point.
pub(crate) struct InboundResults<'a> {
    pub projected: bool,
    pub l1_signals: Option<&'a Vec<L1Signal>>,
    pub l1_result: Option<&'a L1Result>,
    pub l1_gate: Option<&'a GateReport>,
    pub l2a_configured: bool,
    pub l2a_ran: bool,
    pub l2a_signals: &'a [Signal],
    pub l3: Option<&'a InboundResult>,
    pub l4: Option<&'a L4Result>,
    pub scan_classes: &'a [ScanContentClass],
}

pub(crate) fn fill_layers(record: &mut RecordBuilder, config: &Config, r: InboundResults<'_>) {
    let layers_cfg = &config.policy.layers;
    let layers = record.layers_mut();
    layers.l0_mode = layers_cfg.l0.as_ref().map(|l| l.mode.clone());

    if let Some(c) = &layers_cfg.l1 {
        let l1 = &mut layers.l1;
        l1.mode = lower_debug(&c.mode);
        l1.threshold = c.threshold;
        l1.gate = r.l1_gate.cloned();
        if let Some(signals) = r.l1_signals {
            l1.state = LayerState::Ran;
            l1.signals = signals.clone();
        } else if let Some(res) = r.l1_result {
            l1.state = LayerState::Ran;
            l1.legacy_scores = res
                .per_message_scores
                .iter()
                .map(|s| LegacyL1Score {
                    message_index: s.message_index,
                    score: s.score,
                })
                .collect();
            if let crate::layers::l1::L1Verdict::Block(b) = &res.verdict {
                let tool_def = r
                    .scan_classes
                    .get(b.message_index)
                    .is_some_and(|c| *c == ScanContentClass::ToolDefinition);
                if !tool_def {
                    l1.would_block = true;
                    l1.breach_message_index = Some(b.message_index);
                    l1.breach_score = Some(b.score);
                }
            }
        } else {
            l1.state = LayerState::NoResult;
        }
        if r.projected {
            l1.state = LayerState::NoResult;
        }
    }

    if let Some(c) = &layers_cfg.l2a {
        let l2a = &mut layers.l2a;
        l2a.mode = lower_debug(&c.mode);
        l2a.block_threshold = c.block_threshold as f64;
        l2a.state = if r.l2a_configured && r.l2a_ran {
            LayerState::Ran
        } else {
            LayerState::NoResult
        };
        l2a.would_block = r.l2a_signals.iter().any(|s| s.score >= c.block_threshold);
        l2a.signals = r.l2a_signals.iter().map(signal_entry).collect();
    }

    if let Some(c) = &layers_cfg.l3_inbound {
        let l3 = &mut layers.l3_inbound;
        l3.mode = c.mode.clone();
        match r.l3 {
            Some(res) => {
                l3.state = LayerState::Ran;
                if let InboundVerdict::Block(b) = &res.verdict {
                    l3.would_block = true;
                    l3.block_message_index = Some(b.message_index);
                }
                l3.matches = res
                    .matched_patterns
                    .iter()
                    .map(|m| L3MatchRecord {
                        pattern_index: m.pattern_index,
                        message_index: m.message_index,
                        role: lower_debug(&m.role),
                        source: lower_debug(&m.source),
                        action: lower_debug(&m.action),
                    })
                    .collect();
            }
            None => l3.state = LayerState::NoResult,
        }
    }

    if let Some(c) = &layers_cfg.l4 {
        let l4 = &mut layers.l4;
        l4.mode = lower_debug(&c.mode);
        match r.l4 {
            Some(res) => {
                l4.state = LayerState::Ran;
                l4.would_block = matches!(res.verdict, L4Verdict::Block { .. });
                l4.risk_score = res.risk_score;
                l4.categories = res
                    .matched_categories
                    .iter()
                    .map(|m| m.category.clone())
                    .collect();
                l4.flagged_turns = res.flagged_turns.clone();
            }
            None => l4.state = LayerState::NoResult,
        }
    }
}

pub(crate) fn combiner_record(v: &Verdict) -> CombinerRecord {
    CombinerRecord {
        action: lower_debug(&v.action),
        composite_score: v.composite_score,
        contributing: v
            .contributing
            .iter()
            .map(|c| ContributionRecord {
                layer: c.layer.to_string(),
                category: c.category.clone(),
                raw_score: c.raw_score,
                weighted_score: c.weighted_score,
            })
            .collect(),
    }
}
