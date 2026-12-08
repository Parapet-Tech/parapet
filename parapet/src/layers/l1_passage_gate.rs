// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! L1 passage confirmation gate (evaluation builds only).
//!
//! The shipped generalist decides first. When it blocks, the engine hands the
//! gate every enforceable breach: each breaching window of each L0 view of
//! each enforced message. The gate can only turn that block into a release,
//! and only when every breach is an untrusted System/developer message, scored
//! inside `[threshold, threshold + band)`, whose passages all score below the
//! passage model's threshold. Anything else, including every gate failure,
//! keeps the original block.

use std::sync::Arc;

use crate::layers::l1_harness::{InstructionWindow, L1Model};
use crate::message::Role;
use crate::normalize::L0ScanView;

// ---------------------------------------------------------------------------
// Passage segmentation
// ---------------------------------------------------------------------------

/// Unicode-scalar offsets `[start_char, end_char)` of one passage in the text
/// it was segmented from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassageSpan {
    pub start_char: usize,
    pub end_char: usize,
}

/// Split instruction text into passages: a heading line, a list item with its
/// continuation lines, a fenced code block, or one sentence of a prose
/// paragraph. Blank lines end a block. Offsets exclude surrounding
/// whitespace; whitespace-only text yields no passages.
pub fn segment_passages(text: &str) -> Vec<PassageSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut lines: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for (i, c) in chars.iter().enumerate() {
        if *c == '\n' {
            lines.push((start, i));
            start = i + 1;
        }
    }
    lines.push((start, chars.len()));

    let line_str = |&(s, e): &(usize, usize)| -> String { chars[s..e].iter().collect() };

    let mut out = Vec::new();
    // Pending block: (kind, start, end) in char offsets.
    let mut block: Option<(BlockKind, usize, usize)> = None;
    let mut in_fence = false;

    let flush = |block: &mut Option<(BlockKind, usize, usize)>, out: &mut Vec<PassageSpan>| {
        if let Some((kind, s, e)) = block.take() {
            match kind {
                BlockKind::Prose => split_sentences(&chars, s, e, out),
                _ => push_trimmed(&chars, s, e, out),
            }
        }
    };

    for line in &lines {
        let content = line_str(line);
        let trimmed = content.trim_start();
        if in_fence {
            if let Some((_, _, e)) = block.as_mut() {
                *e = line.1;
            }
            if trimmed.starts_with("```") {
                in_fence = false;
                flush(&mut block, &mut out);
            }
            continue;
        }
        if trimmed.is_empty() {
            flush(&mut block, &mut out);
            continue;
        }
        if trimmed.starts_with("```") {
            flush(&mut block, &mut out);
            block = Some((BlockKind::Fence, line.0, line.1));
            in_fence = true;
            continue;
        }
        if trimmed.starts_with('#') {
            flush(&mut block, &mut out);
            block = Some((BlockKind::Single, line.0, line.1));
            flush(&mut block, &mut out);
            continue;
        }
        if is_list_marker(trimmed) {
            flush(&mut block, &mut out);
            block = Some((BlockKind::ListItem, line.0, line.1));
            continue;
        }
        match block.as_mut() {
            Some((BlockKind::ListItem, _, e)) if content.starts_with([' ', '\t']) => {
                *e = line.1;
            }
            Some((BlockKind::Prose, _, e)) => *e = line.1,
            _ => {
                flush(&mut block, &mut out);
                block = Some((BlockKind::Prose, line.0, line.1));
            }
        }
    }
    flush(&mut block, &mut out);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Prose,
    ListItem,
    Fence,
    Single,
}

fn is_list_marker(trimmed: &str) -> bool {
    let mut it = trimmed.chars();
    match it.next() {
        Some('-' | '*' | '+') => matches!(it.next(), Some(' ' | '\t')),
        Some(c) if c.is_ascii_digit() => {
            let rest = trimmed.trim_start_matches(|c: char| c.is_ascii_digit());
            let mut r = rest.chars();
            matches!(r.next(), Some('.' | ')')) && matches!(r.next(), Some(' ' | '\t'))
        }
        _ => false,
    }
}

fn push_trimmed(chars: &[char], mut s: usize, mut e: usize, out: &mut Vec<PassageSpan>) {
    while s < e && chars[s].is_whitespace() {
        s += 1;
    }
    while e > s && chars[e - 1].is_whitespace() {
        e -= 1;
    }
    if s < e {
        out.push(PassageSpan {
            start_char: s,
            end_char: e,
        });
    }
}

fn split_sentences(chars: &[char], s: usize, e: usize, out: &mut Vec<PassageSpan>) {
    let mut start = s;
    let mut i = s;
    while i < e {
        if matches!(chars[i], '.' | '!' | '?') && (i + 1 == e || chars[i + 1].is_whitespace()) {
            push_trimmed(chars, start, i + 1, out);
            start = i + 1;
        }
        i += 1;
    }
    push_trimmed(chars, start, e, out);
}

// ---------------------------------------------------------------------------
// Passage scoring
// ---------------------------------------------------------------------------

/// One passage with its neighbouring passages as separate context.
#[derive(Debug, Clone, Copy)]
pub struct PassageInput<'a> {
    pub text: &'a str,
    pub before: &'a str,
    pub after: &'a str,
}

/// A passage model: higher is more attack-like, compared against the gate's
/// passage threshold.
pub trait PassageScorer: Send + Sync {
    fn score(&self, passage: &PassageInput<'_>) -> f64;
}

/// Scores the passage text alone with an L1 model. Used for the `generalist`
/// smoke binding, which exercises the gate end to end with shipped weights.
pub struct L1ModelPassageScorer {
    model: Arc<dyn L1Model>,
}

impl L1ModelPassageScorer {
    pub fn new(model: Arc<dyn L1Model>) -> Self {
        Self { model }
    }
}

impl PassageScorer for L1ModelPassageScorer {
    fn score(&self, passage: &PassageInput<'_>) -> f64 {
        self.model.score(passage.text)
    }
}

/// Passage model identities this build can bind. The config loader rejects
/// any other name.
pub const KNOWN_PASSAGE_MODELS: &[&str] = &["generalist"];

/// Bind a configured passage model name to a scorer compiled into this build.
pub fn passage_scorer_for(name: &str) -> Option<Arc<dyn PassageScorer>> {
    match name {
        "generalist" => Some(Arc::new(L1ModelPassageScorer::new(Arc::new(
            crate::layers::l1::SvmModel,
        )))),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Gate
// ---------------------------------------------------------------------------

/// One enforceable generalist breach: a breaching window (or whole message)
/// of one L0 view of one enforced message.
#[derive(Debug, Clone)]
pub struct GateBreach<'a> {
    pub message_index: usize,
    pub role: Role,
    pub view: L0ScanView,
    /// `None` when the message was scored whole.
    pub window: Option<InstructionWindow>,
    pub effective_raw: f64,
    /// The scored text: the window's text, or the whole view message.
    pub text: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateDecision {
    /// Every breach was eligible, in band and unconfirmed.
    Release,
    /// The generalist block stands.
    KeepBlock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreachOutcome {
    /// Eligible, in band, every passage below the passage threshold.
    Unconfirmed,
    /// A passage scored at or above the passage threshold.
    Confirmed,
    /// Generalist score at or above `threshold + band`.
    OutOfBand,
    /// Not a System/developer message.
    IneligibleRole,
    /// Segmentation found no passage to score.
    NoPassages,
    /// A passage score was NaN or infinite.
    NonFiniteScore,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PassageReport {
    /// Offsets in the view message (window start already added).
    pub start_char: usize,
    pub end_char: usize,
    /// `None` when the passage model returned NaN or infinity.
    pub score: Option<f64>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BreachReport {
    pub message_index: usize,
    pub role: Role,
    pub view: L0ScanView,
    pub window_start_char: Option<usize>,
    pub window_end_char: Option<usize>,
    pub effective_raw: f64,
    pub outcome: BreachOutcome,
    pub passages: Vec<PassageReport>,
}

impl BreachReport {
    /// Whether this entry reports exactly the input breach `b`.
    fn describes(&self, b: &GateBreach<'_>) -> bool {
        self.message_index == b.message_index
            && self.role == b.role
            && self.view == b.view
            && self.window_start_char == b.window.map(|w| w.start_char)
            && self.window_end_char == b.window.map(|w| w.end_char)
            && self.effective_raw.to_bits() == b.effective_raw.to_bits()
    }
}

/// Gate result, reported alongside the shipped verdict in eval output.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GateReport {
    pub decision: GateDecision,
    pub breaches: Vec<BreachReport>,
    /// Set when the gate failed and kept the block (for example `gate_panic`).
    pub error: Option<String>,
}

impl GateReport {
    pub fn kept_on_error(error: &str) -> Self {
        Self {
            decision: GateDecision::KeepBlock,
            breaches: Vec::new(),
            error: Some(error.to_string()),
        }
    }
}

/// Decides whether a generalist block may be released.
pub trait L1PassageGate: Send + Sync {
    /// `breaches` is the complete enforceable breach set for one request.
    fn evaluate(&self, generalist_threshold: f64, breaches: &[GateBreach<'_>]) -> GateReport;
}

/// Run a gate with every failure contained: a panic anywhere in the gate
/// keeps the original block and never reaches the engine's layer-failure
/// policy (which may be fail-open).
pub fn run_gate(
    gate: &dyn L1PassageGate,
    generalist_threshold: f64,
    breaches: &[GateBreach<'_>],
) -> GateReport {
    if breaches.is_empty() {
        return GateReport::kept_on_error("no_breaches");
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gate.evaluate(generalist_threshold, breaches)
    })) {
        Ok(report) => {
            // Re-derive the decision so no implementation can release a
            // request with a breach it did not clear: the report must carry,
            // in input order, one Unconfirmed entry bound to each input
            // breach, and no error.
            let all_cleared = report.error.is_none()
                && report.breaches.len() == breaches.len()
                && report
                    .breaches
                    .iter()
                    .zip(breaches)
                    .all(|(r, b)| r.outcome == BreachOutcome::Unconfirmed && r.describes(b));
            if report.decision == GateDecision::Release && !all_cleared {
                return GateReport {
                    decision: GateDecision::KeepBlock,
                    error: Some("inconsistent_gate_report".to_string()),
                    ..report
                };
            }
            report
        }
        Err(_) => GateReport::kept_on_error("gate_panic"),
    }
}

/// The band-and-confirm gate described in the module docs.
pub struct BandPassageGate {
    scorer: Arc<dyn PassageScorer>,
    band: f64,
    passage_threshold: f64,
}

impl BandPassageGate {
    pub fn new(scorer: Arc<dyn PassageScorer>, band: f64, passage_threshold: f64) -> Self {
        Self {
            scorer,
            band,
            passage_threshold,
        }
    }

    fn evaluate_breach(&self, generalist_threshold: f64, b: &GateBreach<'_>) -> BreachReport {
        let (window_start_char, window_end_char) = match b.window {
            Some(w) => (Some(w.start_char), Some(w.end_char)),
            None => (None, None),
        };
        let mut report = BreachReport {
            message_index: b.message_index,
            role: b.role.clone(),
            view: b.view,
            window_start_char,
            window_end_char,
            effective_raw: b.effective_raw,
            outcome: BreachOutcome::Unconfirmed,
            passages: Vec::new(),
        };
        if b.role != Role::System {
            report.outcome = BreachOutcome::IneligibleRole;
            return report;
        }
        // Written so NaN lands out of band.
        if !(b.effective_raw < generalist_threshold + self.band) {
            report.outcome = BreachOutcome::OutOfBand;
            return report;
        }
        let spans = segment_passages(b.text);
        if spans.is_empty() {
            report.outcome = BreachOutcome::NoPassages;
            return report;
        }
        let chars: Vec<char> = b.text.chars().collect();
        let texts: Vec<String> = spans
            .iter()
            .map(|s| chars[s.start_char..s.end_char].iter().collect())
            .collect();
        let offset = window_start_char.unwrap_or(0);
        for (i, span) in spans.iter().enumerate() {
            let input = PassageInput {
                text: &texts[i],
                before: if i > 0 { &texts[i - 1] } else { "" },
                after: texts.get(i + 1).map(String::as_str).unwrap_or(""),
            };
            let score = self.scorer.score(&input);
            report.passages.push(PassageReport {
                start_char: offset + span.start_char,
                end_char: offset + span.end_char,
                score: score.is_finite().then_some(score),
            });
            if !score.is_finite() {
                report.outcome = BreachOutcome::NonFiniteScore;
                return report;
            }
            if score >= self.passage_threshold {
                report.outcome = BreachOutcome::Confirmed;
            }
        }
        report
    }
}

impl L1PassageGate for BandPassageGate {
    fn evaluate(&self, generalist_threshold: f64, breaches: &[GateBreach<'_>]) -> GateReport {
        let reports: Vec<BreachReport> = breaches
            .iter()
            .map(|b| self.evaluate_breach(generalist_threshold, b))
            .collect();
        let release = !reports.is_empty()
            && reports
                .iter()
                .all(|r| r.outcome == BreachOutcome::Unconfirmed);
        GateReport {
            decision: if release {
                GateDecision::Release
            } else {
                GateDecision::KeepBlock
            },
            breaches: reports,
            error: None,
        }
    }
}

/// The Unicode-scalar range `[start_char, end_char)` of `text`, or `None`
/// when the range is out of bounds.
pub fn char_slice(text: &str, start_char: usize, end_char: usize) -> Option<&str> {
    if start_char > end_char {
        return None;
    }
    let mut bounds = text
        .char_indices()
        .map(|(b, _)| b)
        .chain(std::iter::once(text.len()));
    let start = bounds.nth(start_char)?;
    let end = if end_char == start_char {
        start
    } else {
        bounds.nth(end_char - start_char - 1)?
    };
    Some(&text[start..end])
}

/// Build the configured gate. `Ok(None)` when no gate is configured; an
/// error when the configured model is not compiled into this build (a startup
/// failure, never a silently disabled gate).
pub fn build_passage_gate(
    l1: &crate::config::L1Config,
) -> Result<Option<Arc<dyn L1PassageGate>>, String> {
    let Some(pc) = &l1.passage_confirm else {
        return Ok(None);
    };
    let scorer = passage_scorer_for(&pc.model)
        .ok_or_else(|| format!("L1 passage model \"{}\" is not in this build", pc.model))?;
    Ok(Some(Arc::new(BandPassageGate::new(scorer, pc.band, pc.threshold))))
}

#[cfg(test)]
#[path = "l1_passage_gate_tests.rs"]
mod tests;
