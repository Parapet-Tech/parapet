// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use crate::message::TrustLevel;

use super::pattern::CompiledPattern;
use super::responses_stream::ResponsesStreamConfig;

// ---------------------------------------------------------------------------
// Top-level config (combines policy + runtime)
// ---------------------------------------------------------------------------

/// Top-level parsed and validated parapet config.
#[derive(Debug)]
pub struct Config {
    /// Policy configuration — version-controlled, code-reviewed, contract-hashed.
    pub policy: PolicyConfig,
    /// Runtime configuration — varies by environment, not hashed.
    pub runtime: RuntimeConfig,
    /// SHA256 hash of the policy-relevant YAML: "sha256:{hex}".
    pub contract_hash: String,
}

// Convenience accessors so callers can write `config.version` etc.
// This keeps the refactor non-breaking at the field-access level.
impl Config {
    pub fn version(&self) -> &str {
        &self.policy.version
    }
}

// ---------------------------------------------------------------------------
// Policy config — hashed, version-controlled
// ---------------------------------------------------------------------------

/// Policy-relevant configuration: tools, patterns, trust, layers.
/// Changes here change the contract hash.
#[derive(Debug)]
pub struct PolicyConfig {
    /// Contract version. Always "v1".
    pub version: String,
    /// Tool policies keyed by tool name. "_default" is the fallback.
    pub tools: HashMap<String, ToolConfig>,
    /// Pre-compiled block patterns scanned against all messages.
    pub block_patterns: Vec<CompiledPattern>,
    /// Canary tokens to detect and redact in LLM output.
    pub canary_tokens: Vec<String>,
    /// Pre-compiled patterns for sensitive data (API keys, PII).
    pub sensitive_patterns: Vec<CompiledPattern>,
    /// Policy for untrusted message content.
    pub untrusted_content_policy: ContentPolicy,
    /// Trust assignment rules.
    pub trust: TrustConfig,
    /// Per-layer configuration.
    pub layers: LayerConfigs,
}

// ---------------------------------------------------------------------------
// Runtime config — not hashed
// ---------------------------------------------------------------------------

/// Runtime configuration that varies by environment.
#[derive(Debug)]
pub struct RuntimeConfig {
    /// Engine runtime configuration.
    pub engine: EngineConfig,
    /// Environment label (e.g. "internal", "production").
    pub environment: String,
    /// OpenAI Responses streaming settings. Resolved and validated only;
    /// nothing reads them yet.
    pub responses_stream: ResponsesStreamConfig,
    /// Inbound-shadow signal recording; `None` when `signal_log` is absent.
    pub signal_log: Option<crate::signal_log::SignalLogSettings>,
}

// ---------------------------------------------------------------------------
// Typed config structs
// ---------------------------------------------------------------------------

/// Policy for a single tool (or the _default fallback).
#[derive(Debug)]
pub struct ToolConfig {
    /// Whether this tool is permitted to be called.
    pub allowed: bool,
    /// Trust level override for this tool's result messages.
    pub trust: Option<TrustLevel>,
    /// Per-argument constraints. Key is argument name.
    pub constraints: HashMap<String, ArgumentConstraints>,
    /// Result policy (overrides untrusted_content_policy for this tool).
    pub result_policy: Option<ContentPolicy>,
}

/// Predicate constraints for a single tool argument.
/// All specified predicates must be satisfied (AND semantics).
#[derive(Debug, Default)]
pub struct ArgumentConstraints {
    /// Expected type: "string", "number", "boolean".
    pub type_check: Option<String>,
    /// Value must start with this prefix.
    pub starts_with: Option<String>,
    /// Value must not contain any of these substrings.
    pub not_contains: Option<Vec<String>>,
    /// Value must match this regex (pre-compiled at load time).
    pub matches: Option<CompiledPattern>,
    /// Value must be one of these allowed values.
    pub one_of: Option<Vec<String>>,
    /// Maximum string length.
    pub max_length: Option<usize>,
    /// Minimum numeric value.
    pub min: Option<f64>,
    /// Maximum numeric value.
    pub max: Option<f64>,
    /// URL host must be one of these.
    pub url_host: Option<Vec<String>>,
}

/// Content policy controlling message size limits.
#[derive(Debug, Clone, Default)]
pub struct ContentPolicy {
    /// Maximum content length per message in characters.
    pub max_length: Option<usize>,
}

/// Trust assignment rules.
#[derive(Debug, Default)]
pub struct TrustConfig {
    /// Roles automatically assigned untrusted trust level.
    pub auto_untrusted_roles: Vec<String>,
    /// Base trust assignment mapping (role -> trust level).
    pub unknown_trust_policy: HashMap<String, TrustLevel>,
}

/// Engine runtime configuration.
#[derive(Debug)]
pub struct EngineConfig {
    /// "open" bypasses on failure; "closed" returns error.
    pub on_failure: FailureMode,
    /// Request timeout in milliseconds.
    pub timeout_ms: Option<u64>,
}

/// Engine failure mode.
#[derive(Debug, Clone, PartialEq)]
pub enum FailureMode {
    Open,
    Closed,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            on_failure: FailureMode::Open,
            timeout_ms: None,
        }
    }
}

/// Per-layer configuration.
#[derive(Debug, Default)]
pub struct LayerConfigs {
    pub l0: Option<LayerConfig>,
    pub l1: Option<L1Config>,
    pub l2a: Option<L2aConfig>,
    pub l3_inbound: Option<LayerConfig>,
    pub l3_outbound: Option<LayerConfig>,
    pub l5a: Option<LayerConfig>,
    pub l4: Option<L4Config>,
}

/// Configuration for a single processing layer.
#[derive(Debug, Clone)]
pub struct LayerConfig {
    /// Processing mode (e.g. "sanitize", "block", "redact").
    pub mode: String,
    /// Action when content is blocked (e.g. "rewrite", "error").
    pub block_action: Option<String>,
    /// Optional window size for streaming redaction (L5a only).
    pub window_chars: Option<usize>,
}

/// L4 operating mode.
#[derive(Debug, Clone, PartialEq)]
pub enum L4Mode {
    /// Log detections but don't block (calibration mode).
    Shadow,
    /// Actively block requests exceeding risk threshold.
    Block,
}

/// Configuration for the L4 multi-turn scanning layer.
#[derive(Debug, Clone)]
pub struct L4Config {
    /// Operating mode: shadow (log-only) or block (enforce).
    pub mode: L4Mode,
    /// Risk score threshold for blocking (0.0 - 1.0).
    pub risk_threshold: f64,
    /// Bonus added to cumulative score when escalation gradient detected.
    pub escalation_bonus: f64,
    /// Bonus added when repetition/resampling detected.
    pub resampling_bonus: f64,
    /// Factor multiplied by match_ratio (matched_turns / total_turns).
    /// Higher values make persistence (same patterns across many turns) weigh more.
    pub persistence_factor: f64,
    /// Bonus per additional distinct category matched beyond the first.
    /// Rewards attack diversity (e.g., instruction_seeding + role_confusion).
    pub diversity_factor: f64,
    /// Minimum number of user turns before L4 activates.
    pub min_user_turns: usize,
    /// Cross-turn pattern categories with compiled regexes.
    pub cross_turn_patterns: Vec<L4PatternCategory>,
}

/// A category of cross-turn patterns with a weight.
#[derive(Debug, Clone)]
pub struct L4PatternCategory {
    /// Category name (e.g., "instruction_seeding", "role_confusion").
    pub category: String,
    /// Weight contributed to per-turn risk score when matched.
    pub weight: f64,
    /// Compiled regex patterns for this category.
    pub patterns: Vec<CompiledPattern>,
}

/// L2a operating mode.
#[derive(Debug, Clone, PartialEq)]
pub enum L2aMode {
    /// Log detections but don't block (calibration mode).
    /// On scan failure (timeout, concurrency limit, panic): fail-open.
    Shadow,
    /// Actively block requests exceeding block_threshold.
    /// On scan failure: fail-closed.
    Block,
}

/// Configuration for the L2a data payload detection layer.
#[derive(Debug, Clone)]
pub struct L2aConfig {
    /// Operating mode: shadow (log-only) or block (enforce).
    pub mode: L2aMode,
    /// Model name: "pg2-86m", "pg2-22m", or "minilm-l6-v2".
    ///
    /// "pg2-*" selects OnnxPromptGuard (classification model).
    /// "minilm-l6-v2" selects OnnxMiniLmClassifier (semantic embedding + LR).
    pub model: String,
    /// Directory containing model files.
    /// Resolution order: config.model_dir > $PARAPET_MODEL_DIR > ~/.parapet/models/
    pub model_dir: Option<String>,
    /// PG2 sensor firing threshold: pg_score >= this means "PG2 fired"
    /// in the fusion function. Not the enforcement threshold.
    /// Only used when model is "pg2-*".
    pub pg_threshold: f32,
    /// Fused-score threshold for per-layer enforcement.
    /// When mode == Block, any signal with score >= block_threshold triggers a block.
    pub block_threshold: f32,
    /// Weight applied to heuristic-only scores in fusion.
    /// Only used when model is "pg2-*".
    pub heuristic_weight: f32,
    /// Confidence when PG2 + heuristic agree.
    /// Only used when model is "pg2-*".
    pub fusion_confidence_agreement: f32,
    /// Confidence when PG2 fires alone.
    /// Only used when model is "pg2-*".
    pub fusion_confidence_pg_only: f32,
    /// Confidence when heuristic fires alone.
    /// Only used when model is "pg2-*".
    pub fusion_confidence_heuristic_only: f32,
    /// Maximum segments to scan per request.
    pub max_segments: usize,
    /// Per-request timeout for the entire L2a scan in milliseconds.
    pub timeout_ms: u64,
    /// Maximum concurrent L2a scans across in-flight requests.
    pub max_concurrent_scans: usize,
    /// L1 raw score below which traffic is allowed without L2 routing.
    /// Only used when model is "minilm-l6-v2".
    pub l1_route_allow: Option<f64>,
    /// L1 raw score at or above which traffic is blocked without L2 routing.
    /// Only used when model is "minilm-l6-v2".
    pub l1_route_block: Option<f64>,
}

/// L1 operating mode.
#[derive(Debug, Clone, PartialEq)]
pub enum L1Mode {
    /// Log detections but don't block (calibration mode).
    Shadow,
    /// Actively block requests exceeding score threshold.
    Block,
}

/// Configuration for the L1 lightweight classifier layer.
#[derive(Debug, Clone)]
pub struct L1Config {
    /// Operating mode: shadow (log-only) or block (enforce).
    pub mode: L1Mode,
    /// Score threshold for blocking (generalist). score >= threshold -> block.
    pub threshold: f64,
    /// Minimum number of specialists that must breach threshold to block.
    /// 1 = OR logic (any specialist triggers block).
    /// 2+ = consensus/AND logic (multiple must agree).
    /// Ignored when `generalist_solo_threshold` is set.
    pub min_agree: usize,
    /// Generalist solo-block threshold for asymmetric routing.
    /// When Some: asymmetric routing (generalist solo at high confidence,
    /// specialist corroboration in gray zone).
    /// When None: flat min_agree consensus.
    pub generalist_solo_threshold: Option<f64>,
    /// Per-specialist threshold overrides. Key = specialist name.
    /// If present, the ensemble scanner activates.
    pub specialists: HashMap<String, L1SpecialistConfig>,
    /// Passage confirmation gate on the shipped harness path. Evaluation
    /// builds only; `None` leaves the shipped verdict untouched.
    pub passage_confirm: Option<L1PassageConfirmConfig>,
}

/// Passage confirmation gate settings, validated at load.
#[derive(Debug, Clone, PartialEq)]
pub struct L1PassageConfirmConfig {
    /// Passage model identity, one of `l1_passage_gate::KNOWN_PASSAGE_MODELS`.
    pub model: String,
    /// Generalist blocks with score in `[threshold, threshold + band)` are
    /// eligible for release. Finite and > 0.
    pub band: f64,
    /// Passage score at or above this confirms the block. Finite.
    pub threshold: f64,
}

/// Per-specialist configuration for the L1 ensemble.
#[derive(Debug, Clone)]
pub struct L1SpecialistConfig {
    /// Score threshold in raw SVM margin space.
    pub threshold: f64,
}
