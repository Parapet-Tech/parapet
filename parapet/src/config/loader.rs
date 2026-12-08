// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::message::TrustLevel;

use super::defaults::{
    default_block_patterns, default_evidence_patterns, default_l4_patterns,
    default_layer_configs, default_sensitive_patterns,
};
use super::error::ConfigError;
use super::interpolation::resolve_variables;
use super::pattern::CompiledPattern;
use super::raw;
use super::responses_stream::ResponsesStreamConfig;
use super::source::ConfigSource;
use super::types::*;

/// Load and validate a parapet config from the given source.
///
/// Steps:
/// 1. Read raw YAML bytes from source
/// 2. Compute SHA256 contract hash
/// 3. Parse YAML into raw deserialization types
/// 4. Validate required fields and values
/// 5. Resolve variable interpolation in string fields
/// 6. Compile regex patterns (block_patterns, sensitive_patterns, matches constraints)
/// 7. Build typed Config struct
pub fn load_config(source: &dyn ConfigSource) -> Result<Config, ConfigError> {
    let raw_yaml = source.load()?;
    let contract_hash = compute_hash(&raw_yaml);

    let raw: raw::RawConfig = serde_yaml::from_str(&raw_yaml)?;

    // Validate version
    if raw.parapet != "v1" {
        return Err(ConfigError::Validation(format!(
            "unsupported contract version \"{}\", expected \"v1\"",
            raw.parapet
        )));
    }

    // Build tools
    let mut tools = HashMap::with_capacity(raw.tools.len());
    for (name, raw_tool) in raw.tools {
        let tool_config = build_tool_config(&raw_tool)?;
        tools.insert(name, tool_config);
    }

    // Compile block_patterns: defaults first, then user patterns
    let mut block_patterns = if raw.use_default_block_patterns != Some(false) {
        default_block_patterns()
    } else {
        Vec::new()
    };

    let user_patterns = raw
        .block_patterns
        .iter()
        .map(|p| match p {
            raw::RawBlockPattern::Simple(s) => CompiledPattern::compile(s),
            raw::RawBlockPattern::Full { pattern, category, weight, atomic } => {
                CompiledPattern::compile_full(
                    pattern,
                    super::PatternAction::Block,
                    None,
                    category.clone(),
                    *weight,
                    *atomic,
                )
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    block_patterns.extend(user_patterns);

    // Append evidence patterns (action: Evidence, trust-gated to untrusted).
    // These are scanned alongside block patterns but never trigger block verdicts.
    // Gated by the same flag as block patterns — if defaults are disabled, evidence is too.
    if raw.use_default_block_patterns != Some(false) {
        block_patterns.extend(default_evidence_patterns());
    }

    // Compile sensitive_patterns: defaults first, then user patterns
    let mut sensitive_patterns = if raw.use_default_sensitive_patterns != Some(false) {
        default_sensitive_patterns()
    } else {
        Vec::new()
    };
    let user_sensitive = raw
        .sensitive_patterns
        .iter()
        .map(|p| CompiledPattern::compile(p))
        .collect::<Result<Vec<_>, _>>()?;
    sensitive_patterns.extend(user_sensitive);

    // Content policy
    let untrusted_content_policy = raw
        .untrusted_content_policy
        .map(|cp| ContentPolicy {
            max_length: cp.max_length,
        })
        .unwrap_or_default();

    // Trust config
    let trust = build_trust_config(raw.trust)?;

    // Engine config
    let engine = build_engine_config(raw.engine)?;

    // Layers
    let layers = build_layer_configs(raw.layers)?;

    // Responses streaming runtime settings
    let responses_stream = ResponsesStreamConfig::resolve(raw.responses_stream)?;

    let signal_log = raw.signal_log.map(resolve_signal_log).transpose()?;

    Ok(Config {
        policy: PolicyConfig {
            version: raw.parapet,
            tools,
            block_patterns,
            canary_tokens: raw.canary_tokens,
            sensitive_patterns,
            untrusted_content_policy,
            trust,
            layers,
        },
        runtime: RuntimeConfig {
            engine,
            environment: raw.environment.unwrap_or_default(),
            responses_stream,
            signal_log,
        },
        contract_hash,
    })
}

fn resolve_signal_log(
    raw: super::raw::RawSignalLogConfig,
) -> Result<crate::signal_log::SignalLogSettings, ConfigError> {
    let dir = std::path::PathBuf::from(&raw.dir);
    if !dir.is_absolute() {
        return Err(ConfigError::Validation(
            "signal_log.dir must be an absolute path".into(),
        ));
    }
    let max_days = raw.max_days.unwrap_or(30);
    let max_bytes = raw.max_bytes.unwrap_or(2 * 1024 * 1024 * 1024);
    let queue_len = raw.queue_len.unwrap_or(1024);
    if max_days == 0 || max_bytes == 0 || queue_len == 0 {
        return Err(ConfigError::Validation(
            "signal_log.max_days, max_bytes and queue_len must be positive".into(),
        ));
    }
    Ok(crate::signal_log::SignalLogSettings {
        dir,
        capture_bodies: raw.capture_bodies.unwrap_or(false),
        max_days,
        max_bytes,
        queue_len,
    })
}

pub fn compute_hash(raw_yaml: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_yaml.as_bytes());
    let hash = hasher.finalize();
    format!("sha256:{:x}", hash)
}

fn build_tool_config(raw: &raw::RawToolPolicy) -> Result<ToolConfig, ConfigError> {
    let trust = match &raw.trust {
        Some(t) => Some(parse_trust_level(t)?),
        None => None,
    };

    let mut constraints = HashMap::with_capacity(raw.constraints.len());
    for (arg_name, raw_constraint) in &raw.constraints {
        constraints.insert(arg_name.clone(), build_argument_constraints(raw_constraint)?);
    }

    let result_policy = raw.result_policy.as_ref().map(|rp| ContentPolicy {
        max_length: rp.max_length,
    });

    Ok(ToolConfig {
        allowed: raw.allowed,
        trust,
        constraints,
        result_policy,
    })
}

fn build_argument_constraints(
    raw: &raw::RawArgumentConstraints,
) -> Result<ArgumentConstraints, ConfigError> {
    // Validate type_check if present
    if let Some(ref tc) = raw.type_check {
        match tc.as_str() {
            "string" | "number" | "boolean" => {}
            other => {
                return Err(ConfigError::Validation(format!(
                    "unknown argument type \"{other}\", expected \"string\", \"number\", or \"boolean\""
                )));
            }
        }
    }

    // Resolve variable interpolation in starts_with
    let starts_with = match &raw.starts_with {
        Some(sw) => Some(resolve_variables(sw)?),
        None => None,
    };

    // Compile matches regex
    let matches = match &raw.matches {
        Some(pattern) => Some(CompiledPattern::compile(pattern)?),
        None => None,
    };

    Ok(ArgumentConstraints {
        type_check: raw.type_check.clone(),
        starts_with,
        not_contains: raw.not_contains.clone(),
        matches,
        one_of: raw.one_of.clone(),
        max_length: raw.max_length,
        min: raw.min,
        max: raw.max,
        url_host: raw.url_host.clone(),
    })
}

fn parse_trust_level(s: &str) -> Result<TrustLevel, ConfigError> {
    match s {
        "trusted" => Ok(TrustLevel::Trusted),
        "untrusted" => Ok(TrustLevel::Untrusted),
        other => Err(ConfigError::Validation(format!(
            "unknown trust level \"{other}\", expected \"trusted\" or \"untrusted\""
        ))),
    }
}

fn build_trust_config(raw: Option<raw::RawTrustConfig>) -> Result<TrustConfig, ConfigError> {
    let raw = match raw {
        Some(r) => r,
        None => return Ok(TrustConfig::default()),
    };

    let mut unknown_trust_policy = HashMap::with_capacity(raw.unknown_trust_policy.len());
    for (role, level_str) in &raw.unknown_trust_policy {
        unknown_trust_policy.insert(role.clone(), parse_trust_level(level_str)?);
    }

    Ok(TrustConfig {
        auto_untrusted_roles: raw.auto_untrusted_roles,
        unknown_trust_policy,
    })
}

fn build_engine_config(raw: Option<raw::RawEngineConfig>) -> Result<EngineConfig, ConfigError> {
    let raw = match raw {
        Some(r) => r,
        None => return Ok(EngineConfig::default()),
    };

    let on_failure = match raw.on_failure.as_deref() {
        Some("open") | None => FailureMode::Open,
        Some("closed") => FailureMode::Closed,
        Some(other) => {
            return Err(ConfigError::Validation(format!(
                "unknown engine on_failure value \"{other}\", expected \"open\" or \"closed\""
            )));
        }
    };

    Ok(EngineConfig {
        on_failure,
        timeout_ms: raw.timeout_ms,
    })
}

/// Validate `layers.L1.passage_confirm`. The gate can only release generalist
/// blocks, so any value that could widen its reach (non-finite numbers, a
/// non-positive band) or silently disable it (unknown model) is rejected.
fn validate_passage_confirm(
    pc: raw::RawL1PassageConfirmConfig,
    generalist_threshold: f64,
    mode: &L1Mode,
    specialists: &HashMap<String, L1SpecialistConfig>,
) -> Result<L1PassageConfirmConfig, ConfigError> {
    let err = |msg: String| Err(ConfigError::Validation(format!("L1 passage_confirm: {msg}")));
    if !cfg!(feature = "eval") {
        return err("is evaluation-only and not available in this build".to_string());
    }
    if !specialists.is_empty() {
        return err("cannot be combined with L1 specialists (legacy ensemble)".to_string());
    }
    if *mode != L1Mode::Block {
        return err("requires L1 mode block (the gate only reviews enforced blocks)".to_string());
    }
    if !generalist_threshold.is_finite() {
        return err(format!("L1 threshold must be finite, got {generalist_threshold}"));
    }
    if !pc.band.is_finite() || pc.band <= 0.0 {
        return err(format!("band must be finite and > 0, got {}", pc.band));
    }
    if !(generalist_threshold + pc.band).is_finite() {
        return err("threshold + band overflows".to_string());
    }
    if !pc.threshold.is_finite() {
        return err(format!("threshold must be finite, got {}", pc.threshold));
    }
    if !crate::layers::l1_passage_gate::KNOWN_PASSAGE_MODELS.contains(&pc.model.as_str()) {
        return err(format!(
            "unknown model \"{}\", expected one of {:?}",
            pc.model,
            crate::layers::l1_passage_gate::KNOWN_PASSAGE_MODELS
        ));
    }
    Ok(L1PassageConfirmConfig {
        model: pc.model,
        band: pc.band,
        threshold: pc.threshold,
    })
}

fn build_layer_configs(raw: Option<raw::RawLayerConfigs>) -> Result<LayerConfigs, ConfigError> {
    let raw = match raw {
        Some(r) => r,
        None => return Ok(default_layer_configs()),
    };

    let l1 = raw
        .l1
        .map(|l1| {
            let mode = match l1.mode.as_str() {
                "shadow" => L1Mode::Shadow,
                "block" => L1Mode::Block,
                other => {
                    return Err(ConfigError::Validation(format!(
                        "unknown L1 mode \"{other}\", expected \"shadow\" or \"block\""
                    )))
                }
            };
            let specialists = l1
                .specialists
                .into_iter()
                .map(|(name, raw_spec)| {
                    (name, L1SpecialistConfig { threshold: raw_spec.threshold })
                })
                .collect();
            let passage_confirm = l1
                .passage_confirm
                .map(|pc| validate_passage_confirm(pc, l1.threshold, &mode, &specialists))
                .transpose()?;
            Ok(L1Config {
                mode,
                threshold: l1.threshold,
                min_agree: l1.min_agree,
                generalist_solo_threshold: l1.generalist_solo_threshold,
                specialists,
                passage_confirm,
            })
        })
        .transpose()?;

    let l2a = raw
        .l2a
        .map(|l2a| {
            let mode = match l2a.mode.as_str() {
                "shadow" => L2aMode::Shadow,
                "block" => L2aMode::Block,
                other => {
                    return Err(ConfigError::Validation(format!(
                        "unknown L2a mode \"{other}\", expected \"shadow\" or \"block\""
                    )))
                }
            };

            // Validate model name against known models.
            if !crate::layers::l2a_model::KNOWN_MODELS.contains(&l2a.model.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "unknown L2a model \"{}\", expected one of: {}",
                    l2a.model,
                    crate::layers::l2a_model::KNOWN_MODELS.join(", "),
                )));
            }

            // Validate all numeric fields with actionable error messages.
            fn validate_unit(name: &str, v: f32) -> Result<(), ConfigError> {
                if !(0.0..=1.0).contains(&v) {
                    return Err(ConfigError::Validation(format!(
                        "L2a {name} must be in [0.0, 1.0], got {v}"
                    )));
                }
                Ok(())
            }
            validate_unit("pg_threshold", l2a.pg_threshold)?;
            validate_unit("block_threshold", l2a.block_threshold)?;
            validate_unit("heuristic_weight", l2a.heuristic_weight)?;
            validate_unit("fusion_confidence_agreement", l2a.fusion_confidence_agreement)?;
            validate_unit("fusion_confidence_pg_only", l2a.fusion_confidence_pg_only)?;
            validate_unit("fusion_confidence_heuristic_only", l2a.fusion_confidence_heuristic_only)?;

            if l2a.max_segments < 1 {
                return Err(ConfigError::Validation(
                    "L2a max_segments must be >= 1".into(),
                ));
            }
            if l2a.timeout_ms == 0 {
                return Err(ConfigError::Validation(
                    "L2a timeout_ms must be > 0".into(),
                ));
            }
            if l2a.max_concurrent_scans < 1 {
                return Err(ConfigError::Validation(
                    "L2a max_concurrent_scans must be >= 1".into(),
                ));
            }

            Ok(L2aConfig {
                mode,
                model: l2a.model,
                model_dir: l2a.model_dir,
                pg_threshold: l2a.pg_threshold,
                block_threshold: l2a.block_threshold,
                heuristic_weight: l2a.heuristic_weight,
                fusion_confidence_agreement: l2a.fusion_confidence_agreement,
                fusion_confidence_pg_only: l2a.fusion_confidence_pg_only,
                fusion_confidence_heuristic_only: l2a.fusion_confidence_heuristic_only,
                max_segments: l2a.max_segments,
                timeout_ms: l2a.timeout_ms,
                max_concurrent_scans: l2a.max_concurrent_scans,
                l1_route_allow: l2a.l1_route_allow,
                l1_route_block: l2a.l1_route_block,
            })
        })
        .transpose()?;

    let l4 = raw
        .l4
        .map(|l4| {
            let mode = match l4.mode.as_str() {
                "shadow" => L4Mode::Shadow,
                "block" => L4Mode::Block,
                other => {
                    return Err(ConfigError::Validation(format!(
                        "unknown L4 mode \"{other}\", expected \"shadow\" or \"block\""
                    )))
                }
            };
            let mut patterns = if l4.use_default_l4_patterns != Some(false) {
                default_l4_patterns()
            } else {
                Vec::new()
            };
            for raw_cat in l4.cross_turn_patterns {
                let compiled = raw_cat
                    .patterns
                    .iter()
                    .map(|p| CompiledPattern::compile(p))
                    .collect::<Result<Vec<_>, _>>()?;
                patterns.push(L4PatternCategory {
                    category: raw_cat.category,
                    weight: raw_cat.weight,
                    patterns: compiled,
                });
            }
            Ok(L4Config {
                mode,
                risk_threshold: l4.risk_threshold,
                escalation_bonus: l4.escalation_bonus,
                resampling_bonus: l4.resampling_bonus,
                persistence_factor: l4.persistence_factor,
                diversity_factor: l4.diversity_factor,
                min_user_turns: l4.min_user_turns,
                cross_turn_patterns: patterns,
            })
        })
        .transpose()?;

    Ok(LayerConfigs {
        l0: raw.l0.map(|l| LayerConfig {
            mode: l.mode,
            block_action: l.block_action,
            window_chars: l.window_chars,
        }),
        l1,
        l2a,
        l3_inbound: raw.l3_inbound.map(|l| LayerConfig {
            mode: l.mode,
            block_action: l.block_action,
            window_chars: l.window_chars,
        }),
        l3_outbound: raw.l3_outbound.map(|l| LayerConfig {
            mode: l.mode,
            block_action: l.block_action,
            window_chars: l.window_chars,
        }),
        l5a: raw.l5a.map(|l| LayerConfig {
            mode: l.mode,
            block_action: l.block_action,
            window_chars: l.window_chars,
        }),
        l4,
    })
}

#[cfg(test)]
mod passage_confirm_tests {
    use super::*;
    use crate::config::StringSource;

    fn load(l1_extra: &str, threshold: &str) -> Result<Config, ConfigError> {
        load_config(&StringSource {
            content: format!(
                "parapet: v1\nlayers:\n  L1:\n    mode: block\n    threshold: {threshold}\n{l1_extra}"
            ),
        })
    }

    fn gate(model: &str, band: &str, threshold: &str) -> String {
        format!(
            "    passage_confirm:\n      model: {model}\n      band: {band}\n      threshold: {threshold}\n"
        )
    }

    fn rejected(l1_extra: &str, threshold: &str, needle: &str) {
        match load(l1_extra, threshold) {
            Err(ConfigError::Validation(msg)) => assert!(msg.contains(needle), "{msg}"),
            other => panic!("expected validation error containing {needle:?}, got {other:?}"),
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn valid_gate_loads() {
        let cfg = load(&gate("generalist", "1.5", "0.25"), "0.0").unwrap();
        let pc = cfg.policy.layers.l1.unwrap().passage_confirm.unwrap();
        assert_eq!(
            pc,
            L1PassageConfirmConfig {
                model: "generalist".into(),
                band: 1.5,
                threshold: 0.25
            }
        );
    }

    #[test]
    fn absent_gate_is_none() {
        let cfg = load("", "0.0").unwrap();
        assert!(cfg.policy.layers.l1.unwrap().passage_confirm.is_none());
    }

    #[cfg(feature = "eval")]
    #[test]
    fn invalid_values_are_rejected() {
        for band in [".nan", ".inf", "-.inf", "0.0", "-1.0"] {
            rejected(&gate("generalist", band, "0.0"), "0.0", "band");
        }
        for t in [".nan", ".inf", "-.inf"] {
            rejected(&gate("generalist", "1.0", t), "0.0", "threshold must be finite");
        }
        for t in [".nan", ".inf", "-.inf"] {
            rejected(&gate("generalist", "1.0", "0.0"), t, "L1 threshold must be finite");
        }
        rejected(&gate("generalist", "1.0e308", "0.0"), "1.0e308", "overflows");
        rejected(&gate("pilot", "1.0", "0.0"), "0.0", "unknown model");
        let both = format!(
            "{}    specialists:\n      generalist:\n        threshold: 0.0\n",
            gate("generalist", "1.0", "0.0")
        );
        rejected(&both, "0.0", "specialists");
        let shadow = load_config(&StringSource {
            content: format!(
                "parapet: v1\nlayers:\n  L1:\n    mode: shadow\n    threshold: 0.0\n{}",
                gate("generalist", "1.0", "0.0")
            ),
        });
        match shadow {
            Err(ConfigError::Validation(msg)) => assert!(msg.contains("mode block"), "{msg}"),
            other => panic!("shadow mode must be rejected, got {other:?}"),
        }
        let extra = format!("{}      extra: 1\n", gate("generalist", "1.0", "0.0"));
        assert!(load(&extra, "0.0").is_err(), "unknown gate fields are rejected");
    }

    #[cfg(not(feature = "eval"))]
    #[test]
    fn gate_is_refused_outside_eval_builds() {
        rejected(&gate("generalist", "1.0", "0.0"), "0.0", "evaluation-only");
    }
}
