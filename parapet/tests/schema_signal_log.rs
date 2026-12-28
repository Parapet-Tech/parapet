// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Validates that `schema/parapet.schema.json` accepts documented `signal_log`
//! configurations and matches `parapet::config::load_config` validation and
//! defaults.

use parapet::config::{load_config, StringSource};
use serde_json::Value;

const PUBLIC_SCHEMA_JSON: &str = include_str!("../../schema/parapet.schema.json");
const VALID_SIGNAL_LOG_FIXTURE: &str = include_str!("fixtures/signal_log_valid.yaml");

fn compiled_schema() -> (Value, jsonschema::Validator) {
    let schema: Value =
        serde_json::from_str(PUBLIC_SCHEMA_JSON).expect("parapet.schema.json must parse as JSON");
    let validator =
        jsonschema::validator_for(&schema).expect("parapet.schema.json must be a valid schema");
    (schema, validator)
}

fn yaml_to_json(yaml: &str) -> Value {
    serde_yaml::from_str(yaml).expect("fixture YAML must parse")
}

fn loader_yaml(yaml: &str) -> String {
    #[cfg(windows)]
    {
        yaml.replace("/home/user/", "C:/Users/example/")
    }
    #[cfg(not(windows))]
    {
        yaml.to_string()
    }
}

#[test]
fn valid_signal_log_fixture_passes_schema_and_loader() {
    let (schema, validator) = compiled_schema();
    let instance = yaml_to_json(VALID_SIGNAL_LOG_FIXTURE);
    if let Err(err) = validator.validate(&instance) {
        panic!("valid signal_log fixture failed public schema validation: {err}");
    }
    let windows_instance = yaml_to_json(&VALID_SIGNAL_LOG_FIXTURE.replace(
        "/home/user/parapet-signals",
        "C:/Users/example/parapet-signals",
    ));
    if let Err(err) = validator.validate(&windows_instance) {
        panic!("valid Windows-path signal_log fixture failed public schema validation: {err}");
    }

    let cfg = load_config(&StringSource {
        content: loader_yaml(VALID_SIGNAL_LOG_FIXTURE),
    })
    .expect("valid signal_log fixture must load");
    let sl = cfg.runtime.signal_log.expect("signal_log must be enabled");
    #[cfg(windows)]
    assert_eq!(sl.dir.to_string_lossy(), "C:/Users/example/parapet-signals");
    #[cfg(not(windows))]
    assert_eq!(sl.dir.to_string_lossy(), "/home/user/parapet-signals");
    assert!(!sl.capture_bodies);
    assert_eq!(sl.max_days, 30);
    assert_eq!(sl.max_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(sl.queue_len, 1024);

    // Schema defaults must stay aligned with loader defaults.
    let props = &schema["$defs"]["signalLogConfig"]["properties"];
    assert_eq!(props["capture_bodies"]["default"], Value::Bool(false));
    assert_eq!(props["max_days"]["default"], Value::from(30));
    assert_eq!(
        props["max_bytes"]["default"],
        Value::from(2u64 * 1024 * 1024 * 1024)
    );
    assert_eq!(props["queue_len"]["default"], Value::from(1024));

    // Even a masked body persists sensitive request content.
    let desc = props["capture_bodies"]["description"]
        .as_str()
        .expect("capture_bodies description");
    assert!(
        desc.to_ascii_lowercase().contains("persists")
            && desc.to_ascii_lowercase().contains("request"),
        "capture_bodies schema description must warn about persisting request content: {desc}"
    );
}

#[test]
fn capture_warnings_explain_email_masking_and_replay_limits() {
    let (schema, _) = compiled_schema();
    let config = &schema["$defs"]["signalLogConfig"];
    let capture = &config["properties"]["capture_bodies"];
    for section in [&schema["properties"]["signal_log"], config, capture] {
        let desc = section["description"].as_str().unwrap().to_ascii_lowercase();
        assert!(
            desc.contains("mask") && desc.contains("email"),
            "body capture must disclose email masking: {desc}"
        );
    }
    let desc = capture["description"].as_str().unwrap().to_ascii_lowercase();
    assert!(
        desc.contains("replay") && desc.contains("compar"),
        "capture_bodies must explain replay comparability: {desc}"
    );
}

#[test]
fn minimal_signal_log_uses_matching_defaults_in_schema_and_loader() {
    let (_schema, validator) = compiled_schema();
    let minimal = "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n";
    let instance = yaml_to_json(minimal);
    if let Err(err) = validator.validate(&instance) {
        panic!("minimal signal_log config failed public schema validation: {err}");
    }

    let cfg = load_config(&StringSource {
        content: loader_yaml(minimal),
    })
    .expect("minimal signal_log config must load");
    let sl = cfg.runtime.signal_log.expect("signal_log must be enabled");
    assert!(!sl.capture_bodies);
    assert_eq!(sl.max_days, 30);
    assert_eq!(sl.max_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(sl.queue_len, 1024);
}

#[test]
fn invalid_signal_log_configs_are_rejected_by_both_schema_and_loader() {
    let (_schema, validator) = compiled_schema();
    let cases = [
        (
            "missing dir",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  capture_bodies: false\n",
        ),
        (
            "relative dir",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: relative/signals\n",
        ),
        (
            "empty dir",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: \"\"\n",
        ),
        (
            "zero max_days",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n  max_days: 0\n",
        ),
        (
            "zero max_bytes",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n  max_bytes: 0\n",
        ),
        (
            "zero queue_len",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n  queue_len: 0\n",
        ),
        (
            "unknown field",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n  unknown_field: true\n",
        ),
        (
            "wrong capture_bodies type",
            "parapet: v1\ntools:\n  _default:\n    allowed: false\nsignal_log:\n  dir: /home/user/signals\n  capture_bodies: \"yes\"\n",
        ),
    ];

    for (label, yaml) in cases {
        let instance = yaml_to_json(yaml);
        assert!(
            !validator.is_valid(&instance),
            "public schema must reject invalid signal_log ({label})"
        );
        assert!(
            load_config(&StringSource {
                content: loader_yaml(yaml),
            })
            .is_err(),
            "loader must reject invalid signal_log ({label})"
        );
    }
}
