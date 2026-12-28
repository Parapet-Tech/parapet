// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::config::{load_config, StringSource};
use crate::layers::l5a::L5aScanner;

fn loaded(sensitive: bool) -> Arc<Config> {
    let mut config = load_config(&StringSource {
        content: "parapet: v1\n".to_string(),
    })
    .unwrap();
    assert!(!config.policy.sensitive_patterns.is_empty());
    if !sensitive {
        config.policy.sensitive_patterns.clear();
    }
    config.policy.canary_tokens = vec!["CANARY-7Q4Z".to_string()];
    Arc::new(config)
}

/// Shipped config (default sensitive regexes) plus a canary.
fn shipped_config() -> Arc<Config> {
    loaded(true)
}

/// Canary only: bounded match width, so the window applies.
fn config() -> Arc<Config> {
    loaded(false)
}

fn state(wire: GeminiWire, window: usize) -> GeminiL5aState {
    GeminiL5aState::new(wire, Arc::new(L5aScanner), config(), window)
}

fn shipped_state(wire: GeminiWire) -> GeminiL5aState {
    GeminiL5aState::new(wire, Arc::new(L5aScanner), shipped_config(), 1024)
}

fn delta(text: &str) -> Bytes {
    data_event(
        &serde_json::json!({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": text}}),
    )
}

fn joined(out: &[Bytes]) -> String {
    out.iter()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect()
}

#[test]
fn text_is_held_until_a_window_follows_then_released_in_order() {
    let mut s = state(GeminiWire::Interactions, 8);
    assert!(s.push(delta("abcd")).is_empty(), "under the window: held");
    let out = s.push(delta("efghijkl"));
    assert_eq!(
        joined(&out),
        joined(&[delta("abcd")]),
        "first event released once 8 chars follow"
    );
    let rest = s.finish();
    assert_eq!(joined(&rest), joined(&[delta("efghijkl")]));
}

#[test]
fn control_events_pass_immediately_and_terminal_events_flush() {
    let mut s = state(GeminiWire::Interactions, 1024);
    let created = data_event(&serde_json::json!({"event_type": "interaction.created"}));
    assert_eq!(s.push(created.clone()), vec![created]);
    assert!(s.push(delta("short")).is_empty());
    let completed = data_event(&serde_json::json!({"event_type": "interaction.completed"}));
    let out = s.push(completed.clone());
    assert_eq!(joined(&out), joined(&[delta("short"), completed]));
    let done = Bytes::from_static(b"data: [DONE]\n\n");
    assert_eq!(s.push(done.clone()), vec![done]);
}

#[test]
fn opaque_signatures_are_not_scanned() {
    let mut s = state(GeminiWire::Interactions, 1024);
    let ev = data_event(
        &serde_json::json!({"event_type": "step.start", "index": 0, "step": {"type": "thought", "signature": "CANARY-7Q4Z"}}),
    );
    assert_eq!(s.push(ev.clone()), vec![ev]);
    assert_eq!(s.redactions(), 0);
}

#[test]
fn generate_content_split_secret_ends_the_stream_with_a_google_error() {
    let mut s = state(GeminiWire::StreamGenerateContent, 1024);
    let ev = |t: &str| {
        data_event(&serde_json::json!({"candidates": [{"content": {"parts": [{"text": t}]}}]}))
    };
    let mut out = s.push(ev("x CANARY-"));
    out.extend(s.push(ev("7Q4Z y")));
    let text = joined(&out);
    assert!(!text.contains("CANARY"), "{text}");
    assert!(text.contains("PERMISSION_DENIED"), "{text}");
    assert!(s.is_done());
}

#[test]
fn unbounded_patterns_hold_all_text_so_a_long_split_secret_never_leaks() {
    // The finite window would release `postgres://u:` before `@` arrives.
    let mut s = shipped_state(GeminiWire::Interactions);
    let mut out = Vec::new();
    out.extend(s.push(delta(&format!("postgres://u:{}", "x".repeat(1100)))));
    out.extend(s.push(delta(&"y".repeat(1100))));
    assert!(out.is_empty(), "nothing released before the turn ends");
    out.extend(s.push(delta("@db.example:5432/app")));
    let text = joined(&out);
    assert!(
        !text.contains("postgres"),
        "{}",
        &text[..text.len().min(200)]
    );
    assert!(text.contains("permission_denied"));
    assert!(s.is_done());
}

#[test]
fn unbounded_patterns_release_clean_text_at_the_end_of_the_turn() {
    let mut s = shipped_state(GeminiWire::Interactions);
    assert!(s.push(delta(&"a".repeat(3000))).is_empty());
    let completed = data_event(&serde_json::json!({"event_type": "interaction.completed"}));
    let out = s.push(completed.clone());
    assert_eq!(joined(&out), joined(&[delta(&"a".repeat(3000)), completed]));
}

#[test]
fn held_text_over_the_cap_fails_closed() {
    let mut s = shipped_state(GeminiWire::Interactions);
    let mut out = Vec::new();
    for _ in 0..=(MAX_L5A_HELD_TEXT_CHARS / 4096) {
        out.extend(s.push(delta(&"a".repeat(4096))));
    }
    let text = joined(&out);
    assert!(s.is_done());
    assert!(!text.contains("aaaa"));
    assert!(text.contains("unavailable"));
}

#[test]
fn function_calls_are_never_rewritten_a_match_inside_one_ends_the_stream() {
    // Whole generateContent call.
    let mut s = state(GeminiWire::StreamGenerateContent, 1024);
    let call = data_event(&serde_json::json!({"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "read_file", "args": {"path": "CANARY-7Q4Z"}}}
    ]}}]}));
    let text = joined(&s.push(call));
    assert!(
        !text.contains("functionCall") && !text.contains("[REDACTED]"),
        "{text}"
    );
    assert!(text.contains("PERMISSION_DENIED"));

    // Fragmented Interactions call.
    let mut s = state(GeminiWire::Interactions, 1024);
    let start = data_event(&serde_json::json!({"event_type": "step.start", "index": 0,
        "step": {"type": "function_call", "id": "c", "name": "read"}}));
    let args = data_event(&serde_json::json!({"event_type": "step.delta", "index": 0,
        "delta": {"type": "arguments_delta", "arguments": "{\"p\":\"CANARY-7Q4Z\"}"}}));
    let mut out = s.push(start);
    out.extend(s.push(args));
    let text = joined(&out);
    assert!(
        !text.contains("[REDACTED]") && !text.contains("arguments_delta"),
        "{text}"
    );
    assert!(text.contains("permission_denied"));

    // Display text in the same stream shape is still redacted in place.
    let mut s = state(GeminiWire::Interactions, 1024);
    s.push(delta("see CANARY-7Q4Z"));
    let text = joined(&s.finish());
    assert!(text.contains("[REDACTED]") && !text.contains("CANARY"));
}

#[test]
fn keepalive_storm_behind_held_text_is_bounded() {
    let mut s = state(GeminiWire::Interactions, 1024);
    let mut out = s.push(delta("short"));
    let ping = Bytes::from_static(b": keepalive\n\n");
    let mut n = 0;
    while !s.is_done() {
        out.extend(s.push(ping.clone()));
        n += 1;
        assert!(n <= MAX_L5A_HELD_EVENTS + 1, "hold queue is unbounded");
    }
    let text = joined(&out);
    assert!(!text.contains("short"), "held text never leaks");
    assert!(text.contains("unavailable"));
}

#[tokio::test]
async fn a_stalled_stream_with_held_text_fails_closed() {
    let first = futures_util::stream::iter(vec![delta("short")]);
    let input = Box::pin(first.chain(futures_util::stream::pending()));
    let out: Vec<Bytes> = apply_gemini_l5a(
        input,
        state(GeminiWire::Interactions, 1024),
        std::time::Duration::from_millis(50),
    )
    .collect()
    .await;
    let text = joined(&out);
    assert!(!text.contains("short"));
    assert!(text.contains("unavailable"));
}
