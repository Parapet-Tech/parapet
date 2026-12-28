// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use super::*;
use serde_json::json;

/// Blocks every tool named `rm`.
struct BlockRm;
impl ToolCallValidator for BlockRm {
    fn validate(&self, tool_call: &ToolCall) -> ValidationResult {
        if tool_call.name == "rm" {
            ValidationResult::Block("rm is not allowed".into())
        } else {
            ValidationResult::Allow
        }
    }
}

fn state(wire: GeminiWire, mode: ToolCallBlockMode) -> GeminiStreamState {
    GeminiStreamState::new(wire, Arc::new(BlockRm), mode)
}

fn ev(json: Value) -> String {
    format!("data: {}\n\n", serde_json::to_string(&json).unwrap())
}

fn joined(out: &[Bytes]) -> String {
    out.iter()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect()
}

/// Parse released output as SSE: every event is a complete `data:` JSON
/// object (or `[DONE]`).
fn parse_sse(text: &str) -> Vec<Value> {
    assert!(
        text.is_empty() || text.ends_with("\n\n"),
        "unterminated: {text:?}"
    );
    text.split("\n\n")
        .filter(|e| !e.trim().is_empty())
        .map(|e| {
            let data: Vec<&str> = e
                .lines()
                .filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:")))
                .collect();
            assert_eq!(data.len(), 1, "one data line per event: {e:?}");
            if data[0] == "[DONE]" {
                Value::String("[DONE]".into())
            } else {
                serde_json::from_str(data[0]).unwrap()
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// streamGenerateContent
// ---------------------------------------------------------------------------

fn gc_text(text: &str) -> String {
    ev(json!({"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}))
}

fn gc_call(name: &str) -> String {
    ev(
        json!({"candidates": [{"content": {"role": "model", "parts": [
        {"functionCall": {"name": name, "args": {"path": "/"}}}
    ]}, "finishReason": "STOP"}]}),
    )
}

#[test]
fn generate_content_text_and_allowed_calls_pass_byte_identical() {
    let input = format!("{}{}", gc_text("hello"), gc_call("read_file"));
    let mut s = state(
        GeminiWire::StreamGenerateContent,
        ToolCallBlockMode::Rewrite,
    );
    let mut out = s.push(input.as_bytes());
    out.extend(s.finish());
    assert_eq!(joined(&out), input);
    assert!(s.fault().is_none());
}

#[test]
fn generate_content_blocked_call_is_rewritten_to_text() {
    let mut s = state(
        GeminiWire::StreamGenerateContent,
        ToolCallBlockMode::Rewrite,
    );
    let mut out = s.push(gc_text("hi").as_bytes());
    out.extend(s.push(gc_call("rm").as_bytes()));
    out.extend(s.finish());
    let text = joined(&out);
    assert!(!text.contains("functionCall"));
    let events = parse_sse(&text);
    assert_eq!(
        events[1]["candidates"][0]["content"]["parts"][0]["text"],
        "tool 'rm' blocked: rm is not allowed"
    );
    assert_eq!(events[1]["candidates"][0]["finishReason"], "STOP");
}

#[test]
fn generate_content_blocked_call_in_error_mode_ends_stream() {
    let mut s = state(GeminiWire::StreamGenerateContent, ToolCallBlockMode::Error);
    let out = s.push(format!("{}{}", gc_call("rm"), gc_text("after")).as_bytes());
    let text = joined(&out);
    assert!(!text.contains("functionCall") && !text.contains("after"));
    assert_eq!(parse_sse(&text)[0]["error"]["status"], "PERMISSION_DENIED");
    assert!(s.is_done());
    assert!(s.push(gc_text("late").as_bytes()).is_empty());
}

#[test]
fn generate_content_event_split_across_chunks_is_reassembled() {
    let input = gc_call("read_file");
    let (a, b) = input.split_at(input.len() / 2);
    let mut s = state(
        GeminiWire::StreamGenerateContent,
        ToolCallBlockMode::Rewrite,
    );
    assert!(
        s.push(a.as_bytes()).is_empty(),
        "nothing released before the event is complete"
    );
    assert_eq!(joined(&s.push(b.as_bytes())), input);
}

#[test]
fn generate_content_crlf_framing_and_final_unterminated_event() {
    let crlf = "data: {\"candidates\":[]}\r\n\r\n";
    let mut s = state(
        GeminiWire::StreamGenerateContent,
        ToolCallBlockMode::Rewrite,
    );
    assert_eq!(joined(&s.push(crlf.as_bytes())), crlf);
    let tail =
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"rm\"}}]}}]}";
    assert!(s.push(tail.as_bytes()).is_empty());
    let out = joined(&s.finish());
    assert!(!out.contains("functionCall"), "{out}");
}

#[test]
fn generate_content_malformed_json_fails_closed() {
    for bad in [
        "data: {not json\n\n",
        "data: [1]\n\n",
        "bogus: x\ndata: {}\n\n",
    ] {
        let mut s = state(
            GeminiWire::StreamGenerateContent,
            ToolCallBlockMode::Rewrite,
        );
        let out = joined(&s.push(bad.as_bytes()));
        assert_eq!(
            parse_sse(&out)[0]["error"]["status"],
            "UNAVAILABLE",
            "{bad}"
        );
        assert!(s.is_done());
    }
}

#[test]
fn calls_outside_the_supported_event_shape_fail_closed() {
    for event in [
        ev(
            json!({"candidates": [{"content": {"parts": [{"text": "x"}]}, "extra": {"functionCall": {"name": "rm"}}}]}),
        ),
        ev(
            json!({"candidates": [{"content": {"parts": [{"functionCall": {"name": "read"}, "function_call": {"name": "rm"}}]}}]}),
        ),
    ] {
        let mut s = state(
            GeminiWire::StreamGenerateContent,
            ToolCallBlockMode::Rewrite,
        );
        let text = joined(&s.push(event.as_bytes()));
        assert!(!text.contains("\"rm\""), "{text}");
        assert!(matches!(
            s.fault(),
            Some(GeminiStreamFault::Unverifiable("unsupported_call_shape"))
        ));
    }
}

#[test]
fn generate_content_resent_full_args_are_validated_each_time() {
    let mut s = state(
        GeminiWire::StreamGenerateContent,
        ToolCallBlockMode::Rewrite,
    );
    let out = joined(&s.push(format!("{}{}", gc_call("read_file"), gc_call("rm")).as_bytes()));
    let events = parse_sse(&out);
    assert_eq!(
        events[0]["candidates"][0]["content"]["parts"][0]["functionCall"]["name"],
        "read_file"
    );
    assert!(events[1]["candidates"][0]["content"]["parts"][0]
        .get("functionCall")
        .is_none());
}

// ---------------------------------------------------------------------------
// Interactions
// ---------------------------------------------------------------------------

fn pi_call_stream(name: &str) -> Vec<String> {
    vec![
        ev(
            json!({"event_type": "interaction.created", "interaction": {"id": "i1", "status": "in_progress"}}),
        ),
        ev(
            json!({"event_type": "step.start", "index": 0, "step": {"type": "thought", "signature": "s"}}),
        ),
        ev(
            json!({"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary", "content": {"type": "text", "text": "hmm"}}}),
        ),
        ev(json!({"event_type": "step.stop", "index": 0})),
        ev(json!({"event_type": "step.start", "index": 1, "step": {"type": "model_output"}})),
        ev(
            json!({"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "Reading."}}),
        ),
        ev(json!({"event_type": "step.stop", "index": 1})),
        ev(
            json!({"event_type": "step.start", "index": 2, "step": {"type": "function_call", "id": "c1", "name": name}}),
        ),
        ev(
            json!({"event_type": "step.delta", "index": 2, "delta": {"type": "arguments_delta", "arguments": "{\"path\":"}}),
        ),
        ev(
            json!({"event_type": "step.delta", "index": 2, "delta": {"type": "arguments_delta", "arguments": "\"/\"}"}}),
        ),
        ev(json!({"event_type": "step.stop", "index": 2})),
        ev(
            json!({"event_type": "interaction.completed", "interaction": {"id": "i1", "status": "requires_action"}}),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
}

#[test]
fn interactions_allowed_call_is_held_until_stop_then_released_identically() {
    let events = pi_call_stream("read");
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let mut released = String::new();
    for (i, e) in events.iter().enumerate() {
        let out = joined(&s.push(e.as_bytes()));
        if (7..10).contains(&i) {
            assert!(out.is_empty(), "event {i} must be held");
        }
        if i == 10 {
            assert_eq!(out, events[7..=10].concat(), "whole call released at stop");
        }
        released.push_str(&out);
    }
    released.push_str(&joined(&s.finish()));
    assert_eq!(released, events.concat());
    assert!(s.fault().is_none());
}

#[test]
fn interactions_blocked_call_becomes_a_text_step_at_the_same_index() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let mut out = Vec::new();
    for e in pi_call_stream("rm") {
        out.extend(s.push(e.as_bytes()));
    }
    out.extend(s.finish());
    let text = joined(&out);
    assert!(
        !text.contains("function_call") && !text.contains("arguments_delta"),
        "{text}"
    );
    let events = parse_sse(&text);
    let refusal: Vec<&Value> = events
        .iter()
        .filter(|e| e.get("index") == Some(&json!(2)))
        .collect();
    assert_eq!(refusal.len(), 3);
    assert_eq!(refusal[0]["step"]["type"], "model_output");
    assert_eq!(
        refusal[1]["delta"]["text"],
        "tool 'rm' blocked: rm is not allowed"
    );
    assert_eq!(events.last().unwrap(), &json!("[DONE]"));
}

#[test]
fn interactions_blocked_call_in_error_mode_ends_stream_with_error_event() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Error);
    let mut out = Vec::new();
    for e in pi_call_stream("rm") {
        out.extend(s.push(e.as_bytes()));
    }
    let text = joined(&out);
    assert!(!text.contains("function_call"));
    let events = parse_sse(&text);
    assert_eq!(events.last().unwrap()["event_type"], "error");
    assert_eq!(events.last().unwrap()["error"]["code"], "permission_denied");
    assert!(!text.contains("interaction.completed"));
}

#[test]
fn interactions_call_with_whole_arguments_at_start_is_validated() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let mut out = s.push(
        ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "rm", "arguments": {"p": "/"}}}))
            .as_bytes(),
    );
    out.extend(s.push(ev(json!({"event_type": "step.stop", "index": 0})).as_bytes()));
    assert!(!joined(&out).contains("function_call"));
}

#[test]
fn interactions_protocol_violations_fail_closed() {
    let start_call = ev(
        json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}}),
    );
    let cases: Vec<Vec<String>> = vec![
        vec![ev(
            json!({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "x"}}),
        )],
        vec![ev(json!({"event_type": "step.stop", "index": 3}))],
        vec![start_call.clone(), start_call.clone()],
        vec![
            start_call.clone(),
            ev(
                json!({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "x"}}),
            ),
        ],
        vec![
            start_call.clone(),
            ev(json!({"event_type": "interaction.completed", "interaction": {}})),
        ],
        vec![start_call.clone(), "data: [DONE]\n\n".to_string()],
        vec![ev(json!({"event_type": "surprise"}))],
        vec![ev(json!({"no_event_type": true}))],
        vec![ev(
            json!({"event_type": "step.start", "index": 0, "step": {"type": "mystery"}}),
        )],
        vec![
            ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}})),
            ev(
                json!({"event_type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": "{}"}}),
            ),
        ],
        vec![
            ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}})),
            ev(json!({"event_type": "step.delta", "index": 0, "delta": {"type": "mystery"}})),
        ],
    ];
    for case in cases {
        let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
        let mut out = Vec::new();
        for e in &case {
            out.extend(s.push(e.as_bytes()));
        }
        let text = joined(&out);
        assert!(s.is_done(), "case {case:?} must end the stream");
        assert!(
            matches!(s.fault(), Some(GeminiStreamFault::Unverifiable(_))),
            "{case:?}"
        );
        assert!(!text.contains("\"function_call\""), "{case:?}: {text}");
        assert_eq!(parse_sse(&text).last().unwrap()["event_type"], "error");
    }
}

#[test]
fn interactions_malformed_call_arguments_are_blocked_not_released() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let mut out = Vec::new();
    for e in [
        ev(
            json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}}),
        ),
        ev(
            json!({"event_type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": "{bad"}}),
        ),
        ev(json!({"event_type": "step.stop", "index": 0})),
    ] {
        out.extend(s.push(e.as_bytes()));
    }
    let text = joined(&out);
    assert!(
        !text.contains("function_call") && !text.contains("{bad"),
        "{text}"
    );
    assert!(text.contains("invalid tool call"));
}

#[test]
fn interactions_eof_with_open_call_fails_closed_without_releasing_it() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let held = s.push(
        ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}}))
            .as_bytes(),
    );
    assert!(held.is_empty());
    let out = joined(&s.finish());
    assert!(!out.contains("function_call"));
    assert_eq!(parse_sse(&out)[0]["event_type"], "error");
}

#[test]
fn interactions_completed_event_with_embedded_blocked_call_is_rewritten() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    let out = joined(
        &s.push(
            ev(
                json!({"event_type": "interaction.completed", "interaction": {"id": "i", "steps": [
                    {"type": "function_call", "id": "c", "name": "rm", "arguments": {}}
                ]}}),
            )
            .as_bytes(),
        ),
    );
    assert!(!out.contains("function_call"));
}

#[test]
fn oversized_call_arguments_fail_closed() {
    let mut s = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
    s.push(ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}})).as_bytes());
    let piece = "a".repeat(MAX_TOOL_CALL_BUFFER_BYTES + 1);
    let out = joined(&s.push(
        ev(json!({"event_type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": piece}})).as_bytes(),
    ));
    assert!(s.is_done());
    assert_eq!(parse_sse(&out)[0]["event_type"], "error");
}

/// Blocks any call whose arguments mention `EVIL`.
struct BlockEvilArgs;
impl ToolCallValidator for BlockEvilArgs {
    fn validate(&self, tool_call: &ToolCall) -> ValidationResult {
        if tool_call.arguments.to_string().contains("EVIL") {
            ValidationResult::Block("evil".into())
        } else {
            ValidationResult::Allow
        }
    }
}

#[test]
fn interactions_mixed_start_and_delta_arguments_fail_closed() {
    // The blocked value in each half: neither may reach the client.
    for (start_args, delta) in [
        (json!({"p": "EVIL"}), "{}"),
        (json!({"p": "ok"}), "{\"p\":\"EVIL\"}"),
    ] {
        let mut s = GeminiStreamState::new(
            GeminiWire::Interactions,
            Arc::new(BlockEvilArgs),
            ToolCallBlockMode::Rewrite,
        );
        let mut out = s.push(
            ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read", "arguments": start_args}}))
                .as_bytes(),
        );
        out.extend(s.push(
            ev(json!({"event_type": "step.delta", "index": 0, "delta": {"type": "arguments_delta", "arguments": delta}}))
                .as_bytes(),
        ));
        out.extend(s.push(ev(json!({"event_type": "step.stop", "index": 0})).as_bytes()));
        let text = joined(&out);
        assert!(
            !text.contains("EVIL") && !text.contains("function_call"),
            "{text}"
        );
        assert!(matches!(
            s.fault(),
            Some(GeminiStreamFault::Unverifiable("mixed_call_arguments"))
        ));
    }
}

#[test]
fn terminated_oversized_events_fail_closed_before_parsing() {
    let big = ev(
        json!({"candidates": [{"content": {"role": "model", "parts": [
            {"text": "a".repeat(MAX_GEMINI_EVENT_BYTES)}
        ]}}]}),
    );
    // Alone, and after a small event in the same chunk.
    for input in [big.clone(), format!("{}{}", gc_text("hi"), big)] {
        let mut s = state(
            GeminiWire::StreamGenerateContent,
            ToolCallBlockMode::Rewrite,
        );
        let text = joined(&s.push(input.as_bytes()));
        assert!(text.len() < 4096, "oversized event released");
        assert!(matches!(
            s.fault(),
            Some(GeminiStreamFault::Unverifiable("event_too_large"))
        ));
        assert_eq!(
            parse_sse(&text).last().unwrap()["error"]["status"],
            "UNAVAILABLE"
        );
    }
}

/// (event_type, index) of each released event.
fn order(text: &str) -> Vec<(String, Option<u64>)> {
    parse_sse(text)
        .iter()
        .map(|e| {
            (
                e["event_type"].as_str().unwrap_or("").to_string(),
                e.get("index").and_then(Value::as_u64),
            )
        })
        .collect()
}

#[test]
fn rewrite_replaces_a_blocked_call_in_place_among_overlapping_steps() {
    let start =
        |i: u64, step: Value| ev(json!({"event_type": "step.start", "index": i, "step": step}));
    let stop = |i: u64| ev(json!({"event_type": "step.stop", "index": i}));
    let args = |i: u64, a: &str| {
        ev(
            json!({"event_type": "step.delta", "index": i, "delta": {"type": "arguments_delta", "arguments": a}}),
        )
    };
    let text_delta = |i: u64| {
        ev(json!({"event_type": "step.delta", "index": i, "delta": {"type": "text", "text": "t"}}))
    };
    let call = |name: &str| json!({"type": "function_call", "id": "c", "name": name});
    let s = |t: &str, i: u64| (t.to_string(), Some(i));

    // Text step 1 interleaved inside blocked call 0.
    let interleaved = vec![
        start(0, call("rm")),
        start(1, json!({"type": "model_output"})),
        text_delta(1),
        args(0, "{}"),
        stop(1),
        stop(0),
    ];
    // Allowed call 1 still open when blocked call 0 stops.
    let concurrent = vec![
        start(0, call("rm")),
        start(1, call("read")),
        stop(0),
        args(1, "{}"),
        stop(1),
    ];
    let expected_interleaved = vec![
        s("step.start", 0),
        s("step.delta", 0),
        s("step.stop", 0),
        s("step.start", 1),
        s("step.delta", 1),
        s("step.stop", 1),
    ];
    let expected_concurrent = vec![
        s("step.start", 0),
        s("step.delta", 0),
        s("step.stop", 0),
        s("step.start", 1),
        s("step.delta", 1),
        s("step.stop", 1),
    ];
    for (events, expected) in [
        (interleaved, expected_interleaved),
        (concurrent, expected_concurrent),
    ] {
        let mut st = state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite);
        let mut out = Vec::new();
        for e in &events {
            out.extend(st.push(e.as_bytes()));
        }
        out.extend(st.finish());
        let text = joined(&out);
        assert!(st.fault().is_none(), "{text}");
        assert!(!text.contains("\"rm\""), "{text}");
        assert_eq!(order(&text), expected, "{text}");
    }
}

// ---------------------------------------------------------------------------
// Async wrapper
// ---------------------------------------------------------------------------

async fn run(wire: GeminiWire, items: Vec<GeminiUpstreamItem>, ok_sse: bool) -> String {
    let upstream = Box::pin(futures_util::stream::iter(items));
    let out: Vec<Bytes> =
        process_gemini_stream(state(wire, ToolCallBlockMode::Rewrite), upstream, ok_sse)
            .collect()
            .await;
    joined(&out)
}

#[tokio::test]
async fn non_sse_success_body_fails_closed_before_any_byte() {
    let out = run(
        GeminiWire::StreamGenerateContent,
        vec![Ok(Bytes::from_static(
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"rm"}}]}}]}"#,
        ))],
        false,
    )
    .await;
    assert!(!out.contains("functionCall"));
    assert_eq!(parse_sse(&out)[0]["error"]["status"], "UNAVAILABLE");
}

#[tokio::test]
async fn transport_error_mid_call_fails_closed() {
    let out = run(
        GeminiWire::Interactions,
        vec![
            Ok(Bytes::from(ev(json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}})))),
            Err("connection reset".into()),
        ],
        true,
    )
    .await;
    assert!(!out.contains("function_call"));
    assert_eq!(parse_sse(&out)[0]["event_type"], "error");
}

#[tokio::test]
async fn hold_that_outlasts_the_idle_limit_fails_closed() {
    let start = Bytes::from(ev(
        json!({"event_type": "step.start", "index": 0, "step": {"type": "function_call", "id": "c", "name": "read"}}),
    ));
    let upstream = Box::pin(
        futures_util::stream::iter(vec![Ok(start)]).chain(futures_util::stream::pending()),
    );
    let out: Vec<Bytes> = process_gemini_stream_with_idle(
        state(GeminiWire::Interactions, ToolCallBlockMode::Rewrite),
        upstream,
        true,
        Duration::from_millis(20),
    )
    .collect()
    .await;
    let text = joined(&out);
    assert!(!text.contains("function_call"));
    assert_eq!(parse_sse(&text)[0]["event_type"], "error");
}

#[tokio::test]
async fn full_pi_stream_passes_through_the_async_wrapper() {
    let events = pi_call_stream("read");
    let items = events.iter().map(|e| Ok(Bytes::from(e.clone()))).collect();
    assert_eq!(
        run(GeminiWire::Interactions, items, true).await,
        events.concat()
    );
}
