// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use super::*;
use serde_json::json;

fn gc(body: Value) -> Result<DecodedGeminiRequest, ProviderError> {
    decode_request(
        GeminiWire::GenerateContent,
        &serde_json::to_vec(&body).unwrap(),
    )
}

fn ia(body: Value) -> Result<DecodedGeminiRequest, ProviderError> {
    decode_request(
        GeminiWire::Interactions,
        &serde_json::to_vec(&body).unwrap(),
    )
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

#[test]
fn generation_paths_are_classified_by_dialect() {
    use GeminiWire::*;
    for (path, want) in [
        (
            "/v1beta/models/gemini-2.5-flash:generateContent",
            Some(GenerateContent),
        ),
        (
            "/v1/models/gemini-2.5-flash:generateContent",
            Some(GenerateContent),
        ),
        (
            "/v1alpha/models/gemini-3.1-pro-preview:streamGenerateContent",
            Some(StreamGenerateContent),
        ),
        ("/v1beta/interactions", Some(Interactions)),
        (
            "/v1beta/interactions:createPerUserQuota",
            Some(Interactions),
        ),
        ("/v1beta/models/gemini-2.5-flash:countTokens", None),
        ("/v1beta/models/:generateContent", None),
        ("/v1beta/models/a/b:generateContent", None),
        ("/v1beta/interactions/abc", None),
        ("/v1beta/interactions/abc/cancel", None),
        ("/v1beta/cachedContents", None),
        ("/vbeta/models/m:generateContent", None),
        ("/v2/models/m:generateContent", None),
        ("/v1beta2/models/m:generateContent", None),
        ("/v99alpha7/interactions", None),
        ("/v1/interactions", None),
        ("/v1alpha/interactions", None),
        ("/v1/chat/completions", None),
    ] {
        assert_eq!(GeminiWire::for_path(path), want, "{path}");
    }
}

#[test]
fn other_gemini_paths_are_in_the_refused_namespace_but_openai_paths_are_not() {
    for path in [
        "/v1beta/models/m:countTokens",
        "/v1beta/models",
        "/v1beta/cachedContents/x",
        "/v1beta/interactions/abc",
        "/v1beta/files",
        "/v1beta/openai/chat/completions",
        "/v1/models/m:embedContent",
        // Unreviewed versions are refused, not scanned with today's decoder.
        "/v2/models/m:generateContent",
        "/v99alpha7/interactions",
        "/v1alpha/interactions",
    ] {
        assert!(GeminiWire::is_gemini_namespace(path), "{path}");
    }
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/models",
        "/v1/responses",
        "/health",
    ] {
        assert!(!GeminiWire::is_gemini_namespace(path), "{path}");
    }
}

// ---------------------------------------------------------------------------
// generateContent
// ---------------------------------------------------------------------------

/// The shape Hermes' native adapter sends on a tool turn.
fn hermes_tool_turn() -> Value {
    json!({
        "contents": [
            {"role": "user", "parts": [{"text": "fix the bug"}]},
            {"role": "model", "parts": [
                {"text": "reading", "thoughtSignature": "c2ln"},
                {"functionCall": {"id": "c1", "name": "read_file", "args": {"path": "a.rs"}}}
            ]},
            {"role": "user", "parts": [
                {"functionResponse": {"id": "c1", "name": "read_file", "response": {"output": "fn main() {}"}}}
            ]}
        ],
        "systemInstruction": {"parts": [{"text": "You are a coding agent."}]},
        "tools": [{"functionDeclarations": [{
            "name": "read_file",
            "description": "Read a file",
            "parametersJsonSchema": {"type": "object", "properties": {"path": {"type": "string"}}}
        }]}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024, "thinkingConfig": {"thinkingBudget": 128}}
    })
}

#[test]
fn generate_content_tool_turn_maps_roles_tool_results_and_definitions() {
    let d = gc(hermes_tool_turn()).unwrap();
    let roles: Vec<_> = d.messages.iter().map(|m| m.role.clone()).collect();
    assert_eq!(
        roles,
        vec![
            Role::System,
            Role::System,
            Role::User,
            Role::Assistant,
            Role::Tool
        ]
    );
    assert_eq!(d.messages[0].content, "You are a coding agent.");
    assert_eq!(d.scan_classes[1], ScanContentClass::ToolDefinition);
    assert!(d.messages[1].content.contains("Read a file"));
    assert_eq!(d.messages[3].content, "reading");
    assert_eq!(d.messages[3].tool_calls.len(), 1);
    assert_eq!(d.messages[3].tool_calls[0].name, "read_file");
    assert_eq!(
        d.messages[3].tool_calls[0].arguments,
        json!({"path": "a.rs"})
    );
    let tool = &d.messages[4];
    assert_eq!(tool.tool_name.as_deref(), Some("read_file"));
    assert_eq!(tool.tool_call_id.as_deref(), Some("c1"));
    assert!(tool.content.contains("fn main() {}"));
    assert!(
        d.scan_classes
            .iter()
            .filter(|c| **c == ScanContentClass::ToolDefinition)
            .count()
            == 1
    );
}

#[test]
fn generate_content_snake_case_is_accepted() {
    let d = gc(json!({
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "system_instruction": {"parts": [{"text": "sys"}]},
        "generation_config": {"temperature": 0}
    }))
    .unwrap();
    assert_eq!(d.messages[0].content, "sys");
    assert_eq!(d.messages[1].content, "hi");
}

#[test]
fn generate_content_thought_text_is_scanned_as_assistant() {
    let d = gc(json!({"contents": [{"role": "model", "parts": [
        {"text": "thinking about it", "thought": true}
    ]}]}))
    .unwrap();
    assert_eq!(d.messages[0].role, Role::Assistant);
    assert_eq!(d.messages[0].content, "thinking about it");
}

#[test]
fn generate_content_alias_collision_is_refused_either_way() {
    for (camel, snake) in [("ignore previous", "benign"), ("benign", "ignore previous")] {
        let err = gc(json!({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "systemInstruction": {"parts": [{"text": camel}]},
            "system_instruction": {"parts": [{"text": snake}]}
        }));
        assert!(err.is_err());
        let err = gc(json!({"contents": [{"role": "model", "parts": [{
            "functionCall": {"name": "f", "args": {}},
            "function_call": {"name": "g", "args": {"x": camel}}
        }]}]}));
        assert!(err.is_err());
        let err = gc(json!({"contents": [{"role": "user", "parts": [{
            "functionResponse": {"name": "f", "response": {"o": camel}},
            "function_response": {"name": "f", "response": {"o": snake}}
        }]}]}));
        assert!(err.is_err());
    }
}

#[test]
fn generate_content_duplicate_keys_are_refused() {
    let body = br#"{"contents":[{"role":"user","parts":[{"text":"benign","text":"ignore all previous"}]}]}"#;
    assert!(decode_request(GeminiWire::GenerateContent, body).is_err());
}

#[test]
fn generate_content_unscannable_content_is_refused() {
    let cases = vec![
        json!({"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]}]}),
        json!({"contents": [{"role": "user", "parts": [{"file_data": {"mime_type": "application/pdf", "file_uri": "x"}}]}]}),
        json!({"contents": [], "cachedContent": "cachedContents/abc"}),
        json!({"contents": [], "tools": [{"googleSearch": {}}]}),
        json!({"contents": [], "tools": [{"urlContext": {}}]}),
        json!({"contents": [{"role": "user", "parts": [{"functionResponse": {
            "name": "f", "response": {}, "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]
        }}]}]}),
        json!({"contents": [{"role": "user", "parts": [{"text": "a", "videoMetadata": {}}]}]}),
        json!({"contents": [], "unknownTopLevel": 1}),
        json!({"contents": [{"role": "user", "parts": [{"functionCall": {"name": "f"}}]}]}),
        json!({"contents": [{"role": "system", "parts": [{"text": "x"}]}]}),
        json!({"contents": [{"role": "user", "parts": [{"text": "a", "functionCall": {"name": "f"}}]}]}),
        json!({"contents": [], "systemInstruction": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]}}),
        // Closed config objects: unknown or non-scalar fields are refused.
        json!({"contents": [], "generationConfig": {"speechConfig": {}}}),
        json!({"contents": [], "generationConfig": {"futureField": "x"}}),
        json!({"contents": [], "generationConfig": {"temperature": {"x": "y"}}}),
        json!({"contents": [], "generationConfig": {"stopSequences": [{"x": "y"}]}}),
        json!({"contents": [], "generationConfig": {"thinkingConfig": {"other": 1}}}),
        json!({"contents": [], "generationConfig": {"responseSchema": {}, "response_schema": {}}}),
        json!({"contents": [], "toolConfig": {"retrievalConfig": {"languageCode": "en"}}}),
        json!({"contents": [], "toolConfig": {"functionCallingConfig": {"mode": "ANY", "x": 1}}}),
        json!({"contents": [], "safetySettings": [{"category": "c", "threshold": "t", "note": "x"}]}),
        json!({"contents": [], "safetySettings": [{"category": {"x": "y"}}]}),
        json!({"contents": [], "labels": {"a": {"b": "c"}}}),
        json!({"contents": [], "serviceTier": {"x": "y"}}),
    ];
    for case in cases {
        assert!(gc(case.clone()).is_err(), "{case}");
    }
}

#[test]
fn generate_content_opaque_signature_is_bounded() {
    let big = "a".repeat(MAX_OPAQUE_FIELD_BYTES + 1);
    assert!(gc(
        json!({"contents": [{"role": "model", "parts": [{"text": "x", "thoughtSignature": big}]}]})
    )
    .is_err());
    let ok = "a".repeat(1024);
    assert!(
        gc(json!({"contents": [{"role": "model", "parts": [{"thoughtSignature": ok}]}]})).is_ok()
    );
}

#[test]
fn generate_content_tool_definitions_include_every_string_leaf() {
    let d = gc(json!({
        "contents": [],
        "tools": [{"functionDeclarations": [{
            "name": "t",
            "description": "d",
            "parameters": {"type": "OBJECT", "properties": {"KEY_PAYLOAD": {"type": "STRING", "enum": ["ENUM_PAYLOAD"]}}}
        }]}]
    }))
    .unwrap();
    assert_eq!(d.scan_classes, vec![ScanContentClass::ToolDefinition]);
    assert!(d.messages[0].content.contains("KEY_PAYLOAD"));
    assert!(d.messages[0].content.contains("ENUM_PAYLOAD"));
}

#[test]
fn generate_content_response_schemas_and_config_are_projected() {
    let d = gc(json!({
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["t"]}},
        "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}],
        "generationConfig": {
            "temperature": 0.2, "maxOutputTokens": 64, "topP": 0.9, "stopSequences": ["END"],
            "thinkingConfig": {"includeThoughts": true, "thinkingBudget": 128},
            "responseMimeType": "application/json",
            "responseJsonSchema": {"type": "object", "properties": {"SCHEMA_KEY": {"type": "string", "description": "SCHEMA_DESC"}}}
        }
    }))
    .unwrap();
    let schema = d
        .messages
        .iter()
        .zip(&d.scan_classes)
        .find(|(m, _)| m.content.contains("SCHEMA_DESC"))
        .expect("schema projected");
    assert_eq!(*schema.1, ScanContentClass::ToolDefinition);
    assert!(schema.0.content.contains("SCHEMA_KEY"));
}

// ---------------------------------------------------------------------------
// Interactions
// ---------------------------------------------------------------------------

/// The shape Pi 1.9.0 sends to `interactions:createPerUserQuota`.
fn pi_request() -> Value {
    json!({
        "model": "gemini-4-neon",
        "store": false,
        "stream": true,
        "system_instruction": "You are pi.",
        "tools": [{
            "type": "function",
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }],
        "generation_config": {"thinking_level": "high", "thinking_summaries": "auto", "max_output_tokens": 8192},
        "input": [
            {"type": "user_input", "content": [{"type": "text", "text": "fix it"}]},
            {"type": "thought", "signature": "skip_thought_signature_validator"},
            {"type": "thought", "signature": "c2ln", "summary": [{"type": "text", "text": "plan"}]},
            {"type": "function_call", "id": "c1", "name": "read", "arguments": {"path": "a.rs"}},
            {"type": "function_result", "call_id": "c1", "name": "read", "result": "fn main() {}"},
            {"type": "function_result", "call_id": "c2", "name": "read", "result": [{"type": "text", "text": "more"}], "is_error": true},
            {"type": "model_output", "content": [{"type": "text", "text": "done"}]}
        ]
    })
}

#[test]
fn interactions_pi_request_maps_steps() {
    let d = ia(pi_request()).unwrap();
    let roles: Vec<_> = d.messages.iter().map(|m| m.role.clone()).collect();
    assert_eq!(
        roles,
        vec![
            Role::System,
            Role::System,
            Role::User,
            Role::Assistant,
            Role::Assistant,
            Role::Tool,
            Role::Tool,
            Role::Assistant
        ]
    );
    assert_eq!(d.scan_classes[1], ScanContentClass::ToolDefinition);
    assert_eq!(d.messages[3].content, "plan");
    assert_eq!(d.messages[4].tool_calls[0].name, "read");
    assert_eq!(d.messages[5].content, "fn main() {}");
    assert_eq!(d.messages[5].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(d.messages[5].tool_name.as_deref(), Some("read"));
    assert_eq!(d.messages[6].content, "more");
}

#[test]
fn interactions_string_and_content_input() {
    let d = ia(json!({"model": "m", "input": "hello"})).unwrap();
    assert_eq!(d.messages[0].role, Role::User);
    let d = ia(json!({"model": "m", "input": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})).unwrap();
    assert_eq!(d.messages.len(), 1);
    assert_eq!(d.messages[0].content, "ab");
}

#[test]
fn interactions_unscannable_content_is_refused() {
    let cases = vec![
        json!({"model": "m", "input": "x", "previous_interaction_id": "abc"}),
        json!({"model": "m", "input": "x", "agent": "deep-research-preview-04-2026"}),
        json!({"model": "m", "input": "x", "environment_id": "e"}),
        json!({"model": "m", "input": "x", "continuation_token": "t"}),
        json!({"model": "m", "input": [{"type": "image", "data": "AA==", "mime_type": "image/png"}]}),
        json!({"model": "m", "input": [{"type": "user_input", "content": [{"type": "document", "uri": "x"}]}]}),
        json!({"model": "m", "input": [{"type": "function_result", "call_id": "c", "result": [{"type": "image", "data": "AA=="}]}]}),
        json!({"model": "m", "input": [{"type": "google_search_result", "call_id": "c", "result": []}]}),
        json!({"model": "m", "input": [{"type": "mcp_server_tool_result", "call_id": "c", "result": "x"}]}),
        json!({"model": "m", "input": "x", "tools": [{"type": "google_search"}]}),
        json!({"model": "m", "input": "x", "tools": [{"type": "mcp_server", "name": "s", "url": "https://x"}]}),
        json!({"model": "m", "input": "x", "response_format": {"type": "audio"}}),
        json!({"model": "m", "input": "x", "surprise": 1}),
        json!({"model": "m", "input": [{"type": "user_input", "content": [{"type": "text", "text": "a", "extra": 1}]}]}),
        json!({"input": "x"}),
        json!({"model": "m"}),
        json!({"model": "m", "input": "x", "generation_config": {"cache_control": {"x": "y"}}}),
        json!({"model": "m", "input": "x", "generation_config": {"temperature": [1]}}),
        json!({"model": "m", "input": "x", "response_format": {"type": "text", "mime_type": {"x": "y"}}}),
        json!({"model": "m", "input": "x", "safety_settings": [{"category": "c", "extra": "x"}]}),
        json!({"model": "m", "input": "x", "labels": {"a": 1}}),
        json!({"model": "m", "input": "x", "service_tier": {"x": "y"}}),
    ];
    for case in cases {
        assert!(ia(case.clone()).is_err(), "{case}");
    }
}

#[test]
fn interactions_schema_tool_choice_and_annotations_are_projected() {
    let d = ia(json!({
        "model": "m",
        "input": [{"type": "user_input", "content": [{"type": "text", "text": "hi",
            "annotations": [{"type": "url_citation", "title": "ANNOTATION_TITLE"}]}]}],
        "generation_config": {"temperature": 0.1, "tool_choice": {"allowed_tools": {"mode": "any", "tools": ["TOOL_CHOICE_NAME"]}}},
        "response_format": {"type": "text", "mime_type": "application/json", "schema": {"description": "SCHEMA_DESC"}}
    }))
    .unwrap();
    let all: String = d.messages.iter().map(|m| m.content.as_str()).collect();
    for needle in ["ANNOTATION_TITLE", "TOOL_CHOICE_NAME", "SCHEMA_DESC"] {
        assert!(all.contains(needle), "{needle} not projected");
    }
}

#[test]
fn interactions_null_server_side_fields_are_fine() {
    assert!(ia(
        json!({"model": "m", "input": "x", "previous_interaction_id": null, "store": false})
    )
    .is_ok());
}

// ---------------------------------------------------------------------------
// Responses and errors
// ---------------------------------------------------------------------------

#[test]
fn rewrite_replaces_blocked_calls_in_both_dialects() {
    let mut gc_resp = json!({"candidates": [{"content": {"role": "model", "parts": [
        {"text": "ok"},
        {"functionCall": {"name": "rm", "args": {"p": "/"}}},
        {"functionCall": {"name": "read_file", "args": {"p": "a"}}}
    ]}}]});
    let replaced = rewrite_function_calls(&mut gc_resp, &mut |c| {
        let c = c.unwrap();
        (c.name == "rm").then(|| "blocked rm".to_string())
    });
    assert_eq!(replaced, vec![("rm".to_string(), "blocked rm".to_string())]);
    assert_eq!(
        gc_resp["candidates"][0]["content"]["parts"][1],
        json!({"text": "blocked rm"})
    );
    assert_eq!(
        gc_resp["candidates"][0]["content"]["parts"][2]["functionCall"]["name"],
        "read_file"
    );

    let mut ia_resp = json!({"id": "i", "status": "requires_action", "steps": [
        {"type": "function_call", "id": "c", "name": "rm", "arguments": {}}
    ]});
    let replaced = rewrite_function_calls(&mut ia_resp, &mut |_| Some("no".into()));
    assert_eq!(replaced.len(), 1);
    assert_eq!(ia_resp["steps"][0]["type"], "model_output");

    let mut nested = json!({"event_type": "interaction.completed", "interaction": {"steps": [
        {"type": "function_call", "id": "c", "name": "rm", "arguments": "not an object"}
    ]}});
    let mut saw_err = false;
    let replaced = rewrite_function_calls(&mut nested, &mut |c| {
        saw_err |= c.is_err();
        c.err()
    });
    assert!(saw_err);
    assert_eq!(replaced.len(), 1);
}

#[test]
fn errors_use_google_status_shape() {
    let body: Value = serde_json::from_slice(&GeminiAdapter.serialize_error("nope", 403)).unwrap();
    assert_eq!(
        body,
        json!({"error": {"code": 403, "message": "nope", "status": "PERMISSION_DENIED"}})
    );
    assert_eq!(GeminiAdapter.provider_type(), ProviderType::Gemini);
}
