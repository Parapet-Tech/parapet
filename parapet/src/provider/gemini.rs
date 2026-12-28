// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Google Gemini wire formats: `generateContent` and the Interactions API.
//!
//! Both decoders project a request into the internal [`Message`] list that
//! every inbound layer scans. They never rewrite the forwarded body, so every
//! model-visible value must either be projected here or refused:
//!
//! - Media (inline/file data, image/audio/video/document content, media in
//!   tool results) is refused: the model would see bytes Parapet cannot read.
//! - Server-side context (`cachedContent`, `previous_interaction_id`, stored
//!   agents and environments, continuation tokens) is refused: the model would
//!   see history that is not in this request.
//! - Server-side tools and their replayed steps (search, URL context, code
//!   execution, MCP, file search, maps, computer use) are refused: they bring
//!   external content into model context outside the scan basis.
//! - Thought summaries are scanned as assistant text. Opaque thought
//!   signatures are accepted within byte bounds, as the Responses stream path
//!   accepts opaque `encrypted_content`.
//! - Every object has a closed field allowlist. `generateContent` accepts the
//!   camelCase and snake_case spelling of each field, and refuses an object
//!   that carries both. JSON is read with [`StrictJsonParser`], which refuses
//!   duplicate keys.

use serde_json::{Map, Value};

use super::responses::{project_json_text, JsonParser, ScanContentClass, StrictJsonParser};
use super::{ProviderAdapter, ProviderError, ProviderType};
use crate::message::{Message, Role, ToolCall};

/// Which Gemini dialect a request path speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiWire {
    /// `POST /{version}/models/{model}:generateContent`.
    GenerateContent,
    /// `POST /{version}/models/{model}:streamGenerateContent?alt=sse`.
    StreamGenerateContent,
    /// `POST /v1beta/interactions` (and `:createPerUserQuota`).
    Interactions,
}

impl GeminiWire {
    /// Classify an exact request path. `None` means not a scannable Gemini
    /// generation path.
    pub fn for_path(path: &str) -> Option<Self> {
        let rest = path.strip_prefix('/')?;
        let (version, rest) = rest.split_once('/')?;
        // Only the reviewed wire versions are scanned; any other version is
        // in the Gemini namespace and refused.
        if !matches!(version, "v1" | "v1beta" | "v1alpha") {
            return None;
        }
        if rest == "interactions" || rest == "interactions:createPerUserQuota" {
            return (version == "v1beta").then_some(Self::Interactions);
        }
        let model_and_method = rest.strip_prefix("models/")?;
        let (model, method) = model_and_method.split_once(':')?;
        if model.is_empty()
            || !model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
        {
            return None;
        }
        match method {
            "generateContent" => Some(Self::GenerateContent),
            "streamGenerateContent" => Some(Self::StreamGenerateContent),
            _ => None,
        }
    }

    /// True when the path is in the Gemini API namespace (`/{version}/models/...`,
    /// `/{version}/interactions...`, `/{version}/cachedContents...`, ...), whether
    /// or not Parapet can scan it.
    pub fn is_gemini_namespace(path: &str) -> bool {
        let Some(rest) = path.strip_prefix('/') else {
            return false;
        };
        let Some((version, rest)) = rest.split_once('/') else {
            return false;
        };
        if !is_api_version(version) || version == "v1" {
            // `/v1/...` is shared with OpenAI/Anthropic; only `/v1/models/{m}:...`
            // is Gemini there.
            return version == "v1" && rest.starts_with("models/") && rest.contains(':');
        }
        let head = rest.split(['/', ':']).next().unwrap_or("");
        matches!(
            head,
            "models"
                | "tunedModels"
                | "interactions"
                | "cachedContents"
                | "files"
                | "batches"
                | "corpora"
                | "fileSearchStores"
                | "operations"
                | "generatedFiles"
                | "auth_tokens"
                | "openai"
                | "dynamic"
        )
    }

    pub const fn is_interactions(self) -> bool {
        matches!(self, Self::Interactions)
    }
}

fn is_api_version(segment: &str) -> bool {
    let Some(rest) = segment.strip_prefix('v') else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let suffix = &rest[digits..];
    suffix.is_empty()
        || ["alpha", "beta"].iter().any(|tag| {
            suffix
                .strip_prefix(tag)
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// Decoded request messages plus their index-aligned scan classes.
pub struct DecodedGeminiRequest {
    pub messages: Vec<Message>,
    pub scan_classes: Vec<ScanContentClass>,
}

/// Per-field and total bounds for opaque thought signatures (same defaults as
/// the Responses opaque reasoning limits).
const MAX_OPAQUE_FIELD_BYTES: usize = 4 * 1024 * 1024;
const MAX_OPAQUE_TOTAL_BYTES: usize = 32 * 1024 * 1024;
/// Bounds on scan-internal tool definition projection.
const MAX_TOOL_PROJECTION_UNITS: usize = 4_096;
const MAX_TOOL_PROJECTION_BYTES: usize = 1_048_576;

fn invalid(msg: impl Into<String>) -> ProviderError {
    ProviderError::InvalidFormat(msg.into())
}

/// Decode a Gemini request body for the given dialect.
pub fn decode_request(
    wire: GeminiWire,
    body: &[u8],
) -> Result<DecodedGeminiRequest, ProviderError> {
    let root = StrictJsonParser
        .parse(body)
        .map_err(|_| ProviderError::InvalidJson("request body is not valid JSON".into()))?;
    let mut decoder = Decoder::default();
    match wire {
        GeminiWire::GenerateContent | GeminiWire::StreamGenerateContent => {
            decoder.generate_content(&root)?
        }
        GeminiWire::Interactions => decoder.interactions(&root)?,
    }
    Ok(decoder.finish())
}

#[derive(Default)]
struct Decoder {
    messages: Vec<Message>,
    classes: Vec<ScanContentClass>,
    opaque_bytes: usize,
    tool_units: usize,
    tool_bytes: usize,
    tool_names: Vec<String>,
}

impl Decoder {
    fn finish(self) -> DecodedGeminiRequest {
        DecodedGeminiRequest {
            messages: self.messages,
            scan_classes: self.classes,
        }
    }

    fn push(&mut self, message: Message) {
        self.messages.push(message);
        self.classes.push(ScanContentClass::Conversation);
    }

    fn push_text(&mut self, role: Role, text: String) {
        if !text.is_empty() {
            self.push(Message::new(role, text));
        }
    }

    fn opaque(&mut self, value: &Value, at: &str) -> Result<(), ProviderError> {
        let s = value
            .as_str()
            .ok_or_else(|| invalid(format!("{at} must be a string")))?;
        if s.len() > MAX_OPAQUE_FIELD_BYTES {
            return Err(invalid(format!("{at} exceeds the opaque field limit")));
        }
        self.opaque_bytes = self
            .opaque_bytes
            .checked_add(s.len())
            .filter(|n| *n <= MAX_OPAQUE_TOTAL_BYTES)
            .ok_or_else(|| invalid("opaque signatures exceed the total limit"))?;
        Ok(())
    }

    fn tool_definition(&mut self, name: &str, decl: &Value, at: &str) -> Result<(), ProviderError> {
        if name.is_empty() {
            return Err(invalid(format!("{at}.name must be non-empty")));
        }
        if self.tool_names.iter().any(|n| n == name) {
            return Err(invalid(format!("{at}.name is a duplicate")));
        }
        self.untrusted_projection(decl, at)?;
        self.tool_names.push(name.to_string());
        Ok(())
    }

    /// Project every key and string leaf of a model-visible schema-like value
    /// (tool declarations, response schemas, tool choice) as untrusted
    /// tool-definition text, within the shared projection bounds.
    fn untrusted_projection(&mut self, decl: &Value, at: &str) -> Result<(), ProviderError> {
        let canonical = serde_json::to_string(decl)
            .map_err(|_| invalid(format!("{at} could not be projected")))?;
        let mut text = Vec::new();
        project_json_text(decl, &mut text);
        let projection = format!("{}\n\n{canonical}", text.join("\n"));
        self.tool_units = self
            .tool_units
            .checked_add(text.len())
            .filter(|n| *n <= MAX_TOOL_PROJECTION_UNITS)
            .ok_or_else(|| invalid("tool projection exceeds unit limit"))?;
        self.tool_bytes = self
            .tool_bytes
            .checked_add(projection.len())
            .filter(|n| *n <= MAX_TOOL_PROJECTION_BYTES)
            .ok_or_else(|| invalid("tool projection exceeds byte limit"))?;
        self.messages.push(Message::new(Role::System, projection));
        self.classes.push(ScanContentClass::ToolDefinition);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // generateContent
    // -----------------------------------------------------------------------

    fn generate_content(&mut self, root: &Value) -> Result<(), ProviderError> {
        let obj = object(root, "request")?;
        let fields = AliasFields::new(
            obj,
            &[
                ("contents", "contents"),
                ("systemInstruction", "system_instruction"),
                ("tools", "tools"),
                ("toolConfig", "tool_config"),
                ("safetySettings", "safety_settings"),
                ("generationConfig", "generation_config"),
                ("cachedContent", "cached_content"),
                ("labels", "labels"),
                ("serviceTier", "service_tier"),
                ("store", "store"),
                ("model", "model"),
            ],
            "request",
        )?;
        if !is_null(fields.get("cachedContent")) {
            return Err(invalid(
                "cachedContent is server-side context Parapet cannot scan",
            ));
        }
        if let Some(v) = fields.get("generationConfig") {
            self.gc_generation_config(v)?;
        }
        if let Some(v) = fields.get("toolConfig") {
            validate_tool_config(v)?;
        }
        if let Some(v) = fields.get("safetySettings") {
            validate_safety_settings(v, true)?;
        }
        if !is_null(fields.get("labels")) {
            validate_labels(fields.get("labels").unwrap())?;
        }
        for key in ["serviceTier", "store", "model"] {
            if let Some(v) = fields.get(key) {
                scalar(v, key)?;
            }
        }
        if let Some(sys) = fields.get("systemInstruction") {
            if !sys.is_null() {
                let text = self.gc_content_text_only(sys, "systemInstruction")?;
                self.push_text(Role::System, text);
            }
        }
        if let Some(tools) = fields.get("tools") {
            self.gc_tools(tools)?;
        }
        let contents = fields
            .get("contents")
            .ok_or_else(|| ProviderError::MissingField("contents".into()))?
            .as_array()
            .ok_or_else(|| invalid("contents must be an array"))?;
        for (i, content) in contents.iter().enumerate() {
            self.gc_content(content, &format!("contents[{i}]"))?;
        }
        Ok(())
    }

    fn gc_tools(&mut self, tools: &Value) -> Result<(), ProviderError> {
        let tools = match tools {
            Value::Null => return Ok(()),
            Value::Array(t) => t,
            _ => return Err(invalid("tools must be an array")),
        };
        for (i, tool) in tools.iter().enumerate() {
            let at = format!("tools[{i}]");
            let fields = AliasFields::new(
                object(tool, &at)?,
                &[("functionDeclarations", "function_declarations")],
                &at,
            )?;
            let Some(decls) = fields.get("functionDeclarations") else {
                continue;
            };
            let decls = decls
                .as_array()
                .ok_or_else(|| invalid(format!("{at}.functionDeclarations must be an array")))?;
            for (j, decl) in decls.iter().enumerate() {
                let at = format!("{at}.functionDeclarations[{j}]");
                let f = AliasFields::new(
                    object(decl, &at)?,
                    &[
                        ("name", "name"),
                        ("description", "description"),
                        ("parameters", "parameters"),
                        ("parametersJsonSchema", "parameters_json_schema"),
                        ("response", "response"),
                        ("responseJsonSchema", "response_json_schema"),
                        ("behavior", "behavior"),
                    ],
                    &at,
                )?;
                let name = f
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ProviderError::MissingField(format!("{at}.name")))?;
                if let Some(d) = f.get("description") {
                    if !d.is_string() {
                        return Err(invalid(format!("{at}.description must be a string")));
                    }
                }
                self.tool_definition(name, decl, &at)?;
            }
        }
        Ok(())
    }

    /// A `Content` whose parts may only be text (system instruction).
    fn gc_content_text_only(&mut self, value: &Value, at: &str) -> Result<String, ProviderError> {
        if let Value::String(s) = value {
            return Ok(s.clone());
        }
        let fields = AliasFields::new(
            object(value, at)?,
            &[("role", "role"), ("parts", "parts")],
            at,
        )?;
        let parts = match fields.get("parts") {
            None | Some(Value::Null) => return Ok(String::new()),
            Some(Value::Array(p)) => p,
            Some(_) => return Err(invalid(format!("{at}.parts must be an array"))),
        };
        let mut text = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            let at = format!("{at}.parts[{i}]");
            let f = AliasFields::new(object(part, &at)?, &[("text", "text")], &at)?;
            match f.get("text") {
                Some(Value::String(s)) => text.push(s.as_str()),
                _ => return Err(invalid(format!("{at} must be a text part"))),
            }
        }
        Ok(text.join("\n"))
    }

    fn gc_content(&mut self, value: &Value, at: &str) -> Result<(), ProviderError> {
        let fields = AliasFields::new(
            object(value, at)?,
            &[("role", "role"), ("parts", "parts")],
            at,
        )?;
        let role = match fields.get("role") {
            None | Some(Value::Null) => Role::User,
            Some(Value::String(r)) => match r.as_str() {
                "user" | "" => Role::User,
                "model" => Role::Assistant,
                "function" | "tool" => Role::Tool,
                _ => return Err(ProviderError::InvalidRole(format!("{at}.role"))),
            },
            Some(_) => return Err(invalid(format!("{at}.role must be a string"))),
        };
        let parts = match fields.get("parts") {
            None | Some(Value::Null) => return Ok(()),
            Some(Value::Array(p)) => p,
            Some(_) => return Err(invalid(format!("{at}.parts must be an array"))),
        };

        // Consecutive text parts of one content become one message; function
        // calls attach to the assistant message; each function response is its
        // own tool message.
        let mut text: Vec<String> = Vec::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            let at = format!("{at}.parts[{i}]");
            let f = AliasFields::new(
                object(part, &at)?,
                &[
                    ("text", "text"),
                    ("thought", "thought"),
                    ("thoughtSignature", "thought_signature"),
                    ("functionCall", "function_call"),
                    ("functionResponse", "function_response"),
                    ("executableCode", "executable_code"),
                    ("codeExecutionResult", "code_execution_result"),
                ],
                &at,
            )?;
            if let Some(sig) = f.get("thoughtSignature") {
                self.opaque(sig, &format!("{at}.thoughtSignature"))?;
            }
            match f.get("thought") {
                None | Some(Value::Null) | Some(Value::Bool(_)) => {}
                Some(_) => return Err(invalid(format!("{at}.thought must be a boolean"))),
            }
            let data: Vec<&str> = [
                "text",
                "functionCall",
                "functionResponse",
                "executableCode",
                "codeExecutionResult",
            ]
            .into_iter()
            .filter(|k| f.get(k).is_some())
            .collect();
            if data.len() > 1 {
                return Err(invalid(format!("{at} has more than one data field")));
            }
            match data.first().copied() {
                None => {
                    // A signature-only part carries no model-visible text.
                    if f.get("thoughtSignature").is_none() {
                        return Err(invalid(format!("{at} has no supported data field")));
                    }
                }
                Some("text") => {
                    let s = f
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid(format!("{at}.text must be a string")))?;
                    text.push(s.to_string());
                }
                Some("executableCode") => {
                    let ec = AliasFields::new(
                        object(f.get("executableCode").unwrap_or(&Value::Null), &at)?,
                        &[("language", "language"), ("code", "code"), ("id", "id")],
                        &at,
                    )?;
                    if let Some(code) = ec.get("code") {
                        text.push(
                            code.as_str()
                                .ok_or_else(|| {
                                    invalid(format!("{at}.executableCode.code must be a string"))
                                })?
                                .to_string(),
                        );
                    }
                }
                Some("codeExecutionResult") => {
                    let cr = AliasFields::new(
                        object(f.get("codeExecutionResult").unwrap_or(&Value::Null), &at)?,
                        &[("outcome", "outcome"), ("output", "output"), ("id", "id")],
                        &at,
                    )?;
                    let output = match cr.get("output") {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(s)) => s.clone(),
                        Some(_) => {
                            return Err(invalid(format!(
                                "{at}.codeExecutionResult.output must be a string"
                            )))
                        }
                    };
                    self.flush_text(&role, &mut text, &mut calls);
                    self.push_text(Role::Tool, output);
                }
                Some("functionCall") => {
                    if role != Role::Assistant {
                        return Err(invalid(format!("{at}.functionCall outside a model turn")));
                    }
                    calls.push(gc_function_call(
                        f.get("functionCall").unwrap_or(&Value::Null),
                        &at,
                    )?);
                }
                Some("functionResponse") => {
                    self.flush_text(&role, &mut text, &mut calls);
                    let msg = gc_function_response(
                        f.get("functionResponse").unwrap_or(&Value::Null),
                        &at,
                    )?;
                    self.push(msg);
                }
                Some(_) => unreachable!("data field list is closed"),
            }
        }
        self.flush_text(&role, &mut text, &mut calls);
        Ok(())
    }

    fn flush_text(&mut self, role: &Role, text: &mut Vec<String>, calls: &mut Vec<ToolCall>) {
        if text.is_empty() && calls.is_empty() {
            return;
        }
        let mut msg = Message::new(role.clone(), text.join(""));
        msg.tool_calls = std::mem::take(calls);
        text.clear();
        self.push(msg);
    }

    // -----------------------------------------------------------------------
    // Interactions
    // -----------------------------------------------------------------------

    fn interactions(&mut self, root: &Value) -> Result<(), ProviderError> {
        let obj = object(root, "request")?;
        allow_keys(
            obj,
            &[
                "model",
                "agent",
                "agent_config",
                "input",
                "system_instruction",
                "tools",
                "generation_config",
                "response_format",
                "previous_interaction_id",
                "environment",
                "environment_id",
                "service_tier",
                "webhook_config",
                "safety_settings",
                "labels",
                "continuation_token",
                "stream",
                "store",
                "background",
            ],
            "request",
        )?;
        for key in [
            "previous_interaction_id",
            "agent",
            "agent_config",
            "environment",
            "environment_id",
            "webhook_config",
            "continuation_token",
        ] {
            if !is_null(obj.get(key)) {
                return Err(invalid(format!(
                    "{key} carries server-side context Parapet cannot scan"
                )));
            }
        }
        match obj.get("model") {
            Some(Value::String(m)) if !m.is_empty() => {}
            _ => return Err(ProviderError::MissingField("model".into())),
        }
        for key in ["stream", "store", "background"] {
            match obj.get(key) {
                None | Some(Value::Null) | Some(Value::Bool(_)) => {}
                Some(_) => return Err(invalid(format!("{key} must be a boolean"))),
            }
        }
        if let Some(gc) = obj.get("generation_config") {
            self.ia_generation_config(gc)?;
        }
        if let Some(rf) = obj.get("response_format") {
            self.ia_response_format(rf)?;
        }
        if let Some(v) = obj.get("safety_settings") {
            validate_safety_settings(v, false)?;
        }
        if !is_null(obj.get("labels")) {
            validate_labels(obj.get("labels").unwrap())?;
        }
        if let Some(v) = obj.get("service_tier") {
            scalar(v, "service_tier")?;
        }
        match obj.get("system_instruction") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => self.push_text(Role::System, s.clone()),
            Some(_) => return Err(invalid("system_instruction must be a string")),
        }
        match obj.get("tools") {
            None | Some(Value::Null) => {}
            Some(Value::Array(tools)) => {
                for (i, tool) in tools.iter().enumerate() {
                    let at = format!("tools[{i}]");
                    let t = object(tool, &at)?;
                    if t.get("type").and_then(Value::as_str) != Some("function") {
                        return Err(invalid(format!(
                            "{at} is a server-side tool Parapet cannot scan"
                        )));
                    }
                    allow_keys(
                        t,
                        &[
                            "type",
                            "name",
                            "description",
                            "parameters",
                            "short_description",
                            "defer_loading",
                        ],
                        &at,
                    )?;
                    for key in ["description", "short_description"] {
                        match t.get(key) {
                            None | Some(Value::Null) | Some(Value::String(_)) => {}
                            Some(_) => return Err(invalid(format!("{at}.{key} must be a string"))),
                        }
                    }
                    let name = t
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ProviderError::MissingField(format!("{at}.name")))?;
                    self.tool_definition(name, tool, &at)?;
                }
            }
            Some(_) => return Err(invalid("tools must be an array")),
        }
        match obj.get("input") {
            Some(Value::String(s)) => self.push_text(Role::User, s.clone()),
            Some(Value::Array(items)) => {
                let mut loose_text = Vec::new();
                for (i, item) in items.iter().enumerate() {
                    let at = format!("input[{i}]");
                    let ty = object(item, &at)?
                        .get("type")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ProviderError::MissingField(format!("{at}.type")))?;
                    if is_content_type(ty) {
                        loose_text.push(ia_content_text(item, &at)?);
                    } else {
                        self.push_text(Role::User, std::mem::take(&mut loose_text).join(""));
                        self.ia_step(item, ty, &at)?;
                    }
                }
                self.push_text(Role::User, loose_text.join(""));
            }
            Some(Value::Object(_)) => {
                let text = ia_content_text(obj.get("input").unwrap_or(&Value::Null), "input")?;
                self.push_text(Role::User, text);
            }
            None | Some(Value::Null) => return Err(ProviderError::MissingField("input".into())),
            Some(_) => return Err(invalid("input must be a string, object, or array")),
        }
        Ok(())
    }

    fn ia_step(&mut self, step: &Value, ty: &str, at: &str) -> Result<(), ProviderError> {
        let obj = object(step, at)?;
        match ty {
            "user_input" | "model_output" | "system_input" => {
                if ty == "system_input" {
                    allow_keys(
                        obj,
                        &["type", "content", "added_tools", "removed_tools"],
                        at,
                    )?;
                    for key in ["added_tools", "removed_tools"] {
                        match obj.get(key) {
                            None | Some(Value::Null) => {}
                            Some(Value::Array(a)) if a.is_empty() => {}
                            Some(_) => return Err(invalid(format!("{at}.{key} is not supported"))),
                        }
                    }
                } else {
                    allow_keys(obj, &["type", "content"], at)?;
                }
                let role = match ty {
                    "user_input" => Role::User,
                    "model_output" => Role::Assistant,
                    _ => Role::System,
                };
                let text = ia_content_list_text(obj.get("content"), &format!("{at}.content"))?;
                self.push_text(role, text);
            }
            "thought" => {
                allow_keys(obj, &["type", "signature", "summary"], at)?;
                if let Some(sig) = obj.get("signature") {
                    if !sig.is_null() {
                        self.opaque(sig, &format!("{at}.signature"))?;
                    }
                }
                let text = ia_content_list_text(obj.get("summary"), &format!("{at}.summary"))?;
                self.push_text(Role::Assistant, text);
            }
            "function_call" => {
                allow_keys(obj, &["type", "id", "name", "arguments", "signature"], at)?;
                if let Some(sig) = obj.get("signature") {
                    if !sig.is_null() {
                        self.opaque(sig, &format!("{at}.signature"))?;
                    }
                }
                let call =
                    parse_interactions_call(obj).map_err(|e| invalid(format!("{at}: {e}")))?;
                let mut msg = Message::new(Role::Assistant, String::new());
                msg.tool_calls.push(call);
                self.push(msg);
            }
            "function_result" => {
                allow_keys(
                    obj,
                    &["type", "call_id", "name", "result", "is_error", "signature"],
                    at,
                )?;
                if let Some(sig) = obj.get("signature") {
                    if !sig.is_null() {
                        self.opaque(sig, &format!("{at}.signature"))?;
                    }
                }
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ProviderError::MissingField(format!("{at}.call_id")))?;
                let name = match obj.get("name") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(_) => return Err(invalid(format!("{at}.name must be a string"))),
                };
                match obj.get("is_error") {
                    None | Some(Value::Null) | Some(Value::Bool(_)) => {}
                    Some(_) => return Err(invalid(format!("{at}.is_error must be a boolean"))),
                }
                let content = match obj.get("result") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(_)) => {
                        ia_content_list_text(obj.get("result"), &format!("{at}.result"))?
                    }
                    Some(v @ Value::Object(_)) => json_text(v),
                    Some(_) => return Err(invalid(format!("{at}.result has an unsupported type"))),
                };
                let mut msg = Message::new(Role::Tool, content);
                msg.tool_call_id = Some(call_id.to_string());
                msg.tool_name = name;
                self.push(msg);
            }
            _ => return Err(invalid(format!("{at} has a step type Parapet cannot scan"))),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Field helpers
// ---------------------------------------------------------------------------

/// Closed allowlist over camelCase/snake_case alias pairs. Unknown keys and
/// an object that spells one field both ways are refused.
struct AliasFields<'a> {
    obj: &'a Map<String, Value>,
    pairs: &'a [(&'a str, &'a str)],
}

impl<'a> AliasFields<'a> {
    fn new(
        obj: &'a Map<String, Value>,
        pairs: &'a [(&'a str, &'a str)],
        at: &str,
    ) -> Result<Self, ProviderError> {
        for key in obj.keys() {
            if !pairs.iter().any(|(c, s)| key == c || key == s) {
                return Err(invalid(format!("{at} has an unsupported field")));
            }
        }
        for (camel, snake) in pairs {
            if camel != snake && obj.contains_key(*camel) && obj.contains_key(*snake) {
                return Err(invalid(format!("{at} spells {camel} twice")));
            }
        }
        Ok(Self { obj, pairs })
    }

    /// Look up by canonical (camelCase) name.
    fn get(&self, camel: &str) -> Option<&'a Value> {
        let (c, s) = self.pairs.iter().find(|(c, _)| *c == camel)?;
        self.obj.get(*c).or_else(|| self.obj.get(*s))
    }
}

fn object<'a>(value: &'a Value, at: &str) -> Result<&'a Map<String, Value>, ProviderError> {
    value
        .as_object()
        .ok_or_else(|| invalid(format!("{at} must be an object")))
}

fn allow_keys(obj: &Map<String, Value>, allowed: &[&str], at: &str) -> Result<(), ProviderError> {
    if obj.keys().all(|k| allowed.contains(&k.as_str())) {
        Ok(())
    } else {
        Err(invalid(format!("{at} has an unsupported field")))
    }
}

fn is_null(v: Option<&Value>) -> bool {
    matches!(v, None | Some(Value::Null))
}

/// Keys and string leaves of a JSON value, one per line, depth first.
pub(crate) fn json_text(value: &Value) -> String {
    let mut out = Vec::new();
    project_json_text(value, &mut out);
    out.join("\n")
}

/// A JSON scalar (sampling control, enum, flag). Objects and arrays are not
/// scalars.
fn is_scalar(v: &Value) -> bool {
    !matches!(v, Value::Object(_) | Value::Array(_))
}

fn scalar(v: &Value, at: &str) -> Result<(), ProviderError> {
    if is_scalar(v) {
        Ok(())
    } else {
        Err(invalid(format!("{at} must be a scalar")))
    }
}

fn scalar_list(v: &Value, at: &str) -> Result<(), ProviderError> {
    match v {
        Value::Null => Ok(()),
        Value::Array(items) if items.iter().all(is_scalar) => Ok(()),
        _ => Err(invalid(format!("{at} must be a list of scalars"))),
    }
}

impl Decoder {
    /// Closed `generationConfig`: sampling controls are scalars; response
    /// schemas are projected as untrusted text; anything else is refused.
    fn gc_generation_config(&mut self, value: &Value) -> Result<(), ProviderError> {
        if value.is_null() {
            return Ok(());
        }
        let at = "generationConfig";
        let fields = AliasFields::new(
            object(value, at)?,
            &[
                ("temperature", "temperature"),
                ("topP", "top_p"),
                ("topK", "top_k"),
                ("candidateCount", "candidate_count"),
                ("maxOutputTokens", "max_output_tokens"),
                ("stopSequences", "stop_sequences"),
                ("presencePenalty", "presence_penalty"),
                ("frequencyPenalty", "frequency_penalty"),
                ("seed", "seed"),
                ("responseMimeType", "response_mime_type"),
                ("responseLogprobs", "response_logprobs"),
                ("logprobs", "logprobs"),
                ("responseModalities", "response_modalities"),
                ("mediaResolution", "media_resolution"),
                (
                    "enableEnhancedCivicAnswers",
                    "enable_enhanced_civic_answers",
                ),
                ("thinkingConfig", "thinking_config"),
                ("responseSchema", "response_schema"),
                ("responseJsonSchema", "response_json_schema"),
            ],
            at,
        )?;
        for (camel, _) in fields.pairs {
            let Some(v) = fields.get(camel) else { continue };
            let here = format!("{at}.{camel}");
            match *camel {
                "stopSequences" | "responseModalities" => scalar_list(v, &here)?,
                "thinkingConfig" => {
                    if !v.is_null() {
                        let t = AliasFields::new(
                            object(v, &here)?,
                            &[
                                ("includeThoughts", "include_thoughts"),
                                ("thinkingBudget", "thinking_budget"),
                                ("thinkingLevel", "thinking_level"),
                            ],
                            &here,
                        )?;
                        for (c, _) in t.pairs {
                            if let Some(x) = t.get(c) {
                                scalar(x, &format!("{here}.{c}"))?;
                            }
                        }
                    }
                }
                "responseSchema" | "responseJsonSchema" => {
                    if !v.is_null() {
                        self.untrusted_projection(v, &here)?;
                    }
                }
                _ => scalar(v, &here)?,
            }
        }
        Ok(())
    }

    /// Closed Interactions `generation_config`. An object `tool_choice` is
    /// projected as untrusted text.
    fn ia_generation_config(&mut self, value: &Value) -> Result<(), ProviderError> {
        if value.is_null() {
            return Ok(());
        }
        let at = "generation_config";
        let obj = object(value, at)?;
        allow_keys(
            obj,
            &[
                "seed",
                "stop_sequences",
                "tool_choice",
                "stream_function_call_arguments",
                "thinking_level",
                "thinking_summaries",
                "max_output_tokens",
                "temperature",
                "top_p",
            ],
            at,
        )?;
        for (key, v) in obj {
            let here = format!("{at}.{key}");
            match key.as_str() {
                "stop_sequences" => scalar_list(v, &here)?,
                "tool_choice" if v.is_object() => self.untrusted_projection(v, &here)?,
                _ => scalar(v, &here)?,
            }
        }
        Ok(())
    }

    /// Interactions `response_format`: text only; a schema is projected as
    /// untrusted text.
    fn ia_response_format(&mut self, value: &Value) -> Result<(), ProviderError> {
        let items: Vec<&Value> = match value {
            Value::Null => return Ok(()),
            Value::Array(a) => a.iter().collect(),
            v @ Value::Object(_) => vec![v],
            _ => return Err(invalid("response_format must be an object or array")),
        };
        for item in items {
            let obj = object(item, "response_format")?;
            if obj.get("type").and_then(Value::as_str) != Some("text") {
                return Err(invalid("response_format must request text"));
            }
            allow_keys(obj, &["type", "mime_type", "schema"], "response_format")?;
            if let Some(m) = obj.get("mime_type") {
                scalar(m, "response_format.mime_type")?;
            }
            if let Some(schema) = obj.get("schema").filter(|v| !v.is_null()) {
                self.untrusted_projection(schema, "response_format.schema")?;
            }
        }
        Ok(())
    }
}

/// Closed `toolConfig`: function-calling mode and allowed names only.
fn validate_tool_config(value: &Value) -> Result<(), ProviderError> {
    if value.is_null() {
        return Ok(());
    }
    let at = "toolConfig";
    let fields = AliasFields::new(
        object(value, at)?,
        &[("functionCallingConfig", "function_calling_config")],
        at,
    )?;
    if let Some(fcc) = fields.get("functionCallingConfig").filter(|v| !v.is_null()) {
        let here = "toolConfig.functionCallingConfig";
        let f = AliasFields::new(
            object(fcc, here)?,
            &[
                ("mode", "mode"),
                ("allowedFunctionNames", "allowed_function_names"),
            ],
            here,
        )?;
        if let Some(m) = f.get("mode") {
            scalar(m, here)?;
        }
        if let Some(n) = f.get("allowedFunctionNames") {
            scalar_list(n, here)?;
        }
    }
    Ok(())
}

/// Closed safety settings: enum strings only.
fn validate_safety_settings(value: &Value, camel: bool) -> Result<(), ProviderError> {
    let at = if camel {
        "safetySettings"
    } else {
        "safety_settings"
    };
    let items = match value {
        Value::Null => return Ok(()),
        Value::Array(items) => items,
        _ => return Err(invalid(format!("{at} must be an array"))),
    };
    for (i, item) in items.iter().enumerate() {
        let here = format!("{at}[{i}]");
        let obj = object(item, &here)?;
        allow_keys(obj, &["category", "threshold", "method"], &here)?;
        for v in obj.values() {
            scalar(v, &here)?;
        }
    }
    Ok(())
}

/// Billing labels: a flat string map, not sent to the model.
fn validate_labels(value: &Value) -> Result<(), ProviderError> {
    let obj = object(value, "labels")?;
    if obj.values().all(Value::is_string) {
        Ok(())
    } else {
        Err(invalid("labels must map strings to strings"))
    }
}

fn is_content_type(ty: &str) -> bool {
    matches!(ty, "text" | "image" | "audio" | "document" | "video")
}

/// Text of one Interactions content object; media is refused.
fn ia_content_text(value: &Value, at: &str) -> Result<String, ProviderError> {
    let obj = object(value, at)?;
    match obj.get("type").and_then(Value::as_str) {
        Some("text") => {
            allow_keys(obj, &["type", "text", "annotations"], at)?;
            let mut text = obj
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| ProviderError::MissingField(format!("{at}.text")))?;
            // Annotations are replayed to the model with the text; scan them.
            if let Some(ann) = obj.get("annotations").filter(|v| !v.is_null()) {
                let projected = json_text(ann);
                if !projected.is_empty() {
                    text.push('\n');
                    text.push_str(&projected);
                }
            }
            Ok(text)
        }
        _ => Err(invalid(format!("{at} is media Parapet cannot scan"))),
    }
}

fn ia_content_list_text(value: Option<&Value>, at: &str) -> Result<String, ProviderError> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(items)) => {
            let mut out = Vec::new();
            for (i, item) in items.iter().enumerate() {
                out.push(ia_content_text(item, &format!("{at}[{i}]"))?);
            }
            Ok(out.join(""))
        }
        Some(_) => Err(invalid(format!("{at} must be an array"))),
    }
}

fn gc_function_call(value: &Value, at: &str) -> Result<ToolCall, ProviderError> {
    parse_generate_content_call(value).map_err(|e| invalid(format!("{at}: {e}")))
}

fn gc_function_response(value: &Value, at: &str) -> Result<Message, ProviderError> {
    let at = format!("{at}.functionResponse");
    let f = AliasFields::new(
        object(value, &at)?,
        &[
            ("id", "id"),
            ("name", "name"),
            ("response", "response"),
            ("parts", "parts"),
            ("willContinue", "will_continue"),
            ("scheduling", "scheduling"),
        ],
        &at,
    )?;
    match f.get("parts") {
        None | Some(Value::Null) => {}
        Some(Value::Array(p)) if p.is_empty() => {}
        Some(_) => return Err(invalid(format!("{at}.parts is media Parapet cannot scan"))),
    }
    let name = f
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| ProviderError::MissingField(format!("{at}.name")))?;
    let response = match f.get("response") {
        None | Some(Value::Null) => String::new(),
        Some(v @ Value::Object(_)) => json_text(v),
        Some(_) => return Err(invalid(format!("{at}.response must be an object"))),
    };
    let mut msg = Message::new(Role::Tool, response);
    msg.tool_name = Some(name.to_string());
    msg.tool_call_id = match f.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(invalid(format!("{at}.id must be a string"))),
    };
    Ok(msg)
}

// ---------------------------------------------------------------------------
// Tool calls (request replay and model output)
// ---------------------------------------------------------------------------

/// Parse a generateContent `functionCall` object (camelCase or snake_case).
pub fn parse_generate_content_call(value: &Value) -> Result<ToolCall, String> {
    let obj = value.as_object().ok_or("functionCall must be an object")?;
    if obj
        .keys()
        .any(|k| !matches!(k.as_str(), "id" | "name" | "args"))
    {
        return Err("functionCall has an unsupported field".into());
    }
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or("functionCall.name is missing")?;
    let id = match obj.get("id") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("functionCall.id must be a string".into()),
    };
    let arguments = match obj.get("args") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return Err("functionCall.args must be an object".into()),
    };
    Ok(ToolCall {
        id,
        name: name.to_string(),
        arguments,
    })
}

/// Parse an Interactions `function_call` step object.
pub fn parse_interactions_call(obj: &Map<String, Value>) -> Result<ToolCall, String> {
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or("function_call.name is missing")?;
    let id = match obj.get("id") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("function_call.id must be a string".into()),
    };
    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return Err("function_call.arguments must be an object".into()),
    };
    Ok(ToolCall {
        id,
        name: name.to_string(),
        arguments,
    })
}

/// Walk every model-emitted function call in a Gemini response body (either
/// dialect) and let `decide` keep it (`None`) or replace it with refusal text
/// (`Some(reason)`). Returns the replaced call names and reasons.
///
/// generateContent: `candidates[].content.parts[].functionCall`.
/// Interactions: `steps[]` / `outputs[]` items of `type: "function_call"`,
/// also nested under `interaction` (stream lifecycle events).
pub fn rewrite_function_calls(
    json: &mut Value,
    decide: &mut dyn FnMut(Result<ToolCall, String>) -> Option<String>,
) -> Vec<(String, String)> {
    let mut replaced = Vec::new();
    if let Some(candidates) = json.get_mut("candidates").and_then(Value::as_array_mut) {
        for candidate in candidates {
            let Some(parts) = candidate
                .get_mut("content")
                .and_then(|c| c.get_mut("parts"))
                .and_then(Value::as_array_mut)
            else {
                continue;
            };
            for part in parts.iter_mut() {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let call = obj.get("functionCall").or_else(|| obj.get("function_call"));
                let Some(call) = call else { continue };
                let parsed = parse_generate_content_call(call);
                let name = call
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(reason) = decide(parsed) {
                    *part = serde_json::json!({ "text": reason });
                    replaced.push((name, reason));
                }
            }
        }
    }
    let mut steps_holders: Vec<&mut Value> = vec![json];
    while let Some(holder) = steps_holders.pop() {
        let Some(obj) = holder.as_object_mut() else {
            continue;
        };
        for key in ["steps", "outputs"] {
            let Some(steps) = obj.get_mut(key).and_then(Value::as_array_mut) else {
                continue;
            };
            for step in steps.iter_mut() {
                let Some(step_obj) = step.as_object() else {
                    continue;
                };
                if step_obj.get("type").and_then(Value::as_str) != Some("function_call") {
                    continue;
                }
                let parsed = parse_interactions_call(step_obj);
                let name = step_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(reason) = decide(parsed) {
                    *step = serde_json::json!({
                        "type": "model_output",
                        "content": [{ "type": "text", "text": reason }]
                    });
                    replaced.push((name, reason));
                }
            }
        }
        if let Some(inner) = obj.get_mut("interaction") {
            steps_holders.push(inner);
        }
    }
    replaced
}

/// Every call-bearing node in a reply must sit where
/// [`rewrite_function_calls`] looks, and no part may spell its call twice;
/// otherwise Parapet and the client could disagree on which calls exist.
pub fn check_call_coverage(json: &Value) -> Result<(), String> {
    fn count(v: &Value, n: &mut usize) -> Result<(), String> {
        match v {
            Value::Object(o) => {
                let camel = o.contains_key("functionCall");
                let snake = o.contains_key("function_call");
                if camel && snake {
                    return Err("function call spelled twice".into());
                }
                *n += usize::from(camel || snake);
                *n += usize::from(o.get("type").and_then(Value::as_str) == Some("function_call"));
                for x in o.values() {
                    count(x, n)?;
                }
            }
            Value::Array(a) => {
                for x in a {
                    count(x, n)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut total = 0;
    count(json, &mut total)?;
    if total == 0 {
        return Ok(());
    }
    let mut seen = 0usize;
    let mut probe = json.clone();
    rewrite_function_calls(&mut probe, &mut |_| {
        seen += 1;
        None
    });
    if seen == total {
        Ok(())
    } else {
        Err("function call outside the supported reply shape".into())
    }
}

/// Strict decode of a successful non-streaming Gemini reply: well-formed
/// JSON object, no duplicate keys, every call in a supported position.
pub fn check_success_body(body: &[u8]) -> Result<(), String> {
    let json = StrictJsonParser
        .parse(body)
        .map_err(|_| "reply is not strict JSON".to_string())?;
    if !json.is_object() {
        return Err("reply is not a JSON object".into());
    }
    check_call_coverage(&json)
}

// ---------------------------------------------------------------------------
// Adapter (errors and shape-dispatched parsing)
// ---------------------------------------------------------------------------

/// Google RPC status name for an HTTP status.
pub fn google_status(status: u16) -> &'static str {
    match status {
        400 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        501 => "UNIMPLEMENTED",
        502 | 503 => "UNAVAILABLE",
        504 => "DEADLINE_EXCEEDED",
        s if s >= 500 => "INTERNAL",
        _ => "FAILED_PRECONDITION",
    }
}

/// Adapter for both Gemini dialects. `parse_request` picks the dialect from
/// the body shape; the engine uses the path-selected [`decode_request`].
pub struct GeminiAdapter;

impl ProviderAdapter for GeminiAdapter {
    fn parse_request(&self, body: &[u8]) -> Result<Vec<Message>, ProviderError> {
        let wire = match serde_json::from_slice::<Value>(body) {
            Ok(v) if v.get("input").is_some() => GeminiWire::Interactions,
            _ => GeminiWire::GenerateContent,
        };
        decode_request(wire, body).map(|d| d.messages)
    }

    fn serialize_error(&self, error: &str, status: u16) -> Vec<u8> {
        let body = serde_json::json!({
            "error": {
                "code": status,
                "message": error,
                "status": google_status(status),
            }
        });
        serde_json::to_vec(&body).unwrap_or_default()
    }

    fn provider_type(&self) -> ProviderType {
        ProviderType::Gemini
    }
}

#[cfg(test)]
#[path = "gemini_tests.rs"]
mod tests;
