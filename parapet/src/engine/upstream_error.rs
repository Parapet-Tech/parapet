// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Truthful, bounded reporting of ordinary upstream errors on the Responses
//! wire.
//!
//! An upstream 401/429/400/5xx is not a guardrail decision. The client gets the
//! upstream status (from a fixed allowlist), a Parapet-built error body, and
//! at most two upstream labels (`error.type`, `error.code`) that pass a strict
//! charset check. Upstream messages, params and headers are never echoed:
//! they can reflect request content or provider diagnostics. The only copied
//! header is a digits-only `Retry-After` on 429/503.

use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use std::fmt;

/// Maximum length of an echoed upstream label.
pub(super) const MAX_LABEL_LEN: usize = 64;

/// Maximum number of upstream error-body bytes read before giving up on labels.
pub(super) const MAX_ERROR_BODY_BYTES: usize = 16 * 1024;

/// Upstream statuses passed through unchanged; anything else becomes 502.
const PRESERVED_STATUSES: [u16; 13] = [
    400, 401, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504,
];

/// An upstream label that matched `^[a-z0-9_.-]{1,64}$`. `Copy` so it can ride
/// inside fixed-name outcomes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct SanitizedLabel {
    bytes: [u8; MAX_LABEL_LEN],
    len: u8,
}

impl SanitizedLabel {
    pub(super) fn parse(value: &str) -> Option<Self> {
        let raw = value.as_bytes();
        if raw.is_empty()
            || raw.len() > MAX_LABEL_LEN
            || !raw
                .iter()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-'))
        {
            return None;
        }
        let mut bytes = [0u8; MAX_LABEL_LEN];
        bytes[..raw.len()].copy_from_slice(raw);
        Some(Self {
            bytes,
            len: raw.len() as u8,
        })
    }

    pub(super) fn as_str(&self) -> &str {
        // Only ASCII bytes are ever stored.
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

impl fmt::Debug for SanitizedLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Bounded summary of an ordinary upstream error.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct UpstreamErrorSummary {
    pub(super) upstream_status: u16,
    pub(super) error_type: Option<SanitizedLabel>,
    pub(super) code: Option<SanitizedLabel>,
    pub(super) retry_after: Option<u32>,
}

impl fmt::Debug for UpstreamErrorSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UpstreamErrorSummary({})", self.upstream_status)
    }
}

impl UpstreamErrorSummary {
    /// Summarize an upstream error from its status and (possibly partial or
    /// absent) body. Only top-level `error.type` / `error.code` strings that
    /// pass [`SanitizedLabel::parse`] are kept.
    pub(super) fn from_parts(status: StatusCode, body: &[u8]) -> Self {
        let (error_type, code) = labels_from_body(body);
        Self {
            upstream_status: status.as_u16(),
            error_type,
            code,
            retry_after: None,
        }
    }

    /// Attach a `Retry-After` value when it is 1-6 ASCII digits and the
    /// upstream status is 429 or 503.
    pub(super) fn with_retry_after(mut self, value: Option<&HeaderValue>) -> Self {
        self.retry_after = if matches!(self.upstream_status, 429 | 503) {
            value.and_then(|v| parse_retry_after(v.as_bytes()))
        } else {
            None
        };
        self
    }

    /// Status returned to the client.
    pub(super) fn client_status(&self) -> StatusCode {
        if PRESERVED_STATUSES.contains(&self.upstream_status) {
            StatusCode::from_u16(self.upstream_status).unwrap_or(StatusCode::BAD_GATEWAY)
        } else {
            StatusCode::BAD_GATEWAY
        }
    }

    /// Parapet-built OpenAI-shaped error body.
    pub(super) fn body(&self) -> Vec<u8> {
        let body = serde_json::json!({
            "error": {
                "message": format!("upstream returned HTTP {}", self.upstream_status),
                "type": self.error_type.as_ref().map_or("upstream_error", |l| l.as_str()),
                "code": self.code.as_ref().map(|l| l.as_str()),
            }
        });
        serde_json::to_vec(&body).unwrap_or_default()
    }

    /// Response headers: JSON content type, Parapet error metadata and an
    /// optional digits-only `Retry-After`. Never `x-parapet-blocked-by`.
    pub(super) fn headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        headers.insert(
            "x-parapet-error",
            HeaderValue::from_static("upstream_error"),
        );
        headers.insert(
            "x-parapet-upstream-status",
            HeaderValue::from(self.upstream_status),
        );
        if let Some(seconds) = self.retry_after {
            headers.insert(header::RETRY_AFTER, HeaderValue::from(seconds));
        }
        headers
    }
}

fn labels_from_body(body: &[u8]) -> (Option<SanitizedLabel>, Option<SanitizedLabel>) {
    if body.len() > MAX_ERROR_BODY_BYTES {
        return (None, None);
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return (None, None);
    };
    let Some(error) = value.get("error").and_then(|e| e.as_object()) else {
        return (None, None);
    };
    let label = |key: &str| {
        error
            .get(key)
            .and_then(|v| v.as_str())
            .and_then(SanitizedLabel::parse)
    };
    (label("type"), label("code"))
}

fn parse_retry_after(raw: &[u8]) -> Option<u32> {
    if raw.is_empty() || raw.len() > 6 || !raw.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(raw).ok()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_charset_and_length() {
        assert_eq!(
            SanitizedLabel::parse("rate_limit_exceeded").map(|l| l.as_str().to_string()),
            Some("rate_limit_exceeded".to_string())
        );
        assert!(SanitizedLabel::parse("invalid.api-key_2").is_some());
        assert!(SanitizedLabel::parse(&"a".repeat(64)).is_some());
        assert!(SanitizedLabel::parse(&"a".repeat(65)).is_none());
        assert!(SanitizedLabel::parse("").is_none());
        assert!(SanitizedLabel::parse("Invalid").is_none());
        assert!(SanitizedLabel::parse("has space").is_none());
        assert!(SanitizedLabel::parse("sk-proj/abc").is_none());
        assert!(SanitizedLabel::parse("caf\u{e9}").is_none());
    }

    #[test]
    fn labels_only_from_top_level_error_strings() {
        let s = UpstreamErrorSummary::from_parts(
            StatusCode::TOO_MANY_REQUESTS,
            br#"{"error":{"type":"requests","code":"rate_limit_exceeded","message":"SECRET_CANARY"}}"#,
        );
        assert_eq!(s.error_type.unwrap().as_str(), "requests");
        assert_eq!(s.code.unwrap().as_str(), "rate_limit_exceeded");

        let numeric = UpstreamErrorSummary::from_parts(
            StatusCode::BAD_REQUEST,
            br#"{"error":{"code":123,"type":["x"]}}"#,
        );
        assert!(numeric.code.is_none() && numeric.error_type.is_none());

        for body in [
            &b"not json"[..],
            br#"{"error":"invalid_api_key"}"#,
            br#"{"response":{"error":{"code":"x"}}}"#,
            b"",
        ] {
            let s = UpstreamErrorSummary::from_parts(StatusCode::UNAUTHORIZED, body);
            assert!(s.code.is_none() && s.error_type.is_none());
        }

        let mut big = br#"{"error":{"code":"late_code","pad":""#.to_vec();
        big.extend(std::iter::repeat(b'x').take(MAX_ERROR_BODY_BYTES));
        big.extend(br#""}}"#);
        assert!(
            UpstreamErrorSummary::from_parts(StatusCode::BAD_REQUEST, &big)
                .code
                .is_none()
        );
    }

    #[test]
    fn labels_survive_at_exactly_the_body_limit() {
        let prefix = br#"{"error":{"code":"edge_code","pad":""#;
        let suffix = br#""}}"#;
        let mut body = prefix.to_vec();
        body.extend(
            std::iter::repeat(b'x').take(MAX_ERROR_BODY_BYTES - prefix.len() - suffix.len()),
        );
        body.extend(suffix);
        assert_eq!(body.len(), MAX_ERROR_BODY_BYTES);
        let s = UpstreamErrorSummary::from_parts(StatusCode::BAD_REQUEST, &body);
        assert_eq!(s.code.unwrap().as_str(), "edge_code");
    }

    #[test]
    fn status_mapping_preserves_allowlist_only() {
        for status in PRESERVED_STATUSES {
            let s = UpstreamErrorSummary::from_parts(StatusCode::from_u16(status).unwrap(), b"");
            assert_eq!(s.client_status().as_u16(), status);
        }
        for status in [201u16, 204, 302, 418, 451, 501, 599] {
            let s = UpstreamErrorSummary::from_parts(StatusCode::from_u16(status).unwrap(), b"");
            assert_eq!(s.client_status(), StatusCode::BAD_GATEWAY, "{status}");
            assert_eq!(s.upstream_status, status);
        }
    }

    #[test]
    fn retry_after_digits_only_on_429_and_503() {
        let v = |s: &'static str| HeaderValue::from_static(s);
        let base = |status| UpstreamErrorSummary::from_parts(status, b"");
        assert_eq!(
            base(StatusCode::TOO_MANY_REQUESTS)
                .with_retry_after(Some(&v("0")))
                .retry_after,
            Some(0)
        );
        assert_eq!(
            base(StatusCode::SERVICE_UNAVAILABLE)
                .with_retry_after(Some(&v("120")))
                .retry_after,
            Some(120)
        );
        assert_eq!(
            base(StatusCode::TOO_MANY_REQUESTS)
                .with_retry_after(Some(&v("999999")))
                .retry_after,
            Some(999_999)
        );
        for bad in ["9999999", "12a", "", " 5", "Wed, 21 Oct 2015 07:28:00 GMT"] {
            assert_eq!(
                base(StatusCode::TOO_MANY_REQUESTS)
                    .with_retry_after(Some(&v(bad)))
                    .retry_after,
                None,
                "{bad}"
            );
        }
        assert_eq!(
            base(StatusCode::UNAUTHORIZED)
                .with_retry_after(Some(&v("5")))
                .retry_after,
            None
        );
    }

    #[test]
    fn body_and_headers_are_parapet_built() {
        let s = UpstreamErrorSummary::from_parts(
            StatusCode::UNAUTHORIZED,
            br#"{"error":{"type":"invalid_request_error","code":"invalid_api_key","message":"Incorrect API key sk-SECRET_CANARY","param":"REQUEST_TEXT_CANARY"}}"#,
        );
        let body: serde_json::Value = serde_json::from_slice(&s.body()).unwrap();
        assert_eq!(body["error"]["message"], "upstream returned HTTP 401");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "invalid_api_key");
        let text = String::from_utf8(s.body()).unwrap();
        assert!(!text.contains("CANARY"));
        let headers = s.headers();
        assert_eq!(headers["x-parapet-error"], "upstream_error");
        assert_eq!(headers["x-parapet-upstream-status"], "401");
        assert!(headers.get("x-parapet-blocked-by").is_none());
        assert!(headers.get(header::RETRY_AFTER).is_none());
        assert_eq!(format!("{s:?}"), "UpstreamErrorSummary(401)");

        let bare = UpstreamErrorSummary::from_parts(StatusCode::INTERNAL_SERVER_ERROR, b"oops");
        let body: serde_json::Value = serde_json::from_slice(&bare.body()).unwrap();
        assert_eq!(body["error"]["type"], "upstream_error");
        assert!(body["error"]["code"].is_null());
    }
}
