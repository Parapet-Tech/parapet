// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Request lifecycle record builder and completion-tracking response body.
//!
//! A `RecordBuilder` is created when a request reaches the engine and is
//! finalized exactly once: by `finalize_response`, by `finalize_error`, or,
//! if neither ran (the request future was dropped), by `Drop` as
//! `abandoned`. Every sink call is wrapped in `catch_unwind` so recording can
//! never fail a request.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use axum::body::Body;
use axum::http::HeaderMap;
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};

use super::record::{
    header_records, sanitize_caller_id, CombinerRecord, CompletionOutcome, CompletionRecord,
    InboundAction, InboundRecord, LayersRecord, MessageMeta, RecordKind, SignalRecord, Stage,
    SCHEMA,
};
use super::sink::{now_ms, SignalRecordSink};

pub const RECORD_ID_HEADER: &str = "x-parapet-record-id";

/// Fail-closed digest of every compiled crate input (`build.rs`, manifest,
/// lockfile, sources, embedded assets) and behavior-relevant compilation
/// identity (target, host, profile, opt-level, debuginfo, Cargo features,
/// cfg flags, rustflags, and rustc/cargo versions).
pub const BUILD_DIGEST: &str = env!("PARAPET_BUILD_DIGEST");
/// Git commit of this build when known (informational).
pub const BUILD_COMMIT: &str = env!("PARAPET_GIT_COMMIT");

/// Request facts known when the engine receives the request.
pub struct RequestFacts<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub headers: &'a HeaderMap,
    pub body: &'a Bytes,
    pub engine_version: &'a str,
    pub contract_hash: &'a str,
}

pub struct RecordBuilder {
    sink: Arc<dyn SignalRecordSink>,
    record_id: String,
    start: Instant,
    unix_ms: u64,
    stage: Stage,
    inbound: InboundRecord,
    body: Option<Bytes>,
    finalized: bool,
    /// Set by the engine's upstream sender when it actually opens the
    /// upstream request. Only this makes a request `forwarded`.
    upstream_opened: Arc<AtomicBool>,
}

impl RecordBuilder {
    pub fn new(sink: Arc<dyn SignalRecordSink>, facts: RequestFacts<'_>) -> Self {
        let body_ref = guard(|| sink.body_ref(facts.body)).flatten();
        let body = body_ref.as_ref().map(|_| facts.body.clone());
        let inbound = InboundRecord {
            engine_version: facts.engine_version.to_string(),
            build_digest: BUILD_DIGEST.to_string(),
            build_commit: BUILD_COMMIT.to_string(),
            contract_hash: facts.contract_hash.to_string(),
            method: facts.method.to_string(),
            path: facts.path.to_string(),
            basis: "whole_message".into(),
            caller_request_id: facts
                .headers
                .get("x-request-id")
                .and_then(|v| sanitize_caller_id(v.as_bytes())),
            headers: header_records(facts.headers),
            body_bytes: facts.body.len(),
            body_ref,
            stage: Stage::Received.as_str().into(),
            ..Default::default()
        };
        Self {
            sink,
            record_id: uuid::Uuid::new_v4().to_string(),
            start: Instant::now(),
            unix_ms: now_ms(),
            stage: Stage::Received,
            inbound,
            body,
            finalized: false,
            upstream_opened: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Flag the engine sets when the upstream request is actually opened.
    pub fn upstream_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.upstream_opened)
    }

    fn opened(&self) -> bool {
        self.upstream_opened.load(Ordering::SeqCst)
    }

    pub fn record_id(&self) -> &str {
        &self.record_id
    }

    /// Advance to `stage`; stages never move backwards.
    pub fn stage(&mut self, stage: Stage) {
        if stage > self.stage {
            self.stage = stage;
            self.inbound.stage = stage.as_str().into();
        }
    }

    pub fn reached(&self) -> Stage {
        self.stage
    }

    pub fn set_route(&mut self, provider: &str, model: &str) {
        self.inbound.provider = provider.to_string();
        self.inbound.model = model.to_string();
    }

    pub fn set_basis(&mut self, basis: &str) {
        self.inbound.basis = basis.to_string();
    }

    pub fn set_messages(&mut self, messages: Vec<MessageMeta>) {
        self.inbound.messages = messages;
    }

    pub fn layers_mut(&mut self) -> &mut LayersRecord {
        &mut self.inbound.layers
    }

    pub fn set_combiner(&mut self, combiner: CombinerRecord) {
        self.inbound.combiner = Some(combiner);
    }

    /// Finalize from the pipeline's response. The request was forwarded if
    /// the upstream request was opened; otherwise it was refused locally.
    /// Returns whether the record was admitted to the sink queue.
    pub fn finalize_response(&mut self, status: u16, headers: &HeaderMap) -> bool {
        let header = |n: &str| headers.get(n).and_then(|v| v.to_str().ok()).map(str::to_string);
        self.inbound.status = Some(status);
        self.inbound.response_blocked_by = header("x-parapet-blocked-by");
        self.inbound.response_error = header("x-parapet-error");
        if self.opened() {
            self.inbound.inbound_action = Some(InboundAction::Forwarded);
        } else {
            self.inbound.inbound_action = Some(InboundAction::Refused);
            self.inbound.refused_by = self
                .inbound
                .response_blocked_by
                .clone()
                .or_else(|| self.inbound.response_error.clone());
        }
        self.submit()
    }

    /// Finalize after the pipeline returned a transport error.
    pub fn finalize_error(&mut self) -> bool {
        self.inbound.inbound_action = Some(InboundAction::Error);
        self.submit()
    }

    /// Wrap a response body so one completion record with this record id is
    /// written when it ends, errors or is dropped.
    pub fn track_body(&self, body: Body, status: u16) -> Body {
        Body::new(TrackedBody {
            inner: body,
            tracker: Some(CompletionTracker {
                sink: Arc::clone(&self.sink),
                record_id: self.record_id.clone(),
                start: self.start,
                bytes: 0,
                status,
            }),
        })
    }

    fn submit(&mut self) -> bool {
        if self.finalized {
            return false;
        }
        self.finalized = true;
        if self.opened() {
            self.stage(Stage::Upstream);
        }
        let mut inbound = std::mem::take(&mut self.inbound);
        inbound.elapsed_ms = Some(self.start.elapsed().as_millis() as u64);
        inbound.would_block = would_block(&inbound.layers);
        let record = SignalRecord {
            schema: SCHEMA.into(),
            kind: RecordKind::Inbound,
            record_id: self.record_id.clone(),
            unix_ms: self.unix_ms,
            inbound: Some(inbound),
            completion: None,
            dropped: None,
        };
        let body = self.body.take();
        let sink = &self.sink;
        guard(|| sink.submit(record, body)).unwrap_or(false)
    }
}

impl Drop for RecordBuilder {
    fn drop(&mut self) {
        if !self.finalized {
            self.inbound.inbound_action = Some(InboundAction::Abandoned);
            let _ = self.submit();
        }
    }
}

fn would_block(layers: &LayersRecord) -> Vec<String> {
    let mut out = Vec::new();
    if layers.l1.would_block {
        out.push("l1".to_string());
    }
    if layers.l2a.would_block {
        out.push("l2a".to_string());
    }
    if layers.l3_inbound.would_block {
        out.push("l3_inbound".to_string());
    }
    if layers.l4.would_block {
        out.push("l4".to_string());
    }
    out
}

fn guard<T>(f: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(f)).ok()
}

struct CompletionTracker {
    sink: Arc<dyn SignalRecordSink>,
    record_id: String,
    start: Instant,
    bytes: u64,
    status: u16,
}

impl CompletionTracker {
    fn finish(self, outcome: CompletionOutcome) {
        let record = SignalRecord {
            schema: SCHEMA.into(),
            kind: RecordKind::Completion,
            record_id: self.record_id,
            unix_ms: now_ms(),
            inbound: None,
            completion: Some(CompletionRecord {
                outcome,
                status: self.status,
                body_bytes_sent: self.bytes,
                elapsed_ms: self.start.elapsed().as_millis() as u64,
            }),
            dropped: None,
        };
        let sink = &self.sink;
        let _ = guard(|| sink.submit(record, None));
    }
}

/// Response body that passes frames through unchanged (size hint and end of
/// stream included) and writes one completion record.
struct TrackedBody {
    inner: Body,
    tracker: Option<CompletionTracker>,
}

impl HttpBody for TrackedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = &mut *self;
        let polled = Pin::new(&mut this.inner).poll_frame(cx);
        match &polled {
            Poll::Ready(Some(Ok(frame))) => {
                if let (Some(t), Some(data)) = (this.tracker.as_mut(), frame.data_ref()) {
                    t.bytes += data.len() as u64;
                }
            }
            Poll::Ready(Some(Err(_))) => {
                if let Some(t) = this.tracker.take() {
                    t.finish(CompletionOutcome::Error);
                }
            }
            Poll::Ready(None) => {
                if let Some(t) = this.tracker.take() {
                    t.finish(CompletionOutcome::End);
                }
            }
            Poll::Pending => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for TrackedBody {
    fn drop(&mut self) {
        if let Some(t) = self.tracker.take() {
            // Hyper may not poll past the last frame of a body whose length
            // is known; an exhausted body is a normal end, not a drop.
            let outcome = if self.inner.is_end_stream() {
                CompletionOutcome::End
            } else {
                CompletionOutcome::Dropped
            };
            t.finish(outcome);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    use std::sync::Mutex;

    #[derive(Default)]
    pub struct MemSink {
        pub records: Mutex<Vec<(SignalRecord, Option<Bytes>)>>,
        pub capture: bool,
        pub panic: bool,
    }

    impl SignalRecordSink for MemSink {
        fn submit(&self, record: SignalRecord, body: Option<Bytes>) -> bool {
            if self.panic {
                panic!("sink panic");
            }
            self.records.lock().unwrap().push((record, body));
            true
        }
        fn body_ref(&self, body: &[u8]) -> Option<String> {
            if self.panic {
                panic!("sink panic");
            }
            self.capture.then(|| format!("ref-{}", body.len()))
        }
    }

    fn builder(sink: &Arc<MemSink>, headers: &HeaderMap, body: &Bytes) -> RecordBuilder {
        let dyn_sink: Arc<dyn SignalRecordSink> = sink.clone();
        RecordBuilder::new(
            dyn_sink,
            RequestFacts {
                method: "POST",
                path: "/v1/responses",
                headers,
                body,
                engine_version: "test",
                contract_hash: "abc",
            },
        )
    }

    fn inbound(sink: &MemSink) -> Vec<InboundRecord> {
        sink.records
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(r, _)| r.inbound.clone())
            .collect()
    }

    #[test]
    fn forwarded_record_with_would_block_and_captured_body() {
        let sink = Arc::new(MemSink {
            capture: true,
            ..Default::default()
        });
        let mut h = HeaderMap::new();
        h.insert("x-request-id", "req-7".parse().unwrap());
        h.insert("authorization", "Bearer sk-x".parse().unwrap());
        let body = Bytes::from_static(b"{\"input\":\"hi\"}");
        let mut b = builder(&sink, &h, &body);
        b.stage(Stage::Decoded);
        b.layers_mut().l1.would_block = true;
        b.layers_mut().l4.would_block = true;
        b.stage(Stage::InboundScanned);
        b.upstream_flag().store(true, Ordering::SeqCst);
        b.stage(Stage::Normalized); // never moves backwards
        assert!(b.finalize_response(200, &HeaderMap::new()));
        drop(b);
        let recs = sink.records.lock().unwrap();
        assert_eq!(recs.len(), 1, "finalized exactly once");
        let (r, captured) = &recs[0];
        let i = r.inbound.as_ref().unwrap();
        assert_eq!(i.inbound_action, Some(InboundAction::Forwarded));
        assert_eq!(i.stage, "upstream");
        assert_eq!(i.would_block, vec!["l1".to_string(), "l4".to_string()]);
        assert_eq!(i.caller_request_id.as_deref(), Some("req-7"));
        assert_eq!(i.body_ref.as_deref(), Some("ref-14"));
        assert_eq!(captured.as_deref(), Some(&b"{\"input\":\"hi\"}"[..]));
        assert_eq!(i.status, Some(200));
        assert!(!serde_json::to_string(r).unwrap().contains("sk-x"));
    }

    #[test]
    fn refused_record_carries_blocked_by() {
        let sink = Arc::new(MemSink::default());
        let body = Bytes::new();
        let mut b = builder(&sink, &HeaderMap::new(), &body);
        b.stage(Stage::Decoded);
        let mut resp = HeaderMap::new();
        resp.insert("x-parapet-blocked-by", "l0".parse().unwrap());
        b.finalize_response(403, &resp);
        let i = &inbound(&sink)[0];
        assert_eq!(i.inbound_action, Some(InboundAction::Refused));
        assert_eq!(i.refused_by.as_deref(), Some("l0"));
        assert_eq!(i.body_ref, None);
    }

    #[test]
    fn dropped_builder_is_abandoned_and_error_is_error() {
        let sink = Arc::new(MemSink::default());
        let body = Bytes::new();
        drop(builder(&sink, &HeaderMap::new(), &body));
        let mut b = builder(&sink, &HeaderMap::new(), &body);
        b.finalize_error();
        b.finalize_error();
        drop(b);
        let recs = inbound(&sink);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].inbound_action, Some(InboundAction::Abandoned));
        assert_eq!(recs[1].inbound_action, Some(InboundAction::Error));
    }

    #[test]
    fn panicking_sink_never_escapes() {
        let sink = Arc::new(MemSink {
            panic: true,
            ..Default::default()
        });
        let body = Bytes::from_static(b"x");
        let mut b = builder(&sink, &HeaderMap::new(), &body);
        assert!(!b.finalize_response(200, &HeaderMap::new()), "panicking sink admits nothing");
        let tracked = b.track_body(Body::from("abc"), 200);
        drop(tracked);
        drop(b);
    }

    #[tokio::test]
    async fn completion_end_and_dropped() {
        let sink = Arc::new(MemSink::default());
        let body = Bytes::new();
        let mut b = builder(&sink, &HeaderMap::new(), &body);
        b.upstream_flag().store(true, Ordering::SeqCst);
        b.finalize_response(200, &HeaderMap::new());
        let tracked = b.track_body(Body::from("hello"), 200);
        assert_eq!(tracked.size_hint().exact(), Some(5));
        let collected = tracked.collect().await.unwrap().to_bytes();
        assert_eq!(&collected[..], b"hello");

        let stream = futures_util::stream::iter(vec![
            Ok::<_, std::io::Error>(Bytes::from_static(b"ab")),
            Ok(Bytes::from_static(b"cd")),
        ]);
        let mut partial = b.track_body(Body::from_stream(stream), 200);
        let first = partial.frame().await.unwrap().unwrap();
        assert_eq!(first.data_ref().map(|d| d.len()), Some(2));
        drop(partial);

        let recs = sink.records.lock().unwrap();
        let comps: Vec<_> = recs
            .iter()
            .filter_map(|(r, _)| r.completion.clone().map(|c| (r.record_id.clone(), c)))
            .collect();
        assert_eq!(comps.len(), 2);
        assert!(comps.iter().all(|(id, _)| id == b.record_id()));
        assert_eq!(comps[0].1.outcome, CompletionOutcome::End);
        assert_eq!(comps[0].1.body_bytes_sent, 5);
        assert_eq!(comps[1].1.outcome, CompletionOutcome::Dropped);
        assert_eq!(comps[1].1.body_bytes_sent, 2);
    }
}
