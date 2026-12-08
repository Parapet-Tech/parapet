// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Inbound-shadow signal recording (`signal_log` config, off by default).
//!
//! One `signal_record.v1` inbound record per request, finalized on every
//! terminal path of the inbound pipeline, plus one linked completion record
//! per response body. Records go to an isolated writer (see `sink`) and can
//! never change a request's status, body or headers beyond the added
//! `x-parapet-record-id`.

pub mod build_identity;
pub mod builder;
pub mod record;
pub mod replay;
pub mod sink;

pub use builder::RecordBuilder;
pub use record::SignalRecord;
pub use sink::{FileSignalSink, SignalLogSettings, SignalRecordSink};

/// Self-removing test directory under the crate's `target/`, with a not yet
/// created `log` subdirectory path for the sink.
#[cfg(test)]
pub(crate) fn test_dir() -> (tempfile::TempDir, std::path::PathBuf) {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp");
    std::fs::create_dir_all(&base).unwrap();
    let tmp = tempfile::tempdir_in(&base).unwrap();
    let log = tmp.path().join("log");
    (tmp, log)
}
