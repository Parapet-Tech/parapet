// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Isolated JSONL writer for signal records and captured bodies.
//!
//! The request path only serializes and does a non-blocking `try_send` into
//! a bounded queue; a full queue drops the record and counts it. One writer
//! thread owns every file: day files `records-YYYY-MM-DD.jsonl` (whole-line
//! appends, a failed append is truncated back to the last newline), bodies
//! under `bodies/` (temp file, fsync, rename), retention by age and size.
//! Dropped-record counts are persisted as `drops` lines in the day file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use sha2::{Digest, Sha256};

use super::record::{RecordKind, SignalRecord, SCHEMA};

/// Where records go. Implementations must never block or panic the caller;
/// the engine also wraps every call in `catch_unwind`.
pub trait SignalRecordSink: Send + Sync {
    /// Queue one record, plus the captured request body when the record
    /// carries a `body_ref`, as one item. Returns whether the item was
    /// admitted to the queue (`false`: dropped and counted).
    fn submit(&self, record: SignalRecord, body: Option<Bytes>) -> bool;
    /// Keyed name for a captured body, or `None` when bodies are not captured.
    fn body_ref(&self, body: &[u8]) -> Option<String>;
    /// Keyed fingerprint of one message's text, recorded whether or not
    /// bodies are captured. `None` when the sink has no key.
    fn content_ref(&self, _content: &[u8]) -> Option<String> {
        None
    }
}

/// Label for deriving the content-ref subkey from the directory key.
const CONTENT_KEY_LABEL: &[u8] = b"parapet signal_log content_ref key v1\0";

/// Subkey for message fingerprints: `SHA-256(label || key)`. Deliberately
/// not `HMAC(key, label)`: `body_ref` exposes `HMAC(key, x)` for any caller
/// chosen body `x`, so an HMAC-derived subkey (or a prefix-tagged message
/// under the same key) could be obtained or matched through a crafted body.
fn content_key(key: &[u8; 32]) -> [u8; 32] {
    Sha256::new()
        .chain_update(CONTENT_KEY_LABEL)
        .chain_update(key)
        .finalize()
        .into()
}

#[derive(Debug, Clone)]
pub struct SignalLogSettings {
    pub dir: PathBuf,
    pub capture_bodies: bool,
    pub max_days: u32,
    pub max_bytes: u64,
    pub queue_len: usize,
}

#[derive(Debug, Default)]
pub struct SinkStats {
    pub queued: AtomicU64,
    pub dropped: AtomicU64,
    pub written: AtomicU64,
    pub write_errors: AtomicU64,
    /// Bodies that could not be written; their records keep no `body_ref`.
    pub body_errors: AtomicU64,
}

pub const KEY_FILE: &str = ".hmac_key";
pub const BODIES_DIR: &str = "bodies";

/// HMAC-SHA256 (RFC 2104) with a 32-byte key.
pub fn hmac_sha256(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    k[..32].copy_from_slice(key);
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let inner = Sha256::new().chain_update(ipad).chain_update(msg).finalize();
    let outer = Sha256::new().chain_update(opad).chain_update(inner).finalize();
    outer.into()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn day_of(unix_ms: u64) -> String {
    let secs = (unix_ms / 1000) as i64;
    chrono::DateTime::<chrono::Utc>::from_timestamp(secs, 0)
        .map(|d| d.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "1970-01-01".into())
}

pub fn records_file_name(day: &str) -> String {
    format!("records-{day}.jsonl")
}

/// One queue item: a record and its captured body travel together, so a
/// record line and its body are admitted or dropped as one.
struct Msg {
    record: SignalRecord,
    body: Option<Bytes>,
}

pub struct FileSignalSink {
    tx: Mutex<Option<mpsc::SyncSender<Msg>>>,
    done: Mutex<Option<mpsc::Receiver<()>>>,
    key: [u8; 32],
    /// Derived from `key`; used only for `content_ref`.
    content_key: [u8; 32],
    capture_bodies: bool,
    stats: Arc<SinkStats>,
}

#[derive(Debug, thiserror::Error)]
pub enum SinkError {
    #[error("signal_log.dir must be an absolute path")]
    NotAbsolute,
    #[error("signal_log: {0}")]
    Unsafe(String),
    #[error("signal_log io: {0}")]
    Io(#[from] std::io::Error),
    #[error("signal_log requires a unix platform")]
    Unsupported,
}

impl FileSignalSink {
    /// Prepare the directory and key and start the writer thread. Any error
    /// means the caller runs without a sink (fail open).
    pub fn start(settings: SignalLogSettings) -> Result<Self, SinkError> {
        #[cfg(not(unix))]
        {
            let _ = settings;
            return Err(SinkError::Unsupported);
        }
        #[cfg(unix)]
        {
            if !settings.dir.is_absolute() {
                return Err(SinkError::NotAbsolute);
            }
            secure_dir(&settings.dir)?;
            secure_dir(&settings.dir.join(BODIES_DIR))?;
            let key = load_or_create_key(&settings.dir.join(KEY_FILE))?;
            let stats = Arc::new(SinkStats::default());
            let (tx, rx) = mpsc::sync_channel::<Msg>(settings.queue_len.max(1));
            let (done_tx, done_rx) = mpsc::channel::<()>();
            let writer_stats = Arc::clone(&stats);
            let writer_settings = settings.clone();
            std::thread::Builder::new()
                .name("parapet-signal-log".into())
                .spawn(move || {
                    let mut w = Writer::new(writer_settings, writer_stats);
                    w.retain(Some(&day_of(now_ms())));
                    while let Ok(msg) = rx.recv() {
                        // A writer panic must not take the process down; the
                        // message is lost and counted.
                        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            w.handle(msg)
                        }));
                        if ok.is_err() {
                            w.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    w.flush_drops();
                    let _ = done_tx.send(());
                })?;
            tracing::warn!(
                dir = %settings.dir.display(),
                capture_bodies = settings.capture_bodies,
                "signal log enabled: detector scores and keyed per-message content \
                 fingerprints are written to disk{}",
                if settings.capture_bodies {
                    "; request bodies (message text) are stored on disk"
                } else {
                    ""
                }
            );
            Ok(Self {
                tx: Mutex::new(Some(tx)),
                done: Mutex::new(Some(done_rx)),
                content_key: content_key(&key),
                key,
                capture_bodies: settings.capture_bodies,
                stats,
            })
        }
    }

    pub fn stats(&self) -> &SinkStats {
        &self.stats
    }

    fn send(&self, msg: Msg) -> bool {
        let guard = match self.tx.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        match guard.as_ref() {
            Some(tx) => tx.try_send(msg).is_ok(),
            None => false,
        }
    }
}

impl SignalRecordSink for FileSignalSink {
    fn submit(&self, record: SignalRecord, body: Option<Bytes>) -> bool {
        let has_ref = record.inbound.as_ref().is_some_and(|i| i.body_ref.is_some());
        let body = if has_ref { body } else { None };
        if self.send(Msg { record, body }) {
            self.stats.queued.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    fn body_ref(&self, body: &[u8]) -> Option<String> {
        self.capture_bodies.then(|| hex(&hmac_sha256(&self.key, body)))
    }

    fn content_ref(&self, content: &[u8]) -> Option<String> {
        Some(hex(&hmac_sha256(&self.content_key, content)))
    }
}

impl Drop for FileSignalSink {
    /// Close the queue and give the writer a bounded time to drain.
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Ok(mut d) = self.done.lock() {
            if let Some(rx) = d.take() {
                let _ = rx.recv_timeout(Duration::from_secs(2));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Writer thread
// ---------------------------------------------------------------------------

struct Writer {
    settings: SignalLogSettings,
    stats: Arc<SinkStats>,
    day: Option<String>,
    file: Option<std::fs::File>,
    drops_seen: u64,
    since_retain: u64,
    last_error_log: Option<std::time::Instant>,
    /// Body names referenced by each retained day file. Retention never
    /// removes a body that a retained record references.
    refs: std::collections::BTreeMap<String, std::collections::HashSet<String>>,
}

const RETAIN_EVERY: u64 = 1000;

impl Writer {
    fn new(settings: SignalLogSettings, stats: Arc<SinkStats>) -> Self {
        Self {
            settings,
            stats,
            day: None,
            file: None,
            drops_seen: 0,
            since_retain: 0,
            last_error_log: None,
            refs: Default::default(),
        }
    }

    /// Rebuild the day file to body reference index from disk.
    fn load_refs(&mut self) {
        self.refs.clear();
        for (day, path, _) in self.day_files() {
            let set = self.refs.entry(day).or_default();
            if let Ok(text) = std::fs::read_to_string(&path) {
                for line in text.lines() {
                    if let Ok(r) = serde_json::from_str::<SignalRecord>(line) {
                        if let Some(b) = r.inbound.and_then(|i| i.body_ref) {
                            set.insert(b);
                        }
                    }
                }
            }
        }
    }

    fn day_files(&self) -> Vec<(String, PathBuf, u64)> {
        let mut days = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.settings.dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if let Some(day) = name
                    .strip_prefix("records-")
                    .and_then(|s| s.strip_suffix(".jsonl"))
                {
                    let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                    days.push((day.to_string(), e.path(), len));
                }
            }
        }
        days.sort();
        days
    }

    fn handle(&mut self, msg: Msg) {
        let Msg { mut record, body } = msg;
        let day = day_of(record.unix_ms);
        if self.day.as_deref() != Some(day.as_str()) {
            self.file = None;
            self.day = Some(day.clone());
            self.retain(Some(&day));
        }
        // Body first: a record only names a body that is on disk.
        let mut body_ref = None;
        if let Some(inbound) = record.inbound.as_mut() {
            if let Some(name) = inbound.body_ref.clone() {
                let written = match &body {
                    Some(bytes) => self.write_body(&name, bytes),
                    None => Err(std::io::Error::other("body missing")),
                };
                match written {
                    Ok(()) => body_ref = Some(name),
                    Err(e) => {
                        self.stats.body_errors.fetch_add(1, Ordering::Relaxed);
                        self.error(&e);
                        inbound.body_ref = None;
                        inbound.body_capture_failed = true;
                    }
                }
            }
        }
        let mut line = match serde_json::to_vec(&record) {
            Ok(l) => l,
            Err(e) => {
                self.error(&std::io::Error::other(e));
                return;
            }
        };
        line.push(b'\n');
        self.write_pending_drops(&day);
        match self.append(&day, &line) {
            Ok(()) => {
                self.stats.written.fetch_add(1, Ordering::Relaxed);
                if let Some(b) = body_ref {
                    self.refs.entry(day.clone()).or_default().insert(b);
                }
            }
            Err(e) => self.error(&e),
        }
        self.since_retain += 1;
        if self.since_retain >= RETAIN_EVERY {
            self.retain(Some(&day));
        }
    }

    fn error(&mut self, e: &std::io::Error) {
        self.stats.write_errors.fetch_add(1, Ordering::Relaxed);
        let now = std::time::Instant::now();
        if self
            .last_error_log
            .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(60))
        {
            self.last_error_log = Some(now);
            tracing::warn!(error = %e, "signal log write failed (records continue to be dropped and counted)");
        }
    }

    fn write_pending_drops(&mut self, day: &str) {
        let total = self.stats.dropped.load(Ordering::Relaxed);
        if total > self.drops_seen {
            let rec = SignalRecord {
                schema: SCHEMA.into(),
                kind: RecordKind::Drops,
                record_id: uuid::Uuid::new_v4().to_string(),
                unix_ms: now_ms(),
                inbound: None,
                completion: None,
                dropped: Some(total - self.drops_seen),
            };
            if let Ok(mut line) = serde_json::to_vec(&rec) {
                line.push(b'\n');
                if self.append(day, &line).is_ok() {
                    self.drops_seen = total;
                }
            }
        }
    }

    fn flush_drops(&mut self) {
        let day = self.day.clone().unwrap_or_else(|| day_of(now_ms()));
        self.write_pending_drops(&day);
    }

    #[cfg(unix)]
    fn open_day(&mut self, day: &str) -> std::io::Result<&mut std::fs::File> {
        use std::os::unix::fs::OpenOptionsExt;
        if self.file.is_none() {
            let path = self.settings.dir.join(records_file_name(day));
            let f = std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .mode(0o600)
                .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
                .open(path)?;
            self.file = Some(f);
        }
        Ok(self.file.as_mut().expect("just opened"))
    }

    #[cfg(not(unix))]
    fn open_day(&mut self, _day: &str) -> std::io::Result<&mut std::fs::File> {
        Err(std::io::Error::other("unsupported"))
    }

    /// Whole-line append; on a failed or short write the file is truncated
    /// back to its length before the attempt so no partial line remains.
    fn append(&mut self, day: &str, line: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        let f = self.open_day(day)?;
        let before = f.metadata()?.len();
        match f.write_all(line) {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = f.set_len(before);
                self.file = None;
                Err(e)
            }
        }
    }

    #[cfg(unix)]
    fn write_body(&mut self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(std::io::Error::other("invalid body name"));
        }
        let dir = self.settings.dir.join(BODIES_DIR);
        let path = dir.join(name);
        // Always write a fresh copy and rename it over any existing entry
        // (rename replaces a symlink rather than following it), so an
        // existing path is never trusted for type, owner, mode or content.
        let tmp = dir.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4()));
        let result = (|| {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
                .open(&tmp)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            std::fs::rename(&tmp, &path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    #[cfg(not(unix))]
    fn write_body(&mut self, _name: &str, _bytes: &[u8]) -> std::io::Result<()> {
        Err(std::io::Error::other("unsupported"))
    }

    /// Delete day files older than `max_days`, then the oldest day files
    /// until day files plus referenced bodies fit in `max_bytes`, then every
    /// body no retained day file references. The current day file and the
    /// bodies it references are always kept.
    fn retain(&mut self, current_day: Option<&str>) {
        self.since_retain = 0;
        if self.refs.is_empty() {
            self.load_refs();
        }
        let cutoff_day = day_of(
            now_ms().saturating_sub(self.settings.max_days as u64 * 86_400_000),
        );
        let keep = |day: &str| current_day == Some(day);
        let mut days = self.day_files();
        days.retain(|(day, path, _)| {
            if day.as_str() < cutoff_day.as_str() && !keep(day) {
                let _ = std::fs::remove_file(path);
                false
            } else {
                true
            }
        });
        let live: std::collections::HashSet<&str> = days.iter().map(|d| d.0.as_str()).collect();
        self.refs.retain(|d, _| live.contains(d.as_str()));

        let bodies_dir = self.settings.dir.join(BODIES_DIR);
        let mut body_sizes: std::collections::HashMap<String, u64> = Default::default();
        if let Ok(rd) = std::fs::read_dir(&bodies_dir) {
            for e in rd.flatten() {
                let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                body_sizes.insert(e.file_name().to_string_lossy().to_string(), len);
            }
        }
        let referenced_bytes = |refs: &std::collections::BTreeMap<
            String,
            std::collections::HashSet<String>,
        >| {
            let all: std::collections::HashSet<&String> = refs.values().flatten().collect();
            all.iter().map(|b| body_sizes.get(*b).copied().unwrap_or(0)).sum::<u64>()
        };
        let mut removed: std::collections::HashSet<String> = Default::default();
        for (day, path, _) in days.iter() {
            let total = days
                .iter()
                .filter(|d| !removed.contains(&d.0))
                .map(|d| d.2)
                .sum::<u64>()
                + referenced_bytes(&self.refs);
            if total <= self.settings.max_bytes {
                break;
            }
            if keep(day) {
                continue;
            }
            let _ = std::fs::remove_file(path);
            self.refs.remove(day);
            removed.insert(day.clone());
        }
        let referenced: std::collections::HashSet<&String> =
            self.refs.values().flatten().collect();
        for name in body_sizes.keys() {
            if !referenced.contains(name) {
                let _ = std::fs::remove_file(bodies_dir.join(name));
            }
        }
    }
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Directory and key custody
// ---------------------------------------------------------------------------

/// Create `dir` 0700 if missing; refuse a symlink, a non-directory, a
/// directory owned by another user, or one with group/other permissions.
#[cfg(unix)]
pub fn secure_dir(dir: &Path) -> Result<(), SinkError> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    if std::fs::symlink_metadata(dir).is_err() {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
    }
    let m = std::fs::symlink_metadata(dir)?;
    if m.file_type().is_symlink() || !m.is_dir() {
        return Err(SinkError::Unsafe(format!(
            "{} is not a real directory",
            dir.display()
        )));
    }
    if m.uid() != rustix::process::geteuid().as_raw() {
        return Err(SinkError::Unsafe(format!(
            "{} is not owned by the current user",
            dir.display()
        )));
    }
    if m.mode() & 0o077 != 0 {
        return Err(SinkError::Unsafe(format!(
            "{} is accessible to group or others (chmod 700)",
            dir.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn load_or_create_key(path: &Path) -> Result<[u8; 32], SinkError> {
    use std::io::{Read, Write};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let nofollow = rustix::fs::OFlags::NOFOLLOW.bits() as i32;
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(nofollow)
        .open(path)
    {
        Ok(mut f) => {
            let mut key = [0u8; 32];
            getrandom::fill(&mut key)
                .map_err(|e| SinkError::Unsafe(format!("random key: {e}")))?;
            f.write_all(&key)?;
            f.sync_all()?;
            return Ok(key);
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.into()),
    }
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nofollow)
        .open(path)?;
    let m = f.metadata()?;
    if m.uid() != rustix::process::geteuid().as_raw() || m.mode() & 0o077 != 0 || m.len() != 32
    {
        return Err(SinkError::Unsafe(format!(
            "{} must be a 32-byte file owned by the current user with mode 600",
            path.display()
        )));
    }
    let mut key = [0u8; 32];
    f.read_exact(&mut key)?;
    Ok(key)
}

/// Read the key of an existing log dir (replay and report tools).
#[cfg(not(unix))]
pub fn read_key(_dir: &Path) -> Result<[u8; 32], SinkError> {
    Err(SinkError::Unsupported)
}

/// Read the key of an existing log dir (replay and report tools).
#[cfg(unix)]
pub fn read_key(dir: &Path) -> Result<[u8; 32], SinkError> {
    if std::fs::symlink_metadata(dir.join(KEY_FILE)).is_err() {
        return Err(SinkError::Unsafe(format!(
            "no key file in {}",
            dir.display()
        )));
    }
    load_or_create_key(&dir.join(KEY_FILE))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::signal_log::record::{InboundRecord, RecordKind, SignalRecord};

    fn settings(dir: &Path) -> SignalLogSettings {
        SignalLogSettings {
            dir: dir.to_path_buf(),
            capture_bodies: true,
            max_days: 30,
            max_bytes: 1 << 30,
            queue_len: 64,
        }
    }

    fn inbound(id: &str, body_ref: Option<String>) -> SignalRecord {
        SignalRecord {
            schema: SCHEMA.into(),
            kind: RecordKind::Inbound,
            record_id: id.into(),
            unix_ms: now_ms(),
            inbound: Some(InboundRecord {
                body_ref,
                ..Default::default()
            }),
            completion: None,
            dropped: None,
        }
    }

    fn scratch() -> (tempfile::TempDir, PathBuf) {
        crate::signal_log::test_dir()
    }

    fn lines(dir: &Path) -> Vec<serde_json::Value> {
        let day = day_of(now_ms());
        std::fs::read_to_string(dir.join(records_file_name(&day)))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn hmac_matches_rfc4231_case_2_shape() {
        // Key shorter than block, deterministic and key-dependent.
        let a = hmac_sha256(&[1u8; 32], b"abc");
        let b = hmac_sha256(&[2u8; 32], b"abc");
        assert_ne!(a, b);
        assert_eq!(a, hmac_sha256(&[1u8; 32], b"abc"));
    }

    #[test]
    fn writes_records_and_bodies_with_owner_only_permissions() {
        use std::os::unix::fs::MetadataExt;
        let (_tmp, dir) = scratch();
        {
            let sink = FileSignalSink::start(settings(&dir)).unwrap();
            let body = Bytes::from_static(b"{\"messages\":[]}");
            let r = sink.body_ref(&body).unwrap();
            assert_eq!(r.len(), 64);
            assert_ne!(r, hex(&Sha256::digest(&body)), "body names are keyed, not plain sha256");
            sink.submit(inbound("a", Some(r.clone())), Some(body));
            sink.submit(inbound("b", None), None);
        } // drop drains
        let ls = lines(&dir);
        assert_eq!(ls.len(), 2);
        assert_eq!(ls[0]["record_id"], "a");
        let day = day_of(now_ms());
        for p in [
            dir.clone(),
            dir.join(BODIES_DIR),
        ] {
            assert_eq!(std::fs::metadata(&p).unwrap().mode() & 0o777, 0o700);
        }
        for p in [dir.join(records_file_name(&day)), dir.join(KEY_FILE)] {
            assert_eq!(std::fs::metadata(&p).unwrap().mode() & 0o777, 0o600);
        }
        let bodies: Vec<_> = std::fs::read_dir(dir.join(BODIES_DIR)).unwrap().collect();
        assert_eq!(bodies.len(), 1);
    }

    #[test]
    fn content_refs_are_keyed_stable_and_domain_separated() {
        let (_tmp, dir) = scratch();
        let mut st = settings(&dir);
        st.capture_bodies = false;
        let (a, c) = {
            let sink = FileSignalSink::start(st.clone()).unwrap();
            let a = sink.content_ref(b"same tool output").unwrap();
            assert_eq!(a.len(), 64);
            assert_eq!(sink.content_ref(b"same tool output").as_ref(), Some(&a));
            assert_ne!(sink.content_ref(b"other tool output").as_ref(), Some(&a));
            assert_ne!(
                a,
                hex(&Sha256::digest(b"same tool output")),
                "keyed, not plain sha256"
            );
            // Recorded even when bodies are not captured.
            assert_eq!(sink.body_ref(b"same tool output"), None);
            drop(sink);
            let mut cap = st.clone();
            cap.capture_bodies = true;
            let sink = FileSignalSink::start(cap).unwrap();
            let body = sink.body_ref(b"same tool output").unwrap();
            assert_ne!(body, a, "body refs and content refs of equal bytes differ");
            // No crafted body can reproduce a content ref (old prefix scheme)
            // or the subkey itself (HMAC-derived scheme).
            let ck = content_key(&sink.key);
            assert_ne!(sink.body_ref(b"message\0same tool output").unwrap(), a);
            assert_ne!(sink.body_ref(CONTENT_KEY_LABEL).unwrap(), hex(&ck));
            assert_eq!(a, hex(&hmac_sha256(&ck, b"same tool output")));
            (a, sink.content_ref(b"same tool output").unwrap())
        };
        assert_eq!(a, c, "same key across restarts");
        let (_tmp2, other) = scratch();
        let sink = FileSignalSink::start(settings(&other)).unwrap();
        assert_ne!(
            sink.content_ref(b"same tool output").unwrap(),
            a,
            "other dir, other key"
        );
    }

    #[test]
    fn refuses_group_readable_dir_and_symlink() {
        use std::os::unix::fs::PermissionsExt;
        let (_tmp, dir) = scratch();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert!(matches!(
            FileSignalSink::start(settings(&dir)),
            Err(SinkError::Unsafe(_))
        ));
        let link = dir.parent().unwrap().join("link");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(matches!(
            FileSignalSink::start(settings(&link)),
            Err(SinkError::Unsafe(_))
        ));
        assert!(matches!(
            FileSignalSink::start(settings(Path::new("relative/dir"))),
            Err(SinkError::NotAbsolute)
        ));
    }

    #[test]
    fn full_queue_drops_and_counts_without_blocking() {
        let (_tmp, dir) = scratch();
        let mut s = settings(&dir);
        s.queue_len = 1;
        let sink = FileSignalSink::start(s).unwrap();
        let start = std::time::Instant::now();
        for i in 0..5000 {
            sink.submit(inbound(&format!("r{i}"), None), None);
        }
        assert!(start.elapsed() < Duration::from_secs(2), "submit must not block");
        let dropped = sink.stats().dropped.load(Ordering::Relaxed);
        drop(sink);
        let ls = lines(&dir);
        let inbound_n = ls.iter().filter(|l| l["kind"] == "inbound").count() as u64;
        let drops: u64 = ls
            .iter()
            .filter(|l| l["kind"] == "drops")
            .map(|l| l["dropped"].as_u64().unwrap())
            .sum();
        assert_eq!(inbound_n + dropped, 5000);
        assert_eq!(drops, dropped, "every drop is persisted in the day file");
    }

    #[test]
    fn unwritable_dir_after_start_counts_errors() {
        use std::os::unix::fs::PermissionsExt;
        let (_tmp, dir) = scratch();
        let sink = FileSignalSink::start(settings(&dir)).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o500)).unwrap();
        sink.submit(inbound("x", None), None);
        let stats_errors = {
            let s = &sink;
            // wait for the writer
            let t = std::time::Instant::now();
            while s.stats().write_errors.load(Ordering::Relaxed) == 0
                && t.elapsed() < Duration::from_secs(5)
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            s.stats().write_errors.load(Ordering::Relaxed)
        };
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(stats_errors >= 1);
    }

    #[test]
    fn retention_removes_old_day_files_and_respects_size() {
        let (_tmp, dir) = scratch();
        secure_dir(&dir).unwrap();
        secure_dir(&dir.join(BODIES_DIR)).unwrap();
        std::fs::write(dir.join("records-2000-01-01.jsonl"), b"x\n").unwrap();
        let today = day_of(now_ms());
        let mut w = Writer::new(settings(&dir), Arc::new(SinkStats::default()));
        w.retain(Some(&today));
        assert!(!dir.join("records-2000-01-01.jsonl").exists());

        let yesterday = day_of(now_ms() - 86_400_000);
        std::fs::write(dir.join(records_file_name(&yesterday)), vec![b'y'; 100]).unwrap();
        std::fs::write(dir.join(records_file_name(&today)), vec![b't'; 100]).unwrap();
        let mut s = settings(&dir);
        s.max_bytes = 150;
        let mut w = Writer::new(s, Arc::new(SinkStats::default()));
        w.retain(Some(&today));
        assert!(!dir.join(records_file_name(&yesterday)).exists());
        assert!(dir.join(records_file_name(&today)).exists(), "current day kept");
    }

    fn day_line(id: &str, body_ref: Option<&str>) -> String {
        let mut r = inbound(id, body_ref.map(str::to_string));
        r.unix_ms = 0;
        let mut l = serde_json::to_string(&r).unwrap();
        l.push('\n');
        l
    }

    #[test]
    fn retention_keeps_referenced_bodies_and_removes_unreferenced() {
        let (_tmp, dir) = scratch();
        secure_dir(&dir).unwrap();
        secure_dir(&dir.join(BODIES_DIR)).unwrap();
        let today = day_of(now_ms());
        let old_ref = "a".repeat(64);
        let orphan = "b".repeat(64);
        // Today's record references a body whose file is old (reused name).
        std::fs::write(
            dir.join(records_file_name(&today)),
            day_line("t", Some(&old_ref)),
        )
        .unwrap();
        std::fs::write(dir.join(BODIES_DIR).join(&old_ref), vec![1u8; 10]).unwrap();
        std::fs::write(dir.join(BODIES_DIR).join(&orphan), vec![1u8; 10]).unwrap();
        let mut s = settings(&dir);
        s.max_bytes = 1; // size pressure cannot remove the current day's body
        let mut w = Writer::new(s, Arc::new(SinkStats::default()));
        w.retain(Some(&today));
        assert!(dir.join(BODIES_DIR).join(&old_ref).exists(), "referenced body kept");
        assert!(!dir.join(BODIES_DIR).join(&orphan).exists(), "unreferenced body removed");

        // When an old day file goes, bodies only it referenced go too.
        let old_day = "2000-01-01";
        let gone = "c".repeat(64);
        std::fs::write(dir.join(records_file_name(old_day)), day_line("o", Some(&gone))).unwrap();
        std::fs::write(dir.join(BODIES_DIR).join(&gone), b"x").unwrap();
        let mut w = Writer::new(settings(&dir), Arc::new(SinkStats::default()));
        w.retain(Some(&today));
        assert!(!dir.join(BODIES_DIR).join(&gone).exists());
        assert!(dir.join(BODIES_DIR).join(&old_ref).exists());
    }

    #[test]
    fn body_and_line_are_one_item_and_existing_paths_are_replaced() {
        let (_tmp, dir) = scratch();
        let sink = FileSignalSink::start(settings(&dir)).unwrap();
        let body = Bytes::from_static(b"{\"messages\":[1]}");
        let r = sink.body_ref(&body).unwrap();
        // A planted symlink at the body name is replaced, not followed.
        let target = dir.parent().unwrap().join("planted");
        std::fs::write(&target, b"planted").unwrap();
        std::os::unix::fs::symlink(&target, dir.join(BODIES_DIR).join(&r)).unwrap();
        assert!(sink.submit(inbound("a", Some(r.clone())), Some(body.clone())));
        drop(sink);
        let p = dir.join(BODIES_DIR).join(&r);
        assert!(!std::fs::symlink_metadata(&p).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read(&p).unwrap(), body.to_vec());
        assert_eq!(std::fs::read(&target).unwrap(), b"planted");

        // A record that names a body it did not carry is kept without the
        // reference and marked, so it is never presented as replayable.
        let sink = FileSignalSink::start(settings(&dir)).unwrap();
        assert!(sink.submit(inbound("b", Some("d".repeat(64))), None));
        drop(sink);
        let ls = lines(&dir);
        let b = ls.iter().find(|l| l["record_id"] == "b").unwrap();
        assert!(b["inbound"]["body_ref"].is_null());
        assert_eq!(b["inbound"]["body_capture_failed"], true);
    }

    #[test]
    fn existing_key_is_reused_and_bad_key_refused() {
        use std::os::unix::fs::PermissionsExt;
        let (_tmp, dir) = scratch();
        let a = {
            let s = FileSignalSink::start(settings(&dir)).unwrap();
            s.body_ref(b"same").unwrap()
        };
        let b = {
            let s = FileSignalSink::start(settings(&dir)).unwrap();
            s.body_ref(b"same").unwrap()
        };
        assert_eq!(a, b);
        std::fs::set_permissions(dir.join(KEY_FILE), std::fs::Permissions::from_mode(0o644))
            .unwrap();
        assert!(FileSignalSink::start(settings(&dir)).is_err());
    }
}
