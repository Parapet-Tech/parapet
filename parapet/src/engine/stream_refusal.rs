// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Delivery of content-free stream refusals. Recording never blocks and never
//! fails: a full queue drops the record and counts it.

use crate::provider::responses_refusal::StreamRefusal;
use serde::Serialize;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Sender, SyncSender};
use std::time::{Duration, Instant};

/// Records waiting for the writer before new ones are dropped.
const QUEUE: usize = 64;

/// Receives one record per refused stream, on the request path.
pub trait RefusalSink: Send + Sync {
    /// Must return at once, whatever the state of the destination.
    fn record(&self, refusal: StreamRefusal);
}

/// Discards every record.
pub struct NoopRefusalSink;

impl RefusalSink for NoopRefusalSink {
    fn record(&self, _: StreamRefusal) {}
}

#[derive(Serialize)]
struct Line {
    schema: &'static str,
    #[serde(flatten)]
    refusal: StreamRefusal,
    /// Records dropped since the process started.
    dropped: u64,
}

enum Item {
    Record(StreamRefusal, u64),
    /// Answered once everything queued before it has been written.
    Drain(Sender<()>),
}

/// Writes one JSON line per record from its own thread.
pub struct QueuedRefusalSink {
    queue: SyncSender<Item>,
    dropped: AtomicU64,
}

impl QueuedRefusalSink {
    pub fn spawn(mut out: impl Write + Send + 'static) -> Self {
        let (queue, records) = sync_channel::<Item>(QUEUE);
        // If the thread cannot start, the receiver is gone and records drop.
        let _ = std::thread::Builder::new()
            .name("stream-refusals".into())
            .spawn(move || {
                for item in records {
                    let (refusal, dropped) = match item {
                        Item::Record(refusal, dropped) => (refusal, dropped),
                        Item::Drain(done) => {
                            let _ = done.send(());
                            continue;
                        }
                    };
                    let line = Line {
                        schema: "parapet-stream-refusal/v0",
                        refusal,
                        dropped,
                    };
                    if let Ok(mut bytes) = serde_json::to_vec(&line) {
                        bytes.push(b'\n');
                        let _ = out.write_all(&bytes);
                        let _ = out.flush();
                    }
                }
            });
        Self {
            queue,
            dropped: AtomicU64::new(0),
        }
    }

    /// Wait up to `bound` for queued records to be written. `false` means the
    /// writer is stuck or gone and was abandoned. Not for the request path.
    pub fn drain(&self, bound: Duration) -> bool {
        let deadline = Instant::now() + bound;
        let (done, wait) = channel();
        while self.queue.try_send(Item::Drain(done.clone())).is_err() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(done);
        wait.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .is_ok()
    }
}

impl RefusalSink for QueuedRefusalSink {
    fn record(&self, refusal: StreamRefusal) {
        let dropped = self.dropped.load(Ordering::Relaxed);
        if self.queue.try_send(Item::Record(refusal, dropped)).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::responses_refusal::{DecodeFault, DecodePlace, DecodeRefusal, EventKind};
    use crate::provider::responses_sse::SseCollectError;
    use std::sync::{Arc, Condvar, Mutex};

    const REFUSAL: StreamRefusal = StreamRefusal {
        reason: SseCollectError::Decode,
        decode: Some(DecodeRefusal {
            event: EventKind::Metadata,
            place: DecodePlace::Metadata,
            fault: DecodeFault::UnsupportedKey,
        }),
        frame: 9,
    };

    #[derive(Clone, Default)]
    struct Gate {
        open: Arc<(Mutex<bool>, Condvar)>,
        out: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for Gate {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let (open, wake) = &*self.open;
            let mut open = open.lock().unwrap();
            while !*open {
                open = wake.wait(open).unwrap();
            }
            self.out.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn lines(gate: &Gate, at_least: usize) -> Vec<serde_json::Value> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let text = String::from_utf8(gate.out.lock().unwrap().clone()).unwrap();
            if text.lines().count() >= at_least || Instant::now() > deadline {
                return text
                    .lines()
                    .map(|l| serde_json::from_str(l).unwrap())
                    .collect();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn release(gate: &Gate) {
        *gate.open.0.lock().unwrap() = true;
        gate.open.1.notify_all();
    }

    #[test]
    fn a_stuck_writer_never_blocks_and_drops_are_counted() {
        let gate = Gate::default();
        let sink = QueuedRefusalSink::spawn(gate.clone());
        // The writer is stuck: if record() could block, this would not return.
        for _ in 0..QUEUE * 4 {
            sink.record(REFUSAL);
        }
        release(&gate);
        let seen = lines(&gate, QUEUE);
        assert!((QUEUE..=QUEUE + 1).contains(&seen.len()), "{}", seen.len());
        sink.record(REFUSAL);
        let seen = lines(&gate, seen.len() + 1);
        assert!(seen.last().unwrap()["dropped"].as_u64().unwrap() >= (QUEUE * 3 - 1) as u64);
    }

    #[test]
    fn a_line_holds_only_the_fixed_fields() {
        let gate = Gate::default();
        release(&gate);
        QueuedRefusalSink::spawn(gate.clone()).record(REFUSAL);
        assert_eq!(
            lines(&gate, 1)[0],
            serde_json::json!({
                "schema": "parapet-stream-refusal/v0",
                "reason": "decode",
                "state": null,
                "limit": null,
                "decode": {
                    "event": "metadata",
                    "place": "metadata",
                    "fault": "unsupported_key"
                },
                "frame": 9,
                "dropped": 0
            })
        );
    }

    #[test]
    fn drain_waits_for_a_slow_writer_and_abandons_a_stuck_one() {
        let gate = Gate::default();
        let sink = QueuedRefusalSink::spawn(gate.clone());
        sink.record(REFUSAL);
        assert!(!sink.drain(Duration::from_millis(50)), "stuck writer");
        let opener = gate.clone();
        let slow = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            release(&opener);
        });
        assert!(sink.drain(Duration::from_secs(10)), "slow writer");
        assert_eq!(
            gate.out
                .lock()
                .unwrap()
                .iter()
                .filter(|b| **b == b'\n')
                .count(),
            1
        );
        slow.join().unwrap();
    }

    #[test]
    fn drain_gives_up_on_a_full_queue() {
        let sink = QueuedRefusalSink::spawn(Gate::default());
        for _ in 0..QUEUE * 2 {
            sink.record(REFUSAL);
        }
        assert!(!sink.drain(Duration::from_millis(50)));
    }

    #[test]
    fn a_failing_writer_is_ignored() {
        struct Fails;
        impl Write for Fails {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
        }
        let sink = QueuedRefusalSink::spawn(Fails);
        for _ in 0..QUEUE * 2 {
            sink.record(REFUSAL);
        }
    }
}
