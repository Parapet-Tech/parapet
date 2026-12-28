// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! `parapet-replay`: inspect and replay a `signal_log` directory.
//!
//! - `report --dir D` prints counts, would-block decisions, queue drops and
//!   inbound records without a completion record, as JSON. With
//!   `--l1-threshold T` (repeatable) it adds, per T, the pre-gate L1 and
//!   detector would-block counts recomputed from recorded signals.
//! - `sample --dir D --group would-block|unflagged [--n N] [--seed S]` prints
//!   record ids from one group (groups are kept separate; a forwarded turn
//!   is an observed outcome, not a benign label).
//! - `replay --dir D --record-id ID --config C` reruns the captured request
//!   through the inbound pipeline with a stub upstream and diffs the
//!   recorded inbound decision. Exit 0 when reproduced, 1 on mismatch,
//!   2 on error, 3 when not comparable (a masked body, different build or
//!   unbound model files). Output policy and upstream status are not replayed.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use parapet::signal_log::replay::{self, SampleGroup};

#[derive(Parser)]
#[command(name = "parapet-replay", about = "Inspect and replay a Parapet signal log")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Group {
    WouldBlock,
    Unflagged,
}

#[derive(Subcommand)]
enum Cmd {
    /// Summarize a signal log directory.
    Report {
        #[arg(long)]
        dir: PathBuf,
        /// Also report what each given L1 threshold would have flagged,
        /// recomputed from recorded signals (repeatable).
        #[arg(long = "l1-threshold")]
        l1_threshold: Vec<f64>,
    },
    /// Sample record ids from one group.
    Sample {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, value_enum)]
        group: Group,
        #[arg(long, default_value_t = 1)]
        n: usize,
        /// Shuffle seed; defaults to the current time.
        #[arg(long)]
        seed: Option<u64>,
        /// Include records without a captured body (not replayable).
        #[arg(long)]
        any_body: bool,
    },
    /// Replay one record and diff its decision.
    Replay {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        record_id: String,
        /// The config the record was produced under (digest is checked).
        #[arg(long)]
        config: PathBuf,
    },
}

fn print_json<T: serde::Serialize>(v: &T) {
    match serde_json::to_string_pretty(v) {
        Ok(s) => println!("{s}"),
        Err(e) => eprintln!("parapet-replay: {e}"),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Report { dir, l1_threshold } => {
            match replay::report_with_thresholds(&dir, &l1_threshold) {
                Ok(r) => {
                    print_json(&r);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("parapet-replay: {e}");
                    ExitCode::from(2)
                }
            }
        }
        Cmd::Sample {
            dir,
            group,
            n,
            seed,
            any_body,
        } => {
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(1)
            });
            let group = match group {
                Group::WouldBlock => SampleGroup::WouldBlock,
                Group::Unflagged => SampleGroup::Unflagged,
            };
            match replay::sample(&dir, group, n, seed, !any_body) {
                Ok(ids) => {
                    eprintln!("seed {seed}");
                    for id in ids {
                        println!("{id}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("parapet-replay: {e}");
                    ExitCode::from(2)
                }
            }
        }
        Cmd::Replay {
            dir,
            record_id,
            config,
        } => {
            let yaml = match std::fs::read_to_string(&config) {
                Ok(y) => y,
                Err(e) => {
                    eprintln!("parapet-replay: {}: {e}", config.display());
                    return ExitCode::from(2);
                }
            };
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("parapet-replay: {e}");
                    return ExitCode::from(2);
                }
            };
            match rt.block_on(replay::replay(&dir, &record_id, &yaml)) {
                Ok(out) => {
                    print_json(&out);
                    if !out.comparable {
                        ExitCode::from(3)
                    } else if out.reproduced() {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    }
                }
                Err(e) => {
                    eprintln!("parapet-replay: {e}");
                    ExitCode::from(2)
                }
            }
        }
    }
}
