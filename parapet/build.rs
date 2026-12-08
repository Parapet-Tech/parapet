// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Build identity for signal records: a fail-closed SHA-256 digest of every
//! compiled crate input (`build.rs`, `Cargo.toml`, `Cargo.lock`, `src`,
//! `demo`, `../schema/examples`) and behavior-relevant compilation identity
//! (package version, target, host, profile, opt-level, debuginfo, enabled
//! Cargo features, `CARGO_CFG_*`, `CARGO_ENCODED_RUSTFLAGS`, and `rustc` /
//! `cargo` `-vV` versions). The git commit is recorded when available, for
//! human inspection only.

#[path = "src/signal_log/build_identity.rs"]
mod build_identity;

fn main() {
    let root = std::path::PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
    );
    for var in build_identity::WATCHED_ENV_VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let env = build_identity::BuildEnv::from_cargo_env()
        .unwrap_or_else(|e| panic!("failed to collect build identity environment: {e}"));
    let (digest, watch_paths) =
        build_identity::compute_digest(&root, build_identity::INPUTS, &env)
            .unwrap_or_else(|e| panic!("failed to compute build identity digest: {e}"));
    for path in watch_paths {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rustc-env=PARAPET_BUILD_DIGEST={digest}");
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=PARAPET_GIT_COMMIT={commit}");
}
