// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

//! Crate build identity computation shared between `build.rs` and tests.
//!
//! Computes a fail-closed SHA-256 digest over:
//! - every compiled crate input (`build.rs`, `Cargo.toml`, `Cargo.lock`,
//!   `src`, `demo`, `../schema/examples`), and
//! - behavior-relevant compilation identity (package version, target, host,
//!   profile, opt-level, debuginfo, enabled `CARGO_FEATURE_*` flags,
//!   `CARGO_CFG_*` flags, `CARGO_ENCODED_RUSTFLAGS`, and `rustc -vV` /
//!   `cargo -vV` output).
//!
//! Any missing input, unsupported file type (including symlinks), traversal
//! error, file read error, missing Cargo environment variable, or toolchain
//! probe failure returns `Err` so `build.rs` fails closed instead of silently
//! hashing empty bytes or skipping unreadable files.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Domain separation prefix for the v1 build identity digest.
pub const DOMAIN: &[u8] = b"parapet-build-identity/v1\0";

/// Crate inputs compiled or embedded into `parapet`, relative to
/// `CARGO_MANIFEST_DIR`.
pub const INPUTS: &[&str] = &[
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
    "src",
    "demo",
    "../schema/examples",
];

/// Environment variables registered with `cargo:rerun-if-env-changed`.
pub const WATCHED_ENV_VARS: &[&str] = &[
    "CARGO_ENCODED_RUSTFLAGS",
    "RUSTFLAGS",
    "RUSTC",
    "CARGO",
    "TARGET",
    "HOST",
    "PROFILE",
    "OPT_LEVEL",
    "DEBUG",
    "CARGO_PKG_VERSION",
];

/// Behavior-relevant compilation parameters captured alongside source inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildEnv {
    pub pkg_version: String,
    pub target: String,
    pub host: String,
    pub profile: String,
    pub opt_level: String,
    pub debug: String,
    pub encoded_rustflags: String,
    pub rustc_version: String,
    pub cargo_version: String,
    pub features: Vec<(String, String)>,
    pub cfgs: Vec<(String, String)>,
}

impl BuildEnv {
    /// Collect compilation identity from the active Cargo build-script
    /// environment and live `rustc -vV` / `cargo -vV` probes.
    pub fn from_cargo_env() -> Result<Self, String> {
        let mut raw_env = Vec::new();
        for (k, v) in std::env::vars_os() {
            let ks = k.to_string_lossy();
            let relevant = matches!(
                ks.as_ref(),
                "CARGO_PKG_VERSION"
                    | "TARGET"
                    | "HOST"
                    | "PROFILE"
                    | "OPT_LEVEL"
                    | "DEBUG"
                    | "CARGO_ENCODED_RUSTFLAGS"
                    | "RUSTC"
                    | "CARGO"
            ) || ks.starts_with("CARGO_FEATURE_")
                || ks.starts_with("CARGO_CFG_");
            if !relevant {
                continue;
            }
            let key = k
                .into_string()
                .map_err(|bad| format!("non-UTF-8 environment key: {bad:?}"))?;
            let val = v
                .into_string()
                .map_err(|_| format!("non-UTF-8 environment value for {key}"))?;
            raw_env.push((key, val));
        }

        let rustc = required_var(&raw_env, "RUSTC")?;
        let cargo = required_var(&raw_env, "CARGO")?;
        let rustc_version = probe_tool_version(&rustc, &["-vV"], "rustc")?;
        let cargo_version = probe_tool_version(&cargo, &["-vV"], "cargo")?;

        Self::from_env_entries(&raw_env, rustc_version, cargo_version)
    }

    /// Build a `BuildEnv` from injected key-value pairs and tool version
    /// strings. Fails closed if any required field is missing or empty.
    pub fn from_env_entries(
        entries: &[(String, String)],
        rustc_version: String,
        cargo_version: String,
    ) -> Result<Self, String> {
        let pkg_version = required_non_empty(entries, "CARGO_PKG_VERSION")?;
        let target = required_non_empty(entries, "TARGET")?;
        let host = required_non_empty(entries, "HOST")?;
        let profile = required_non_empty(entries, "PROFILE")?;
        let opt_level = required_non_empty(entries, "OPT_LEVEL")?;
        let debug = required_non_empty(entries, "DEBUG")?;
        let encoded_rustflags = required_var(entries, "CARGO_ENCODED_RUSTFLAGS")?;

        let rustc_version = rustc_version.trim().to_string();
        if rustc_version.is_empty() {
            return Err("rustc version output is empty".into());
        }
        let cargo_version = cargo_version.trim().to_string();
        if cargo_version.is_empty() {
            return Err("cargo version output is empty".into());
        }

        let mut features: Vec<(String, String)> = entries
            .iter()
            .filter(|(k, _)| k.starts_with("CARGO_FEATURE_"))
            .cloned()
            .collect();
        features.sort();

        let mut cfgs: Vec<(String, String)> = entries
            .iter()
            .filter(|(k, _)| k.starts_with("CARGO_CFG_"))
            .cloned()
            .collect();
        cfgs.sort();

        Ok(Self {
            pkg_version,
            target,
            host,
            profile,
            opt_level,
            debug,
            encoded_rustflags,
            rustc_version,
            cargo_version,
            features,
            cfgs,
        })
    }
}

fn required_var(entries: &[(String, String)], name: &str) -> Result<String, String> {
    entries
        .iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.clone())
        .ok_or_else(|| format!("required Cargo build env var missing: {name}"))
}

fn required_non_empty(entries: &[(String, String)], name: &str) -> Result<String, String> {
    let val = required_var(entries, name)?;
    if val.trim().is_empty() {
        return Err(format!("required Cargo build env var is empty: {name}"));
    }
    Ok(val)
}

fn probe_tool_version(bin: &str, args: &[&str], label: &str) -> Result<String, String> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run {label} ({bin}): {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{label} ({bin}) exited with status {}",
            out.status
        ));
    }
    let text = String::from_utf8(out.stdout)
        .map_err(|e| format!("{label} version output is not UTF-8: {e}"))?;
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        return Err(format!("{label} version output is empty"));
    }
    Ok(trimmed)
}

/// Compute the `sha256:<hex>` build identity digest and the sorted list of
/// manifest-relative paths to register with `cargo:rerun-if-changed`.
pub fn compute_digest(
    root: &Path,
    inputs: &[&str],
    env: &BuildEnv,
) -> Result<(String, Vec<String>), String> {
    let mut watch_paths = Vec::new();
    let mut files = Vec::new();
    for input in inputs {
        let rel = normalize_rel(input);
        let fs_path = root.join(input);
        collect_one(&rel, &fs_path, &mut watch_paths, &mut files)?;
    }
    watch_paths.sort();
    watch_paths.dedup();
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut h = Sha256::new();
    h.update(DOMAIN);

    update_kv(&mut h, "pkg_version", &env.pkg_version);
    update_kv(&mut h, "target", &env.target);
    update_kv(&mut h, "host", &env.host);
    update_kv(&mut h, "profile", &env.profile);
    update_kv(&mut h, "opt_level", &env.opt_level);
    update_kv(&mut h, "debug", &env.debug);
    update_kv(&mut h, "encoded_rustflags", &env.encoded_rustflags);
    update_kv(&mut h, "rustc_version", &env.rustc_version);
    update_kv(&mut h, "cargo_version", &env.cargo_version);
    update_kv_list(&mut h, "features", &env.features);
    update_kv_list(&mut h, "cfgs", &env.cfgs);

    update_str(&mut h, "files");
    h.update((files.len() as u64).to_le_bytes());
    for (rel, fs_path) in &files {
        let bytes = std::fs::read(fs_path)
            .map_err(|e| format!("failed to read build input {rel} ({}): {e}", fs_path.display()))?;
        update_str(&mut h, rel);
        update_bytes(&mut h, &bytes);
    }

    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok((format!("sha256:{hex}"), watch_paths))
}

fn normalize_rel(s: &str) -> String {
    s.replace('\\', "/")
}

fn collect_one(
    rel: &str,
    fs_path: &Path,
    watch_paths: &mut Vec<String>,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(fs_path)
        .map_err(|e| format!("failed to stat build input {rel} ({}): {e}", fs_path.display()))?;
    let ft = meta.file_type();
    if ft.is_symlink() {
        return Err(format!(
            "symlink is not permitted in build inputs: {rel} ({})",
            fs_path.display()
        ));
    }
    if ft.is_dir() {
        watch_paths.push(rel.to_string());
        let rd = std::fs::read_dir(fs_path)
            .map_err(|e| format!("failed to read build input dir {rel} ({}): {e}", fs_path.display()))?;
        let mut children: Vec<(String, PathBuf)> = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| {
                format!(
                    "failed to iterate build input dir {rel} ({}): {e}",
                    fs_path.display()
                )
            })?;
            let name = entry.file_name().into_string().map_err(|bad| {
                format!("non-UTF-8 file name under build input dir {rel}: {bad:?}")
            })?;
            children.push((format!("{rel}/{name}"), entry.path()));
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));
        for (child_rel, child_path) in children {
            collect_one(&child_rel, &child_path, watch_paths, files)?;
        }
        Ok(())
    } else if ft.is_file() {
        watch_paths.push(rel.to_string());
        files.push((rel.to_string(), fs_path.to_path_buf()));
        Ok(())
    } else {
        Err(format!(
            "unsupported file type in build inputs: {rel} ({})",
            fs_path.display()
        ))
    }
}

fn update_bytes(h: &mut Sha256, b: &[u8]) {
    h.update((b.len() as u64).to_le_bytes());
    h.update(b);
}

fn update_str(h: &mut Sha256, s: &str) {
    update_bytes(h, s.as_bytes());
}

fn update_kv(h: &mut Sha256, k: &str, v: &str) {
    update_str(h, k);
    update_str(h, v);
}

fn update_kv_list(h: &mut Sha256, label: &str, items: &[(String, String)]) {
    let mut sorted = items.to_vec();
    sorted.sort();
    update_str(h, label);
    h.update((sorted.len() as u64).to_le_bytes());
    for (k, v) in &sorted {
        update_kv(h, k, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_env() -> BuildEnv {
        BuildEnv {
            pkg_version: "0.3.0".into(),
            target: "aarch64-apple-darwin".into(),
            host: "aarch64-apple-darwin".into(),
            profile: "release".into(),
            opt_level: "3".into(),
            debug: "false".into(),
            encoded_rustflags: "".into(),
            rustc_version: "rustc 1.95.0 (abc 2026-04-14)".into(),
            cargo_version: "cargo 1.95.0 (def 2026-03-21)".into(),
            features: vec![("CARGO_FEATURE_DEFAULT".into(), "1".into())],
            cfgs: vec![
                ("CARGO_CFG_TARGET_ARCH".into(), "aarch64".into()),
                ("CARGO_CFG_UNIX".into(), "".into()),
            ],
        }
    }

    fn make_fixture_tree() -> (tempfile::TempDir, PathBuf) {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp");
        std::fs::create_dir_all(&base).unwrap();
        let tmp = tempfile::tempdir_in(&base).unwrap();
        let root = tmp.path().join("parapet");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("demo")).unwrap();
        std::fs::create_dir_all(tmp.path().join("schema/examples")).unwrap();
        std::fs::write(root.join("build.rs"), b"fn main() {}\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), b"[package]\nname = \"parapet\"\n").unwrap();
        std::fs::write(root.join("Cargo.lock"), b"version = 4\n").unwrap();
        std::fs::write(root.join("src/lib.rs"), b"pub fn hi() {}\n").unwrap();
        std::fs::write(root.join("demo/sample.txt"), b"demo\n").unwrap();
        std::fs::write(tmp.path().join("schema/examples/default.yaml"), b"a: 1\n").unwrap();
        (tmp, root)
    }

    #[test]
    fn digest_is_deterministic_and_order_independent_for_features_and_cfgs() {
        let (_tmp, root) = make_fixture_tree();
        let env1 = sample_env();
        let mut env2 = sample_env();
        env2.features.reverse();
        env2.cfgs.reverse();

        let (d1, watch) = compute_digest(&root, INPUTS, &env1).unwrap();
        let (d2, _) = compute_digest(&root, INPUTS, &env2).unwrap();
        assert_eq!(d1, d2);
        assert!(d1.starts_with("sha256:"));
        assert_eq!(d1.len(), 7 + 64);
        assert!(watch.iter().any(|p| p == "build.rs"));
        assert!(watch.iter().any(|p| p == "src/lib.rs"));
        assert!(watch.iter().any(|p| p == "../schema/examples/default.yaml"));
    }

    #[test]
    fn digest_changes_on_build_script_source_or_any_compilation_input() {
        let (_tmp, root) = make_fixture_tree();
        let env = sample_env();
        let (base, _) = compute_digest(&root, INPUTS, &env).unwrap();

        // Changing build.rs must change the digest.
        std::fs::write(root.join("build.rs"), b"fn main() { /* v2 */ }\n").unwrap();
        let (after_build_rs, _) = compute_digest(&root, INPUTS, &env).unwrap();
        assert_ne!(after_build_rs, base, "build.rs change must change digest");
        std::fs::write(root.join("build.rs"), b"fn main() {}\n").unwrap();

        // Changing a source file must change the digest.
        std::fs::write(root.join("src/lib.rs"), b"pub fn hi() -> u8 { 1 }\n").unwrap();
        let (after_src, _) = compute_digest(&root, INPUTS, &env).unwrap();
        assert_ne!(after_src, base, "src change must change digest");
        std::fs::write(root.join("src/lib.rs"), b"pub fn hi() {}\n").unwrap();

        // Changing any compilation parameter must change the digest.
        let mut variants: Vec<(&str, BuildEnv)> = Vec::new();
        {
            let mut e = env.clone();
            e.pkg_version = "0.3.1".into();
            variants.push(("pkg_version", e));
        }
        {
            let mut e = env.clone();
            e.target = "x86_64-unknown-linux-gnu".into();
            variants.push(("target", e));
        }
        {
            let mut e = env.clone();
            e.host = "x86_64-apple-darwin".into();
            variants.push(("host", e));
        }
        {
            let mut e = env.clone();
            e.profile = "debug".into();
            variants.push(("profile", e));
        }
        {
            let mut e = env.clone();
            e.opt_level = "0".into();
            variants.push(("opt_level", e));
        }
        {
            let mut e = env.clone();
            e.debug = "true".into();
            variants.push(("debug", e));
        }
        {
            let mut e = env.clone();
            e.encoded_rustflags = "-C\x1ftarget-cpu=native".into();
            variants.push(("encoded_rustflags", e));
        }
        {
            let mut e = env.clone();
            e.rustc_version = "rustc 1.96.0 (xyz 2026-05-01)".into();
            variants.push(("rustc_version", e));
        }
        {
            let mut e = env.clone();
            e.cargo_version = "cargo 1.96.0 (xyz 2026-05-01)".into();
            variants.push(("cargo_version", e));
        }
        {
            let mut e = env.clone();
            e.features.push(("CARGO_FEATURE_L2A".into(), "1".into()));
            variants.push(("features", e));
        }
        {
            let mut e = env.clone();
            e.cfgs
                .push(("CARGO_CFG_TARGET_FEATURE".into(), "neon".into()));
            variants.push(("cfgs", e));
        }

        for (label, mutated) in variants {
            let (d, _) = compute_digest(&root, INPUTS, &mutated).unwrap();
            assert_ne!(d, base, "mutating {label} must change digest");
        }
    }

    #[test]
    fn fails_closed_on_missing_input_and_missing_env() {
        let (_tmp, root) = make_fixture_tree();
        let env = sample_env();
        std::fs::remove_file(root.join("build.rs")).unwrap();
        let err = compute_digest(&root, INPUTS, &env).unwrap_err();
        assert!(err.contains("build.rs"), "{err}");

        let incomplete: Vec<(String, String)> = vec![("TARGET".into(), "x".into())];
        assert!(BuildEnv::from_env_entries(&incomplete, "rustc 1".into(), "cargo 1".into()).is_err());

        let complete: Vec<(String, String)> = vec![
            ("CARGO_PKG_VERSION".into(), "0.3.0".into()),
            ("TARGET".into(), "aarch64-apple-darwin".into()),
            ("HOST".into(), "aarch64-apple-darwin".into()),
            ("PROFILE".into(), "release".into()),
            ("OPT_LEVEL".into(), "3".into()),
            ("DEBUG".into(), "false".into()),
            ("CARGO_ENCODED_RUSTFLAGS".into(), "".into()),
        ];
        assert!(BuildEnv::from_env_entries(&complete, "   ".into(), "cargo 1".into()).is_err());
        assert!(BuildEnv::from_env_entries(&complete, "rustc 1".into(), "".into()).is_err());
        assert!(BuildEnv::from_env_entries(&complete, "rustc 1".into(), "cargo 1".into()).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn fails_closed_on_symlink_and_unreadable_file_or_dir() {
        use std::os::unix::fs::PermissionsExt;

        let (_tmp, root) = make_fixture_tree();
        let env = sample_env();

        // Symlink inside input directory must fail closed.
        let link = root.join("src/link.rs");
        std::os::unix::fs::symlink(root.join("src/lib.rs"), &link).unwrap();
        let err = compute_digest(&root, INPUTS, &env).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        std::fs::remove_file(&link).unwrap();

        // Unreadable file must fail closed (never hashed as empty bytes).
        let secret = root.join("src/lib.rs");
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o000)).unwrap();
        let file_res = compute_digest(&root, INPUTS, &env);
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(file_res.is_err(), "unreadable file must fail closed");

        // Unreadable directory must fail closed (never skipped).
        let sub = root.join("src/locked");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("a.rs"), b"pub fn a() {}\n").unwrap();
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).unwrap();
        let dir_res = compute_digest(&root, INPUTS, &env);
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(dir_res.is_err(), "unreadable directory must fail closed");
    }

    #[test]
    fn compiled_build_digest_has_sha256_shape() {
        let d = crate::signal_log::builder::BUILD_DIGEST;
        assert!(d.starts_with("sha256:"), "{d}");
        assert_eq!(d.len(), 7 + 64, "{d}");
        assert!(d[7..].bytes().all(|b| b.is_ascii_hexdigit()), "{d}");
    }
}
