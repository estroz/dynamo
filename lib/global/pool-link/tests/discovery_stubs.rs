// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! D-DSC-06 (SRD DSC-13, SVC-04): the checked-in WatchStargates stubs are what
//! `schema/watch_stargates.proto` generates.
//!
//! `discovery` builds from stubs checked in under `src/discovery/pb/`, so no build needs protoc
//! (D-DEP-07). This test regenerates them with tonic-prost-build and compares, when protoc is
//! installed (`PROTOC`, else `protoc` on the PATH). Without protoc it fails when `CI` is set (a CI
//! job running this test must install protoc); elsewhere it passes and prints a `SKIPPED` line to
//! the terminal, outside the test harness's output capture, so the skip shows. With
//! `POOL_LINK_REGENERATE_STUBS=1` it writes the stubs instead: that is what
//! `scripts/regen-discovery-stubs.sh` runs. It needs no `discovery` feature, so it also works
//! when the checked-in stubs do not compile.
//!
//! Two files are generated:
//! - `stargate.rs`: the messages and the client, used by `discovery`;
//! - `stargate_server.rs`: the server trait, used only by the tests' in-process Stargate. It
//!   refers to the messages of `stargate.rs` instead of repeating them.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const PROTO: &str = "schema/watch_stargates.proto";

const HEADER: &str = "\
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Generated from `schema/watch_stargates.proto` by tonic-prost-build: do not edit. Regenerate with
// `scripts/regen-discovery-stubs.sh`; `tests/discovery_stubs.rs` checks that it is current.

";

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Whether this runs in CI (`CI` set to anything but empty, `0` or `false`).
fn in_ci() -> bool {
    std::env::var("CI").is_ok_and(|value| !matches!(value.as_str(), "" | "0" | "false"))
}

fn protoc() -> Option<PathBuf> {
    let protoc = std::env::var_os("PROTOC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("protoc"));
    let found = Command::new(&protoc)
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    found.then_some(protoc)
}

/// Runs tonic-prost-build into `out` and returns the generated `stargate.rs`.
fn generate(out: &Path, client: bool) -> String {
    let mut builder = tonic_prost_build::configure()
        .out_dir(out)
        .emit_rerun_if_changed(false)
        .build_transport(false)
        .build_client(client)
        .build_server(!client);
    if !client {
        // The server stub uses the client file's messages.
        builder = builder.extern_path(".stargate", "crate::discovery::pb");
    }
    let dir = crate_dir();
    builder
        .compile_protos(&[dir.join(PROTO)], &[dir.join("schema")])
        .expect("tonic-prost-build compiles the WatchStargates schema");
    std::fs::read_to_string(out.join("stargate.rs")).expect("generated stargate.rs")
}

#[test]
fn checked_in_discovery_stubs_are_current() {
    let Some(protoc) = protoc() else {
        let message = "protoc not found (set PROTOC or put protoc on the PATH): the checked-in \
                       discovery stubs were not compared with schema/watch_stargates.proto";
        assert!(!in_ci(), "{message}; CI must install protoc for this check");
        // Written to stderr directly: libtest captures `eprintln!` of a passing test.
        let _ = writeln!(
            std::io::stderr(),
            "SKIPPED checked_in_discovery_stubs_are_current: {message}"
        );
        return;
    };
    // SAFETY: no other thread of this test binary reads the environment (one test).
    unsafe { std::env::set_var("PROTOC", &protoc) };
    let regenerate = std::env::var_os("POOL_LINK_REGENERATE_STUBS").is_some();
    for (client, file) in [(true, "stargate.rs"), (false, "stargate_server.rs")] {
        let out = tempfile::tempdir().unwrap();
        let generated = format!("{HEADER}{}", generate(out.path(), client));
        let path = crate_dir().join("src/discovery/pb").join(file);
        if regenerate {
            std::fs::write(&path, &generated).unwrap();
            eprintln!("wrote {}", path.display());
            continue;
        }
        let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            checked_in == generated,
            "src/discovery/pb/{file} is not what {PROTO} generates: run \
             scripts/regen-discovery-stubs.sh"
        );
    }
}
