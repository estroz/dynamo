// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! D-PXY-13 (SRD PXY-12, PRC-03) at the crate level: the policy modules are inert.
//!
//! The Dynamo frontend also runs with no L2 at all, so linking pool-link must change nothing there
//! (SDD 3.5, D-PXY-13). The modules `names`, `headers`, `refusal`, `state` and `conversation_key`
//! are pure functions and types: none of them may spawn a task or thread, open a socket or a file,
//! start a process, sleep, or read the environment or the clock. This test enforces that on their
//! source, so a later edit that adds I/O fails CI instead of silently changing the frontend.
//! (`refusal::retry_after_millis` takes the current time as a parameter for this reason.)
//!
//! `lib.rs` is scanned too, so the crate root cannot start anything on load. The transport modules
//! (`wire`, and later `client` and `control`) are out of scope: they do I/O by design and start
//! only when the caller asks (D-PXY-13's flag gating, tested in the frontend, D-TST-02). The
//! policy modules use `wire`'s plain data types and frame codec only.
//!
//! This is a source lint, not a proof: it catches the usual forms (`tokio::spawn`, `std::fs`,
//! `.await`, `SystemTime::now`, grouped `std::{..}` imports, lazily initialized statics), after
//! removing line and block comments. The `dynamo` feature's dependency (`dynamo-metrics`) brings
//! Prometheus statics into the build; they stay inert unless the conversion is called, and the
//! conversion only reads the frame it is given.

const POLICY_MODULES: [(&str, &str); 6] = [
    ("lib", include_str!("../src/lib.rs")),
    ("names", include_str!("../src/names.rs")),
    ("headers", include_str!("../src/headers.rs")),
    ("refusal", include_str!("../src/refusal.rs")),
    ("state", include_str!("../src/state.rs")),
    (
        "conversation_key",
        include_str!("../src/conversation_key.rs"),
    ),
];

/// Tokens that would mean a task, a thread, I/O, a process, sleeping or ambient state.
const FORBIDDEN: [&str; 30] = [
    "tokio",
    "spawn",
    "std::thread",
    "std::net",
    "std::fs",
    "std::io",
    "std::process",
    "std::env",
    // A grouped import (`use std::{env, fs}`) could hide any of the above.
    "std::{",
    "env!(",
    "option_env!(",
    "File::",
    "TcpStream",
    "UdpSocket",
    "quinn",
    "reqwest",
    "hyper",
    "capnp",
    "async ",
    ".await",
    "sleep(",
    "SystemTime::now",
    "Instant::now",
    "static mut",
    "lazy_static",
    "LazyLock",
    "OnceLock",
    "OnceCell",
    "thread_local",
    "extern crate",
];

/// The only allowed matches: the micro-benchmarks in `conversation_key` time themselves, and a
/// `state` test takes a monotonic reference point.
const ALLOWED: [(&str, &str); 3] = [
    ("conversation_key", "use std::time::Instant;"),
    ("conversation_key", "let start = Instant::now();"),
    // The RateBaseline test needs a monotonic reference; RateBaseline itself takes `now`.
    ("state", "let start = Instant::now();"),
];

/// Replace every `/* ... */` block comment (nested ones included) by spaces, keeping newlines so
/// line numbers stay right. String literals are not special-cased: a `/*` inside a string would
/// blank code after it, so the policy modules must not contain one (checked below).
fn strip_block_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let (mut depth, mut i) = (0usize, 0usize);
    while i < bytes.len() {
        if bytes[i..].starts_with(b"/*") {
            depth += 1;
            out.push_str("  ");
            i += 2;
        } else if depth > 0 && bytes[i..].starts_with(b"*/") {
            depth -= 1;
            out.push_str("  ");
            i += 2;
        } else {
            let ch = source[i..]
                .chars()
                .next()
                .expect("index is on a char boundary");
            out.push(if depth > 0 && ch != '\n' { ' ' } else { ch });
            i += ch.len_utf8();
        }
    }
    out
}

#[test]
fn block_comments_are_stripped_and_rare_in_policy_modules() {
    assert_eq!(
        strip_block_comments("a /* tokio::spawn /* x */ y */ b\nc"),
        "a                              b\nc"
    );
    for (module, source) in POLICY_MODULES {
        assert!(
            !source.contains("/*"),
            "src/{module}.rs: avoid block comments"
        );
    }
}

fn is_ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether `token` occurs in `code` not glued to a longer identifier (so `.await` does not match
/// `gauges.awaiting`, and `spawn` does not match `respawned`).
fn contains_token(code: &str, token: &str) -> bool {
    let bytes = code.as_bytes();
    let (first, last) = (token.as_bytes()[0], token.as_bytes()[token.len() - 1]);
    code.match_indices(token).any(|(start, _)| {
        let end = start + token.len();
        let clean_start = !is_ident(first) || start == 0 || !is_ident(bytes[start - 1]);
        let clean_end = !is_ident(last) || end == bytes.len() || !is_ident(bytes[end]);
        clean_start && clean_end
    })
}

#[test]
fn token_matching_respects_identifier_boundaries() {
    assert!(contains_token("x.await;", ".await"));
    assert!(!contains_token("gauges.awaiting_first_token", ".await"));
    assert!(contains_token("tokio::spawn(f)", "spawn"));
    assert!(!contains_token("respawned", "spawn"));
}

// D-PXY-13 (SRD PXY-12, PRC-03): the policy modules spawn nothing and do no I/O.
#[test]
fn policy_modules_spawn_no_tasks_and_do_no_io() {
    let mut violations = Vec::new();
    for (module, source) in POLICY_MODULES {
        for (number, line) in strip_block_comments(source).lines().enumerate() {
            let code = line.trim();
            if code.starts_with("//") {
                continue;
            }
            if ALLOWED
                .iter()
                .any(|(allowed_module, allowed)| *allowed_module == module && code == *allowed)
            {
                continue;
            }
            for token in FORBIDDEN {
                if contains_token(code, token) {
                    violations.push(format!(
                        "src/{module}.rs:{}: `{token}` in `{code}`",
                        number + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "policy modules must stay pure (D-PXY-13):\n{}",
        violations.join("\n")
    );
}
