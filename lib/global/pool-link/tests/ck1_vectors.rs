// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden vectors for the `ck1` conversation key (SDD 3.4, D-SG-11, D-SG-31; SRD SEL-06, SEL-15,
//! SVC-04) and the turn flag (D-SG-12).
//!
//! `tests/vectors/ck1.json` is part of the spec: any router that computes conversation keys
//! (Stargate in CI, the gateway, Dynamo's global frontend) must reproduce every `expected` value.
//! Each keyed vector also carries `layout`, the byte string the spec hashes, built independently
//! of this implementation, so the test checks the reference implementation against the written
//! byte layout and not only against its own past output.

use std::collections::HashMap;

use dynamo_pool_link::conversation_key::{ConversationKey, Endpoint, scan};
use serde::Deserialize;
use xxhash_rust::xxh3::xxh3_64;

#[derive(Deserialize)]
struct VectorFile {
    spec: String,
    vectors: Vec<Vector>,
}

#[derive(Deserialize)]
struct Vector {
    name: String,
    endpoint: String,
    caller_account: String,
    model: String,
    body: String,
    layout: Option<String>,
    expected: Option<String>,
    no_key: Option<String>,
    turn: String,
}

fn vectors() -> Vec<Vector> {
    let file: VectorFile = serde_json::from_str(include_str!("vectors/ck1.json"))
        .expect("tests/vectors/ck1.json must parse");
    assert_eq!(file.spec, "ck1");
    file.vectors
}

fn endpoint(name: &str) -> Endpoint {
    match name {
        "chat_completions" => Endpoint::ChatCompletions,
        "responses" => Endpoint::Responses,
        "completions" => Endpoint::Completions,
        other => panic!("unknown endpoint {other:?} in ck1.json"),
    }
}

// D-SG-31 (SRD SEL-06, SVC-04): every golden vector, keyed or not, matches the reference
// implementation and the written byte layout.
#[test]
fn every_ck1_vector_matches() {
    let vectors = vectors();
    assert!(vectors.len() >= 20, "the vector set must cover the spec");
    let mut names = HashMap::new();
    for vector in &vectors {
        assert!(
            names.insert(vector.name.as_str(), ()).is_none(),
            "duplicate vector {}",
            vector.name
        );
        let scanned = scan(
            endpoint(&vector.endpoint),
            vector.body.as_bytes(),
            &vector.caller_account,
            &vector.model,
        );
        assert_eq!(scanned.turn.as_str(), vector.turn, "{}: turn", vector.name);
        let result = scanned.key;
        match (&vector.expected, &vector.no_key, &vector.layout) {
            (Some(expected), None, Some(layout)) => {
                let key = result.unwrap_or_else(|reason| {
                    panic!(
                        "{}: expected {expected}, got no key ({reason})",
                        vector.name
                    )
                });
                assert_eq!(
                    key,
                    ConversationKey::ck1(xxh3_64(layout.as_bytes())),
                    "{}: key differs from XXH3-64 of the spec layout",
                    vector.name
                );
                assert_eq!(&key.to_string(), expected, "{}", vector.name);
                assert_eq!(
                    expected.parse::<ConversationKey>(),
                    Ok(key),
                    "{}",
                    vector.name
                );
            }
            (None, Some(no_key), None) => {
                let reason = result.expect_err(&vector.name);
                assert_eq!(reason.as_str(), no_key, "{}", vector.name);
            }
            _ => panic!(
                "{}: a vector has either expected and layout, or no_key (computed: {:?})",
                vector.name,
                result.map(|key| key.to_string())
            ),
        }
    }
}

// D-SG-11 (SRD SEL-15, UC-1): the properties the vectors are chosen to show.
// D-SG-12 (SRD SEL-15): a continuing turn keeps its first turn's key.
#[test]
fn vectors_show_stable_keys_across_turns_tools_and_apis() {
    let vectors = vectors();
    let key = |name: &str| {
        vectors
            .iter()
            .find(|vector| vector.name == name)
            .unwrap_or_else(|| panic!("missing vector {name}"))
            .expected
            .clone()
    };
    let base = key("chat_system_user");
    assert!(base.is_some());
    for same in [
        "chat_continuing_turn",
        "chat_escaped_strings",
        "chat_single_text_part_equals_string",
        "chat_long_tool_list_with_tools",
        "chat_long_tool_list_without_tools",
        "responses_instructions_and_string_input",
    ] {
        assert_eq!(key(same), base, "{same}");
    }
    // Instructions after the input are not read, however long the input grows.
    let user_only = key("responses_string_input");
    assert!(user_only.is_some());
    for same in [
        "responses_instructions_after_input",
        "responses_instructions_after_input_beyond_window",
    ] {
        assert_eq!(key(same), user_only, "{same}");
    }
    assert_ne!(key("chat_other_account"), base);
    assert_ne!(key("chat_multipart_text"), base);
}
