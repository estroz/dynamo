// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend as an L2 pool proxy, end to end over a real QUIC tunnel (SDD 3.5).
//!
//! An in-process Stargate replica (`common/l2_stargate.rs`) accepts the tunnel that
//! `dynamo_llm::l2::start_tunnel` dials, then sends requests over it. The frontend is Dynamo's
//! own `HttpService` with in-process engines (`common/l2_frontend.rs`). No HTTP listener is
//! started: every request reaches the frontend through the tunnel handler only. The entrypoint
//! wiring (listener, drain, graceful guard) is `l2_entrypoint.rs`.
//!
//! A test relay replica (`common/l2_feed.rs`, pool-link's feed client) reads the frontend's
//! accounting feed (D-PXY-15). Since the separate relay (D-PRL-09) the frontend opens no control
//! stream: the pool's announcement and membership are the relay binary's
//! (`lib/global/l2-relay`), tested there.
//!
//! Covers D-PXY-01, D-PXY-02, D-PXY-03, D-PXY-05, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12,
//! D-PXY-14, D-PXY-15, D-SG-03, D-SG-05 and D-API-10 (the refusals cases are listed in nvcf
//! `stargate/docs/l2-verify/refusals.md`); build with `--features l2`:
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_tunnel
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_feed.rs"]
mod l2_feed;
#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;
#[allow(dead_code)]
#[path = "common/l2_stargate.rs"]
mod l2_stargate;

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use dynamo_llm::l2::{
    FrontendTunnelHandler, L2Settings, L2StartOptions, L2Tunnel, start, start_tunnel,
};
use dynamo_pool_link::client::{ReplicaStatus, TunnelClient};
use dynamo_pool_link::control::PoolDeclaration;
use dynamo_pool_link::feed::FeedState;
use dynamo_pool_link::names::BackendKind;
use dynamo_pool_link::refusal::RefusalScope;
use dynamo_pool_link::state::ModelStatus;
use dynamo_pool_link::wire::{self, RecvBodyFrame};
use l2_feed::{FeedCert, TestRelay, feed_cert, test_feed};
use l2_frontend::{
    CANNOT_CONNECT_MODEL, CONNECT_TIMEOUT_MODEL, DEADLINE_MODEL, DISCONNECTED_MODEL, ECHO_MODEL,
    Frontend, INTERNAL_MODEL, NOT_FOUND_MODEL, OVERLOADED_MODEL, SILENT_MODEL, Seen,
    UNAVAILABLE_MODEL, WORKER_UNAVAILABLE_MODEL, frontend, frontend_with_anthropic, get, within,
};
use l2_stargate::{
    REPLICA_ID, SERVER_NAME, TestStargate, assert_draining_refusal, assert_no_control_stream,
    assert_no_internal_headers, chat, chat_body, read_head, read_response, refuse_handshake,
    send_request, stargate_headers, streamed_content, tunnel_headers,
};
use serde_json::json;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

const CONVERSATION_KEY: &str = "ck1:0123456789abcdef";
/// Declared by the test pool, served by no engine of the test frontend.
const DECLARED_MISSING_MODEL: &str = "declared-missing-model";

fn pool_json() -> String {
    json!({"models": [{"name": ECHO_MODEL}, {"name": DECLARED_MISSING_MODEL}]}).to_string()
}

fn pool() -> PoolDeclaration {
    PoolDeclaration::parse(&pool_json(), BackendKind::Dynamo)
        .unwrap()
        .declaration
}

fn options(shutdown: &CancellationToken) -> L2StartOptions {
    L2StartOptions {
        drain_timeout: Duration::from_secs(5),
        ..L2StartOptions::new(shutdown.clone())
    }
}

/// Waits until the tunnel reports itself connected.
async fn wait_connected(tunnel: &L2Tunnel) {
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Connected(_))))
        .await
        .unwrap();
}

/// The frontend's tunnel to `stargate`, connected; it drains when `shutdown` is cancelled.
async fn connect(
    frontend: &Frontend,
    stargate: &TestStargate,
    shutdown: &CancellationToken,
) -> (L2Tunnel, quinn::Connection) {
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        options(shutdown),
    )
    .unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    (tunnel, connection)
}

/// Like [`connect`], with the accounting feed on a free port and a test relay reading it.
async fn connect_with_feed(
    frontend: &Frontend,
    stargate: &TestStargate,
    shutdown: &CancellationToken,
    options: L2StartOptions,
) -> (L2Tunnel, quinn::Connection, TestRelay, FeedCert) {
    let cert = feed_cert();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        L2StartOptions {
            feed: Some(test_feed(&cert)),
            ..options
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let relay = TestRelay::start(tunnel.feed_addr().unwrap(), &cert);
    relay
        .wait_for("the first whole report", |relay| !relay.whole().is_empty())
        .await;
    let _ = shutdown;
    (tunnel, connection, relay, cert)
}

/// Asserts that `frontend`'s `/metrics` has `dynamo_frontend_l2_refusals_total` at exactly
/// `count` for `reason` and `status` (one whole exposition line).
async fn assert_refusals(frontend: &Frontend, reason: &str, status: u16, count: u64) {
    let (_, metrics) = get(frontend, "/metrics").await;
    let series = format!(
        "dynamo_frontend_l2_refusals_total{{reason=\"{reason}\",status=\"{status}\"}} {count}"
    );
    assert!(
        metrics.lines().any(|line| line == series),
        "{series}: {metrics}"
    );
}

// ---------------------------------------------------------------------------------------------
// Tests

// D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD PXY-02, PXY-03, BKD-01): a streaming chat completion
// through the tunnel and the frontend's own router, frame by frame, with served-by headers.
#[tokio::test]
async fn streaming_chat_completion_round_trip() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let response = chat(&connection, "req-stream", ECHO_MODEL, &[], true).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(response.headers["content-type"], "text/event-stream");
    // D-API-09 (SRD ING-13): served-by.
    assert_eq!(response.headers["x-request-id"], "req-stream");
    assert_no_internal_headers(&response.headers);
    assert!(!response.headers.contains_key("content-length"));
    assert!(
        response.frames.len() > 1,
        "the response streams in several frames"
    );
    let text = response.text();
    assert_eq!(streamed_content(&text), "hello");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");

    // A non-streaming request is aggregated by the frontend, as for a direct client.
    let response = chat(&connection, "req-unary", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200);
    let body = response.json();
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert_eq!(body["object"], "chat.completion");

    tunnel.stop().await;
}

// D-API-10 (SRD PXY-04, BKD-08): a 404 for a model the model manager does not serve is the
// `upstream_model_unregistered` refusal with scope `evict`; the frontend's body is kept.
#[tokio::test]
async fn unregistered_model_404_is_an_evict_refusal() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let response = chat(&connection, "req-404", "no-such-model", &[], true).await;
    assert_eq!(response.status, 404);
    let headers = &response.headers;
    assert_eq!(headers["x-stargate-retryable"], "true");
    assert_eq!(
        headers["x-stargate-retry-reason"],
        "upstream_model_unregistered"
    );
    assert_eq!(headers["x-stargate-refusal-scope"], "evict");
    assert!(!headers.contains_key("x-stargate-retry-after-ms"));
    assert_eq!(headers["x-request-id"], "req-404");
    let signal = response.signal();
    assert!(signal.retryable);
    assert_eq!(
        signal.effective_scope(),
        dynamo_pool_link::refusal::RefusalScope::Evict
    );
    // The frontend's own error body, as a direct client gets it.
    assert_eq!(response.json()["code"], 404);
    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): counted by reason and status.
    assert_refusals(&frontend, "upstream_model_unregistered", 404, 1).await;

    tunnel.stop().await;
}

// D-API-10 (SRD PXY-04, BKD-08): a 404 for a registered model is the request's own answer and
// passes through unmapped, so one bad request cannot evict a model.
#[tokio::test]
async fn registered_model_404_passes_through() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let response = chat(&connection, "req-nf", NOT_FOUND_MODEL, &[], true).await;
    assert_eq!(response.status, 404, "{}", response.text());
    assert_no_internal_headers(&response.headers);
    assert!(!response.signal().retryable);
    // D-OBS-04 (SRD OBS-04): an answer, not a refusal, so not counted.
    assert_refusals(&frontend, "upstream_model_unregistered", 404, 0).await;

    tunnel.stop().await;
}

// D-API-10 (SRD ING-07, PXY-04, BKD-08), D-PXY-03 (SRD PXY-04, OVL-03): the frontend's overload
// (529), queue deadline (429) and no-worker (503) answers become transient refusals.
#[tokio::test]
async fn overload_deadline_and_unavailable_become_refusals() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    for (model, status, reason) in [
        (OVERLOADED_MODEL, 529, "upstream_overloaded"),
        (DEADLINE_MODEL, 429, "queue_deadline"),
        (UNAVAILABLE_MODEL, 503, "upstream_unavailable"),
    ] {
        for stream in [true, false] {
            let response = chat(&connection, "req-refused", model, &[], stream).await;
            assert_eq!(response.status, status, "{model}: {}", response.text());
            let headers = &response.headers;
            assert_eq!(headers["x-stargate-retryable"], "true", "{model}");
            assert_eq!(headers["x-stargate-retry-reason"], reason, "{model}");
            assert_eq!(headers["x-stargate-refusal-scope"], "transient", "{model}");
            // D-PXY-03 (SRD PXY-04): a transient refusal always says when to come back.
            assert_eq!(headers["x-stargate-retry-after-ms"], "1000", "{model}");
            assert_eq!(headers["x-request-id"], "req-refused");
            assert!(!headers.contains_key("x-stargate-error-code"), "{model}");
            assert_eq!(
                response
                    .signal()
                    .known_reason()
                    .map(|reason| reason.as_str()),
                Some(reason)
            );
            // The frontend's own error body.
            assert_eq!(response.json()["code"], status, "{model}");
        }
    }

    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): every refusal is counted by reason
    // and status; Stargate's deadline (504) is told from the frontend's own queue deadline (429).
    for (reason, status, count) in [
        ("upstream_overloaded", 529, 2),
        ("queue_deadline", 429, 2),
        ("upstream_unavailable", 503, 2),
        ("queue_deadline", 504, 0),
        ("draining", 503, 0),
        ("upstream_model_unregistered", 404, 0),
    ] {
        assert_refusals(&frontend, reason, status, count).await;
    }

    tunnel.stop().await;
}

// D-PXY-07, D-PXY-12 (SRD PXY-05, PXY-06): what the router receives and what Stargate gets back.
#[tokio::test]
async fn internal_headers_are_stripped_and_priority_is_mapped() {
    let deadline = deadline_header(60_000);
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let mut headers = stargate_headers("req-headers", ECHO_MODEL);
    headers.extend(
        [
            ("x-priority", "100"),
            ("x-stargate-conversation-key", CONVERSATION_KEY),
            ("x-stargate-deadline-ms", deadline.as_str()),
            ("x-stargate-anything", "secret"),
            ("x-dynamo-request-priority", "9999"),
            ("x-dynamo-request-strict-priority", "7"),
            ("connection", "x-hop-header"),
            ("x-hop-header", "1"),
            ("x-caller-header", "kept"),
        ]
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
    );
    let recv = send_request(&connection, "/l2-test/headers", &headers, &json!({})).await;
    let response = read_response(recv).await;
    assert_eq!(response.status, 200);

    let seen: BTreeMap<String, String> = serde_json::from_slice(&response.body()).unwrap();
    assert!(
        seen.keys().all(|name| !name.starts_with("x-stargate-")),
        "{seen:?}"
    );
    assert!(!seen.contains_key("connection"));
    assert!(!seen.contains_key("x-hop-header"));
    assert_eq!(seen["x-dynamo-request-priority"], "3500");
    assert_eq!(seen["x-dynamo-request-strict-priority"], "0");
    assert_eq!(seen["x-dynamo-session-id"], CONVERSATION_KEY);
    assert_eq!(seen["x-caller-header"], "kept");
    assert_eq!(seen["x-request-id"], "req-headers");
    assert_eq!(seen["x-model"], ECHO_MODEL);

    // The relay filter drops internal and hop-by-hop response headers, so a route cannot spoof
    // refusal metadata; other headers pass.
    assert_no_internal_headers(&response.headers);
    assert!(!response.headers.contains_key("connection"));
    assert_eq!(response.headers["x-extension"], "1");

    tunnel.stop().await;
}

// D-PXY-08 (SRD PXY-14), D-SG-32 (SRD PXY-14, ING-17): the session the frontend's router uses is
// the caller's session key, else the conversation key; the priority reaches nvext.
#[tokio::test]
async fn session_affinity_follows_the_conversation_key() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    for (extra, expected) in [
        (
            &[("x-stargate-conversation-key", CONVERSATION_KEY)][..],
            Some(CONVERSATION_KEY),
        ),
        (
            &[
                ("x-stargate-conversation-key", CONVERSATION_KEY),
                ("x-dynamo-session-id", "caller-session"),
            ][..],
            Some("caller-session"),
        ),
        (
            &[
                ("x-stargate-conversation-key", CONVERSATION_KEY),
                ("x-session-id", "opencode-session"),
            ][..],
            Some("opencode-session"),
        ),
        (&[][..], None),
    ] {
        let mut extra = extra.to_vec();
        extra.push(("x-priority", "3000"));
        let response = chat(&connection, "req-session", ECHO_MODEL, &extra, true).await;
        assert_eq!(response.status, 200);
        let seen = frontend.echo.seen.lock().unwrap().pop().unwrap();
        assert_eq!(
            seen,
            Seen {
                session: expected.map(str::to_owned),
                priority: Some(600),
            }
        );
    }

    tunnel.stop().await;
}

// BKD-02 (D-PXY-02): Stargate stopping the stream mid-response cancels the request, as an HTTP
// client disconnect does.
#[tokio::test]
async fn cancellation_mid_stream_kills_the_request() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    // About 20 s of output at 10 ms per character.
    let long_prompt = "x".repeat(2000);
    let mut recv = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-cancel", ECHO_MODEL),
        &chat_body(ECHO_MODEL, &long_prompt, true),
    )
    .await;
    let (status, _) = read_head(&mut recv).await;
    assert_eq!(status, 200);
    assert!(matches!(
        within(recv.recv_body()).await.unwrap(),
        RecvBodyFrame::Body(_)
    ));
    assert!(!frontend.echo.kills.killed.load(Ordering::Acquire));
    recv.stop(0).await;
    frontend.echo.kills.wait().await;

    tunnel.stop().await;
}

// BKD-02 (D-PXY-02): cancelled before the response head (a unary request still being served),
// the router future is dropped and the request is killed.
#[tokio::test]
async fn cancellation_before_the_head_kills_the_request() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let started = frontend.silent.started.notified();
    let recv = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-cancel-early", SILENT_MODEL),
        &chat_body(SILENT_MODEL, "hello", false),
    )
    .await;
    within(started).await;
    recv.stop(0).await;
    frontend.silent.kills.wait().await;

    tunnel.stop().await;
}

// D-PXY-06 (SRD PXY-09, MDL-09): on the frontend's shutdown the tunnel refuses new requests
// with `draining` while an in-flight response finishes.
#[tokio::test]
async fn shutdown_drains_the_tunnel() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    // About 600 ms of output.
    let prompt = "y".repeat(60);
    let mut in_flight = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-in-flight", ECHO_MODEL),
        &chat_body(ECHO_MODEL, &prompt, true),
    )
    .await;
    let (status, _) = read_head(&mut in_flight).await;
    assert_eq!(status, 200);

    // SIGTERM: the runtime cancels the token the tunnel watches.
    shutdown.cancel();
    let mut status = tunnel.replica_status().unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let refused = chat(&connection, "req-new", ECHO_MODEL, &[], true).await;
    assert_draining_refusal(&refused, "req-new");

    let mut text = String::new();
    loop {
        match within(in_flight.recv_body()).await.unwrap() {
            RecvBodyFrame::Body(chunk) => text.push_str(std::str::from_utf8(&chunk).unwrap()),
            RecvBodyFrame::End => break,
            RecvBodyFrame::TrailersReady => panic!("no trailers"),
        }
    }
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
    assert_eq!(streamed_content(&text), prompt);

    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    tunnel.stop().await;
}

// D-PXY-06 (SRD PXY-09, MDL-09): once the frontend itself drains (its HTTP listener got the
// signal first), tunnel requests get the `draining` refusal instead of the readiness gate's 503.
#[tokio::test]
async fn draining_frontend_refuses_tunnel_requests() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    frontend.service.state().start_draining();
    let refused = chat(&connection, "req-draining", ECHO_MODEL, &[], true).await;
    assert_draining_refusal(&refused, "req-draining");
    assert!(frontend.echo.seen.lock().unwrap().is_empty());
    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): the handler's draining refusal is
    // counted.
    assert_refusals(&frontend, "draining", 503, 1).await;

    tunnel.stop().await;
}

// D-API-10 (SRD PXY-04, BKD-08): a model the pool declares but this replica has not registered
// (not discovered yet, or its workers failed) is a transient 503 `model_generation_unavailable`
// for this replica only (the reason Stargate retries on a sibling replica of the pool first),
// never an eviction of the model from the whole pool.
#[tokio::test]
async fn declared_model_missing_here_is_a_transient_refusal() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let response = chat(
        &connection,
        "req-declared",
        DECLARED_MISSING_MODEL,
        &[],
        true,
    )
    .await;
    assert_eq!(response.status, 503);
    let headers = &response.headers;
    assert_eq!(headers["x-stargate-retryable"], "true");
    assert_eq!(
        headers["x-stargate-retry-reason"],
        "model_generation_unavailable"
    );
    assert_eq!(headers["x-stargate-refusal-scope"], "transient");
    assert_eq!(headers["x-stargate-retry-after-ms"], "1000");
    assert_eq!(headers["x-request-id"], "req-declared");
    assert_eq!(response.signal().effective_scope(), RefusalScope::Transient);
    assert_eq!(
        response.json()["error"]["code"],
        "model_generation_unavailable"
    );
    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): counted, and not as an eviction.
    assert_refusals(&frontend, "model_generation_unavailable", 503, 1).await;
    assert_refusals(&frontend, "upstream_unavailable", 503, 0).await;
    assert_refusals(&frontend, "upstream_model_unregistered", 404, 0).await;

    tunnel.stop().await;
}

// D-PXY-03 (SRD PXY-04, OVL-03), D-API-10 (SRD PXY-04, BKD-08), D-SG-04 (SRD ING-08, SEL-08),
// refusals case 2: an engine that cannot be reached (no worker connection, a worker's connection
// lost, the addressed worker not serving the endpoint) is the frontend's 503, which the tunnel
// sends as a transient `upstream_unavailable` refusal before any byte, for streaming and
// unary requests alike, so Stargate retries it on another replica or pool.
#[tokio::test]
async fn an_unreachable_engine_is_a_transient_refusal() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    for model in [
        CANNOT_CONNECT_MODEL,
        DISCONNECTED_MODEL,
        WORKER_UNAVAILABLE_MODEL,
        UNAVAILABLE_MODEL,
    ] {
        for stream in [true, false] {
            let response = chat(&connection, "req-unreachable", model, &[], stream).await;
            assert_eq!(response.status, 503, "{model}: {}", response.text());
            let headers = &response.headers;
            assert_eq!(headers["x-stargate-retryable"], "true", "{model}");
            assert_eq!(
                headers["x-stargate-retry-reason"], "upstream_unavailable",
                "{model}"
            );
            assert_eq!(headers["x-stargate-refusal-scope"], "transient", "{model}");
            assert_eq!(headers["x-stargate-retry-after-ms"], "1000", "{model}");
            assert!(response.signal().retryable, "{model}");
        }
    }
    assert_refusals(&frontend, "upstream_unavailable", 503, 8).await;

    tunnel.stop().await;
}

// D-PXY-03 (SRD PXY-04, OVL-03), refusals case 2, gap 3: an engine whose connection attempt timed
// out is the frontend's 504, sent as a transient `upstream_unavailable` refusal (keeping the 504
// status and the frontend's body) so Stargate retries it on a sibling replica or another pool.
// The tunnel cannot tell it from a worker that accepted the request and stopped answering; both
// end before any response byte. An internal failure, the frontend's 500, stays final.
#[tokio::test]
async fn a_worker_timeout_is_a_transient_refusal_and_a_500_stays_final() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    for stream in [true, false] {
        let response = chat(
            &connection,
            "req-timeout",
            CONNECT_TIMEOUT_MODEL,
            &[],
            stream,
        )
        .await;
        assert_eq!(response.status, 504, "{}", response.text());
        let headers = &response.headers;
        assert_eq!(headers["x-stargate-retryable"], "true");
        assert_eq!(headers["x-stargate-retry-reason"], "upstream_unavailable");
        assert_eq!(headers["x-stargate-refusal-scope"], "transient");
        assert_eq!(headers["x-stargate-retry-after-ms"], "1000");
        assert!(response.signal().retryable);
        assert_eq!(response.json()["code"], 504, "the frontend's own body");
    }
    let response = chat(&connection, "req-internal", INTERNAL_MODEL, &[], true).await;
    assert_eq!(response.status, 500, "{}", response.text());
    assert!(!response.signal().retryable);
    assert!(!response.headers.contains_key("x-stargate-retry-reason"));
    assert_refusals(&frontend, "upstream_unavailable", 504, 2).await;
    assert_refusals(&frontend, "upstream_unavailable", 503, 0).await;
    // Stargate's own deadline refusal is a different series.
    assert_refusals(&frontend, "queue_deadline", 504, 0).await;

    tunnel.stop().await;
}

// D-PXY-14 (SRD PXY-16, BKD-02), D-PXY-03 (SRD PXY-04), refusals case 5: with the Anthropic
// Messages endpoint on (`DYN_ENABLE_ANTHROPIC_API`, which the Dynamo operator sets on L2
// frontends, D-DEP-10) a Messages request is served, translated by the frontend. With it off, a
// registered model's Messages request is the frontend's 404 for an unmatched route, which is
// not a refusal: GAP, characterised so the fix flips this test. Stargate does not retry it,
// although a replica of the same pool with the endpoint on could serve it; the operator's flag
// is what keeps this from happening. An unregistered model is still the evict refusal.
#[tokio::test]
async fn the_messages_format_is_served_when_enabled_and_a_404_when_not() {
    let messages = |model: &str| {
        json!({
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
        })
    };
    for enabled in [true, false] {
        let frontend = frontend_with_anthropic(enabled);
        let stargate = TestStargate::start();
        let shutdown = CancellationToken::new();
        let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

        let send = |request_id: &'static str, model: &'static str| {
            let connection = connection.clone();
            let body = messages(model);
            async move {
                let recv = send_request(
                    &connection,
                    "/v1/messages",
                    &stargate_headers(request_id, model),
                    &body,
                )
                .await;
                read_response(recv).await
            }
        };
        let served = send("req-messages", ECHO_MODEL).await;
        if enabled {
            assert_eq!(served.status, 200, "{}", served.text());
            assert_eq!(served.json()["type"], "message");
            assert!(!served.signal().retryable);
        } else {
            assert_eq!(served.status, 404, "{}", served.text());
            assert!(
                !served.signal().retryable,
                "no format_not_served refusal yet"
            );
            assert!(!served.headers.contains_key("x-stargate-retry-reason"));
        }
        // A model this frontend does not serve is refused either way (no Messages-specific
        // signal: the model manager's answer decides).
        let unknown = send("req-messages-unknown", "no-such-model").await;
        assert_eq!(unknown.status, 404, "{}", unknown.text());
        assert!(unknown.signal().retryable, "{}", unknown.text());
        tunnel.stop().await;
    }
}

// D-PXY-12 (SRD ING-11, PXY-06): the required and typed headers are checked as Pylon checks them;
// a failure is a non-retryable 400 that never reaches the router.
#[tokio::test]
async fn required_headers_are_checked() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let complete = stargate_headers("req-headers", ECHO_MODEL);
    for (missing, extra, expected) in [
        ("x-request-id", None, "missing required x-request-id header"),
        ("x-model", None, "missing required x-model header"),
        (
            "x-input-tokens",
            None,
            "missing required x-input-tokens header",
        ),
        (
            "",
            Some(("x-priority", "soon")),
            "invalid x-priority header",
        ),
        (
            "",
            Some(("x-input-tokens", "many")),
            "invalid x-input-tokens header",
        ),
    ] {
        let mut headers: Vec<_> = complete
            .iter()
            .filter(|(name, _)| name != missing)
            .filter(|(name, _)| extra.is_none_or(|(extra, _)| name != extra))
            .cloned()
            .collect();
        if let Some((name, value)) = extra {
            headers.push((name.to_owned(), value.to_owned()));
        }
        let recv = send_request(
            &connection,
            "/v1/chat/completions",
            &headers,
            &chat_body(ECHO_MODEL, "hello", true),
        )
        .await;
        let response = read_response(recv).await;
        assert_eq!(response.status, 400, "{expected}");
        assert_eq!(response.headers["x-stargate-retryable"], "false");
        assert_eq!(response.headers["x-stargate-error-code"], "invalid_request");
        assert!(!response.signal().retryable);
        let body = response.json();
        assert_eq!(body["error"]["code"], "invalid_request");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains(expected),
            "{body}"
        );
    }
    assert!(frontend.echo.seen.lock().unwrap().is_empty());

    tunnel.stop().await;
}

// D-PXY-05 (SRD PXY-08, MDL-02): the tunnel is not dialed before the first discovery sync, so no
// request reaches a replica that cannot yet tell a model it serves from one it does not.
#[tokio::test]
async fn tunnel_waits_for_the_first_discovery_sync() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (synced, initial_sync) = watch::channel(false);
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        L2StartOptions {
            initial_sync: Some(initial_sync),
            ..options(&shutdown)
        },
    )
    .unwrap();

    // Held: no connection, the tunnel still idle.
    let early = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(early.is_err(), "the tunnel dialed before the first sync");
    assert_eq!(
        *tunnel.replica_status().unwrap().borrow(),
        ReplicaStatus::Idle
    );

    synced.send_replace(true);
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let response = chat(&connection, "req-synced", ECHO_MODEL, &[], true).await;
    assert_eq!(response.status, 200);

    tunnel.stop().await;
}

// D-PXY-05 (SRD PXY-08): the hold is bounded; past it the tunnel dials anyway.
#[tokio::test]
async fn initial_sync_hold_is_bounded() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (_never_synced, initial_sync) = watch::channel(false);
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        L2StartOptions {
            initial_sync: Some(initial_sync),
            initial_sync_hold: Duration::from_millis(200),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let _connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    tunnel.stop().await;
}

// D-PXY-06 (SRD PXY-09), D-PXY-13 (SRD PXY-12): a shutdown during the hold ends the tunnel
// without dialing.
#[tokio::test]
async fn shutdown_during_the_hold_never_dials() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (_never_synced, initial_sync) = watch::channel(false);
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        L2StartOptions {
            initial_sync: Some(initial_sync),
            ..options(&shutdown)
        },
    )
    .unwrap();
    shutdown.cancel();
    within(tunnel.stop()).await;
    let late = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(late.is_err(), "the tunnel dialed after the shutdown");
}

// BKD-02: a Stargate that stops reading without stopping the stream cannot hold the request: the
// write-idle timeout resets the stream and cancels the request.
#[tokio::test]
async fn stalled_reader_hits_the_write_idle_timeout() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let handler = FrontendTunnelHandler::new(&frontend.service)
        .with_write_idle_timeout(Duration::from_millis(300));
    let client = TunnelClient::new(stargate.client_config(), handler).unwrap();
    let (replica, _status) = client.replica(stargate.target()).unwrap();
    let shutdown = CancellationToken::new();
    let task = tokio::spawn(replica.run(shutdown.clone()));
    let connection = stargate.accept().await;

    let mut recv = send_request(
        &connection,
        l2_frontend::LARGE_ROUTE,
        &stargate_headers("req-stall", ECHO_MODEL),
        &json!({}),
    )
    .await;
    let (status, _) = read_head(&mut recv).await;
    assert_eq!(status, 200);
    // Stop reading long past the write-idle timeout, then drain what was buffered.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let mut received = 0usize;
    let reset = loop {
        match within(recv.recv_body()).await {
            Ok(RecvBodyFrame::Body(chunk)) => received += chunk.len(),
            Ok(RecvBodyFrame::End) => break false,
            Ok(RecvBodyFrame::TrailersReady) => panic!("no trailers"),
            Err(_) => break true,
        }
    };
    assert!(reset, "the stalled response was not reset");
    assert!(received < l2_frontend::LARGE_BODY_BYTES);

    shutdown.cancel();
    within(task).await.unwrap();
}

// D-PXY-02 (SRD PXY-02, BKD-02): a request body Stargate uploads in several frames reaches the
// router whole.
#[tokio::test]
async fn request_body_streams_in_frames() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let body = serde_json::to_vec(&chat_body(ECHO_MODEL, "hello", true)).unwrap();
    let (send, recv) = within(connection.open_bi()).await.unwrap();
    let mut send = wire::SendStream::new(send);
    let mut head = tunnel_headers(&[("x-method", "POST"), ("x-path", "/v1/chat/completions")]);
    for (name, value) in stargate_headers("req-frames", ECHO_MODEL) {
        head.append(
            axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            axum::http::HeaderValue::from_str(&value).unwrap(),
        );
    }
    send.send_header(head).await.unwrap();
    for chunk in body.chunks(7) {
        send.send_body(Bytes::copy_from_slice(chunk)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    send.finish().unwrap();
    let response = read_response(wire::RecvStream::new(recv)).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(streamed_content(&response.text()), "hello");

    tunnel.stop().await;
}

// D-PXY-02 (SRD PXY-02, BKD-02): an upload that fails mid-body never reaches the engine.
#[tokio::test]
async fn request_body_reset_mid_upload_never_reaches_the_engine() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let body = serde_json::to_vec(&chat_body(ECHO_MODEL, "hello", true)).unwrap();
    let (send, recv) = within(connection.open_bi()).await.unwrap();
    let mut send = wire::SendStream::new(send);
    let mut head = tunnel_headers(&[("x-method", "POST"), ("x-path", "/v1/chat/completions")]);
    for (name, value) in stargate_headers("req-reset", ECHO_MODEL) {
        head.append(
            axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            axum::http::HeaderValue::from_str(&value).unwrap(),
        );
    }
    send.send_header(head).await.unwrap();
    send.send_body(Bytes::copy_from_slice(&body[..body.len() / 2]))
        .await
        .unwrap();
    // Dropping an unfinished send stream resets the upload.
    drop(send);

    let mut recv = wire::RecvStream::new(recv);
    if let Ok(headers) = within(recv.recv_header()).await {
        let status: u16 = headers["x-status"].to_str().unwrap().parse().unwrap();
        assert!(!(200..300).contains(&status), "a broken upload succeeded");
    }
    assert!(frontend.echo.seen.lock().unwrap().is_empty());

    tunnel.stop().await;
}

// ---------------------------------------------------------------------------------------------
// Requests only: readiness from the tunnels, and Stargate's deadline

// D-PRL-09 (SRD PRL-01, PSA-10), D-PXY-01 (SRD PXY-01): a version 4 pool proxy's tunnel carries
// requests only: it opens no control stream, and its requests are served.
#[tokio::test]
async fn tunnels_carry_requests_only() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;
    assert_no_control_stream(&connection, Duration::from_millis(500)).await;
    let response = chat(&connection, "req-only", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "{}", response.text());
    tunnel.stop().await;
}

// D-PXY-05 (SRD PXY-08, MDL-02): `/health` is not ready until a tunnel is first connected, then
// stays ready through a Stargate outage; the tunnels are metrics, with no relay-role series.
#[tokio::test]
async fn the_first_connected_tunnel_opens_readiness() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        options(&shutdown),
    )
    .unwrap();
    // Not accepted yet: the tunnel is still connecting.
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("l2_tunnel"), "{body}");
    assert!(!tunnel.has_connected());

    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "{body}");
    assert!(tunnel.has_connected());

    // D-DEP-12 (SRD MDL-16, OBS-11): serving connectivity as metrics; membership is the relay's.
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains("dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("dynamo_frontend_l2_tunnels{state=\"connected\"} 1"),
        "{metrics}"
    );
    for absent in [
        "dynamo_frontend_l2_discovery",
        "dynamo_frontend_l2_relay_events_total",
        "dynamo_frontend_l2_withdrawn",
        "dynamo_frontend_l2_feed",
    ] {
        assert!(!metrics.contains(absent), "{absent}: {metrics}");
    }

    // D-DSC-04 (SRD DSC-09): Stargate goes away; the frontend stays ready.
    connection.close(0u32.into(), b"outage");
    within(async {
        while tunnel.is_connected() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert_eq!(get(&frontend, "/health").await.0, 200);
    assert!(tunnel.has_connected());
    tunnel.stop().await;
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09): a Stargate replica that refuses the tunnel
// handshake counts as `not_member` with its refusal code, and the frontend stays not ready.
#[tokio::test]
async fn a_refused_handshake_is_counted_with_its_code() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        options(&shutdown),
    )
    .unwrap();
    let incoming = within(stargate.endpoint.accept()).await.unwrap();
    let connection = within(std::future::IntoFuture::into_future(incoming))
        .await
        .unwrap();
    refuse_handshake(&connection, "authentication failed").await;
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Retrying { .. })))
        .await
        .unwrap();
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains(
            "dynamo_frontend_l2_stargate_replicas{refusal=\"not_authorized\",state=\"not_member\"} 1"
        ),
        "{metrics}"
    );
    assert_eq!(get(&frontend, "/health").await.0, 503);
    drop(tunnel);
}

/// `x-stargate-deadline-ms` at `offset` from now (negative: in the past).
fn deadline_header(offset_ms: i64) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    (now + offset_ms).to_string()
}

/// Asserts that `response` is the deadline refusal, Pylon's: a retryable 504 with reason
/// `queue_deadline`, scope transient, no retry-after, and pool-link's error body.
fn assert_deadline_refusal(response: &l2_stargate::TestResponse, request_id: &str) {
    assert_eq!(response.status, 504, "{}", response.text());
    let headers = &response.headers;
    assert_eq!(headers["x-stargate-retryable"], "true");
    assert_eq!(headers["x-stargate-retry-reason"], "queue_deadline");
    assert_eq!(headers["x-stargate-refusal-scope"], "transient");
    assert_eq!(headers["x-stargate-error-code"], "queue_deadline");
    assert!(!headers.contains_key("x-stargate-retry-after-ms"));
    assert_eq!(headers["x-request-id"], request_id);
    let signal = response.signal();
    assert!(signal.retryable);
    assert_eq!(
        signal.known_reason().map(|reason| reason.as_str()),
        Some("queue_deadline")
    );
    let body = response.json();
    assert_eq!(body["error"]["code"], "queue_deadline");
    assert_eq!(body["error"]["origin"], "l2");
}

// D-SG-03 (SRD ING-09, OVL-04), D-SG-05 (SRD ING-10): Stargate's deadline ends a request that has
// no response head by then: the engine request is cancelled and Stargate gets Pylon's retryable
// 504 `queue_deadline` refusal, counted, so it can try another pool within its own deadline.
#[tokio::test]
async fn stargates_deadline_cancels_the_engine_request() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let started = std::time::Instant::now();
    let deadline = deadline_header(300);
    let response = chat(
        &connection,
        "req-deadline",
        SILENT_MODEL,
        &[("x-stargate-deadline-ms", deadline.as_str())],
        false,
    )
    .await;
    assert_deadline_refusal(&response, "req-deadline");
    assert!(
        started.elapsed() >= Duration::from_millis(250),
        "answered before the deadline: {:?}",
        started.elapsed()
    );
    frontend.silent.kills.wait().await;
    assert_refusals(&frontend, "queue_deadline", 504, 1).await;

    // A deadline far enough ahead changes nothing.
    let later = deadline_header(60_000);
    let response = chat(
        &connection,
        "req-in-time",
        ECHO_MODEL,
        &[("x-stargate-deadline-ms", later.as_str())],
        true,
    )
    .await;
    assert_eq!(response.status, 200);
    assert_eq!(streamed_content(&response.text()), "hello");
    tunnel.stop().await;
}

// D-SG-03 (SRD ING-09, OVL-04): a deadline already past on arrival is answered at once with the
// retryable `queue_deadline` refusal (a clock ahead of Stargate's must not cost the request its
// other pools), and counted; a malformed one is the caller's non-retryable 400, not counted;
// neither reaches the engine.
#[tokio::test]
async fn a_passed_or_malformed_deadline_never_reaches_the_engine() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

    let passed = deadline_header(-1_000);
    let response = chat(
        &connection,
        "req-late",
        ECHO_MODEL,
        &[("x-stargate-deadline-ms", passed.as_str())],
        true,
    )
    .await;
    assert_deadline_refusal(&response, "req-late");
    let response = chat(
        &connection,
        "req-bad",
        ECHO_MODEL,
        &[("x-stargate-deadline-ms", "soon")],
        true,
    )
    .await;
    assert_eq!(response.status, 400);
    assert_eq!(response.headers["x-stargate-retryable"], "false");
    assert_eq!(response.headers["x-stargate-error-code"], "invalid_request");
    assert!(!response.signal().retryable);
    assert!(frontend.echo.seen.lock().unwrap().is_empty());
    assert_refusals(&frontend, "queue_deadline", 504, 1).await;
    tunnel.stop().await;
}

// ---------------------------------------------------------------------------------------------
// The accounting feed to the pool relay

// D-PXY-15 (SRD PXY-07, PRL-07), D-PRL-05 (SRD PRL-07), D-PRL-01 (SRD PRL-01): the relay reads
// one share per declared model under the tunnel's replica ID: the served model active with the
// counters Stargate needs, the declared model this replica does not serve inactive; the feed is a
// metric.
#[tokio::test]
async fn the_feed_reports_every_declared_model() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, relay, _cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;

    let report = relay.reports().remove(0);
    assert!(report.incarnation.is_some());
    assert!(report.observed_at_unix_ms.is_some());
    let models = report.models.unwrap();
    let mut names: Vec<_> = models.iter().map(|state| state.model.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, [DECLARED_MISSING_MODEL, ECHO_MODEL]);
    let echo = relay.last(ECHO_MODEL).unwrap();
    assert_eq!(echo.status, Some(ModelStatus::Active));
    let stats = echo.stats.as_ref().unwrap();
    assert_eq!(stats.queue_size, Some(0));
    assert_eq!(stats.num_running_queries, Some(0));
    assert_eq!(
        relay.last_status(DECLARED_MISSING_MODEL),
        Some(ModelStatus::Inactive)
    );
    assert!(matches!(relay.states().last(), Some(FeedState::Connected)));

    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains("dynamo_frontend_l2_feed_connections 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("dynamo_frontend_l2_feed_events_total{event=\"accepted\"} 1"),
        "{metrics}"
    );
    tunnel.stop().await;
}

// D-PXY-15 (SRD PXY-07, PRL-10), D-PRL-03 (SRD PRL-03): load changes reach the relay without
// waiting for a heartbeat.
#[tokio::test]
async fn load_changes_reach_the_feed() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, relay, _cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;

    // A long streaming request keeps one request running on the echo model.
    let mut in_flight = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-load", ECHO_MODEL),
        &chat_body(ECHO_MODEL, &"w".repeat(300), true),
    )
    .await;
    let (status, _) = read_head(&mut in_flight).await;
    assert_eq!(status, 200);
    relay
        .wait_for("a running query on the echo model", |relay| {
            relay.whole().iter().flatten().any(|state| {
                state.model == ECHO_MODEL
                    && state
                        .stats
                        .as_ref()
                        .and_then(|stats| stats.num_running_queries)
                        == Some(1)
            })
        })
        .await;
    drop(in_flight);
    tunnel.stop().await;
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): only the configured relay account reads the
// feed.
#[tokio::test]
async fn another_identity_cannot_read_the_feed() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, _relay, cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;
    let stranger = TestRelay::start_with_token(tunnel.feed_addr().unwrap(), &cert, "not-a-relay");
    stranger
        .wait_for("the refusal", |relay| {
            relay
                .states()
                .iter()
                .any(|state| matches!(state, FeedState::Refused { .. }))
        })
        .await;
    assert!(stranger.reports().is_empty());
    assert!(tunnel.feed().unwrap().stats().refused >= 1);
    tunnel.stop().await;
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07): on the frontend's shutdown the feed
// reports every declared model draining while the tunnel still serves (an in-flight request
// finishes, a new one is answered); the tunnel drains after the relays had time to publish it,
// and then closes.
#[tokio::test]
async fn shutdown_reports_draining_on_the_feed_before_the_tunnel_closes() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, relay, _cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;

    // An in-flight request: about 1.5 s of output at 10 ms per character.
    let prompt = "s".repeat(150);
    let mut in_flight = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-in-flight", ECHO_MODEL),
        &chat_body(ECHO_MODEL, &prompt, true),
    )
    .await;
    let (status, _) = read_head(&mut in_flight).await;
    assert_eq!(status, 200);

    let started = std::time::Instant::now();
    shutdown.cancel();
    relay
        .wait_for("the draining report", |relay| {
            relay.whole().last().is_some_and(|models| {
                models.len() == 2
                    && models
                        .iter()
                        .all(|state| state.status == Some(ModelStatus::Draining))
            })
        })
        .await;
    assert!(
        connection.close_reason().is_none(),
        "the tunnel closed before the relays could publish the draining report"
    );
    // During the publish grace the tunnel still serves: a new request is answered (served, or
    // refused with the retryable `draining` once the drain started), never reset.
    let during_grace = chat(&connection, "req-during-grace", ECHO_MODEL, &[], true).await;
    if during_grace.status == 200 {
        assert_eq!(streamed_content(&during_grace.text()), "hello");
    } else {
        assert_draining_refusal(&during_grace, "req-during-grace");
    }
    // The in-flight request finishes whole.
    let mut text = String::new();
    loop {
        match within(in_flight.recv_body()).await.unwrap() {
            RecvBodyFrame::Body(chunk) => text.push_str(std::str::from_utf8(&chunk).unwrap()),
            RecvBodyFrame::End => break,
            RecvBodyFrame::TrailersReady => panic!("no trailers"),
        }
    }
    assert_eq!(streamed_content(&text), prompt);
    within(connection.closed()).await;
    assert!(
        started.elapsed() >= Duration::from_millis(900),
        "the tunnel drained before the relay publish grace: {:?}",
        started.elapsed()
    );
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
}

// D-PXY-15 (SRD PXY-07): a frontend started from settings without the `--l2-feed-*` settings
// has no feed and no feed series.
#[tokio::test]
async fn without_feed_settings_there_is_no_feed() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json()).unwrap();
    let ca = dir.path().join("ca.pem");
    std::fs::write(&ca, &stargate.cert_pem).unwrap();
    let config = L2Settings {
        seed: Some(stargate.addr().to_string()),
        pool_config: Some(path),
        replica_id: Some(REPLICA_ID.to_owned()),
        tls_ca_path: Some(ca),
        tls_server_name: Some(SERVER_NAME.to_owned()),
        ..L2Settings::default()
    }
    .resolve(|_| None)
    .unwrap()
    .unwrap();
    let tunnel = start(&frontend.service, config, options(&shutdown)).unwrap();
    assert!(tunnel.feed().is_none());
    let _connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(!metrics.contains("dynamo_frontend_l2_feed"), "{metrics}");
    tunnel.stop().await;
}

/// The echo model's input rates in the relay's last whole report, if it has stats.
fn input_rates(relay: &TestRelay) -> Option<(Option<f64>, Option<f64>)> {
    relay
        .last(ECHO_MODEL)
        .and_then(|state| state.stats)
        .map(|stats| (stats.last_mean_input_tps, stats.max_input_tps))
}

/// Every reported mean input rate of the echo model.
fn reported_means(relay: &TestRelay) -> Vec<Option<f64>> {
    relay
        .whole()
        .iter()
        .flatten()
        .filter(|state| state.model == ECHO_MODEL)
        .filter_map(|state| state.stats.as_ref())
        .map(|stats| stats.last_mean_input_tps)
        .collect()
}

/// One request through the frontend's metrics: its prompt of `prompt_tokens`, then its first
/// output after `prefill`, as the HTTP path reports them (the test's echo engine reports no
/// prompt size of its own).
async fn prefill(frontend: &Frontend, request_id: &str, prompt_tokens: usize, prefill: Duration) {
    let metrics = frontend.service.state().metrics_clone();
    let mut request = metrics.create_inflight_guard(
        ECHO_MODEL,
        dynamo_metrics::request::Endpoint::ChatCompletions,
        true,
        request_id,
    );
    let mut response = request.response_collector();
    tokio::time::sleep(prefill).await;
    response.observe_response(prompt_tokens, 1);
    request.mark_ok();
}

// D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07, BKD-08): the configured capacity is the reported
// maximum and the mean until a rate is measured; then the mean is Pylon's measured prefill rate
// (tokens over the time to first output) and the maximum stays the capacity.
#[tokio::test]
async fn configured_capacity_and_measured_input_rate_are_reported() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, relay, _cert) = connect_with_feed(
        &frontend,
        &stargate,
        &shutdown,
        L2StartOptions {
            input_tps_capacity: Some(8_000.0),
            ..options(&shutdown)
        },
    )
    .await;
    assert_eq!(input_rates(&relay), Some((Some(8_000.0), Some(8_000.0))));

    // 2,000 prompt tokens with a first output after 100 ms: at most 20,000 tokens per second.
    prefill(&frontend, "req-prefill", 2_000, Duration::from_millis(100)).await;
    relay
        .wait_for("the measured mean", |relay| {
            matches!(input_rates(relay), Some((Some(mean), Some(max)))
                if mean != 8_000.0 && mean > 0.0 && mean <= 20_000.0 && max == 8_000.0)
        })
        .await;
    tunnel.stop().await;
}

// D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07, SEL-04): without a configured capacity both rates
// are unknown, never 0, until a request is measured; the maximum stays unknown after it.
#[tokio::test]
async fn input_rates_are_unknown_without_capacity_until_measured() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, relay, _cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;
    assert_eq!(input_rates(&relay), Some((None, None)));

    prefill(&frontend, "req-prefill", 2_000, Duration::from_millis(100)).await;
    relay
        .wait_for(
            "the measured mean",
            |relay| matches!(input_rates(relay), Some((Some(mean), None)) if mean > 0.0),
        )
        .await;
    assert!(
        reported_means(&relay).iter().all(|mean| *mean != Some(0.0)),
        "{:?}",
        relay.whole()
    );
    tunnel.stop().await;
}

// D-PRL-08 (SRD PRL-07, BKD-08): cached prompt tokens never count as prefill, whether the engine
// reports them with the first chunk or only at the end of the response (the request is then
// held, as Pylon holds it, until the report).
#[tokio::test]
async fn cached_prompt_tokens_never_count_as_prefill() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, relay, _cert) =
        connect_with_feed(&frontend, &stargate, &shutdown, options(&shutdown)).await;
    let metrics = frontend.service.state().metrics_clone();
    let request = |id: &str| {
        metrics.clone().create_inflight_guard(
            ECHO_MODEL,
            dynamo_metrics::request::Endpoint::ChatCompletions,
            true,
            id,
        )
    };

    // Reported with the first chunk: 4,000 prompt tokens, 2,000 cached, first output after
    // 100 ms or more: at most 20,000 uncached tokens per second.
    let mut first = request("req-first-chunk");
    let mut response = first.response_collector();
    tokio::time::sleep(Duration::from_millis(100)).await;
    response.observe_cached_tokens(Some(2_000));
    response.observe_response(4_000, 1);
    first.mark_ok();
    drop((response, first));
    relay
        .wait_for("the measured mean", |relay| {
            matches!(input_rates(relay), Some((Some(_), _)))
        })
        .await;

    // Reported at the end: 40,000 prompt tokens, 38,000 cached. Until the report the request is
    // held; counted whole, it would report about 200,000 tokens per second.
    let mut late = request("req-late-report");
    let mut response = late.response_collector();
    tokio::time::sleep(Duration::from_millis(100)).await;
    response.observe_response(40_000, 1);
    tokio::time::sleep(Duration::from_millis(300)).await;
    response.observe_cached_tokens(Some(38_000));
    late.mark_ok();
    drop((response, late));
    tokio::time::sleep(Duration::from_millis(300)).await;

    let means: Vec<f64> = reported_means(&relay).into_iter().flatten().collect();
    assert!(!means.is_empty());
    assert!(
        means.iter().all(|mean| *mean > 0.0 && *mean <= 20_000.0),
        "a mean counted cached tokens: {means:?}"
    );
    tunnel.stop().await;
}

// ---------------------------------------------------------------------------------------------
// The declaration file

// D-PRL-01 (SRD PRL-01, DSC-04), D-API-10 (SRD PXY-04): a changed declaration replaces the
// declared models the feed reports and the handler refuses by; an invalid file is ignored.
// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-05 (SRD PXY-08): a deleted one closes the tunnel, leaves
// the frontend ready for direct clients, and a declaration that appears again dials again.
#[tokio::test]
async fn declaration_changes_reach_the_feed_and_deletion_closes_the_tunnel() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json()).unwrap();
    let cert = feed_cert();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            feed: Some(test_feed(&cert)),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let relay = TestRelay::start(tunnel.feed_addr().unwrap(), &cert);

    // A third model is declared: reported (inactive, not served here), and a 404 for it is now
    // this replica's transient refusal (declared here, not served), not an eviction.
    const ADDED: &str = "added-model";
    std::fs::write(
        &path,
        json!({"models": [{"name": ECHO_MODEL}, {"name": DECLARED_MISSING_MODEL}, {"name": ADDED}]})
            .to_string(),
    )
    .unwrap();
    relay
        .wait_for("the added model", |relay| {
            relay.last_status(ADDED) == Some(ModelStatus::Inactive)
        })
        .await;
    assert!(tunnel.declared_models().contains(&ADDED.to_owned()));
    let refused = chat(&connection, "req-added", ADDED, &[], true).await;
    assert_eq!(refused.status, 503);
    assert_eq!(refused.headers["x-stargate-refusal-scope"], "transient");

    // An invalid file is ignored: the last good declaration stays.
    std::fs::write(&path, "{").unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(tunnel.declared_models().contains(&ADDED.to_owned()));

    // Deleted: the tunnel drains and closes; the frontend stays ready for direct clients.
    std::fs::remove_file(&path).unwrap();
    within(connection.closed()).await;
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    assert_eq!(get(&frontend, "/health").await.0, 200);

    // Back: dialed again, and served.
    std::fs::write(&path, pool_json()).unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let response = chat(&connection, "req-back", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-05 (SRD PXY-08): a declaration file that does not exist
// at start dials nothing and leaves the frontend ready for direct clients; the first valid file
// dials.
#[tokio::test]
async fn a_missing_declaration_dials_nothing_until_a_file_appears() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        None,
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let early = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(early.is_err(), "dialed without a declaration");
    assert_eq!(get(&frontend, "/health").await.0, 200);
    assert!(tunnel.declared_models().is_empty());

    // An invalid file dials nothing either.
    std::fs::write(&path, "{").unwrap();
    let early = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(early.is_err(), "dialed with an invalid declaration");

    std::fs::write(&path, pool_json()).unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    assert_eq!(
        tunnel.declared_models(),
        [ECHO_MODEL, DECLARED_MISSING_MODEL]
    );
    let response = chat(&connection, "req-first", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200);
    tunnel.stop().await;
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-06 (SRD PXY-09): a declaration read that hangs (a FIFO
// stands in for a stuck network mount) delays neither the shutdown nor the draining report.
#[cfg(unix)]
#[tokio::test]
async fn a_hung_declaration_read_never_delays_the_shutdown() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json()).unwrap();
    let cert = feed_cert();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            feed: Some(test_feed(&cert)),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    let relay = TestRelay::start(tunnel.feed_addr().unwrap(), &cert);
    relay
        .wait_for("the first report", |relay| !relay.whole().is_empty())
        .await;

    // The next read opens a FIFO no one writes to, and blocks. The guard releases it when the
    // test ends, also on a failure, so the runtime's blocking pool can shut down.
    std::fs::remove_file(&path).unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(&path)
        .status()
        .unwrap();
    assert!(made.success());
    let _release = ReleaseFifo(path.clone());
    tokio::time::sleep(Duration::from_millis(300)).await;

    let started = std::time::Instant::now();
    shutdown.cancel();
    relay
        .wait_for("the draining report", |relay| {
            relay.last_status(ECHO_MODEL) == Some(ModelStatus::Draining)
        })
        .await;
    within(connection.closed()).await;
    tunnel.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "the shutdown took {:?}",
        started.elapsed()
    );
}

/// Opens a FIFO for writing, so a reader blocked on it gets end of file.
#[cfg(unix)]
struct ReleaseFifo(std::path::PathBuf);

#[cfg(unix)]
impl Drop for ReleaseFifo {
    fn drop(&mut self) {
        let path = self.0.clone();
        // Opening blocks until a reader is there; a detached thread never holds the test up.
        std::thread::spawn(move || drop(std::fs::OpenOptions::new().write(true).open(path)));
        std::thread::sleep(Duration::from_millis(200));
    }
}
