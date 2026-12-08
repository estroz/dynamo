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
//! Covers D-PXY-01, D-PXY-02, D-PXY-03, D-PXY-05, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12 and
//! D-API-10; build with `--features l2`:
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_tunnel
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;
#[allow(dead_code)]
#[path = "common/l2_stargate.rs"]
mod l2_stargate;

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bytes::Bytes;
use dynamo_llm::l2::{
    FrontendTunnelHandler, L2Settings, L2StartOptions, L2Tunnel, start, start_tunnel,
};
use dynamo_pool_link::client::{ReplicaStatus, TunnelClient};
use dynamo_pool_link::control::PoolDeclaration;
use dynamo_pool_link::names::BackendKind;
use dynamo_pool_link::refusal::RefusalScope;
use dynamo_pool_link::state::ModelStatus;
use dynamo_pool_link::wire::control::{ControlFrame, Drain};
use dynamo_pool_link::wire::{self, RecvBodyFrame};
use l2_frontend::{
    DEADLINE_MODEL, ECHO_MODEL, Frontend, NOT_FOUND_MODEL, OVERLOADED_MODEL, SILENT_MODEL, Seen,
    UNAVAILABLE_MODEL, frontend, get, within,
};
use l2_stargate::{
    ControlPeer, REPLICA_ID, SERVER_NAME, TestStargate, assert_draining_refusal,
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

/// Waits until a Stargate replica counts the tunnel's replica a member.
async fn wait_member(tunnel: &L2Tunnel) {
    within(async {
        while !tunnel.is_member() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
}

/// The frontend's tunnel to `stargate`, connected, with its control stream answered and the
/// replica a member; it drains when `shutdown` is cancelled.
async fn connect(
    frontend: &Frontend,
    stargate: &TestStargate,
    shutdown: &CancellationToken,
) -> (L2Tunnel, quinn::Connection, ControlPeer) {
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
    let control = ControlPeer::accept(&connection).await;
    wait_connected(&tunnel).await;
    wait_member(&tunnel).await;
    (tunnel, connection, control)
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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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

    tunnel.stop().await;
}

// D-API-10 (SRD PXY-04, BKD-08): a 404 for a registered model is the request's own answer and
// passes through unmapped, so one bad request cannot evict a model.
#[tokio::test]
async fn registered_model_404_passes_through() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

    let response = chat(&connection, "req-nf", NOT_FOUND_MODEL, &[], true).await;
    assert_eq!(response.status, 404, "{}", response.text());
    assert_no_internal_headers(&response.headers);
    assert!(!response.signal().retryable);

    tunnel.stop().await;
}

// D-API-10 (SRD ING-07, PXY-04, BKD-08), D-PXY-03 (SRD PXY-04, OVL-03): the frontend's overload
// (529), queue deadline (429) and no-worker (503) answers become transient refusals.
#[tokio::test]
async fn overload_deadline_and_unavailable_become_refusals() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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

    tunnel.stop().await;
}

// D-PXY-07, D-PXY-12 (SRD PXY-05, PXY-06): what the router receives and what Stargate gets back.
#[tokio::test]
async fn internal_headers_are_stripped_and_priority_is_mapped() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

    let mut headers = stargate_headers("req-headers", ECHO_MODEL);
    headers.extend(
        [
            ("x-priority", "100"),
            ("x-stargate-conversation-key", CONVERSATION_KEY),
            ("x-stargate-deadline-ms", "1"),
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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

    frontend.service.state().start_draining();
    let refused = chat(&connection, "req-draining", ECHO_MODEL, &[], true).await;
    assert_draining_refusal(&refused, "req-draining");
    assert!(frontend.echo.seen.lock().unwrap().is_empty());

    tunnel.stop().await;
}

// D-API-10 (SRD PXY-04, BKD-08): a model the pool declares but this replica has not registered
// (not discovered yet, or its workers failed) is a transient 503 for this replica only, never an
// eviction of the model from the whole pool.
#[tokio::test]
async fn declared_model_missing_here_is_a_transient_refusal() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    assert_eq!(headers["x-stargate-retry-reason"], "upstream_unavailable");
    assert_eq!(headers["x-stargate-refusal-scope"], "transient");
    assert_eq!(headers["x-stargate-retry-after-ms"], "1000");
    assert_eq!(headers["x-request-id"], "req-declared");
    assert_eq!(response.signal().effective_scope(), RefusalScope::Transient);
    assert_eq!(response.json()["error"]["code"], "upstream_unavailable");

    tunnel.stop().await;
}

// D-PXY-12 (SRD ING-11, PXY-06): the required and typed headers are checked as Pylon checks them;
// a failure is a non-retryable 400 that never reaches the router.
#[tokio::test]
async fn required_headers_are_checked() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let _control = ControlPeer::accept(&connection).await;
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
    let connection = stargate.accept().await;
    let _control = ControlPeer::accept(&connection).await;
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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;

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
// The relay role on the control stream

/// A GET through the frontend's router (the HTTP listener's routes, in process).
// D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08, MDL-02): the replica joins with its
// declaration and its load; `/health` is ready only once Stargate counts it a member, and the
// membership and the role's counters are metrics.
#[tokio::test]
async fn join_member_then_ready() {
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
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("l2_membership"), "{body}");

    let connection = stargate.accept().await;
    let control = ControlPeer::accept_held(&connection).await;
    wait_connected(&tunnel).await;
    // Joining: Stargate has not answered the hello yet.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!tunnel.is_member());
    assert_eq!(get(&frontend, "/health").await.0, 503);

    control.release();
    wait_member(&tunnel).await;
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "{body}");

    // The hello carries the declaration and the handshake's identity.
    let hello = control.hellos().remove(0);
    assert_eq!(hello.replica_id, l2_stargate::REPLICA_ID);
    assert_eq!(hello.backend_kind, "dynamo");
    let models: Vec<_> = hello
        .models
        .iter()
        .map(|model| model.name.as_str())
        .collect();
    assert_eq!(models, [ECHO_MODEL, DECLARED_MISSING_MODEL]);

    // D-PRL-03 (SRD PRL-03), D-PRL-05 (SRD PRL-07): the full state follows: the served model is
    // active with its counters, the declared model this replica does not serve is inactive.
    control
        .wait_for("the full state", |_| {
            control
                .updates()
                .iter()
                .any(|update| update.models.len() == 2)
        })
        .await;
    let update = control
        .updates()
        .into_iter()
        .find(|update| update.models.len() == 2)
        .unwrap();
    let echo = update
        .models
        .iter()
        .find(|m| m.model == ECHO_MODEL)
        .unwrap();
    assert_eq!(
        echo.status,
        Some(dynamo_pool_link::state::ModelStatus::Active)
    );
    let stats = echo.stats.as_ref().unwrap();
    assert_eq!(stats.queue_size, Some(0));
    assert_eq!(stats.num_running_queries, Some(0));
    let missing = update
        .models
        .iter()
        .find(|m| m.model == DECLARED_MISSING_MODEL)
        .unwrap();
    assert_eq!(
        missing.status,
        Some(dynamo_pool_link::state::ModelStatus::Inactive)
    );

    // Metrics with bounded labels; the discovery series only with a discovery seed.
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains("dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("dynamo_frontend_l2_tunnels{state=\"connected\"} 1"),
        "{metrics}"
    );
    assert!(
        !metrics.contains("dynamo_frontend_l2_discovery"),
        "{metrics}"
    );
    assert!(
        metrics.lines().any(|line| line
            .starts_with("dynamo_frontend_l2_relay_events_total{event=\"hello\"}")
            && !line.ends_with(" 0")),
        "{metrics}"
    );

    tunnel.stop().await;
}

// D-PRL-01 (SRD PRL-01): scrapes that run at once, on several threads, each report the role's
// counters exactly: no scrape adds what another already added.
#[tokio::test]
async fn concurrent_scrapes_report_the_role_counters() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, _connection, _control) = connect(&frontend, &stargate, &shutdown).await;
    let stats = tunnel.role().stats();
    assert!(stats.hellos > 0);
    let registry = frontend.service.prometheus_registry();
    // The first scrapes since the hello: every counter is behind the role's.
    let hellos: Vec<f64> = std::thread::scope(|scope| {
        let scrapes: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    registry
                        .gather()
                        .iter()
                        .find(|family| family.name() == "dynamo_frontend_l2_relay_events_total")
                        .and_then(|family| {
                            family
                                .get_metric()
                                .iter()
                                .find(|metric| metric.get_label()[0].value() == "hello")
                        })
                        .map(|metric| metric.get_counter().value())
                        .unwrap()
                })
            })
            .collect();
        scrapes
            .into_iter()
            .map(|scrape| scrape.join().unwrap())
            .collect()
    });
    let expected = tunnel.role().stats().hellos as f64;
    for scraped in hellos {
        assert!(
            scraped <= expected,
            "scraped {scraped} hellos, the role sent {expected}"
        );
    }
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains(&format!(
            "dynamo_frontend_l2_relay_events_total{{event=\"hello\"}} {expected}"
        )),
        "{metrics}"
    );
    tunnel.stop().await;
}

// D-PRL-03 (SRD PRL-03, PRL-07): load changes reach Stargate without waiting for a heartbeat.
#[tokio::test]
async fn load_changes_are_published() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, control) = connect(&frontend, &stargate, &shutdown).await;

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
    control
        .wait_for("a running query on the echo model", |_| {
            control.updates().iter().any(|update| {
                update.models.iter().any(|m| {
                    m.model == ECHO_MODEL
                        && m.stats.as_ref().and_then(|stats| stats.num_running_queries) == Some(1)
                })
            })
        })
        .await;
    drop(in_flight);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-06 (SRD PXY-09, MDL-09): on the frontend's shutdown the
// role reports every declared model draining before the tunnel closes, and never withdraws.
#[tokio::test]
async fn shutdown_reports_draining_before_closing() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, control) = connect(&frontend, &stargate, &shutdown).await;

    shutdown.cancel();
    control
        .wait_for("the draining report", |_| {
            control.updates().iter().any(|update| {
                update.models.len() == 2
                    && update
                        .models
                        .iter()
                        .all(|m| m.status == Some(dynamo_pool_link::state::ModelStatus::Draining))
            })
        })
        .await;
    within(connection.closed()).await;
    assert!(
        !control.frames().iter().any(|frame| matches!(
            frame,
            dynamo_pool_link::wire::control::ControlFrame::Withdraw(_)
        )),
        "a replica's shutdown must not withdraw the pool"
    );
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
}

/// The status `model` was last reported with on `control`, `None` before any report.
fn last_status(control: &ControlPeer, model: &str) -> Option<ModelStatus> {
    control
        .updates()
        .iter()
        .flat_map(|update| update.models.iter())
        .rfind(|state| state.model == model)
        .and_then(|state| state.status)
}

// D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-PXY-06 (SRD PXY-09, MDL-09): a pool drain from Stargate
// reaches the frontend's state reports: the served model is reported draining to that Stargate
// and the declared model it does not serve stays inactive; tunnel requests are still served
// (Stargate enforces, admission is unchanged) and `/health` stays ready; the end of the drain
// reports the model active again. The role shows the pool drain, and the metrics count it.
#[tokio::test]
async fn a_pool_drain_reaches_the_state_reports() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, control) = connect(&frontend, &stargate, &shutdown).await;
    control
        .wait_for("the opening state", |_| {
            last_status(&control, ECHO_MODEL) == Some(ModelStatus::Active)
        })
        .await;

    let deadline_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 600_000;
    control.send(ControlFrame::Drain(Drain::in_force(
        deadline_unix_ms,
        ["driver-upgrade-cluster-a"],
    )));
    control
        .wait_for("the echo model reported draining", |_| {
            last_status(&control, ECHO_MODEL) == Some(ModelStatus::Draining)
        })
        .await;
    assert_eq!(
        last_status(&control, DECLARED_MISSING_MODEL),
        Some(ModelStatus::Inactive)
    );
    let drain = tunnel.role().pool_drain().expect("the pool drains");
    assert_eq!(drain.deadline_unix_ms, Some(deadline_unix_ms));
    assert!(drain.names.contains("driver-upgrade-cluster-a"));
    assert_eq!(tunnel.role().stats().drains_received, 1);

    let response = chat(&connection, "req-drained", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "a drain refuses nothing at the proxy");
    let (status, _) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "a pool drain leaves readiness alone");
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains("dynamo_frontend_l2_relay_events_total{event=\"drain\"} 1"),
        "{metrics}"
    );

    control.send(ControlFrame::Drain(Drain::default()));
    control
        .wait_for("the echo model reported active again", |_| {
            last_status(&control, ECHO_MODEL) == Some(ModelStatus::Active)
        })
        .await;
    assert_eq!(tunnel.role().pool_drain(), None);
    tunnel.stop().await;
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-02 (SRD PRL-02, DSC-07): a changed declaration file is
// announced again and replaces the declared models; a deleted one withdraws the pool and closes the
// tunnel.
#[tokio::test]
async fn declaration_file_changes_are_announced_and_deletion_withdraws() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json()).unwrap();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;

    // A third model is declared: announced, and a 404 for it is now this replica's transient
    // refusal (declared here, not served), not an eviction.
    const ADDED: &str = "added-model";
    std::fs::write(
        &path,
        json!({"models": [{"name": ECHO_MODEL}, {"name": DECLARED_MISSING_MODEL}, {"name": ADDED}]})
            .to_string(),
    )
    .unwrap();
    control
        .wait_for("the changed declaration", |_| {
            control
                .hellos()
                .iter()
                .any(|hello| hello.models.iter().any(|model| model.name == ADDED))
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

    // Deleted: the pool is withdrawn and the tunnel closes.
    std::fs::remove_file(&path).unwrap();
    control
        .wait_for("withdraw", |frames| {
            frames.iter().any(|frame| {
                matches!(
                    frame,
                    dynamo_pool_link::wire::control::ControlFrame::Withdraw(_)
                )
            })
        })
        .await;
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    assert!(!tunnel.is_member());
    // D-PXY-05 (SRD PXY-08): after the withdraw the frontend stays ready for direct clients.
    assert_eq!(get(&frontend, "/health").await.0, 200);
}

// D-PXY-05 (SRD PXY-08, MDL-02), D-PRL-02 (SRD PRL-02): a declaration deleted before this replica
// ever joined still leaves it ready: the withdraw opens the membership gate.
#[tokio::test]
async fn a_withdraw_opens_the_readiness_gate() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json()).unwrap();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            withdraw_timeout: Duration::from_millis(200),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    // Stargate never answers: the replica never becomes a member.
    let _control = ControlPeer::accept_held(&connection).await;
    wait_connected(&tunnel).await;
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 503, "{body}");
    assert!(!tunnel.has_joined());

    std::fs::remove_file(&path).unwrap();
    let mut replica = tunnel.replica_status().unwrap();
    within(replica.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    assert!(tunnel.has_joined());
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "{body}");
}

// D-PXY-05 (SRD PXY-08, MDL-02), D-DSC-04 (SRD DSC-09, RES-03): once joined, a Stargate outage
// leaves the frontend ready; the membership metric shows the outage.
#[tokio::test]
async fn a_stargate_outage_after_joining_keeps_the_frontend_ready() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection, _control) = connect(&frontend, &stargate, &shutdown).await;
    assert!(tunnel.has_joined());
    assert_eq!(get(&frontend, "/health").await.0, 200);

    // Stargate goes away: the connection closes, and redials go unanswered.
    connection.close(0u32.into(), b"stargate outage");
    within(async {
        while tunnel.is_member() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "{body}");
    assert!(tunnel.has_joined());
    let (_, metrics) = get(&frontend, "/metrics").await;
    assert!(
        metrics.contains("dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 0"),
        "{metrics}"
    );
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
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;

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
    control
        .wait_for("the draining report", |_| {
            control.updates().iter().any(|update| {
                !update.models.is_empty()
                    && update
                        .models
                        .iter()
                        .all(|m| m.status == Some(dynamo_pool_link::state::ModelStatus::Draining))
            })
        })
        .await;
    within(connection.closed()).await;
    tunnel.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(3),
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

/// The echo model's input rates in a `stateUpdate`, if it has stats.
fn input_rates(
    update: &dynamo_pool_link::wire::control::StateUpdate,
) -> Option<(Option<f64>, Option<f64>)> {
    update
        .models
        .iter()
        .find(|model| model.model == ECHO_MODEL)
        .and_then(|model| model.stats.as_ref())
        .map(|stats| (stats.last_mean_input_tps, stats.max_input_tps))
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

// D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07, BKD-08): the configured capacity is the published
// maximum and the mean until a rate is measured; then the mean is Pylon's measured prefill rate
// (tokens over the time to first output) and the maximum stays the capacity.
#[tokio::test]
async fn configured_capacity_and_measured_input_rate_are_published() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        pool(),
        None,
        L2StartOptions {
            input_tps_capacity: Some(8_000.0),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    control
        .wait_for("the configured capacity", |_| {
            control
                .updates()
                .iter()
                .any(|update| input_rates(update) == Some((Some(8_000.0), Some(8_000.0))))
        })
        .await;

    // 2,000 prompt tokens with a first output after 100 ms: at most 20,000 tokens per second.
    prefill(&frontend, "req-prefill", 2_000, Duration::from_millis(100)).await;
    control
        .wait_for("the measured mean", |_| {
            control.updates().iter().any(|update| {
                matches!(input_rates(update), Some((Some(mean), Some(max)))
                    if mean != 8_000.0 && mean > 0.0 && mean <= 20_000.0 && max == 8_000.0)
            })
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
    let (tunnel, _connection, control) = connect(&frontend, &stargate, &shutdown).await;
    control
        .wait_for("the full state", |_| {
            control
                .updates()
                .iter()
                .any(|update| input_rates(update).is_some())
        })
        .await;
    assert!(
        control
            .updates()
            .iter()
            .filter_map(input_rates)
            .all(|rates| rates == (None, None)),
        "{:?}",
        control.updates()
    );

    prefill(&frontend, "req-prefill", 2_000, Duration::from_millis(100)).await;
    control
        .wait_for("the measured mean", |_| {
            control
                .updates()
                .iter()
                .any(|update| matches!(input_rates(update), Some((Some(mean), None)) if mean > 0.0))
        })
        .await;
    assert!(
        control
            .updates()
            .iter()
            .filter_map(input_rates)
            .all(|(mean, max)| mean != Some(0.0) && max.is_none()),
        "{:?}",
        control.updates()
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
    let (tunnel, _connection, control) = connect(&frontend, &stargate, &shutdown).await;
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
    control
        .wait_for("the measured mean", |_| {
            control
                .updates()
                .iter()
                .any(|update| matches!(input_rates(update), Some((Some(_), _))))
        })
        .await;

    // Reported at the end: 40,000 prompt tokens, 38,000 cached. Until the report the request is
    // held; counted whole, it would publish about 200,000 tokens per second.
    let mut late = request("req-late-report");
    let mut response = late.response_collector();
    tokio::time::sleep(Duration::from_millis(100)).await;
    response.observe_response(40_000, 1);
    tokio::time::sleep(Duration::from_millis(300)).await;
    response.observe_cached_tokens(Some(38_000));
    late.mark_ok();
    drop((response, late));
    tokio::time::sleep(Duration::from_millis(300)).await;

    let means: Vec<f64> = control
        .updates()
        .iter()
        .filter_map(input_rates)
        .filter_map(|(mean, _)| mean)
        .collect();
    assert!(!means.is_empty());
    assert!(
        means.iter().all(|mean| *mean > 0.0 && *mean <= 20_000.0),
        "a mean counted cached tokens: {means:?}"
    );
    tunnel.stop().await;
}

/// The declaration of a creation-time `generation` (Unix milliseconds), or of none.
fn pool_json_of(generation: Option<u64>) -> String {
    let mut pool = json!({"models": [{"name": ECHO_MODEL}]});
    if let Some(generation) = generation {
        pool["generation"] = json!(generation);
    }
    pool.to_string()
}

/// A recreated declaration's generation: the owning resource's creation time in milliseconds.
const GENERATION: u64 = 1_796_083_200_000;

/// The frontend's withdrawal metrics: the `cause` that is 1 (none while not withdrawn), and the
/// withdrawn generation.
async fn withdrawal_metrics(frontend: &Frontend) -> (Option<String>, u64) {
    let (_, metrics) = get(frontend, "/metrics").await;
    let mut cause = None;
    let mut generation = None;
    for line in metrics.lines() {
        if let Some(rest) = line.strip_prefix("dynamo_frontend_l2_withdrawn{cause=\"")
            && let Some((label, value)) = rest.split_once("\"} ")
            && value == "1"
        {
            assert!(cause.is_none(), "two causes: {metrics}");
            cause = Some(label.to_owned());
        }
        if let Some(value) = line.strip_prefix("dynamo_frontend_l2_withdrawn_generation ") {
            generation = Some(value.parse().unwrap());
        }
    }
    (cause, generation.expect("the withdrawn generation series"))
}

/// A frontend whose tunnel joined with the declaration of `generation`, then withdrew it when
/// the file was deleted; the tunnel is down.
struct Withdrawn {
    frontend: Frontend,
    stargate: TestStargate,
    tunnel: L2Tunnel,
    path: std::path::PathBuf,
    _dir: tempfile::TempDir,
    _shutdown: CancellationToken,
}

async fn withdrawn(generation: Option<u64>) -> Withdrawn {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let json = pool_json_of(generation);
    std::fs::write(&path, &json).unwrap();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        PoolDeclaration::parse(&json, BackendKind::Dynamo)
            .unwrap()
            .declaration,
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            withdraw_timeout: Duration::from_millis(500),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;
    assert_eq!(control.hellos()[0].declaration_generation, generation);

    std::fs::remove_file(&path).unwrap();
    control
        .wait_for("withdraw", |frames| {
            frames.iter().any(|frame| {
                matches!(frame, ControlFrame::Withdraw(withdraw)
                    if withdraw.declaration_generation == generation)
            })
        })
        .await;
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    assert_eq!(get(&frontend, "/health").await.0, 200);
    Withdrawn {
        frontend,
        stargate,
        tunnel,
        path,
        _dir: dir,
        _shutdown: shutdown,
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-05 (SRD PXY-08): a declaration recreated with a higher
// generation rejoins without a restart: the tunnel is dialed again and the hello carries the new
// generation. Readiness stays: the frontend kept serving direct clients through the withdrawal,
// and every replica of the pool rejoins at once.
#[tokio::test]
async fn a_higher_generation_rejoins_after_a_withdraw() {
    let env = withdrawn(Some(GENERATION)).await;
    // D-DEP-12 (SRD MDL-16, OBS-11): this replica saw the deletion.
    assert_eq!(
        withdrawal_metrics(&env.frontend).await,
        (Some("deleted".to_owned()), GENERATION)
    );

    std::fs::write(&env.path, pool_json_of(Some(GENERATION + 1))).unwrap();
    let connection = env.stargate.accept().await;
    let control = ControlPeer::accept_held(&connection).await;
    // Not a member yet (Stargate holds its answer), and still ready.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!env.tunnel.is_member());
    let (status, body) = get(&env.frontend, "/health").await;
    assert_eq!(status, 200, "the rejoin keeps the frontend ready: {body}");
    assert!(env.tunnel.has_joined());

    control.release();
    wait_member(&env.tunnel).await;
    assert_eq!(get(&env.frontend, "/health").await.0, 200);
    assert_eq!(
        control.hellos()[0].declaration_generation,
        Some(GENERATION + 1)
    );
    assert_eq!(
        env.tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Serving
    );
    let response = chat(&connection, "req-rejoined", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(withdrawal_metrics(&env.frontend).await, (None, 0));
    env.tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07): a declaration that comes back with the same, a lower or no
// generation leaves the pool withdrawn: nothing is dialed, and the frontend stays ready for
// direct clients.
#[tokio::test]
async fn a_generation_not_above_the_withdrawn_one_stays_withdrawn() {
    for (withdrawn_generation, recreated) in [
        (Some(GENERATION), Some(GENERATION)),
        (Some(GENERATION), Some(GENERATION - 1)),
        (Some(GENERATION), None),
        (None, None),
    ] {
        let env = withdrawn(withdrawn_generation).await;
        std::fs::write(&env.path, pool_json_of(recreated)).unwrap();
        let dialed =
            tokio::time::timeout(Duration::from_millis(500), env.stargate.endpoint.accept()).await;
        assert!(
            dialed.is_err(),
            "withdrawn {withdrawn_generation:?}, recreated {recreated:?}: dialed again"
        );
        assert!(
            matches!(
                env.tunnel.role().phase(),
                dynamo_pool_link::control::RolePhase::Withdrawn { .. }
            ),
            "{:?}",
            env.tunnel.role().phase()
        );
        assert_eq!(
            env.tunnel.role().withdrawn_generation(),
            withdrawn_generation
        );
        // D-PRL-02 (SRD PRL-02, DSC-07): not applied (`RelayRole::would_rejoin` is false): the
        // role keeps the withdrawn declaration, and a restart reads the file anyway.
        assert_eq!(
            env.tunnel.role().declaration().generation,
            withdrawn_generation
        );
        assert_eq!(get(&env.frontend, "/health").await.0, 200);
        env.tunnel.stop().await;
    }
}

// D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09): SIGTERM while the withdraw waits for Stargate's
// answer ends the wait at once; the shutdown is not held for the withdraw timeout.
#[tokio::test]
async fn shutdown_during_the_withdraw_handshake_is_not_held() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let json = pool_json_of(Some(GENERATION));
    std::fs::write(&path, &json).unwrap();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        PoolDeclaration::parse(&json, BackendKind::Dynamo)
            .unwrap()
            .declaration,
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            withdraw_timeout: Duration::from_secs(30),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;

    // Stargate stops answering; the declaration is deleted.
    control.delay_acks(Duration::from_secs(60));
    std::fs::remove_file(&path).unwrap();
    control
        .wait_for("withdraw", |frames| {
            frames
                .iter()
                .any(|frame| matches!(frame, ControlFrame::Withdraw(_)))
        })
        .await;
    let started = std::time::Instant::now();
    shutdown.cancel();
    tunnel.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the shutdown waited {:?} for the withdraw's answer",
        started.elapsed()
    );
}

/// The update that follows a hello: the full state, with a share of the echo model.
fn has_full_state(control: &ControlPeer) -> bool {
    control.updates().iter().any(|update| {
        update.models.len() == 1
            && update.models[0].model == ECHO_MODEL
            && update.models[0].stats.is_some()
    })
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-05 (SRD PXY-08): a Stargate replica that holds the pool's
// tombstone refuses the announcement with `pool withdrawn`: the pool is withdrawn without being
// announced again, the tunnel closes and is not redialed (no loop), and the frontend stays ready
// for direct clients. The declaration recreated at N+1 rejoins and announces in full.
#[tokio::test]
async fn a_pool_withdrawn_refusal_withdraws_until_a_higher_generation() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let json = pool_json_of(Some(GENERATION));
    std::fs::write(&path, &json).unwrap();
    let tunnel = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        PoolDeclaration::parse(&json, BackendKind::Dynamo)
            .unwrap()
            .declaration,
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            withdraw_timeout: Duration::from_millis(500),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept_held(&connection).await;
    control.refuse_hellos(Some(&format!("pool withdrawn at generation {GENERATION}")));
    control.release();

    within(connection.closed()).await;
    assert!(
        matches!(
            tunnel.role().phase(),
            dynamo_pool_link::control::RolePhase::Withdrawn {
                generation: Some(GENERATION),
                ..
            }
        ),
        "{:?}",
        tunnel.role().phase()
    );
    let mut status = tunnel.replica_status().unwrap();
    within(status.wait_for(|status| *status == ReplicaStatus::Stopped))
        .await
        .unwrap();
    // Not redialed, and announced once only; the refusing stream sends no `withdraw`.
    let dialed = tokio::time::timeout(Duration::from_millis(500), stargate.endpoint.accept()).await;
    assert!(
        dialed.is_err(),
        "the frontend dialed again after the refusal"
    );
    assert_eq!(control.hellos().len(), 1, "{:?}", control.frames());
    assert!(
        !control
            .frames()
            .iter()
            .any(|frame| matches!(frame, ControlFrame::Withdraw(_)))
    );
    assert_eq!(get(&frontend, "/health").await.0, 200);

    // Recreated at N+1: dialed again, announced at N+1 and followed by the full state.
    std::fs::write(&path, pool_json_of(Some(GENERATION + 1))).unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;
    control
        .wait_for("the full state", |_| has_full_state(&control))
        .await;
    assert_eq!(
        control.hellos()[0].declaration_generation,
        Some(GENERATION + 1)
    );
    assert_eq!(
        tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Serving
    );
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07): after withdrawing a declaration without a generation, a
// declaration still without one stays withdrawn; the first one with a generation (any is higher
// than none) rejoins and announces in full.
#[tokio::test]
async fn a_generationless_withdrawal_waits_for_a_generation() {
    let env = withdrawn(None).await;
    // D-DEP-12 (SRD MDL-16, OBS-11): withdrawn without a generation.
    assert_eq!(
        withdrawal_metrics(&env.frontend).await,
        (Some("deleted".to_owned()), 0)
    );
    std::fs::write(&env.path, pool_json_of(None)).unwrap();
    let dialed =
        tokio::time::timeout(Duration::from_millis(500), env.stargate.endpoint.accept()).await;
    assert!(dialed.is_err(), "dialed again without a generation");
    assert_eq!(env.tunnel.role().withdrawn_generation(), None);
    assert!(matches!(
        env.tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Withdrawn { .. }
    ));

    std::fs::write(&env.path, pool_json_of(Some(GENERATION))).unwrap();
    let connection = env.stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&env.tunnel).await;
    control
        .wait_for("the full state", |_| has_full_state(&control))
        .await;
    assert_eq!(control.hellos()[0].declaration_generation, Some(GENERATION));
    assert_eq!(get(&env.frontend, "/health").await.0, 200);
    env.tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): a
// declaration file that does not exist at start does not fail it: the frontend starts withdrawn,
// dials and announces nothing, and is ready for direct clients, as after a withdraw. An invalid
// file then changes nothing; the first valid one (here without a generation) is dialed, announced
// in full and joins.
#[tokio::test]
async fn a_missing_declaration_starts_withdrawn_until_a_valid_file_appears() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let ca = dir.path().join("ca.pem");
    std::fs::write(&ca, &stargate.cert_pem).unwrap();
    let config = L2Settings {
        seed: Some(stargate.addr().to_string()),
        pool_config: Some(path.clone()),
        replica_id: Some(REPLICA_ID.to_owned()),
        tls_ca_path: Some(ca),
        tls_server_name: Some(SERVER_NAME.to_owned()),
        ..L2Settings::default()
    }
    .resolve(|_| None)
    .unwrap()
    .unwrap();
    assert!(config.pool.is_none());
    let tunnel = start(
        &frontend.service,
        config,
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();

    assert_eq!(
        tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Withdrawn {
            reason: dynamo_pool_link::control::NO_DECLARATION.to_owned(),
            generation: None,
        }
    );
    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "ready for direct clients: {body}");
    assert_eq!(
        withdrawal_metrics(&frontend).await,
        (Some("undeclared".to_owned()), 0)
    );
    let dialed = tokio::time::timeout(Duration::from_millis(500), stargate.endpoint.accept()).await;
    assert!(dialed.is_err(), "dialed without a declaration");

    // An invalid file is logged; still nothing is dialed.
    std::fs::write(&path, "{").unwrap();
    let dialed = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(dialed.is_err(), "dialed with an invalid declaration");
    assert!(matches!(
        tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Withdrawn { .. }
    ));

    // The first valid declaration joins, without a generation too.
    std::fs::write(&path, pool_json()).unwrap();
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;
    let hello = control.hellos().remove(0);
    assert_eq!(hello.declaration_generation, None);
    let announced: Vec<&str> = hello
        .models
        .iter()
        .map(|model| model.name.as_str())
        .collect();
    assert_eq!(announced, [ECHO_MODEL, DECLARED_MISSING_MODEL]);
    control
        .wait_for("the full state", |_| {
            control
                .updates()
                .iter()
                .any(|update| update.models.len() == 2)
        })
        .await;
    assert_eq!(
        tunnel.role().phase(),
        dynamo_pool_link::control::RolePhase::Serving
    );
    let response = chat(&connection, "req-declared", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(get(&frontend, "/health").await.0, 200);
    assert_eq!(withdrawal_metrics(&frontend).await, (None, 0));
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07): without a declaration, the declaration file is the only way to
// join; starting with neither fails, and nothing is dialed.
#[tokio::test]
async fn neither_a_declaration_nor_its_file_fails_the_start() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let Err(error) = start_tunnel(
        &frontend.service,
        stargate.target(),
        stargate.client_config(),
        None::<PoolDeclaration>,
        None,
        options(&shutdown),
    ) else {
        panic!("started without a declaration or its file");
    };
    let error = error.to_string();
    assert!(error.contains("needs its declaration file"), "{error}");
    let dialed = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(dialed.is_err(), "dialed without a declaration");
}

/// Waits until the frontend's metrics hold `line`, and returns them.
async fn metrics_with(frontend: &Frontend, line: &str) -> String {
    within(async {
        loop {
            let (_, metrics) = get(frontend, "/metrics").await;
            if metrics.lines().any(|candidate| candidate == line) {
                return metrics;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09, PSA-10): a Stargate replica that refuses
// the tunnel handshake (`authentication failed`: it does not accept the pool token) shows in the
// membership metric as `not_member` with the refusal `not_authorized` within that attempt, before
// the next one is answered; the frontend never joined, so it stays not ready. A later accepted
// handshake replaces the refusal with membership.
#[tokio::test]
async fn a_refused_handshake_shows_as_not_authorized() {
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
    let refused = within(incoming.into_future()).await.unwrap();
    refuse_handshake(&refused, "authentication failed").await;
    let metrics = metrics_with(
        &frontend,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"not_authorized\",state=\"not_member\"} 1",
    )
    .await;
    assert!(
        metrics.contains("dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 0"),
        "{metrics}"
    );
    assert_eq!(get(&frontend, "/health").await.0, 503, "never joined");

    let connection = stargate.accept().await;
    let _control = ControlPeer::accept(&connection).await;
    wait_member(&tunnel).await;
    metrics_with(
        &frontend,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"not_authorized\",state=\"not_member\"} 0",
    )
    .await;
    metrics_with(
        &frontend,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1",
    )
    .await;
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}
