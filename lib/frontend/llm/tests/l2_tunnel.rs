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
use dynamo_llm::l2::{FrontendTunnelHandler, L2StartOptions, L2Tunnel, PoolConfig, start_tunnel};
use dynamo_pool_link::client::{ReplicaStatus, TunnelClient};
use dynamo_pool_link::refusal::RefusalScope;
use dynamo_pool_link::wire::{self, RecvBodyFrame};
use l2_frontend::{
    DEADLINE_MODEL, ECHO_MODEL, Frontend, NOT_FOUND_MODEL, OVERLOADED_MODEL, SILENT_MODEL, Seen,
    UNAVAILABLE_MODEL, frontend, within,
};
use l2_stargate::{
    TestStargate, assert_draining_refusal, assert_no_internal_headers, chat, chat_body, read_head,
    read_response, send_request, stargate_headers, streamed_content, tunnel_headers,
};
use serde_json::json;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

const CONVERSATION_KEY: &str = "ck1:0123456789abcdef";
/// Declared by the test pool, served by no engine of the test frontend.
const DECLARED_MISSING_MODEL: &str = "declared-missing-model";

fn pool() -> PoolConfig {
    PoolConfig::parse(
        &json!({"models": [{"name": ECHO_MODEL}, {"name": DECLARED_MISSING_MODEL}]}).to_string(),
    )
    .unwrap()
}

fn options(shutdown: &CancellationToken) -> L2StartOptions {
    L2StartOptions {
        drain_timeout: Duration::from_secs(5),
        ..L2StartOptions::new(shutdown.clone())
    }
}

/// Waits until the tunnel reports itself connected.
async fn wait_connected(tunnel: &L2Tunnel) {
    let mut status = tunnel.status();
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
        options(shutdown),
    )
    .unwrap();
    let connection = stargate.accept().await;
    wait_connected(&tunnel).await;
    (tunnel, connection)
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

    tunnel.stop().await;
}

// D-PXY-07, D-PXY-12 (SRD PXY-05, PXY-06): what the router receives and what Stargate gets back.
#[tokio::test]
async fn internal_headers_are_stripped_and_priority_is_mapped() {
    let frontend = frontend();
    let stargate = TestStargate::start();
    let shutdown = CancellationToken::new();
    let (tunnel, connection) = connect(&frontend, &stargate, &shutdown).await;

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

// D-PXY-06 (SRD PXY-09, MDL-08): on the frontend's shutdown the tunnel refuses new requests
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
    let mut status = tunnel.status();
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

// D-PXY-06 (SRD PXY-09, MDL-08): once the frontend itself drains (its HTTP listener got the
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
        L2StartOptions {
            initial_sync: Some(initial_sync),
            ..options(&shutdown)
        },
    )
    .unwrap();

    // Held: no connection, the tunnel still idle.
    let early = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(early.is_err(), "the tunnel dialed before the first sync");
    assert_eq!(*tunnel.status().borrow(), ReplicaStatus::Idle);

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
