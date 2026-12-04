// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend as an L2 pool proxy, end to end over a real QUIC tunnel (SDD 3.5).
//!
//! An in-process Stargate replica (a quinn server with a test certificate that answers handshake
//! v2 and opens raw QUIC request streams, as pool-link's own client tests do) accepts the tunnel
//! that `dynamo_llm::l2::start_tunnel` dials, then sends requests over it. The frontend is
//! Dynamo's own `HttpService` with in-process engines (`common/l2_frontend.rs`). No HTTP listener
//! is started: every request reaches the frontend through the tunnel handler only.
//!
//! Covers D-PXY-01, D-PXY-02, D-PXY-03, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12 and D-API-10;
//! build with `--features l2`:
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_tunnel
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;

use std::collections::BTreeMap;
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use bytes::Bytes;
use dynamo_llm::l2::{L2StartOptions, L2Tunnel, PoolConfig, start_tunnel};
use dynamo_pool_link::client::{
    BackoffConfig, ReplicaStatus, ReplicaTarget, TlsTrust, TunnelClientConfig,
};
use dynamo_pool_link::refusal::RefusalSignal;
use dynamo_pool_link::wire::{self, HandshakeAck, PROTOCOL_VERSION, RecvBodyFrame};
use l2_frontend::{
    DEADLINE_MODEL, ECHO_MODEL, Frontend, NOT_FOUND_MODEL, OVERLOADED_MODEL, SILENT_MODEL, Seen,
    UNAVAILABLE_MODEL, frontend, within,
};
use quinn::Endpoint;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const SERVER_NAME: &str = "stargate-0.us-east.l2.test";
const REPLICA_ID: &str = "frontend-pod-uid";
const CONVERSATION_KEY: &str = "ck1:0123456789abcdef";

// ---------------------------------------------------------------------------------------------
// The Stargate replica

/// A Stargate replica's QUIC listener with a certificate for [`SERVER_NAME`].
struct TestStargate {
    endpoint: Endpoint,
    cert: CertificateDer<'static>,
}

impl TestStargate {
    fn start() -> Self {
        let certified = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_owned()]).unwrap();
        let cert = certified.cert.der().clone();
        let key =
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(certified.key_pair.serialize_der()));
        let tls = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![cert.clone()], key)
        .unwrap();
        let server_config = quinn::ServerConfig::with_crypto(Arc::new(
            quinn::crypto::rustls::QuicServerConfig::try_from(tls).unwrap(),
        ));
        let endpoint = Endpoint::server(server_config, "127.0.0.1:0".parse().unwrap()).unwrap();
        Self { endpoint, cert }
    }

    fn addr(&self) -> SocketAddr {
        self.endpoint.local_addr().unwrap()
    }

    fn target(&self) -> ReplicaTarget {
        ReplicaTarget::new(self.addr().to_string(), SERVER_NAME)
    }

    fn client_config(&self) -> TunnelClientConfig {
        let mut config =
            TunnelClientConfig::new(REPLICA_ID, TlsTrust::Roots(vec![self.cert.clone()]));
        config.backoff = BackoffConfig {
            initial: Duration::from_millis(20),
            max: Duration::from_millis(80),
            reset_after: Duration::from_secs(60),
        };
        config.drain_timeout = Duration::from_secs(5);
        config.close_linger = Duration::from_millis(50);
        config.connect_timeout = Duration::from_secs(8);
        config
    }

    /// Accepts the tunnel and answers its handshake with a v2 ack, as Stargate's acceptor does.
    async fn accept(&self) -> quinn::Connection {
        let incoming = within(self.endpoint.accept()).await.unwrap();
        let connection = within(incoming.into_future()).await.unwrap();
        let (mut send, mut recv) = within(connection.accept_bi()).await.unwrap();
        let request = wire::read_handshake(&mut recv).await.unwrap();
        assert_eq!(request.replica_id.as_deref(), Some(REPLICA_ID));
        let ack = HandshakeAck {
            accepted: true,
            reason: String::new(),
            protocol_version: PROTOCOL_VERSION,
            stargate_id: Some("us-east/stargate-0".to_owned()),
            lease_ms: 30_000,
            heartbeat_ms: 1_000,
        };
        wire::write_handshake_ack(&mut send, &ack).await.unwrap();
        send.finish().unwrap();
        connection
    }
}

fn pool() -> PoolConfig {
    PoolConfig::parse(&json!({"models": [{"name": ECHO_MODEL}]}).to_string()).unwrap()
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
        L2StartOptions {
            drain_timeout: Duration::from_secs(5),
            ..L2StartOptions::new(shutdown.clone())
        },
    )
    .unwrap();
    let connection = stargate.accept().await;
    let mut status = tunnel.status();
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Connected(_))))
        .await
        .unwrap();
    (tunnel, connection)
}

// ---------------------------------------------------------------------------------------------
// Requests, as Stargate sends them

fn tunnel_headers(entries: &[(&str, &str)]) -> HeaderMap {
    entries
        .iter()
        .map(|(name, value)| {
            (
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            )
        })
        .collect()
}

/// The headers Stargate adds to every request for `model`.
fn stargate_headers(request_id: &str, model: &str) -> Vec<(String, String)> {
    [
        ("x-request-id", request_id),
        ("x-model", model),
        ("x-input-tokens", "8"),
        ("content-type", "application/json"),
    ]
    .iter()
    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
    .collect()
}

/// Opens a request stream, sends the head and the whole body, and ends the upload.
async fn send_request(
    connection: &quinn::Connection,
    path: &str,
    headers: &[(String, String)],
    body: &Value,
) -> wire::RecvStream {
    let (send, recv) = within(connection.open_bi()).await.unwrap();
    let mut send = wire::SendStream::new(send);
    let mut head = tunnel_headers(&[("x-method", "POST"), ("x-path", path)]);
    for (name, value) in headers {
        head.append(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    send.send_header(head).await.unwrap();
    send.send_body(Bytes::from(serde_json::to_vec(body).unwrap()))
        .await
        .unwrap();
    send.finish().unwrap();
    wire::RecvStream::new(recv)
}

fn chat_body(model: &str, prompt: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": 4096,
    })
}

struct TestResponse {
    status: u16,
    headers: HeaderMap,
    /// One entry per tunnel body frame.
    frames: Vec<Bytes>,
}

impl TestResponse {
    fn body(&self) -> Vec<u8> {
        self.frames.concat()
    }

    fn text(&self) -> String {
        String::from_utf8(self.body()).unwrap()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body()).unwrap()
    }

    fn signal(&self) -> RefusalSignal {
        RefusalSignal::parse(
            axum::http::StatusCode::from_u16(self.status).unwrap(),
            &self.headers,
        )
    }
}

async fn read_head(recv: &mut wire::RecvStream) -> (u16, HeaderMap) {
    let mut headers = within(recv.recv_header()).await.unwrap();
    let status = headers
        .remove("x-status")
        .expect("x-status")
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    (status, headers)
}

async fn read_response(mut recv: wire::RecvStream) -> TestResponse {
    let (status, headers) = read_head(&mut recv).await;
    let mut frames = Vec::new();
    loop {
        match within(recv.recv_body()).await.unwrap() {
            RecvBodyFrame::Body(chunk) => frames.push(chunk),
            RecvBodyFrame::End => break,
            RecvBodyFrame::TrailersReady => panic!("tunnel responses carry no trailers"),
        }
    }
    TestResponse {
        status,
        headers,
        frames,
    }
}

async fn chat(
    connection: &quinn::Connection,
    request_id: &str,
    model: &str,
    extra: &[(&str, &str)],
    stream: bool,
) -> TestResponse {
    let mut headers = stargate_headers(request_id, model);
    headers.extend(
        extra
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
    );
    let recv = send_request(
        connection,
        "/v1/chat/completions",
        &headers,
        &chat_body(model, "hello", stream),
    )
    .await;
    read_response(recv).await
}

fn assert_no_internal_headers(headers: &HeaderMap) {
    for name in headers.keys() {
        assert!(
            !name.as_str().starts_with("x-stargate-"),
            "unexpected internal header {name}"
        );
    }
}

/// The streamed SSE text with the `data:` payloads concatenated.
fn streamed_content(text: &str) -> String {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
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

/// Asserts the draining refusal pool-link defines (503, `draining`, transient, 1 s).
fn assert_draining_refusal(response: &TestResponse, request_id: &str) {
    assert_eq!(response.status, 503);
    let headers = &response.headers;
    assert_eq!(headers["x-stargate-retryable"], "true");
    assert_eq!(headers["x-stargate-retry-reason"], "draining");
    assert_eq!(headers["x-stargate-refusal-scope"], "transient");
    assert_eq!(headers["x-stargate-retry-after-ms"], "1000");
    assert_eq!(headers["x-stargate-error-code"], "draining");
    assert_eq!(headers["x-request-id"], request_id);
    assert_eq!(response.json()["error"]["code"], "draining");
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
