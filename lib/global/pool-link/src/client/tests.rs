// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the tunnel client against an in-process Stargate replica: a QUIC server
//! with a test certificate that speaks Stargate's side of the handshake and of raw QUIC request
//! streams (nvcf `stargate/src/tunnel/reverse/handshake.rs`, `raw_quic.rs`, `body.rs`).
//!
//! The compatibility test reads the client's handshake with the generated reader of the released
//! v0.19.2 `quic.capnp` and answers with its writer, as a released Stargate does.

use std::future::{Future, IntoFuture};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use quinn::Endpoint;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::sync::{Barrier, mpsc, watch};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::auth::TokenProvider;
use crate::wire::released_contract_fixtures::v0_19_2_quic_capnp as released;
use crate::wire::{self, HandshakeAck, HandshakeRequest, PROTOCOL_VERSION, RecvBodyFrame};

const SERVER_NAME: &str = "stargate-0.us-east.l2.test";
const REPLICA_ID: &str = "pod-uid-1";
const TOKEN: &str = "pool-token";
const INCARNATION: u64 = (1_765_000_000_000 << 16) | 0x2a;
const WAIT: Duration = Duration::from_secs(10);

async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, future)
        .await
        .expect("test step timed out")
}

/// A Stargate replica's QUIC listener, with a certificate for [`SERVER_NAME`].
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
        let mut server_config = quinn::ServerConfig::with_crypto(Arc::new(
            quinn::crypto::rustls::QuicServerConfig::try_from(tls).unwrap(),
        ));
        // Stargate's reverse listener liveness (`ReverseTunnelLiveness` defaults).
        let mut transport = quinn::TransportConfig::default();
        transport.keep_alive_interval(Some(Duration::from_secs(5)));
        transport.max_idle_timeout(Some(Duration::from_secs(15).try_into().unwrap()));
        server_config.transport_config(Arc::new(transport));
        let endpoint = Endpoint::server(server_config, "127.0.0.1:0".parse().unwrap()).unwrap();
        Self { endpoint, cert }
    }

    fn addr(&self) -> SocketAddr {
        self.endpoint.local_addr().unwrap()
    }

    fn target(&self) -> ReplicaTarget {
        ReplicaTarget::new(self.addr().to_string(), SERVER_NAME)
    }

    fn config(&self) -> TunnelClientConfig {
        let mut config =
            TunnelClientConfig::new(REPLICA_ID, TlsTrust::Roots(vec![self.cert.clone()]));
        config.token = Some(TokenProvider::Static(TOKEN.to_owned()));
        config.incarnation = INCARNATION;
        config.backoff = BackoffConfig {
            initial: Duration::from_millis(20),
            max: Duration::from_millis(80),
            reset_after: Duration::from_secs(60),
        };
        config.drain_timeout = Duration::from_secs(2);
        config.response_delivery_timeout = Duration::from_secs(2);
        config.close_linger = Duration::from_millis(50);
        config
    }

    async fn accept(&self) -> Peer {
        let incoming = within(self.endpoint.accept()).await.unwrap();
        Peer {
            connection: within(incoming.into_future()).await.unwrap(),
        }
    }
}

/// Stargate's side of one tunnel connection.
struct Peer {
    connection: quinn::Connection,
}

impl Peer {
    fn server_name(&self) -> Option<String> {
        self.connection
            .handshake_data()?
            .downcast::<quinn::crypto::rustls::HandshakeData>()
            .ok()?
            .server_name
    }

    /// Reads the handshake and answers `ack`, as Stargate's acceptor does (a NACK waits for
    /// delivery before the connection may go).
    async fn answer(&self, ack: HandshakeAck) -> HandshakeRequest {
        let (mut send, mut recv) = within(self.connection.accept_bi()).await.unwrap();
        let request = wire::read_handshake(&mut recv).await.unwrap();
        wire::write_handshake_ack(&mut send, &ack).await.unwrap();
        send.finish().unwrap();
        if !ack.accepted {
            let _ = within(send.stopped()).await;
        }
        request
    }
}

fn v2_ack() -> HandshakeAck {
    HandshakeAck {
        accepted: true,
        reason: String::new(),
        protocol_version: PROTOCOL_VERSION,
        stargate_id: Some("stargate-us-east-0".to_owned()),
        lease_ms: 30_000,
        heartbeat_ms: 1_000,
    }
}

fn headers(entries: &[(&str, &str)]) -> HeaderMap {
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

/// Opens a request stream as Stargate's raw QUIC path does and sends its head.
async fn open_request(
    connection: &quinn::Connection,
    path: &str,
    extra: &[(&str, &str)],
) -> (wire::SendStream, wire::RecvStream) {
    let (send, recv) = within(connection.open_bi()).await.unwrap();
    let mut send = wire::SendStream::new(send);
    let mut head = headers(&[("x-method", "POST"), ("x-path", path)]);
    head.extend(headers(extra));
    send.send_header(head).await.unwrap();
    (send, wire::RecvStream::new(recv))
}

struct TestResponse {
    status: u16,
    headers: HeaderMap,
    body: Vec<u8>,
}

async fn read_response(recv: &mut wire::RecvStream) -> TestResponse {
    let mut headers = within(recv.recv_header()).await.unwrap();
    let status = headers
        .remove("x-status")
        .expect("x-status")
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    let mut body = Vec::new();
    loop {
        match within(recv.recv_body()).await.unwrap() {
            RecvBodyFrame::Body(chunk) => body.extend_from_slice(&chunk),
            RecvBodyFrame::End => break,
            RecvBodyFrame::TrailersReady => panic!("responses carry no trailers"),
        }
    }
    TestResponse {
        status,
        headers,
        body,
    }
}

/// Asserts that the response never completes: the stream is reset, before or after its head. A
/// QUIC reset may discard bytes the peer sent but this side had not read, so the head may be gone
/// too.
async fn assert_reset(recv: &mut wire::RecvStream) {
    if within(recv.recv_header()).await.is_err() {
        return;
    }
    loop {
        match within(recv.recv_body()).await {
            Err(_) => return,
            Ok(RecvBodyFrame::Body(_)) => {}
            Ok(frame) => panic!("expected a reset stream, got {frame:?}"),
        }
    }
}

/// One whole request: head, body chunks, end of stream; then the whole response.
async fn request(connection: &quinn::Connection, path: &str, body: &[&str]) -> TestResponse {
    let (mut send, mut recv) = open_request(connection, path, &[("x-request-id", "req-1")]).await;
    for chunk in body {
        send.send_body(Bytes::copy_from_slice(chunk.as_bytes()))
            .await
            .unwrap();
    }
    send.finish().unwrap();
    read_response(&mut recv).await
}

/// Echoes the request: status 201, the request line in headers, each body chunk as it arrives.
/// `/fail-before-head` and `/fail-after-head` return an error; `/no-head` returns without a head.
struct Echo;

impl TunnelHandler for Echo {
    async fn handle(
        &self,
        mut request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let head = &request.head;
        match head.path_and_query.as_str() {
            "/fail-before-head" => return Err("handler failed".into()),
            "/no-head" => return Ok(()),
            _ => {}
        }
        let mut out = headers(&[
            ("content-type", "text/event-stream"),
            ("x-echo-method", head.method.as_str()),
            ("x-echo-path", &head.path_and_query),
            ("x-echo-request-id", head.request_id().unwrap_or("none")),
        ]);
        let saw_pseudo =
            head.headers.contains_key(HEADER_METHOD) || head.headers.contains_key(HEADER_PATH);
        out.insert(
            "x-saw-pseudo-headers",
            HeaderValue::from(u16::from(saw_pseudo)),
        );
        let fail_after_head = head.path_and_query == "/fail-after-head";
        response.send_head(StatusCode::CREATED, out).await?;
        if fail_after_head {
            return Err("handler failed after the head".into());
        }
        while let Some(chunk) = request.body.next_chunk().await? {
            response.send_body(chunk).await?;
        }
        response.finish()?;
        Ok(())
    }
}

/// Holds every request until `release` is set; counts calls and cancelled handler futures.
#[derive(Clone)]
struct Gate {
    calls: Arc<AtomicUsize>,
    cancelled: Arc<AtomicUsize>,
    started: mpsc::UnboundedSender<()>,
    release: watch::Receiver<bool>,
}

struct CancelGuard {
    cancelled: Arc<AtomicUsize>,
    armed: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancelled.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl TunnelHandler for Gate {
    async fn handle(
        &self,
        _request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let mut guard = CancelGuard {
            cancelled: self.cancelled.clone(),
            armed: true,
        };
        self.calls.fetch_add(1, Ordering::SeqCst);
        response.send_head(StatusCode::OK, HeaderMap::new()).await?;
        self.started.send(()).unwrap();
        let mut release = self.release.clone();
        release.wait_for(|released| *released).await?;
        response.send_body(Bytes::from_static(b"done")).await?;
        guard.armed = false;
        Ok(())
    }
}

struct GateControl {
    gate: Gate,
    started: mpsc::UnboundedReceiver<()>,
    release: watch::Sender<bool>,
}

fn gate() -> GateControl {
    let (started_tx, started) = mpsc::unbounded_channel();
    let (release, release_rx) = watch::channel(false);
    GateControl {
        gate: Gate {
            calls: Arc::default(),
            cancelled: Arc::default(),
            started: started_tx,
            release: release_rx,
        },
        started,
        release,
    }
}

/// Connects `client` to `stargate`, which answers with `ack`.
async fn connect<H: TunnelHandler>(
    stargate: &TestStargate,
    client: &TunnelClient<H>,
    ack: HandshakeAck,
) -> (TunnelConnection<H>, Peer, HandshakeRequest) {
    let server = async {
        let peer = stargate.accept().await;
        let request = peer.answer(ack).await;
        (peer, request)
    };
    let target = stargate.target();
    let (connected, (peer, request)) =
        within(async { tokio::join!(client.connect(&target), server) }).await;
    (connected.unwrap(), peer, request)
}

fn serve<H: TunnelHandler>(
    connection: TunnelConnection<H>,
) -> (CancellationToken, tokio::task::JoinHandle<ConnectionEnd>) {
    let shutdown = CancellationToken::new();
    let token = shutdown.clone();
    let task = tokio::spawn(async move { connection.serve(&token).await });
    (shutdown, task)
}

// D-API-04 (SRD PXY-01, SVC-04), D-PXY-01 (SRD PXY-01), D-SEC-03 (SRD PSA-02): handshake v2
// carries version, pool token, replica ID and incarnation over a connection whose SNI is the
// replica's name; the ack's v2 fields become the session.
#[tokio::test]
async fn handshake_v2_sends_version_token_replica_and_incarnation() {
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), Echo).unwrap();
    let (connection, peer, request) = connect(&stargate, &client, v2_ack()).await;

    assert_eq!(peer.server_name().as_deref(), Some(SERVER_NAME));
    assert_eq!(
        request,
        HandshakeRequest {
            inference_server_id: REPLICA_ID.to_owned(),
            auth_token: Some(TOKEN.to_owned()),
            protocol_version: PROTOCOL_VERSION,
            replica_id: Some(REPLICA_ID.to_owned()),
            incarnation: INCARNATION,
        }
    );
    request.validate().unwrap();

    let session = connection.session();
    assert_eq!(session.protocol_version, 2);
    assert!(session.control_stream_negotiated());
    assert_eq!(session.stargate_id.as_deref(), Some("stargate-us-east-0"));
    assert_eq!(session.lease, Some(Duration::from_secs(30)));
    assert_eq!(session.heartbeat, Some(Duration::from_secs(1)));
    assert_eq!(session.remote_address, stargate.addr());
    assert_eq!(session.target, stargate.target());
    assert_eq!(session.incarnation, INCARNATION);
}

// D-API-04 (SRD PXY-01): a NACK is an error carrying Stargate's reason, and the replica loop
// reports it and retries.
#[tokio::test]
async fn nack_is_an_error_and_the_replica_retries() {
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), Echo).unwrap();
    let nack = HandshakeAck {
        accepted: false,
        reason: "authentication failed".to_owned(),
        ..Default::default()
    };

    let server = async {
        let peer = stargate.accept().await;
        peer.answer(nack.clone()).await;
        peer
    };
    let target = stargate.target();
    let (result, _peer) = within(async { tokio::join!(client.connect(&target), server) }).await;
    let Err(TunnelError::Rejected { reason }) = result else {
        panic!("expected a rejected handshake");
    };
    assert_eq!(reason, "authentication failed");

    let (replica, mut status) = client.replica(stargate.target()).unwrap();
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));
    let _first = {
        let peer = stargate.accept().await;
        peer.answer(nack.clone()).await;
        peer
    };
    let retrying =
        within(status.wait_for(|status| matches!(status, ReplicaStatus::Retrying { .. })))
            .await
            .unwrap()
            .clone();
    let ReplicaStatus::Retrying {
        error, retry_in, ..
    } = retrying
    else {
        unreachable!();
    };
    assert!(error.contains("authentication failed"), "{error}");
    assert!(Duration::from_millis(20) <= retry_in && retry_in <= Duration::from_millis(80));
    // The retry arrives after the backoff.
    let _second = {
        let peer = stargate.accept().await;
        peer.answer(nack).await;
        peer
    };
    shutdown.cancel();
    within(run).await.unwrap();
    assert_eq!(*status.borrow(), ReplicaStatus::Stopped);
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-02), D-API-04 (SRD PXY-01): one request round trip through
// the handler with the released framing; the body streams both ways (each chunk is echoed before
// the next one is sent).
#[tokio::test]
async fn request_round_trip_streams_the_body() {
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), Echo).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (shutdown, serving) = serve(connection);

    let (mut send, mut recv) = open_request(
        &peer.connection,
        "/v1/chat/completions?stream=true",
        &[("x-request-id", "req-7"), ("x-model", "model-a")],
    )
    .await;
    send.send_body(Bytes::from_static(b"chunk-1"))
        .await
        .unwrap();

    let mut head = within(recv.recv_header()).await.unwrap();
    assert_eq!(head.remove("x-status").unwrap(), "201");
    assert_eq!(
        head,
        headers(&[
            ("content-type", "text/event-stream"),
            ("x-echo-method", "POST"),
            ("x-echo-path", "/v1/chat/completions?stream=true"),
            ("x-echo-request-id", "req-7"),
            ("x-saw-pseudo-headers", "0"),
        ])
    );
    for chunk in [&b"chunk-1"[..], b"chunk-2", b"chunk-3"] {
        if chunk != b"chunk-1" {
            send.send_body(Bytes::copy_from_slice(chunk)).await.unwrap();
        }
        assert_eq!(
            within(recv.recv_body()).await.unwrap(),
            RecvBodyFrame::Body(Bytes::copy_from_slice(chunk))
        );
    }
    send.finish().unwrap();
    assert_eq!(within(recv.recv_body()).await.unwrap(), RecvBodyFrame::End);

    shutdown.cancel();
    assert!(matches!(
        within(serving).await.unwrap(),
        ConnectionEnd::Shutdown { aborted_streams: 0 }
    ));
}

/// Waits until `count` requests are inside the handler at once, then answers each.
struct AllAtOnce(Barrier);

impl TunnelHandler for AllAtOnce {
    async fn handle(
        &self,
        request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        self.0.wait().await;
        let body = request.body.collect(1024).await?;
        response.send_head(StatusCode::OK, HeaderMap::new()).await?;
        response
            .send_body(Bytes::from(format!(
                "{} {}",
                request.head.path_and_query,
                body.len()
            )))
            .await?;
        Ok(())
    }
}

// D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD PXY-02): request streams are served concurrently; the
// handler's barrier would deadlock if they were serialized.
#[tokio::test]
async fn concurrent_streams_are_served_in_parallel() {
    const STREAMS: usize = 32;
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), AllAtOnce(Barrier::new(STREAMS))).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (shutdown, serving) = serve(connection);

    let mut requests = tokio::task::JoinSet::new();
    for index in 0..STREAMS {
        let connection = peer.connection.clone();
        requests.spawn(async move {
            let path = format!("/v1/completions/{index}");
            let response = request(&connection, &path, &["abc", "de"]).await;
            (path, response)
        });
    }
    let responses = within(requests.join_all()).await;
    assert_eq!(responses.len(), STREAMS);
    for (path, response) in responses {
        assert_eq!(response.status, 200);
        assert_eq!(response.body, format!("{path} 5").into_bytes());
    }

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PXY-01 (SRD PXY-01, RES-07), D-SEC-03 (SRD PSA-02, PSA-06): after Stargate drops the
// connection the replica reconnects after a backoff, re-reads the rotated token file for the new
// handshake and keeps its incarnation.
#[tokio::test]
async fn reconnects_after_stargate_drops_the_connection() {
    let stargate = TestStargate::start();
    let dir = tempfile::tempdir().unwrap();
    let token_path = dir.path().join("token");
    std::fs::write(&token_path, "token-1\n").unwrap();
    let mut config = stargate.config();
    config.token = Some(TokenProvider::File(token_path.clone()));
    let client = TunnelClient::new(config, Echo).unwrap();

    let (replica, mut status) = client.replica(stargate.target()).unwrap();
    assert_eq!(*status.borrow(), ReplicaStatus::Idle);
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));

    let first = stargate.accept().await;
    let first_request = first.answer(v2_ack()).await;
    assert_eq!(first_request.auth_token.as_deref(), Some("token-1"));
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Connected(_))))
        .await
        .unwrap();
    assert_eq!(request(&first.connection, "/one", &["x"]).await.status, 201);

    std::fs::write(&token_path, "token-2\n").unwrap();
    let dropped_at = Instant::now();
    first.connection.close(0u32.into(), b"stargate restarting");

    let second = stargate.accept().await;
    let second_request = second.answer(v2_ack()).await;
    assert!(
        dropped_at.elapsed() >= Duration::from_millis(20),
        "the reconnect waits for the backoff"
    );
    assert_eq!(second_request.auth_token.as_deref(), Some("token-2"));
    assert_eq!(second_request.incarnation, first_request.incarnation);
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Connected(_))))
        .await
        .unwrap();
    assert_eq!(request(&second.connection, "/two", &["y"]).await.body, b"y");

    shutdown.cancel();
    within(run).await.unwrap();
    assert_eq!(*status.borrow(), ReplicaStatus::Stopped);
}

// D-PXY-01 (SRD PXY-01): shutdown stops accepting at once, lets the in-flight request finish,
// then closes the connection; a stream opened after shutdown is never handled and fails.
#[tokio::test]
async fn shutdown_finishes_in_flight_requests_and_accepts_no_more() {
    let stargate = TestStargate::start();
    let mut control = gate();
    let client = TunnelClient::new(stargate.config(), control.gate.clone()).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (shutdown, serving) = serve(connection);

    let (mut send, mut in_flight) = open_request(&peer.connection, "/slow", &[]).await;
    send.finish().unwrap();
    within(control.started.recv()).await.unwrap();
    assert_eq!(
        within(in_flight.recv_header()).await.unwrap()["x-status"],
        "200"
    );

    shutdown.cancel();
    let (mut late_send, mut late) = open_request(&peer.connection, "/late", &[]).await;
    late_send.finish().unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(control.gate.calls.load(Ordering::SeqCst), 1);
    assert!(
        !serving.is_finished(),
        "serve waits for the in-flight request"
    );

    control.release.send(true).unwrap();
    assert_eq!(
        within(in_flight.recv_body()).await.unwrap(),
        RecvBodyFrame::Body(Bytes::from_static(b"done"))
    );
    assert_eq!(
        within(in_flight.recv_body()).await.unwrap(),
        RecvBodyFrame::End
    );
    assert!(matches!(
        within(serving).await.unwrap(),
        ConnectionEnd::Shutdown { aborted_streams: 0 }
    ));
    assert_eq!(control.gate.cancelled.load(Ordering::SeqCst), 0);
    assert!(within(late.recv_header()).await.is_err());
    assert_eq!(control.gate.calls.load(Ordering::SeqCst), 1);
}

// D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD BKD-02): a request still running at the drain deadline is
// cancelled (its handler future dropped) and the connection closes.
#[tokio::test]
async fn shutdown_cancels_requests_running_at_the_drain_deadline() {
    let stargate = TestStargate::start();
    let mut control = gate();
    let mut config = stargate.config();
    config.drain_timeout = Duration::from_millis(200);
    let client = TunnelClient::new(config, control.gate.clone()).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (shutdown, serving) = serve(connection);

    let (_send, mut stuck) = open_request(&peer.connection, "/stuck", &[]).await;
    within(control.started.recv()).await.unwrap();
    let cancelled_at = Instant::now();
    shutdown.cancel();
    assert!(matches!(
        within(serving).await.unwrap(),
        ConnectionEnd::Shutdown { aborted_streams: 1 }
    ));
    assert!(cancelled_at.elapsed() >= Duration::from_millis(200));
    assert_eq!(control.gate.cancelled.load(Ordering::SeqCst), 1);
    assert_reset(&mut stuck).await;
    drop(control.release);
}

// D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD BKD-02): a lost connection cancels in-flight handlers at
// once instead of waiting for the drain deadline.
#[tokio::test]
async fn connection_loss_cancels_in_flight_requests() {
    let stargate = TestStargate::start();
    let mut control = gate();
    let client = TunnelClient::new(stargate.config(), control.gate.clone()).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (_shutdown, serving) = serve(connection);

    let (_send, _recv) = open_request(&peer.connection, "/stuck", &[]).await;
    within(control.started.recv()).await.unwrap();
    let closed_at = Instant::now();
    peer.connection.close(0u32.into(), b"gone");
    let end = within(serving).await.unwrap();
    assert!(matches!(end, ConnectionEnd::Closed(_)), "{end:?}");
    assert!(closed_at.elapsed() < Duration::from_secs(1));
    assert_eq!(control.gate.cancelled.load(Ordering::SeqCst), 1);
    drop(control.release);
}

// D-PXY-02 (SRD PXY-02, PXY-03): a stream without a valid head, a failing handler and a handler
// that sends no head each reset only their own stream; the connection keeps serving.
#[tokio::test]
async fn failed_streams_are_reset_without_affecting_the_connection() {
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), Echo).unwrap();
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (shutdown, serving) = serve(connection);

    let (send, recv) = within(peer.connection.open_bi()).await.unwrap();
    let (mut send, mut recv) = (wire::SendStream::new(send), wire::RecvStream::new(recv));
    send.send_header(headers(&[("x-path", "/v1/models")]))
        .await
        .unwrap();
    send.finish().unwrap();
    assert!(
        within(recv.recv_header()).await.is_err(),
        "missing x-method"
    );

    for path in ["/fail-before-head", "/no-head"] {
        let (mut send, mut recv) = open_request(&peer.connection, path, &[]).await;
        send.finish().unwrap();
        assert!(within(recv.recv_header()).await.is_err(), "{path}");
    }
    let (mut send, mut recv) = open_request(&peer.connection, "/fail-after-head", &[]).await;
    send.finish().unwrap();
    assert_reset(&mut recv).await;

    let response = request(&peer.connection, "/v1/models", &["ok"]).await;
    assert_eq!((response.status, response.body), (201, b"ok".to_vec()));
    assert_eq!(response.headers["x-echo-request-id"], "req-1");

    shutdown.cancel();
    within(serving).await.unwrap();
}

/// Records each run; opens the control stream, writes `hello`, and drains the connection when
/// Stargate answers `goaway` on it.
#[derive(Default)]
struct RecordingHook {
    sessions: std::sync::Mutex<Vec<TunnelSession>>,
}

impl ControlStreamHook for RecordingHook {
    fn run(
        &self,
        control: ControlContext,
    ) -> std::pin::Pin<Box<dyn Future<Output = ()> + Send + 'static>> {
        self.sessions.lock().unwrap().push(control.session.clone());
        Box::pin(async move {
            let (mut send, mut recv) = control.connection.open_bi().await.unwrap();
            send.write_all(b"hello").await.unwrap();
            if recv.read_to_end(16).await.unwrap() == b"goaway" {
                control.drain.cancel();
            }
            std::future::pending::<()>().await;
        })
    }
}

// D-API-05 (SRD PRL-01, PRL-03): the control-stream seam. On a v2 session the hook runs once, its
// stream is the first one the client opens after the handshake, and it can drain the connection.
#[tokio::test]
async fn control_hook_runs_on_v2_sessions_and_can_drain() {
    let stargate = TestStargate::start();
    let hook = Arc::new(RecordingHook::default());
    let client = TunnelClient::new(stargate.config(), Echo)
        .unwrap()
        .with_control_hook(hook.clone());
    let (connection, peer, _) = connect(&stargate, &client, v2_ack()).await;
    let (_shutdown, serving) = serve(connection);

    let (mut send, mut recv) = within(peer.connection.accept_bi()).await.unwrap();
    let mut hello = [0; 5];
    within(recv.read_exact(&mut hello)).await.unwrap();
    assert_eq!(&hello, b"hello");
    assert_eq!(hook.sessions.lock().unwrap().len(), 1);
    assert_eq!(hook.sessions.lock().unwrap()[0].protocol_version, 2);
    assert_eq!(request(&peer.connection, "/ok", &["a"]).await.status, 201);

    send.write_all(b"goaway").await.unwrap();
    send.finish().unwrap();
    assert!(matches!(
        within(serving).await.unwrap(),
        ConnectionEnd::Drained { aborted_streams: 0 }
    ));
}

// D-API-04 (SRD SVC-04), D-DSC-06 (SRD DSC-13, SVC-04): a released v1 Stargate accepts this
// client's v2 handshake. The acceptor below reads it with the generated reader of the released
// v0.19.2 `quic.capnp` and answers with that release's writer, as `handle_reverse_handshake` did;
// the client reads the v1 ack as a legacy session, opens no control stream, and serves requests.
#[tokio::test]
async fn released_v1_acceptor_accepts_v2_handshake() {
    let stargate = TestStargate::start();
    let hook = Arc::new(RecordingHook::default());
    let client = TunnelClient::new(stargate.config(), Echo)
        .unwrap()
        .with_control_hook(hook.clone());

    let released_acceptor = async {
        let peer = stargate.accept().await;
        let (mut send, mut recv) = within(peer.connection.accept_bi()).await.unwrap();
        let message = capnp_futures::serialize::try_read_message(
            &mut recv,
            capnp::message::ReaderOptions::new(),
        )
        .await
        .unwrap()
        .expect("a handshake message");
        let handshake = capnp::message::TypedReader::<_, released::handshake::Owned>::new(message);
        let root = handshake.get().unwrap();
        let inference_server_id = root.get_inference_server_id().unwrap().to_str().unwrap();
        assert_eq!(inference_server_id, REPLICA_ID, "released join key");
        assert!(root.has_auth_token());
        assert_eq!(root.get_auth_token().unwrap().to_str().unwrap(), TOKEN);

        let mut ack = capnp::message::TypedBuilder::<released::handshake_ack::Owned>::new_default();
        {
            let mut root = ack.init_root();
            root.set_accepted(true);
            root.set_reason("");
        }
        capnp_futures::serialize::write_message(&mut send, ack.borrow_inner())
            .await
            .unwrap();
        send.finish().unwrap();
        peer
    };
    let target = stargate.target();
    let (connected, peer) =
        within(async { tokio::join!(client.connect(&target), released_acceptor) }).await;
    let connection = connected.unwrap();

    let session = connection.session().clone();
    assert_eq!(session.protocol_version, 1);
    assert!(session.is_legacy());
    assert!(!session.control_stream_negotiated());
    assert_eq!(session.stargate_id, None);
    assert_eq!((session.lease, session.heartbeat), (None, None));

    let (shutdown, serving) = serve(connection);
    let response = request(&peer.connection, "/v1/chat/completions", &["legacy"]).await;
    assert_eq!((response.status, response.body), (201, b"legacy".to_vec()));
    assert!(
        hook.sessions.lock().unwrap().is_empty(),
        "no control stream on v1"
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): the client verifies Stargate's certificate against its
// trust anchors and the replica's name.
#[tokio::test]
async fn untrusted_or_misnamed_certificates_are_refused() {
    let stargate = TestStargate::start();
    let other = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_owned()]).unwrap();
    let mut config = stargate.config();
    config.tls = TlsTrust::Roots(vec![other.cert.der().clone()]);
    let untrusted = TunnelClient::new(config, Echo).unwrap();
    let trusted = TunnelClient::new(stargate.config(), Echo).unwrap();
    let misnamed = ReplicaTarget::new(stargate.addr().to_string(), "stargate-1.us-east.l2.test");

    for (client, target) in [(&untrusted, stargate.target()), (&trusted, misnamed)] {
        let accept = async {
            if let Some(incoming) = stargate.endpoint.accept().await {
                let _ = incoming.await;
            }
        };
        let (result, ()) = within(async { tokio::join!(client.connect(&target), accept) }).await;
        let Err(TunnelError::Connect { failures, .. }) = result else {
            panic!("expected a refused certificate for {target:?}");
        };
        assert!(
            failures.to_lowercase().contains("certificate"),
            "{failures}"
        );
    }
}

// D-PXY-01 (SRD PXY-01): an unreachable first candidate uses only its share of the budget, and
// the next candidate connects.
#[tokio::test]
async fn dial_moves_past_a_silent_candidate() {
    let silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let stargate = TestStargate::start();
    let client = TunnelClient::new(stargate.config(), Echo).unwrap();
    let candidates = [silent.local_addr().unwrap(), stargate.addr()];
    let accept = async {
        let peer = stargate.accept().await;
        peer.connection.closed().await;
    };
    let started = Instant::now();
    let dialed = within(async {
        tokio::select! {
            dialed = super::connect::dial(&candidates, SERVER_NAME, &client.quic, Duration::from_millis(600)) => dialed,
            () = accept => unreachable!("the server side ends only when the client closes"),
        }
    })
    .await;
    let (_endpoint, connection) = dialed.unwrap();
    assert_eq!(connection.remote_address(), stargate.addr());
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "the first candidate had its share"
    );

    let other_silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let both_silent = [candidates[0], other_silent.local_addr().unwrap()];
    let failures = within(super::connect::dial(
        &both_silent,
        SERVER_NAME,
        &client.quic,
        Duration::from_millis(200),
    ))
    .await
    .unwrap_err();
    assert_eq!(
        failures.matches("timed out after 100 ms").count(),
        2,
        "{failures}"
    );
}

// D-PXY-01 (SRD PXY-01): one bound covers dial and handshake; a peer that never answers times
// out instead of hanging.
#[tokio::test]
async fn connect_times_out_when_nothing_answers() {
    let silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let stargate = TestStargate::start();
    let mut config = stargate.config();
    config.connect_timeout = Duration::from_millis(200);
    let client = TunnelClient::new(config, Echo).unwrap();
    let target = ReplicaTarget::new(silent.local_addr().unwrap().to_string(), SERVER_NAME);
    let started = Instant::now();
    let result = within(client.connect(&target)).await;
    assert!(matches!(result, Err(TunnelError::ConnectTimeout { .. })));
    assert!(started.elapsed() < Duration::from_secs(2));

    let invalid = ReplicaTarget::new(silent.local_addr().unwrap().to_string(), "not a name");
    assert!(matches!(
        client.connect(&invalid).await,
        Err(TunnelError::Config(_))
    ));
}
