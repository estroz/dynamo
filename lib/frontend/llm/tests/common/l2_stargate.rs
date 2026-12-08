// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-process Stargate replica for the L2 tests (SDD 3.5, D-PXY-01, D-PXY-02; D-TST-02): a
//! quinn server with a test certificate that answers handshake v2 and opens raw QUIC request
//! streams with the released framing, as pool-link's own client tests do (nvcf
//! `stargate/src/tunnel/reverse/handshake.rs`, `raw_quic.rs`). Shared by `l2_tunnel.rs`,
//! `l2_entrypoint.rs` and `l2_discovery.rs`; the last also uses [`TestCa`], a private CA that
//! signs every Stargate replica's certificate and the discovery seed's, as the L2 private CA does
//! (D-SEC-02).

use std::future::IntoFuture;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use bytes::Bytes;
use dynamo_pool_link::client::{BackoffConfig, ReplicaTarget, TlsTrust, TunnelClientConfig};
use dynamo_pool_link::refusal::RefusalSignal;
use dynamo_pool_link::wire::{self, HandshakeAck, PROTOCOL_VERSION, RecvBodyFrame};
use quinn::Endpoint;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::{Value, json};

use std::sync::Mutex;

use dynamo_pool_link::wire::control::{
    Ack, ControlFrame, PoolHello, StateUpdate, read_control_frame, write_control_frame,
};
use tokio::sync::watch;

use super::l2_frontend::within;

/// The Stargate replica's name: its certificate's name and the client's SNI.
pub const SERVER_NAME: &str = "stargate-0.us-east.l2.test";
/// The replica ID the tests' frontend presents.
pub const REPLICA_ID: &str = "frontend-pod-uid";

// ---------------------------------------------------------------------------------------------
// The Stargate replica

/// A Stargate replica's QUIC listener with a certificate for [`SERVER_NAME`].
pub struct TestStargate {
    pub endpoint: Endpoint,
    pub cert: CertificateDer<'static>,
    /// The certificate as PEM, for a CA bundle file (`--l2-tls-ca-path`).
    pub cert_pem: String,
}

impl TestStargate {
    /// A replica with a self-signed certificate for [`SERVER_NAME`].
    pub fn start() -> Self {
        let certified = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_owned()]).unwrap();
        let cert = certified.cert.der().clone();
        let cert_pem = certified.cert.pem();
        let key =
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(certified.key_pair.serialize_der()));
        Self::start_with(cert, key, cert_pem)
    }

    /// A replica with a certificate for [`SERVER_NAME`] issued by `ca`.
    pub fn start_signed(ca: &TestCa) -> Self {
        let issued = ca.issue(&[SERVER_NAME]);
        Self::start_with(issued.cert, issued.key, issued.pem)
    }

    fn start_with(
        cert: CertificateDer<'static>,
        key: PrivateKeyDer<'static>,
        cert_pem: String,
    ) -> Self {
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
        Self {
            endpoint,
            cert,
            cert_pem,
        }
    }

    pub fn addr(&self) -> SocketAddr {
        self.endpoint.local_addr().unwrap()
    }

    pub fn target(&self) -> ReplicaTarget {
        ReplicaTarget::new(self.addr().to_string(), SERVER_NAME)
    }

    pub fn client_config(&self) -> TunnelClientConfig {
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
    pub async fn accept(&self) -> quinn::Connection {
        let incoming = within(self.endpoint.accept()).await.unwrap();
        let connection = within(incoming.into_future()).await.unwrap();
        answer_handshake(&connection, "us-east/stargate-0").await;
        connection
    }
}

/// Answers the tunnel's handshake on `connection` with a v2 ack naming `stargate_id`, after
/// checking the replica ID the frontend presents.
pub async fn answer_handshake(connection: &quinn::Connection, stargate_id: &str) {
    let (mut send, mut recv) = within(connection.accept_bi()).await.unwrap();
    let request = wire::read_handshake(&mut recv).await.unwrap();
    assert_eq!(request.replica_id.as_deref(), Some(REPLICA_ID));
    let ack = HandshakeAck {
        accepted: true,
        reason: String::new(),
        protocol_version: PROTOCOL_VERSION,
        stargate_id: Some(stargate_id.to_owned()),
        lease_ms: 30_000,
        heartbeat_ms: 1_000,
    };
    wire::write_handshake_ack(&mut send, &ack).await.unwrap();
    send.finish().unwrap();
}

/// Refuses the tunnel's handshake on `connection` with `reason`, as Stargate's acceptor does (a
/// NACK, delivered before the connection may go).
pub async fn refuse_handshake(connection: &quinn::Connection, reason: &str) {
    let (mut send, mut recv) = within(connection.accept_bi()).await.unwrap();
    wire::read_handshake(&mut recv).await.unwrap();
    let nack = HandshakeAck {
        accepted: false,
        reason: reason.to_owned(),
        ..HandshakeAck::default()
    };
    wire::write_handshake_ack(&mut send, &nack).await.unwrap();
    send.finish().unwrap();
    let _ = within(send.stopped()).await;
}

// ---------------------------------------------------------------------------------------------
// The L2 private CA

/// A certificate issued by [`TestCa`], with its key.
pub struct Issued {
    pub cert: CertificateDer<'static>,
    pub key: PrivateKeyDer<'static>,
    pub pem: String,
}

/// A private CA standing in for the L2 one (D-SEC-02): it signs the Stargate replicas' and the
/// discovery seed's certificates, and its PEM is the frontend's `--l2-tls-ca-path` bundle.
pub struct TestCa {
    /// The CA certificate as PEM.
    pub pem: String,
    cert: rcgen::Certificate,
    key: rcgen::KeyPair,
}

impl Default for TestCa {
    fn default() -> Self {
        Self::new()
    }
}

impl TestCa {
    pub fn new() -> Self {
        let key = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "L2 test CA");
        let cert = params.self_signed(&key).unwrap();
        Self {
            pem: cert.pem(),
            cert,
            key,
        }
    }

    /// A leaf certificate for `names` (DNS names, or IP addresses).
    pub fn issue(&self, names: &[&str]) -> Issued {
        let key = rcgen::KeyPair::generate().unwrap();
        let params = rcgen::CertificateParams::new(
            names
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let cert = params.signed_by(&key, &self.cert, &self.key).unwrap();
        Issued {
            cert: cert.der().clone(),
            key: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
            pem: cert.pem(),
        }
    }

    /// The tunnel client's trust in this CA.
    pub fn trust(&self) -> TlsTrust {
        TlsTrust::from_pem(self.pem.as_bytes()).unwrap()
    }

    /// [`TestStargate::client_config`]'s fast timings, trusting this CA.
    pub fn client_config(&self) -> TunnelClientConfig {
        let mut config = TunnelClientConfig::new(REPLICA_ID, self.trust());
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
}

// ---------------------------------------------------------------------------------------------
// Requests, as Stargate sends them

pub fn tunnel_headers(entries: &[(&str, &str)]) -> HeaderMap {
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
pub fn stargate_headers(request_id: &str, model: &str) -> Vec<(String, String)> {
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
pub async fn send_request(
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

pub fn chat_body(model: &str, prompt: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": 4096,
    })
}

pub struct TestResponse {
    pub status: u16,
    pub headers: HeaderMap,
    /// One entry per tunnel body frame.
    pub frames: Vec<Bytes>,
}

impl TestResponse {
    pub fn body(&self) -> Vec<u8> {
        self.frames.concat()
    }

    pub fn text(&self) -> String {
        String::from_utf8(self.body()).unwrap()
    }

    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body()).unwrap()
    }

    pub fn signal(&self) -> RefusalSignal {
        RefusalSignal::parse(
            axum::http::StatusCode::from_u16(self.status).unwrap(),
            &self.headers,
        )
    }
}

pub async fn read_head(recv: &mut wire::RecvStream) -> (u16, HeaderMap) {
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

pub async fn read_response(mut recv: wire::RecvStream) -> TestResponse {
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

pub async fn chat(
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

pub fn assert_no_internal_headers(headers: &HeaderMap) {
    for name in headers.keys() {
        assert!(
            !name.as_str().starts_with("x-stargate-"),
            "unexpected internal header {name}"
        );
    }
}

/// The streamed SSE text with the `data:` payloads concatenated.
pub fn streamed_content(text: &str) -> String {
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

/// Asserts the draining refusal pool-link defines (503, `draining`, transient, 1 s).
pub fn assert_draining_refusal(response: &TestResponse, request_id: &str) {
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

/// Stargate's side of a tunnel's control stream, simplified from pool-link's control test
/// acceptor (`control/tests.rs`, the frame rules of nvcf `tunnel/reverse/control.rs`): a
/// `poolHello` makes the replica a member, a `stateUpdate` from a non-member is refused with
/// "not a member", `withdraw` ends the membership, and every frame is answered with an ack of the
/// highest revision applied. Answers can be held back ([`Self::accept_held`]), to observe the
/// replica before Stargate counts it a member, or delayed ([`Self::delay_acks`]), to observe what
/// the replica does while it waits for one. The peer records how many frames it had answered when
/// the stream ended ([`Self::wait_ended`]). It sends Stargate's own frames when a test says so
/// ([`Self::send`], for example the pool's `drain`, D-SG-23), between two answers.
pub struct ControlPeer {
    frames: Arc<Mutex<Vec<ControlFrame>>>,
    received: watch::Receiver<usize>,
    release: watch::Sender<bool>,
    ack_delay: watch::Sender<Duration>,
    /// A refusal every `poolHello` gets instead of membership (for example Stargate's tombstone
    /// refusal, `pool withdrawn at generation N`).
    hello_refusal: watch::Sender<Option<String>>,
    /// Frames answered so far.
    acked: Arc<std::sync::atomic::AtomicUsize>,
    /// `Some(frames answered)` once the stream from the replica ended.
    ended: watch::Receiver<Option<usize>>,
    /// Frames Stargate sends on its own (not answers), written between two answers.
    outbound: tokio::sync::mpsc::UnboundedSender<ControlFrame>,
}

impl ControlPeer {
    /// Accepts the control stream the relay role opens on `connection` and answers it.
    pub async fn accept(connection: &quinn::Connection) -> Self {
        let peer = Self::accept_held(connection).await;
        peer.release();
        peer
    }

    /// Accepts the control stream but answers nothing until [`Self::release`].
    pub async fn accept_held(connection: &quinn::Connection) -> Self {
        let (mut send, mut recv) = within(connection.accept_bi()).await.unwrap();
        let (frames_tx, mut frames_rx) = tokio::sync::mpsc::unbounded_channel();
        let acked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (ended_tx, ended) = watch::channel(None);
        // A capnp read is not cancel-safe: frames are read in their own task, as Stargate does.
        tokio::spawn({
            let acked = acked.clone();
            async move {
                while let Ok(Some(frame)) = read_control_frame(&mut recv).await {
                    if frames_tx.send(frame).is_err() {
                        break;
                    }
                }
                ended_tx.send_replace(Some(acked.load(std::sync::atomic::Ordering::SeqCst)));
            }
        });
        let frames = Arc::new(Mutex::new(Vec::new()));
        let (received_tx, received) = watch::channel(0usize);
        let (release, mut released) = watch::channel(false);
        let (ack_delay, delay) = watch::channel(Duration::ZERO);
        let (hello_refusal, refusal) = watch::channel(None::<String>);
        let (outbound, mut outbound_rx) = tokio::sync::mpsc::unbounded_channel::<ControlFrame>();
        let log = frames.clone();
        let answered = acked.clone();
        tokio::spawn(async move {
            if released.wait_for(|released| *released).await.is_err() {
                return;
            }
            let (mut member, mut revision) = (false, 0u64);
            loop {
                let frame = tokio::select! {
                    biased;
                    Some(own) = outbound_rx.recv() => {
                        if write_control_frame(&mut send, &own).await.is_err() {
                            return;
                        }
                        continue;
                    }
                    frame = frames_rx.recv() => frame,
                };
                let Some(frame) = frame else {
                    break;
                };
                let rejected = match &frame {
                    ControlFrame::PoolHello(hello) => match refusal.borrow().clone() {
                        Some(reason) => {
                            member = false;
                            Some(reason)
                        }
                        None => {
                            member = true;
                            revision = revision.max(hello.revision);
                            None
                        }
                    },
                    ControlFrame::StateUpdate(update) if member => {
                        revision = revision.max(update.revision);
                        None
                    }
                    ControlFrame::StateUpdate(_) => {
                        Some("not a member: send poolHello first".to_owned())
                    }
                    ControlFrame::Withdraw(_) => {
                        member = false;
                        None
                    }
                    ControlFrame::TokenRefresh(_) => None,
                    ControlFrame::Ack(_) | ControlFrame::GoAway(_) | ControlFrame::Drain(_) => {
                        Some("ack, goAway and drain are sent by Stargate only".to_owned())
                    }
                };
                let ack = ControlFrame::Ack(Ack {
                    accepted_revision: revision,
                    rejected_reason: rejected,
                });
                log.lock().unwrap().push(frame);
                received_tx.send_modify(|count| *count += 1);
                let delay = *delay.borrow();
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if write_control_frame(&mut send, &ack).await.is_err() {
                    return;
                }
                answered.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            let _ = send.finish();
        });
        Self {
            frames,
            received,
            release,
            ack_delay,
            hello_refusal,
            acked,
            ended,
            outbound,
        }
    }

    /// Sends `frame` as Stargate's own (for example `ControlFrame::Drain`), once the peer
    /// answers ([`Self::release`]), between two answers.
    pub fn send(&self, frame: ControlFrame) {
        let _ = self.outbound.send(frame);
    }

    /// Refuses every later `poolHello` with `reason` (`None`: accept them again).
    pub fn refuse_hellos(&self, reason: Option<&str>) {
        self.hello_refusal.send_replace(reason.map(str::to_owned));
    }

    /// Answers every later frame only after `delay`.
    pub fn delay_acks(&self, delay: Duration) {
        self.ack_delay.send_replace(delay);
    }

    /// Frames answered so far.
    pub fn acked(&self) -> usize {
        self.acked.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Waits until the stream from the replica ended (it finished or the connection closed), and
    /// returns how many frames had been answered by then.
    pub async fn wait_ended(&self) -> usize {
        let mut ended = self.ended.clone();
        let ended = within(ended.wait_for(Option::is_some)).await.unwrap();
        ended.expect("ended")
    }

    /// Starts answering frames.
    pub fn release(&self) {
        self.release.send_replace(true);
    }

    /// Every frame received so far, in order.
    pub fn frames(&self) -> Vec<ControlFrame> {
        self.frames.lock().unwrap().clone()
    }

    /// Every `poolHello` received so far.
    pub fn hellos(&self) -> Vec<PoolHello> {
        self.frames()
            .into_iter()
            .filter_map(|frame| match frame {
                ControlFrame::PoolHello(hello) => Some(hello),
                _ => None,
            })
            .collect()
    }

    /// Every `stateUpdate` received so far.
    pub fn updates(&self) -> Vec<StateUpdate> {
        self.frames()
            .into_iter()
            .filter_map(|frame| match frame {
                ControlFrame::StateUpdate(update) => Some(update),
                _ => None,
            })
            .collect()
    }

    /// Waits until the received frames satisfy `check`.
    pub async fn wait_for(&self, what: &str, check: impl Fn(&[ControlFrame]) -> bool) {
        let mut received = self.received.clone();
        let waited = tokio::time::timeout(super::l2_frontend::WAIT, async {
            loop {
                // A copy: `check` may call `Self::frames` and friends, which lock again.
                if check(&self.frames()) {
                    return;
                }
                if received.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        })
        .await;
        assert!(
            waited.is_ok(),
            "timed out waiting for {what}: {:?}",
            self.frames()
        );
    }
}
