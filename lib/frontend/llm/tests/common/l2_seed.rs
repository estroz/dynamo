// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-process L2 environment seed for the discovery tests (SDD 3.7, D-DSC-02, D-DSC-03,
//! D-DSC-04; D-TST-02): a WatchStargates v2 server that streams a scripted replica list, plain or
//! over TLS with a certificate from the test CA.
//!
//! Follows pool-link's own seed (`discovery/tests.rs`): every stream sends the current list, then
//! the list again whenever the test changes it; the seed can go down (open streams end and new
//! ones are refused with `UNAVAILABLE`) and come back, or refuse the pool's token
//! (`UNAUTHENTICATED`). It does not build lists, authenticate or
//! send heartbeats.
//!
//! pool-link's stubs are generated for tonic and prost 0.14, while this crate links tonic and
//! prost 0.13. The protobuf encoding does not depend on the version, so the messages are written
//! here once more with prost 0.13, field for field after pool-link's
//! `schema/watch_stargates.proto` (enums as `int32`, their wire type), and the service is a
//! hand-written tonic 0.13 server-streaming route. pool-link's follower decoding these frames is
//! what the tests check.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_util::sync::CancellationToken;
use tonic::codegen::{Body, BoxFuture, StdError, http};
use tonic::{Request, Response, Status};

use super::l2_stargate::TestCa;

// ---------------------------------------------------------------------------------------------
// The WatchStargates messages (pool-link `schema/watch_stargates.proto`)

/// `WatchStargatesRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WatchStargatesRequest {
    #[prost(uint32, tag = "1")]
    pub version: u32,
    /// `WatchStargatesScope`: 0 environment.
    #[prost(int32, tag = "2")]
    pub scope: i32,
}

/// `StargateInfo`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct StargateInfo {
    #[prost(string, tag = "1")]
    pub stargate_id: String,
    #[prost(string, tag = "2")]
    pub advertise_addr: String,
    #[prost(string, tag = "3")]
    pub http_advertise_addr: String,
    #[prost(string, tag = "4")]
    pub grpc_pylon_dial_addr: String,
    #[prost(string, tag = "5")]
    pub region: String,
    #[prost(string, tag = "6")]
    pub sni_name: String,
    #[prost(string, tag = "7")]
    pub ingress_address: String,
    /// `StargateReplicaState`: see [`REPLICA_READY`], [`REPLICA_DRAINING`].
    #[prost(int32, tag = "8")]
    pub state: i32,
}

/// `WatchStargatesSourceStatus`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WatchStargatesSourceStatus {
    #[prost(string, tag = "1")]
    pub region: String,
    #[prost(uint64, tag = "3")]
    pub since_unix_ms: u64,
    /// `WatchStargatesSourceState`: see [`SOURCE_LIVE`].
    #[prost(int32, tag = "4")]
    pub state: i32,
}

/// `WatchStargatesResponse`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WatchStargatesResponse {
    #[prost(message, repeated, tag = "1")]
    pub stargates: Vec<StargateInfo>,
    #[prost(string, repeated, tag = "2")]
    pub watch_stargate_urls: Vec<String>,
    #[prost(uint32, tag = "3")]
    pub version: u32,
    #[prost(string, tag = "4")]
    pub region: String,
    #[prost(message, repeated, tag = "5")]
    pub remote_sources: Vec<WatchStargatesSourceStatus>,
    #[prost(message, optional, tag = "6")]
    pub local_source: Option<WatchStargatesSourceStatus>,
}

/// `STARGATE_REPLICA_STATE_READY`.
pub const REPLICA_READY: i32 = 2;
/// `STARGATE_REPLICA_STATE_DRAINING`.
pub const REPLICA_DRAINING: i32 = 3;
/// `WATCH_STARGATES_SOURCE_STATE_LIVE`.
pub const SOURCE_LIVE: i32 = 1;
/// The list version the follower reads.
pub const VERSION: u32 = 2;
/// The region every test replica is listed in.
pub const REGION: &str = "east";

/// A v2 environment list of `replicas`, answered by a replica of [`REGION`] whose own source is
/// live, so the list is authoritative for the region: a replica it leaves out is removed.
pub fn environment(replicas: Vec<StargateInfo>) -> WatchStargatesResponse {
    WatchStargatesResponse {
        stargates: replicas,
        version: VERSION,
        region: REGION.to_owned(),
        local_source: Some(WatchStargatesSourceStatus {
            region: REGION.to_owned(),
            since_unix_ms: 1,
            state: SOURCE_LIVE,
        }),
        ..WatchStargatesResponse::default()
    }
}

// ---------------------------------------------------------------------------------------------
// The seed

#[derive(Default)]
struct SeedState {
    /// Every request received.
    requests: Vec<WatchStargatesRequest>,
    /// New streams are refused with `UNAVAILABLE`.
    down: bool,
    /// How long a new stream waits before it answers.
    delay: std::time::Duration,
    /// New streams are refused with `UNAUTHENTICATED`, as Stargate refuses a pool token it does
    /// not accept.
    refuse_token: bool,
}

#[derive(Clone)]
struct Seed {
    state: Arc<Mutex<SeedState>>,
    list: watch::Sender<Option<WatchStargatesResponse>>,
    /// Bumped to end every open stream.
    epoch: watch::Sender<u64>,
}

/// The responses of one WatchStargates stream.
type ListStream = ReceiverStream<Result<WatchStargatesResponse, Status>>;

impl Seed {
    /// Records `request` and opens its stream; `None` while the seed is down.
    fn watch(&self, request: WatchStargatesRequest) -> Option<ListStream> {
        {
            let mut state = self.state.lock().unwrap();
            state.requests.push(request);
            if state.down {
                return None;
            }
        }
        let (sender, receiver) = mpsc::channel(16);
        let mut list = self.list.subscribe();
        let mut epoch = self.epoch.subscribe();
        epoch.mark_unchanged();
        list.mark_changed();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = list.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        let current = list.borrow_and_update().clone();
                        if let Some(response) = current
                            && sender.send(Ok(response)).await.is_err()
                        {
                            return;
                        }
                    }
                    _ = epoch.changed() => return,
                    () = sender.closed() => return,
                }
            }
        });
        Some(ReceiverStream::new(receiver))
    }
}

/// The WatchStargates route: `/stargate.StargateControlPlane/WatchStargates`, server streaming.
#[derive(Clone)]
struct SeedService(Seed);

impl tonic::server::NamedService for SeedService {
    const NAME: &'static str = "stargate.StargateControlPlane";
}

struct WatchStargates(Seed);

impl tonic::server::ServerStreamingService<WatchStargatesRequest> for WatchStargates {
    type Response = WatchStargatesResponse;
    type ResponseStream = ListStream;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<WatchStargatesRequest>) -> Self::Future {
        let seed = self.0.clone();
        Box::pin(async move {
            let (delay, refuse_token) = {
                let state = seed.state.lock().unwrap();
                (state.delay, state.refuse_token)
            };
            tokio::time::sleep(delay).await;
            if refuse_token {
                seed.state
                    .lock()
                    .unwrap()
                    .requests
                    .push(request.into_inner());
                return Err(Status::unauthenticated("authentication failed"));
            }
            seed.watch(request.into_inner())
                .map(Response::new)
                .ok_or_else(|| Status::unavailable("the test seed is down"))
        })
    }
}

impl<B> tower::Service<http::Request<B>> for SeedService
where
    B: Body + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let seed = self.0.clone();
        Box::pin(async move {
            if request.uri().path() != "/stargate.StargateControlPlane/WatchStargates" {
                let mut response = http::Response::new(tonic::body::Body::default());
                response.headers_mut().insert(
                    tonic::Status::GRPC_STATUS,
                    (tonic::Code::Unimplemented as i32).into(),
                );
                response.headers_mut().insert(
                    http::header::CONTENT_TYPE,
                    tonic::metadata::GRPC_CONTENT_TYPE,
                );
                return Ok(response);
            }
            let mut grpc = tonic::server::Grpc::new(tonic::codec::ProstCodec::default());
            Ok(grpc.server_streaming(WatchStargates(seed), request).await)
        })
    }
}

/// A TLS connection to the seed, for tonic's `Connected` bound (tonic 0.13 implements it for
/// rustls streams only with its TLS features, which this crate does not enable).
struct TlsConnection(tokio_rustls::server::TlsStream<tokio::net::TcpStream>);

impl tonic::transport::server::Connected for TlsConnection {
    type ConnectInfo = ();

    fn connect_info(&self) -> Self::ConnectInfo {}
}

impl AsyncRead for TlsConnection {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_read(cx, buf)
    }
}

impl AsyncWrite for TlsConnection {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.get_mut().0).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_shutdown(cx)
    }
}

/// The environment seed: a WatchStargates server on a loopback port.
pub struct TestSeed {
    /// The seed's URL: `http://127.0.0.1:<port>`, or `https://127.0.0.1:<port>` with TLS.
    pub url: String,
    seed: Seed,
    stop: CancellationToken,
}

impl Drop for TestSeed {
    fn drop(&mut self) {
        self.seed.epoch.send_modify(|epoch| *epoch += 1);
        self.stop.cancel();
    }
}

impl TestSeed {
    fn seed() -> Seed {
        Seed {
            state: Arc::new(Mutex::new(SeedState::default())),
            list: watch::Sender::new(None),
            epoch: watch::Sender::new(0),
        }
    }

    /// A plain-HTTP seed (development only, as the frontend logs).
    pub async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seed = Self::seed();
        let stop = CancellationToken::new();
        let service = SeedService(seed.clone());
        let until = stop.clone();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(service)
                .serve_with_incoming_shutdown(
                    TcpListenerStream::new(listener),
                    until.cancelled_owned(),
                )
                .await
                .unwrap();
        });
        Self {
            url: format!("http://{addr}"),
            seed,
            stop,
        }
    }

    /// An HTTPS seed with a certificate for `127.0.0.1` issued by `ca`, answering HTTP/2 only.
    pub async fn start_tls(ca: &TestCa) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        let issued = ca.issue(&["127.0.0.1"]);
        let mut tls = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![issued.cert], issued.key)
        .unwrap();
        tls.alpn_protocols = vec![b"h2".to_vec()];
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
        let incoming = async_stream::stream! {
            loop {
                let Ok((tcp, _)) = listener.accept().await else {
                    continue;
                };
                match acceptor.accept(tcp).await {
                    Ok(connection) => yield Ok::<_, std::io::Error>(TlsConnection(connection)),
                    Err(error) => tracing::debug!(%error, "test seed TLS handshake failed"),
                }
            }
        };
        let seed = Self::seed();
        let stop = CancellationToken::new();
        let service = SeedService(seed.clone());
        let until = stop.clone();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(service)
                .serve_with_incoming_shutdown(Box::pin(incoming), until.cancelled_owned())
                .await
                .unwrap();
        });
        Self {
            url: format!("https://{addr}"),
            seed,
            stop,
        }
    }

    /// Lists `response` on every open stream and every new one.
    pub fn publish(&self, response: WatchStargatesResponse) {
        self.seed.list.send_replace(Some(response));
    }

    /// Takes the seed down (open streams end, new ones get `UNAVAILABLE`) or brings it back.
    pub fn set_down(&self, down: bool) {
        self.seed.state.lock().unwrap().down = down;
        if down {
            self.seed.epoch.send_modify(|epoch| *epoch += 1);
        }
    }

    /// Refuses every new stream with `UNAUTHENTICATED` (`authentication failed`, Stargate's
    /// answer to a pool token it does not accept), ending the open ones, or stops refusing.
    pub fn set_refusing_token(&self, refuse: bool) {
        self.seed.state.lock().unwrap().refuse_token = refuse;
        if refuse {
            self.seed.epoch.send_modify(|epoch| *epoch += 1);
        }
    }

    /// Makes every new stream wait `delay` before it answers.
    pub fn set_delay(&self, delay: std::time::Duration) {
        self.seed.state.lock().unwrap().delay = delay;
    }

    /// Every request received so far.
    pub fn requests(&self) -> Vec<WatchStargatesRequest> {
        self.seed.state.lock().unwrap().requests.clone()
    }
}
