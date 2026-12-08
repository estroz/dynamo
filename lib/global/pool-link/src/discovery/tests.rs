// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of the replica-list follower and the tunnel set: an in-process WatchStargates server
//! (tonic, the checked-in server stub) plays the environment seed with scripted lists, and the
//! client's test Stargates (`crate::client::tests`) play the listed replicas. Where the relay
//! role runs, the control stream is answered by the relay tests' acceptor
//! (`crate::control::tests`).
//!
//! The seed follows nvcf `control_plane/watch_stargates.rs` only as far as the reader sees it:
//! every stream sends the current list, then the list again whenever the test changes it; a
//! request can be refused with a gRPC status; streams can be ended or left silent. It does not
//! build lists, authenticate or send heartbeats.

use std::collections::VecDeque;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prost::Message as _;
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_util::sync::CancellationToken;
use tonic::server::NamedService;
use tonic::{Request, Response, Status};

use super::pb::stargate_control_plane_server::{StargateControlPlane, StargateControlPlaneServer};
use super::pb::{
    StargateInfo, StargateReplicaState, WatchStargatesRequest, WatchStargatesResponse,
    WatchStargatesScope, WatchStargatesSourceState, WatchStargatesSourceStatus,
};
use super::*;
use crate::auth::TokenProvider;
use crate::client::tests::{Echo, Peer, SERVER_NAME, TestStargate, v2_ack, within};
use crate::client::{
    BackoffConfig, ConnectedStargates, ControlContext, ControlStreamHook, ReplicaStatus,
    TunnelClient,
};
use crate::control::tests::{Acceptor, Rules, TestLoad, declaration, member_of, wait_until};
use crate::control::{MemberState, RelayRole};
use crate::wire::HandshakeAck;

// ---------------------------------------------------------------------------------------------
// The frozen v2 frame (nvcf `crates/proto/src/watch_stargates_contract.rs`).

/// The v2 response nvcf's contract test encodes, field for field.
fn frozen_response() -> WatchStargatesResponse {
    WatchStargatesResponse {
        stargates: vec![
            StargateInfo {
                stargate_id: "sg-a-0".to_string(),
                advertise_addr: "sg-a-0.region-a.example:50071".to_string(),
                http_advertise_addr: String::new(),
                grpc_pylon_dial_addr: "https://grpc.region-a.example:443".to_string(),
                region: "region-a".to_string(),
                sni_name: "sg-a-0.region-a.example".to_string(),
                ingress_address: "quic.region-a.example:50072".to_string(),
                state: StargateReplicaState::Ready as i32,
            },
            StargateInfo {
                stargate_id: "sg-b-0".to_string(),
                advertise_addr: "sg-b-0.region-b.example:50071".to_string(),
                region: "region-b".to_string(),
                sni_name: "sg-b-0.region-b.example".to_string(),
                ingress_address: "quic.region-b.example:50072".to_string(),
                state: StargateReplicaState::Draining as i32,
                ..Default::default()
            },
        ],
        watch_stargate_urls: Vec::new(),
        version: WATCH_STARGATES_VERSION,
        region: "region-a".to_string(),
        remote_sources: vec![
            WatchStargatesSourceStatus {
                region: "region-b".to_string(),
                since_unix_ms: 1_800_000_000_000,
                state: WatchStargatesSourceState::Stale as i32,
            },
            WatchStargatesSourceStatus {
                region: "region-c".to_string(),
                since_unix_ms: 0,
                state: WatchStargatesSourceState::Pending as i32,
            },
        ],
        local_source: Some(WatchStargatesSourceStatus {
            region: "region-a".to_string(),
            since_unix_ms: 1_799_999_000_000,
            state: WatchStargatesSourceState::Live as i32,
        }),
    }
}

/// nvcf's `V2_WATCH`, copied byte for byte: the frozen v2 frame.
const FROZEN_V2_FRAME: &str = concat!(
    "0a8c010a0673672d612d30121d73672d612d302e726567696f6e2d612e6578616d706c653a353030",
    "3731222168747470733a2f2f677270632e726567696f6e2d612e6578616d706c653a3434332a0872",
    "6567696f6e2d61321773672d612d302e726567696f6e2d612e6578616d706c653a1b717569632e72",
    "6567696f6e2d612e6578616d706c653a353030373240020a690a0673672d622d30121d73672d622d",
    "302e726567696f6e2d622e6578616d706c653a35303037312a08726567696f6e2d62321773672d62",
    "2d302e726567696f6e2d622e6578616d706c653a1b717569632e726567696f6e2d622e6578616d70",
    "6c653a3530303732400318022208726567696f6e2d612a130a08726567696f6e2d621880a0f1c2b1",
    "3420022a0c0a08726567696f6e2d63200332130a08726567696f6e2d6118c09bb4c2b1342001",
);

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
        .collect()
}

// D-DSC-06 (SRD DSC-13, SVC-04): the stubs read and write Stargate's frozen v2 frame.
#[test]
fn the_frozen_v2_frame_decodes_and_encodes_unchanged() {
    let frame = hex_bytes(FROZEN_V2_FRAME);
    let decoded = WatchStargatesResponse::decode(frame.as_slice()).unwrap();
    assert_eq!(decoded, frozen_response());
    assert_eq!(decoded.encode_to_vec(), frame, "the v2 wire changed");

    // Through the reader rule: region-a is live, region-b stale (its draining replica is
    // listed and kept), region-c pending.
    let mut list = ReplicaList::default();
    assert_eq!(
        list.apply_v2(decoded, DEFAULT_MAX_REPLICAS),
        Default::default()
    );
    let replicas: Vec<_> = list
        .replicas()
        .map(|replica| (replica.key.id.as_str(), replica.state))
        .collect();
    assert_eq!(
        replicas,
        [
            ("sg-a-0", ReplicaState::Ready),
            ("sg-b-0", ReplicaState::Draining)
        ]
    );
    assert_eq!(list.sources()["region-b"], SourceState::Stale);
    assert_eq!(list.sources()["region-c"], SourceState::Pending);
}

// D-DSC-06 (SRD DSC-13, SVC-04): the enum values, the request and the gRPC path are Stargate's.
#[test]
fn enum_values_request_and_service_are_stargates() {
    assert_eq!(WatchStargatesScope::Environment as i32, 0);
    assert_eq!(WatchStargatesScope::Region as i32, 1);
    assert_eq!(WatchStargatesScope::Replica as i32, 2);
    assert_eq!(StargateReplicaState::Unspecified as i32, 0);
    assert_eq!(StargateReplicaState::Warming as i32, 1);
    assert_eq!(StargateReplicaState::Ready as i32, 2);
    assert_eq!(StargateReplicaState::Draining as i32, 3);
    assert_eq!(WatchStargatesSourceState::Unspecified as i32, 0);
    assert_eq!(WatchStargatesSourceState::Live as i32, 1);
    assert_eq!(WatchStargatesSourceState::Stale as i32, 2);
    assert_eq!(WatchStargatesSourceState::Pending as i32, 3);
    assert_eq!(
        <StargateControlPlaneServer<Seed> as NamedService>::NAME,
        "stargate.StargateControlPlane"
    );
    // version = 2 (field 1); scope ENVIRONMENT is the default (0), so it is not on the wire.
    let request = WatchStargatesRequest {
        version: WATCH_STARGATES_VERSION,
        scope: WatchStargatesScope::Environment as i32,
    };
    assert_eq!(request.encode_to_vec(), [0x08, 0x02]);
}

// ---------------------------------------------------------------------------------------------
// The seed: an in-process WatchStargates server.

#[derive(Debug, Clone, PartialEq, Eq)]
struct SeenRequest {
    version: u32,
    scope: i32,
    authorization: Option<String>,
}

#[derive(Default)]
struct SeedState {
    requests: Vec<SeenRequest>,
    refusals: VecDeque<Status>,
    /// New streams send nothing.
    silent: bool,
    /// New streams end after their first list.
    one_list: bool,
    /// How long a new stream waits before its response headers.
    delay: Option<Duration>,
}

#[derive(Clone)]
struct Seed {
    state: Arc<Mutex<SeedState>>,
    list: watch::Sender<Option<WatchStargatesResponse>>,
    /// Bumped to end every open stream.
    epoch: watch::Sender<u64>,
}

#[tonic::async_trait]
impl StargateControlPlane for Seed {
    type WatchStargatesStream = ReceiverStream<Result<WatchStargatesResponse, Status>>;

    async fn watch_stargates(
        &self,
        request: Request<WatchStargatesRequest>,
    ) -> Result<Response<Self::WatchStargatesStream>, Status> {
        let authorization = request
            .metadata()
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = request.into_inner();
        let (silent, one_list, delay) = {
            let mut state = self.state.lock().unwrap();
            state.requests.push(SeenRequest {
                version: body.version,
                scope: body.scope,
                authorization,
            });
            if let Some(status) = state.refusals.pop_front() {
                return Err(status);
            }
            (state.silent, state.one_list, state.delay)
        };
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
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
                            && !silent
                            && (sender.send(Ok(response)).await.is_err() || one_list)
                        {
                            return;
                        }
                    }
                    _ = epoch.changed() => return,
                    () = sender.closed() => return,
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(receiver)))
    }
}

struct TestSeed {
    url: String,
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
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seed = Seed {
            state: Arc::new(Mutex::new(SeedState::default())),
            list: watch::Sender::new(None),
            epoch: watch::Sender::new(0),
        };
        let stop = CancellationToken::new();
        let service = StargateControlPlaneServer::new(seed.clone());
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

    fn publish(&self, response: WatchStargatesResponse) {
        self.seed.list.send_replace(Some(response));
    }

    fn end_streams(&self) {
        self.seed.epoch.send_modify(|epoch| *epoch += 1);
    }

    fn refuse(&self, statuses: impl IntoIterator<Item = Status>) {
        self.seed.state.lock().unwrap().refusals.extend(statuses);
    }

    fn set(&self, update: impl FnOnce(&mut SeedState)) {
        update(&mut self.seed.state.lock().unwrap());
    }

    fn requests(&self) -> Vec<SeenRequest> {
        self.seed.state.lock().unwrap().requests.clone()
    }
}

// ---------------------------------------------------------------------------------------------
// Listed replicas: test Stargates that accept every tunnel.

/// A listed Stargate replica: accepts every connection, answers the handshake with its ID and,
/// with the relay, the control stream.
struct FakeReplica {
    id: String,
    addr: SocketAddr,
    stargate: TestStargate,
    connections: Arc<AtomicUsize>,
    /// When each handshake was answered.
    handshakes: Arc<Mutex<Vec<Instant>>>,
    peers: Arc<Mutex<Vec<quinn::Connection>>>,
    acceptors: Arc<Mutex<Vec<Acceptor>>>,
    accepting: tokio::task::JoinHandle<()>,
}

impl Drop for FakeReplica {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}

impl FakeReplica {
    fn start(id: &str, relay: bool) -> Self {
        Self::start_with(id, relay.then(Rules::default))
    }

    /// With `rules`, the control stream is answered under them; without, none is expected.
    fn start_with(id: &str, relay: Option<Rules>) -> Self {
        let ack = HandshakeAck {
            stargate_id: Some(id.to_owned()),
            ..v2_ack()
        };
        Self::start_answering(id, relay, ack)
    }

    /// Refuses every tunnel handshake with `reason`, as Stargate does a pool token it does not
    /// accept (`authentication failed`).
    fn start_refusing(id: &str, reason: &str) -> Self {
        let nack = HandshakeAck {
            accepted: false,
            reason: reason.to_owned(),
            ..HandshakeAck::default()
        };
        Self::start_answering(id, None, nack)
    }

    fn start_answering(id: &str, relay: Option<Rules>, ack: HandshakeAck) -> Self {
        let stargate = TestStargate::start();
        let addr = stargate.addr();
        let connections = Arc::new(AtomicUsize::new(0));
        let handshakes = Arc::new(Mutex::new(Vec::new()));
        let peers = Arc::new(Mutex::new(Vec::new()));
        let acceptors = Arc::new(Mutex::new(Vec::new()));
        let endpoint = stargate.endpoint.clone();
        let accepting = tokio::spawn({
            let connections = connections.clone();
            let handshakes = handshakes.clone();
            let peers = peers.clone();
            let acceptors = acceptors.clone();
            async move {
                while let Some(incoming) = endpoint.accept().await {
                    let Ok(connection) = incoming.await else {
                        continue;
                    };
                    let peer = Peer { connection };
                    let handshake = peer.answer(ack.clone()).await;
                    connections.fetch_add(1, Ordering::SeqCst);
                    handshakes.lock().unwrap().push(Instant::now());
                    peers.lock().unwrap().push(peer.connection.clone());
                    if let Some(rules) = &relay {
                        let acceptor = Acceptor::accept_with(peer, handshake, rules.clone()).await;
                        acceptors.lock().unwrap().push(acceptor);
                    }
                }
            }
        });
        Self {
            id: id.to_owned(),
            addr,
            stargate,
            connections,
            handshakes,
            peers,
            acceptors,
            accepting,
        }
    }

    fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// Connections the client has not closed.
    fn open(&self) -> usize {
        self.peers
            .lock()
            .unwrap()
            .iter()
            .filter(|connection| connection.close_reason().is_none())
            .count()
    }

    /// This replica as a list entry.
    fn info(&self, region: &str, state: StargateReplicaState) -> StargateInfo {
        StargateInfo {
            stargate_id: self.id.clone(),
            advertise_addr: format!("{SERVER_NAME}:50071"),
            region: region.to_owned(),
            sni_name: SERVER_NAME.to_owned(),
            ingress_address: self.addr.to_string(),
            state: state as i32,
            ..StargateInfo::default()
        }
    }

    fn go_away(&self) {
        let acceptors = self.acceptors.lock().unwrap();
        acceptors
            .last()
            .expect("a control stream")
            .go_away(crate::control::tests::now_unix_ms() + 5_000);
    }
}

fn source(region: &str, state: WatchStargatesSourceState) -> WatchStargatesSourceStatus {
    WatchStargatesSourceStatus {
        region: region.to_owned(),
        since_unix_ms: 1,
        state: state as i32,
    }
}

/// A v2 environment list answered by a replica of region `east` whose DNS is live.
fn environment(
    replicas: Vec<StargateInfo>,
    remote: &[(&str, WatchStargatesSourceState)],
) -> WatchStargatesResponse {
    WatchStargatesResponse {
        stargates: replicas,
        version: WATCH_STARGATES_VERSION,
        region: "east".to_owned(),
        remote_sources: remote
            .iter()
            .map(|(region, state)| source(region, *state))
            .collect(),
        local_source: Some(source("east", WatchStargatesSourceState::Live)),
        ..WatchStargatesResponse::default()
    }
}

fn discovery_config(seed: &TestSeed) -> DiscoveryConfig {
    let mut config = DiscoveryConfig::new(seed.url.clone());
    config.token = Some(TokenProvider::Static("discovery-token".to_owned()));
    config.heartbeat = Duration::from_millis(300);
    config.idle_timeout = Duration::from_millis(900);
    config.open_timeout = Duration::from_secs(3);
    config.backoff = BackoffConfig {
        initial: Duration::from_millis(50),
        max: Duration::from_millis(400),
        reset_after: Duration::from_secs(60),
    };
    config
}

/// The follower, its tunnel set (from a client of the first fake's configuration), and the
/// tasks running them.
struct Running {
    discovery: Discovery,
    tunnels: TunnelSet<Echo>,
    shutdown: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Running {
    fn start(discovery: Discovery, tunnels: TunnelSet<Echo>) -> Self {
        let shutdown = CancellationToken::new();
        let tasks = vec![
            tokio::spawn({
                let discovery = discovery.clone();
                let shutdown = shutdown.clone();
                async move { discovery.run(shutdown).await }
            }),
            tokio::spawn({
                let tunnels = tunnels.clone();
                let shutdown = shutdown.clone();
                async move { tunnels.run(shutdown).await }
            }),
        ];
        Self {
            discovery,
            tunnels,
            shutdown,
            tasks,
        }
    }

    async fn stop(self) {
        self.shutdown.cancel();
        for task in self.tasks {
            within(task).await.unwrap();
        }
        assert_eq!(self.discovery.status(), DiscoveryStatus::Stopped);
        assert!(self.tunnels.status().is_empty());
    }

    fn state(&self, id: &str) -> Option<TunnelState> {
        self.tunnels
            .status()
            .into_iter()
            .find(|(key, _)| key.id == id)
            .map(|(_, state)| state)
    }

    fn connected(&self, id: &str) -> bool {
        matches!(
            self.state(id),
            Some(TunnelState::Running(ReplicaStatus::Connected(_)))
        )
    }

    fn ids(&self) -> Vec<String> {
        self.discovery
            .list()
            .replicas()
            .map(|replica| replica.key.id.clone())
            .collect()
    }
}

fn client(fake: &FakeReplica) -> TunnelClient<Echo> {
    TunnelClient::new(fake.stargate.config(), Echo).unwrap()
}

fn start(seed: &TestSeed, client: TunnelClient<Echo>) -> Running {
    let discovery = Discovery::new(discovery_config(seed)).unwrap();
    let tunnels = TunnelSet::new(client, discovery.subscribe());
    Running::start(discovery, tunnels)
}

// ---------------------------------------------------------------------------------------------
// The follower.

// D-DSC-06 (SRD DSC-13), D-SEC-03 (SRD PSA-02, PSA-06): the request is v2 with scope
// ENVIRONMENT and the pool's token, read again for every connection.
#[tokio::test]
async fn the_request_is_v2_environment_with_a_fresh_token() {
    let seed = TestSeed::start().await;
    seed.publish(environment(Vec::new(), &[]));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("token");
    std::fs::write(&path, "first\n").unwrap();
    let mut config = discovery_config(&seed);
    config.token = Some(TokenProvider::File(path.clone()));
    let discovery = Discovery::new(config).unwrap();
    assert_eq!(discovery.status(), DiscoveryStatus::Idle);
    let shutdown = CancellationToken::new();
    let task = tokio::spawn({
        let discovery = discovery.clone();
        let shutdown = shutdown.clone();
        async move { discovery.run(shutdown).await }
    });

    let watching = discovery.clone();
    wait_until("the first list", move || {
        watching.status() == DiscoveryStatus::Live { version: 2 }
    })
    .await;
    assert_eq!(
        seed.requests(),
        [SeenRequest {
            version: 2,
            scope: WatchStargatesScope::Environment as i32,
            authorization: Some("Bearer first".to_owned()),
        }]
    );

    std::fs::write(&path, "second\n").unwrap();
    seed.end_streams();
    let reconnected = || seed.requests().len() == 2;
    wait_until("a reconnect", reconnected).await;
    assert_eq!(
        seed.requests()[1].authorization.as_deref(),
        Some("Bearer second")
    );
    shutdown.cancel();
    within(task).await.unwrap();
    assert_eq!(discovery.status(), DiscoveryStatus::Stopped);
}

// D-DSC-04 (SRD DSC-09, RES-03): the contract's error codes end to end (each code's class is
// unit-tested in `follow`): PERMISSION_DENIED is a refusal, UNAUTHENTICATED an outage after which
// the token is presented again; both keep the list and the tunnel, and each counts as a failure.
#[tokio::test]
async fn error_codes_are_mapped_and_keep_the_list() {
    let seed = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", false);
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    let mut config = discovery_config(&seed);
    // Long enough for each status to be seen under load.
    config.backoff.initial = Duration::from_millis(500);
    config.backoff.max = Duration::from_secs(1);
    let discovery = Discovery::new(config).unwrap();
    let tunnels = TunnelSet::new(client(&fake), discovery.subscribe());
    let running = Running::start(discovery, tunnels);
    let check = &running;
    wait_until("the tunnel", || check.connected("east/sg-0")).await;

    seed.refuse([
        Status::permission_denied("identity holds no right"),
        Status::unauthenticated("token expired"),
    ]);
    seed.end_streams();
    let refused = |status: &DiscoveryStatus| {
        matches!(status, DiscoveryStatus::Refused { attempt: 2, reason, .. }
            if reason.contains("PermissionDenied: identity holds no right"))
    };
    wait_until("PERMISSION_DENIED as a refusal", || {
        refused(&check.discovery.status())
    })
    .await;
    let unauthenticated = |status: &DiscoveryStatus| {
        matches!(status, DiscoveryStatus::Unavailable { attempt: 3, reason, .. }
            if reason.contains("Unauthenticated: token expired"))
    };
    wait_until("UNAUTHENTICATED as an outage", || {
        unauthenticated(&check.discovery.status())
    })
    .await;
    assert_eq!(running.ids(), ["east/sg-0"], "the list stays");
    assert!(running.connected("east/sg-0"), "the tunnel stays");
    wait_until("the seed back", || {
        check.discovery.status() == DiscoveryStatus::Live { version: 2 }
    })
    .await;
    let requests = seed.requests();
    assert_eq!(requests.len(), 4, "{requests:?}");
    assert!(
        requests
            .iter()
            .all(|request| request.authorization.as_deref() == Some("Bearer discovery-token")),
        "every request, the one after UNAUTHENTICATED too, carries the token"
    );
    assert_eq!(fake.connections(), 1, "the tunnel was never redialed");
    running.stop().await;
}

// D-DSC-04 (SRD DSC-09, RES-03): the seed goes silent, then away: the list and every tunnel
// stay, nothing expires, and the follower reconnects with backoff.
#[tokio::test]
async fn a_seed_outage_keeps_the_list_and_the_tunnels() {
    let seed = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", false);
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    let running = start(&seed, client(&fake));
    let check = &running;
    wait_until("the tunnel", || check.connected("east/sg-0")).await;

    // Silence: a stream that sends nothing for the idle timeout is unavailable.
    seed.set(|state| state.silent = true);
    seed.end_streams();
    let discovery = running.discovery.clone();
    wait_until("silence to count as an outage", move || {
        let status = discovery.status();
        matches!(&status, DiscoveryStatus::Unavailable { reason, .. } if reason.contains("idle"))
    })
    .await;

    // Away: every request is refused with UNAVAILABLE for a while.
    seed.set(|state| state.silent = false);
    seed.refuse((0..6).map(|_| Status::unavailable("no ready pod")));
    seed.end_streams();
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    assert_eq!(running.ids(), ["east/sg-0"], "the last list stays");
    assert!(running.connected("east/sg-0"), "the tunnel stays");
    assert_eq!(fake.connections(), 1);
    assert_eq!(fake.open(), 1);

    let discovery = running.discovery.clone();
    wait_until("the seed back", move || {
        discovery.status() == DiscoveryStatus::Live { version: 2 }
    })
    .await;
    running.stop().await;
}

// D-DSC-03 (SRD RES-07): the backoff resets only after a stream stayed up for a heartbeat, so a
// seed that answers once and closes is not redialed at the shortest delay every time.
#[tokio::test]
async fn the_backoff_resets_only_after_a_heartbeat() {
    let seed = TestSeed::start().await;
    seed.publish(environment(Vec::new(), &[]));
    seed.set(|state| state.one_list = true);
    let discovery = Discovery::new(discovery_config(&seed)).unwrap();
    let shutdown = CancellationToken::new();
    let task = tokio::spawn({
        let discovery = discovery.clone();
        let shutdown = shutdown.clone();
        async move { discovery.run(shutdown).await }
    });
    let watching = discovery.clone();
    wait_until("three short streams", move || {
        matches!(watching.status(), DiscoveryStatus::Unavailable { attempt, .. } if attempt >= 3)
    })
    .await;

    // A stream that lasts past the heartbeat resets the schedule.
    seed.set(|state| state.one_list = false);
    let watching = discovery.clone();
    wait_until("a lasting stream", move || {
        watching.status() == DiscoveryStatus::Live { version: 2 }
    })
    .await;
    // A list after the heartbeat (Stargate repeats its list every heartbeat).
    tokio::time::sleep(Duration::from_millis(400)).await;
    seed.publish(environment(Vec::new(), &[]));
    tokio::time::sleep(Duration::from_millis(100)).await;
    seed.end_streams();
    let watching = discovery.clone();
    wait_until("the next outage", move || {
        matches!(watching.status(), DiscoveryStatus::Unavailable { .. })
    })
    .await;
    let DiscoveryStatus::Unavailable { attempt, .. } = discovery.status() else {
        unreachable!();
    };
    assert_eq!(attempt, 1, "the schedule started over");
    shutdown.cancel();
    within(task).await.unwrap();
}

// D-DSC-03 (SRD RES-07): the heartbeat that resets the backoff counts from when the stream
// opened: a stream that took longer than a heartbeat to open and then ended at once does not reset
// it.
#[tokio::test]
async fn the_backoff_reset_does_not_count_the_time_to_open() {
    let seed = TestSeed::start().await;
    seed.publish(environment(Vec::new(), &[]));
    seed.set(|state| {
        state.one_list = true;
        state.delay = Some(Duration::from_millis(500));
    });
    let discovery = Discovery::new(discovery_config(&seed)).unwrap();
    let shutdown = CancellationToken::new();
    let task = tokio::spawn({
        let discovery = discovery.clone();
        let shutdown = shutdown.clone();
        async move { discovery.run(shutdown).await }
    });
    let watching = discovery.clone();
    wait_until("three slow, short streams in a row", move || {
        matches!(watching.status(), DiscoveryStatus::Unavailable { attempt, .. } if attempt >= 3)
    })
    .await;
    shutdown.cancel();
    within(task).await.unwrap();
}

// D-DSC-06 (SRD DSC-13, SVC-04): a version-0 answer is a v1 server: its replicas serve, its
// `watch_stargate_urls` are followed with v1 requests, and v1 replicas are dialed at the
// configured ingress with their advertised host as SNI. A later v2 answer replaces it all.
#[tokio::test]
async fn a_v1_seed_is_followed_as_v1() {
    let seed = TestSeed::start().await;
    let remote = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", false);
    let v1 = |id: &str| StargateInfo {
        stargate_id: id.to_owned(),
        advertise_addr: format!("{SERVER_NAME}:50071"),
        ..StargateInfo::default()
    };
    seed.publish(WatchStargatesResponse {
        stargates: vec![v1("sg-0")],
        watch_stargate_urls: vec![remote.url.clone()],
        ..WatchStargatesResponse::default()
    });
    remote.publish(WatchStargatesResponse {
        stargates: vec![v1("sg-remote-0")],
        ..WatchStargatesResponse::default()
    });
    let mut config = discovery_config(&seed);
    config.v1_ingress_address = Some(fake.addr.to_string());
    let discovery = Discovery::new(config).unwrap();
    let tunnels = TunnelSet::new(client(&fake), discovery.subscribe());
    let running = Running::start(discovery, tunnels);

    let check = &running;
    wait_until("both v1 lists", || check.ids() == ["sg-0", "sg-remote-0"]).await;
    assert_eq!(running.discovery.list().version(), Some(0));
    assert_eq!(
        running.discovery.status(),
        DiscoveryStatus::Live { version: 0 }
    );
    assert_eq!(remote.requests()[0].version, 0, "a v1 request to a v1 URL");
    wait_until("both dialed", || {
        running.connected("sg-0") && running.connected("sg-remote-0")
    })
    .await;
    assert_eq!(fake.connections(), 2, "both at the configured ingress");

    // An outage of the remote URL keeps its set.
    remote.refuse((0..20).map(|_| Status::unavailable("down")));
    remote.end_streams();
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(running.ids(), ["sg-0", "sg-remote-0"]);

    // The seed upgrades: the v2 list replaces the v1 one, and the remote URL is no longer read.
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    wait_until("the v2 list", || check.ids() == ["east/sg-0"]).await;
    assert_eq!(running.discovery.list().version(), Some(2));
    let requests = remote.requests().len();
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(
        remote.requests().len(),
        requests,
        "the v1 URL is no longer followed"
    );
    wait_until("the v1 tunnels drained", || fake.open() == 1).await;

    // A v1 answer after v2 changes nothing.
    seed.publish(WatchStargatesResponse {
        stargates: vec![v1("sg-0")],
        ..WatchStargatesResponse::default()
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(running.ids(), ["east/sg-0"]);
    running.stop().await;
}

// ---------------------------------------------------------------------------------------------
// The tunnel set.

// D-DSC-03 (SRD PRL-05, RES-07), D-DSC-01 (SRD DSC-08): every listed replica that is not
// draining is dialed at once, warming ones included, at its ingress with its SNI name; a
// draining one is not.
#[tokio::test]
async fn listed_replicas_are_dialed_and_draining_ones_are_not() {
    let seed = TestSeed::start().await;
    let warming = FakeReplica::start("east/sg-0", false);
    let ready = FakeReplica::start("east/sg-1", false);
    let unspecified = FakeReplica::start("east/sg-2", false);
    let draining = FakeReplica::start("east/sg-3", false);
    let published = Instant::now();
    seed.publish(environment(
        vec![
            warming.info("east", StargateReplicaState::Warming),
            ready.info("east", StargateReplicaState::Ready),
            unspecified.info("east", StargateReplicaState::Unspecified),
            draining.info("east", StargateReplicaState::Draining),
        ],
        &[],
    ));
    let running = start(&seed, client(&warming));
    let check = &running;
    wait_until("three tunnels", || {
        ["east/sg-0", "east/sg-1", "east/sg-2"]
            .iter()
            .all(|id| check.connected(id))
    })
    .await;
    assert!(
        published.elapsed() < Duration::from_secs(10),
        "dialed within 10 s"
    );
    for fake in [&warming, &ready, &unspecified] {
        assert_eq!(fake.connections(), 1);
    }
    assert_eq!(draining.connections(), 0);
    assert_eq!(
        running.state("east/sg-3"),
        Some(TunnelState::NotDialed {
            reason: "the replica is draining".to_owned()
        })
    );
    running.stop().await;
    wait_until("shutdown to drain every tunnel", || {
        [&warming, &ready, &unspecified]
            .iter()
            .all(|fake| fake.open() == 0)
    })
    .await;
}

// D-DSC-03 (SRD PRL-05, RES-07): a replica added to the list is dialed; one removed has its
// tunnel drained; one that turns DRAINING too.
#[tokio::test]
async fn added_removed_and_draining_replicas() {
    let seed = TestSeed::start().await;
    let a = FakeReplica::start("east/sg-0", false);
    let b = FakeReplica::start("east/sg-1", false);
    let c = FakeReplica::start("east/sg-2", false);
    seed.publish(environment(
        vec![
            a.info("east", StargateReplicaState::Ready),
            b.info("east", StargateReplicaState::Ready),
        ],
        &[],
    ));
    let running = start(&seed, client(&a));
    let check = &running;
    wait_until("a and b", || {
        check.connected("east/sg-0") && check.connected("east/sg-1")
    })
    .await;

    seed.publish(environment(
        vec![
            a.info("east", StargateReplicaState::Ready),
            c.info("east", StargateReplicaState::Warming),
        ],
        &[],
    ));
    wait_until("c dialed, b drained", || {
        check.connected("east/sg-2") && b.open() == 0 && check.state("east/sg-1").is_none()
    })
    .await;
    assert_eq!(b.connections(), 1);

    seed.publish(environment(
        vec![
            a.info("east", StargateReplicaState::Draining),
            c.info("east", StargateReplicaState::Ready),
        ],
        &[],
    ));
    wait_until("a drained", || a.open() == 0).await;
    wait_until("a not dialed", || {
        matches!(
            check.state("east/sg-0"),
            Some(TunnelState::NotDialed { .. })
        )
    })
    .await;
    assert_eq!(a.connections(), 1, "no new tunnel to a draining replica");
    assert!(running.connected("east/sg-2"));
    running.stop().await;
}

// D-DSC-04 (SRD DSC-09, RES-03): a region whose sources are stale or pending keeps its replicas
// and their tunnels; only a live source of the region removes one.
#[tokio::test]
async fn a_region_without_a_live_source_keeps_its_replicas() {
    let seed = TestSeed::start().await;
    let east = FakeReplica::start("east/sg-0", false);
    let west = FakeReplica::start("west/sg-0", false);
    let both = vec![
        east.info("east", StargateReplicaState::Ready),
        west.info("west", StargateReplicaState::Ready),
    ];
    seed.publish(environment(
        both.clone(),
        &[("west", WatchStargatesSourceState::Live)],
    ));
    let running = start(&seed, client(&east));
    let check = &running;
    wait_until("both regions", || {
        check.connected("east/sg-0") && check.connected("west/sg-0")
    })
    .await;

    let only_east = vec![east.info("east", StargateReplicaState::Ready)];
    for state in [
        WatchStargatesSourceState::Stale,
        WatchStargatesSourceState::Pending,
        WatchStargatesSourceState::Unspecified,
    ] {
        seed.publish(environment(only_east.clone(), &[("west", state)]));
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(running.ids(), ["east/sg-0", "west/sg-0"], "{state:?}");
        assert!(running.connected("west/sg-0"), "{state:?}");
    }
    assert_eq!(west.connections(), 1);

    seed.publish(environment(
        only_east,
        &[("west", WatchStargatesSourceState::Live)],
    ));
    wait_until("west dropped by its live source", || west.open() == 0).await;
    assert_eq!(running.ids(), ["east/sg-0"]);
    running.stop().await;
}

// D-DSC-01 (SRD DSC-01): an ID listed for two regions (a misconfiguration) is dialed once, in
// the first region; the other entry is listed but not dialed until the first one leaves.
#[tokio::test]
async fn an_id_listed_for_two_regions_is_dialed_once() {
    let seed = TestSeed::start().await;
    let east = FakeReplica::start("sg-0", false);
    let west = FakeReplica::start("sg-0", false);
    seed.publish(environment(
        vec![
            east.info("east", StargateReplicaState::Ready),
            west.info("west", StargateReplicaState::Ready),
        ],
        &[("west", WatchStargatesSourceState::Live)],
    ));
    let running = start(&seed, client(&east));
    let east_key = ReplicaKey {
        region: "east".to_owned(),
        id: "sg-0".to_owned(),
    };
    let west_key = ReplicaKey {
        region: "west".to_owned(),
        id: "sg-0".to_owned(),
    };
    let check = &running;
    wait_until("east dialed", || {
        matches!(
            check.tunnels.status().get(&east_key),
            Some(TunnelState::Running(ReplicaStatus::Connected(_)))
        )
    })
    .await;
    let west_state = running.tunnels.status().get(&west_key).cloned();
    assert!(
        matches!(&west_state, Some(TunnelState::NotDialed { reason }) if reason.contains("also listed")),
        "{west_state:?}"
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(west.connections(), 0);
    assert_eq!(running.discovery.list().len(), 2, "both stay listed");

    // East leaves: west is dialed once east's tunnel is gone.
    seed.publish(environment(
        vec![west.info("west", StargateReplicaState::Ready)],
        &[("west", WatchStargatesSourceState::Live)],
    ));
    wait_until("west dialed", || {
        matches!(
            check.tunnels.status().get(&west_key),
            Some(TunnelState::Running(ReplicaStatus::Connected(_)))
        )
    })
    .await;
    assert_eq!(east.open(), 0);
    assert_eq!(west.connections(), 1);
    running.stop().await;
}

/// A control-stream hook that panics on the given connections (counted from 1). Its `run` is
/// called inside the replica tunnel's own task, so a panic there ends the tunnel task: the fault
/// `TunnelSet` must restart with a backoff.
struct PanickingHook {
    calls: AtomicUsize,
    panic_on: Vec<usize>,
}

impl ControlStreamHook for PanickingHook {
    fn run(&self, _control: ControlContext) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        assert!(
            !self.panic_on.contains(&call),
            "injected fault in the control hook, connection {call}"
        );
        Box::pin(async {})
    }
}

/// A client whose control hook panics on `panic_on`, with `backoff`.
fn panicking_client(
    fake: &FakeReplica,
    backoff: BackoffConfig,
    panic_on: Vec<usize>,
) -> TunnelClient<Echo> {
    let mut config = fake.stargate.config();
    config.backoff = backoff;
    TunnelClient::new(config, Echo)
        .unwrap()
        .with_control_hook(Arc::new(PanickingHook {
            calls: AtomicUsize::new(0),
            panic_on,
        }))
}

// D-DSC-03 (SRD PRL-05, RES-07), D-PXY-01 (SRD RES-07): a tunnel task that panics is started again
// after a per-replica jittered backoff that doubles up to its cap (here 200-400 ms, 400-800 ms,
// then 400-800 ms at the 800 ms cap), not at once; meanwhile its state is `Restarting` with the
// panic message.
#[tokio::test]
async fn a_panicking_tunnel_is_restarted_with_backoff() {
    let seed = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", false);
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    let backoff = BackoffConfig {
        initial: Duration::from_millis(200),
        max: Duration::from_millis(800),
        reset_after: Duration::from_secs(60),
    };
    let running = start(&seed, panicking_client(&fake, backoff, vec![1, 2, 3]));
    let check = &running;
    wait_until("a restart after the first panic", || {
        matches!(
            check.state("east/sg-0"),
            Some(TunnelState::Restarting { reason, .. })
                if reason.contains("injected fault in the control hook")
        )
    })
    .await;
    wait_until("the tunnel up after three panics", || {
        check.connected("east/sg-0")
    })
    .await;
    let handshakes = fake.handshakes.lock().unwrap().clone();
    assert_eq!(handshakes.len(), 4, "one connection per start");
    let gaps: Vec<Duration> = handshakes
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    for (gap, floor) in gaps.iter().zip([200, 400, 400]) {
        assert!(
            *gap >= Duration::from_millis(floor),
            "restarts back off: {gaps:?}"
        );
    }
    running.stop().await;
}

// D-DSC-03 (SRD RES-07): the restart backoff starts over once a tunnel ran for `reset_after`: a
// tunnel that served for a while and then panics is restarted at the first delay, not after the
// doubled one its earlier panics reached.
#[tokio::test]
async fn the_restart_backoff_resets_after_a_long_run() {
    let seed = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", false);
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    // Without a reset, the fourth restart would wait 2.4 to 4.8 s; with it, 0.3 to 0.6 s.
    let backoff = BackoffConfig {
        initial: Duration::from_millis(300),
        max: Duration::from_secs(10),
        reset_after: Duration::from_millis(500),
    };
    // Connections 1 to 3 panic; 4 serves; the fake then closes it, the tunnel redials, and
    // connection 5 panics.
    let running = start(&seed, panicking_client(&fake, backoff, vec![1, 2, 3, 5]));
    let check = &running;
    wait_until("the tunnel up after three panics", || {
        check.connected("east/sg-0")
    })
    .await;
    tokio::time::sleep(Duration::from_millis(700)).await;
    fake.peers
        .lock()
        .unwrap()
        .last()
        .unwrap()
        .close(0u32.into(), b"closed by the test");
    wait_until("the restart after the fourth panic", || {
        matches!(
            check.state("east/sg-0"),
            Some(TunnelState::Restarting { .. })
        )
    })
    .await;
    let Some(TunnelState::Restarting { restart_in, reason }) = running.state("east/sg-0") else {
        unreachable!();
    };
    assert!(reason.contains("connection 5"), "{reason}");
    assert!(
        restart_in <= Duration::from_millis(600),
        "the backoff started over: {restart_in:?}"
    );
    wait_until("the tunnel up again", || check.connected("east/sg-0")).await;
    assert_eq!(fake.connections(), 6);
    running.stop().await;
}

/// A relay role and a client whose tunnels run it, against `fake`'s configuration.
fn relay(fake: &FakeReplica) -> (RelayRole, TunnelClient<Echo>) {
    let connected = ConnectedStargates::new();
    let role = RelayRole::builder(
        declaration(),
        Arc::new(TestLoad::default()),
        connected.clone(),
    )
    .build()
    .unwrap();
    let client = TunnelClient::new(fake.stargate.config(), Echo)
        .unwrap()
        .with_connected_stargates(connected)
        .with_control_hook(role.hook());
    (role, client)
}

// D-SG-21 (SRD RES-08, DSC-03), D-DSC-03 (SRD PRL-05): after goAway the tunnel is not redialed
// by itself; the list decides: draining then serving again, or the hold passing while the list
// still shows the replica serving.
#[tokio::test]
async fn after_go_away_the_list_decides() {
    let seed = TestSeed::start().await;
    let fake = FakeReplica::start("east/sg-0", true);
    let ready = || environment(vec![fake.info("east", StargateReplicaState::Ready)], &[]);
    seed.publish(ready());
    let (role, client) = relay(&fake);
    let discovery = Discovery::new(discovery_config(&seed)).unwrap();
    let tunnels =
        TunnelSet::new(client, discovery.subscribe()).with_go_away_hold(Duration::from_secs(2));
    let running = Running::start(discovery, tunnels);
    let check = &running;
    let member = member_of("east/sg-0", MemberState::Member);
    wait_until("membership", || role.status() == member).await;

    fake.go_away();
    wait_until("gone away", || {
        check.state("east/sg-0") == Some(TunnelState::GoneAway)
    })
    .await;
    wait_until("the drained tunnel closed", || fake.open() == 0).await;
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(fake.connections(), 1, "not redialed by itself");

    // The list shows it draining, then serving again (a restarted replica): dialed.
    seed.publish(environment(
        vec![fake.info("east", StargateReplicaState::Draining)],
        &[],
    ));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(fake.connections(), 1);
    assert_eq!(running.state("east/sg-0"), Some(TunnelState::GoneAway));
    seed.publish(ready());
    wait_until("redialed", || fake.connections() == 2).await;
    wait_until("membership again", || role.status() == member).await;

    // goAway again, and the list keeps showing it serving: dialed when the hold passes.
    let gone_at = Instant::now();
    fake.go_away();
    wait_until("gone away again", || {
        check.state("east/sg-0") == Some(TunnelState::GoneAway)
    })
    .await;
    wait_until("redialed after the hold", || fake.connections() == 3).await;
    assert!(
        gone_at.elapsed() >= Duration::from_secs(2),
        "{:?}",
        gone_at.elapsed()
    );
    running.stop().await;
}

// D-PXY-05 (SRD PXY-08), D-DSC-03 (SRD PRL-05): the relay's status keeps no entry for a replica
// that is gone. An entry kept after its stream ended (here a permanent refusal, which outlives
// the stream) goes when the list drops the replica; so does the entry of a replica that died, and
// of one removed while serving.
#[tokio::test]
async fn relay_status_entries_go_with_their_replica() {
    const REFUSED: &str = "routing key is not the one declared for this pool";
    let seed = TestSeed::start().await;
    let refusing = FakeReplica::start_with(
        "east/sg-0",
        Some(Rules {
            routing_key: Some("another-key".to_owned()),
        }),
    );
    let serving = FakeReplica::start("east/sg-1", true);
    let crashing = FakeReplica::start("east/sg-2", true);
    seed.publish(environment(
        vec![
            refusing.info("east", StargateReplicaState::Ready),
            serving.info("east", StargateReplicaState::Ready),
            crashing.info("east", StargateReplicaState::Ready),
        ],
        &[],
    ));
    let (role, client) = relay(&serving);
    let running = start(&seed, client);
    let refused = MemberState::NotMember {
        reason: REFUSED.to_owned(),
    };
    let expected = {
        let mut expected = member_of("east/sg-0", refused.clone());
        expected.insert("east/sg-1".to_owned(), MemberState::Member);
        expected.insert("east/sg-2".to_owned(), MemberState::Member);
        expected
    };
    wait_until("one refusal, two members", || role.status() == expected).await;

    // The refusing replica leaves the list: its tunnel drains, the refusal would outlive the
    // stream, and the end of the tunnel removes it.
    seed.publish(environment(
        vec![
            serving.info("east", StargateReplicaState::Ready),
            crashing.info("east", StargateReplicaState::Ready),
        ],
        &[],
    ));
    wait_until("the refusal gone", || {
        !role.status().contains_key("east/sg-0")
    })
    .await;
    wait_until("its tunnel drained", || refusing.open() == 0).await;

    // `crashing` dies: its listener stops and its connections are lost. Whatever its entry
    // says while it is listed, it is never `Member`, and it goes with the list entry.
    crashing.accepting.abort();
    crashing.stargate.endpoint.close(0u32.into(), b"crashed");
    wait_until("the crashed replica no longer a member", || {
        role.status().get("east/sg-2") != Some(&MemberState::Member)
    })
    .await;
    seed.publish(environment(
        vec![serving.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    wait_until("only the serving replica", || {
        role.status() == member_of("east/sg-1", MemberState::Member)
    })
    .await;

    // The serving replica leaves too.
    seed.publish(environment(Vec::new(), &[]));
    wait_until("no entry left", || role.status().is_empty()).await;
    wait_until("its tunnel drained", || serving.open() == 0).await;
    running.stop().await;
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09, PSA-10): refusals of the pool's
// credential show in the relay's status, not only in the log. The seed refuses the token first
// (`UNAUTHENTICATED`): no replica is listed, and the seed's own entry says why, as
// `not_authorized`. Once it answers, the entry goes; a listed replica that refuses the tunnel
// handshake (`authentication failed`) is `NotMember` under its listed ID, within the attempt,
// beside the member; when it leaves the list, its entry goes too.
#[tokio::test]
async fn credential_refusals_of_the_seed_and_a_replica_are_statuses() {
    const NACK: &str = "authentication failed";
    let seed = TestSeed::start().await;
    let refusing = FakeReplica::start_refusing("east/sg-0", NACK);
    let serving = FakeReplica::start("east/sg-1", true);
    seed.refuse([Status::unauthenticated(NACK)]);
    let (role, client) = relay(&serving);
    let mut config = discovery_config(&seed);
    // Long enough for the seed's refusal to be seen under load.
    config.backoff.initial = Duration::from_millis(500);
    config.backoff.max = Duration::from_secs(1);
    let discovery = Discovery::new(config).unwrap();
    let tunnels = TunnelSet::new(client, discovery.subscribe());
    let running = Running::start(discovery, tunnels);

    let seed_refusal = member_of(
        SEED_STATUS_KEY,
        MemberState::NotMember {
            reason: format!("the pool token was not accepted (Unauthenticated: {NACK})"),
        },
    );
    wait_until("the seed's refusal", || role.status() == seed_refusal).await;
    assert_eq!(
        role.status()[SEED_STATUS_KEY].refusal_code(),
        Some(crate::control::REFUSAL_NOT_AUTHORIZED)
    );
    assert_eq!(refusing.connections() + serving.connections(), 0);

    // The seed answers: its entry goes, the replicas are dialed.
    seed.publish(environment(
        vec![
            refusing.info("east", StargateReplicaState::Ready),
            serving.info("east", StargateReplicaState::Ready),
        ],
        &[],
    ));
    let expected = {
        let mut expected = member_of(
            "east/sg-0",
            MemberState::NotMember {
                reason: NACK.to_owned(),
            },
        );
        expected.insert("east/sg-1".to_owned(), MemberState::Member);
        expected
    };
    wait_until("a refusal and a member", || role.status() == expected).await;
    assert_eq!(
        role.status()["east/sg-0"].refusal_code(),
        Some(crate::control::REFUSAL_NOT_AUTHORIZED)
    );

    // The refusing replica leaves the list: its entry goes with its tunnel.
    seed.publish(environment(
        vec![serving.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    wait_until("only the member", || {
        role.status() == member_of("east/sg-1", MemberState::Member)
    })
    .await;
    running.stop().await;
    assert!(role.status().is_empty());
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-DSC-04 (SRD DSC-09, RES-03): a seed that refuses the pool's
// token while a listed replica serves keeps the list and the tunnel; the refusal stays on the
// follower's status, and the relay's status holds that replica only: the seed is no Stargate
// replica, so it never counts in coverage while replicas are listed.
#[tokio::test]
async fn a_seed_refusal_is_no_relay_status_while_a_replica_is_listed() {
    let seed = TestSeed::start().await;
    let serving = FakeReplica::start("east/sg-0", true);
    seed.publish(environment(
        vec![serving.info("east", StargateReplicaState::Ready)],
        &[],
    ));
    let (role, client) = relay(&serving);
    let mut config = discovery_config(&seed);
    config.backoff.initial = Duration::from_millis(500);
    config.backoff.max = Duration::from_secs(1);
    let discovery = Discovery::new(config).unwrap();
    let tunnels = TunnelSet::new(client, discovery.subscribe());
    let running = Running::start(discovery, tunnels);
    let member = member_of("east/sg-0", MemberState::Member);
    wait_until("membership", || role.status() == member).await;

    seed.refuse((0..20).map(|_| Status::unauthenticated("authentication failed")));
    seed.end_streams();
    let check = &running;
    let refused = |status: &DiscoveryStatus| {
        matches!(status, DiscoveryStatus::Unavailable { reason, .. }
            if reason.starts_with("the pool token was not accepted"))
    };
    wait_until("the seed's refusal on the follower", || {
        refused(&check.discovery.status())
    })
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(role.status(), member, "only the listed replica");
    assert!(refused(&running.discovery.status()));
    assert_eq!(running.ids(), ["east/sg-0"], "the list stays");
    running.stop().await;
}

// D-PXY-13 (SRD PXY-12, PRC-03), D-DSC-02 (SRD DSC-02): the configuration is checked when the
// follower is built.
#[test]
fn invalid_configurations_are_refused() {
    let invalid =
        |config: DiscoveryConfig| matches!(Discovery::new(config), Err(DiscoveryError::Config(_)));
    assert!(invalid(DiscoveryConfig::new("stargate.example:443")));
    assert!(invalid(DiscoveryConfig::new("ftp://stargate.example")));
    let mut zero = DiscoveryConfig::new("https://stargate.example");
    zero.idle_timeout = Duration::ZERO;
    assert!(invalid(zero));
    let mut ingress = DiscoveryConfig::new("https://stargate.example");
    ingress.v1_ingress_address = Some("no-port".to_owned());
    assert!(invalid(ingress));
    assert!(SeedTrust::from_pem(b"not pem").is_err());
    assert!(Discovery::new(DiscoveryConfig::new(" https://stargate.example:443 ")).is_ok());
}
