// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the relay role over a real tunnel: the tunnel client dials an in-process
//! Stargate (the client's test harness) whose control-stream acceptor follows the frame rules of
//! nvcf `crates/stargate/src/tunnel/reverse/control.rs`:
//! - it acks every frame in order, with the highest revision applied on the stream;
//! - `poolHello` must repeat the handshake's replica ID and incarnation, and carry the routing
//!   key the handshake bound (when the test binds one), else it is refused with Stargate's
//!   reasons; it is applied when the replica is not a member or its revision is newer;
//! - `stateUpdate` is rejected with `not a member: send poolHello first` from a non-member,
//!   applied when newer (or empty with the current revision), and only for announced models;
//! - `withdraw` ends the membership;
//! - after `goAway` it reads and answers nothing more and finishes its side of the stream;
//! - it sends `drain` when a test says so (`Acceptor::drain`), between answers, never as one;
//! - it ends its side of the stream when a test says so (`Acceptor::end_stream`), as Stargate
//!   ending a control stream does.
//!
//! It differs from the real acceptor, which the tests here do not cover:
//! - it does not check the `publish` right or verify tokens: a test chooses the refusals
//!   (`hello_refusals`, `token_refusals`, `reject_next`), and a `tokenRefresh` that is not
//!   refused is applied without revalidating the identity, so revocation is not modelled;
//! - it has no 2 s ack-write timeout, no frame queue of 2 (frames are read as they come), and a
//!   stall (`stall`) holds frames unanswered instead of slowing `reapply`;
//! - after `goAway` it keeps reading the stream, only to show the relay sends nothing, and does
//!   not close the tunnel once idle: the client's drain closes it first;
//! - it has no hello timeout: a test that needs a tunnel closed for want of an accepted hello
//!   closes it itself, once the relay has handled the refusal (the close discards an answer the
//!   relay has not read yet, which a timeout as short as a test can wait would race).
//!
//! The relay against the real acceptor is the cross-repository test of D-DSC-06, which belongs
//! in nvcf, where both sides build.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use bytes::Bytes;
use http::{HeaderMap, StatusCode};
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::auth::TokenProvider;
use crate::client::tests::{
    Echo, Peer, TestStargate, connect, open_request, read_response, serve, v2_ack, within,
};
use crate::client::{
    BackoffConfig, ConnectedStargates, ConnectionEnd, DrainReport, HandlerError, ReplicaEnd,
    ReplicaStatus, TunnelClient, TunnelHandler, TunnelRequest, TunnelResponse,
};
use crate::names::{BackendKind, Feature};
use crate::state::PoolShare;
use crate::wire::control::{
    Admission, ControlFrame, Drain, GoAway, ModelState, ModelStats, ModelStatus,
    read_control_frame, write_control_frame,
};
use crate::wire::{HandshakeAck, HandshakeRequest};

const MODEL_A: &str = "model-a";
const MODEL_B: &str = "model-b";
const STARGATE_ID: &str = "stargate-us-east-0";

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn share(model: &str, queue: u64, running: u64) -> PoolShare {
    PoolShare {
        model: model.to_owned(),
        status: Some(ModelStatus::Active),
        admission: Some(Admission::Open),
        state_observed_at_unix_ms: None,
        stats: ModelStats {
            queue_size: Some(queue),
            queued_input_size: Some(queue * 100),
            num_running_queries: Some(running),
            ..ModelStats::default()
        },
        stats_observed_at_unix_ms: None,
    }
}

/// A load source the test sets directly.
#[derive(Default)]
pub(crate) struct TestLoad {
    shares: Mutex<BTreeMap<String, PoolShare>>,
}

impl TestLoad {
    pub(crate) fn set(&self, model: &str, queue: u64, running: u64) {
        self.shares
            .lock()
            .unwrap()
            .insert(model.to_owned(), share(model, queue, running));
    }

    /// Sets the status of `model`'s share (it must have one).
    fn set_status(&self, model: &str, status: ModelStatus) {
        self.shares.lock().unwrap().get_mut(model).unwrap().status = Some(status);
    }
}

impl LoadSource for TestLoad {
    fn shares(&self) -> Vec<PoolShare> {
        self.shares.lock().unwrap().values().cloned().collect()
    }
}

/// A wall clock shifted by a fixed offset from the real one.
struct ShiftedClock(Duration);

impl WallClock for ShiftedClock {
    fn now(&self) -> SystemTime {
        SystemTime::now() + self.0
    }
}

/// What the in-process Stargate knows about this replica on this stream.
#[derive(Debug, Default)]
struct AcceptorState {
    member: bool,
    revision: u64,
    announced: BTreeSet<String>,
    shares: BTreeMap<String, ModelState>,
    /// The routing key the handshake bound for the pool; a hello with another one is refused.
    routing_key: Option<String>,
    /// Frames acked without being applied (stale revisions).
    stale: u64,
    /// Reject the next frame with this reason.
    reject_next: Option<String>,
    /// Reasons to refuse the next hellos with, in order (after the identity and routing key
    /// checks, as a join refusal comes).
    hello_refusals: VecDeque<String>,
    /// Reasons to refuse the next `tokenRefresh` frames with, in order; others are applied.
    token_refusals: VecDeque<String>,
    /// `tokenRefresh` frames applied.
    tokens_applied: u64,
    /// Frames read off the stream, and frames answered (counted when the answer is decided).
    arrived: usize,
    answered: usize,
    /// The most frames that were ever read and not answered yet.
    max_unanswered: usize,
    /// Until then, frames are held unanswered, as by a Stargate too busy to process them.
    stalled_until: Option<Instant>,
    /// How the stream ended: `Some(true)` finished by the relay, `Some(false)` failed (for
    /// example the connection closed under it).
    finished: Option<bool>,
}

/// One frame the acceptor received, with its answer.
#[derive(Debug, Clone)]
struct Received {
    frame: ControlFrame,
    /// When the frame was read off the stream.
    arrived: Instant,
    /// When it was answered (or recorded, unanswered, after `goAway`).
    at: Instant,
    /// Stargate's rejection; `None` also for a frame left unanswered after `goAway`.
    rejected: Option<String>,
}

enum Command {
    GoAway(GoAway),
    /// Send the pool's drain (D-SG-23), between two answers.
    Drain(Drain),
    /// Finish Stargate's side of the control stream and answer nothing more.
    EndStream,
}

/// What the in-process Stargate enforces beyond the frame rules.
#[derive(Debug, Clone, Default)]
pub(crate) struct Rules {
    /// The routing key the handshake bound (`routing key is not the one declared for this pool`
    /// for a hello with another).
    pub(crate) routing_key: Option<String>,
}

/// Stargate's side of one control stream (see the module docs for the rules it follows).
pub(crate) struct Acceptor {
    peer: Peer,
    handshake: HandshakeRequest,
    state: Arc<Mutex<AcceptorState>>,
    received: mpsc::UnboundedReceiver<Received>,
    commands: mpsc::UnboundedSender<Command>,
}

impl AcceptorState {
    // The frame rules of nvcf `tunnel/reverse/control.rs` (`on_hello`, `on_state_update`,
    // `on_withdraw`, `on_token_refresh`).
    fn apply(&mut self, frame: &ControlFrame, handshake: &HandshakeRequest) -> Option<String> {
        if let Some(reason) = self.reject_next.take() {
            return Some(reason);
        }
        match frame {
            ControlFrame::PoolHello(hello) => {
                if Some(&hello.replica_id) != handshake.replica_id.as_ref()
                    || hello.incarnation != handshake.incarnation
                {
                    return Some(
                        "poolHello replica_id and incarnation must match the handshake".to_owned(),
                    );
                }
                if self.routing_key.is_some() && hello.routing_key != self.routing_key {
                    return Some("routing key is not the one declared for this pool".to_owned());
                }
                if let Err(error) = hello.backend_kind.parse::<BackendKind>() {
                    return Some(error.to_string());
                }
                if let Some(reason) = self.hello_refusals.pop_front() {
                    return Some(reason);
                }
                if self.member && hello.revision <= self.revision {
                    self.stale += 1;
                    return None;
                }
                self.member = true;
                self.revision = self.revision.max(hello.revision);
                self.announced = hello.models.iter().map(|m| m.name.clone()).collect();
                let announced = &self.announced;
                self.shares.retain(|model, _| announced.contains(model));
                None
            }
            ControlFrame::StateUpdate(update) => {
                if !self.member {
                    return Some("not a member: send poolHello first".to_owned());
                }
                let heartbeat = update.models.is_empty() && update.revision == self.revision;
                if update.revision <= self.revision && !heartbeat {
                    self.stale += 1;
                    return None;
                }
                for state in &update.models {
                    if self.announced.contains(&state.model) {
                        self.shares.insert(state.model.clone(), state.clone());
                    }
                }
                self.revision = self.revision.max(update.revision);
                None
            }
            ControlFrame::Withdraw(_) => {
                self.member = false;
                self.shares.clear();
                None
            }
            ControlFrame::TokenRefresh(_) => {
                if let Some(reason) = self.token_refusals.pop_front() {
                    return Some(reason);
                }
                self.tokens_applied += 1;
                None
            }
            ControlFrame::Ack(_) | ControlFrame::GoAway(_) | ControlFrame::Drain(_) => {
                Some("ack, goAway and drain are sent by Stargate only".to_owned())
            }
            ControlFrame::PoolState(_) => Some("poolState is a relay's frame".to_owned()),
        }
    }
}

impl Acceptor {
    /// Accepts the control stream the relay role opens on `peer`'s connection and answers it.
    pub(crate) async fn accept(peer: Peer, handshake: HandshakeRequest) -> Self {
        Self::accept_with(peer, handshake, Rules::default()).await
    }

    pub(crate) async fn accept_with(peer: Peer, handshake: HandshakeRequest, rules: Rules) -> Self {
        let (mut send, mut recv) = within(peer.connection.accept_bi()).await.unwrap();
        let state = Arc::new(Mutex::new(AcceptorState {
            routing_key: rules.routing_key.clone(),
            ..AcceptorState::default()
        }));
        let (received_tx, received) = mpsc::unbounded_channel();
        let (commands, mut command_rx) = mpsc::unbounded_channel();
        let (frames_tx, mut frames) = mpsc::unbounded_channel();
        // A capnp read is not cancel-safe: frames are read in their own task, as Stargate does.
        let ends = state.clone();
        tokio::spawn(async move {
            loop {
                let frame = read_control_frame(&mut recv).await;
                {
                    let mut state = ends.lock().unwrap();
                    match &frame {
                        Ok(Some(_)) => {
                            state.arrived += 1;
                            let unanswered = state.arrived - state.answered;
                            state.max_unanswered = state.max_unanswered.max(unanswered);
                        }
                        Ok(None) => state.finished = Some(true),
                        Err(_) => state.finished = Some(false),
                    }
                }
                let last = !matches!(frame, Ok(Some(_)));
                if frames_tx.send((frame, Instant::now())).is_err() || last {
                    return;
                }
            }
        });
        let shared = state.clone();
        let identity = handshake.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    command = command_rx.recv() => match command {
                        // Stargate's shutdown: goAway, then nothing more is read or answered.
                        Some(Command::GoAway(go_away)) => {
                            let _ = write_control_frame(&mut send, &ControlFrame::GoAway(go_away))
                                .await;
                            let _ = send.finish();
                            while let Some((Ok(Some(frame)), arrived)) = frames.recv().await {
                                let received = Received {
                                    frame,
                                    arrived,
                                    at: Instant::now(),
                                    rejected: None,
                                };
                                if received_tx.send(received).is_err() {
                                    return;
                                }
                            }
                            return;
                        }
                        Some(Command::EndStream) => {
                            let _ = send.finish();
                            return;
                        }
                        // D-SG-23 (SRD MDL-07, DSC-11): the pool's drain; not an answer.
                        Some(Command::Drain(drain)) => {
                            if write_control_frame(&mut send, &ControlFrame::Drain(drain))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        None => return,
                    },
                    frame = frames.recv() => {
                        let Some((Ok(Some(frame)), arrived)) = frame else {
                            return;
                        };
                        let stalled = shared.lock().unwrap().stalled_until;
                        if let Some(until) = stalled {
                            tokio::time::sleep_until(until).await;
                        }
                        let (rejected, revision) = {
                            let mut state = shared.lock().unwrap();
                            let rejected = state.apply(&frame, &identity);
                            state.answered += 1;
                            (rejected, state.revision)
                        };
                        let ack = ControlFrame::Ack(crate::wire::control::Ack {
                            accepted_revision: revision,
                            rejected_reason: rejected.clone(),
                            joined: false,
                        });
                        if write_control_frame(&mut send, &ack).await.is_err() {
                            return;
                        }
                        let received = Received {
                            frame,
                            arrived,
                            at: Instant::now(),
                            rejected,
                        };
                        if received_tx.send(received).is_err() {
                            return;
                        }
                    }
                }
            }
        });
        Self {
            peer,
            handshake,
            state,
            received,
            commands,
        }
    }

    /// The next frame, or `None` once the relay finished the stream.
    async fn next(&mut self) -> Option<Received> {
        within(self.received.recv()).await
    }

    async fn frame(&mut self) -> Received {
        self.next().await.expect("the relay keeps the stream open")
    }

    /// Frames that arrive within `period`.
    async fn collect_for(&mut self, period: Duration) -> Vec<Received> {
        let until = Instant::now() + period;
        let mut frames = Vec::new();
        while let Ok(Some(received)) = tokio::time::timeout_at(until, self.received.recv()).await {
            frames.push(received);
        }
        frames
    }

    fn state(&self) -> MutexGuard<'_, AcceptorState> {
        self.state.lock().unwrap()
    }

    /// As when another replica withdrew the pool: this replica is no longer a member.
    fn lose_membership(&self) {
        let mut state = self.state();
        state.member = false;
        state.shares.clear();
    }

    /// Holds every frame from now unanswered for `period`; returns the frames read so far.
    fn stall(&self, period: Duration) -> usize {
        let mut state = self.state();
        state.stalled_until = Some(Instant::now() + period);
        state.arrived
    }

    pub(crate) fn go_away(&self, deadline_unix_ms: u64) {
        let _ = self.commands.send(Command::GoAway(GoAway {
            reason: "stargate shutting down".to_owned(),
            drain_deadline_unix_ms: Some(deadline_unix_ms),
        }));
    }

    /// Sends the pool's drain, as Stargate does when the pool's drain changes (D-SG-23).
    pub(crate) fn drain(&self, drain: Drain) {
        let _ = self.commands.send(Command::Drain(drain));
    }

    /// Ends Stargate's side of the control stream, as Stargate does when it drops a member's
    /// stream; the relay then sees the stream end.
    fn end_stream(&self) {
        let _ = self.commands.send(Command::EndStream);
    }
}

fn hello(received: &Received) -> &crate::wire::control::PoolHello {
    match &received.frame {
        ControlFrame::PoolHello(hello) => hello,
        other => panic!("expected poolHello, got {other:?}"),
    }
}

fn update(received: &Received) -> &crate::wire::control::StateUpdate {
    match &received.frame {
        ControlFrame::StateUpdate(update) => update,
        other => panic!("expected stateUpdate, got {other:?}"),
    }
}

fn models(received: &Received) -> Vec<&str> {
    update(received)
        .models
        .iter()
        .map(|state| state.model.as_str())
        .collect()
}

fn revision(received: &Received) -> u64 {
    match &received.frame {
        ControlFrame::PoolHello(hello) => hello.revision,
        ControlFrame::StateUpdate(update) => update.revision,
        other => panic!("frame without a revision: {other:?}"),
    }
}

pub(crate) fn declaration() -> PoolDeclaration {
    let mut declaration = PoolDeclaration::new(BackendKind::Dynamo, [MODEL_A, MODEL_B]);
    declaration.features = vec![Feature::KvAwareSelection];
    declaration.routing_key = Some("team-a".to_owned());
    declaration.weight = Some(50);
    declaration
}

/// Serves requests with 200; `/hold` waits until `release` is set.
#[derive(Clone)]
struct Held {
    started: mpsc::UnboundedSender<()>,
    release: watch::Receiver<bool>,
}

impl TunnelHandler for Held {
    async fn handle(
        &self,
        request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let hold = request.head.path_and_query == "/hold";
        request.body.collect(1024).await?;
        response.send_head(StatusCode::OK, HeaderMap::new()).await?;
        if hold {
            self.started.send(()).unwrap();
            self.release.clone().wait_for(|released| *released).await?;
        }
        response.send_body(Bytes::from_static(b"done")).await?;
        Ok(())
    }
}

/// A relay role, the tunnel client it hooks into, and one in-process Stargate.
struct Harness<H> {
    stargate: TestStargate,
    role: RelayRole,
    load: Arc<TestLoad>,
    registry: ConnectedStargates,
    client: TunnelClient<H>,
}

fn harness_with<H: TunnelHandler>(
    handler: H,
    declaration: PoolDeclaration,
    configure: impl FnOnce(RelayRoleBuilder) -> RelayRoleBuilder,
) -> Harness<H> {
    let stargate = TestStargate::start();
    let load = Arc::new(TestLoad::default());
    load.set(MODEL_A, 3, 2);
    load.set(MODEL_B, 0, 1);
    let registry = ConnectedStargates::new();
    let role = configure(RelayRole::builder(
        declaration,
        load.clone(),
        registry.clone(),
    ))
    .build()
    .unwrap();
    let client = TunnelClient::new(stargate.config(), handler)
        .unwrap()
        .with_connected_stargates(registry.clone())
        .with_control_hook(role.hook());
    Harness {
        stargate,
        role,
        load,
        registry,
        client,
    }
}

fn harness() -> Harness<Echo> {
    harness_with(Echo, declaration(), |builder| builder)
}

fn ack_with_heartbeat(heartbeat_ms: u32) -> HandshakeAck {
    HandshakeAck {
        heartbeat_ms,
        ..v2_ack()
    }
}

/// Connects, starts serving, and accepts the control stream; returns the acceptor, the client's
/// shutdown token and the serving task.
async fn open<H: TunnelHandler>(
    harness: &Harness<H>,
    ack: HandshakeAck,
) -> (
    Acceptor,
    CancellationToken,
    tokio::task::JoinHandle<ConnectionEnd>,
) {
    let (connection, peer, handshake) = connect(&harness.stargate, &harness.client, ack).await;
    let (shutdown, serving) = serve(connection);
    let acceptor = Acceptor::accept(peer, handshake).await;
    (acceptor, shutdown, serving)
}

/// Waits until `check` holds, polling; the relay applies acks in its own task.
pub(crate) async fn wait_until(what: &str, check: impl Fn() -> bool) {
    let started = Instant::now();
    while !check() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A status with one entry.
pub(crate) fn member_of(stargate_id: &str, state: MemberState) -> BTreeMap<String, MemberState> {
    BTreeMap::from([(stargate_id.to_owned(), state)])
}

/// The next `stateUpdate` with models. Empty updates before it (heartbeats sent before the event
/// the test is waiting for) are skipped; any other frame fails the test.
async fn next_with_models(acceptor: &mut Acceptor) -> Received {
    loop {
        let received = acceptor.frame().await;
        if !update(&received).models.is_empty() {
            return received;
        }
    }
}

/// The relay's own time for an update (`observedAtUnixMs`, set when it samples): unlike the
/// receive time, it is not stretched by scheduling at the receiver.
fn observed(received: &Received) -> u64 {
    update(received).observed_at_unix_ms.unwrap()
}

/// Reads the opening hello and full state.
async fn opening(acceptor: &mut Acceptor) -> (Received, Received) {
    let hello = acceptor.frame().await;
    let state = acceptor.frame().await;
    (hello, state)
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10), D-PRL-03 (SRD PRL-03), D-DSC-05 (SRD DSC-05, OBS-11),
// D-API-05 (SRD PRL-01, PRL-03): poolHello with the declaration, the handshake's identity and the
// connected Stargate, then every declared model's state; models the pool does not declare are
// not sent.
#[tokio::test]
async fn hello_then_full_state() {
    let harness = harness();
    harness.load.set("undeclared-model", 9, 9);
    let (mut acceptor, shutdown, serving) = open(&harness, v2_ack()).await;
    let (first, second) = opening(&mut acceptor).await;

    let hello = hello(&first);
    assert_eq!(first.rejected, None);
    assert_eq!(
        Some(&hello.replica_id),
        acceptor.handshake.replica_id.as_ref()
    );
    assert_eq!(hello.incarnation, acceptor.handshake.incarnation);
    assert_eq!(hello.backend_kind, "dynamo");
    assert_eq!(hello.features, ["kv_aware_selection"]);
    assert_eq!(hello.routing_key.as_deref(), Some("team-a"));
    let names: Vec<_> = hello.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, [MODEL_A, MODEL_B]);
    // D-SG-23 (SRD MDL-07, DSC-11): no desired state is announced.
    assert_eq!(hello.desired_state, None);
    assert_eq!(hello.drain_deadline_unix_ms, None);
    assert_eq!(hello.weight, Some(50));
    assert_eq!(hello.connected_stargates, [STARGATE_ID]);

    assert_eq!(second.rejected, None);
    assert_eq!(models(&second), [MODEL_A, MODEL_B]);
    let update = update(&second);
    assert!(update.revision > hello.revision);
    let observed = update.observed_at_unix_ms.unwrap();
    assert!(now_unix_ms().abs_diff(observed) < 5_000);
    let a = &update.models[0];
    assert_eq!(a.status, Some(ModelStatus::Active));
    let stats = a.stats.as_ref().unwrap();
    assert_eq!(
        (
            stats.queue_size,
            stats.queued_input_size,
            stats.num_running_queries
        ),
        (Some(3), Some(300), Some(2))
    );
    {
        let state = acceptor.state();
        assert!(state.member);
        assert_eq!(
            state.shares.keys().map(String::as_str).collect::<Vec<_>>(),
            [MODEL_A, MODEL_B]
        );
    }
    let stats = harness.role.stats();
    assert_eq!(
        (stats.sessions, stats.hellos, stats.state_updates),
        (1, 1, 1)
    );
    let role = harness.role.clone();
    wait_until("the hello's ack", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    // D-PXY-05 (SRD PXY-08): a stream that ends gracefully leaves no entry.
    let mut status = harness.role.status_watch();
    shutdown.cancel();
    within(serving).await.unwrap();
    assert!(within(status.changed()).await.is_empty());
    assert!(harness.role.status().is_empty());
}

// D-PRL-03 (SRD PRL-03, PRL-06): an update at least every heartbeatMs from the ack; with nothing
// changed it is empty; a change not signalled is published by the next heartbeat.
#[tokio::test]
async fn heartbeats_follow_the_ack_cadence() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(100)).await;
    let (_, state) = opening(&mut acceptor).await;

    // The receive window can hold frames delayed from before it, so only the lower bound is
    // checked here; the relay's own times below show that no heartbeat came early.
    let heartbeats = acceptor.collect_for(Duration::from_millis(1_000)).await;
    assert!(
        heartbeats.len() >= 4,
        "{} heartbeats in 1 s at 100 ms",
        heartbeats.len()
    );
    let mut previous = observed(&state);
    for received in &heartbeats {
        assert!(update(received).models.is_empty(), "nothing changed");
        assert_eq!(received.rejected, None);
        // A timer never fires early: consecutive updates are a heartbeat apart (1 ms of slack
        // for the millisecond truncation).
        assert!(observed(received) - previous >= 99, "{heartbeats:?}");
        previous = observed(received);
    }

    harness.load.set(MODEL_B, 7, 1);
    let changed = next_with_models(&mut acceptor).await;
    assert_eq!(models(&changed), [MODEL_B], "only the changed model");
    assert_eq!(acceptor.state().stale, 0);
    assert!(harness.role.stats().heartbeats >= 4);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): the first change after a quiet period goes out at once;
// changes within the coalescing window after it go out together, once, with the latest values.
#[tokio::test]
async fn changes_are_coalesced() {
    let harness = harness_with(Echo, declaration(), |builder| {
        builder.timing(RelayTiming {
            coalesce: Duration::from_millis(300),
            ..RelayTiming::default()
        })
    });
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    tokio::time::sleep(Duration::from_millis(400)).await;

    let changed_ms = now_unix_ms();
    harness.load.set(MODEL_A, 1, 1);
    harness.role.load_changed();
    let first = acceptor.frame().await;
    assert_eq!(models(&first), [MODEL_A]);
    assert!(
        observed(&first) - changed_ms < 200,
        "the first change after a quiet period is not held for the 300 ms window"
    );

    for queue in 2..=21 {
        harness.load.set(MODEL_A, queue, 1);
        harness.role.load_changed();
    }
    let burst = acceptor.collect_for(Duration::from_millis(1_500)).await;
    assert_eq!(burst.len(), 1, "one update for the whole burst: {burst:?}");
    assert!(
        observed(&burst[0]) - observed(&first) >= 299,
        "the burst waited for the window"
    );
    let stats = update(&burst[0]).models[0].stats.clone().unwrap();
    assert_eq!(stats.queue_size, Some(21), "the latest value");

    harness.role.load_changed();
    assert!(
        acceptor
            .collect_for(Duration::from_millis(600))
            .await
            .is_empty(),
        "a signal without a change sends nothing"
    );
    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-SG-08 (SRD DSC-07, PRL-02), D-API-05 (SRD PRL-03): revisions increase on every stream and
// across streams of the process; Stargate applies every frame (none is stale).
#[tokio::test]
async fn revisions_increase_within_the_incarnation() {
    let harness = harness();
    let second_stargate = TestStargate::start();
    let (mut first, shutdown, serving) = open(&harness, ack_with_heartbeat(50)).await;

    let second_client = TunnelClient::new(second_stargate.config(), Echo)
        .unwrap()
        .with_connected_stargates(harness.registry.clone())
        .with_control_hook(harness.role.hook());
    let mut other_ack = ack_with_heartbeat(50);
    other_ack.stargate_id = Some("eu-west/stargate-1".to_owned());
    let (connection, peer, handshake) = connect(&second_stargate, &second_client, other_ack).await;
    let (other_shutdown, other_serving) = serve(connection);
    let mut second = Acceptor::accept(peer, handshake).await;

    let mut all = Vec::new();
    for acceptor in [&mut first, &mut second] {
        let frames = acceptor.collect_for(Duration::from_millis(600)).await;
        let revisions: Vec<u64> = frames
            .iter()
            .filter(|received| !matches!(received.frame, ControlFrame::TokenRefresh(_)))
            .map(revision)
            .collect();
        assert!(revisions.len() >= 3, "{revisions:?}");
        assert!(
            revisions.windows(2).all(|pair| pair[0] < pair[1]),
            "{revisions:?}"
        );
        assert!(frames.iter().all(|received| received.rejected.is_none()));
        assert_eq!(acceptor.state().stale, 0);
        assert_eq!(acceptor.state().revision, *revisions.last().unwrap());
        all.extend(revisions);
    }
    let distinct: BTreeSet<u64> = all.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        all.len(),
        "one revision counter per process"
    );

    shutdown.cancel();
    other_shutdown.cancel();
    within(serving).await.unwrap();
    within(other_serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-API-05 (SRD DSC-07): after "not a member" the stream sends
// poolHello and the full state again, once even when several frames in flight were rejected;
// another rejection is counted, not answered.
#[tokio::test]
async fn not_a_member_announces_again_with_the_full_state() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(100)).await;
    opening(&mut acceptor).await;

    acceptor.lose_membership();
    // Updates the acceptor applied before the membership was lost may still be in the queue;
    // after the first rejection, only rejected updates come until the hello.
    let mut rejected = 0;
    let again = loop {
        let received = acceptor.frame().await;
        match &received.frame {
            ControlFrame::PoolHello(_) => break received,
            ControlFrame::StateUpdate(_) if rejected == 0 && received.rejected.is_none() => {}
            ControlFrame::StateUpdate(_) => {
                assert_eq!(
                    received.rejected.as_deref(),
                    Some("not a member: send poolHello first")
                );
                rejected += 1;
            }
            other => panic!("unexpected {other:?}"),
        }
    };
    assert!(rejected >= 1);
    assert_eq!(again.rejected, None);
    let full = acceptor.frame().await;
    assert_eq!(
        models(&full),
        [MODEL_A, MODEL_B],
        "the full state right after"
    );
    {
        let state = acceptor.state();
        assert!(state.member);
        assert_eq!(state.shares.len(), 2);
    }
    let after = acceptor.collect_for(Duration::from_millis(300)).await;
    assert!(
        after.iter().all(
            |received| matches!(received.frame, ControlFrame::StateUpdate(_))
                && received.rejected.is_none()
        ),
        "one re-announcement: {after:?}"
    );
    assert_eq!(harness.role.stats().reannouncements, 1);

    acceptor.state().reject_next = Some("identity lacks the publish right".to_owned());
    let refused = loop {
        let received = acceptor.frame().await;
        if received.rejected.is_some() {
            break received;
        }
    };
    assert_eq!(
        refused.rejected.as_deref(),
        Some("identity lacks the publish right")
    );
    let next = acceptor.frame().await;
    assert!(
        matches!(next.frame, ControlFrame::StateUpdate(_)),
        "no re-announcement for other rejections: {next:?}"
    );
    let role = harness.role.clone();
    wait_until("the rejection to be counted", move || {
        role.stats().rejections == 1
    })
    .await;
    assert_eq!(harness.role.stats().reannouncements, 1);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-API-05 (SRD PRL-01, DSC-07): a member's declaration change
// that Stargate refuses for good leaves the accepted announcement in place: the stream keeps
// publishing for it and stays a member. When the membership is lost, the refused hello is not
// sent again (it would be refused the same way) until the declaration changes.
#[tokio::test]
async fn a_refused_declaration_change_keeps_the_accepted_announcement() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    acceptor.state().routing_key = Some("team-a".to_owned());

    harness.load.set("model-c", 1, 1);
    let mut changed = declaration();
    changed.routing_key = Some("team-b".to_owned());
    changed
        .models
        .push(crate::wire::control::ModelAnnouncement {
            name: "model-c".to_owned(),
            metadata: Vec::new(),
        });
    harness.role.set_declaration(changed).unwrap();
    let refused = acceptor.frame().await;
    hello(&refused);
    assert_eq!(
        refused.rejected.as_deref(),
        Some("routing key is not the one declared for this pool")
    );
    let role = harness.role.clone();
    wait_until("the refusal to be counted", move || {
        role.stats().rejections == 1
    })
    .await;
    // The state of the refused model may have gone out with the hello; Stargate ignores it.
    harness.load.set(MODEL_A, 9, 9);
    harness.role.load_changed();
    let published = loop {
        let received = next_with_models(&mut acceptor).await;
        if models(&received) != ["model-c"] {
            break received;
        }
    };
    assert_eq!(
        models(&published),
        [MODEL_A],
        "still publishing the accepted models"
    );
    assert_eq!(published.rejected, None);
    assert_eq!(
        harness.role.status(),
        member_of(STARGATE_ID, MemberState::Member)
    );

    acceptor.lose_membership();
    harness.load.set(MODEL_A, 10, 10);
    harness.role.load_changed();
    let rejected = acceptor.frame().await;
    assert_eq!(
        rejected.rejected.as_deref(),
        Some("not a member: send poolHello first")
    );
    assert!(
        acceptor
            .collect_for(Duration::from_millis(300))
            .await
            .is_empty(),
        "no announcement loop"
    );
    let role = harness.role.clone();
    wait_until("the refusal to show in the status", move || {
        role.status()
            == member_of(
                STARGATE_ID,
                MemberState::NotMember {
                    reason: "routing key is not the one declared for this pool".to_owned(),
                },
            )
    })
    .await;
    assert_eq!(harness.role.stats().reannouncements, 0);

    // A new declaration may fix it: announced at once, then the full state.
    harness.role.set_declaration(declaration()).unwrap();
    let accepted = acceptor.frame().await;
    hello(&accepted);
    assert_eq!(accepted.rejected, None);
    let full = acceptor.frame().await;
    assert_eq!(models(&full), [MODEL_A, MODEL_B]);
    let role = harness.role.clone();
    wait_until("membership again", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    shutdown.cancel();
    within(serving).await.unwrap();
}

fn jwt(exp: SystemTime, nonce: &str) -> String {
    let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let exp = exp.duration_since(UNIX_EPOCH).unwrap().as_secs();
    format!(
        "{}.{}.{}",
        engine.encode(br#"{"alg":"RS256"}"#),
        engine.encode(format!(
            r#"{{"aud":["stargate"],"exp":{exp},"jti":"{nonce}"}}"#
        )),
        engine.encode(b"signature")
    )
}

// D-SEC-03 (SRD PSA-02, PSA-06): tokenRefresh at the refresh time of the presented token, with
// the rotated token; a token not rotated yet is read again until it is.
#[tokio::test]
async fn token_refresh_is_sent_when_the_presented_token_is_due() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("token");
    let expires = SystemTime::now() + Duration::from_secs(3600);
    std::fs::write(&path, jwt(expires, "first")).unwrap();
    // The role's clock reads 30.5 s before that expiry: the refresh is due in about 0.5 s
    // (at least 30 s before expiry).
    let shift = Duration::from_secs(3600) - Duration::from_millis(30_500);
    let provider = TokenProvider::File(path.clone());
    let mut harness = harness_with(Echo, declaration(), |builder| {
        builder
            .token(provider.clone())
            .clock(Arc::new(ShiftedClock(shift)))
            .timing(RelayTiming {
                token_retry: Duration::from_millis(200),
                ..RelayTiming::default()
            })
    });
    let mut config = harness.stargate.config();
    config.token = Some(provider);
    harness.client = TunnelClient::new(config, Echo)
        .unwrap()
        .with_connected_stargates(harness.registry.clone())
        .with_control_hook(harness.role.hook());
    let opened_at = Instant::now();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    assert_eq!(
        acceptor.handshake.auth_token.as_deref(),
        Some(jwt(expires, "first").as_str())
    );
    opening(&mut acceptor).await;

    // Not rotated when due: nothing is sent; the file is read again every 200 ms.
    assert!(
        acceptor
            .collect_for(Duration::from_millis(900))
            .await
            .is_empty()
    );
    let rotated = jwt(expires + Duration::from_secs(3600), "second");
    std::fs::write(&path, &rotated).unwrap();
    let rotated_at = Instant::now();
    let refresh = acceptor.frame().await;
    let ControlFrame::TokenRefresh(token) = &refresh.frame else {
        panic!("expected tokenRefresh, got {:?}", refresh.frame);
    };
    assert_eq!(token.token, rotated);
    assert!(
        refresh.at - rotated_at <= Duration::from_secs(2),
        "sent at the next read after the rotation"
    );
    assert!(refresh.at - opened_at >= Duration::from_millis(900));
    assert_eq!(harness.role.stats().token_refreshes, 1);

    // The new token is due an hour later: nothing more now.
    assert!(
        acceptor
            .collect_for(Duration::from_millis(600))
            .await
            .is_empty()
    );
    shutdown.cancel();
    within(serving).await.unwrap();
}

/// A token provider whose file holds a token already rotated past the presented one, and a
/// harness whose role clock reads `before_expiry` ahead of the presented token's expiry.
fn token_harness(
    dir: &tempfile::TempDir,
    before_expiry: Duration,
) -> (Harness<Echo>, String, SystemTime) {
    let path = dir.path().join("token");
    let expires = SystemTime::now() + Duration::from_secs(3600);
    std::fs::write(&path, jwt(expires, "first")).unwrap();
    let provider = TokenProvider::File(path.clone());
    let shift = Duration::from_secs(3600) - before_expiry;
    let mut harness = harness_with(Echo, declaration(), |builder| {
        builder
            .token(provider.clone())
            .clock(Arc::new(ShiftedClock(shift)))
            .timing(RelayTiming {
                token_retry: Duration::from_millis(200),
                ..RelayTiming::default()
            })
    });
    let mut config = harness.stargate.config();
    config.token = Some(provider);
    harness.client = TunnelClient::new(config, Echo)
        .unwrap()
        .with_connected_stargates(harness.registry.clone())
        .with_control_hook(harness.role.hook());
    let rotated = jwt(expires + Duration::from_secs(3600), "second");
    (harness, rotated, expires)
}

fn token_refreshes(frames: &[Received]) -> Vec<&Received> {
    frames
        .iter()
        .filter(|received| matches!(received.frame, ControlFrame::TokenRefresh(_)))
        .collect()
}

// D-SEC-03 (SRD PSA-06): a refused tokenRefresh leaves the presented credential in place, so it is
// offered again after `token_retry`; once accepted, the new expiry counts and nothing more is
// sent.
#[tokio::test]
async fn a_refused_token_refresh_is_offered_again_until_accepted() {
    let dir = tempfile::tempdir().unwrap();
    // Due in about 0.5 s (at least 30 s before expiry).
    let (harness, rotated, _) = token_harness(&dir, Duration::from_millis(30_500));
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    acceptor
        .state()
        .token_refusals
        .push_back("token refresh refused: signing key not loaded yet".to_owned());
    std::fs::write(dir.path().join("token"), &rotated).unwrap();
    opening(&mut acceptor).await;

    let first = acceptor.frame().await;
    let ControlFrame::TokenRefresh(token) = &first.frame else {
        panic!("expected tokenRefresh, got {:?}", first.frame);
    };
    assert_eq!(token.token, rotated);
    assert_eq!(
        first.rejected.as_deref(),
        Some("token refresh refused: signing key not loaded yet")
    );
    let second = acceptor.frame().await;
    assert!(matches!(second.frame, ControlFrame::TokenRefresh(_)));
    assert_eq!(second.rejected, None);
    assert!(
        second.arrived - first.arrived >= Duration::from_millis(200),
        "offered again after token_retry"
    );
    assert_eq!(acceptor.state().tokens_applied, 1);
    // Accepted: the new token is due an hour later.
    assert!(
        acceptor
            .collect_for(Duration::from_millis(800))
            .await
            .is_empty()
    );
    let stats = harness.role.stats();
    assert_eq!((stats.token_refreshes, stats.rejections), (2, 1));

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-SEC-03 (SRD PSA-02, PSA-06): refused every time, the refresh is offered every `token_retry`
// until the presented token expires, then no more (Stargate closes the tunnel at its expiry and
// the replica redials with a fresh token).
#[tokio::test]
async fn token_refresh_offers_stop_when_the_presented_token_expires() {
    let dir = tempfile::tempdir().unwrap();
    // The presented token expires 2 to 3 s from now on the role's clock (the JWT `exp` is in
    // whole seconds).
    let (harness, rotated, _) = token_harness(&dir, Duration::from_secs(3));
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    acceptor.state().token_refusals = std::iter::repeat_n(
        "token refresh refused: issuer not trusted yet".to_owned(),
        100,
    )
    .collect();
    std::fs::write(dir.path().join("token"), &rotated).unwrap();
    opening(&mut acceptor).await;

    let frames = acceptor.collect_for(Duration::from_millis(3_500)).await;
    let offers = token_refreshes(&frames);
    assert!(
        (2..=16).contains(&offers.len()),
        "{} offers in 2 to 3 s at 200 ms",
        offers.len()
    );
    assert!(offers.iter().all(|received| received.rejected.is_some()));
    for pair in offers.windows(2) {
        assert!(pair[1].arrived - pair[0].arrived >= Duration::from_millis(200));
    }
    assert!(
        acceptor
            .collect_for(Duration::from_millis(1_000))
            .await
            .is_empty(),
        "no offer after the presented token expired"
    );
    assert_eq!(acceptor.state().tokens_applied, 0);
    assert!(!serving.is_finished(), "the stream is Stargate's to close");

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-03 (SRD PRL-03, PRL-06): a Stargate that holds its acks for 12 s under constant load
// changes gets at most MAX_UNANSWERED_FRAMES frames, no extra heartbeat, and no teardown (the
// liveness bound is 15 s); when it answers again, it gets one update with the latest state
// instead of the changes in between, on the same tunnel.
#[tokio::test]
async fn a_stalled_stargate_gets_a_bounded_window_then_the_latest_state() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(1_000)).await;
    opening(&mut acceptor).await;
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;
    let before = acceptor.collect_for(Duration::from_millis(50)).await.len();

    let stall = Duration::from_secs(12);
    let arrived_before = acceptor.stall(stall);
    let stalled_at = Instant::now();
    let churning = CancellationToken::new();
    let churn = tokio::spawn({
        let load = harness.load.clone();
        let role = harness.role.clone();
        let churning = churning.clone();
        async move {
            let mut queue = 0;
            while !churning.is_cancelled() {
                queue += 1;
                load.set(MODEL_A, queue, 1);
                role.load_changed();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            load.set(MODEL_A, 999_999, 1);
            role.load_changed();
            queue
        }
    });
    tokio::time::sleep_until(stalled_at + stall - Duration::from_millis(1_000)).await;
    churning.cancel();
    let changes = within(churn).await.unwrap();
    assert!(changes > 100, "{changes} load changes");
    {
        let state = acceptor.state();
        let during = state.arrived - arrived_before;
        assert!(
            during <= MAX_UNANSWERED_FRAMES,
            "{during} frames sent to a stalled Stargate"
        );
        assert!(state.max_unanswered <= MAX_UNANSWERED_FRAMES);
    }
    assert!(
        !serving.is_finished(),
        "no teardown before the liveness bound"
    );
    assert_eq!(harness.role.stats().unresponsive, 0);

    // Answered again: the frames held, then the latest state, merged.
    let latest = loop {
        let received = next_with_models(&mut acceptor).await;
        assert_eq!(received.rejected, None);
        if received.arrived >= stalled_at + stall {
            break received;
        }
    };
    let stats = update(&latest).models[0].stats.clone().unwrap();
    assert_eq!(models(&latest), [MODEL_A]);
    assert_eq!(stats.queue_size, Some(999_999), "the latest value");
    let after = acceptor.collect_for(Duration::from_millis(1_500)).await;
    assert!(
        after
            .iter()
            .all(|received| update(received).models.is_empty()),
        "one update for all the changes: {after:?}"
    );
    assert!(acceptor.state().max_unanswered <= MAX_UNANSWERED_FRAMES);
    let shares = acceptor.state().shares[MODEL_A].stats.clone().unwrap();
    assert_eq!(shares.queue_size, Some(999_999));
    assert!(!serving.is_finished(), "the same tunnel");
    let stats = harness.role.stats();
    assert_eq!((stats.sessions, stats.unresponsive), (1, 0));
    assert_eq!(
        harness.role.status(),
        member_of(STARGATE_ID, MemberState::Member)
    );
    assert!(before <= 2);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-03 (SRD PRL-06), D-API-05 (SRD PRL-03, DSC-07): a Stargate that answers nothing for the
// liveness bound (here `unresponsive_after`, above three heartbeats) is left: the control stream
// ends and the tunnel drains through the client's drain; the status shows it unresponsive.
#[tokio::test]
async fn a_stargate_that_stops_answering_is_left() {
    let harness = harness_with(Echo, declaration(), |builder| {
        builder.timing(RelayTiming {
            unresponsive_after: Duration::from_millis(500),
            ..RelayTiming::default()
        })
    });
    let (mut acceptor, _shutdown, serving) = open(&harness, ack_with_heartbeat(100)).await;
    opening(&mut acceptor).await;

    let arrived_before = acceptor.stall(Duration::from_secs(60));
    let end = within(serving).await.unwrap();
    assert!(
        matches!(end, ConnectionEnd::Drained(DrainReport { .. })),
        "{end:?}"
    );
    // No lower bound on when it gave up is checked here: the relay counts from its own sends
    // and ack reads, and on a loaded machine an answer the acceptor wrote just before the stall
    // can reach the relay after the bound, which is then rightly crossed. That the relay does
    // not give up on a Stargate that answers within the bound is shown by every other test,
    // and by the 12 s stall under a 15 s bound.
    let state = acceptor.state();
    assert!(state.arrived - arrived_before <= MAX_UNANSWERED_FRAMES);
    assert!(state.max_unanswered <= MAX_UNANSWERED_FRAMES);
    drop(state);
    assert_eq!(harness.role.stats().unresponsive, 1);
    assert_eq!(
        harness.role.status(),
        member_of(STARGATE_ID, MemberState::Unresponsive)
    );
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): a hello refused for a reason that invites
// a retry is sent again on the same stream after a growing backoff, with the full state; the
// status shows the refusal meanwhile, then the membership.
#[tokio::test]
async fn a_transient_hello_refusal_is_retried_on_the_stream() {
    const AGAIN: &str = "membership ended while joining; send poolHello again";
    let harness = harness_with(Echo, declaration(), |builder| {
        builder.timing(RelayTiming {
            hello_retry_initial: Duration::from_millis(200),
            hello_retry_max: Duration::from_secs(2),
            ..RelayTiming::default()
        })
    });
    let (connection, peer, handshake) =
        connect(&harness.stargate, &harness.client, ack_with_heartbeat(100)).await;
    let (shutdown, serving) = serve(connection);
    let mut acceptor = Acceptor::accept(peer, handshake).await;
    acceptor.state().hello_refusals = VecDeque::from([AGAIN.to_owned(), AGAIN.to_owned()]);

    let mut hellos = Vec::new();
    let mut seen_refusal = false;
    while hellos.len() < 3 {
        let received = acceptor.frame().await;
        match &received.frame {
            ControlFrame::PoolHello(_) => hellos.push(received),
            ControlFrame::StateUpdate(_) => assert!(
                hellos.len() == 3
                    || received
                        .rejected
                        .as_deref()
                        .is_some_and(|reason| reason.starts_with("not a member")),
                "only state the hello did not cover: {received:?}"
            ),
            other => panic!("unexpected {other:?}"),
        }
        if hellos.len() == 1 && !seen_refusal {
            seen_refusal = true;
            let role = harness.role.clone();
            wait_until("the refusal in the status", move || {
                role.status()
                    == member_of(
                        STARGATE_ID,
                        MemberState::NotMember {
                            reason: AGAIN.to_owned(),
                        },
                    )
            })
            .await;
        }
    }
    assert_eq!(hellos[0].rejected.as_deref(), Some(AGAIN));
    assert_eq!(hellos[1].rejected.as_deref(), Some(AGAIN));
    assert_eq!(hellos[2].rejected, None);
    let first_gap = hellos[1].arrived - hellos[0].arrived;
    let second_gap = hellos[2].arrived - hellos[1].arrived;
    assert!(first_gap >= Duration::from_millis(200), "{first_gap:?}");
    assert!(
        second_gap >= Duration::from_millis(400),
        "backoff grows: {second_gap:?}"
    );
    let full = next_with_models(&mut acceptor).await;
    assert_eq!(models(&full), [MODEL_A, MODEL_B]);
    assert_eq!(full.rejected, None);
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;
    let stats = harness.role.stats();
    assert_eq!(
        (stats.hellos, stats.hello_retries, stats.reannouncements),
        (3, 2, 0)
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): a hello refused for good (here the
// routing key) is a configuration error: the stream announces and publishes nothing more and
// shows the refusal in the status, and the tunnel stays up so requests on it finish. A new
// declaration is announced.
#[tokio::test]
async fn a_permanent_hello_refusal_stops_announcing_and_keeps_the_tunnel() {
    const REFUSED: &str = "routing key is not the one declared for this pool";
    let harness = harness();
    let mut status = harness.role.status_watch();
    let (connection, peer, handshake) =
        connect(&harness.stargate, &harness.client, ack_with_heartbeat(100)).await;
    let (shutdown, serving) = serve(connection);
    let rules = Rules {
        routing_key: Some("team-b".to_owned()),
    };
    let mut acceptor = Acceptor::accept_with(peer, handshake, rules).await;

    let (refused, state) = opening(&mut acceptor).await;
    hello(&refused);
    assert_eq!(refused.rejected.as_deref(), Some(REFUSED));
    assert_eq!(
        state.rejected.as_deref(),
        Some("not a member: send poolHello first")
    );
    let refusal = member_of(
        STARGATE_ID,
        MemberState::NotMember {
            reason: REFUSED.to_owned(),
        },
    );
    loop {
        if within(status.changed()).await == refusal {
            break;
        }
    }
    // Updates and heartbeats sent while the hello was on its way may still come, refused; the
    // relay's counters show that nothing is sent once the refusal is known.
    let sent = |stats: RelayStats| (stats.hellos, stats.state_updates, stats.heartbeats);
    let known = sent(harness.role.stats());
    harness.load.set(MODEL_A, 5, 5);
    harness.role.load_changed();
    let late = acceptor.collect_for(Duration::from_millis(1_000)).await;
    assert!(
        late.iter().all(|received| {
            matches!(received.frame, ControlFrame::StateUpdate(_))
                && received.rejected.as_deref() == Some("not a member: send poolHello first")
        }),
        "only state sent before the refusal: {late:?}"
    );
    assert_eq!(
        sent(harness.role.stats()),
        known,
        "no hello, update or heartbeat after a permanent refusal"
    );
    let response = crate::client::tests::request(&acceptor.peer.connection, "/x", &["x"]).await;
    assert_eq!((response.status, response.body), (201, b"x".to_vec()));
    assert!(!serving.is_finished());
    assert_eq!(harness.role.status(), refusal);
    assert_eq!(harness.role.stats().hello_retries, 0);

    let mut fixed = declaration();
    fixed.routing_key = Some("team-b".to_owned());
    harness.role.set_declaration(fixed).unwrap();
    let accepted = acceptor.frame().await;
    hello(&accepted);
    assert_eq!(accepted.rejected, None);
    assert_eq!(models(&acceptor.frame().await), [MODEL_A, MODEL_B]);
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PXY-01 (SRD RES-07), D-PRL-01 (SRD PRL-01): a pool Stargate refuses for good is not redialed in
// a fast loop: Stargate closes each tunnel for want of an accepted hello, each stream sends one
// hello, and the reconnect backoff keeps growing (a short-lived connection does not reset it). The
// status keeps the refusal between connections.
//
// Nothing here depends on how fast a loaded machine runs: the in-process Stargate closes each
// tunnel once the relay has handled the refusal (as its hello timeout would, later), and a
// collector task records every status the replica tunnel takes, with the relay status at that
// moment, instead of sampling them.
#[tokio::test]
async fn a_refused_pool_does_not_loop_through_reconnects() {
    const REFUSED: &str = "routing key is not the one declared for this pool";
    /// Tunnels closed for want of an accepted hello; the next one is refused and left open.
    const CLOSED: usize = 3;
    let mut harness = harness();
    let mut config = harness.stargate.config();
    config.backoff = BackoffConfig {
        initial: Duration::from_millis(100),
        max: Duration::from_millis(800),
        reset_after: Duration::from_secs(60),
    };
    // Room for the control stream's end after each close, so the client never aborts it.
    config.close_linger = Duration::from_secs(1);
    harness.client = TunnelClient::new(config, Echo)
        .unwrap()
        .with_connected_stargates(harness.registry.clone())
        .with_control_hook(harness.role.hook());
    let refused = member_of(
        STARGATE_ID,
        MemberState::NotMember {
            reason: REFUSED.to_owned(),
        },
    );
    let rules = Rules {
        routing_key: Some("team-b".to_owned()),
    };
    let endpoint = harness.stargate.endpoint.clone();
    let tunnels_refused = Arc::new(Mutex::new(0usize));
    let accepting = tokio::spawn({
        let role = harness.role.clone();
        let refused = refused.clone();
        let tunnels_refused = tunnels_refused.clone();
        async move {
            let mut acceptors = Vec::new();
            while let Some(incoming) = endpoint.accept().await {
                let Ok(connection) = incoming.await else {
                    continue;
                };
                let peer = Peer {
                    connection: connection.clone(),
                };
                let handshake = peer.answer(ack_with_heartbeat(100)).await;
                // The control stream opens with its hello: the stream's status is `Joining` now,
                // until the relay has handled the refusal.
                acceptors.push(Acceptor::accept_with(peer, handshake, rules.clone()).await);
                let role = role.clone();
                let expected = refused.clone();
                wait_until("the refusal handled", move || role.status() == expected).await;
                let mut count = tunnels_refused.lock().unwrap();
                *count += 1;
                if *count <= CLOSED {
                    connection.close(0u32.into(), b"no poolHello");
                }
            }
        }
    });
    let (replica, mut status) = harness.client.replica(harness.stargate.target()).unwrap();
    let observed = Arc::new(Mutex::new(Vec::new()));
    let collector = tokio::spawn({
        let role = harness.role.clone();
        let observed = observed.clone();
        async move {
            loop {
                let replica_status = status.borrow_and_update().clone();
                observed
                    .lock()
                    .unwrap()
                    .push((replica_status, role.status()));
                if status.changed().await.is_err() {
                    return;
                }
            }
        }
    });
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));

    wait_until("every tunnel refused", || {
        *tunnels_refused.lock().unwrap() == CLOSED + 1
    })
    .await;
    // Each end counts as a failure: attempts 1, 2, 3 back off 100-200, 200-400, 400-800 ms.
    let retries: Vec<_> = observed
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(replica_status, relay_status)| match replica_status {
            ReplicaStatus::Retrying {
                attempt, retry_in, ..
            } => Some((*attempt, *retry_in, relay_status.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        retries
            .iter()
            .map(|(attempt, ..)| *attempt)
            .collect::<Vec<_>>(),
        [1, 2, 3],
        "{retries:?}"
    );
    for (attempt, retry_in, relay_status) in &retries {
        let floor = Duration::from_millis(100 * (1 << (attempt - 1)));
        assert!(
            floor <= *retry_in && *retry_in <= floor * 2,
            "attempt {attempt}: {retry_in:?}"
        );
        assert_eq!(
            relay_status, &refused,
            "attempt {attempt}: the refusal stays between connections"
        );
    }
    let stats = harness.role.stats();
    assert_eq!(stats.sessions, 4, "{stats:?}");
    assert_eq!(
        stats.hellos, stats.sessions,
        "one hello per stream: {stats:?}"
    );
    assert_eq!(stats.hello_retries, 0);

    shutdown.cancel();
    within(run).await.unwrap();
    within(collector).await.unwrap();
    accepting.abort();
}

// D-SG-21 (SRD RES-08, DSC-03, SVC-03): on goAway the tunnel drains through the client's drain and
// the stream sends nothing more; it is finished when the drain is done.
#[tokio::test]
async fn go_away_drains_the_tunnel() {
    let harness = harness();
    let (mut acceptor, _shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;

    acceptor.go_away(now_unix_ms() + 25_000);
    let end = within(serving).await.unwrap();
    assert!(
        matches!(end, ConnectionEnd::Drained(DrainReport { .. })),
        "{end:?}"
    );
    assert!(
        acceptor.next().await.is_none(),
        "stream finished, nothing sent"
    );
    // After goAway Stargate reads no more of the stream, so whether its end arrives as a FIN or
    // with the connection close does not matter here (unlike the replica shutdown below).
    assert_eq!(harness.role.stats().go_aways, 1);
    assert!(harness.registry.ids().is_empty());
    let role = harness.role.clone();
    wait_until("the status entry of the finished stream to go", move || {
        role.status().is_empty()
    })
    .await;
}

/// The state of `model` in the next `stateUpdate` that reports it, skipping every other frame
/// (a hello after a change of the connected Stargate replicas, heartbeats, updates of other
/// models).
async fn next_report_of(acceptor: &mut Acceptor, model: &str) -> ModelState {
    loop {
        let received = acceptor.frame().await;
        if let ControlFrame::StateUpdate(update) = &received.frame
            && let Some(state) = update.models.iter().find(|state| state.model == model)
        {
            return state.clone();
        }
    }
}

// D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-PXY-06 (SRD PXY-09, MDL-09): a drain from Stargate is
// reported as `draining` for every active model, to that Stargate, until a drain that is not in
// force ends it; an inactive model stays inactive and admission is unchanged. The pool drain
// shows it, with the deadline and names, and each `drain` frame is counted.
#[tokio::test]
async fn a_pool_drain_is_reported_until_it_ends() {
    let harness = harness();
    harness.load.set_status(MODEL_B, ModelStatus::Inactive);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    let mut drains = harness.role.pool_drain_watch();
    assert_eq!(harness.role.pool_drain(), None);

    let deadline = now_unix_ms() + 60_000;
    acceptor.drain(Drain::in_force(deadline, ["driver-upgrade", "INC-1234"]));
    let draining = next_with_models(&mut acceptor).await;
    assert_eq!(
        models(&draining),
        [MODEL_A],
        "only the model whose status changed"
    );
    let state = &update(&draining).models[0];
    assert_eq!(state.status, Some(ModelStatus::Draining));
    assert_eq!(
        state.admission,
        Some(Admission::Open),
        "admission is unchanged"
    );
    let expected = PoolDrain {
        deadline_unix_ms: Some(deadline),
        names: BTreeSet::from(["INC-1234".to_owned(), "driver-upgrade".to_owned()]),
        stargates: BTreeSet::from([STARGATE_ID.to_owned()]),
    };
    assert_eq!(within(drains.changed()).await, Some(expected.clone()));
    assert_eq!(harness.role.pool_drain(), Some(expected));
    assert_eq!(harness.role.stats().drains_received, 1);

    // The load source keeps saying active; the stream keeps reporting draining.
    harness.load.set(MODEL_A, 9, 9);
    harness.role.load_changed();
    let later = next_report_of(&mut acceptor, MODEL_A).await;
    assert_eq!(later.status, Some(ModelStatus::Draining));
    assert_eq!(later.stats.unwrap().queue_size, Some(9));

    // A new deadline changes the pool drain, and no model's status.
    acceptor.drain(Drain::in_force(deadline - 30_000, ["driver-upgrade"]));
    let changed = within(drains.changed()).await.unwrap();
    assert_eq!(changed.deadline_unix_ms, Some(deadline - 30_000));
    assert_eq!(changed.names, BTreeSet::from(["driver-upgrade".to_owned()]));
    assert!(
        acceptor
            .collect_for(Duration::from_millis(200))
            .await
            .is_empty(),
        "nothing to report"
    );

    // The drain ends: active again.
    acceptor.drain(Drain::default());
    let ended = next_report_of(&mut acceptor, MODEL_A).await;
    assert_eq!(ended.status, Some(ModelStatus::Active));
    assert_eq!(within(drains.changed()).await, None);
    assert_eq!(harness.role.pool_drain(), None);
    let stats = harness.role.stats();
    assert_eq!((stats.drains_received, stats.rejections), (3, 0));
    assert_eq!(
        acceptor.state().shares[MODEL_B].status,
        Some(ModelStatus::Inactive)
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-SG-23 (SRD MDL-07, DSC-11), D-PXY-06 (SRD PXY-09): the pool drain is draining while any live
// stream says so, with the earliest deadline and every name; each stream reports draining only
// to its own Stargate replica; a stream's drain goes when the stream ends.
#[tokio::test]
async fn the_pool_drain_merges_live_streams_and_forgets_ended_ones() {
    const WEST: &str = "stargate-us-west-0";
    let harness = harness();
    let (mut east, east_shutdown, east_serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut east).await;
    let west_ack = HandshakeAck {
        stargate_id: Some(WEST.to_owned()),
        ..ack_with_heartbeat(60_000)
    };
    let (mut west, west_shutdown, west_serving) = open(&harness, west_ack).await;
    opening(&mut west).await;

    east.drain(Drain::in_force(2_000_000, ["regional"]));
    assert_eq!(
        next_report_of(&mut east, MODEL_A).await.status,
        Some(ModelStatus::Draining)
    );
    harness.load.set(MODEL_A, 5, 5);
    harness.role.load_changed();
    assert_eq!(
        next_report_of(&mut west, MODEL_A).await.status,
        Some(ModelStatus::Active),
        "west does not drain the pool: it reads active"
    );

    west.drain(Drain::in_force(1_000_000, ["global"]));
    assert_eq!(
        next_report_of(&mut west, MODEL_A).await.status,
        Some(ModelStatus::Draining)
    );
    let role = harness.role.clone();
    wait_until("both drains merged", move || {
        role.pool_drain()
            == Some(PoolDrain {
                deadline_unix_ms: Some(1_000_000),
                names: BTreeSet::from(["global".to_owned(), "regional".to_owned()]),
                stargates: BTreeSet::from([STARGATE_ID.to_owned(), WEST.to_owned()]),
            })
    })
    .await;

    west.drain(Drain::default());
    assert_eq!(
        next_report_of(&mut west, MODEL_A).await.status,
        Some(ModelStatus::Active)
    );
    let role = harness.role.clone();
    wait_until("west's drain ended", move || {
        role.pool_drain()
            == Some(PoolDrain {
                deadline_unix_ms: Some(2_000_000),
                names: BTreeSet::from(["regional".to_owned()]),
                stargates: BTreeSet::from([STARGATE_ID.to_owned()]),
            })
    })
    .await;

    // East's stream ends: no live stream says the pool drains.
    let mut drains = harness.role.pool_drain_watch();
    east_shutdown.cancel();
    within(east_serving).await.unwrap();
    assert_eq!(within(drains.changed()).await, None);
    assert_eq!(harness.role.pool_drain(), None);

    west_shutdown.cancel();
    within(west_serving).await.unwrap();
}

// D-SG-23 (SRD MDL-07, DSC-11): a stream that ends abruptly forgets its drain, as an orderly end
// does (the entry goes in `Registration::drop`): Stargate ending the control stream, then a
// connection closing under its stream.
#[tokio::test]
async fn an_abruptly_ended_stream_forgets_its_drain() {
    const WEST: &str = "stargate-us-west-0";
    let harness = harness();
    let (mut east, _east_shutdown, east_serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut east).await;
    let west_ack = HandshakeAck {
        stargate_id: Some(WEST.to_owned()),
        ..ack_with_heartbeat(60_000)
    };
    let (mut west, _west_shutdown, west_serving) = open(&harness, west_ack).await;
    opening(&mut west).await;
    east.drain(Drain::in_force(2_000_000, ["east"]));
    west.drain(Drain::in_force(1_000_000, ["west"]));
    let role = harness.role.clone();
    wait_until("both drains recorded", move || {
        role.pool_drain()
            .is_some_and(|drain| drain.stargates.len() == 2)
    })
    .await;

    // Stargate ends east's control stream: the relay drains that tunnel and forgets its drain.
    east.end_stream();
    let role = harness.role.clone();
    wait_until("east's drain forgotten", move || {
        role.pool_drain()
            == Some(PoolDrain {
                deadline_unix_ms: Some(1_000_000),
                names: BTreeSet::from(["west".to_owned()]),
                stargates: BTreeSet::from([WEST.to_owned()]),
            })
    })
    .await;
    assert!(
        matches!(
            within(east_serving).await.unwrap(),
            ConnectionEnd::Drained(_)
        ),
        "the tunnel drains when Stargate ends its control stream"
    );

    // West's connection closes under its stream.
    west.peer.connection.close(0_u32.into(), b"gone");
    let role = harness.role.clone();
    wait_until("west's drain forgotten", move || {
        role.pool_drain().is_none()
    })
    .await;
    within(west_serving).await.unwrap();
    assert_eq!(harness.role.stats().drains_received, 2);
}

// D-SG-23 (SRD DSC-11), D-PRL-03 (SRD PRL-03, PRL-06): a drain is not an answer. It arrives while
// frames wait for their acks, takes no slot of the window and consumes no ack: every later ack
// still matches its frame (an ack without a frame would be counted as a rejection).
#[tokio::test]
async fn a_drain_leaves_the_ack_window_alone() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;

    acceptor.stall(Duration::from_millis(500));
    for queue in 10..20 {
        harness.load.set(MODEL_A, queue, 1);
        harness.role.load_changed();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    acceptor.drain(Drain::in_force(now_unix_ms() + 60_000, ["d"]));
    let frames = acceptor.collect_for(Duration::from_millis(1_500)).await;
    assert!(
        frames.iter().all(|received| received.rejected.is_none()),
        "{frames:?}"
    );
    let last = frames
        .iter()
        .rev()
        .find_map(|received| match &received.frame {
            ControlFrame::StateUpdate(update) => {
                update.models.iter().find(|state| state.model == MODEL_A)
            }
            _ => None,
        })
        .expect("model-a reported");
    assert_eq!(last.status, Some(ModelStatus::Draining));
    assert_eq!(last.stats.as_ref().unwrap().queue_size, Some(19));
    assert!(acceptor.state().max_unanswered <= MAX_UNANSWERED_FRAMES);
    let stats = harness.role.stats();
    assert_eq!((stats.drains_received, stats.rejections), (1, 0));
    assert_eq!(
        harness.role.status(),
        member_of(STARGATE_ID, MemberState::Member)
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-SG-23 (SRD MDL-07, DSC-11): the merge: draining if any stream says so; the earliest deadline
// among those that sent one; every name; only the draining streams' Stargate replicas.
#[test]
fn stream_drains_merge_into_the_pool_drain() {
    use super::role::{StreamDrain, merge_drains};
    let stream = |stargate: &str, drain: Drain| StreamDrain {
        stargate: stargate.to_owned(),
        drain,
    };
    let no_deadline = Drain {
        draining: true,
        deadline_unix_ms: None,
        names: vec!["y".to_owned()],
    };
    assert_eq!(merge_drains(&[] as &[StreamDrain]), None);
    assert_eq!(merge_drains(&[stream("a", Drain::default())]), None);
    let merged = merge_drains(&[
        stream("a", Drain::in_force(5_000, ["x"])),
        stream("b", no_deadline.clone()),
        stream("c", Drain::in_force(3_000, ["x", "z"])),
        stream("d", Drain::default()),
    ])
    .unwrap();
    assert_eq!(merged.deadline_unix_ms, Some(3_000));
    assert_eq!(
        merged.names,
        BTreeSet::from(["x", "y", "z"].map(str::to_owned))
    );
    assert_eq!(
        merged.stargates,
        BTreeSet::from(["a", "b", "c"].map(str::to_owned))
    );
    let merged = merge_drains(&[stream("b", no_deadline)]).unwrap();
    assert_eq!(merged.deadline_unix_ms, None);
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-06 (SRD PXY-09, MDL-09): a replica's shutdown reports every
// model as draining (never withdraw), refuses new streams,
// finishes the in-flight request, then finishes the control stream.
#[tokio::test]
async fn replica_shutdown_reports_draining_then_finishes_the_stream() {
    let (started_tx, mut started) = mpsc::unbounded_channel();
    let (release, release_rx) = watch::channel(false);
    let handler = Held {
        started: started_tx,
        release: release_rx,
    };
    let mut harness = harness_with(handler.clone(), declaration(), |builder| builder);
    // Room for the control stream's end to be acknowledged before the close, on a loaded machine.
    let mut config = harness.stargate.config();
    config.close_linger = Duration::from_secs(1);
    harness.client = TunnelClient::new(config, handler)
        .unwrap()
        .with_connected_stargates(harness.registry.clone())
        .with_control_hook(harness.role.hook());
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(200)).await;
    opening(&mut acceptor).await;

    let (mut send, mut in_flight) = open_request(&acceptor.peer.connection, "/hold", &[]).await;
    send.finish().unwrap();
    within(started.recv()).await.unwrap();

    let (reported, draining) = tokio::join!(
        harness.role.report_replica_draining(Duration::from_secs(5)),
        next_with_models(&mut acceptor)
    );
    assert!(reported, "Stargate answered the draining report");
    assert_eq!(models(&draining), [MODEL_A, MODEL_B]);
    assert!(
        update(&draining)
            .models
            .iter()
            .all(|state| state.status == Some(ModelStatus::Draining))
    );
    assert_eq!(harness.role.phase(), RolePhase::ReplicaDraining);

    shutdown.cancel();
    let late = crate::client::tests::request(&acceptor.peer.connection, "/late", &["x"]).await;
    assert_eq!(late.status, 503, "new streams are refused with draining");
    release.send(true).unwrap();
    let done = read_response(&mut in_flight).await;
    assert_eq!((done.status, done.body), (200, b"done".to_vec()));

    let mut frames = Vec::new();
    while let Some(received) = acceptor.next().await {
        frames.push(received);
    }
    assert_eq!(
        acceptor.state().finished,
        Some(true),
        "the control stream is finished, not cut by the connection close"
    );
    for received in &frames {
        match &received.frame {
            ControlFrame::StateUpdate(update) => assert!(
                update
                    .models
                    .iter()
                    .all(|state| state.status == Some(ModelStatus::Draining))
            ),
            other => panic!("only draining state while shutting down: {other:?}"),
        }
    }
    let end = within(serving).await.unwrap();
    assert!(
        matches!(
            end,
            ConnectionEnd::Shutdown(DrainReport {
                aborted_streams: 0,
                ..
            })
        ),
        "{end:?}"
    );
    assert_eq!(harness.role.stats().withdraws, 0);
}

// D-DSC-05 (SRD DSC-05, OBS-11): the connected Stargate replicas are announced, again on every
// change of the set; another connection to a known replica changes nothing.
#[tokio::test]
async fn connected_stargate_changes_are_announced() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    let (first, _) = opening(&mut acceptor).await;
    assert_eq!(hello(&first).connected_stargates, [STARGATE_ID]);

    let other = harness.registry.connect("eu-west/stargate-1");
    let added = acceptor.frame().await;
    assert_eq!(
        hello(&added).connected_stargates,
        ["eu-west/stargate-1", STARGATE_ID]
    );
    let overlap = harness.registry.connect(STARGATE_ID);
    assert!(
        acceptor
            .collect_for(Duration::from_millis(200))
            .await
            .is_empty(),
        "nothing changed in the set"
    );
    drop(other);
    let removed = acceptor.frame().await;
    assert_eq!(hello(&removed).connected_stargates, [STARGATE_ID]);
    drop(overlap);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): a declaration change (weight, features, a model) is
// announced on every stream, then the state of models not published yet; an invalid declaration
// is refused.
#[tokio::test]
async fn declaration_changes_are_announced() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    harness.load.set("model-c", 4, 4);

    let mut changed = declaration();
    changed.weight = Some(80);
    changed.features.push(Feature::StatefulResponses);
    changed
        .models
        .push(crate::wire::control::ModelAnnouncement {
            name: "model-c".to_owned(),
            metadata: vec![("context".to_owned(), "128k".to_owned())],
        });
    harness.role.set_declaration(changed.clone()).unwrap();
    let announced = acceptor.frame().await;
    let hello = hello(&announced);
    assert_eq!(hello.weight, Some(80));
    assert_eq!(hello.features, ["kv_aware_selection", "stateful_responses"]);
    assert_eq!(hello.models.len(), 3);
    assert_eq!(hello.desired_state, None);
    let state = acceptor.frame().await;
    assert_eq!(models(&state), ["model-c"], "only the newly declared model");

    let mut invalid = changed.clone();
    invalid.weight = Some(101);
    assert!(harness.role.set_declaration(invalid).is_err());
    harness.role.set_declaration(changed).unwrap();
    assert!(
        acceptor
            .collect_for(Duration::from_millis(200))
            .await
            .is_empty(),
        "an invalid or unchanged declaration sends nothing"
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): withdraw only on the explicit call, once per stream; then the
// process announces nothing, not even after "not a member".
#[tokio::test]
async fn withdraw_is_sent_once_then_nothing() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(100)).await;
    opening(&mut acceptor).await;

    let (answered, withdraw) = tokio::join!(
        harness
            .role
            .withdraw("pool declaration deleted", Duration::from_secs(5)),
        async {
            loop {
                let received = acceptor.frame().await;
                if matches!(received.frame, ControlFrame::Withdraw(_)) {
                    return received;
                }
            }
        }
    );
    assert!(answered);
    let ControlFrame::Withdraw(withdraw) = withdraw.frame else {
        unreachable!();
    };
    assert_eq!(withdraw.reason, "pool declaration deleted");
    assert!(!acceptor.state().member);
    // D-PRL-02 (SRD PRL-02, DSC-07): answered, so no longer a member.
    assert_eq!(harness.role.status(), withdrawn_status());

    harness.load.set(MODEL_A, 50, 50);
    harness.role.load_changed();
    assert!(
        acceptor
            .collect_for(Duration::from_millis(400))
            .await
            .is_empty(),
        "nothing after withdraw"
    );
    assert_eq!(harness.role.stats().withdraws, 1);

    shutdown.cancel();
    within(serving).await.unwrap();
}

/// The status of the one stream once Stargate answered its `withdraw`.
fn withdrawn_status() -> BTreeMap<String, MemberState> {
    member_of(
        STARGATE_ID,
        MemberState::NotMember {
            reason: "pool withdrawn".to_owned(),
        },
    )
}

/// The declaration at `generation`.
fn declaration_at(generation: Option<u64>) -> PoolDeclaration {
    let mut declaration = declaration();
    declaration.generation = generation;
    declaration
}

/// Withdraws through `harness`'s role and returns the `withdraw` frame the stream sent.
async fn withdraw_and_read<H: TunnelHandler>(
    harness: &Harness<H>,
    acceptor: &mut Acceptor,
) -> crate::wire::control::Withdraw {
    let (answered, received) = tokio::join!(
        harness
            .role
            .withdraw("pool declaration deleted", Duration::from_secs(5)),
        async {
            loop {
                let received = acceptor.frame().await;
                if matches!(received.frame, ControlFrame::Withdraw(_)) {
                    return received;
                }
            }
        }
    );
    assert!(answered);
    let ControlFrame::Withdraw(withdraw) = received.frame else {
        unreachable!();
    };
    withdraw
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-API-05 (SRD DSC-07): the declaration's generation is sent in
// every poolHello and in withdraw, and the role remembers what it withdrew.
#[tokio::test]
async fn the_generation_is_sent_in_the_hello_and_the_withdraw() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    let (first, _) = opening(&mut acceptor).await;
    assert_eq!(hello(&first).declaration_generation, Some(5));
    assert_eq!(harness.role.withdrawn_generation(), None);

    let withdraw = withdraw_and_read(&harness, &mut acceptor).await;
    assert_eq!(withdraw.declaration_generation, Some(5));
    assert_eq!(
        harness.role.phase(),
        RolePhase::Withdrawn {
            reason: "pool declaration deleted".to_owned(),
            generation: Some(5),
        }
    );
    assert_eq!(harness.role.withdrawn_generation(), Some(5));

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): a recreated declaration (generation N+1) ends the withdrawal
// without a restart: the open stream announces it again with a full poolHello and full state, a
// stream opened afterwards (the embedder dialing again) announces it too, and a later withdraw
// sends the new generation. Lower and equal generations, before it, change nothing.
#[tokio::test]
async fn a_higher_generation_rejoins_after_a_withdraw() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    withdraw_and_read(&harness, &mut acceptor).await;
    assert_eq!(harness.role.status(), withdrawn_status());
    let mut phases = harness.role.phase_watch();

    for stale in [Some(4), Some(5)] {
        harness.role.set_declaration(declaration_at(stale)).unwrap();
        assert!(
            matches!(harness.role.phase(), RolePhase::Withdrawn { .. }),
            "{stale:?}"
        );
    }
    assert!(
        acceptor
            .collect_for(Duration::from_millis(300))
            .await
            .is_empty(),
        "nothing announced for an equal or lower generation"
    );

    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    assert_eq!(within(phases.changed()).await, RolePhase::Serving);
    assert_eq!(harness.role.withdrawn_generation(), None);
    let (again, full) = opening(&mut acceptor).await;
    assert_eq!(again.rejected, None);
    assert_eq!(hello(&again).declaration_generation, Some(6));
    assert_eq!(models(&full), [MODEL_A, MODEL_B], "the full state");
    assert!(acceptor.state().member);
    let role = harness.role.clone();
    wait_until("membership again", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    // A stream opened after the rejoin (the embedder dialed again) announces at once.
    let (mut second, second_shutdown, second_serving) =
        open(&harness, ack_with_heartbeat(60_000)).await;
    let (second_hello, _) = opening(&mut second).await;
    assert_eq!(hello(&second_hello).declaration_generation, Some(6));
    second_shutdown.cancel();
    within(second_serving).await.unwrap();

    // The next deletion withdraws the new generation.
    let withdraw = withdraw_and_read(&harness, &mut acceptor).await;
    assert_eq!(withdraw.declaration_generation, Some(6));
    assert_eq!(harness.role.stats().withdraws, 2);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): a rejoin that comes while the stream's `withdraw` waits for a
// slot in the ack window supersedes it. Sent late, the stale `withdraw` would drop the pool the
// stream now announces and leave it quiet; instead the stream announces the new generation.
#[tokio::test]
async fn a_rejoin_before_the_withdraw_is_written_supersedes_it() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    // Stargate holds its answers while load changes fill the stream's ack window.
    let answered = acceptor.state().answered;
    let read = acceptor.stall(Duration::from_secs(2));
    for queue in 1..=100 {
        if acceptor.state().arrived >= read + MAX_UNANSWERED_FRAMES {
            break;
        }
        harness.load.set(MODEL_A, queue, 1);
        harness.role.load_changed();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(acceptor.state().arrived, read + MAX_UNANSWERED_FRAMES);

    // The deletion: the stream's `withdraw` waits for a slot.
    let withdrawing = tokio::spawn({
        let role = harness.role.clone();
        async move {
            role.withdraw("pool declaration deleted", Duration::from_millis(200))
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(matches!(
        harness.role.phase(),
        RolePhase::Withdrawn {
            generation: Some(5),
            ..
        }
    ));
    // The declaration is recreated before the window frees.
    assert_eq!(acceptor.state().answered, answered, "still stalled");
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    assert_eq!(harness.role.phase(), RolePhase::Serving);
    assert!(
        !within(withdrawing).await.unwrap(),
        "the superseded withdraw is never answered"
    );

    // After the stall: the held updates, then the new generation, and no `withdraw`.
    let again = loop {
        let received = acceptor.frame().await;
        match &received.frame {
            ControlFrame::PoolHello(_) => break received,
            ControlFrame::StateUpdate(_) => {}
            other => panic!("only the held updates before the hello: {other:?}"),
        }
    };
    assert_eq!(hello(&again).declaration_generation, Some(6));
    assert_eq!(again.rejected, None);
    // The stream goes on publishing.
    harness.load.set(MODEL_B, 7, 7);
    harness.role.load_changed();
    next_with_models(&mut acceptor).await;
    assert!(acceptor.state().member);
    assert_eq!(
        harness.role.status(),
        member_of(STARGATE_ID, MemberState::Member)
    );
    assert_eq!(harness.role.stats().withdraws, 0);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): answers to frames sent before a rejoin no longer count. The late
// answer to the old `withdraw` does not answer the next `withdraw` call, which waits for its own.
#[tokio::test]
async fn answers_from_before_a_rejoin_do_not_count() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    // The `withdraw` goes out; Stargate holds its answer while the declaration is recreated, so
    // the answer arrives after the rejoin.
    let read = acceptor.stall(Duration::from_millis(500));
    assert!(
        !harness
            .role
            .withdraw("pool declaration deleted", Duration::from_millis(100))
            .await
    );
    assert_eq!(acceptor.state().arrived, read + 1, "the withdraw was sent");
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    let late = acceptor.frame().await;
    let ControlFrame::Withdraw(withdraw) = &late.frame else {
        panic!("expected the withdraw, got {:?}", late.frame);
    };
    assert_eq!(withdraw.declaration_generation, Some(5));
    let (again, _) = opening(&mut acceptor).await;
    assert_eq!(hello(&again).declaration_generation, Some(6));
    let role = harness.role.clone();
    wait_until("membership again", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    // The next deletion returns only once Stargate answered its own `withdraw`.
    let answered = acceptor.state().answered;
    acceptor.stall(Duration::from_millis(300));
    assert!(
        harness
            .role
            .withdraw("pool declaration deleted again", Duration::from_secs(5))
            .await
    );
    assert!(
        acceptor.state().answered > answered,
        "returned before Stargate answered"
    );
    let ControlFrame::Withdraw(withdraw) = acceptor.frame().await.frame else {
        panic!("expected the second withdraw");
    };
    assert_eq!(withdraw.declaration_generation, Some(6));
    assert_eq!(harness.role.status(), withdrawn_status());

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): a sibling replica withdrew the pool first, and Stargate refuses
// this replica's announcement with `pool withdrawn`. The role withdraws at the tombstone's
// generation: nothing more is announced, the refusing stream sends no `withdraw` (its Stargate
// replica knows), the embedder sees `Withdrawn`, and only a higher generation rejoins.
#[tokio::test]
async fn a_hello_refused_as_withdrawn_withdraws_the_role() {
    const REFUSED: &str = "pool withdrawn at generation 5";
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    let mut phases = harness.role.phase_watch();

    // The sibling's withdraw dropped this replica; Stargate holds the tombstone.
    acceptor
        .state()
        .hello_refusals
        .push_back(REFUSED.to_owned());
    acceptor.lose_membership();
    harness.load.set(MODEL_A, 3, 3);
    harness.role.load_changed();
    let refused = loop {
        let received = acceptor.frame().await;
        match &received.frame {
            ControlFrame::PoolHello(_) => break received,
            ControlFrame::StateUpdate(_) => {}
            other => panic!("expected the announcement again, got {other:?}"),
        }
    };
    assert_eq!(hello(&refused).declaration_generation, Some(5));
    assert_eq!(refused.rejected.as_deref(), Some(REFUSED));

    assert_eq!(
        within(phases.changed()).await,
        RolePhase::Withdrawn {
            reason: REFUSED.to_owned(),
            generation: Some(5),
        }
    );
    assert_eq!(harness.role.withdrawn_generation(), Some(5));
    assert_eq!(
        harness.role.status(),
        member_of(
            STARGATE_ID,
            MemberState::NotMember {
                reason: REFUSED.to_owned(),
            }
        )
    );
    // Frames sent before the refusal was handled are answered; then nothing more, and no
    // `withdraw`, also not for the embedder's own call.
    for received in acceptor.collect_for(Duration::from_millis(300)).await {
        assert!(
            matches!(received.frame, ControlFrame::StateUpdate(_)),
            "{received:?}"
        );
    }
    assert!(
        harness
            .role
            .withdraw("pool declaration deleted", Duration::from_secs(1))
            .await
    );
    harness.load.set(MODEL_A, 4, 4);
    harness.role.load_changed();
    let mut reweighted = declaration_at(Some(5));
    reweighted.weight = Some(30);
    harness.role.set_declaration(reweighted).unwrap();
    assert!(
        acceptor
            .collect_for(Duration::from_millis(400))
            .await
            .is_empty(),
        "nothing announced at the withdrawn generation"
    );
    let stats = harness.role.stats();
    assert_eq!((stats.withdraws, stats.hellos), (0, 2), "{stats:?}");

    // The declaration is recreated: the pool rejoins.
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    assert_eq!(within(phases.changed()).await, RolePhase::Serving);
    let (again, full) = opening(&mut acceptor).await;
    assert_eq!(hello(&again).declaration_generation, Some(6));
    assert_eq!(again.rejected, None);
    assert_eq!(models(&full), [MODEL_A, MODEL_B]);
    let role = harness.role.clone();
    wait_until("membership again", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): one Stargate replica refuses the announcement with `pool
// withdrawn` at a generation above the announced one (it holds the tombstone); the role withdraws
// at the tombstone's generation and sends `withdraw` at it on its other streams, so a Stargate
// replica without the tombstone (restarted, or new) gets it. The refusing stream sends nothing.
#[tokio::test]
async fn a_withdrawn_refusal_sends_withdraw_on_the_other_streams() {
    const REFUSED: &str = "pool withdrawn at generation 7";
    const OTHER: &str = "stargate-us-east-1";
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut refusing, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut refusing).await;
    let other_ack = HandshakeAck {
        stargate_id: Some(OTHER.to_owned()),
        ..ack_with_heartbeat(60_000)
    };
    let (mut other, other_shutdown, other_serving) = open(&harness, other_ack).await;
    opening(&mut other).await;
    let role = harness.role.clone();
    wait_until("membership of both", move || {
        let status = role.status();
        status.len() == 2 && status.values().all(|state| *state == MemberState::Member)
    })
    .await;

    // The first Stargate replica holds the tombstone; this replica announces again there.
    refusing
        .state()
        .hello_refusals
        .push_back(REFUSED.to_owned());
    refusing.lose_membership();
    harness.load.set(MODEL_A, 3, 3);
    harness.role.load_changed();
    let refused = loop {
        let received = refusing.frame().await;
        if matches!(received.frame, ControlFrame::PoolHello(_)) && received.rejected.is_some() {
            break received;
        }
    };
    assert_eq!(hello(&refused).declaration_generation, Some(5));
    assert_eq!(refused.rejected.as_deref(), Some(REFUSED));
    let withdraw = loop {
        let received = other.frame().await;
        match received.frame {
            ControlFrame::Withdraw(withdraw) => break withdraw,
            ControlFrame::PoolHello(_) | ControlFrame::StateUpdate(_) => {}
            frame => panic!("unexpected {frame:?}"),
        }
    };
    assert_eq!(withdraw.declaration_generation, Some(7), "the tombstone's");
    assert_eq!(
        harness.role.phase(),
        RolePhase::Withdrawn {
            reason: REFUSED.to_owned(),
            generation: Some(7),
        }
    );
    assert_eq!(
        harness.role.withdrawal(),
        Some(Withdrawal {
            cause: WithdrawalCause::Refused,
            generation: Some(7),
        })
    );
    assert!(!other.state().member);
    let role = harness.role.clone();
    wait_until("both streams withdrawn", move || {
        role.status()
            == BTreeMap::from([
                (
                    STARGATE_ID.to_owned(),
                    MemberState::NotMember {
                        reason: REFUSED.to_owned(),
                    },
                ),
                (
                    OTHER.to_owned(),
                    MemberState::NotMember {
                        reason: "pool withdrawn".to_owned(),
                    },
                ),
            ])
    })
    .await;
    // D-DEP-12 (SRD MDL-16, OBS-11): both read as the bounded code `pool_withdrawn`.
    for state in harness.role.status().values() {
        assert_eq!(state.refusal_code(), Some(REFUSAL_POOL_WITHDRAWN));
    }
    for received in refusing.collect_for(Duration::from_millis(300)).await {
        assert!(
            matches!(received.frame, ControlFrame::StateUpdate(_)),
            "only updates sent before the refusal was handled: {received:?}"
        );
    }
    assert_eq!(harness.role.stats().withdraws, 1);

    // Up to the tombstone's generation stays withdrawn; above it rejoins on both streams.
    harness
        .role
        .set_declaration(declaration_at(Some(7)))
        .unwrap();
    assert_eq!(harness.role.withdrawn_generation(), Some(7));
    harness
        .role
        .set_declaration(declaration_at(Some(8)))
        .unwrap();
    assert_eq!(harness.role.phase(), RolePhase::Serving);
    for acceptor in [&mut refusing, &mut other] {
        let (again, full) = opening(acceptor).await;
        assert_eq!(hello(&again).declaration_generation, Some(8));
        assert_eq!(again.rejected, None);
        assert_eq!(models(&full), [MODEL_A, MODEL_B]);
    }

    other_shutdown.cancel();
    within(other_serving).await.unwrap();
    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): a hello that raises the declaration generation is followed by
// the full state. A sibling's `withdraw` may have dropped this replica with the old generation;
// Stargate then admits the new announcement as from a new member, which holds no state, with the
// same ack as a re-announcement. A change at the same generation still sends only what changed.
#[tokio::test]
async fn a_raised_generation_is_followed_by_the_full_state() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;

    // A sibling's withdraw at 5 ended this replica's membership; the recreated declaration
    // reaches this replica before anything tells it so.
    acceptor.lose_membership();
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    let (again, full) = opening(&mut acceptor).await;
    assert_eq!(hello(&again).declaration_generation, Some(6));
    assert_eq!(again.rejected, None, "admitted as a new member");
    assert_eq!(
        models(&full),
        [MODEL_A, MODEL_B],
        "every model, though none changed"
    );
    {
        let state = acceptor.state();
        assert!(state.member);
        assert_eq!(
            state.shares.keys().map(String::as_str).collect::<Vec<_>>(),
            [MODEL_A, MODEL_B]
        );
    }

    let mut reweighted = declaration_at(Some(6));
    reweighted.weight = Some(30);
    harness.role.set_declaration(reweighted).unwrap();
    let reannounced = acceptor.frame().await;
    assert_eq!(hello(&reannounced).weight, Some(30));
    assert!(
        acceptor
            .collect_for(Duration::from_millis(300))
            .await
            .is_empty(),
        "no state: nothing changed"
    );

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): a `pool withdrawn` refusal of an announcement older than the
// declaration (recreated meanwhile) does not withdraw the role: the new generation is announced.
#[tokio::test]
async fn a_withdrawn_refusal_of_an_older_generation_is_superseded() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;

    // Stargate holds both announcements while the declaration changes, then refuses the first.
    acceptor
        .state()
        .hello_refusals
        .push_back("pool withdrawn at generation 5".to_owned());
    let read = acceptor.stall(Duration::from_millis(500));
    let mut reweighted = declaration_at(Some(5));
    reweighted.weight = Some(30);
    harness.role.set_declaration(reweighted).unwrap();
    wait_until("the generation 5 announcement", || {
        acceptor.state().arrived > read
    })
    .await;
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();

    let mut hellos = Vec::new();
    while hellos.len() < 3 {
        let received = acceptor.frame().await;
        if let ControlFrame::PoolHello(hello) = &received.frame {
            hellos.push((hello.declaration_generation, received.rejected.clone()));
        }
    }
    assert_eq!(
        hellos,
        [
            (Some(5), Some("pool withdrawn at generation 5".to_owned())),
            (Some(6), None),
            (Some(6), None),
        ],
        "the refused one, the new generation, and once more in full after the refusal"
    );
    assert_eq!(harness.role.phase(), RolePhase::Serving);
    let role = harness.role.clone();
    wait_until("membership", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;
    assert_eq!(harness.role.stats().withdraws, 0);

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-06 (SRD PXY-09, MDL-09): a replica that drains does not
// return to serving: when the declaration is recreated, it rejoins draining, whether it reported
// draining before the withdraw or while withdrawn.
#[tokio::test]
async fn a_draining_replica_rejoins_draining() {
    for draining_first in [true, false] {
        let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
        let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
        opening(&mut acceptor).await;
        if draining_first {
            let (reported, _) = tokio::join!(
                harness.role.report_replica_draining(Duration::from_secs(5)),
                next_with_models(&mut acceptor)
            );
            assert!(reported);
            withdraw_and_read(&harness, &mut acceptor).await;
        } else {
            withdraw_and_read(&harness, &mut acceptor).await;
            // Nothing to send while withdrawn; only remembered.
            harness
                .role
                .report_replica_draining(Duration::from_millis(50))
                .await;
        }
        let mut phases = harness.role.phase_watch();

        harness
            .role
            .set_declaration(declaration_at(Some(6)))
            .unwrap();
        assert_eq!(
            within(phases.changed()).await,
            RolePhase::ReplicaDraining,
            "draining first: {draining_first}"
        );
        let (again, full) = opening(&mut acceptor).await;
        assert_eq!(hello(&again).declaration_generation, Some(6));
        assert_eq!(models(&full), [MODEL_A, MODEL_B]);
        assert!(
            update(&full)
                .models
                .iter()
                .all(|state| state.status == Some(ModelStatus::Draining)),
            "draining first: {draining_first}"
        );

        shutdown.cancel();
        within(serving).await.unwrap();
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07): a withdrawal without a generation (the withdraw carries none)
// lasts, for declarations without one, until the process restarts, as Stargate's incarnation fence
// has it; a declaration with any generation counts as higher than none and rejoins.
#[tokio::test]
async fn a_withdrawal_without_a_generation_ends_with_any_generation() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    let (first, _) = opening(&mut acceptor).await;
    assert_eq!(hello(&first).declaration_generation, None);
    let withdraw = withdraw_and_read(&harness, &mut acceptor).await;
    assert_eq!(withdraw.declaration_generation, None);
    assert_eq!(harness.role.withdrawn_generation(), None);
    let mut phases = harness.role.phase_watch();

    let mut changed = declaration_at(None);
    changed.weight = Some(10);
    harness.role.set_declaration(changed.clone()).unwrap();
    assert!(matches!(
        harness.role.phase(),
        RolePhase::Withdrawn {
            generation: None,
            ..
        }
    ));
    assert!(
        acceptor
            .collect_for(Duration::from_millis(300))
            .await
            .is_empty(),
        "nothing announced"
    );
    assert_eq!(harness.role.declaration(), changed, "stored, not announced");

    // A connection made while withdrawn announces nothing: its control stream sends no byte,
    // so Stargate never even sees it.
    let (connection, peer, _) = connect(
        &harness.stargate,
        &harness.client,
        ack_with_heartbeat(60_000),
    )
    .await;
    let (second_shutdown, second_serving) = serve(connection);
    assert!(
        tokio::time::timeout(Duration::from_millis(300), peer.connection.accept_bi())
            .await
            .is_err(),
        "no control frame"
    );
    second_shutdown.cancel();
    within(second_serving).await.unwrap();

    // The declaration comes back from the automation, with a generation: it rejoins.
    harness
        .role
        .set_declaration(declaration_at(Some(1)))
        .unwrap();
    assert_eq!(within(phases.changed()).await, RolePhase::Serving);
    let (again, full) = opening(&mut acceptor).await;
    assert_eq!(hello(&again).declaration_generation, Some(1));
    assert_eq!(again.rejected, None);
    assert_eq!(models(&full), [MODEL_A, MODEL_B]);

    shutdown.cancel();
    within(serving).await.unwrap();
}

/// A harness whose role has no declaration yet ([`RelayRole::builder_undeclared`]).
fn undeclared_harness() -> Harness<Echo> {
    let stargate = TestStargate::start();
    let load = Arc::new(TestLoad::default());
    load.set(MODEL_A, 3, 2);
    load.set(MODEL_B, 0, 1);
    let registry = ConnectedStargates::new();
    let role = RelayRole::builder_undeclared(BackendKind::Dynamo, load.clone(), registry.clone())
        .build()
        .unwrap();
    let client = TunnelClient::new(stargate.config(), Echo)
        .unwrap()
        .with_connected_stargates(registry.clone())
        .with_control_hook(role.hook());
    Harness {
        stargate,
        role,
        load,
        registry,
        client,
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): a role without a declaration starts
// withdrawn and announces nothing, also on a stream opened meanwhile; its first declaration, with
// or without a generation, joins on that stream; after that the usual rules apply.
#[tokio::test]
async fn an_undeclared_role_announces_nothing_until_its_first_declaration() {
    let harness = undeclared_harness();
    assert_eq!(
        harness.role.phase(),
        RolePhase::Withdrawn {
            reason: NO_DECLARATION.to_owned(),
            generation: None,
        }
    );
    assert!(harness.role.declaration().models.is_empty());
    assert_eq!(harness.role.withdrawn_generation(), None);
    assert_eq!(
        harness.role.withdrawal(),
        Some(Withdrawal {
            cause: WithdrawalCause::Undeclared,
            generation: None,
        })
    );
    assert!(harness.role.would_rejoin(None), "any declaration joins");
    assert!(harness.role.would_rejoin(Some(3)));
    assert_eq!(
        harness.role.await_withdrawn(Duration::from_secs(5)).await,
        WithdrawnWait::Answered,
        "nothing to answer"
    );

    // A stream opened without a declaration sends nothing.
    let (connection, peer, handshake) = connect(
        &harness.stargate,
        &harness.client,
        ack_with_heartbeat(60_000),
    )
    .await;
    let (shutdown, serving) = serve(connection);
    assert!(
        tokio::time::timeout(Duration::from_millis(300), peer.connection.accept_bi())
            .await
            .is_err(),
        "no control frame"
    );
    // D-DEP-12 (SRD MDL-16, OBS-11): its status says the role has no declaration (code `other`),
    // never that the pool was withdrawn.
    let role = harness.role.clone();
    wait_until("the stream's status", move || {
        role.status()
            == BTreeMap::from([(
                STARGATE_ID.to_owned(),
                MemberState::NotMember {
                    reason: NO_DECLARATION.to_owned(),
                },
            )])
    })
    .await;
    for state in harness.role.status().values() {
        assert_eq!(state.refusal_code(), Some(REFUSAL_OTHER));
    }

    // An invalid declaration is refused and changes nothing.
    assert!(
        harness
            .role
            .set_declaration(PoolDeclaration::new(BackendKind::Dynamo, [""]))
            .is_err()
    );
    assert!(
        harness.role.would_rejoin(None),
        "still without a declaration"
    );

    // The first declaration, without a generation: the stream announces it in full.
    let mut phases = harness.role.phase_watch();
    harness.role.set_declaration(declaration_at(None)).unwrap();
    assert_eq!(within(phases.changed()).await, RolePhase::Serving);
    let mut acceptor = Acceptor::accept(peer, handshake).await;
    let (first, full) = opening(&mut acceptor).await;
    assert_eq!(first.rejected, None);
    assert_eq!(hello(&first).models.len(), 2);
    assert_eq!(models(&full), [MODEL_A, MODEL_B]);
    assert!(!harness.role.would_rejoin(None), "serving");
    assert_eq!(harness.role.withdrawal(), None);

    // Now withdrawn without a generation: only a declaration with one rejoins.
    withdraw_and_read(&harness, &mut acceptor).await;
    assert!(!harness.role.would_rejoin(None));
    assert!(harness.role.would_rejoin(Some(1)));

    shutdown.cancel();
    within(serving).await.unwrap();
}

// D-PRL-02 (SRD PRL-02, DSC-07): `would_rejoin` answers what `set_declaration` then does: only a
// withdrawn role rejoins, for a strictly higher generation, or any generation after a withdrawal
// without one.
#[tokio::test]
async fn would_rejoin_answers_as_set_declaration_acts() {
    let role = RelayRole::builder(
        declaration_at(Some(5)),
        Arc::new(TestLoad::default()),
        ConnectedStargates::new(),
    )
    .build()
    .unwrap();
    assert!(!role.would_rejoin(Some(6)), "not withdrawn");
    assert!(!role.would_rejoin(None), "not withdrawn");
    assert_eq!(role.withdrawal(), None);

    assert!(role.withdraw("gone", Duration::from_millis(10)).await);
    assert_eq!(
        role.withdrawal(),
        Some(Withdrawal {
            cause: WithdrawalCause::Deleted,
            generation: Some(5),
        })
    );
    for (generation, rejoins) in [
        (None, false),
        (Some(4), false),
        (Some(5), false),
        (Some(6), true),
    ] {
        assert_eq!(role.would_rejoin(generation), rejoins, "{generation:?}");
    }
    for stale in [None, Some(4), Some(5)] {
        role.set_declaration(declaration_at(stale)).unwrap();
        assert_eq!(role.withdrawn_generation(), Some(5), "{stale:?}");
    }
    role.set_declaration(declaration_at(Some(6))).unwrap();
    assert_eq!(role.phase(), RolePhase::Serving);
    assert!(!role.would_rejoin(Some(7)), "serving again");
    assert_eq!(role.withdrawal(), None);

    // A withdrawal without a generation: any generation is higher than none.
    role.set_declaration(declaration_at(None)).unwrap();
    assert!(role.withdraw("gone again", Duration::from_millis(10)).await);
    assert_eq!(role.withdrawn_generation(), None);
    assert_eq!(
        role.withdrawal(),
        Some(Withdrawal {
            cause: WithdrawalCause::Deleted,
            generation: None,
        })
    );
    assert!(!role.would_rejoin(None));
    assert!(role.would_rejoin(Some(1)));
    role.set_declaration(declaration_at(None)).unwrap();
    assert!(matches!(role.phase(), RolePhase::Withdrawn { .. }));
    role.set_declaration(declaration_at(Some(1))).unwrap();
    assert_eq!(role.phase(), RolePhase::Serving);
}

/// Two streams of `harness`'s role: the first to [`STARGATE_ID`], the other to
/// `stargate-us-east-1`, both members.
struct TwoStreams {
    refusing: Acceptor,
    other: Acceptor,
    ends: Vec<(CancellationToken, tokio::task::JoinHandle<ConnectionEnd>)>,
}

impl TwoStreams {
    async fn open<H: TunnelHandler>(harness: &Harness<H>) -> Self {
        let (mut refusing, shutdown, serving) = open(harness, ack_with_heartbeat(60_000)).await;
        opening(&mut refusing).await;
        let other_ack = HandshakeAck {
            stargate_id: Some("stargate-us-east-1".to_owned()),
            ..ack_with_heartbeat(60_000)
        };
        let (mut other, other_shutdown, other_serving) = open(harness, other_ack).await;
        opening(&mut other).await;
        let role = harness.role.clone();
        wait_until("membership of both", move || {
            let status = role.status();
            status.len() == 2 && status.values().all(|state| *state == MemberState::Member)
        })
        .await;
        Self {
            refusing,
            other,
            ends: vec![(shutdown, serving), (other_shutdown, other_serving)],
        }
    }

    /// The first stream's Stargate replica refuses the next announcement with `reason`; waits
    /// until the role took it in (it withdrew on its own).
    async fn refuse<H: TunnelHandler>(&mut self, harness: &Harness<H>, reason: &str) {
        let mut phases = harness.role.phase_watch();
        self.refusing
            .state()
            .hello_refusals
            .push_back(reason.to_owned());
        self.refusing.lose_membership();
        harness.load.set(MODEL_A, 3, 3);
        harness.role.load_changed();
        assert!(matches!(
            within(phases.changed()).await,
            RolePhase::Withdrawn { .. }
        ));
    }

    async fn close(self) {
        for (shutdown, serving) in self.ends {
            shutdown.cancel();
            within(serving).await.unwrap();
        }
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07): after a `pool withdrawn` refusal, `await_withdrawn` waits for the
// answers to the `withdraw` the role sent on its other streams, and sends nothing itself; it
// returns at once when the role is not withdrawn.
#[tokio::test]
async fn await_withdrawn_waits_for_the_answers_without_sending() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let mut streams = TwoStreams::open(&harness).await;
    assert_eq!(
        harness.role.await_withdrawn(Duration::from_secs(5)).await,
        WithdrawnWait::NotWithdrawn
    );

    // The other Stargate replica holds its answers: its `withdraw` waits.
    streams.other.stall(Duration::from_secs(2));
    streams
        .refuse(&harness, "pool withdrawn at generation 5")
        .await;
    assert_eq!(
        harness
            .role
            .await_withdrawn(Duration::from_millis(100))
            .await,
        WithdrawnWait::TimedOut
    );
    assert!(
        streams.other.state().member,
        "the withdraw is not answered yet"
    );
    assert_eq!(
        harness.role.await_withdrawn(Duration::from_secs(5)).await,
        WithdrawnWait::Answered
    );
    assert!(!streams.other.state().member, "answered: withdrawn there");
    assert_eq!(harness.role.stats().withdraws, 1, "the fanned-out one only");
    assert!(
        matches!(harness.role.phase(), RolePhase::Withdrawn { .. }),
        "{:?}",
        harness.role.phase()
    );
    streams.close().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07): a declaration with a higher generation that ends the withdrawal
// during the wait ends `await_withdrawn` at once (`NotWithdrawn`: keep the tunnels), and nothing
// is withdrawn for the new declaration, as `withdraw` would have done.
#[tokio::test]
async fn await_withdrawn_returns_when_the_role_rejoins() {
    let harness = harness_with(Echo, declaration_at(Some(5)), |builder| builder);
    let mut streams = TwoStreams::open(&harness).await;
    let answered = streams.other.state().answered;
    streams.other.stall(Duration::from_secs(3));
    streams
        .refuse(&harness, "pool withdrawn at generation 5")
        .await;

    let waiting = tokio::spawn({
        let role = harness.role.clone();
        async move { role.await_withdrawn(Duration::from_secs(10)).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    harness
        .role
        .set_declaration(declaration_at(Some(6)))
        .unwrap();
    assert_eq!(within(waiting).await.unwrap(), WithdrawnWait::NotWithdrawn);
    assert_eq!(
        streams.other.state().answered,
        answered,
        "returned before the withdraw was answered"
    );
    assert_eq!(harness.role.phase(), RolePhase::Serving);
    assert_eq!(harness.role.stats().withdraws, 1, "nothing withdrawn at 6");

    // Both streams announce the new generation once Stargate answers again.
    for acceptor in [&mut streams.refusing, &mut streams.other] {
        loop {
            let received = acceptor.frame().await;
            if let ControlFrame::PoolHello(hello) = &received.frame
                && hello.declaration_generation == Some(6)
            {
                assert_eq!(received.rejected, None);
                break;
            }
        }
    }
    streams.close().await;
}

// D-PXY-13 (SRD PXY-12, PRC-03): the lifecycle calls return at once without streams; building a
// role and calling it spawns nothing.
#[tokio::test]
async fn lifecycle_calls_without_streams_return_at_once() {
    let role = RelayRole::builder(
        declaration(),
        Arc::new(TestLoad::default()),
        ConnectedStargates::new(),
    )
    .build()
    .unwrap();
    assert!(
        role.report_replica_draining(Duration::from_millis(10))
            .await
    );
    assert!(
        role.withdraw("gone", Duration::from_millis(10)).await,
        "no stream to wait for"
    );
    assert_eq!(role.stats(), RelayStats::default());
}

#[test]
fn builder_refuses_invalid_inputs() {
    let build = |declaration: PoolDeclaration, timing: RelayTiming| {
        RelayRole::builder(
            declaration,
            Arc::new(TestLoad::default()),
            ConnectedStargates::new(),
        )
        .timing(timing)
        .build()
    };
    let mut invalid = declaration();
    invalid.weight = Some(200);
    assert!(matches!(
        build(invalid, RelayTiming::default()),
        Err(RelayError::InvalidDeclaration(_))
    ));
    let zero = RelayTiming {
        coalesce: Duration::ZERO,
        ..RelayTiming::default()
    };
    assert!(matches!(
        build(declaration(), zero),
        Err(RelayError::InvalidTiming(_))
    ));
    let inverted = RelayTiming {
        hello_retry_initial: Duration::from_secs(60),
        ..RelayTiming::default()
    };
    assert!(matches!(
        build(declaration(), inverted),
        Err(RelayError::InvalidTiming(_))
    ));
}

/// Accepts every connection to `stargate`, answers the handshake and the control stream under
/// `rules`, and keeps the acceptors (the latest last).
fn accept_all(
    stargate: &TestStargate,
    rules: Rules,
) -> (tokio::task::JoinHandle<()>, Arc<Mutex<Vec<Acceptor>>>) {
    let acceptors = Arc::new(Mutex::new(Vec::new()));
    let endpoint = stargate.endpoint.clone();
    let kept = acceptors.clone();
    let accepting = tokio::spawn(async move {
        while let Some(incoming) = endpoint.accept().await {
            let Ok(connection) = incoming.await else {
                continue;
            };
            let peer = Peer { connection };
            let handshake = peer.answer(ack_with_heartbeat(100)).await;
            let acceptor = Acceptor::accept_with(peer, handshake, rules.clone()).await;
            kept.lock().unwrap().push(acceptor);
        }
    });
    (accepting, acceptors)
}

// D-PXY-05 (SRD PXY-08): the status entry of a replica goes with its tunnel. A permanent refusal
// outlives the control stream in the status; it goes when the replica tunnel stops for good.
#[tokio::test]
async fn a_stopped_replica_tunnel_leaves_no_status_entry() {
    const REFUSED: &str = "routing key is not the one declared for this pool";
    let harness = harness();
    let rules = Rules {
        routing_key: Some("team-b".to_owned()),
    };
    let (accepting, _acceptors) = accept_all(&harness.stargate, rules);
    let (replica, _status) = harness.client.replica(harness.stargate.target()).unwrap();
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));
    let refused = member_of(
        STARGATE_ID,
        MemberState::NotMember {
            reason: REFUSED.to_owned(),
        },
    );
    let role = harness.role.clone();
    wait_until("the refusal", move || role.status() == refused).await;

    shutdown.cancel();
    assert_eq!(within(run).await.unwrap(), ReplicaEnd::Shutdown);
    let role = harness.role.clone();
    wait_until("the entry gone with the tunnel", move || {
        role.status().is_empty()
    })
    .await;
    accepting.abort();
}

// D-SG-21 (SRD RES-08, DSC-03), D-DSC-03 (SRD PRL-05): after goAway a replica tunnel redials
// with backoff, unless it was built to stop: then `run` returns `GoneAway` and the list decides.
#[tokio::test]
async fn go_away_stops_a_replica_tunnel_built_to_stop() {
    let harness = harness();
    let (accepting, acceptors) = accept_all(&harness.stargate, Rules::default());
    let member = member_of(STARGATE_ID, MemberState::Member);
    let go_away = || {
        acceptors
            .lock()
            .unwrap()
            .last()
            .expect("a control stream")
            .go_away(now_unix_ms() + 5_000);
    };

    // A plain tunnel redials.
    let (replica, mut status) = harness.client.replica(harness.stargate.target()).unwrap();
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));
    let role = harness.role.clone();
    wait_until("membership", || role.status() == member).await;
    go_away();
    within(status.wait_for(|status| matches!(status, ReplicaStatus::Retrying { .. })))
        .await
        .unwrap();
    wait_until("a second connection", || {
        acceptors.lock().unwrap().len() == 2
    })
    .await;
    shutdown.cancel();
    assert_eq!(within(run).await.unwrap(), ReplicaEnd::Shutdown);

    // One built to stop returns after the drain, and its status entry goes.
    let (replica, status) = harness.client.replica(harness.stargate.target()).unwrap();
    let replica = replica.stop_after_go_away();
    let run = tokio::spawn(replica.run(CancellationToken::new()));
    wait_until("a third connection", || {
        acceptors.lock().unwrap().len() == 3
    })
    .await;
    wait_until("membership again", || role.status() == member).await;
    go_away();
    assert_eq!(within(run).await.unwrap(), ReplicaEnd::GoneAway);
    assert_eq!(*status.borrow(), ReplicaStatus::Stopped);
    wait_until("the entry gone", || role.status().is_empty()).await;
    assert_eq!(acceptors.lock().unwrap().len(), 3, "not redialed");
    accepting.abort();
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09, PSA-10): a Stargate replica that refuses
// the tunnel handshake (here the pool token: `authentication failed`) is `NotMember` with its
// reason, the refusal code `not_authorized`, from the refused attempt on, under the replica's
// server name (a NACK names no Stargate); a transient failure (a connection lost before any
// answer) neither adds nor clears it; an accepted handshake replaces it with the control stream's
// own status, and the end of the tunnel leaves no entry.
#[tokio::test]
async fn a_refused_handshake_is_a_status_until_a_handshake_is_accepted() {
    use crate::client::tests::SERVER_NAME;
    let harness = harness();
    let (replica, mut tunnel) = harness.client.replica(harness.stargate.target()).unwrap();
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(replica.run(shutdown.clone()));
    let attempt =
        |n: u32| move |status: &ReplicaStatus| *status == ReplicaStatus::Connecting { attempt: n };

    // A transient failure: no status.
    let lost = harness.stargate.accept().await;
    lost.connection.close(0u32.into(), b"lost");
    within(tunnel.wait_for(attempt(2))).await.unwrap();
    assert!(
        harness.role.status().is_empty(),
        "a lost connection is no refusal"
    );

    // Refused: the status says so within the attempt.
    let refused = harness.stargate.accept().await;
    refused
        .answer(HandshakeAck {
            accepted: false,
            reason: "authentication failed".to_owned(),
            ..HandshakeAck::default()
        })
        .await;
    let refusal = member_of(
        SERVER_NAME,
        MemberState::NotMember {
            reason: "authentication failed".to_owned(),
        },
    );
    let role = harness.role.clone();
    let expected = refusal.clone();
    wait_until("the refusal in the status", move || {
        role.status() == expected
    })
    .await;
    assert_eq!(
        harness.role.status()[SERVER_NAME].refusal_code(),
        Some(REFUSAL_NOT_AUTHORIZED)
    );
    assert_eq!(harness.role.stats().sessions, 0, "no control stream");

    // Another transient failure: the refusal stands.
    within(tunnel.wait_for(attempt(3))).await.unwrap();
    let lost = harness.stargate.accept().await;
    lost.connection.close(0u32.into(), b"lost");
    within(tunnel.wait_for(attempt(4))).await.unwrap();
    assert_eq!(harness.role.status(), refusal, "the refusal stands");

    // Accepted: the control stream's status replaces the refusal.
    let peer = harness.stargate.accept().await;
    let handshake = peer.answer(ack_with_heartbeat(60_000)).await;
    let mut acceptor = Acceptor::accept(peer, handshake).await;
    opening(&mut acceptor).await;
    let role = harness.role.clone();
    wait_until("only the member", move || {
        role.status() == member_of(STARGATE_ID, MemberState::Member)
    })
    .await;

    shutdown.cancel();
    within(run).await.unwrap();
    assert!(harness.role.status().is_empty());
}
