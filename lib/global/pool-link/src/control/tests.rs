// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the relay role over a real tunnel: the tunnel client dials an in-process
//! Stargate (the client's test harness) whose control-stream acceptor mirrors nvcf
//! `crates/stargate/src/tunnel/reverse/control.rs`: it acks every frame in order with the highest
//! revision applied on the stream; `poolHello` must repeat the handshake's replica ID and
//! incarnation and is applied when the replica is not a member or its revision is newer;
//! `stateUpdate` is rejected with `not a member: send poolHello first` from a non-member, applied
//! when newer (or empty with the current revision), and only for announced models; `withdraw`
//! ends the membership.

use std::collections::{BTreeMap, BTreeSet};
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
    ConnectedStargates, ConnectionEnd, DrainReport, HandlerError, TunnelClient, TunnelHandler,
    TunnelRequest, TunnelResponse,
};
use crate::names::{BackendKind, Feature};
use crate::state::PoolShare;
use crate::wire::control::{
    Admission, ControlFrame, DesiredState, GoAway, ModelState, ModelStats, ModelStatus,
    read_control_frame, write_control_frame,
};
use crate::wire::{HandshakeAck, HandshakeRequest};

const MODEL_A: &str = "model-a";
const MODEL_B: &str = "model-b";
const STARGATE_ID: &str = "stargate-us-east-0";

fn now_unix_ms() -> u64 {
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
struct TestLoad {
    shares: Mutex<BTreeMap<String, PoolShare>>,
}

impl TestLoad {
    fn set(&self, model: &str, queue: u64, running: u64) {
        self.shares
            .lock()
            .unwrap()
            .insert(model.to_owned(), share(model, queue, running));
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
    /// Frames acked without being applied (stale revisions).
    stale: u64,
    /// Reject the next frame with this reason.
    reject_next: Option<String>,
    /// How the stream ended: `Some(true)` finished by the relay, `Some(false)` failed (for
    /// example the connection closed under it).
    finished: Option<bool>,
}

/// One frame the acceptor received, with its answer.
#[derive(Debug, Clone)]
struct Received {
    frame: ControlFrame,
    at: Instant,
    rejected: Option<String>,
}

enum Command {
    GoAway(GoAway),
}

/// Stargate's side of one control stream (see the module docs for the rules it mirrors).
struct Acceptor {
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
                if let Err(error) = hello.backend_kind.parse::<BackendKind>() {
                    return Some(error.to_string());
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
            ControlFrame::TokenRefresh(_) => None,
            ControlFrame::Ack(_) | ControlFrame::GoAway(_) => {
                Some("ack and goAway are sent by Stargate only".to_owned())
            }
        }
    }
}

impl Acceptor {
    /// Accepts the control stream the relay role opens on `peer`'s connection and answers it.
    async fn accept(peer: Peer, handshake: HandshakeRequest) -> Self {
        let (mut send, mut recv) = within(peer.connection.accept_bi()).await.unwrap();
        let state = Arc::new(Mutex::new(AcceptorState::default()));
        let (received_tx, received) = mpsc::unbounded_channel();
        let (commands, mut command_rx) = mpsc::unbounded_channel();
        let (frames_tx, mut frames) = mpsc::unbounded_channel();
        // A capnp read is not cancel-safe: frames are read in their own task, as Stargate does.
        let ends = state.clone();
        tokio::spawn(async move {
            loop {
                let frame = read_control_frame(&mut recv).await;
                match &frame {
                    Ok(Some(_)) => {}
                    Ok(None) => ends.lock().unwrap().finished = Some(true),
                    Err(_) => ends.lock().unwrap().finished = Some(false),
                }
                let last = !matches!(frame, Ok(Some(_)));
                if frames_tx.send(frame).is_err() || last {
                    return;
                }
            }
        });
        let shared = state.clone();
        let identity = handshake.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    command = command_rx.recv() => match command {
                        Some(Command::GoAway(go_away)) => {
                            write_control_frame(&mut send, &ControlFrame::GoAway(go_away))
                                .await
                                .unwrap();
                            let _ = send.finish();
                        }
                        None => return,
                    },
                    frame = frames.recv() => {
                        let Some(Ok(Some(frame))) = frame else {
                            return;
                        };
                        let rejected = shared.lock().unwrap().apply(&frame, &identity);
                        let revision = shared.lock().unwrap().revision;
                        let ack = ControlFrame::Ack(crate::wire::control::Ack {
                            accepted_revision: revision,
                            rejected_reason: rejected.clone(),
                        });
                        if write_control_frame(&mut send, &ack).await.is_err() {
                            return;
                        }
                        let received = Received { frame, at: Instant::now(), rejected };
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

    fn go_away(&self, deadline_unix_ms: u64) {
        let _ = self.commands.send(Command::GoAway(GoAway {
            reason: "stargate shutting down".to_owned(),
            drain_deadline_unix_ms: Some(deadline_unix_ms),
        }));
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

fn declaration() -> PoolDeclaration {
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
async fn wait_until(what: &str, check: impl Fn() -> bool) {
    let started = Instant::now();
    while !check() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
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

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-09), D-PRL-03 (SRD PRL-03), D-DSC-05 (SRD DSC-05, OBS-11),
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
    assert_eq!(hello.desired_state, Some(DesiredState::Active));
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

    shutdown.cancel();
    within(serving).await.unwrap();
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

// D-API-05 (SRD PRL-01, DSC-07): a refused poolHello is counted; the "not a member" answers
// that follow it are counted too and not answered by announcing again (it would be refused the
// same way).
#[tokio::test]
async fn refused_hello_is_not_answered_by_announcing_again() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;

    acceptor.lose_membership();
    acceptor.state().reject_next =
        Some("routing key is not the one declared for this pool".to_owned());
    harness.load.set("model-c", 1, 1);
    let mut changed = declaration();
    changed
        .models
        .push(crate::wire::control::ModelAnnouncement {
            name: "model-c".to_owned(),
            metadata: Vec::new(),
        });
    harness.role.set_declaration(changed).unwrap();
    let refused = acceptor.frame().await;
    hello(&refused);
    assert!(refused.rejected.is_some());
    let state = acceptor.frame().await;
    assert_eq!(
        state.rejected.as_deref(),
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
    wait_until("both rejections to be counted", move || {
        role.stats().rejections == 2
    })
    .await;
    assert_eq!(harness.role.stats().reannouncements, 0);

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
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-06 (SRD PXY-09, MDL-08): a replica's shutdown reports every
// model as draining (never withdraw, never a draining desired state), refuses new streams,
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

// D-PRL-06 (SRD DSC-11), D-PRL-01 (SRD PRL-01): a declaration change is announced on every stream,
// then the state of models not published yet; an invalid declaration is refused.
#[tokio::test]
async fn declaration_changes_are_announced() {
    let harness = harness();
    let (mut acceptor, shutdown, serving) = open(&harness, ack_with_heartbeat(60_000)).await;
    opening(&mut acceptor).await;
    harness.load.set("model-c", 4, 4);

    let mut changed = declaration().draining(now_unix_ms(), None);
    changed
        .models
        .push(crate::wire::control::ModelAnnouncement {
            name: "model-c".to_owned(),
            metadata: vec![("context".to_owned(), "128k".to_owned())],
        });
    harness.role.set_declaration(changed.clone()).unwrap();
    let announced = acceptor.frame().await;
    let hello = hello(&announced);
    assert_eq!(hello.desired_state, Some(DesiredState::Draining));
    assert_eq!(hello.drain_deadline_unix_ms, changed.drain_deadline_unix_ms);
    assert_eq!(hello.models.len(), 3);
    let state = acceptor.frame().await;
    assert_eq!(models(&state), ["model-c"], "only the newly declared model");

    let mut invalid = changed.clone();
    invalid.drain_deadline_unix_ms = None;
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
}
