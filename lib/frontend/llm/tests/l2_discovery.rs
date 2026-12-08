// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend following the L2 environment's replica list (SDD 3.7, D-DSC-02 to
//! D-DSC-05; SDD 3.5, D-PXY-01, D-PXY-05, D-PXY-06; SDD 3.6, D-PRL-02; SDD 4.7, D-SEC-02).
//!
//! An in-process WatchStargates seed (`common/l2_seed.rs`) lists two in-process Stargate
//! replicas (`common/l2_stargate.rs`), each with a certificate from one test CA. The frontend
//! (`dynamo_llm::l2::start_discovery`, or `dynamo_llm::l2::start` from resolved settings) follows
//! the list with pool-link's `Discovery` and keeps one tunnel per listed replica with its
//! `TunnelSet`; every tunnel runs the relay role, answered by the replica's control-stream peer.
//! As pool-link's own discovery tests (`discovery/tests.rs`), with the frontend's handler, relay
//! role, readiness, metrics and shutdown on top.
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_discovery
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;
#[allow(dead_code)]
#[path = "common/l2_seed.rs"]
mod l2_seed;
#[allow(dead_code)]
#[path = "common/l2_stargate.rs"]
mod l2_stargate;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use dynamo_llm::l2::{L2Settings, L2StartOptions, L2Tunnel, start, start_discovery};
use dynamo_pool_link::client::{BackoffConfig, ReplicaStatus};
use dynamo_pool_link::control::{MemberState, PoolDeclaration, RolePhase};
use dynamo_pool_link::discovery::{DiscoveryConfig, DiscoveryStatus, TunnelState};
use dynamo_pool_link::names::BackendKind;
use dynamo_pool_link::state::ModelStatus;
use dynamo_pool_link::wire::control::ControlFrame;
use l2_frontend::{ECHO_MODEL, Frontend, WAIT, frontend, get, within};
use l2_seed::{REGION, REPLICA_DRAINING, REPLICA_READY, StargateInfo, TestSeed, environment};
use l2_stargate::{ControlPeer, SERVER_NAME, TestCa, TestStargate, answer_handshake, chat};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

const SG_A: &str = "east/sg-a";
const SG_B: &str = "east/sg-b";

// ---------------------------------------------------------------------------------------------
// Harness

/// Every tunnel a [`ListedStargate`] accepted, with its control-stream peer, in order.
type Accepted = Arc<Mutex<Vec<(quinn::Connection, Arc<ControlPeer>)>>>;

/// A listed Stargate replica: accepts every tunnel, answers its handshake with the replica's ID
/// and its control stream with a [`ControlPeer`].
struct ListedStargate {
    id: &'static str,
    stargate: TestStargate,
    tunnels: Accepted,
    accepted: watch::Receiver<usize>,
    accepting: tokio::task::JoinHandle<()>,
}

impl Drop for ListedStargate {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}

impl ListedStargate {
    fn start(ca: &TestCa, id: &'static str) -> Self {
        let stargate = TestStargate::start_signed(ca);
        let endpoint = stargate.endpoint.clone();
        let tunnels = Arc::new(Mutex::new(Vec::new()));
        let (accepted_tx, accepted) = watch::channel(0usize);
        let accepting = tokio::spawn({
            let tunnels = tunnels.clone();
            async move {
                while let Some(incoming) = endpoint.accept().await {
                    let Ok(connection) = incoming.await else {
                        continue;
                    };
                    answer_handshake(&connection, id).await;
                    let control = ControlPeer::accept(&connection).await;
                    tunnels
                        .lock()
                        .unwrap()
                        .push((connection, Arc::new(control)));
                    accepted_tx.send_modify(|count| *count += 1);
                }
            }
        });
        Self {
            id,
            stargate,
            tunnels,
            accepted,
            accepting,
        }
    }

    /// This replica as a list entry in `state`.
    fn info(&self, state: i32) -> StargateInfo {
        StargateInfo {
            stargate_id: self.id.to_owned(),
            advertise_addr: format!("{SERVER_NAME}:50071"),
            region: REGION.to_owned(),
            sni_name: SERVER_NAME.to_owned(),
            ingress_address: self.stargate.addr().to_string(),
            state,
            ..StargateInfo::default()
        }
    }

    fn accepted(&self) -> usize {
        *self.accepted.borrow()
    }

    /// Waits for the `count`-th tunnel and returns it.
    async fn tunnel(&self, count: usize) -> (quinn::Connection, Arc<ControlPeer>) {
        let mut accepted = self.accepted.clone();
        within(accepted.wait_for(|accepted| *accepted >= count))
            .await
            .unwrap();
        self.tunnels.lock().unwrap()[count - 1].clone()
    }
}

/// Polls `check` until it holds.
async fn wait_until(what: &str, check: impl Fn() -> bool) {
    let waited = tokio::time::timeout(WAIT, async {
        while !check() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(waited.is_ok(), "timed out waiting for {what}");
}

fn pool() -> PoolDeclaration {
    PoolDeclaration::new(BackendKind::Dynamo, [ECHO_MODEL])
}

fn options(shutdown: &CancellationToken) -> L2StartOptions {
    L2StartOptions {
        drain_timeout: Duration::from_secs(5),
        ..L2StartOptions::new(shutdown.clone())
    }
}

/// The follower's configuration for `seed`, with pool-link's test timings: a silent seed is
/// unavailable after 900 ms, and a failed one is retried within 400 ms.
fn discovery_config(seed: &TestSeed) -> DiscoveryConfig {
    let mut config = DiscoveryConfig::new(seed.url.clone());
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

fn tunnel_state(tunnel: &L2Tunnel, id: &str) -> Option<TunnelState> {
    tunnel
        .links()
        .tunnels()
        .into_iter()
        .find(|(key, _)| key.id == id)
        .map(|(_, state)| state)
}

fn connected(tunnel: &L2Tunnel, id: &str) -> bool {
    matches!(
        tunnel_state(tunnel, id),
        Some(TunnelState::Running(ReplicaStatus::Connected(_)))
    )
}

fn member(tunnel: &L2Tunnel, id: &str) -> bool {
    tunnel.role().status().get(id) == Some(&MemberState::Member)
}

fn discovery_status(tunnel: &L2Tunnel) -> DiscoveryStatus {
    tunnel
        .links()
        .discovery()
        .expect("a discovery seed")
        .status()
}

/// Whether some `poolHello` on `control` lists exactly `ids` as the connected Stargates.
fn announced_connected(control: &ControlPeer, ids: &[&str]) -> bool {
    control.hellos().iter().any(|hello| {
        let mut connected: Vec<&str> = hello
            .connected_stargates
            .iter()
            .map(String::as_str)
            .collect();
        connected.sort_unstable();
        connected == ids
    })
}

/// Two listed replicas, both dialed, both counting the frontend a member.
struct Environment {
    frontend: Frontend,
    a: ListedStargate,
    b: ListedStargate,
    seed: TestSeed,
    tunnel: L2Tunnel,
    shutdown: CancellationToken,
}

impl Environment {
    async fn start() -> Self {
        let frontend = frontend();
        let ca = TestCa::new();
        let a = ListedStargate::start(&ca, SG_A);
        let b = ListedStargate::start(&ca, SG_B);
        let seed = TestSeed::start().await;
        seed.publish(environment(vec![
            a.info(REPLICA_READY),
            b.info(REPLICA_READY),
        ]));
        let shutdown = CancellationToken::new();
        let tunnel = start_discovery(
            &frontend.service,
            discovery_config(&seed),
            ca.client_config(),
            pool(),
            None,
            options(&shutdown),
        )
        .unwrap();
        let environment = Self {
            frontend,
            a,
            b,
            seed,
            tunnel,
            shutdown,
        };
        environment.a.tunnel(1).await;
        environment.b.tunnel(1).await;
        wait_until("both tunnels connected and members", || {
            [SG_A, SG_B]
                .iter()
                .all(|id| connected(&environment.tunnel, id) && member(&environment.tunnel, id))
        })
        .await;
        environment
    }

    async fn metrics(&self) -> String {
        get(&self.frontend, "/metrics").await.1
    }
}

fn assert_metric(metrics: &str, line: &str) {
    assert!(
        metrics.lines().any(|candidate| candidate == line),
        "missing {line:?} in:\n{metrics}"
    );
}

// ---------------------------------------------------------------------------------------------
// Tests

// D-DSC-03 (SRD PRL-05, RES-07), D-DSC-05 (SRD DSC-05), D-PXY-05 (SRD PXY-08): both listed
// replicas get a tunnel from one client; each control stream names both; requests arrive through
// both; the replica is ready; the follower and the tunnels are metrics.
#[tokio::test]
async fn every_listed_replica_gets_a_tunnel() {
    let env = Environment::start().await;
    let (connection_a, control_a) = env.a.tunnel(1).await;
    let (connection_b, control_b) = env.b.tunnel(1).await;

    // The seed was asked for the v2 environment list.
    let request = env.seed.requests().remove(0);
    assert_eq!((request.version, request.scope), (2, 0));
    assert!(matches!(
        discovery_status(&env.tunnel),
        DiscoveryStatus::Live { version: 2 }
    ));

    // D-DSC-05: one shared registry, so each stream announces both replicas.
    for control in [&control_a, &control_b] {
        control
            .wait_for("a hello naming both replicas", |_| {
                announced_connected(control, &[SG_A, SG_B])
            })
            .await;
    }

    for (connection, request_id) in [(&connection_a, "req-a"), (&connection_b, "req-b")] {
        let response = chat(connection, request_id, ECHO_MODEL, &[], false).await;
        assert_eq!(response.status, 200, "{}", response.text());
    }
    assert_eq!(get(&env.frontend, "/health").await.0, 200);

    let metrics = env.metrics().await;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_tunnels{state=\"connected\"} 2",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 2",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_discovery_status{status=\"live\"} 1",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_discovery_status{status=\"unavailable\"} 0",
    );
    assert_metric(&metrics, "dynamo_frontend_l2_discovery_listed_replicas 2");

    env.tunnel.stop().await;
}

// D-DSC-03 (SRD PRL-05), D-PXY-05 (SRD PXY-08), D-DSC-05 (SRD DSC-05): a replica that leaves the
// list has its tunnel drained, and the relay role forgets it; one listed as draining is not
// dialed; one listed again is dialed again.
#[tokio::test]
async fn a_replica_removed_from_the_list_is_drained_and_forgotten() {
    let env = Environment::start().await;
    let (connection_a, control_a) = env.a.tunnel(1).await;
    let (connection_b, _control_b) = env.b.tunnel(1).await;

    env.seed
        .publish(environment(vec![env.a.info(REPLICA_READY)]));
    within(connection_b.closed()).await;
    wait_until("B leaves the tunnel set and the relay status", || {
        tunnel_state(&env.tunnel, SG_B).is_none() && !env.tunnel.role().status().contains_key(SG_B)
    })
    .await;
    control_a
        .wait_for("a hello naming A alone", |_| {
            announced_connected(&control_a, &[SG_A])
        })
        .await;
    assert!(connection_a.close_reason().is_none());
    let response = chat(&connection_a, "req-a", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(get(&env.frontend, "/health").await.0, 200);
    let metrics = env.metrics().await;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_tunnels{state=\"connected\"} 1",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1",
    );
    assert_metric(&metrics, "dynamo_frontend_l2_discovery_listed_replicas 1");

    // Listed again but draining: not dialed.
    env.seed.publish(environment(vec![
        env.a.info(REPLICA_READY),
        env.b.info(REPLICA_DRAINING),
    ]));
    wait_until("B listed as not dialed", || {
        matches!(
            tunnel_state(&env.tunnel, SG_B),
            Some(TunnelState::NotDialed { .. })
        )
    })
    .await;
    assert_eq!(env.b.accepted(), 1);
    assert_metric(
        &env.metrics().await,
        "dynamo_frontend_l2_tunnels{state=\"not_dialed\"} 1",
    );

    // Serving again: dialed again.
    env.seed.publish(environment(vec![
        env.a.info(REPLICA_READY),
        env.b.info(REPLICA_READY),
    ]));
    env.b.tunnel(2).await;
    wait_until("B connected and a member again", || {
        connected(&env.tunnel, SG_B) && member(&env.tunnel, SG_B)
    })
    .await;

    env.tunnel.stop().await;
}

// D-DSC-04 (SRD DSC-09, RES-03): the seed going down makes the list unavailable, nothing else:
// every tunnel stays, requests flow, the replica stays ready; the seed coming back changes no
// tunnel.
#[tokio::test]
async fn a_seed_outage_keeps_the_tunnels() {
    let env = Environment::start().await;
    let (connection_a, _) = env.a.tunnel(1).await;
    let (connection_b, _) = env.b.tunnel(1).await;

    env.seed.set_down(true);
    wait_until("the list unavailable", || {
        matches!(
            discovery_status(&env.tunnel),
            DiscoveryStatus::Unavailable { .. }
        )
    })
    .await;
    // Longer than the follower's silence bound (900 ms) and several retries.
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    for (connection, id, request_id) in [
        (&connection_a, SG_A, "req-a"),
        (&connection_b, SG_B, "req-b"),
    ] {
        assert!(connection.close_reason().is_none(), "{id}");
        assert!(
            connected(&env.tunnel, id) && member(&env.tunnel, id),
            "{id}"
        );
        let response = chat(connection, request_id, ECHO_MODEL, &[], false).await;
        assert_eq!(response.status, 200, "{}", response.text());
    }
    assert_eq!(get(&env.frontend, "/health").await.0, 200);
    let metrics = env.metrics().await;
    // Between its retries the follower is unavailable; during one it is connecting.
    assert!(
        [
            "dynamo_frontend_l2_discovery_status{status=\"unavailable\"} 1",
            "dynamo_frontend_l2_discovery_status{status=\"connecting\"} 1",
        ]
        .iter()
        .any(|line| metrics.lines().any(|candidate| candidate == *line)),
        "{metrics}"
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_discovery_status{status=\"live\"} 0",
    );
    assert_metric(&metrics, "dynamo_frontend_l2_discovery_listed_replicas 2");
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_tunnels{state=\"connected\"} 2",
    );

    env.seed.set_down(false);
    wait_until("the list live again", || {
        matches!(discovery_status(&env.tunnel), DiscoveryStatus::Live { .. })
    })
    .await;
    assert_eq!((env.a.accepted(), env.b.accepted()), (1, 1));
    assert!(connection_a.close_reason().is_none() && connection_b.close_reason().is_none());

    env.tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09, MDL-09): on the frontend's shutdown every control
// stream reports every model draining, then the tunnel set drains every tunnel and the follower
// stops.
#[tokio::test]
async fn shutdown_reports_draining_on_every_tunnel() {
    let env = Environment::start().await;
    let (connection_a, control_a) = env.a.tunnel(1).await;
    let (connection_b, control_b) = env.b.tunnel(1).await;

    env.shutdown.cancel();
    for control in [&control_a, &control_b] {
        control
            .wait_for("the draining report", |_| {
                control.updates().iter().any(|update| {
                    !update.models.is_empty()
                        && update
                            .models
                            .iter()
                            .all(|model| model.status == Some(ModelStatus::Draining))
                })
            })
            .await;
    }
    within(connection_a.closed()).await;
    within(connection_b.closed()).await;
    for control in [&control_a, &control_b] {
        assert!(
            !control
                .frames()
                .iter()
                .any(|frame| matches!(frame, ControlFrame::Withdraw(_))),
            "a replica's shutdown must not withdraw the pool"
        );
    }
    wait_until("the follower stopped and the tunnel set empty", || {
        discovery_status(&env.tunnel) == DiscoveryStatus::Stopped
            && env.tunnel.links().tunnels().is_empty()
    })
    .await;
    env.tunnel.stop().await;
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01), D-DSC-02 (SRD DSC-02): from the resolved settings, an https
// seed is verified against the tunnels' CA bundle, and the listed replicas are dialed; a seed
// whose certificate another CA issued is not read, and nothing is dialed.
#[tokio::test]
async fn https_seed_is_verified_with_the_tunnels_ca() {
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let b = ListedStargate::start(&ca, SG_B);
    let seed = TestSeed::start_tls(&ca).await;
    let list = environment(vec![a.info(REPLICA_READY), b.info(REPLICA_READY)]);
    seed.publish(list.clone());
    let dir = tempfile::tempdir().unwrap();
    let pool_path = dir.path().join("pool.json");
    std::fs::write(
        &pool_path,
        format!(r#"{{"models": [{{"name": "{ECHO_MODEL}"}}]}}"#),
    )
    .unwrap();
    let ca_path = dir.path().join("ca.pem");
    std::fs::write(&ca_path, &ca.pem).unwrap();
    let settings = |seed: &TestSeed| L2Settings {
        discovery_seed: Some(seed.url.clone()),
        pool_config: Some(pool_path.clone()),
        tls_ca_path: Some(ca_path.clone()),
        replica_id: Some(l2_stargate::REPLICA_ID.to_owned()),
        ..L2Settings::default()
    };

    let config = settings(&seed).resolve(|_| None).unwrap().unwrap();
    let shutdown = CancellationToken::new();
    let tunnel = start(&frontend.service, config, options(&shutdown)).unwrap();
    let (connection_a, _) = a.tunnel(1).await;
    let (connection_b, _) = b.tunnel(1).await;
    wait_until("both members", || {
        member(&tunnel, SG_A) && member(&tunnel, SG_B)
    })
    .await;
    for (connection, request_id) in [(&connection_a, "req-a"), (&connection_b, "req-b")] {
        let response = chat(connection, request_id, ECHO_MODEL, &[], false).await;
        assert_eq!(response.status, 200, "{}", response.text());
    }
    tunnel.stop().await;

    // A seed with a certificate from another CA: the list is never read.
    let other = TestSeed::start_tls(&TestCa::new()).await;
    other.publish(list);
    let frontend = l2_frontend::frontend();
    let config = settings(&other).resolve(|_| None).unwrap().unwrap();
    let tunnel = start(&frontend.service, config, options(&shutdown)).unwrap();
    wait_until("the untrusted seed unavailable", || {
        matches!(
            discovery_status(&tunnel),
            DiscoveryStatus::Unavailable { .. }
        )
    })
    .await;
    assert!(tunnel.links().tunnels().is_empty());
    assert!(
        other.requests().is_empty(),
        "no request reached the untrusted seed"
    );
    assert_eq!((a.accepted(), b.accepted()), (1, 1));
    assert_eq!(get(&frontend, "/health").await.0, 503);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-DSC-03 (SRD PRL-05): after a withdraw the tunnel set is down;
// a declaration recreated with a higher generation dials every listed replica again, without a
// restart.
#[tokio::test]
async fn a_higher_generation_redials_every_listed_replica() {
    const GENERATION: u64 = 1_796_083_200_000;
    let pool_json = |generation: u64| {
        format!(r#"{{"generation": {generation}, "models": [{{"name": "{ECHO_MODEL}"}}]}}"#)
    };
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let b = ListedStargate::start(&ca, SG_B);
    let seed = TestSeed::start().await;
    seed.publish(environment(vec![
        a.info(REPLICA_READY),
        b.info(REPLICA_READY),
    ]));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json(GENERATION)).unwrap();
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        PoolDeclaration::parse(&pool_json(GENERATION), BackendKind::Dynamo)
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
    let (connection_a, control_a) = a.tunnel(1).await;
    let (connection_b, control_b) = b.tunnel(1).await;
    wait_until("both members", || {
        member(&tunnel, SG_A) && member(&tunnel, SG_B)
    })
    .await;

    // Deleted: withdrawn on both streams, every tunnel closed, the follower stopped.
    std::fs::remove_file(&path).unwrap();
    for control in [&control_a, &control_b] {
        control
            .wait_for("withdraw", |frames| {
                frames
                    .iter()
                    .any(|frame| matches!(frame, ControlFrame::Withdraw(_)))
            })
            .await;
    }
    within(connection_a.closed()).await;
    within(connection_b.closed()).await;
    wait_until("the tunnel set down", || {
        tunnel.links().tunnels().is_empty()
    })
    .await;

    // Recreated with a higher generation: both replicas are dialed again and announce it.
    std::fs::write(&path, pool_json(GENERATION + 1)).unwrap();
    let (_, control_a) = a.tunnel(2).await;
    let (_, control_b) = b.tunnel(2).await;
    for control in [&control_a, &control_b] {
        control
            .wait_for("the new generation", |_| {
                control
                    .hellos()
                    .iter()
                    .any(|hello| hello.declaration_generation == Some(GENERATION + 1))
            })
            .await;
    }
    wait_until("both members again", || {
        member(&tunnel, SG_A) && member(&tunnel, SG_B)
    })
    .await;
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-DSC-03 (SRD PRL-05): a rejoin dials the seed's current list,
// not the one from before the withdraw: a replica that left the list meanwhile is not dialed.
#[tokio::test]
async fn a_rejoin_dials_the_fresh_replica_list() {
    const GENERATION: u64 = 1_796_083_200_000;
    let pool_json = |generation: u64| {
        format!(r#"{{"generation": {generation}, "models": [{{"name": "{ECHO_MODEL}"}}]}}"#)
    };
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let b = ListedStargate::start(&ca, SG_B);
    let seed = TestSeed::start().await;
    seed.publish(environment(vec![
        a.info(REPLICA_READY),
        b.info(REPLICA_READY),
    ]));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    std::fs::write(&path, pool_json(GENERATION)).unwrap();
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        PoolDeclaration::parse(&pool_json(GENERATION), BackendKind::Dynamo)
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
    let (connection_b, _) = b.tunnel(1).await;
    a.tunnel(1).await;
    wait_until("both members", || {
        member(&tunnel, SG_A) && member(&tunnel, SG_B)
    })
    .await;

    std::fs::remove_file(&path).unwrap();
    within(connection_b.closed()).await;
    wait_until("the tunnel set down", || {
        tunnel.links().tunnels().is_empty()
    })
    .await;

    // B leaves the list while the pool is withdrawn; then the declaration is recreated. The seed
    // answers the rejoin's stream after 300 ms: dialing the kept list would reach B first.
    seed.publish(environment(vec![a.info(REPLICA_READY)]));
    seed.set_delay(Duration::from_millis(300));
    std::fs::write(&path, pool_json(GENERATION + 1)).unwrap();
    a.tunnel(2).await;
    wait_until("A a member again", || member(&tunnel, SG_A)).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(b.accepted(), 1, "B, gone from the list, was dialed again");
    assert!(tunnel_state(&tunnel, SG_B).is_none());
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08), D-DEP-12
// (SRD MDL-16, OBS-11): with a discovery seed, a frontend whose declaration file does not exist at
// start reads no seed and dials no listed replica, is ready for direct clients, and reports itself
// withdrawn as `undeclared`; the first valid declaration dials every listed replica, which announce
// it, and the frontend is no longer withdrawn.
#[tokio::test]
async fn a_missing_declaration_dials_no_listed_replica_until_one_appears() {
    const GENERATION: u64 = 1_796_083_200_000;
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let b = ListedStargate::start(&ca, SG_B);
    let seed = TestSeed::start().await;
    seed.publish(environment(vec![
        a.info(REPLICA_READY),
        b.info(REPLICA_READY),
    ]));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        None,
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();

    let (status, body) = get(&frontend, "/health").await;
    assert_eq!(status, 200, "ready for direct clients: {body}");
    let metrics = get(&frontend, "/metrics").await.1;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_withdrawn{cause=\"undeclared\"} 1",
    );
    assert_metric(&metrics, "dynamo_frontend_l2_withdrawn_generation 0");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        (a.accepted(), b.accepted()),
        (0, 0),
        "dialed without a declaration"
    );
    assert_eq!(discovery_status(&tunnel), DiscoveryStatus::Idle);

    std::fs::write(&path, fenced_json(GENERATION, 100)).unwrap();
    let (_, control_a) = a.tunnel(1).await;
    let (_, control_b) = b.tunnel(1).await;
    wait_until("both members", || {
        member(&tunnel, SG_A) && member(&tunnel, SG_B)
    })
    .await;
    for control in [&control_a, &control_b] {
        assert_eq!(control.hellos()[0].declaration_generation, Some(GENERATION));
    }
    let metrics = get(&frontend, "/metrics").await.1;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_withdrawn{cause=\"undeclared\"} 0",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 2",
    );
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09, PSA-10): a seed that refuses the pool's
// token (`UNAUTHENTICATED`, as Stargate answers a namespace its issuer registry does not bind)
// lists no replica, so nothing is dialed; the membership metric shows the seed as `not_member`
// with the refusal `not_authorized` within the first attempt, and the frontend is not ready. Once
// the seed answers, the refusal goes and the listed replica joins.
#[tokio::test]
async fn a_seed_that_refuses_the_token_shows_as_not_authorized() {
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let seed = TestSeed::start().await;
    seed.publish(environment(vec![a.info(REPLICA_READY)]));
    seed.set_refusing_token(true);
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        pool(),
        None,
        options(&shutdown),
    )
    .unwrap();

    let refused =
        "dynamo_frontend_l2_stargate_replicas{refusal=\"not_authorized\",state=\"not_member\"} 1";
    within(async {
        while !get(&frontend, "/metrics")
            .await
            .1
            .lines()
            .any(|line| line == refused)
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert_eq!(a.accepted(), 0, "nothing listed, nothing dialed");
    assert_eq!(get(&frontend, "/health").await.0, 503);

    seed.set_refusing_token(false);
    a.tunnel(1).await;
    wait_until("a member", || member(&tunnel, SG_A)).await;
    wait_until("the seed's refusal gone", || {
        tunnel.role().status().len() == 1
    })
    .await;
    let metrics = get(&frontend, "/metrics").await.1;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"not_authorized\",state=\"not_member\"} 0",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1",
    );
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-DSC-04 (SRD DSC-09, RES-03): a seed that refuses the pool's
// token while a listed replica serves changes no membership series: the replica-state series show
// only that replica, a member, and no `not_member`, so an operator's coverage counts Stargate
// replicas only. The refusal stays on the follower's status, and the frontend stays ready.
#[tokio::test]
async fn a_seed_refusal_counts_in_no_series_while_a_replica_is_listed() {
    let frontend = frontend();
    let ca = TestCa::new();
    let a = ListedStargate::start(&ca, SG_A);
    let seed = TestSeed::start().await;
    seed.publish(environment(vec![a.info(REPLICA_READY)]));
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        pool(),
        None,
        options(&shutdown),
    )
    .unwrap();
    a.tunnel(1).await;
    wait_until("a member", || member(&tunnel, SG_A)).await;

    seed.set_refusing_token(true);
    wait_until("the seed's refusal on the follower", || {
        matches!(discovery_status(&tunnel), DiscoveryStatus::Unavailable { reason, .. }
            if reason.starts_with("the pool token was not accepted"))
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let metrics = get(&frontend, "/metrics").await.1;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1",
    );
    let not_member: Vec<&str> = metrics
        .lines()
        .filter(|line| {
            line.starts_with("dynamo_frontend_l2_stargate_replicas{")
                && line.contains("state=\"not_member\"")
        })
        .collect();
    assert_eq!(not_member.len(), 7, "{metrics}");
    assert!(
        not_member.iter().all(|line| line.ends_with(" 0")),
        "{not_member:?}"
    );
    assert_eq!(tunnel.role().status().len(), 1);
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// ---------------------------------------------------------------------------------------------
// The withdrawal fence across two Stargate replicas

/// The generation of the declaration the fence tests start with (a creation time in ms).
const FENCED_GENERATION: u64 = 1_796_083_200_000;

/// The declaration at `generation`, with `weight`.
fn fenced_json(generation: u64, weight: u8) -> String {
    let models = format!(r#"[{{"name": "{ECHO_MODEL}"}}]"#);
    format!(r#"{{"generation": {generation}, "weight": {weight}, "models": {models}}}"#)
}

/// Two listed replicas, both members, and a declaration file at [`FENCED_GENERATION`] read every
/// 50 ms.
struct Fenced {
    frontend: Frontend,
    a: ListedStargate,
    b: ListedStargate,
    _seed: TestSeed,
    tunnel: L2Tunnel,
    path: std::path::PathBuf,
    _dir: tempfile::TempDir,
    shutdown: CancellationToken,
}

impl Fenced {
    async fn start(withdraw_timeout: Duration) -> Self {
        let frontend = frontend();
        let ca = TestCa::new();
        let a = ListedStargate::start(&ca, SG_A);
        let b = ListedStargate::start(&ca, SG_B);
        let seed = TestSeed::start().await;
        seed.publish(environment(vec![
            a.info(REPLICA_READY),
            b.info(REPLICA_READY),
        ]));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pool.json");
        let json = fenced_json(FENCED_GENERATION, 100);
        std::fs::write(&path, &json).unwrap();
        let shutdown = CancellationToken::new();
        let tunnel = start_discovery(
            &frontend.service,
            discovery_config(&seed),
            ca.client_config(),
            PoolDeclaration::parse(&json, BackendKind::Dynamo)
                .unwrap()
                .declaration,
            Some(path.clone()),
            L2StartOptions {
                declaration_poll: Duration::from_millis(50),
                withdraw_timeout,
                ..options(&shutdown)
            },
        )
        .unwrap();
        a.tunnel(1).await;
        b.tunnel(1).await;
        wait_until("both members", || {
            member(&tunnel, SG_A) && member(&tunnel, SG_B)
        })
        .await;
        Self {
            frontend,
            a,
            b,
            _seed: seed,
            tunnel,
            path,
            _dir: dir,
            shutdown,
        }
    }

    /// A's Stargate replica holds the pool's tombstone at [`FENCED_GENERATION`]; a declaration
    /// change at the same generation makes the frontend announce again on both streams, and A
    /// refuses it. Returns once the role withdrew on its own.
    async fn refuse_on_a(&self) {
        let (_, control_a) = self.a.tunnel(1).await;
        control_a.refuse_hellos(Some(&format!(
            "pool withdrawn at generation {FENCED_GENERATION}"
        )));
        std::fs::write(&self.path, fenced_json(FENCED_GENERATION, 50)).unwrap();
        wait_until("the role withdrawn", || {
            matches!(self.tunnel.role().phase(), RolePhase::Withdrawn { .. })
        })
        .await;
    }
}

fn withdraws_at(control: &ControlPeer, generation: u64) -> bool {
    control.frames().iter().any(|frame| {
        matches!(frame, ControlFrame::Withdraw(withdraw)
            if withdraw.declaration_generation == Some(generation))
    })
}

fn sent_withdraw(control: &ControlPeer) -> bool {
    control
        .frames()
        .iter()
        .any(|frame| matches!(frame, ControlFrame::Withdraw(_)))
}

fn reported_draining(control: &ControlPeer) -> bool {
    control.updates().iter().any(|update| {
        update
            .models
            .iter()
            .any(|model| model.status == Some(ModelStatus::Draining))
    })
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-05 (SRD PXY-08), D-DEP-12 (SRD MDL-16, OBS-11): one listed
// Stargate replica holds the pool's tombstone and refuses the announcement with `pool withdrawn`
// at N, which the membership metric shows as the refusal `pool_withdrawn`; the role withdraws at
// N and sends `withdraw` at N to the other replica (which, restarted or new, has no tombstone);
// the frontend waits for that answer before it closes the tunnels (B answers 1.5 s late, longer
// than the client's close linger: closing without the wait would cut B off before its answer),
// and dials neither again; the frontend stays ready. The declaration recreated at N+1 dials both
// again.
#[tokio::test]
async fn a_pool_withdrawn_refusal_withdraws_from_every_listed_replica() {
    let env = Fenced::start(Duration::from_secs(5)).await;
    let (connection_a, control_a) = env.a.tunnel(1).await;
    let (connection_b, control_b) = env.b.tunnel(1).await;

    // B answers every frame 1.5 s late: far longer than the client's close linger (50 ms here),
    // and shorter than the wait's bound (5 s), so a frontend that closed the tunnels without
    // waiting for B's answer would cut B off before it.
    control_b.delay_acks(Duration::from_millis(1_500));
    env.refuse_on_a().await;
    // B reads the `withdraw` once it answered the announcement before it; its answer is due
    // 1.5 s later, and the frontend keeps B's tunnel open until then.
    control_b
        .wait_for("withdraw at N", |_| {
            withdraws_at(&control_b, FENCED_GENERATION)
        })
        .await;
    assert!(
        connection_b.close_reason().is_none(),
        "B's tunnel closed before B answered the withdraw"
    );
    // D-DEP-12 (SRD MDL-16, OBS-11): what an operator reads while the frontend waits: A refused
    // the pool as withdrawn, B still counts it a member, and the role is withdrawn by a refusal
    // at the tombstone's generation.
    let metrics = get(&env.frontend, "/metrics").await.1;
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"pool_withdrawn\",state=\"not_member\"} 1",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_stargate_replicas{refusal=\"\",state=\"member\"} 1",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_withdrawn{cause=\"refused\"} 1",
    );
    assert_metric(
        &metrics,
        "dynamo_frontend_l2_withdrawn{cause=\"deleted\"} 0",
    );
    assert_metric(
        &metrics,
        &format!("dynamo_frontend_l2_withdrawn_generation {FENCED_GENERATION}"),
    );
    // B's stream ended only after B answered the `withdraw`: the frontend waited for it.
    let answered_when_ended = control_b.wait_ended().await;
    let withdraw = control_b
        .frames()
        .iter()
        .position(|frame| matches!(frame, ControlFrame::Withdraw(_)))
        .unwrap();
    assert!(
        answered_when_ended > withdraw,
        "B's stream ended with {answered_when_ended} frames answered, before the withdraw \
         (frame {withdraw}) was"
    );
    within(connection_a.closed()).await;
    within(connection_b.closed()).await;
    wait_until("the tunnel set down", || {
        env.tunnel.links().tunnels().is_empty()
    })
    .await;
    assert!(
        !sent_withdraw(&control_a),
        "the refusing replica knows: {:?}",
        control_a.frames()
    );
    assert_eq!(
        env.tunnel.role().phase(),
        RolePhase::Withdrawn {
            reason: format!("pool withdrawn at generation {FENCED_GENERATION}"),
            generation: Some(FENCED_GENERATION),
        }
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        (env.a.accepted(), env.b.accepted()),
        (1, 1),
        "dialed again while withdrawn"
    );
    assert_eq!(get(&env.frontend, "/health").await.0, 200);

    // Recreated at N+1: both replicas are dialed again and announce it.
    std::fs::write(&env.path, fenced_json(FENCED_GENERATION + 1, 100)).unwrap();
    for listed in [&env.a, &env.b] {
        let (_, control) = listed.tunnel(2).await;
        control
            .wait_for("the new generation", |_| {
                control
                    .hellos()
                    .iter()
                    .any(|hello| hello.declaration_generation == Some(FENCED_GENERATION + 1))
            })
            .await;
    }
    wait_until("both members again", || {
        member(&env.tunnel, SG_A) && member(&env.tunnel, SG_B)
    })
    .await;
    env.tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09): SIGTERM while the frontend waits for the answer
// to the `withdraw` the role sent after a `pool withdrawn` refusal ends that wait at once: the
// shutdown is not held for the withdraw timeout, and no draining report is sent (a withdrawn role
// announces nothing).
#[tokio::test]
async fn shutdown_during_the_refusal_wait_is_not_held() {
    let env = Fenced::start(Duration::from_secs(30)).await;
    let (_, control_a) = env.a.tunnel(1).await;
    let (_, control_b) = env.b.tunnel(1).await;

    // B stops answering: its answers to the announcement and the `withdraw` never come.
    control_b.delay_acks(Duration::from_secs(60));
    env.refuse_on_a().await;
    // The task is in the wait (the role withdrew, B answers nothing).
    tokio::time::sleep(Duration::from_millis(200)).await;
    let started = std::time::Instant::now();
    env.shutdown.cancel();
    env.tunnel.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the shutdown waited {:?} for the withdraw's answer",
        started.elapsed()
    );
    for control in [&control_a, &control_b] {
        assert!(
            !reported_draining(control),
            "a draining report: {:?}",
            control.frames()
        );
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07): a declaration recreated at N+1 while the frontend still waits for
// the answer to the `withdraw` the role sent after a `pool withdrawn` refusal ends the withdrawal
// on the open streams: the tunnels stay (neither replica is dialed again) and both announce N+1.
#[tokio::test]
async fn a_recreation_during_the_refusal_wait_keeps_the_tunnels() {
    let env = Fenced::start(Duration::from_secs(10)).await;
    let (connection_a, control_a) = env.a.tunnel(1).await;
    let (connection_b, control_b) = env.b.tunnel(1).await;

    // B answers slowly: its `withdraw` is still unanswered when N+1 arrives.
    control_b.delay_acks(Duration::from_millis(700));
    env.refuse_on_a().await;
    control_a.refuse_hellos(None);
    std::fs::write(&env.path, fenced_json(FENCED_GENERATION + 1, 100)).unwrap();
    wait_until("the role serving again", || {
        env.tunnel.role().phase() == RolePhase::Serving
    })
    .await;
    control_b.delay_acks(Duration::ZERO);
    for control in [&control_a, &control_b] {
        control
            .wait_for("the new generation", |_| {
                control
                    .hellos()
                    .iter()
                    .any(|hello| hello.declaration_generation == Some(FENCED_GENERATION + 1))
            })
            .await;
    }
    wait_until("both members at N+1", || {
        member(&env.tunnel, SG_A) && member(&env.tunnel, SG_B)
    })
    .await;
    assert!(connection_a.close_reason().is_none() && connection_b.close_reason().is_none());
    assert_eq!((env.a.accepted(), env.b.accepted()), (1, 1), "dialed again");
    let response = chat(&connection_a, "req-rejoined", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200, "{}", response.text());
    env.tunnel.stop().await;
}
