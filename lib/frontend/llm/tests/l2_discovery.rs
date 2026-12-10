// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend following the L2 environment's replica list (SDD 3.7, D-DSC-02 to
//! D-DSC-04; SDD 3.5, D-PXY-01, D-PXY-05, D-PXY-06, D-PXY-15; SDD 3.6, D-PRL-02; SDD 4.7,
//! D-SEC-02).
//!
//! An in-process WatchStargates seed (`common/l2_seed.rs`) lists two in-process Stargate
//! replicas (`common/l2_stargate.rs`), each with a certificate from one test CA. The frontend
//! (`dynamo_llm::l2::start_discovery`, or `dynamo_llm::l2::start` from resolved settings) follows
//! the list with pool-link's `Discovery` and keeps one tunnel per listed replica with its
//! `TunnelSet`. The tunnels carry requests only (protocol version 4: no control stream; the
//! pool's announcement and membership are the pool relay's, D-PRL-09). As pool-link's own
//! discovery tests (`discovery/tests.rs`), with the frontend's handler, readiness, metrics, feed
//! and shutdown on top.
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_discovery
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_feed.rs"]
mod l2_feed;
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
use dynamo_pool_link::control::PoolDeclaration;
use dynamo_pool_link::discovery::{DiscoveryConfig, DiscoveryStatus, TunnelState};
use dynamo_pool_link::names::BackendKind;
use dynamo_pool_link::state::ModelStatus;
use l2_feed::{TestRelay, feed_cert, test_feed};
use l2_frontend::{ECHO_MODEL, Frontend, WAIT, frontend, get, within};
use l2_seed::{REGION, REPLICA_DRAINING, REPLICA_READY, StargateInfo, TestSeed, environment};
use l2_stargate::{
    SERVER_NAME, TestCa, TestStargate, answer_handshake, assert_no_control_stream, chat,
};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

const SG_A: &str = "east/sg-a";
const SG_B: &str = "east/sg-b";

// ---------------------------------------------------------------------------------------------
// Harness

/// Every tunnel a [`ListedStargate`] accepted, in order.
type Accepted = Arc<Mutex<Vec<quinn::Connection>>>;

/// A listed Stargate replica: accepts every tunnel and answers its handshake with the replica's
/// ID.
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
                    tunnels.lock().unwrap().push(connection);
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
    async fn tunnel(&self, count: usize) -> quinn::Connection {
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

fn discovery_status(tunnel: &L2Tunnel) -> DiscoveryStatus {
    tunnel
        .links()
        .discovery()
        .expect("a discovery seed")
        .status()
}

/// Two listed replicas, both dialed and connected, and a test relay reading the feed.
struct Environment {
    frontend: Frontend,
    a: ListedStargate,
    b: ListedStargate,
    seed: TestSeed,
    tunnel: L2Tunnel,
    relay: TestRelay,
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
        let cert = feed_cert();
        let tunnel = start_discovery(
            &frontend.service,
            discovery_config(&seed),
            ca.client_config(),
            pool(),
            None,
            L2StartOptions {
                feed: Some(test_feed(&cert)),
                ..options(&shutdown)
            },
        )
        .unwrap();
        let relay = TestRelay::start(tunnel.feed_addr().unwrap(), &cert);
        let environment = Self {
            frontend,
            a,
            b,
            seed,
            tunnel,
            relay,
            shutdown,
        };
        environment.a.tunnel(1).await;
        environment.b.tunnel(1).await;
        wait_until("both tunnels connected", || {
            [SG_A, SG_B]
                .iter()
                .all(|id| connected(&environment.tunnel, id))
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

// D-DSC-03 (SRD PRL-05, RES-07), D-PXY-05 (SRD PXY-08), D-PRL-09 (SRD PRL-01): both listed
// replicas get a tunnel from one client, carrying requests only; requests arrive through both; the
// replica is ready; the follower and the tunnels are metrics.
#[tokio::test]
async fn every_listed_replica_gets_a_tunnel() {
    let env = Environment::start().await;
    let connection_a = env.a.tunnel(1).await;
    let connection_b = env.b.tunnel(1).await;

    // The seed was asked for the v2 environment list.
    let request = env.seed.requests().remove(0);
    assert_eq!((request.version, request.scope), (2, 0));
    assert!(matches!(
        discovery_status(&env.tunnel),
        DiscoveryStatus::Live { version: 2 }
    ));

    // Version 4: no control stream on either tunnel.
    for connection in [&connection_a, &connection_b] {
        assert_no_control_stream(connection, Duration::from_millis(300)).await;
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

// D-DSC-03 (SRD PRL-05), D-PXY-05 (SRD PXY-08): a replica that leaves the list has its tunnel
// drained and forgotten; one listed as draining is not dialed; one listed again is dialed again.
#[tokio::test]
async fn a_replica_removed_from_the_list_is_drained_and_forgotten() {
    let env = Environment::start().await;
    let connection_a = env.a.tunnel(1).await;
    let connection_b = env.b.tunnel(1).await;

    env.seed
        .publish(environment(vec![env.a.info(REPLICA_READY)]));
    within(connection_b.closed()).await;
    wait_until("B leaves the tunnel set", || {
        tunnel_state(&env.tunnel, SG_B).is_none()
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
    wait_until("B connected again", || connected(&env.tunnel, SG_B)).await;

    env.tunnel.stop().await;
}

// D-DSC-04 (SRD DSC-09, RES-03): the seed going down makes the list unavailable, nothing else:
// every tunnel stays, requests flow, the replica stays ready; the seed coming back changes no
// tunnel.
#[tokio::test]
async fn a_seed_outage_keeps_the_tunnels() {
    let env = Environment::start().await;
    let connection_a = env.a.tunnel(1).await;
    let connection_b = env.b.tunnel(1).await;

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
        assert!(connected(&env.tunnel, id), "{id}");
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

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07): on the frontend's shutdown the feed
// reports every model draining to the relay, then the tunnel set drains every tunnel and the
// follower stops.
#[tokio::test]
async fn shutdown_reports_draining_then_drains_every_tunnel() {
    let env = Environment::start().await;
    let connection_a = env.a.tunnel(1).await;
    let connection_b = env.b.tunnel(1).await;
    env.relay
        .wait_for("the first report", |relay| !relay.whole().is_empty())
        .await;

    env.shutdown.cancel();
    env.relay
        .wait_for("the draining report", |relay| {
            relay
                .last_status(ECHO_MODEL)
                .is_some_and(|status| status == ModelStatus::Draining)
        })
        .await;
    within(connection_a.closed()).await;
    within(connection_b.closed()).await;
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
    let connection_a = a.tunnel(1).await;
    let connection_b = b.tunnel(1).await;
    wait_until("both connected", || {
        connected(&tunnel, SG_A) && connected(&tunnel, SG_B)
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

// D-PRL-02 (SRD PRL-02, DSC-07), D-DSC-03 (SRD PRL-05): a deleted declaration drains and closes
// every tunnel and stops the follower; a declaration that appears again dials every listed
// replica again, without a restart.
#[tokio::test]
async fn a_deleted_declaration_closes_every_tunnel_until_it_is_back() {
    let pool_json = format!(r#"{{"models": [{{"name": "{ECHO_MODEL}"}}]}}"#);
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
    std::fs::write(&path, &pool_json).unwrap();
    let shutdown = CancellationToken::new();
    let tunnel = start_discovery(
        &frontend.service,
        discovery_config(&seed),
        ca.client_config(),
        pool(),
        Some(path.clone()),
        L2StartOptions {
            declaration_poll: Duration::from_millis(50),
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection_a = a.tunnel(1).await;
    let connection_b = b.tunnel(1).await;
    wait_until("both connected", || {
        connected(&tunnel, SG_A) && connected(&tunnel, SG_B)
    })
    .await;

    // Deleted: every tunnel closed, the follower stopped; ready for direct clients.
    std::fs::remove_file(&path).unwrap();
    within(connection_a.closed()).await;
    within(connection_b.closed()).await;
    wait_until("the tunnel set down", || {
        tunnel.links().tunnels().is_empty()
    })
    .await;
    assert_eq!(get(&frontend, "/health").await.0, 200);

    // Back: both replicas are dialed again.
    std::fs::write(&path, &pool_json).unwrap();
    a.tunnel(2).await;
    b.tunnel(2).await;
    wait_until("both connected again", || {
        connected(&tunnel, SG_A) && connected(&tunnel, SG_B)
    })
    .await;
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-DSC-03 (SRD PRL-05): a redial dials the seed's current list,
// not the one from before the deletion: a replica that left the list meanwhile is not dialed.
#[tokio::test]
async fn a_redial_dials_the_fresh_replica_list() {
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
            ..options(&shutdown)
        },
    )
    .unwrap();
    let connection_b = b.tunnel(1).await;
    a.tunnel(1).await;
    wait_until("both connected", || {
        connected(&tunnel, SG_A) && connected(&tunnel, SG_B)
    })
    .await;

    std::fs::remove_file(&path).unwrap();
    within(connection_b.closed()).await;
    wait_until("the tunnel set down", || {
        tunnel.links().tunnels().is_empty()
    })
    .await;

    // B leaves the list while the declaration is gone; then it is recreated. The seed answers
    // the redial's stream after 300 ms: dialing the kept list would reach B first.
    seed.publish(environment(vec![a.info(REPLICA_READY)]));
    seed.set_delay(Duration::from_millis(300));
    std::fs::write(&path, pool_json(GENERATION + 1)).unwrap();
    a.tunnel(2).await;
    wait_until("A connected again", || connected(&tunnel, SG_A)).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(b.accepted(), 1, "B, gone from the list, was dialed again");
    assert!(tunnel_state(&tunnel, SG_B).is_none());
    tunnel.stop().await;
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): with a
// discovery seed, a frontend whose declaration file does not exist at start reads no seed and
// dials no listed replica, and is ready for direct clients; the first valid declaration dials
// every listed replica.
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
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        (a.accepted(), b.accepted()),
        (0, 0),
        "dialed without a declaration"
    );
    assert_eq!(discovery_status(&tunnel), DiscoveryStatus::Idle);

    std::fs::write(
        &path,
        format!(r#"{{"generation": {GENERATION}, "models": [{{"name": "{ECHO_MODEL}"}}]}}"#),
    )
    .unwrap();
    a.tunnel(1).await;
    b.tunnel(1).await;
    wait_until("both connected", || {
        connected(&tunnel, SG_A) && connected(&tunnel, SG_B)
    })
    .await;
    let metrics = get(&frontend, "/metrics").await.1;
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
    wait_until("connected", || connected(&tunnel, SG_A)).await;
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
    wait_until("connected", || connected(&tunnel, SG_A)).await;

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
    assert_eq!(get(&frontend, "/health").await.0, 200);
    tunnel.stop().await;
}
