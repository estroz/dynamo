// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo relay end to end over real QUIC (SDD 3.6, D-PRL-09, D-PRL-01, D-PRL-02, D-PRL-03;
//! SDD 3.5, D-PXY-15; SDD 5, D-DEP-12).
//!
//! An in-process Stargate replica (`common/stargate.rs`) accepts the relay's tunnel and answers
//! its control stream. The relay is the crate's assembly (`run::start`) with pool-link's
//! in-memory roster and state source, so the tests check what the relay binary adds: the
//! declaration's lifecycle (announce, withdraw on deletion, rejoin on a higher generation,
//! undeclared start), readiness, the metrics and the HTTP port, and the feed round trip from a
//! real Dynamo frontend's feed port (`dynamo_llm::l2`, with pool-link's static token validator
//! in place of the TokenReview API) into the relay's `poolState`.
//!
//! ```text
//! cargo test -p dynamo-l2-relay --test relay
//! ```

#[allow(dead_code)]
#[path = "common/stargate.rs"]
mod stargate;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
use dynamo_l2_relay::config::StargateTarget;
use dynamo_l2_relay::http::{HttpState, router};
use dynamo_l2_relay::metrics::RelayMetrics;
use dynamo_l2_relay::run::{RelayHandle, RelayStartOptions, is_ready, start};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_llm::l2::{L2Feed, L2StartOptions, start_tunnel};
use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::TlsTrust;
use dynamo_pool_link::control::PoolDeclaration;
use dynamo_pool_link::feed::{
    FeedClientConfig, FeedServerConfig, FeedServerTls, ProxyEndpoint, ServiceAccountName,
    StaticTokenValidator,
};
use dynamo_pool_link::names::BackendKind;
use dynamo_pool_link::relay::{
    EngineState, InMemoryPoolState, InMemoryRoster, ModelReadiness, WithdrawalCause,
};
use dynamo_pool_link::state::ModelStatus;
use dynamo_pool_link::wire::control::ControlFrame;
use stargate::{ControlPeer, TestStargate, WAIT, within};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt as _;

const RELAY_ID: &str = "relay-pod-uid-1";
const GENERATION: u64 = 1_796_083_200_000;
const FRONTEND_ID: &str = "frontend-pod-uid-1";
const FEED_SERVER_NAME: &str = "pool-a-frontend.team-a.svc";
const FEED_TOKEN: &str = "relay-feed-token";
const ECHO_MODEL: &str = "echo-model";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn write_declaration(path: &Path, models: &[&str], generation: u64) {
    let models: Vec<_> = models
        .iter()
        .map(|name| serde_json::json!({ "name": name }))
        .collect();
    std::fs::write(
        path,
        serde_json::json!({ "models": models, "generation": generation }).to_string(),
    )
    .unwrap();
}

/// The pool-wide state: `models` ready, with an engine.
fn ready_state(models: &[&str]) -> Arc<InMemoryPoolState> {
    let state = Arc::new(InMemoryPoolState::new());
    for model in models {
        state.update_model(model, |snapshot| {
            snapshot.readiness = Some(ModelReadiness::Ready);
            snapshot.readiness_observed_at_unix_ms = Some(now_ms());
            snapshot.engine = Some(EngineState {
                kv_cache_capacity_tokens: Some(1_600),
                kv_cache_used_tokens: Some(160),
                max_engine_concurrency: Some(8),
                observed_at_unix_ms: Some(now_ms()),
            });
        });
    }
    state
}

fn feed_config(trust: TlsTrust) -> FeedClientConfig {
    let insecure = matches!(trust, TlsTrust::InsecureSkipVerify);
    let mut config = FeedClientConfig::new(
        RELAY_ID,
        TokenProvider::Static(FEED_TOKEN.to_owned()),
        trust,
    );
    config.allow_insecure_trust = insecure;
    config
}

/// Starts the relay against `stargate` with `declaration`, the state `source` and `roster`.
fn relay(
    stargate: &TestStargate,
    declaration: &Path,
    source: Arc<InMemoryPoolState>,
    roster: Arc<InMemoryRoster>,
    feed: FeedClientConfig,
    shutdown: &CancellationToken,
) -> (RelayHandle, watch::Receiver<Vec<String>>) {
    let (declared, declared_rx) = watch::channel(Vec::new());
    let options = RelayStartOptions {
        declaration_poll: Duration::from_millis(50),
        withdraw_timeout: Duration::from_millis(500),
        ..RelayStartOptions::new(
            declaration.to_owned(),
            stargate.client_config(RELAY_ID),
            StargateTarget::Replica(stargate.target()),
            feed,
        )
    };
    let handle = start(options, source, roster, declared, shutdown.clone()).unwrap();
    (handle, declared_rx)
}

async fn wait_until(what: &str, check: impl Fn() -> bool) {
    let waited = tokio::time::timeout(WAIT, async {
        while !check() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(waited.is_ok(), "timed out waiting for {what}");
}

/// The text of `GET path` on the relay's HTTP port.
async fn get(state: &HttpState, path: &str) -> (StatusCode, String) {
    let response = router(state.clone())
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

fn http_state(handle: &RelayHandle) -> HttpState {
    let registry = prometheus::Registry::new();
    let relay = handle.relay().clone();
    let ready = relay.clone();
    RelayMetrics::new(relay, handle.links().clone(), move || is_ready(&ready))
        .unwrap()
        .register(&registry)
        .unwrap();
    let relay = handle.relay().clone();
    HttpState {
        registry,
        ready: Arc::new(move || is_ready(&relay)),
    }
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-03 (SRD PRL-03), D-PRL-09 (SRD PRL-01), D-DEP-12 (SRD
// MDL-16, OBS-11): the relay announces the declaration, becomes ready once a member, publishes
// the pool-wide state, and exports its membership; D-PRL-02 (SRD PRL-02, DSC-07): a deleted
// declaration is withdrawn and the tunnel closed, a higher generation rejoins, and the relay's
// own shutdown withdraws nothing.
#[tokio::test]
async fn the_relay_announces_publishes_withdraws_and_rejoins() {
    let stargate = TestStargate::start();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    write_declaration(&path, &["model-a", "model-b"], GENERATION);
    let roster = Arc::new(InMemoryRoster::new());
    roster.set(Vec::new());
    let shutdown = CancellationToken::new();
    let (handle, declared) = relay(
        &stargate,
        &path,
        ready_state(&["model-a"]),
        roster,
        feed_config(TlsTrust::InsecureSkipVerify),
        &shutdown,
    );
    let http = http_state(&handle);
    assert!(!handle.is_ready());
    let (status, body) = get(&http, "/health").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(*declared.borrow(), ["model-a", "model-b"]);

    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    control
        .wait_for("the hello", |control| !control.hellos().is_empty())
        .await;
    let hello = control.hellos().remove(0);
    assert_eq!(hello.replica_id, RELAY_ID);
    assert_eq!(hello.backend_kind, "dynamo");
    assert_eq!(hello.declaration_generation, Some(GENERATION));
    let names: Vec<_> = hello.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["model-a", "model-b"]);
    wait_until("ready", || handle.is_ready()).await;
    assert_eq!(get(&http, "/health").await.0, StatusCode::OK);
    assert_eq!(get(&http, "/live").await.0, StatusCode::OK);

    // D-PRL-09 (SRD PRL-01, PRL-03): the state source's readiness and engine reach Stargate;
    // a declared model the source does not know is absent.
    control
        .wait_for("model-a active with its engine", |control| {
            control.states().iter().any(|state| {
                state.models.iter().any(|model| {
                    model.model == "model-a"
                        && model.status == Some(ModelStatus::Active)
                        && model
                            .total
                            .as_ref()
                            .is_some_and(|total| total.kv_cache_capacity_tokens == Some(1_600))
                })
            })
        })
        .await;
    assert!(control.states().iter().all(|state| {
        state
            .models
            .iter()
            .filter(|model| model.model == "model-b")
            .all(|model| model.status.is_none())
    }));

    // D-DEP-12 (SRD MDL-16, OBS-11): the shared relay series.
    let (_, metrics) = get(&http, "/metrics").await;
    for line in [
        "l2_relay_stargate_replicas{refusal=\"\",state=\"member\"} 1",
        "l2_relay_ready 1",
        "l2_relay_roster_known 1",
        "l2_relay_proxies{state=\"expected\"} 0",
        "l2_relay_tunnels{state=\"connected\"} 1",
        "l2_relay_withdrawn{cause=\"deleted\"} 0",
    ] {
        assert!(
            metrics.lines().any(|candidate| candidate == line),
            "missing {line:?} in:\n{metrics}"
        );
    }

    // Deleted: withdrawn at the declaration's generation, the tunnel closed.
    std::fs::remove_file(&path).unwrap();
    control
        .wait_for("withdraw", |control| {
            control.frames().iter().any(|frame| {
                matches!(frame, ControlFrame::Withdraw(withdraw)
                    if withdraw.declaration_generation == Some(GENERATION))
            })
        })
        .await;
    within(connection.closed()).await;
    assert_eq!(
        handle
            .relay()
            .withdrawal()
            .map(|withdrawal| withdrawal.cause),
        Some(WithdrawalCause::Deleted)
    );
    let (_, metrics) = get(&http, "/metrics").await;
    assert!(metrics.contains("l2_relay_withdrawn{cause=\"deleted\"} 1"));
    assert!(metrics.contains(&format!("l2_relay_withdrawn_generation {GENERATION}")));

    // Recreated with a higher generation: dialed again and announced.
    write_declaration(&path, &["model-a"], GENERATION + 1);
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    control
        .wait_for("the new generation", |control| {
            control
                .hellos()
                .iter()
                .any(|hello| hello.declaration_generation == Some(GENERATION + 1))
        })
        .await;
    wait_until("the declared names follow", || {
        *declared.borrow() == ["model-a"]
    })
    .await;

    // The relay replica's own shutdown: the stream finishes, nothing is withdrawn.
    shutdown.cancel();
    within(handle.wait()).await;
    assert!(
        !control
            .frames()
            .iter()
            .any(|frame| matches!(frame, ControlFrame::Withdraw(_))),
        "a relay replica's shutdown must not withdraw the pool"
    );
}

// D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-09 (SRD PRL-01): a declaration file missing at start
// dials nothing and leaves the relay not ready; the first valid file joins.
#[tokio::test]
async fn a_missing_declaration_dials_nothing_until_it_appears() {
    let stargate = TestStargate::start();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    let roster = Arc::new(InMemoryRoster::new());
    let shutdown = CancellationToken::new();
    let (handle, _declared) = relay(
        &stargate,
        &path,
        ready_state(&["model-a"]),
        roster,
        feed_config(TlsTrust::InsecureSkipVerify),
        &shutdown,
    );
    let early = tokio::time::timeout(Duration::from_millis(300), stargate.endpoint.accept()).await;
    assert!(early.is_err(), "dialed without a declaration");
    assert!(!handle.is_ready());
    assert_eq!(
        handle
            .relay()
            .withdrawal()
            .map(|withdrawal| withdrawal.cause),
        Some(WithdrawalCause::Undeclared)
    );

    write_declaration(&path, &["model-a"], GENERATION);
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    control
        .wait_for("the hello", |control| !control.hellos().is_empty())
        .await;
    wait_until("ready", || handle.is_ready()).await;
    shutdown.cancel();
    within(handle.wait()).await;
}

/// A certificate for the frontend Service's name, and the relay's trust in it.
fn feed_certificate() -> (FeedServerTls, TlsTrust) {
    let certified = rcgen::generate_simple_self_signed(vec![FEED_SERVER_NAME.to_owned()]).unwrap();
    let pem = certified.cert.pem();
    (
        FeedServerTls::from_pem(
            pem.as_bytes(),
            certified.key_pair.serialize_pem().as_bytes(),
        )
        .unwrap(),
        TlsTrust::from_pem(pem.as_bytes()).unwrap(),
    )
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-PRL-04 (SRD PRL-04), D-PRL-09 (SRD PRL-07): the feed
// round trip. A real Dynamo frontend (its HTTP service with the echo engine, its L2 tunnel and
// feed port) reports its accounting; the relay dials it from the roster with its token, and
// publishes the frontend's entry under its tunnel replica ID, a complete pool total, and the
// frontend's draining on its shutdown (D-PXY-06).
#[tokio::test]
async fn a_frontend_feed_reaches_stargate_through_the_relay() {
    // The frontend: the echo model, a tunnel to its own Stargate replica, the feed.
    let service = HttpService::builder().build().unwrap();
    service
        .model_manager()
        .add_chat_completions_model(
            ECHO_MODEL,
            "checksum",
            Arc::new(StreamingEngineAdapter::new(make_echo_engine())),
        )
        .unwrap();
    let relay_account = ServiceAccountName::new("team-a", "pool-a-l2-relay");
    let (tls, trust) = feed_certificate();
    let frontend_stargate = TestStargate::start();
    let frontend_shutdown = CancellationToken::new();
    let tunnel = start_tunnel(
        &service,
        frontend_stargate.target(),
        frontend_stargate.client_config(FRONTEND_ID),
        PoolDeclaration::new(BackendKind::Dynamo, [ECHO_MODEL]),
        None,
        L2StartOptions {
            drain_timeout: Duration::from_secs(2),
            feed: Some(L2Feed {
                config: FeedServerConfig::new(
                    "127.0.0.1:0".parse::<SocketAddr>().unwrap(),
                    tls,
                    relay_account.clone(),
                    "replaced-by-the-tunnel",
                    1,
                ),
                validator: Arc::new(
                    StaticTokenValidator::new().with_token(FEED_TOKEN, relay_account),
                ),
            }),
            ..L2StartOptions::new(frontend_shutdown.clone())
        },
    )
    .unwrap();
    let frontend_tunnel = frontend_stargate.accept().await;
    let feed_addr = tunnel.feed_addr().unwrap();

    // The relay: the frontend is its roster.
    let stargate = TestStargate::start();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pool.json");
    write_declaration(&path, &[ECHO_MODEL], GENERATION);
    let roster = Arc::new(InMemoryRoster::new());
    roster.set(vec![ProxyEndpoint::new(
        FRONTEND_ID,
        feed_addr.to_string(),
        FEED_SERVER_NAME,
    )]);
    let shutdown = CancellationToken::new();
    let (handle, _declared) = relay(
        &stargate,
        &path,
        ready_state(&[ECHO_MODEL]),
        roster,
        feed_config(trust),
        &shutdown,
    );
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;

    // The frontend's entry, under its tunnel replica ID, and a complete pool total.
    control
        .wait_for("the frontend's entry", |control| {
            control.states().iter().any(|state| {
                state.proxies.iter().any(|proxy| {
                    proxy.replica_id == FRONTEND_ID
                        && proxy.models.as_ref().is_some_and(|models| {
                            models.iter().any(|model| {
                                model.model == ECHO_MODEL
                                    && model.status == Some(ModelStatus::Active)
                            })
                        })
                })
            })
        })
        .await;
    control
        .wait_for("the complete total", |control| {
            control.states().iter().any(|state| {
                state.models.iter().any(|model| {
                    model.model == ECHO_MODEL
                        && model.total.as_ref().is_some_and(|total| {
                            total.queue_size == Some(0) && total.num_running_queries == Some(0)
                        })
                })
            })
        })
        .await;
    assert!(
        control
            .states()
            .iter()
            .any(|state| { state.roster.as_deref() == Some(&[FRONTEND_ID.to_owned()][..]) })
    );
    let coverage = handle.relay().proxy_coverage();
    assert_eq!(
        (coverage.expected, coverage.connected, coverage.fresh),
        (Some(1), 1, 1)
    );
    let view = handle.relay().view();
    assert!(view.proxies[FRONTEND_ID].fresh);
    let total = view.models[ECHO_MODEL].total.clone().unwrap();
    assert_eq!(total.queue_size, Some(0));
    assert_eq!(total.kv_cache_capacity_tokens, Some(1_600));
    assert!(tunnel.feed().unwrap().stats().accepted >= 1);

    // D-PXY-06 (SRD PXY-09, MDL-09): the frontend's SIGTERM reaches Stargate as draining.
    frontend_shutdown.cancel();
    control
        .wait_for("the frontend draining", |control| {
            control.states().iter().any(|state| {
                state.proxies.iter().any(|proxy| {
                    proxy.replica_id == FRONTEND_ID
                        && proxy.models.as_ref().is_some_and(|models| {
                            models.iter().any(|model| {
                                model.model == ECHO_MODEL
                                    && model.status == Some(ModelStatus::Draining)
                            })
                        })
                })
            })
        })
        .await;
    within(frontend_tunnel.closed()).await;
    within(tunnel.stop()).await;
    shutdown.cancel();
    within(handle.wait()).await;
}
