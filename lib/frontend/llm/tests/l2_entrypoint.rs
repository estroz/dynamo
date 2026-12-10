// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The L2 wiring of the HTTP entrypoint, end to end (SDD 3.5, D-PXY-01, D-PXY-06, D-PXY-13).
//!
//! `HttpFrontend::run` runs with a process-local `DistributedRuntime`, the echo engine in
//! process, an ephemeral HTTP port and explicit L2 settings that point at an in-process Stargate
//! replica (`common/l2_stargate.rs`). These tests check what only the entrypoint does:
//!
//! - the settings are resolved and the tunnel dials once the listener is bound; it carries
//!   requests only (protocol version 4: the pool relay announces the pool, D-PRL-09);
//! - the runtime's shutdown drains the tunnel and the HTTP listener together: a new tunnel
//!   request gets `draining`, an in-flight tunnel request holds the listener's drain (its
//!   inflight permit) and finishes, and `run` returns only after the tunnel has closed (its
//!   `stop` and graceful-task guard); without a feed (these settings have none) nothing else
//!   holds an idle frontend's shutdown;
//! - explicit settings win over `DYN_L2_*`, also when they leave L2 off (D-PXY-13).
//!
//! The feed's draining report on shutdown is tested with the tunnel (`l2_tunnel.rs`), where a
//! test validator stands in for the TokenReview API the entrypoint's feed uses.
//!
//! ```text
//! cargo test -p dynamo-llm --features l2 --test l2_entrypoint
//! ```

#![cfg(feature = "l2")]

#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;
#[allow(dead_code)]
#[path = "common/l2_stargate.rs"]
mod l2_stargate;

use std::path::PathBuf;
use std::time::Duration;

use dynamo_discovery::engines::make_echo_engine;
use dynamo_llm::entrypoint::{EngineConfig, HttpFrontend};
use dynamo_llm::l2::{L2Settings, ProductionConfigCheck};
use dynamo_model_card::local_model::LocalModelBuilder;
use dynamo_pool_link::wire::RecvBodyFrame;
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use l2_frontend::{ECHO_MODEL, WAIT, within};
use l2_stargate::{
    REPLICA_ID, SERVER_NAME, TestResponse, TestStargate, assert_draining_refusal,
    assert_no_control_stream, chat, chat_body, read_head, send_request, stargate_headers,
    streamed_content,
};
use serde_json::json;
use serial_test::serial;
use tempfile::TempDir;

/// The files the L2 settings name: the pool declaration and the CA bundle.
struct L2Files {
    _dir: TempDir,
    pool: PathBuf,
    ca: PathBuf,
}

fn l2_files(stargate: &TestStargate) -> L2Files {
    let dir = tempfile::tempdir().unwrap();
    let pool = dir.path().join("pool.json");
    std::fs::write(&pool, json!({"models": [{"name": ECHO_MODEL}]}).to_string()).unwrap();
    let ca = dir.path().join("ca.pem");
    std::fs::write(&ca, &stargate.cert_pem).unwrap();
    L2Files {
        _dir: dir,
        pool,
        ca,
    }
}

fn settings(stargate: &TestStargate, files: &L2Files) -> L2Settings {
    L2Settings {
        seed: Some(stargate.addr().to_string()),
        pool_config: Some(files.pool.clone()),
        replica_id: Some(REPLICA_ID.to_owned()),
        tls_ca_path: Some(files.ca.clone()),
        tls_server_name: Some(SERVER_NAME.to_owned()),
        ..L2Settings::default()
    }
}

/// The echo engine in process, on an ephemeral HTTP port.
async fn engine_config() -> EngineConfig {
    let model = LocalModelBuilder::default()
        .model_name(Some(ECHO_MODEL.to_owned()))
        .http_port(0)
        .build()
        .await
        .unwrap();
    EngineConfig::InProcessText {
        engine: make_echo_engine(),
        model: Box::new(model),
    }
}

async fn runtime() -> DistributedRuntime {
    DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap()
}

// D-PXY-01 (SRD PXY-01), D-PXY-06 (SRD PXY-09, MDL-09): the entrypoint dials Stargate with the
// configured settings and drains the tunnel with the listener on the runtime's shutdown.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn entrypoint_serves_the_tunnel_and_drains_it_with_the_listener() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let run = tokio::spawn(
        HttpFrontend::default()
            .l2_settings(settings(&stargate, &files))
            .run(drt.clone(), engine_config().await),
    );

    // The listener is bound before the tunnel dials; the tunnel serves through the router and
    // opens no control stream.
    let connection = stargate.accept().await;
    let response = chat(&connection, "req-1", ECHO_MODEL, &[], true).await;
    assert_eq!(response.status, 200, "{}", response.text());
    assert_eq!(streamed_content(&response.text()), "hello");

    // An in-flight request: about 1.5 s of output at 10 ms per character.
    let prompt = "z".repeat(150);
    let mut in_flight = send_request(
        &connection,
        "/v1/chat/completions",
        &stargate_headers("req-in-flight", ECHO_MODEL),
        &chat_body(ECHO_MODEL, &prompt, true),
    )
    .await;
    let (status, _) = read_head(&mut in_flight).await;
    assert_eq!(status, 200);

    assert_no_control_stream(&connection, Duration::from_millis(200)).await;

    // SIGTERM: the runtime cancels its endpoint token. A new tunnel request is refused with
    // `draining` from then on.
    drt.shutdown();
    let refused = refused_when_draining(&connection).await;
    assert_draining_refusal(&refused, "req-new");

    // The in-flight tunnel request holds the HTTP listener's drain (its inflight permit).
    assert!(
        !run.is_finished(),
        "the frontend stopped before an in-flight tunnel request finished"
    );
    let mut text = String::new();
    loop {
        match within(in_flight.recv_body()).await.unwrap() {
            RecvBodyFrame::Body(chunk) => text.push_str(std::str::from_utf8(&chunk).unwrap()),
            RecvBodyFrame::End => break,
            RecvBodyFrame::TrailersReady => panic!("no trailers"),
        }
    }
    assert_eq!(streamed_content(&text), prompt);

    // `run` returns only after the tunnel closed its connection (its `stop`).
    within(run).await.unwrap().unwrap();
    assert!(
        connection.close_reason().is_some(),
        "the tunnel was still open when the frontend returned"
    );
}

// D-PXY-13 (SRD PXY-12, PRC-03): settings passed explicitly win over `DYN_L2_*`, also when they
// leave L2 off: the launcher parsed the flags, and the environment must not turn L2 back on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn explicit_settings_win_over_the_environment() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let seed = stargate.addr().to_string();
    let vars = [
        ("DYN_L2_SEED", Some(seed.as_str())),
        ("DYN_L2_POOL_CONFIG", files.pool.to_str()),
        ("DYN_L2_TLS_CA_PATH", files.ca.to_str()),
        ("DYN_L2_TLS_SERVER_NAME", Some(SERVER_NAME)),
        ("DYN_L2_REPLICA_ID", Some(REPLICA_ID)),
    ];
    temp_env::async_with_vars(vars, async {
        let drt = runtime().await;
        let run = tokio::spawn(
            HttpFrontend::default()
                .l2_settings(L2Settings::default())
                .run(drt.clone(), engine_config().await),
        );
        let dialed =
            tokio::time::timeout(Duration::from_millis(500), stargate.endpoint.accept()).await;
        assert!(dialed.is_err(), "L2 started from the environment");
        drt.shutdown();
        within(run).await.unwrap().unwrap();
    })
    .await;
}

// D-PXY-13 (SRD PXY-12, PRC-03): a Rust entrypoint started without explicit settings reads
// `DYN_L2_*`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn without_explicit_settings_the_environment_is_read() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let seed = stargate.addr().to_string();
    let vars = [
        ("DYN_L2_SEED", Some(seed.as_str())),
        ("DYN_L2_POOL_CONFIG", files.pool.to_str()),
        ("DYN_L2_TLS_CA_PATH", files.ca.to_str()),
        ("DYN_L2_TLS_SERVER_NAME", Some(SERVER_NAME)),
        ("DYN_L2_REPLICA_ID", Some(REPLICA_ID)),
    ];
    temp_env::async_with_vars(vars, async {
        let drt = runtime().await;
        let run = tokio::spawn(HttpFrontend::default().run(drt.clone(), engine_config().await));
        let connection = stargate.accept().await;
        let response = chat(&connection, "req-env", ECHO_MODEL, &[], false).await;
        assert_eq!(response.status, 200);
        drt.shutdown();
        within(run).await.unwrap().unwrap();
    })
    .await;
}

// D-PXY-13 (SRD PXY-12, PRC-03): an invalid L2 configuration fails startup before anything is
// built or bound; an invalid declaration file is one (a missing one is not: the frontend then
// starts withdrawn, see l2_tunnel).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn invalid_l2_configuration_fails_startup() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let mut broken = settings(&stargate, &files);
    let invalid = files.pool.with_file_name("invalid.json");
    std::fs::write(&invalid, "{").unwrap();
    broken.pool_config = Some(invalid);
    let error = within(
        HttpFrontend::default()
            .l2_settings(broken)
            .run(drt.clone(), engine_config().await),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("invalid.json"), "{error}");
    drt.shutdown();
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): with the production check, development-only settings fail
// startup before anything is built or bound, and the error names every one of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn the_production_check_fails_startup_with_every_violation() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let insecure = L2Settings {
        tls_ca_path: None,
        tls_insecure: true,
        production_config_check: ProductionConfigCheck::On,
        ..settings(&stargate, &files)
    };
    let error = within(
        HttpFrontend::default()
            .l2_settings(insecure)
            .run(drt.clone(), engine_config().await),
    )
    .await
    .unwrap_err()
    .to_string();
    // The test's replica ID is no pod UID, whether or not POD_UID is set here.
    for expected in [
        "L2 production configuration check failed",
        "--l2-tls-insecure",
        "--l2-token-file",
        "pod UID",
    ] {
        assert!(error.contains(expected), "{expected}: {error}");
    }
    assert_eq!(
        stargate.endpoint.open_connections(),
        0,
        "a tunnel was dialed"
    );
    drt.shutdown();
}

/// The first answer to a new tunnel request that is not served: once the runtime's shutdown
/// reached the tunnel handler or the tunnel, the pool-link `draining` refusal.
async fn refused_when_draining(connection: &quinn::Connection) -> TestResponse {
    tokio::time::timeout(WAIT, async {
        loop {
            let response = chat(connection, "req-new", ECHO_MODEL, &[], true).await;
            if response.status != 200 {
                return response;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("no draining refusal")
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07): SIGTERM on an idle frontend without a
// feed: nothing waits for a relay, the listener and the tunnel drain at once, and `run` returns
// after the tunnel closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn idle_shutdown_without_a_feed_is_prompt() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let run = tokio::spawn(
        HttpFrontend::default()
            .l2_settings(settings(&stargate, &files))
            .run(drt.clone(), engine_config().await),
    );
    let connection = stargate.accept().await;
    let response = chat(&connection, "req-1", ECHO_MODEL, &[], false).await;
    assert_eq!(response.status, 200);

    let started = std::time::Instant::now();
    drt.shutdown();
    within(run).await.unwrap().unwrap();
    within(connection.closed()).await;
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the idle shutdown took {:?}",
        started.elapsed()
    );
}
