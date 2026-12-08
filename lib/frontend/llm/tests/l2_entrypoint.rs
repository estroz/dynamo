// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The L2 wiring of the HTTP entrypoint, end to end (SDD 3.5, D-PXY-01, D-PXY-06, D-PXY-13).
//!
//! `HttpFrontend::run` runs with a process-local `DistributedRuntime`, the echo engine in
//! process, an ephemeral HTTP port and explicit L2 settings that point at an in-process Stargate
//! replica (`common/l2_stargate.rs`). These tests check what only the entrypoint does:
//!
//! - the settings are resolved and the tunnel dials once the listener is bound, and the relay
//!   role joins with the declaration on the control stream;
//! - the runtime's shutdown first reports the replica's models draining on the control stream
//!   and waits for Stargate's answer (bounded by 2 s), also when the frontend is idle and its
//!   listener drains at once, then drains the tunnel and the HTTP listener together: a new tunnel
//!   request gets `draining`, an in-flight tunnel request holds the listener's drain (its
//!   inflight permit) and finishes, and `run` returns only after the tunnel has closed (its
//!   `stop` and graceful-task guard);
//! - explicit settings win over `DYN_L2_*`, also when they leave L2 off (D-PXY-13).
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
use dynamo_llm::l2::L2Settings;
use dynamo_model_card::local_model::LocalModelBuilder;
use dynamo_pool_link::state::ModelStatus;
use dynamo_pool_link::wire::RecvBodyFrame;
use dynamo_pool_link::wire::control::ControlFrame;
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use l2_frontend::{ECHO_MODEL, within};
use l2_stargate::{
    ControlPeer, REPLICA_ID, SERVER_NAME, TestStargate, assert_draining_refusal, chat, chat_body,
    read_head, send_request, stargate_headers, streamed_content,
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

    // The listener is bound before the tunnel dials; the relay role joins on the control
    // stream with the declaration, and the tunnel serves through the router.
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    control
        .wait_for("the pool's hello", |_| {
            control
                .hellos()
                .iter()
                .any(|hello| hello.models.iter().any(|model| model.name == ECHO_MODEL))
        })
        .await;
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

    // SIGTERM: the runtime cancels its endpoint token. The role reports the model draining
    // first (D-PRL-02), while the tunnel still serves.
    drt.shutdown();
    control
        .wait_for("the draining report", |_| {
            control.updates().iter().any(|update| {
                update.models.iter().any(|m| {
                    m.model == ECHO_MODEL
                        && m.status == Some(dynamo_pool_link::state::ModelStatus::Draining)
                })
            })
        })
        .await;

    // A new tunnel request is refused with `draining`.
    let refused = chat(&connection, "req-new", ECHO_MODEL, &[], true).await;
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
        let _control = ControlPeer::accept(&connection).await;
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

/// Starts the entrypoint against `stargate` and returns its task and the joined control stream.
async fn joined(
    stargate: &TestStargate,
    files: &L2Files,
    drt: &DistributedRuntime,
) -> (
    tokio::task::JoinHandle<anyhow::Result<()>>,
    quinn::Connection,
    ControlPeer,
) {
    let run = tokio::spawn(
        HttpFrontend::default()
            .l2_settings(settings(stargate, files))
            .run(drt.clone(), engine_config().await),
    );
    let connection = stargate.accept().await;
    let control = ControlPeer::accept(&connection).await;
    // Joined: the hello and the first state were answered.
    control
        .wait_for("the hello and the state answered", |frames| {
            frames
                .iter()
                .any(|frame| matches!(frame, ControlFrame::StateUpdate(_)))
        })
        .await;
    (run, connection, control)
}

/// The index of the first `stateUpdate` reporting every model draining.
fn draining_report(frames: &[ControlFrame]) -> Option<usize> {
    frames.iter().position(|frame| {
        matches!(frame, ControlFrame::StateUpdate(update)
            if !update.models.is_empty()
                && update.models.iter().all(|model| model.status == Some(ModelStatus::Draining)))
    })
}

// D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09, MDL-09): SIGTERM on an idle frontend. The HTTP
// listener drains at once, but the tunnel stays up until Stargate has answered the draining
// report; only then does the control stream end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn idle_shutdown_waits_for_the_draining_report_answer() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let (run, _connection, control) = joined(&stargate, &files, &drt).await;

    // Stargate answers slowly from now on.
    control.delay_acks(Duration::from_millis(500));
    drt.shutdown();
    let answered_at_end = control.wait_ended().await;
    let frames = control.frames();
    let report = draining_report(&frames).expect("a draining report");
    assert!(
        answered_at_end > report,
        "the control stream ended before Stargate answered the draining report \
         ({answered_at_end} frames answered, the report is frame {report}): {frames:?}"
    );
    within(run).await.unwrap().unwrap();
}

// D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09): an unanswered draining report holds an idle
// frontend's shutdown for its bound (2 s), no longer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn idle_shutdown_bounds_an_unanswered_draining_report() {
    let stargate = TestStargate::start();
    let files = l2_files(&stargate);
    let drt = runtime().await;
    let (run, _connection, control) = joined(&stargate, &files, &drt).await;

    // Stargate stops answering.
    control.delay_acks(Duration::from_secs(60));
    let started = std::time::Instant::now();
    drt.shutdown();
    within(run).await.unwrap().unwrap();
    let took = started.elapsed();
    assert!(draining_report(&control.frames()).is_some());
    assert!(
        took >= Duration::from_millis(1_800),
        "the shutdown did not wait for the report: {took:?}"
    );
    assert!(
        took < Duration::from_secs(5),
        "the report held the shutdown too long: {took:?}"
    );
}
