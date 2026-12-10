// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! D-PXY-13 regression (SDD 3.5, D-PXY-13; SDD 6, D-TST-02; SRD PXY-12, PRC-03): the frontend
//! without L2 configuration behaves as it does without the `l2` feature.
//!
//! The Dynamo frontend also serves with no L2 at all (a DynamoGraphDeployment on its own cluster),
//! so the L2 integration must change nothing there. This file runs the frontend with an echo
//! engine and router-like failing engines, no `DYN_L2_*` variable set, and direct HTTP clients.
//! It checks the same expectations in both builds, so running it with and without the feature
//! compares the two:
//!
//! ```text
//! cargo test -p dynamo-llm --test l2_inert
//! cargo test -p dynamo-llm --features l2 --test l2_inert
//! ```
//!
//! - Responses, status codes and headers: streaming and unary chat as today; 529, 429, 503 and
//!   404 keep their status and carry no `x-stargate-*` refusal header; a direct client's headers
//!   reach the routes unchanged (no L2 stripping, no priority or session derivation), and
//!   `x-dynamo-request-priority` from a direct client still sets the engine priority.
//! - Metric names: no series names L2, Stargate, the tunnel or pool-link.
//! - Routes: no route is added.
//! - Identical across builds: the response header names of every request above, the metric
//!   names (the service's own families; not the platform's `process_*` family nor the families
//!   registered once per process) and the route list are compared with one
//!   golden file, `tests/data/l2_inert_golden.json`, in both builds. A difference fails one
//!   build; regenerate the file with `DYNAMO_UPDATE_L2_INERT_GOLDEN=1` only after checking that the
//!   change is not an L2 leak.
//! - Outbound connections, tasks and listeners (`l2` build only, where the code exists): with no
//!   settings, `L2Settings::resolve_off_runtime` returns `None`, and the runtime has exactly as
//!   many tasks, and the process as many open file descriptors (a QUIC endpoint is a UDP socket),
//!   as before the call. `l2_entrypoint.rs` checks the entrypoint itself.

#[allow(dead_code)]
#[path = "common/l2_frontend.rs"]
mod l2_frontend;

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use l2_frontend::{
    DEADLINE_MODEL, ECHO_MODEL, NOT_FOUND_MODEL, OVERLOADED_MODEL, Seen, UNAVAILABLE_MODEL,
    frontend,
};
use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use serial_test::serial;
use tokio_util::sync::CancellationToken;

/// Every L2 variable (`dynamo_llm::l2::config::L2_ENV_VARS`, which exists only in `l2` builds).
const L2_ENV_VARS: [&str; 14] = [
    "DYN_L2_DISCOVERY_SEED",
    "DYN_L2_SEED",
    "DYN_L2_POOL_CONFIG",
    "DYN_L2_TOKEN_FILE",
    "DYN_L2_REPLICA_ID",
    "DYN_L2_TLS_CA_PATH",
    "DYN_L2_TLS_SERVER_NAME",
    "DYN_L2_TLS_INSECURE",
    "DYN_L2_INPUT_TPS_CAPACITY",
    "DYN_L2_FEED_LISTEN",
    "DYN_L2_FEED_CERT_PATH",
    "DYN_L2_FEED_KEY_PATH",
    "DYN_L2_FEED_RELAY_ACCOUNT",
    "DYN_L2_PRODUCTION_CONFIG_CHECK",
];

/// Name fragments no metric of a frontend without L2 may carry.
const L2_METRIC_TOKENS: [&str; 5] = ["l2", "stargate", "tunnel", "pool_link", "refusal"];

fn unset_l2_env() -> Vec<(&'static str, Option<&'static str>)> {
    L2_ENV_VARS.iter().map(|name| (*name, None)).collect()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

fn assert_no_l2_headers(headers: &HeaderMap, context: &str) {
    for name in headers.keys() {
        let name = name.as_str();
        assert!(
            !name.starts_with("x-stargate-") && !name.starts_with("x-l2-"),
            "{context}: unexpected L2 header {name}"
        );
    }
}

fn chat_body(model: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        "max_tokens": 64,
    })
}

/// The metric family names in a Prometheus text exposition.
fn metric_names(exposition: &str) -> BTreeSet<String> {
    exposition
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(|line| line.split(['{', ' ']).next())
        .map(str::to_owned)
        .collect()
}

/// What a direct client observes, compared across builds through the golden file.
#[derive(Default)]
struct Observed {
    /// Response header names per request, in request order.
    headers: BTreeMap<String, BTreeSet<String>>,
    metric_names: BTreeSet<String>,
    routes: BTreeSet<String>,
}

impl Observed {
    fn record(&mut self, case: &str, headers: &HeaderMap) {
        self.headers.insert(
            case.to_owned(),
            headers
                .keys()
                .map(|name| name.as_str().to_owned())
                .collect(),
        );
    }

    fn to_json(&self) -> Value {
        json!({
            "response_header_names": self.headers,
            "metric_names": self.metric_names,
            "routes": self.routes,
        })
    }
}

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/l2_inert_golden.json"
);

// D-TST-02 (SRD PRC-01), D-PXY-13 (SRD PXY-12): one golden file for both builds.
fn check_golden(observed: &Observed) {
    let observed = observed.to_json();
    if std::env::var_os("DYNAMO_UPDATE_L2_INERT_GOLDEN").is_some() {
        let mut text = serde_json::to_string_pretty(&observed).unwrap();
        text.push('\n');
        std::fs::write(GOLDEN, text).unwrap();
        return;
    }
    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(GOLDEN).expect("tests/data/l2_inert_golden.json is missing"),
    )
    .unwrap();
    let differences = golden_differences("", &observed, &expected);
    assert!(
        differences.is_empty(),
        "direct-client headers, metric names or routes differ from \
         tests/data/l2_inert_golden.json, which both builds (with and without `l2`) must match; \
         regenerate it with DYNAMO_UPDATE_L2_INERT_GOLDEN=1 only after checking the difference \
         is not an L2 leak:\n{}",
        differences.join("\n")
    );
}

/// The paths where `observed` and `expected` differ, with the names only one of them has.
fn golden_differences(path: &str, observed: &Value, expected: &Value) -> Vec<String> {
    match (observed, expected) {
        (Value::Object(observed), Value::Object(expected)) => {
            let keys: BTreeSet<&String> = observed.keys().chain(expected.keys()).collect();
            keys.into_iter()
                .flat_map(|key| {
                    golden_differences(
                        &format!("{path}/{key}"),
                        observed.get(key).unwrap_or(&Value::Null),
                        expected.get(key).unwrap_or(&Value::Null),
                    )
                })
                .collect()
        }
        (Value::Array(observed), Value::Array(expected)) => {
            let extra: Vec<_> = observed.iter().filter(|v| !expected.contains(v)).collect();
            let missing: Vec<_> = expected.iter().filter(|v| !observed.contains(v)).collect();
            if extra.is_empty() && missing.is_empty() {
                Vec::new()
            } else {
                vec![format!("{path}: extra {extra:?}, missing {missing:?}")]
            }
        }
        (observed, expected) if observed == expected => Vec::new(),
        (observed, expected) => vec![format!("{path}: {observed} != {expected}")],
    }
}

// D-PXY-13 (SRD PXY-12, PRC-03), D-TST-02 (SRD PRC-01): direct HTTP clients see today's
// frontend, in both builds.
#[tokio::test]
#[serial]
async fn direct_http_behaviour_is_unchanged() {
    temp_env::async_with_vars(unset_l2_env(), async {
        // The process-wide metric families (frontend perf, request plane, tokio, transport) are
        // registered once per process, into the first service built. Build a throwaway service
        // first so the measured one never holds them, whichever test ran before: the golden file
        // then lists the per-service families only, the same in every test order.
        drop(
            dynamo_llm::http::service::service_v2::HttpService::builder()
                .build()
                .unwrap(),
        );
        let frontend = frontend();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let cancel = CancellationToken::new();
        let server = frontend
            .service
            .spawn_with_listener(cancel.clone(), listener)
            .await;
        let client = client();
        let chat_url = format!("{base}/v1/chat/completions");
        let mut observed = Observed::default();

        // Streaming chat: today's status, content type and body.
        let response = client
            .post(&chat_url)
            .header("x-request-id", "direct-1")
            .json(&chat_body(ECHO_MODEL, true))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        assert_no_l2_headers(response.headers(), "streaming chat");
        observed.record("streaming chat", response.headers());
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["x-request-id"], "direct-1");
        let text = response.text().await.unwrap();
        assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");

        // Unary chat.
        let response = client
            .post(&chat_url)
            .json(&chat_body(ECHO_MODEL, false))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        assert_no_l2_headers(response.headers(), "unary chat");
        observed.record("unary chat", response.headers());
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "hello");

        // D-PXY-13: 529, 429, 503 and 404 stay as they are for direct clients, with no refusal
        // headers.
        for (model, status) in [
            (OVERLOADED_MODEL, 529),
            (DEADLINE_MODEL, 429),
            (UNAVAILABLE_MODEL, 503),
            (NOT_FOUND_MODEL, 404),
            ("no-such-model", 404),
        ] {
            for stream in [true, false] {
                let response = client
                    .post(&chat_url)
                    .json(&chat_body(model, stream))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status().as_u16(), status, "{model}");
                assert_no_l2_headers(response.headers(), model);
                observed.record(&format!("{model} stream={stream}"), response.headers());
                let body: Value = response.json().await.unwrap();
                assert_eq!(body["code"], status, "{model}");
            }
        }

        // D-PXY-13: a direct client's headers reach the routes as sent: nothing is stripped,
        // mapped or derived, and response headers are not filtered.
        let response = client
            .post(format!("{base}/l2-test/headers"))
            .header("x-stargate-conversation-key", "ck1:0123456789abcdef")
            .header("x-priority", "100")
            .header("x-dynamo-request-priority", "9999")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        assert_eq!(response.headers()["x-stargate-retryable"], "true");
        observed.record("extension route", response.headers());
        let seen: BTreeMap<String, String> = response.json().await.unwrap();
        assert_eq!(seen["x-stargate-conversation-key"], "ck1:0123456789abcdef");
        assert_eq!(seen["x-priority"], "100");
        assert_eq!(seen["x-dynamo-request-priority"], "9999");
        assert!(!seen.contains_key("x-dynamo-request-strict-priority"));
        assert!(!seen.contains_key("x-dynamo-session-id"));

        // `x-dynamo-request-priority` from a direct client still sets the engine priority, and
        // no session is derived from an `x-stargate-*` header.
        frontend.echo.seen.lock().unwrap().clear();
        let response = client
            .post(&chat_url)
            .header("x-dynamo-request-priority", "42")
            .header("x-stargate-conversation-key", "ck1:0123456789abcdef")
            .json(&chat_body(ECHO_MODEL, true))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        let _ = response.text().await.unwrap();
        assert_eq!(
            frontend.echo.seen.lock().unwrap().pop(),
            Some(Seen {
                session: None,
                priority: Some(42),
            })
        );

        // Metric names: nothing L2.
        let exposition = client
            .get(format!("{base}/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let names = metric_names(&exposition);
        assert!(!names.is_empty());
        for name in &names {
            for token in L2_METRIC_TOKENS {
                assert!(
                    !name.split('_').any(|part| part == token) && !name.contains("pool_link"),
                    "unexpected L2 metric {name}"
                );
            }
        }

        observed.metric_names = names
            .iter()
            .filter(|name| !name.starts_with("process_"))
            .cloned()
            .collect();

        // Routes: none added.
        observed.routes = frontend
            .service
            .route_docs()
            .iter()
            .map(ToString::to_string)
            .collect();
        for doc in frontend.service.route_docs() {
            let path = doc.path();
            assert!(
                !path.contains("l2") || path.starts_with("/l2-test/"),
                "unexpected route {doc}"
            );
            assert!(!path.contains("stargate"), "unexpected route {doc}");
        }

        check_golden(&observed);

        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(5), server).await;
    })
    .await;
}

/// Open file descriptors of this process (sockets included), or `None` where `/dev/fd` is not
/// listable.
#[cfg(feature = "l2")]
fn open_fds() -> Option<usize> {
    std::fs::read_dir("/dev/fd").ok().map(Iterator::count)
}

// D-PXY-13 (SRD PXY-12, PRC-03): with the feature compiled in but no settings, the entrypoint's
// L2 start opens no connection, starts no task, binds no listener and takes no graceful-task
// guard. A current-thread runtime and no `.await` between the measurements make the task count
// exact.
#[cfg(feature = "l2")]
#[tokio::test(flavor = "current_thread")]
#[serial]
async fn unconfigured_l2_starts_nothing() {
    use dynamo_llm::l2::L2Settings;

    temp_env::async_with_vars(unset_l2_env(), async {
        let _frontend = frontend();
        let settings = L2Settings::from_env();
        assert_eq!(settings, L2Settings::default());
        assert!(!settings.is_requested());

        let metrics = tokio::runtime::Handle::current().metrics();
        let tasks_before = metrics.num_alive_tasks();
        let fds_before = open_fds();
        // Ready on its first poll when L2 is not requested: nothing else runs in between.
        let resolved = settings.resolve_off_runtime().await.unwrap();
        let tasks_after = metrics.num_alive_tasks();
        let fds_after = open_fds();

        assert!(resolved.is_none());
        assert_eq!(tasks_after, tasks_before, "an L2 task was started");
        assert_eq!(fds_after, fds_before, "a socket or file was opened");
    })
    .await;
}

// D-PXY-13 (SRD PXY-12, PRC-03): the auxiliary settings alone (a token mount or trust flags in a
// shared chart) do not turn L2 on.
#[cfg(feature = "l2")]
#[tokio::test(flavor = "current_thread")]
#[serial]
async fn auxiliary_l2_settings_alone_start_nothing() {
    use dynamo_llm::l2::L2Settings;

    let mut vars = unset_l2_env();
    vars.retain(|(name, _)| !matches!(*name, "DYN_L2_TOKEN_FILE" | "DYN_L2_TLS_INSECURE"));
    vars.push(("DYN_L2_TOKEN_FILE", Some("/var/run/secrets/stargate/token")));
    vars.push(("DYN_L2_TLS_INSECURE", Some("1")));
    temp_env::async_with_vars(vars, async {
        let settings = L2Settings::from_env();
        assert!(!settings.is_requested());
        let tasks_before = tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks();
        let resolved = settings.resolve_off_runtime().await.unwrap();
        assert!(resolved.is_none());
        assert_eq!(
            tokio::runtime::Handle::current()
                .metrics()
                .num_alive_tasks(),
            tasks_before
        );
    })
    .await;
}

// Negative control for the two tests above: a configured tunnel is visible to the same
// measurement (one more task), so an unconfigured start that spawned one would fail them.
#[cfg(feature = "l2")]
#[tokio::test(flavor = "current_thread")]
#[serial]
async fn configured_l2_is_visible_to_the_measurement() {
    use dynamo_llm::l2::{L2StartOptions, start_tunnel};
    use dynamo_pool_link::client::{ReplicaTarget, TlsTrust, TunnelClientConfig};
    use dynamo_pool_link::control::PoolDeclaration;
    use dynamo_pool_link::names::BackendKind;

    let frontend = frontend();
    let tasks_before = tokio::runtime::Handle::current()
        .metrics()
        .num_alive_tasks();
    let tunnel = start_tunnel(
        &frontend.service,
        // Nothing listens there; the tunnel keeps retrying until stopped.
        ReplicaTarget::from_dial_addr("127.0.0.1:9"),
        TunnelClientConfig::new("pod-1", TlsTrust::InsecureSkipVerify),
        PoolDeclaration::new(BackendKind::Dynamo, ["echo-model"]),
        None,
        L2StartOptions::new(CancellationToken::new()),
    )
    .unwrap();
    assert_eq!(
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks(),
        tasks_before + 1
    );
    tunnel.stop().await;
}

// The same negative control with a discovery seed: one task, which follows the seed and runs the
// tunnel set.
#[cfg(feature = "l2")]
#[tokio::test(flavor = "current_thread")]
#[serial]
async fn configured_discovery_is_visible_to_the_measurement() {
    use dynamo_llm::l2::{L2StartOptions, start_discovery};
    use dynamo_pool_link::client::{TlsTrust, TunnelClientConfig};
    use dynamo_pool_link::control::PoolDeclaration;
    use dynamo_pool_link::discovery::DiscoveryConfig;
    use dynamo_pool_link::names::BackendKind;

    let frontend = frontend();
    let tasks_before = tokio::runtime::Handle::current()
        .metrics()
        .num_alive_tasks();
    let tunnel = start_discovery(
        &frontend.service,
        // Nothing listens there; the follower keeps retrying until stopped.
        DiscoveryConfig::new("http://127.0.0.1:9"),
        TunnelClientConfig::new("pod-1", TlsTrust::InsecureSkipVerify),
        PoolDeclaration::new(BackendKind::Dynamo, ["echo-model"]),
        None,
        L2StartOptions::new(CancellationToken::new()),
    )
    .unwrap();
    assert_eq!(
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks(),
        tasks_before + 1
    );
    tunnel.stop().await;
}

// The variables this file unsets are every variable the `l2` build reads.
#[cfg(feature = "l2")]
#[test]
fn every_l2_variable_is_unset_here() {
    assert_eq!(L2_ENV_VARS, dynamo_llm::l2::config::L2_ENV_VARS);
}
