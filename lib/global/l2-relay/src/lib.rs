// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # The Dynamo pool relay of L2
//!
//! One Deployment per DynamoGraphDeployment with `spec.l2` (at least two replicas,
//! active-active, no leader election), rendered by the Dynamo operator (SDD 5, D-DEP-10). Each
//! replica announces the pool to every Stargate replica, holds its lease, reads every frontend
//! replica's accounting feed, gathers the pool-wide state once, and publishes the pool keyed by
//! frontend replica (SDD 3.6, D-PRL-09; Appendix G). The frontends (the pool proxies) keep
//! admission, accounting, drain handling and the serving tunnel; since tunnel protocol 4 they
//! open no control stream (`dynamo_llm::l2`).
//!
//! | Module | SDD items | Purpose |
//! |---|---|---|
//! | [`config`] | 3.6 D-PRL-09; 5 D-DEP-10; 3.7 D-DSC-02; 4.7 D-SEC-02, D-SEC-03 | Flags and environment, checked: one Stargate target, explicit trust, the graph's namespaces (never the global one), pod-mode Kubernetes discovery |
//! | [`run`] | 3.6 D-PRL-09, D-PRL-01, D-PRL-02, D-PRL-03; 3.5 D-PXY-15; 3.7 D-DSC-03, D-DSC-04 | pool-link's relay core assembled: control streams, the feed, the declaration's lifecycle (withdraw, rejoin), readiness |
//! | [`roster`] | 3.5 D-PXY-15 | The proxy roster from the frontend Service's EndpointSlices (`targetRef.uid`, pod IP and feed port) |
//! | [`state`] | 3.6 D-PRL-09 | The pool-wide state: readiness (unknown absent, not ready inactive, ready active, LoRA per adapter), engine KV and concurrency complete or absent, per role for disaggregated graphs, declared names matched to served names or aliases |
//! | [`metrics`] | 5 D-DEP-12; 3.7 D-DSC-05 | The shared `l2_relay_*` series |
//! | [`http`] | 3.6 D-PRL-09; 5 D-DEP-10 | `/metrics`, `/health` (readiness), `/live` |
//!
//! SRD requirements: PRL-01, PRL-02, PRL-03, PRL-04, PRL-07, PRL-10, PSA-08, PSA-10, PXY-07,
//! DSC-02, DSC-05, DSC-07, MDL-01, MDL-02, MDL-16, OBS-11.
//!
//! ## What it reuses, and what it does not run
//!
//! - pool-link (`dynamo-pool-link`, module `relay`): announcement, lease, control streams, the
//!   feed client, combining and delta publication; the relay binary only supplies the proxy
//!   roster ([`roster::EndpointSliceRoster`]) and the pool-wide state ([`state::DynamoPoolState`]).
//! - `dynamo-pool-relay`, as a library (`serving_state`): main's readiness evaluator over the
//!   discovery cards and instance watches of the graph's namespaces, and the `kv_metrics` and
//!   `scheduler_load` collectors. Main's `PoolRelay` host, CKF actor and gRPC listener do not run
//!   (D-PRL-09): there a pool exists only while a worker advertises a KV event source.
//!
//! ## Deployment: what the Dynamo operator renders (D-DEP-10)
//!
//! Deployment `<dgd>-l2-relay`, 2 replicas, RollingUpdate (maxUnavailable 0, maxSurge 1), command
//! `dynamo-l2-relay`, with its own ServiceAccount `<dgd>-l2-relay` whose Stargate token has only
//! the `publish` right: the issuer registry's entry for it names the pool it publishes for,
//! `publishes_for: <dgd>-l2` (the frontends' service account, same cluster and namespace).
//!
//! | Variable (flag) | Value | Notes |
//! |---|---|---|
//! | `L2_RELAY_DECLARATION` (`--declaration`) | `/etc/dynamo/l2/pool.json` | The ConfigMap `<dgd>-l2` the frontends mount, mounted without `subPath` (D-DEP-11) |
//! | `L2_RELAY_SEED` (`--seed`) | the operator's `l2` seed URL | As the frontends' `DYN_L2_DISCOVERY_SEED`; read with the Stargate token |
//! | `L2_RELAY_STARGATE_CA` (`--stargate-ca`) | the L2 CA bundle file | As the frontends' `DYN_L2_TLS_CA_PATH`; also verifies an https seed |
//! | `L2_RELAY_STARGATE_TOKEN` (`--stargate-token`) | projected token file, audience `stargate` | Re-read on every handshake and token refresh |
//! | `L2_RELAY_FEED_TOKEN` (`--feed-token`) | projected token file, audience `l2-feed` | Presented to the frontends' feed ports |
//! | `L2_RELAY_FEED_CA` (`--feed-ca`) | the CA bundle that signs the frontends' feed certificates | |
//! | `L2_RELAY_PROXY_SERVICE` (`--proxy-service`) | the frontend Service's name | Its EndpointSlices are the roster |
//! | `L2_RELAY_PROXY_NAMESPACE` (`--proxy-namespace`) | optional | Default `POD_NAMESPACE` |
//! | `L2_RELAY_PROXY_SERVER_NAME` (`--proxy-server-name`) | optional | Default `<service>.<namespace>.svc`: the name on the feed certificate |
//! | `L2_RELAY_FEED_PORT` (`--feed-port`) | the frontends' feed port (4434 suggested) | Their `DYN_L2_FEED_LISTEN` |
//! | `L2_RELAY_DYNAMO_NAMESPACES` (`--dynamo-namespace`) | the DGD's component namespaces, comma-separated | As main's Pool Relay operator computes its sources; a DGD with `globalDynamoNamespace` is refused (render nothing, and the relay refuses `dynamo`) |
//! | `L2_RELAY_REPLICA_ID` (`--replica-id`) | optional | Default `POD_UID` |
//! | `L2_RELAY_HTTP_PORT` (`--http-port`) | 8080 (default) | `/metrics`, `/health`, `/live` |
//! | `L2_RELAY_FULL_REFRESH_SECS`, `L2_RELAY_SOURCE_FRESHNESS_SECS`, `L2_RELAY_DECLARATION_POLL_MS` | optional | 30 s, 5 s, 5000 ms |
//! | `L2_RELAY_STARGATE_INSECURE`, `L2_RELAY_FEED_INSECURE`, `L2_RELAY_STARGATE` (with `L2_RELAY_STARGATE_SERVER_NAME`) | development only | Skip verification; one Stargate replica without the list |
//! | `DYN_DISCOVERY_BACKEND=kubernetes`, `DYN_KUBE_DISCOVERY_MODE=pod` | required | Checked at start: other discovery is refused |
//! | `DYN_NAMESPACE` | the DGD's base Dynamo namespace | As main's Pool Relay renders it |
//! | `POD_NAME`, `POD_NAMESPACE`, `POD_UID` | downward API (`metadata.name`, `metadata.namespace`, `metadata.uid`) | The runtime's Kubernetes discovery and the replica ID |
//! | the graph's event-plane settings (`DYN_EVENT_PLANE` and friends) | as the graph's workers | `kv_metrics` and `scheduler_load` are read on the event plane |
//!
//! Ports and probes: TCP 8080 only (the relay listens on nothing else; its tunnels and feed
//! connections are outbound QUIC). Readiness probe `GET /health` (200 once the relay has a
//! declaration and is a member of at least one Stargate replica; sticky), liveness `GET /live`,
//! metrics `GET /metrics` (`l2_relay_*`, which the operator reads for `L2Routable` and
//! `L2Coverage`, D-DEP-12).
//!
//! Mounts: the declaration ConfigMap, the L2 CA bundle, the feed CA bundle, and two projected
//! service-account tokens (audiences `stargate` and `l2-feed`).
//!
//! RBAC (Role in the DGD's namespace, bound to `<dgd>-l2-relay`): `get`, `list`, `watch` on
//! `endpointslices.discovery.k8s.io` (the roster and the runtime's discovery), and `get`, `list`,
//! `watch`, `create`, `patch`, `delete` on `dynamoworkermetadatas.nvidia.com` (the runtime's
//! Kubernetes discovery, as main's Pool Relay Role grants).
//!
//! ## The frontends' side (the operator renders it too, D-DEP-10, D-PXY-15)
//!
//! `DYN_L2_FEED_LISTEN=4434`, `DYN_L2_FEED_CERT_PATH` and `DYN_L2_FEED_KEY_PATH` (a certificate
//! for `<frontend service>.<namespace>.svc` from the feed CA, mounted from a Secret),
//! `DYN_L2_FEED_RELAY_ACCOUNT=<namespace>/<dgd>-l2-relay`; container port 4434/UDP; a
//! ClusterRoleBinding of the frontends' service account to `system:auth-delegator` (TokenReview);
//! a NetworkPolicy admitting UDP 4434 to the frontend pods from the relay pods only. The
//! frontends' token keeps the `serve` right only.
//!
//! ## Design notes
//!
//! - Design note (D-PRL-09): the graph's Dynamo namespaces are a relay setting, not a
//!   declaration field (see [`config`]).
//! - Design note (D-PRL-09, D-PRL-04): router load from `scheduler_load` fills the engine's KV
//!   in use when the workers' report is missing, since pool-link's `EngineState` has no separate
//!   field for it (see [`state`]).

pub mod config;
pub mod http;
pub mod metrics;
pub mod roster;
pub mod run;
pub mod state;

use std::sync::Arc;

use dynamo_pool_link::client::TunnelClientConfig;
use dynamo_pool_link::feed::FeedClientConfig;
use dynamo_pool_relay::serving_state::{ServingStateConfig, ServingStateWatch};
use dynamo_runtime::{DistributedRuntime, Runtime};
use tokio::sync::watch;

use crate::config::RelayConfig;
use crate::http::HttpState;
use crate::metrics::RelayMetrics;
use crate::roster::EndpointSliceRoster;
use crate::run::{RelayStartOptions, is_ready};
use crate::state::{DEFAULT_REFRESH, DynamoPoolState};

/// The component name the relay's runtime uses for its event-plane subscriptions.
pub const RELAY_COMPONENT: &str = "l2-relay";

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07, PSA-10): the relay process, assembled.
/// Runs the relay process on `runtime` with `config` until the runtime's shutdown (SIGTERM):
/// the Dynamo runtime with its Kubernetes discovery, the serving-state watch of the graph's
/// namespaces, the pool-wide state source, the EndpointSlice roster, the relay core, and the HTTP
/// port. On shutdown the relay's streams finish and nothing is withdrawn (D-PRL-02).
pub async fn run_process(runtime: Runtime, config: RelayConfig) -> anyhow::Result<()> {
    let drt = DistributedRuntime::from_settings(runtime).await?;
    let component = drt
        .namespace(config.dynamo_namespaces[0].clone())?
        .component(RELAY_COMPONENT)?;
    // D-PRL-09 (SRD PRL-01, PRL-03): only the graph's namespaces are watched.
    let serving = ServingStateWatch::start(
        component,
        ServingStateConfig {
            namespaces: config.dynamo_namespaces.clone(),
        },
    )
    .await?;
    let (declared_tx, declared_rx) = watch::channel(Vec::new());
    let source = DynamoPoolState::start(serving.subscribe(), declared_rx, DEFAULT_REFRESH);
    let kube = kube::Client::try_default().await?;
    let roster = EndpointSliceRoster::start(
        kube,
        &config.proxy_namespace,
        &config.proxy_service,
        config.feed_port,
        config.proxy_server_name.clone(),
    );

    let mut client = TunnelClientConfig::new(config.replica_id.clone(), config.stargate_trust);
    client.token = config.stargate_token;
    let mut feed = FeedClientConfig::new(
        config.replica_id.clone(),
        config.feed_token,
        config.feed_trust,
    );
    feed.allow_insecure_trust = config.feed_insecure;
    let options = RelayStartOptions {
        timing: config.timing,
        declaration_poll: config.declaration_poll,
        ..RelayStartOptions::new(config.declaration, client, config.target, feed)
    };
    let shutdown = drt.child_token();
    tracing::info!(
        replica_id = %config.replica_id,
        namespaces = ?config.dynamo_namespaces,
        proxy_service = %config.proxy_service,
        "starting the Dynamo L2 pool relay"
    );
    let handle = run::start(options, source, roster, declared_tx, shutdown.clone())?;

    let registry = prometheus::Registry::new();
    let relay = handle.relay().clone();
    let ready = Arc::new(move || is_ready(&relay));
    let metrics_ready = ready.clone();
    RelayMetrics::new(handle.relay().clone(), handle.links().clone(), move || {
        metrics_ready()
    })?
    .register(&registry)?;
    let http_shutdown = tokio_util::sync::CancellationToken::new();
    let addr = config.http_addr.parse()?;
    let http = tokio::spawn(http::serve(
        addr,
        HttpState {
            registry,
            ready: ready.clone(),
        },
        http_shutdown.clone(),
    ));

    handle.wait().await;
    http_shutdown.cancel();
    if let Ok(Err(error)) = http.await {
        tracing::warn!(%error, "L2 relay HTTP port failed");
    }
    serving.shutdown().await;
    drt.shutdown();
    Ok(())
}
