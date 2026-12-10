// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Starting and stopping the frontend's L2 tunnels and its accounting feed (SDD 3.5, D-PXY-01,
//! D-PXY-05, D-PXY-06, D-PXY-13, D-PXY-15; SDD 3.6, D-PRL-05, D-PRL-09; SDD 3.7, D-DSC-02,
//! D-DSC-03). SRD PXY-01, PXY-07, PXY-08, PXY-09, PXY-12, PRC-03, PRL-07, PRL-10, DSC-02, RES-07.
//!
//! The HTTP entrypoint (`entrypoint::input::http`) resolves the settings first
//! ([`super::config::L2Settings::resolve_off_runtime`], before it builds anything, so a bad
//! configuration fails startup at once), then, only when L2 is configured, binds the HTTP
//! listener and calls [`start`]. With a discovery seed ([`start_discovery`]) pool-link's
//! `discovery::Discovery` follows the environment's replica list and its `TunnelSet` keeps one
//! tunnel per listed Stargate replica; with a single seed ([`start_tunnel`]) one `ReplicaTunnel`
//! dials that replica. Either way every tunnel serves requests with [`FrontendTunnelHandler`],
//! and the accounting feed (pool-link's `feed::FeedServer`) serves the pool relay, all in one
//! task tied to the frontend's shutdown.
//!
//! Since the separate relay (SDD 0.68, D-PRL-09, decided 2026-12-09) the frontend runs no relay
//! role: it opens no control stream (tunnel protocol version 4), announces nothing, publishes
//! nothing to Stargate and never withdraws the pool. The pool relay (its own Deployment, the
//! `dynamo-l2-relay` binary in `lib/global/l2-relay`) does all of that, reading this replica's
//! accounting from its feed port.
//!
//! Implements:
//! - SDD 3.5, D-PXY-01 (SRD PXY-01, RES-07): the tunnel client, dial and reconnect are pool-link's
//!   (`TunnelClient`, `ReplicaTunnel::run`); this module gives them the frontend's handler, the
//!   pool token provider (D-SEC-03) and the trust (D-SEC-02). The tunnels carry requests only.
//! - SDD 3.7, D-DSC-02, D-DSC-03 (SRD DSC-02, PRL-05, RES-07): with a discovery seed, the follower
//!   and the tunnel set are pool-link's (`Discovery::run`, `TunnelSet::run`), and the seed is read
//!   with the tunnels' token. A listed replica is dialed at once; a removed or draining one has
//!   its tunnel drained; a seed outage keeps the list and every tunnel (D-DSC-04).
//! - SDD 3.5, D-PXY-15 (SRD PXY-07, PRL-07, PRL-10) and SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09):
//!   the feed port ([`L2StartOptions::feed`]) reports [`FrontendLoadSource`]'s shares under the
//!   tunnel client's replica ID and incarnation, so the relay's per-proxy entry joins with this
//!   replica's tunnels at Stargate. Every [`L2StartOptions::load_tick`] (100 ms) the task
//!   refreshes the source once (`FrontendLoadSource::refresh`) and tells the feed the load changed
//!   (`FeedServer::load_changed`) only when the shares did; a model update
//!   ([`L2StartOptions::model_updates`]) or a declaration change refreshes and tells it at once.
//!   The feed coalesces changes to 50 ms and reports at least every second; every relay
//!   connection reads the refreshed shares, so one snapshot serves every relay replica. The feed
//!   port is bound at start, so a port in use fails startup, and it serves until the tunnels have
//!   drained.
//! - SDD 3.6, D-PRL-01 (SRD PRL-01) and D-PRL-02 (SRD PRL-02, DSC-07): the declaration file is
//!   read every [`L2StartOptions::declaration_poll`] (5 s), on the blocking pool and outside the
//!   task's loop, so a read that hangs (a stuck network mount) never delays the shutdown. A
//!   changed, valid file replaces the declared models of the handler and the load source; an
//!   invalid one is logged and the last good declaration kept. A file missing on two polls in a
//!   row is a deleted declaration: the pool relay withdraws the pool, and the frontend drains and
//!   closes its tunnels and keeps serving direct HTTP clients (and is ready for them, see
//!   D-PXY-05 below). The file is still read afterwards: when a valid declaration appears again
//!   the tunnels are dialed again (with discovery, after waiting up to [`REJOIN_LIST_WAIT`] for
//!   the seed's fresh replica list). A declaration file that does not exist at start (the
//!   settings resolve without a declaration) is handled the same way: nothing is dialed until it
//!   appears. A declaration mounted from a ConfigMap is deleted by removing its key from the
//!   ConfigMap: the kubelet then removes the file.
//! - SDD 3.5, D-PXY-05 (SRD PXY-08, MDL-02): the tunnel is not dialed until the model watcher's
//!   first discovery sync has settled ([`L2StartOptions::initial_sync`]), bounded by
//!   [`DEFAULT_INITIAL_SYNC_HOLD`]. Without a control stream the frontend no longer sees
//!   membership (D-PRL-09), so the frontend's `/health` (Kubernetes readiness) reports not ready
//!   (`waiting_for: l2_tunnel`) only until one of its tunnels is first connected (Stargate
//!   accepted its handshake), so a rollout waits for a new replica to reach Stargate. The gate is
//!   sticky: once passed, readiness follows the frontend's own state only, so a Stargate or
//!   discovery outage never makes the pool NotReady (D-DSC-04). A deleted declaration, or a start
//!   without a declaration file, opens it too, so the frontend is ready for direct clients.
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): on the frontend's shutdown (SIGTERM cancels the
//!   runtime's endpoint token, the same token the HTTP listener drains on), and on
//!   [`L2Tunnel::stop`], pool-link's proxy sequence runs while the tunnels still serve: the feed
//!   reports every model draining (`FeedServer::set_draining`), the task waits until every relay
//!   connection has written that report (`FeedServer::await_reported`, at most
//!   [`DRAINING_REPORT_TIMEOUT`], 2 s) and then, when a relay is connected, for the relays to
//!   publish it to Stargate (`feed::RELAY_PUBLISH_GRACE`, 1 s); only then do the tunnels drain
//!   (with discovery, the tunnel set drains every tunnel and the follower stops): new streams get
//!   pool-link's `draining` refusal, in-flight requests finish within the HTTP drain budget
//!   (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), and the connections close. The task holds a
//!   runtime graceful-task guard until then. In-flight tunnel requests also hold the HTTP
//!   listener's drain, through its inflight tracking.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): nothing is opened, spawned, bound or registered
//!   unless L2 is configured.
//!
//! Design note (D-PXY-06, D-PXY-15): the waits before the drain are bounded and only spare
//! Stargate retries: a draining tunnel refuses every new stream with the retryable `draining`
//! refusal anyway, and admission at the proxy stays final. Without a relay connection there is
//! nobody to publish the report, so the grace is skipped. The feed keeps serving while the
//! tunnels drain.
//!
//! Design note (D-PRL-02): the frontend no longer compares declaration generations. A rejoin is
//! the relay's to fence (Stargate refuses a withdrawn generation's announcement); a proxy tunnel
//! carries no announcement, so redialing whenever a valid declaration is present is safe.
//!
//! Design note (D-DSC-03): the initial-sync hold applies to the follower too: the seed is not
//! read, and no listed replica dialed, before the first discovery sync settled.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use dynamo_pool_link::client::{ReplicaStatus, ReplicaTarget, TunnelClient, TunnelClientConfig};
use dynamo_pool_link::control::{
    DeclarationFileError, PoolDeclaration, ReadDeclaration, read_declaration,
};
use dynamo_pool_link::discovery::{
    Discovery, DiscoveryConfig, DiscoveryStatus, ReplicaKey, TunnelSet, TunnelState,
};
use dynamo_pool_link::feed::{FeedServer, FeedServerConfig, FeedTokenValidator};
use dynamo_pool_link::names::BackendKind;
use dynamo_runtime::utils::GracefulTaskGuard;
use tokio::sync::{Notify, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::config::{L2Config, L2Target};
use super::feed::TokenReviewValidator;
use super::load::FrontendLoadSource;
use super::metrics::L2Metrics;
use crate::http::service::l2_tunnel::{DeclaredModels, FrontendTunnelHandler};
use crate::http::service::service_v2::HttpService;

/// Longest the tunnel waits for the first discovery sync before it dials anyway (60 s).
pub const DEFAULT_INITIAL_SYNC_HOLD: Duration = Duration::from_secs(60);
/// How often the declaration file is read for changes (5 s).
pub const DEFAULT_DECLARATION_POLL: Duration = Duration::from_secs(5);
/// How often the feed is told the load may have changed, at most (100 ms).
pub const DEFAULT_LOAD_TICK: Duration = Duration::from_millis(100);
/// Longest the shutdown waits for every relay connection to write the draining report (2 s).
pub const DRAINING_REPORT_TIMEOUT: Duration = Duration::from_secs(2);
/// Consecutive polls that must find the declaration file missing before it counts as deleted.
pub const DELETION_POLLS: u32 = 2;
/// Longest a redial waits for the discovery seed's fresh replica list before it dials the list
/// kept from before the deletion (5 s, the follower's bound on opening a stream).
pub const REJOIN_LIST_WAIT: Duration = Duration::from_secs(5);
/// Name of the `/health` readiness condition the L2 start adds: unmet until one of this
/// replica's tunnels is first connected (see [`L2Tunnel::has_connected`]).
pub const TUNNEL_CONDITION: &str = "l2_tunnel";

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed port and who may read it.
/// The accounting feed to start with the tunnels.
pub struct L2Feed {
    /// The feed port's configuration. Its `replica_id` and `incarnation` are replaced by the
    /// tunnel client's when the tunnels start, so the relay's per-proxy entry joins with this
    /// replica's tunnels at Stargate.
    pub config: FeedServerConfig,
    /// Who the relay's token belongs to: the Kubernetes TokenReview API in production
    /// ([`TokenReviewValidator`]), pool-link's `feed::StaticTokenValidator` in tests.
    pub validator: Arc<dyn FeedTokenValidator>,
}

impl std::fmt::Debug for L2Feed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Feed")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// What the frontend hands the L2 tunnel when starting it.
pub struct L2StartOptions {
    /// The frontend's shutdown signal: the runtime's endpoint token, cancelled on SIGTERM. The
    /// feed reports draining and the tunnels drain when it is cancelled.
    pub shutdown: CancellationToken,
    /// Labels the load frames of the load source (the runtime's connection ID).
    pub frontend_instance_id: u64,
    /// Bound on in-flight tunnel requests at shutdown; the HTTP drain budget by default.
    pub drain_timeout: Duration,
    /// Held by the tunnel task until the tunnel has drained, so the runtime's shutdown waits for
    /// it (`DistributedRuntime::register_graceful_task`).
    pub graceful: Option<GracefulTaskGuard>,
    /// The model watcher's first-sync signal (`ModelWatcher::initial_sync`); the tunnel dials
    /// once it is `true`. `None` dials at once (models registered in process before the start).
    pub initial_sync: Option<watch::Receiver<bool>>,
    /// Longest wait for `initial_sync`.
    pub initial_sync_hold: Duration,
    /// Notified by the model watcher on every model update; tells the feed at once.
    pub model_updates: Option<Arc<Notify>>,
    /// How often the feed is told the load may have changed.
    pub load_tick: Duration,
    /// How often the declaration file is read for changes.
    pub declaration_poll: Duration,
    /// This replica's prefill capacity in input tokens per second, published as
    /// `max_input_tps` (`--l2-input-tps-capacity`); `None` leaves it unknown. [`start`] takes it
    /// from the configuration.
    pub input_tps_capacity: Option<f64>,
    /// The accounting feed; `None` starts none (logged by the configuration). [`start`] builds
    /// it from the configuration's `--l2-feed-*` settings with a [`TokenReviewValidator`],
    /// unless one is given here.
    pub feed: Option<L2Feed>,
}

impl L2StartOptions {
    /// Options draining on `shutdown` within the HTTP drain budget
    /// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`, default 5 s), with instance ID 0, no
    /// graceful-task guard, no sync to wait for, no feed, and the `DEFAULT_*` timings of this
    /// module.
    pub fn new(shutdown: CancellationToken) -> Self {
        Self {
            shutdown,
            frontend_instance_id: 0,
            drain_timeout: dynamo_runtime::config::http_graceful_shutdown_timeout(),
            graceful: None,
            initial_sync: None,
            initial_sync_hold: DEFAULT_INITIAL_SYNC_HOLD,
            model_updates: None,
            load_tick: DEFAULT_LOAD_TICK,
            declaration_poll: DEFAULT_DECLARATION_POLL,
            input_tps_capacity: None,
            feed: None,
        }
    }
}

impl std::fmt::Debug for L2StartOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2StartOptions")
            .field("frontend_instance_id", &self.frontend_instance_id)
            .field("drain_timeout", &self.drain_timeout)
            .field("graceful", &self.graceful.is_some())
            .field("initial_sync", &self.initial_sync.is_some())
            .field("initial_sync_hold", &self.initial_sync_hold)
            .field("model_updates", &self.model_updates.is_some())
            .field("load_tick", &self.load_tick)
            .field("declaration_poll", &self.declaration_poll)
            .field("feed", &self.feed)
            .finish_non_exhaustive()
    }
}

// D-DSC-03 (SRD PRL-05), D-PXY-01 (SRD PXY-01): what the tunnels follow, observable.
/// The Stargate replicas the frontend's tunnels go to, for status and metrics. Cheap to clone;
/// clones share the state.
#[derive(Clone)]
pub enum L2Links {
    /// One replica (`--l2-seed`): its tunnel's status, under the key [`Self::tunnels`] reports
    /// it by (no region, the replica's TLS server name as ID).
    Replica {
        /// The key the tunnel is reported under.
        key: ReplicaKey,
        /// The tunnel's status.
        status: watch::Receiver<ReplicaStatus>,
    },
    /// The environment's replica list (`--l2-discovery-seed`) and one tunnel per listed replica.
    Discovery {
        /// The replica-list follower.
        discovery: Discovery,
        /// The tunnel set it drives.
        tunnels: TunnelSet<FrontendTunnelHandler>,
    },
}

impl std::fmt::Debug for L2Links {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Replica { key, status } => f
                .debug_struct("Replica")
                .field("key", key)
                .field("status", &*status.borrow())
                .finish(),
            Self::Discovery { discovery, tunnels } => f
                .debug_struct("Discovery")
                .field("discovery", discovery)
                .field("tunnels", tunnels)
                .finish(),
        }
    }
}

impl L2Links {
    /// What is done about each Stargate replica: with discovery, `TunnelSet::status`; with one
    /// replica, its tunnel's status as a running entry.
    pub fn tunnels(&self) -> BTreeMap<ReplicaKey, TunnelState> {
        match self {
            Self::Replica { key, status } => {
                BTreeMap::from([(key.clone(), TunnelState::Running(status.borrow().clone()))])
            }
            Self::Discovery { tunnels, .. } => tunnels.status(),
        }
    }

    /// The replica-list follower, with a discovery seed.
    pub fn discovery(&self) -> Option<&Discovery> {
        match self {
            Self::Replica { .. } => None,
            Self::Discovery { discovery, .. } => Some(discovery),
        }
    }

    // D-PXY-05 (SRD PXY-08): a tunnel Stargate accepted is how a proxy knows it is reachable.
    /// Whether any tunnel is connected now (Stargate accepted its handshake).
    pub fn any_connected(&self) -> bool {
        match self {
            Self::Replica { status, .. } => {
                matches!(*status.borrow(), ReplicaStatus::Connected(_))
            }
            Self::Discovery { tunnels, .. } => tunnels
                .status()
                .values()
                .any(|state| matches!(state, TunnelState::Running(ReplicaStatus::Connected(_)))),
        }
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07): the
// running tunnels and feed.
/// The running L2 tunnels and accounting feed. [`Self::stop`] shuts them down in order (draining
/// report on the feed, then the tunnels' drain) and waits; dropping it cancels the tunnels at
/// once (they still drain their in-flight requests on their own task).
pub struct L2Tunnel {
    links: L2Links,
    /// Asks the task for the orderly shutdown, as the frontend's shutdown does.
    stop_requested: CancellationToken,
    /// Cancels the tunnels at once; only the task (in order) and `Drop` cancel it.
    tunnel_shutdown: CancellationToken,
    ready: ReadinessGate,
    task: Option<JoinHandle<()>>,
    load: Arc<FrontendLoadSource>,
    declared: DeclaredModels,
    feed: Option<(FeedServer, SocketAddr)>,
    stop_bound: Duration,
}

impl std::fmt::Debug for L2Tunnel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Tunnel")
            .field("links", &self.links)
            .field("models", &self.declared.names())
            .field("feed", &self.feed_addr())
            .finish_non_exhaustive()
    }
}

impl L2Tunnel {
    /// With one replica (`--l2-seed`), its tunnel's status: idle (holding for the first sync),
    /// connecting, connected (with the Stargate session), retrying, stopped. `None` with
    /// discovery: see [`Self::links`].
    pub fn replica_status(&self) -> Option<watch::Receiver<ReplicaStatus>> {
        match &self.links {
            L2Links::Replica { status, .. } => Some(status.clone()),
            L2Links::Discovery { .. } => None,
        }
    }

    /// The replicas the tunnels go to: the follower and the tunnel set, or the one replica.
    pub fn links(&self) -> &L2Links {
        &self.links
    }

    /// The load source the feed reports (D-PRL-05).
    pub fn load_source(&self) -> Arc<FrontendLoadSource> {
        self.load.clone()
    }

    /// The model names the pool currently declares.
    pub fn declared_models(&self) -> Vec<String> {
        self.declared.names()
    }

    /// The feed port, when one runs: its counters, and its draining switch.
    pub fn feed(&self) -> Option<&FeedServer> {
        self.feed.as_ref().map(|(server, _)| server)
    }

    /// The address the feed port is bound to (useful with port 0).
    pub fn feed_addr(&self) -> Option<SocketAddr> {
        self.feed.as_ref().map(|(_, addr)| *addr)
    }

    /// Whether any tunnel is connected now. Not the readiness condition: see
    /// [`Self::has_connected`].
    pub fn is_connected(&self) -> bool {
        self.links.any_connected()
    }

    /// Whether the `/health` tunnel gate is open: a tunnel of this replica has been connected at
    /// some point, or the declaration is missing. Once open it stays open (D-PXY-05).
    pub fn has_connected(&self) -> bool {
        self.ready.is_open(&self.links)
    }

    /// Shuts the tunnels down in order, unless the frontend's shutdown already started it, and
    /// waits until the tunnel task ended: the feed reports draining and the relays publish it
    /// (bounded, 3 s), then in-flight requests finish or are cancelled at the drain deadline,
    /// then the feed closes. The wait is bounded by the drain timeout plus the report's bounds,
    /// the connect timeout and the close linger.
    pub async fn stop(mut self) {
        // D-PXY-06 (SRD PXY-09): the task drains the tunnels itself, after the report.
        self.stop_requested.cancel();
        let Some(task) = self.task.take() else {
            return;
        };
        if tokio::time::timeout(self.stop_bound, task).await.is_err() {
            tracing::warn!("L2 tunnel did not stop within its drain bound");
        }
    }
}

impl Drop for L2Tunnel {
    fn drop(&mut self) {
        self.tunnel_shutdown.cancel();
    }
}

// D-PXY-05 (SRD PXY-08, MDL-02): readiness waits for the first connected tunnel only.
/// The `/health` tunnel gate: closed until one of this replica's tunnels is first connected, then
/// open for good, so a Stargate or discovery outage never makes the pool NotReady. A deleted or
/// missing declaration opens it too. Cheap to clone; clones share the state.
#[derive(Clone, Debug, Default)]
struct ReadinessGate(Arc<AtomicBool>);

impl ReadinessGate {
    /// Opens the gate.
    fn open(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether the gate is open, opening it if a tunnel of `links` is connected now (a probe can
    /// see the connection before the task does).
    fn is_open(&self, links: &L2Links) -> bool {
        if self.0.load(Ordering::Acquire) {
            return true;
        }
        if links.any_connected() {
            self.open();
            return true;
        }
        false
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-DSC-02 (SRD DSC-02), D-PXY-15 (SRD PXY-07): the configured
// tunnels and feed, from the resolved settings.
/// Starts the tunnels `config` describes: pool-link's client defaults with this replica's
/// identity, token and trust, `options.drain_timeout` as the drain bound, the pool declaration
/// and its file for the declaration watch, and, with the `--l2-feed-*` settings, the accounting
/// feed with a [`TokenReviewValidator`]. With a discovery seed see [`start_discovery`], with a
/// single seed [`start_tunnel`].
pub fn start(
    service: &HttpService,
    config: L2Config,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    let client_config = config.client_config(options.drain_timeout);
    let feed = match (options.feed, config.feed) {
        (Some(feed), _) => Some(feed),
        (None, Some(feed)) => Some(L2Feed {
            config: FeedServerConfig::new(
                feed.listen_addr,
                feed.tls,
                feed.relay_account,
                client_config.replica_id.clone(),
                client_config.incarnation,
            ),
            validator: Arc::new(TokenReviewValidator::new()),
        }),
        (None, None) => None,
    };
    let options = L2StartOptions {
        input_tps_capacity: config.input_tps_capacity.or(options.input_tps_capacity),
        feed,
        ..options
    };
    let models: Option<Vec<&str>> = config.pool.as_ref().map(|pool| {
        pool.models
            .iter()
            .map(|model| model.name.as_str())
            .collect()
    });
    let feed_addr = options.feed.as_ref().map(|feed| feed.config.listen_addr);
    match config.target {
        L2Target::Discovery(discovery) => {
            tracing::info!(
                discovery_seed = %discovery.seed,
                replica_id = %config.replica_id,
                ?models,
                ?feed_addr,
                "starting the L2 tunnels to every listed Stargate replica"
            );
            start_discovery(
                service,
                discovery,
                client_config,
                config.pool,
                Some(config.pool_path),
                options,
            )
        }
        L2Target::Replica(target) => {
            tracing::info!(
                seed = %target.dial_addr,
                server_name = %target.server_name,
                replica_id = %config.replica_id,
                ?models,
                ?feed_addr,
                "starting the L2 tunnel"
            );
            start_tunnel(
                service,
                target,
                client_config,
                config.pool,
                Some(config.pool_path),
                options,
            )
        }
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-02 (SRD PXY-02): one replica tunnel serving the
// frontend's router.
/// Starts a tunnel to `target` with `client_config`, serving requests through `service`'s router
/// for the models `declaration` declares, and the feed in `options.feed`. With
/// `declaration_file`, the file is watched for changes and deletion. Without a `declaration`
/// (the file did not exist at start), nothing is dialed until a valid declaration appears in
/// `declaration_file`; the frontend is ready for direct clients meanwhile (D-PXY-05). Adds the
/// `/health` tunnel condition and registers the tunnel's and the feed's metrics. Binds the feed
/// port, spawns the feed and one task, which waits for `options.initial_sync` (bounded) before
/// it dials; must be called inside a Tokio runtime. Fails when the client configuration, the
/// target or the feed is invalid, when the feed port cannot be bound, or when there is neither a
/// `declaration` nor a `declaration_file`.
pub fn start_tunnel(
    service: &HttpService,
    target: ReplicaTarget,
    client_config: TunnelClientConfig,
    declaration: impl Into<Option<PoolDeclaration>>,
    declaration_file: Option<PathBuf>,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    start_links(
        service,
        Peers::Replica(target),
        client_config,
        declaration.into(),
        declaration_file,
        options,
    )
}

// D-DSC-03 (SRD PRL-05, RES-07): one tunnel per listed Stargate replica, all from one client, so
// they share the token provider.
/// Like [`start_tunnel`], but follows the environment's replica list from `discovery.seed` and
/// keeps one tunnel to every listed replica that is not draining (pool-link's `Discovery` and
/// `TunnelSet`). `discovery` is used as given: its token and trust should be the tunnels' (as
/// [`super::config::L2Settings::resolve`] sets them). Fails also when `discovery` is invalid.
pub fn start_discovery(
    service: &HttpService,
    discovery: DiscoveryConfig,
    client_config: TunnelClientConfig,
    declaration: impl Into<Option<PoolDeclaration>>,
    declaration_file: Option<PathBuf>,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    start_links(
        service,
        Peers::Discovery(discovery),
        client_config,
        declaration.into(),
        declaration_file,
        options,
    )
}

/// Where [`start_links`] sends the tunnels.
enum Peers {
    Replica(ReplicaTarget),
    Discovery(DiscoveryConfig),
}

/// What the tunnels' task runs.
/// Every run dials afresh, so the tunnels can be dialed again after a deletion.
enum Links {
    Replica {
        client: TunnelClient<FrontendTunnelHandler>,
        target: ReplicaTarget,
        /// The status [`L2Links::Replica`] shows, across runs.
        status: watch::Sender<ReplicaStatus>,
    },
    Discovery {
        discovery: Discovery,
        tunnels: TunnelSet<FrontendTunnelHandler>,
    },
}

impl Links {
    // D-DSC-04 (SRD DSC-09, RES-03): the follower and the tunnel set run side by side; a seed
    // outage changes no tunnel. On `shutdown` the set drains every tunnel.
    /// Runs until `shutdown` is cancelled and every tunnel has drained. Can run again afterwards.
    /// With `fresh_list` (a redial), the tunnel set waits up to [`REJOIN_LIST_WAIT`] for the
    /// seed's first answer, so it dials the current replica list rather than the one kept from the
    /// previous run; past the wait (a seed outage) it dials the kept list (D-DSC-04).
    async fn run(&self, shutdown: CancellationToken, fresh_list: bool) {
        match self {
            Self::Replica {
                client,
                target,
                status,
            } => {
                let (replica, mut current) = match client.replica(target.clone()) {
                    Ok(created) => created,
                    // Validated when the tunnel started; cannot fail now.
                    Err(error) => {
                        tracing::error!(%error, "cannot dial the L2 seed replica");
                        return;
                    }
                };
                let run = replica.run(shutdown);
                tokio::pin!(run);
                let mut forwarding = true;
                loop {
                    tokio::select! {
                        _ = &mut run => break,
                        changed = current.changed(), if forwarding => {
                            if changed.is_err() {
                                forwarding = false;
                                continue;
                            }
                            status.send_replace(current.borrow_and_update().clone());
                        }
                    }
                }
                // The final status (`Stopped`).
                status.send_replace(current.borrow().clone());
            }
            Self::Discovery { discovery, tunnels } => {
                let follow = discovery.run(shutdown.clone());
                tokio::pin!(follow);
                if fresh_list {
                    let mut status = discovery.status_watch();
                    let live =
                        status.wait_for(|status| matches!(status, DiscoveryStatus::Live { .. }));
                    tokio::select! {
                        () = &mut follow => return,
                        _ = live => {}
                        () = tokio::time::sleep(REJOIN_LIST_WAIT) => {}
                    }
                }
                tokio::join!(follow, tunnels.run(shutdown));
            }
        }
    }
}

fn start_links(
    service: &HttpService,
    peers: Peers,
    client_config: TunnelClientConfig,
    declaration: Option<PoolDeclaration>,
    declaration_file: Option<PathBuf>,
    mut options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    // D-PRL-02 (SRD PRL-02, DSC-07): a frontend without a declaration dials only once its file
    // has one.
    if declaration.is_none() && declaration_file.is_none() {
        anyhow::bail!(
            "an L2 pool proxy started without a pool declaration needs its declaration file: it \
             dials Stargate when a valid declaration appears there"
        );
    }
    let stop_bound = client_config.drain_timeout
        + client_config.connect_timeout
        + client_config.close_linger
        + DRAINING_REPORT_TIMEOUT
        + dynamo_pool_link::feed::RELAY_PUBLISH_GRACE
        + Duration::from_secs(1);
    let replica_id = client_config.replica_id.clone();
    let incarnation = client_config.incarnation;
    let declared_at_start = declaration.is_some();
    let declared = DeclaredModels::new(
        declaration
            .iter()
            .flat_map(|declaration| declaration.models.iter())
            .map(|model| model.name.clone()),
    );
    let handler = FrontendTunnelHandler::new(service).with_declared_models(declared.clone());
    // D-PXY-03 (SRD PXY-04), D-SG-03 (SRD ING-09): the handler's refusal counts, for the metrics.
    let refusals = handler.refusals();
    let load = Arc::new(
        FrontendLoadSource::new(service.state_clone(), options.frontend_instance_id)
            .with_declared_models(declared.clone())
            .with_input_tps_capacity(options.input_tps_capacity),
    );
    // D-SG-12 (SRD SEL-06): without a capacity the placement weight follows load.
    if options.input_tps_capacity.is_none() {
        tracing::info!(
            "no L2 input TPS capacity (--l2-input-tps-capacity): Stargate weighs this pool for \
             new conversations by the median of the others until its input rate is measured, \
             then by that live rate"
        );
    }
    // D-PRL-08 (SRD PRL-07, BKD-08): every request's prefill interval, for the input rate.
    if !service
        .state()
        .metrics_clone()
        .set_input_interval_sink(load.input_interval_sink())
    {
        tracing::warn!(
            "the frontend's metrics already report request intervals to another L2 start; this \
             tunnel publishes no measured input rate"
        );
    }

    let client = TunnelClient::new(client_config, handler)?;
    let (links, view) = match peers {
        Peers::Replica(target) => {
            let key = ReplicaKey {
                region: String::new(),
                id: target.server_name.clone(),
            };
            // Checks the target now, so a bad one fails the start.
            client.replica(target.clone())?;
            let (status, shown) = watch::channel(ReplicaStatus::Idle);
            (
                Links::Replica {
                    client,
                    target,
                    status,
                },
                L2Links::Replica { key, status: shown },
            )
        }
        Peers::Discovery(config) => {
            let discovery = Discovery::new(config)?;
            let tunnels = TunnelSet::new(client, discovery.subscribe());
            (
                Links::Discovery {
                    discovery: discovery.clone(),
                    tunnels: tunnels.clone(),
                },
                L2Links::Discovery { discovery, tunnels },
            )
        }
    };

    // D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed port, bound now so a port in use fails the
    // start, reporting under the tunnel client's replica ID and incarnation.
    let feed_shutdown = CancellationToken::new();
    let feed = match options.feed.take() {
        Some(L2Feed {
            mut config,
            validator,
        }) => {
            config.replica_id = replica_id.clone();
            config.incarnation = incarnation;
            let server = FeedServer::new(config, validator, load.clone())?;
            let bound = server.bind()?;
            let addr = bound.local_addr();
            tracing::info!(%addr, "L2 accounting feed listening for the pool relay");
            tokio::spawn(bound.serve(feed_shutdown.clone()));
            Some((server, addr))
        }
        None => None,
    };

    // D-PXY-05 (SRD PXY-08, MDL-02): `/health` waits for the first connected tunnel, then no
    // longer. A frontend that starts without a declaration is ready for its direct clients: it
    // dials nothing.
    let ready = ReadinessGate::default();
    if !declared_at_start {
        ready.open();
    }
    let gate = (ready.clone(), view.clone());
    service
        .state()
        .add_readiness_condition(TUNNEL_CONDITION, move || gate.0.is_open(&gate.1));
    if let Err(error) = L2Metrics::register(
        service.prometheus_registry(),
        view.clone(),
        feed.as_ref().map(|(server, _)| server.clone()),
        refusals,
    ) {
        tracing::warn!(%error, "L2 metrics not registered");
    }

    let tunnel_shutdown = CancellationToken::new();
    let stop_requested = CancellationToken::new();
    let task = tokio::spawn(run_tunnel(TunnelTask {
        links,
        view: view.clone(),
        load: load.clone(),
        ready: ready.clone(),
        declared: declared.clone(),
        serving: declared_at_start,
        watcher: declaration_file.map(|path| DeclarationWatcher::new(path, replica_id)),
        feed: feed.as_ref().map(|(server, _)| server.clone()),
        feed_shutdown,
        frontend_shutdown: options.shutdown.clone(),
        stop_requested: stop_requested.clone(),
        tunnel_shutdown: tunnel_shutdown.clone(),
        options,
    }));
    Ok(L2Tunnel {
        links: view,
        stop_requested,
        tunnel_shutdown,
        ready,
        task: Some(task),
        load,
        declared,
        feed,
        stop_bound,
    })
}

// D-PXY-05 (SRD PXY-08, MDL-02): no request reaches this replica before its first discovery sync.
/// Waits until `initial_sync` is `true`, at most `hold`; past `hold` it logs and returns, so the
/// tunnel dials anyway.
async fn hold_for_initial_sync(initial_sync: Option<watch::Receiver<bool>>, hold: Duration) {
    let Some(mut initial_sync) = initial_sync else {
        return;
    };
    if *initial_sync.borrow() {
        return;
    }
    tracing::info!("L2 tunnel waits for the first model discovery sync before dialing");
    let synced = tokio::time::timeout(hold, initial_sync.wait_for(|synced| *synced)).await;
    if !matches!(synced, Ok(Ok(_))) {
        tracing::warn!(
            hold_secs = hold.as_secs(),
            "first model discovery sync did not settle in time; dialing the L2 tunnel anyway \
             (declared models this replica has not registered get transient refusals)"
        );
    }
}

/// What a poll of the declaration file found.
#[derive(Debug)]
enum DeclarationEvent {
    /// Same contents as last time, or missing fewer than [`DELETION_POLLS`] times.
    Unchanged,
    /// New, valid contents.
    Changed(PoolDeclaration),
    /// New contents that are not a valid declaration; the last good one stays.
    Invalid(String),
    /// Missing on [`DELETION_POLLS`] polls in a row (reported once per disappearance).
    Deleted,
}

// D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-02 (SRD PRL-02): the mounted declaration, watched by
// polling.
/// Polls the declaration file with pool-link's bounded reader (`read_declaration`): no inotify
/// handle. Each read runs on the blocking pool ([`Self::start_read`]), and the tunnel's task
/// applies its result when it is done ([`Self::apply`]) without waiting for it, so a read that
/// hangs delays nothing else.
#[derive(Debug)]
struct DeclarationWatcher {
    path: PathBuf,
    replica_id: String,
    /// The last valid contents read.
    last: Option<String>,
    /// The last error logged, so a file left invalid is logged once.
    last_error: Option<String>,
    missing: u32,
}

/// The result of one read of the declaration file.
type DeclarationRead = Result<ReadDeclaration, DeclarationFileError>;

impl DeclarationWatcher {
    fn new(path: PathBuf, replica_id: String) -> Self {
        Self {
            path,
            replica_id,
            last: None,
            last_error: None,
            missing: 0,
        }
    }

    /// Reads the file on the blocking pool.
    fn start_read(&self) -> JoinHandle<DeclarationRead> {
        let (path, replica_id) = (self.path.clone(), self.replica_id.clone());
        // pool-link's bounded, strict reader; blocking, so off the runtime.
        tokio::task::spawn_blocking(move || {
            read_declaration(&path, BackendKind::Dynamo, &replica_id)
        })
    }

    /// What a finished read means.
    fn apply(&mut self, read: Result<DeclarationRead, tokio::task::JoinError>) -> DeclarationEvent {
        let read = match read {
            Ok(read) => read,
            Err(error) => return DeclarationEvent::Invalid(error.to_string()),
        };
        match read {
            Err(error) if error.is_not_found() => {
                self.missing += 1;
                if self.missing == DELETION_POLLS {
                    // Once per disappearance; a file that comes back is new, even if identical.
                    self.last = None;
                    DeclarationEvent::Deleted
                } else {
                    DeclarationEvent::Unchanged
                }
            }
            Err(error) => {
                self.missing = 0;
                // Logged once per content: an unchanged invalid file stays quiet.
                let message = error.to_string();
                if self.last_error.as_deref() == Some(message.as_str()) {
                    return DeclarationEvent::Unchanged;
                }
                self.last_error = Some(message.clone());
                DeclarationEvent::Invalid(message)
            }
            Ok(read) => {
                self.missing = 0;
                self.last_error = None;
                if self.last.as_deref() == Some(read.text.as_str()) {
                    return DeclarationEvent::Unchanged;
                }
                self.last = Some(read.text);
                DeclarationEvent::Changed(read.declaration)
            }
        }
    }
}

/// Everything the tunnel's task owns.
struct TunnelTask {
    links: Links,
    view: L2Links,
    load: Arc<FrontendLoadSource>,
    ready: ReadinessGate,
    declared: DeclaredModels,
    /// Whether the tunnels are dialed at start (a declaration was read).
    serving: bool,
    watcher: Option<DeclarationWatcher>,
    feed: Option<FeedServer>,
    /// Ends the feed when the task ends.
    feed_shutdown: CancellationToken,
    frontend_shutdown: CancellationToken,
    stop_requested: CancellationToken,
    tunnel_shutdown: CancellationToken,
    options: L2StartOptions,
}

/// Waits for `notify` when there is one; never completes otherwise.
async fn notified(notify: Option<&Notify>) {
    match notify {
        Some(notify) => notify.notified().await,
        None => std::future::pending().await,
    }
}

/// Waits for the read in progress, if any; never completes otherwise.
async fn read_done(
    reading: &mut Option<JoinHandle<DeclarationRead>>,
) -> Result<DeclarationRead, tokio::task::JoinError> {
    match reading {
        Some(read) => read.await,
        None => std::future::pending().await,
    }
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07, PRL-10): pool-link's proxy shutdown
// sequence, before the tunnels drain.
/// Waits until every relay connection wrote the draining report (at most
/// [`DRAINING_REPORT_TIMEOUT`]), then, when a relay is connected, `feed::RELAY_PUBLISH_GRACE` for
/// the relays to publish it to Stargate. Logs a report not written in time.
async fn report_draining(feed: &FeedServer) {
    if !feed.await_reported(DRAINING_REPORT_TIMEOUT).await {
        tracing::warn!(
            timeout_ms = DRAINING_REPORT_TIMEOUT.as_millis() as u64,
            "not every pool relay connection took the draining report in time"
        );
    }
    if feed.stats().open_connections > 0 {
        tokio::time::sleep(dynamo_pool_link::feed::RELAY_PUBLISH_GRACE).await;
    }
}

/// The feed's view of the accounting, kept current by the task.
struct Accounting<'a> {
    load: &'a FrontendLoadSource,
    feed: Option<&'a FeedServer>,
}

impl Accounting<'_> {
    // D-PRL-03 (SRD PRL-03, PRL-10), D-PXY-15 (SRD PRL-10): one snapshot per tick; the feed
    // woken only when the shares changed.
    /// Refreshes the shares; tells the feed when they changed, or always with `force`.
    fn refresh(&self, force: bool) {
        let changed = self.load.refresh();
        if (changed || force)
            && let Some(feed) = self.feed
        {
            feed.load_changed();
        }
    }
}

/// Applies a changed declaration to the handler's and the load source's declared models; logs
/// an invalid file. Returns whether the event was a deletion.
fn apply_declaration(
    event: DeclarationEvent,
    watcher: &DeclarationWatcher,
    declared: &DeclaredModels,
    accounting: &Accounting<'_>,
) -> bool {
    match event {
        DeclarationEvent::Unchanged => false,
        DeclarationEvent::Changed(declaration) => {
            let names: Vec<String> = declaration
                .models
                .iter()
                .map(|model| model.name.clone())
                .collect();
            if names != declared.names() {
                tracing::info!(models = ?names, "L2 pool declaration changed");
            }
            declared.replace(names);
            accounting.refresh(true);
            false
        }
        DeclarationEvent::Invalid(message) => {
            tracing::warn!(
                path = %watcher.path.display(),
                %message,
                "invalid L2 pool declaration; keeping the last good one"
            );
            false
        }
        DeclarationEvent::Deleted => true,
    }
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-05 (SRD PXY-08), D-PXY-15 (SRD PXY-07, PRL-10), D-PRL-01
// (SRD PRL-01, DSC-04): the tunnels, the feed's triggers, the declaration watch and the readiness
// gate, in one task.
/// Runs the tunnels until the frontend shuts down or [`L2Tunnel::stop`] is called (then: the
/// feed reports draining, and `tunnel_shutdown`'s child drains the tunnels), or until the
/// [`L2Tunnel`] is dropped (`tunnel_shutdown` at once); holds the graceful guard until the
/// tunnels have drained, and the feed serves until the task ends. Before dialing (or reading the
/// discovery seed) it waits for the first model discovery sync ([`hold_for_initial_sync`]); a
/// shutdown during that wait ends the task without dialing.
///
/// When the declaration is deleted it drains and closes the tunnels, opens the readiness gate
/// (the frontend serves direct clients) and keeps reading the file: a valid declaration dials the
/// tunnels again. A frontend that started without a declaration begins there.
async fn run_tunnel(task: TunnelTask) {
    let TunnelTask {
        links,
        view,
        load,
        ready,
        declared,
        mut serving,
        mut watcher,
        feed,
        feed_shutdown,
        frontend_shutdown,
        stop_requested,
        tunnel_shutdown,
        mut options,
    } = task;
    let _graceful = options.graceful.take();
    let _feed = feed_shutdown.drop_guard();
    let accounting = Accounting {
        load: &load,
        feed: feed.as_ref(),
    };
    tokio::select! {
        () = frontend_shutdown.cancelled() => return,
        () = stop_requested.cancelled() => return,
        () = tunnel_shutdown.cancelled() => return,
        () = hold_for_initial_sync(options.initial_sync.take(), options.initial_sync_hold) => {}
    }

    let mut load_tick = tokio::time::interval(options.load_tick);
    load_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut declaration_poll = tokio::time::interval(options.declaration_poll);
    declaration_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let model_updates = options.model_updates.clone();
    let mut reading: Option<JoinHandle<DeclarationRead>> = None;
    // A redial dials the seed's fresh replica list, not the one from before the deletion.
    let mut fresh_list = false;
    if !serving {
        tracing::info!(
            "waiting for the L2 pool declaration file before dialing Stargate; the frontend \
             serves direct HTTP clients meanwhile"
        );
    }
    loop {
        if serving {
            // One run of the tunnels: until the frontend shuts down, or the declaration is deleted.
            let session = tunnel_shutdown.child_token();
            let run = links.run(session.clone(), fresh_list);
            tokio::pin!(run);
            let deleted = loop {
                tokio::select! {
                    () = &mut run => return,
                    () = frontend_shutdown.cancelled() => break false,
                    () = stop_requested.cancelled() => break false,
                    () = tunnel_shutdown.cancelled() => {
                        run.await;
                        return;
                    }
                    // D-PXY-05 (SRD PXY-08): a model update reaches the relay at once.
                    () = notified(model_updates.as_deref()) => accounting.refresh(true),
                    // D-PRL-03 (SRD PRL-03, PRL-10): counter and readiness changes, one snapshot
                    // per tick, and the feed woken only when the shares changed; the readiness
                    // gate opens with the first connected tunnel even without a probe.
                    _ = load_tick.tick() => {
                        accounting.refresh(false);
                        ready.is_open(&view);
                    }
                    _ = declaration_poll.tick(), if watcher.is_some() && reading.is_none() => {
                        reading = watcher.as_ref().map(DeclarationWatcher::start_read);
                    }
                    // D-PRL-01 (SRD PRL-01, DSC-04): applied when the read is done, never awaited
                    // in the loop.
                    read = read_done(&mut reading) => {
                        reading = None;
                        let Some(watcher) = watcher.as_mut() else { continue };
                        let event = watcher.apply(read);
                        if apply_declaration(event, watcher, &declared, &accounting) {
                            break true;
                        }
                    }
                }
            };

            if !deleted {
                // D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07): report draining over the
                // feed, then drain the tunnels while the feed keeps serving.
                tracing::info!(
                    "L2 pool proxy shutting down; reporting draining to the pool relay, then \
                     draining the tunnels"
                );
                // The accounting changes during the drain: every read is fresh from now on.
                load.uncache();
                if let Some(feed) = &feed {
                    feed.set_draining(true);
                    // The tunnels keep serving while the report goes out: the wait runs beside
                    // their future.
                    let report = report_draining(feed);
                    tokio::pin!(report);
                    tokio::select! {
                        () = &mut run => return,
                        () = tunnel_shutdown.cancelled() => {}
                        () = &mut report => {}
                    }
                }
                session.cancel();
                run.await;
                return;
            }

            // D-PRL-02 (SRD PRL-02, DSC-07): the pool's declaration is gone; the relay withdraws
            // the pool. Close the tunnels, and keep reading the declaration file.
            if let Some(watcher) = &watcher {
                tracing::warn!(
                    path = %watcher.path.display(),
                    "L2 pool declaration deleted; draining and closing the L2 tunnels; the \
                     frontend keeps serving direct HTTP clients"
                );
            }
            // D-PXY-05 (SRD PXY-08): ready for direct clients, connected or not.
            ready.open();
            session.cancel();
            run.await;
        }
        // D-PRL-01 (SRD PRL-01, DSC-04): a declaration that appears (again) dials the tunnels.
        let redial = loop {
            tokio::select! {
                () = frontend_shutdown.cancelled() => break false,
                () = stop_requested.cancelled() => break false,
                () = tunnel_shutdown.cancelled() => break false,
                () = notified(model_updates.as_deref()) => accounting.refresh(true),
                _ = load_tick.tick() => accounting.refresh(false),
                _ = declaration_poll.tick(), if watcher.is_some() && reading.is_none() => {
                    reading = watcher.as_ref().map(DeclarationWatcher::start_read);
                }
                read = read_done(&mut reading) => {
                    reading = None;
                    let Some(watcher) = watcher.as_mut() else { continue };
                    let event = watcher.apply(read);
                    let changed = matches!(event, DeclarationEvent::Changed(_));
                    apply_declaration(event, watcher, &declared, &accounting);
                    if changed {
                        tracing::info!("L2 pool declaration present; dialing Stargate");
                        break true;
                    }
                }
            }
        };
        if !redial {
            // D-PXY-06 (SRD PXY-09): nothing to drain; the feed says so until it closes.
            if let Some(feed) = &feed {
                feed.set_draining(true);
            }
            return;
        }
        fresh_list = true;
        serving = true;
    }
}
