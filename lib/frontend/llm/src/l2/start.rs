// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Starting and stopping the frontend's L2 tunnel (SDD 3.5, D-PXY-01, D-PXY-05, D-PXY-06,
//! D-PXY-13).
//!
//! The HTTP entrypoint (`entrypoint::input::http`) resolves the settings first
//! ([`super::config::L2Settings::resolve_off_runtime`], before it builds anything, so a bad
//! configuration fails startup at once), then, only when L2 is configured, binds the HTTP
//! listener and calls [`start`]: one pool-link `ReplicaTunnel` to the seed, serving requests with
//! [`FrontendTunnelHandler`], in one task tied to the frontend's shutdown.
//!
//! Implements:
//! - SDD 3.5, D-PXY-01 (SRD PXY-01, RES-07): the tunnel client, dial and reconnect are pool-link's
//!   (`TunnelClient`, `ReplicaTunnel::run`); this module gives them the frontend's handler, the
//!   pool token provider (D-SEC-03) and the trust (D-SEC-02).
//! - SDD 3.5, D-PXY-05 (SRD PXY-08, MDL-02): the tunnel is not dialed until the model watcher's
//!   first discovery sync has settled ([`L2StartOptions::initial_sync`]), so Stargate sends no
//!   request while this replica cannot yet tell a model it serves from one it does not. The hold
//!   is bounded ([`L2StartOptions::initial_sync_hold`], default [`DEFAULT_INITIAL_SYNC_HOLD`]);
//!   past it the tunnel dials anyway, and a declared model that is still missing gets a transient
//!   refusal, never an eviction (`l2_tunnel`).
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-08): on the frontend's shutdown (SIGTERM cancels the
//!   runtime's endpoint token, the same token the HTTP listener drains on) the tunnel drains:
//!   new streams get pool-link's `draining` refusal, in-flight requests finish within the HTTP
//!   drain budget (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), then the connection closes. The task
//!   holds a runtime graceful-task guard until then, so the runtime does not tear down discovery
//!   and the request plane under the tunnel's in-flight requests. In-flight tunnel requests also
//!   hold the HTTP listener's drain, through its inflight tracking.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): nothing is opened, spawned or bound unless L2 is
//!   configured.
//!
//! # Seam for the relay role (D-PRL-01..03, D-PRL-05, D-DSC-05)
//!
//! The relay role (pool-link `control`, on `l2/control-role`) is not wired in this slice; the two
//! places marked `RELAY ROLE SEAM` below are where it goes. Once that branch merges:
//!
//! 1. In [`start_tunnel`], build the role and register it on the client:
//!    `let connected = ConnectedStargates::new();`
//!    `let role = RelayRole::builder(declaration_from(&pool), load.clone(), connected.clone())`
//!    `.token(token).build()?;`
//!    `client = client.with_control_hook(role.hook()).with_connected_stargates(connected);`
//!    where `declaration_from` copies [`PoolConfig`]'s fields into a `PoolDeclaration`, and
//!    [`super::load::LoadSource`] becomes a re-export of pool-link's trait.
//! 2. In `run_tunnel`, before cancelling the tunnel's shutdown token:
//!    `role.report_replica_draining(drain_timeout).await;` (D-PRL-02: a replica's shutdown reports
//!    its models draining; never `withdraw`).
//! 3. Call `role.load_changed()` from the model-update task in `entrypoint::input::http` so
//!    readiness changes are published at once (D-PXY-05), and `role.set_declaration(..)` when the
//!    declaration file changes (D-PRL-06).
//!
//! Until then a v2 tunnel carries request streams only (pool-link `client`), which today's
//! Stargate serves through its legacy registration path.

use std::sync::Arc;
use std::time::Duration;

use dynamo_pool_link::client::{
    ReplicaStatus, ReplicaTarget, ReplicaTunnel, TunnelClient, TunnelClientConfig,
};
use dynamo_runtime::utils::GracefulTaskGuard;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::config::{L2Config, PoolConfig};
use super::load::FrontendLoadSource;
use crate::http::service::l2_tunnel::FrontendTunnelHandler;
use crate::http::service::service_v2::HttpService;

/// Longest the tunnel waits for the first discovery sync before it dials anyway (60 s).
pub const DEFAULT_INITIAL_SYNC_HOLD: Duration = Duration::from_secs(60);

/// What the frontend hands the L2 tunnel when starting it.
pub struct L2StartOptions {
    /// The frontend's shutdown signal: the runtime's endpoint token, cancelled on SIGTERM. The
    /// tunnel drains when it is cancelled.
    pub shutdown: CancellationToken,
    /// Labels the load frames of the relay load source (the runtime's connection ID).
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
}

impl L2StartOptions {
    /// Options draining on `shutdown` within the HTTP drain budget
    /// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`, default 5 s), with instance ID 0, no
    /// graceful-task guard and no sync to wait for.
    pub fn new(shutdown: CancellationToken) -> Self {
        Self {
            shutdown,
            frontend_instance_id: 0,
            drain_timeout: dynamo_runtime::config::http_graceful_shutdown_timeout(),
            graceful: None,
            initial_sync: None,
            initial_sync_hold: DEFAULT_INITIAL_SYNC_HOLD,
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
            .finish_non_exhaustive()
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-06 (SRD PXY-09, MDL-08): the running tunnel.
/// The running L2 tunnel. Dropping it stops the tunnel (it drains on its own task);
/// [`Self::stop`] also waits for that.
pub struct L2Tunnel {
    status: watch::Receiver<ReplicaStatus>,
    tunnel_shutdown: CancellationToken,
    task: Option<JoinHandle<()>>,
    load: Arc<FrontendLoadSource>,
    pool: PoolConfig,
    stop_bound: Duration,
}

impl std::fmt::Debug for L2Tunnel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Tunnel")
            .field("status", &*self.status.borrow())
            .field("models", &self.pool.model_names().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl L2Tunnel {
    /// The tunnel's status: idle (holding for the first sync), connecting, connected (with the
    /// Stargate session), retrying, stopped.
    pub fn status(&self) -> watch::Receiver<ReplicaStatus> {
        self.status.clone()
    }

    /// The relay load source (D-PRL-05), for the relay role once it is wired (see the module
    /// docs).
    pub fn load_source(&self) -> Arc<FrontendLoadSource> {
        self.load.clone()
    }

    /// The pool declaration this replica announces once the relay role is wired.
    pub fn pool(&self) -> &PoolConfig {
        &self.pool
    }

    /// Starts the tunnel's drain, if the frontend's shutdown has not already, and waits until the
    /// tunnel task ended: in-flight requests finished or were cancelled at the drain deadline.
    /// The wait is bounded by the drain timeout plus the connect timeout and close linger.
    pub async fn stop(mut self) {
        self.tunnel_shutdown.cancel();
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

// D-PXY-01 (SRD PXY-01, RES-07): the configured tunnel, from the resolved settings.
/// Starts the tunnel `config` describes: pool-link's client defaults with this replica's
/// identity, token and trust, `options.drain_timeout` as the drain bound, and the pool's
/// declared models for the handler and the load source. See [`start_tunnel`].
pub fn start(
    service: &HttpService,
    config: L2Config,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    let client_config = config.client_config(options.drain_timeout);
    tracing::info!(
        seed = %config.target.dial_addr,
        server_name = %config.target.server_name,
        replica_id = %config.replica_id,
        models = ?config.pool.model_names().collect::<Vec<_>>(),
        "starting the L2 tunnel"
    );
    start_tunnel(service, config.target, client_config, config.pool, options)
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-02 (SRD PXY-02): one replica tunnel serving the frontend's
// router.
/// Starts a tunnel to `target` with `client_config`, serving requests through `service`'s router
/// with the models `pool` declares. Spawns one task, which waits for `options.initial_sync`
/// (bounded) before it dials; must be called inside a Tokio runtime. Fails when the client
/// configuration or the target is invalid.
pub fn start_tunnel(
    service: &HttpService,
    target: ReplicaTarget,
    client_config: TunnelClientConfig,
    pool: PoolConfig,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    let stop_bound = client_config.drain_timeout
        + client_config.connect_timeout
        + client_config.close_linger
        + Duration::from_secs(1);
    let handler = FrontendTunnelHandler::new(service).with_declared_models(pool.model_names());
    let load = Arc::new(
        FrontendLoadSource::new(service.state_clone(), options.frontend_instance_id)
            .with_declared_models(pool.model_names()),
    );
    let client = TunnelClient::new(client_config, handler)?;
    // RELAY ROLE SEAM (1): build `RelayRole` from `pool`, `load` and a `ConnectedStargates`, and
    // register it with `client.with_control_hook(..).with_connected_stargates(..)` (module docs).
    let (replica, status) = client.replica(target)?;
    let tunnel_shutdown = CancellationToken::new();
    let task = tokio::spawn(run_tunnel(
        replica,
        options.shutdown,
        tunnel_shutdown.clone(),
        options.graceful,
        options.initial_sync,
        options.initial_sync_hold,
    ));
    Ok(L2Tunnel {
        status,
        tunnel_shutdown,
        task: Some(task),
        load,
        pool,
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

// D-PXY-06 (SRD PXY-09, MDL-08): the tunnel drains on the frontend's shutdown.
/// Runs the replica tunnel until `tunnel_shutdown`, which is cancelled when the frontend shuts
/// down (or by [`L2Tunnel::stop`]); holds `graceful` until the tunnel has drained. Before dialing
/// it waits for the first discovery sync ([`hold_for_initial_sync`]); a shutdown during that wait
/// ends the task without dialing.
async fn run_tunnel(
    replica: ReplicaTunnel<FrontendTunnelHandler>,
    frontend_shutdown: CancellationToken,
    tunnel_shutdown: CancellationToken,
    graceful: Option<GracefulTaskGuard>,
    initial_sync: Option<watch::Receiver<bool>>,
    initial_sync_hold: Duration,
) {
    let _graceful = graceful;
    tokio::select! {
        () = frontend_shutdown.cancelled() => return,
        () = tunnel_shutdown.cancelled() => return,
        () = hold_for_initial_sync(initial_sync, initial_sync_hold) => {}
    }
    let run = replica.run(tunnel_shutdown.clone());
    tokio::pin!(run);
    tokio::select! {
        () = &mut run => return,
        () = frontend_shutdown.cancelled() => {}
    }
    // RELAY ROLE SEAM (2): `role.report_replica_draining(drain_timeout).await` goes here, so
    // Stargate stops sending before the tunnel refuses (D-PRL-02).
    tracing::info!("frontend shutting down; draining the L2 tunnel");
    tunnel_shutdown.cancel();
    run.await;
}
