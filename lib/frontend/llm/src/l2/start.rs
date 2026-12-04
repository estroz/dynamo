// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Starting and stopping the frontend's L2 tunnel (SDD 3.5, D-PXY-01, D-PXY-06, D-PXY-13).
//!
//! [`start_if_configured`] is what the HTTP entrypoint calls: with no L2 settings it returns
//! `None` and has started nothing (D-PXY-13); with them it starts one pool-link `ReplicaTunnel` to
//! the seed, serving requests with [`FrontendTunnelHandler`], in one task tied to the frontend's
//! shutdown.
//!
//! Implements:
//! - SDD 3.5, D-PXY-01 (SRD PXY-01, RES-07): the tunnel client, dial and reconnect are pool-link's
//!   (`TunnelClient`, `ReplicaTunnel::run`); this module gives them the frontend's handler, the
//!   pool token provider (D-SEC-03) and the trust (D-SEC-02).
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-08): on the frontend's shutdown (SIGTERM cancels the
//!   runtime's endpoint token, the same token the HTTP listener drains on) the tunnel drains:
//!   new streams get pool-link's `draining` refusal, in-flight requests finish within the HTTP
//!   drain budget (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), then the connection closes. The task
//!   holds a runtime graceful-task guard until then, so the runtime does not tear down discovery
//!   and the request plane under the tunnel's in-flight requests.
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

use super::config::{L2Settings, PoolConfig};
use super::load::FrontendLoadSource;
use crate::http::service::l2_tunnel::FrontendTunnelHandler;
use crate::http::service::service_v2::HttpService;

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
    /// it (`DistributedRuntime::register_graceful_task`). Dropped at once when L2 is not
    /// configured.
    pub graceful: Option<GracefulTaskGuard>,
}

impl L2StartOptions {
    /// Options draining on `shutdown` within the HTTP drain budget
    /// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`, default 5 s), with instance ID 0 and no
    /// graceful-task guard.
    pub fn new(shutdown: CancellationToken) -> Self {
        Self {
            shutdown,
            frontend_instance_id: 0,
            drain_timeout: dynamo_runtime::config::http_graceful_shutdown_timeout(),
            graceful: None,
        }
    }
}

impl std::fmt::Debug for L2StartOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2StartOptions")
            .field("frontend_instance_id", &self.frontend_instance_id)
            .field("drain_timeout", &self.drain_timeout)
            .field("graceful", &self.graceful.is_some())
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
    /// The tunnel's status: connecting, connected (with the Stargate session), retrying, stopped.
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

// D-PXY-13 (SRD PXY-12, PRC-03): the only entry from the HTTP entrypoint; inert without settings.
/// Starts the L2 tunnel when `settings` request it. With no seed and no pool config it returns
/// `Ok(None)` having opened, spawned, bound and registered nothing: `options` is called only when
/// L2 is configured, so not even a graceful-task guard is taken. Fails on an invalid
/// configuration, which stops the frontend's startup.
pub fn start_if_configured(
    service: &HttpService,
    settings: &L2Settings,
    options: impl FnOnce() -> L2StartOptions,
) -> anyhow::Result<Option<L2Tunnel>> {
    let Some(config) = settings.resolve(|name| std::env::var(name).ok())? else {
        return Ok(None);
    };
    let options = options();
    let client_config = config.client_config(options.drain_timeout);
    tracing::info!(
        seed = %config.target.dial_addr,
        server_name = %config.target.server_name,
        replica_id = %config.replica_id,
        models = ?config.pool.model_names().collect::<Vec<_>>(),
        "starting the L2 tunnel"
    );
    start_tunnel(service, config.target, client_config, config.pool, options).map(Some)
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-02 (SRD PXY-02): one replica tunnel serving the frontend's
// router.
/// Starts a tunnel to `target` with `client_config`, serving requests through `service`'s router.
/// Spawns one task; must be called inside a Tokio runtime. Fails when the client configuration or
/// the target is invalid.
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
    let handler = FrontendTunnelHandler::new(service);
    let load = Arc::new(FrontendLoadSource::new(
        service.state_clone(),
        options.frontend_instance_id,
    ));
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

// D-PXY-06 (SRD PXY-09, MDL-08): the tunnel drains on the frontend's shutdown.
/// Runs the replica tunnel until `tunnel_shutdown`, which is cancelled when the frontend shuts
/// down (or by [`L2Tunnel::stop`]); holds `graceful` until the tunnel has drained.
async fn run_tunnel(
    replica: ReplicaTunnel<FrontendTunnelHandler>,
    frontend_shutdown: CancellationToken,
    tunnel_shutdown: CancellationToken,
    graceful: Option<GracefulTaskGuard>,
) {
    let _graceful = graceful;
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
