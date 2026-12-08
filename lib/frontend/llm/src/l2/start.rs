// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Starting and stopping the frontend's L2 tunnels and their relay role (SDD 3.5, D-PXY-01,
//! D-PXY-05, D-PXY-06, D-PXY-13; SDD 3.6, D-PRL-01, D-PRL-02, D-PRL-03, D-PRL-05; SDD 3.7,
//! D-DSC-02, D-DSC-03, D-DSC-05; SDD 3.4, D-SG-23).
//!
//! The HTTP entrypoint (`entrypoint::input::http`) resolves the settings first
//! ([`super::config::L2Settings::resolve_off_runtime`], before it builds anything, so a bad
//! configuration fails startup at once), then, only when L2 is configured, binds the HTTP
//! listener and calls [`start`]. With a discovery seed ([`start_discovery`]) pool-link's
//! `discovery::Discovery` follows the environment's replica list and its `TunnelSet` keeps one
//! tunnel per listed Stargate replica; with a single seed ([`start_tunnel`]) one `ReplicaTunnel`
//! dials that replica. Either way every tunnel serves requests with [`FrontendTunnelHandler`] and
//! runs pool-link's relay role (`control::RelayRole`) on its control stream, all in one task tied
//! to the frontend's shutdown.
//!
//! Implements:
//! - SDD 3.5, D-PXY-01 (SRD PXY-01, RES-07): the tunnel client, dial and reconnect are pool-link's
//!   (`TunnelClient`, `ReplicaTunnel::run`); this module gives them the frontend's handler, the
//!   pool token provider (D-SEC-03), the trust (D-SEC-02) and the relay role as the control-stream
//!   hook, with one `ConnectedStargates` shared by client and role (D-DSC-05).
//! - SDD 3.7, D-DSC-02, D-DSC-03, D-DSC-05 (SRD DSC-02, PRL-05, RES-07, DSC-05): with a discovery
//!   seed, the follower and the tunnel set are pool-link's (`Discovery::run`, `TunnelSet::run`).
//!   Every tunnel of the set comes from the one `TunnelClient` above, so all of them share the
//!   token provider, the relay role's hook and the `ConnectedStargates` registry, and the seed is
//!   read with the same token. A listed replica is dialed at once; a removed or draining one has
//!   its tunnel drained (the relay role forgets it); a seed outage keeps the list and every tunnel
//!   (D-DSC-04).
//! - SDD 3.6, D-PRL-01, D-PRL-03, D-PRL-05 (SRD PRL-01, PRL-03, PRL-07): the role announces the
//!   pool declaration and publishes [`FrontendLoadSource`]'s shares. Every
//!   [`L2StartOptions::load_tick`] (100 ms) the task refreshes the source once
//!   (`FrontendLoadSource::refresh`) and tells the role the load changed
//!   (`RelayRole::load_changed`) only when the shares did; a model update
//!   ([`L2StartOptions::model_updates`]) or a declaration change refreshes and tells it at once.
//!   Every control stream reads the refreshed shares, so one snapshot of the accounting serves
//!   all of them, and an idle frontend wakes no stream. The role sends only the models whose
//!   state changed, coalesced to 10 ms.
//! - SDD 3.6, D-PRL-01 (SRD PRL-01) and D-PRL-02 (SRD PRL-02, DSC-07): the declaration file is
//!   read every [`L2StartOptions::declaration_poll`] (5 s), on the blocking pool and outside the
//!   task's loop, so a read that hangs (a stuck network mount) never delays the shutdown. A
//!   changed, valid file is announced (`RelayRole::set_declaration`) and replaces the declared
//!   models of the handler and the load source; an invalid one is logged and the last good
//!   declaration kept. A file missing on two polls in a row is a deleted declaration: the role
//!   sends `withdraw` with the declaration's generation, the tunnels shut down, and the process
//!   keeps serving direct HTTP clients (and is ready for them, see D-PXY-05 below). The file is
//!   still read afterwards, as pool-link's `control` docs ask of an embedder: a declaration that
//!   comes back with a higher generation (strictly higher; after withdrawing a declaration
//!   without one, any generation) ends the withdrawal (`RelayRole::set_declaration` returns the
//!   role to serving, and every stream announces in full) and the tunnels are dialed again (a new
//!   run of the replica tunnel, or of the follower and the tunnel set, which waits up to
//!   [`REJOIN_LIST_WAIT`] for the seed's fresh replica list before dialing, rather than the list
//!   from before the withdraw); one with the same, a lower or no generation is not applied (the
//!   task asks `RelayRole::would_rejoin` rather than copying the rule; a restart reads the file
//!   anyway) and the pool stays withdrawn, logged once per change of the file (a file the role
//!   refuses is logged with the reason). The role also withdraws on its own when a Stargate
//!   replica refuses its announcement with `pool withdrawn` (a sibling replica read the deletion
//!   first, and that Stargate replica holds the pool's tombstone; pool-link sends `withdraw` on
//!   the other streams): the task sees it on `RelayRole::phase_watch` and handles it as a
//!   deletion, closing the tunnels instead of letting them redial and go quiet every lease, so
//!   nothing loops. Its wait for Stargate's answers is `RelayRole::await_withdrawn`, which sends
//!   nothing (`withdraw` would send a real pool-wide `withdraw` had the role rejoined meanwhile);
//!   a declaration recreated during that wait rejoins on the open streams, and the tunnels stay.
//!   A declaration file that does not exist at start (the settings resolve without a
//!   declaration) does not fail it: the role starts without one, withdrawn (pool-link's
//!   `RelayRole::builder_undeclared`), nothing is dialed, the readiness gate is open as after a
//!   withdraw, and the first valid declaration read joins, with or without a generation.
//!   A declaration mounted from a ConfigMap is
//!   deleted by removing its key from the ConfigMap: the kubelet then removes the file. Deleting
//!   the whole ConfigMap usually leaves the mounted file in place, so nothing is withdrawn and
//!   the pool leaves Stargate only when its proxies stop, through the lease.
//! - SDD 3.5, D-PXY-05 (SRD PXY-08, MDL-02): the tunnel is not dialed until the model watcher's
//!   first discovery sync has settled ([`L2StartOptions::initial_sync`]), bounded by
//!   [`DEFAULT_INITIAL_SYNC_HOLD`]. The frontend's `/health` (Kubernetes readiness) reports not
//!   ready (`waiting_for: l2_membership`) only until this replica first becomes a member of at
//!   least one Stargate replica (`RelayRole::status`), so a rollout waits for a new replica to
//!   join. The gate is sticky: once passed, readiness follows the frontend's own state only, so a
//!   Stargate or discovery outage never makes the pool NotReady (D-DSC-04). A withdraw (the
//!   declaration deleted), or a start without a declaration file, opens it too, so the frontend
//!   is ready for direct clients, and a rejoin
//!   after it (a higher generation) leaves it open: the first-join gate holds back a new
//!   process during a rollout, while on a rejoin every replica reads the same file at once, so
//!   closing it would empty the Service for direct clients (for a whole Stargate outage, if one
//!   is under way), although the frontend has been serving them throughout. Membership per
//!   Stargate replica stays observable as a metric (`super::metrics`).
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09) and D-PRL-02 (SRD PRL-02): on the frontend's shutdown
//!   (SIGTERM cancels the runtime's endpoint token, the same token the HTTP listener drains on),
//!   and on [`L2Tunnel::stop`], the role first reports every model draining on every control
//!   stream and waits for Stargate's answer (`RelayRole::report_replica_draining`, bounded by
//!   [`L2StartOptions::draining_report_timeout`], 2 s), then the tunnels drain (with discovery,
//!   the tunnel set drains every tunnel and the follower stops): new streams get pool-link's
//!   `draining` refusal, in-flight requests finish within the HTTP drain budget
//!   (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), the control streams finish and the connections
//!   close. The task holds a runtime graceful-task guard until then. In-flight tunnel requests
//!   also hold the HTTP listener's drain, through its inflight tracking. An idle frontend's
//!   listener drains at once and the entrypoint then calls [`L2Tunnel::stop`], which waits for
//!   that same sequence and never cuts the report short.
//! - SDD 3.4, D-SG-23 (SRD MDL-07, DSC-11, UC-3) and SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): pool
//!   drains come top-down. A Stargate replica of protocol version 3 sends the pool's drain on
//!   its control stream when the stream opens and whenever the drain changes; pool-link's relay
//!   role then reports every active declared model as `draining` to that replica in its next
//!   `stateUpdate` (over what [`FrontendLoadSource`] says, as for the replica's own drain), and as
//!   active again when the drain ends. The frontend refuses nothing for a pool drain: Stargate
//!   places no new conversations on the pool and sends its continuing turns until the deadline,
//!   so admission and `/health` are unchanged and direct clients are served as before. The role
//!   logs the pool drain's start, changes and end at `info` with the drain entries' names, the
//!   deadline and the Stargate replicas (target `dynamo_pool_link::control::role`), so the
//!   frontend adds no log of its own; `RelayRole::pool_drain` ([`L2Tunnel::role`]) gives the
//!   current one, and each `drain` frame counts as the `drain` event of
//!   `dynamo_frontend_l2_relay_events_total` (`super::metrics`).
//! - SDD 5, D-DEP-12 (SRD MDL-16, OBS-11): every refusal in the relay role's status (a refused
//!   announcement, a refused tunnel handshake such as `authentication failed` for a pool token
//!   Stargate does not accept, or a discovery seed that refuses the token) is logged when it
//!   first appears and once per change of reason, at `warn` for a configuration refusal, never
//!   once per retry (`RefusalLog`); the membership metric shows it with its refusal code
//!   (`super::metrics`).
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): nothing is opened, spawned, bound or registered
//!   unless L2 is configured.
//!
//! Design note (D-PRL-02): pool-link's role and the tunnels share one shutdown order: the drain
//! report goes out while the tunnels still serve (the report is awaited beside the tunnels'
//! serving future, so request streams keep being accepted and answered), and only then is the
//! tunnels' shutdown token cancelled. Only the task cancels it; [`L2Tunnel::stop`] asks the task
//! to shut down and waits, and only dropping an [`L2Tunnel`] cancels it at once.
//!
//! Design note (D-DSC-03): the initial-sync hold applies to the follower too: the seed is not
//! read, and no listed replica dialed, before the first discovery sync settled.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use dynamo_pool_link::client::{
    ConnectedStargates, ReplicaStatus, ReplicaTarget, TunnelClient, TunnelClientConfig,
};
use dynamo_pool_link::control::{
    DeclarationFileError, MemberState, PoolDeclaration, REFUSAL_OTHER, REFUSAL_POOL_WITHDRAWN,
    ReadDeclaration, RelayRole, RelayTiming, RolePhase, WithdrawnWait, read_declaration,
    refusal_code,
};
use dynamo_pool_link::discovery::{
    Discovery, DiscoveryConfig, DiscoveryStatus, ReplicaKey, TunnelSet, TunnelState,
};
use dynamo_pool_link::names::BackendKind;
use dynamo_runtime::utils::GracefulTaskGuard;
use tokio::sync::{Notify, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::config::{L2Config, L2Target};
use super::load::FrontendLoadSource;
use super::metrics::RelayMetrics;
use crate::http::service::l2_tunnel::{DeclaredModels, FrontendTunnelHandler};
use crate::http::service::service_v2::HttpService;

/// Longest the tunnel waits for the first discovery sync before it dials anyway (60 s).
pub const DEFAULT_INITIAL_SYNC_HOLD: Duration = Duration::from_secs(60);
/// How often the declaration file is read for changes (5 s).
pub const DEFAULT_DECLARATION_POLL: Duration = Duration::from_secs(5);
/// How often the relay role is told the load may have changed, at most (100 ms).
pub const DEFAULT_LOAD_TICK: Duration = Duration::from_millis(100);
/// Longest the shutdown waits for Stargate to answer the draining report (2 s).
pub const DEFAULT_DRAINING_REPORT_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest the deletion waits for Stargate to answer `withdraw` (2 s).
pub const DEFAULT_WITHDRAW_TIMEOUT: Duration = Duration::from_secs(2);
/// Consecutive polls that must find the declaration file missing before it counts as deleted.
pub const DELETION_POLLS: u32 = 2;
/// Longest a rejoin waits for the discovery seed's fresh replica list before it dials the list
/// kept from before the withdraw (5 s, the follower's bound on opening a stream).
pub const REJOIN_LIST_WAIT: Duration = Duration::from_secs(5);
/// Name of the `/health` readiness condition the L2 start adds: unmet until this replica first
/// becomes a member of a Stargate replica (see [`L2Tunnel::has_joined`]).
pub const MEMBERSHIP_CONDITION: &str = "l2_membership";

/// What the frontend hands the L2 tunnel when starting it.
pub struct L2StartOptions {
    /// The frontend's shutdown signal: the runtime's endpoint token, cancelled on SIGTERM. The
    /// tunnel reports draining and drains when it is cancelled.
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
    /// Notified by the model watcher on every model update; tells the relay role at once.
    pub model_updates: Option<Arc<Notify>>,
    /// How often the relay role is told the load may have changed.
    pub load_tick: Duration,
    /// How often the declaration file is read for changes.
    pub declaration_poll: Duration,
    /// Longest wait for Stargate's answer to the draining report on shutdown.
    pub draining_report_timeout: Duration,
    /// Longest wait for Stargate's answer to `withdraw` when the declaration is deleted.
    pub withdraw_timeout: Duration,
    /// The relay role's timing (coalescing, heartbeat default, liveness).
    pub relay_timing: RelayTiming,
    /// This replica's prefill capacity in input tokens per second, published as
    /// `max_input_tps` (`--l2-input-tps-capacity`); `None` leaves it unknown. [`start`] takes it
    /// from the configuration.
    pub input_tps_capacity: Option<f64>,
}

impl L2StartOptions {
    /// Options draining on `shutdown` within the HTTP drain budget
    /// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`, default 5 s), with instance ID 0, no
    /// graceful-task guard, no sync to wait for, and the `DEFAULT_*` timings of this module.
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
            draining_report_timeout: DEFAULT_DRAINING_REPORT_TIMEOUT,
            withdraw_timeout: DEFAULT_WITHDRAW_TIMEOUT,
            relay_timing: RelayTiming::default(),
            input_tps_capacity: None,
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
}

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-06 (SRD PXY-09, MDL-09): the running tunnels.
/// The running L2 tunnels and their relay role. [`Self::stop`] shuts them down in order (draining
/// report, then drain) and waits; dropping it cancels the tunnels at once (they still drain their
/// in-flight requests on their own task, without the report).
pub struct L2Tunnel {
    links: L2Links,
    /// Asks the task for the orderly shutdown, as the frontend's shutdown does.
    stop_requested: CancellationToken,
    /// Cancels the tunnels at once; only the task (after the report) and `Drop` cancel it.
    tunnel_shutdown: CancellationToken,
    joined: MembershipGate,
    task: Option<JoinHandle<()>>,
    load: Arc<FrontendLoadSource>,
    role: RelayRole,
    declared: DeclaredModels,
    stop_bound: Duration,
}

impl std::fmt::Debug for L2Tunnel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Tunnel")
            .field("links", &self.links)
            .field("models", &self.declared.names())
            .field("role", &self.role)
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

    /// The relay role: its declaration, phase, counters and membership per Stargate replica.
    pub fn role(&self) -> &RelayRole {
        &self.role
    }

    /// The relay load source (D-PRL-05).
    pub fn load_source(&self) -> Arc<FrontendLoadSource> {
        self.load.clone()
    }

    /// The model names the pool currently declares.
    pub fn declared_models(&self) -> Vec<String> {
        self.declared.names()
    }

    /// Whether at least one Stargate replica counts this replica a member now. Not the
    /// readiness condition: see [`Self::has_joined`].
    pub fn is_member(&self) -> bool {
        is_member(&self.role)
    }

    /// Whether the `/health` membership gate is open: this replica has been a member of at least
    /// one Stargate replica at some point, or its declaration was withdrawn. Once open it stays
    /// open (D-PXY-05), a rejoin after a withdraw included.
    pub fn has_joined(&self) -> bool {
        self.joined.is_open(&self.role)
    }

    /// Shuts the tunnels down in order, unless the frontend's shutdown already started it, and
    /// waits until the tunnel task ended: the draining report answered (or its 2 s bound passed),
    /// then in-flight requests finished or were cancelled at the drain deadline. It never cancels
    /// the tunnels ahead of the report. The wait is bounded by the drain timeout plus the connect
    /// timeout, the close linger and the draining report.
    pub async fn stop(mut self) {
        // D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09): the task cancels the tunnels itself,
        // after the report.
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

// D-PXY-05 (SRD PXY-08, MDL-02): a replica no Stargate counts a member receives no requests.
fn is_member(role: &RelayRole) -> bool {
    any_member(&role.status())
}

fn any_member(status: &BTreeMap<String, MemberState>) -> bool {
    status.values().any(|state| *state == MemberState::Member)
}

// D-DEP-12 (SRD MDL-16, OBS-11): each refusal is logged on its first appearance, once per change
// of reason, never once per retry.
/// The refusal reason last logged for each Stargate replica (a [`RelayRole::status`] key: a
/// Stargate ID, a server name, or pool-link's `discovery::SEED_STATUS_KEY`).
#[derive(Debug, Default)]
struct RefusalLog {
    logged: BTreeMap<String, String>,
}

impl RefusalLog {
    /// Logs every `NotMember` reason in `status` that differs from the one last logged for its
    /// replica: at `warn` when it is a configuration refusal (any refusal code but `other` and
    /// `pool_withdrawn`, for example `not_authorized` for a pool token Stargate does not accept),
    /// else at `info`. The last reason is kept per replica through every state but `Member`
    /// (`Joining` and `Unresponsive` included), so a refusal repeated on every retry or redial is
    /// logged once: a refused handshake keeps its entry across attempts, and a refused
    /// `poolHello` passes through `Joining` on each new control stream. A replica that became a
    /// member, or is gone from the status, is forgotten, so a later refusal is logged again.
    /// Returns the `(replica, reason)` pairs logged.
    fn observe(&mut self, status: &BTreeMap<String, MemberState>) -> Vec<(String, String)> {
        self.logged.retain(|stargate_id, _| {
            status
                .get(stargate_id)
                .is_some_and(|state| *state != MemberState::Member)
        });
        let mut logged = Vec::new();
        for (stargate_id, state) in status {
            let MemberState::NotMember { reason } = state else {
                continue;
            };
            if self.logged.get(stargate_id) == Some(reason) {
                continue;
            }
            let code = refusal_code(reason);
            if code == REFUSAL_OTHER || code == REFUSAL_POOL_WITHDRAWN {
                tracing::info!(
                    %stargate_id,
                    %reason,
                    refusal = code,
                    "a Stargate replica does not count this L2 pool proxy a member"
                );
            } else {
                tracing::warn!(
                    %stargate_id,
                    %reason,
                    refusal = code,
                    "a Stargate replica refuses this L2 pool proxy ({code}: {reason}); it routes \
                     nothing here until the pool's configuration or identity is fixed"
                );
            }
            self.logged.insert(stargate_id.clone(), reason.clone());
            logged.push((stargate_id.clone(), reason.clone()));
        }
        logged
    }
}

// D-PXY-05 (SRD PXY-08, MDL-02): readiness waits for the first membership only.
/// The `/health` membership gate: closed until this replica first becomes a member of a Stargate
/// replica, then open for good, so a Stargate or discovery outage never makes the pool NotReady.
/// A withdraw opens it too, and a rejoin after it leaves it open. Cheap to clone; clones share the
/// state.
#[derive(Clone, Debug, Default)]
struct MembershipGate(Arc<AtomicBool>);

impl MembershipGate {
    /// Opens the gate.
    fn open(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether the gate is open, opening it if `role` counts as a member now (a probe can see the
    /// membership before the task does).
    fn is_open(&self, role: &RelayRole) -> bool {
        if self.0.load(Ordering::Acquire) {
            return true;
        }
        if is_member(role) {
            self.open();
            return true;
        }
        false
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-DSC-02 (SRD DSC-02): the configured tunnels, from the
// resolved settings.
/// Starts the tunnels `config` describes: pool-link's client defaults with this replica's
/// identity, token and trust, `options.drain_timeout` as the drain bound, the pool declaration
/// for the relay role, and its file for the declaration watch. With a discovery seed see
/// [`start_discovery`], with a single seed [`start_tunnel`].
pub fn start(
    service: &HttpService,
    config: L2Config,
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    let client_config = config.client_config(options.drain_timeout);
    let options = L2StartOptions {
        input_tps_capacity: config.input_tps_capacity.or(options.input_tps_capacity),
        ..options
    };
    let models: Option<Vec<&str>> = config.pool.as_ref().map(|pool| {
        pool.models
            .iter()
            .map(|model| model.name.as_str())
            .collect()
    });
    match config.target {
        L2Target::Discovery(discovery) => {
            tracing::info!(
                discovery_seed = %discovery.seed,
                replica_id = %config.replica_id,
                ?models,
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

// D-PXY-01 (SRD PXY-01, RES-07), D-PXY-02 (SRD PXY-02), D-PRL-01 (SRD PRL-01, DSC-04): one
// replica tunnel serving the frontend's router, with the relay role on its control stream.
/// Starts a tunnel to `target` with `client_config`, serving requests through `service`'s router
/// and announcing `declaration` through the relay role. With `declaration_file`, the file is
/// watched for changes and deletion. Without a `declaration` (the file did not exist at start),
/// the relay role starts withdrawn and nothing is dialed until a valid declaration appears in
/// `declaration_file`; the frontend is ready for direct clients meanwhile (D-PXY-05). Adds the
/// `/health` membership condition and registers the
/// role's and the tunnel's metrics. Spawns one task, which waits for `options.initial_sync`
/// (bounded) before it dials; must be called inside a Tokio runtime. Fails when the client
/// configuration, the target, the declaration or the timing is invalid, or when there is neither
/// a `declaration` nor a `declaration_file` (such a role could never join).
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

// D-DSC-03 (SRD PRL-05, RES-07), D-DSC-05 (SRD DSC-05): one tunnel per listed Stargate replica,
// all from one client, so they share the token provider, the relay role and the registry.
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
/// Every run dials afresh, so the tunnels can be dialed again after a withdraw (D-PRL-02).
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
    /// With `fresh_list` (a rejoin), the tunnel set waits up to [`REJOIN_LIST_WAIT`] for the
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
    options: L2StartOptions,
) -> anyhow::Result<L2Tunnel> {
    // D-PRL-02 (SRD PRL-02, DSC-07): a role without a declaration joins only through its file.
    if declaration.is_none() && declaration_file.is_none() {
        anyhow::bail!(
            "an L2 pool proxy started without a pool declaration needs its declaration file: it \
             joins when a valid declaration appears there"
        );
    }
    let stop_bound = client_config.drain_timeout
        + client_config.connect_timeout
        + client_config.close_linger
        + options.draining_report_timeout
        + Duration::from_secs(1);
    let replica_id = client_config.replica_id.clone();
    let declared = DeclaredModels::new(
        declaration
            .iter()
            .flat_map(|declaration| declaration.models.iter())
            .map(|model| model.name.clone()),
    );
    let handler = FrontendTunnelHandler::new(service).with_declared_models(declared.clone());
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

    // D-PRL-01..03 (SRD PRL-01, PRL-03), D-DSC-05 (SRD DSC-05): the relay role, sharing the
    // token provider and the connected-Stargates registry with the client.
    let connected = ConnectedStargates::new();
    // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): without a declaration the role
    // starts withdrawn, and its first declaration joins.
    let builder = match declaration {
        Some(declaration) => RelayRole::builder(declaration, load.clone(), connected.clone()),
        None => RelayRole::builder_undeclared(BackendKind::Dynamo, load.clone(), connected.clone()),
    };
    let mut builder = builder.timing(options.relay_timing.clone());
    if let Some(token) = client_config.token.clone() {
        builder = builder.token(token);
    }
    let role = builder.build()?;
    let client = TunnelClient::new(client_config, handler)?
        .with_control_hook(role.hook())
        .with_connected_stargates(connected);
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

    // D-PXY-05 (SRD PXY-08, MDL-02): `/health` waits for the first membership, then no longer.
    // A frontend that starts without a declaration is ready for its direct clients, as after a
    // withdraw: there is no membership to wait for.
    let joined = MembershipGate::default();
    if matches!(role.phase(), RolePhase::Withdrawn { .. }) {
        joined.open();
    }
    let gate = (joined.clone(), role.clone());
    service
        .state()
        .add_readiness_condition(MEMBERSHIP_CONDITION, move || gate.0.is_open(&gate.1));
    if let Err(error) =
        RelayMetrics::register(service.prometheus_registry(), role.clone(), view.clone())
    {
        tracing::warn!(%error, "L2 relay metrics not registered");
    }

    let tunnel_shutdown = CancellationToken::new();
    let stop_requested = CancellationToken::new();
    let task = tokio::spawn(run_tunnel(TunnelTask {
        links,
        role: role.clone(),
        load: load.clone(),
        joined: joined.clone(),
        declared: declared.clone(),
        watcher: declaration_file.map(|path| DeclarationWatcher::new(path, replica_id)),
        frontend_shutdown: options.shutdown.clone(),
        stop_requested: stop_requested.clone(),
        tunnel_shutdown: tunnel_shutdown.clone(),
        options,
    }));
    Ok(L2Tunnel {
        links: view,
        stop_requested,
        tunnel_shutdown,
        joined,
        task: Some(task),
        load,
        role,
        declared,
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
/// Polls the declaration file with pool-link's bounded reader (`read_declaration`, which also
/// checks that the declaration fits one `poolHello`): no inotify handle. Each read runs on the
/// blocking pool ([`Self::start_read`]), and the tunnel's task applies its result when it is done
/// ([`Self::apply`]) without waiting for it, so a read that hangs delays nothing else.
#[derive(Debug)]
struct DeclarationWatcher {
    path: PathBuf,
    replica_id: String,
    /// The last valid contents announced.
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
    role: RelayRole,
    load: Arc<FrontendLoadSource>,
    joined: MembershipGate,
    declared: DeclaredModels,
    watcher: Option<DeclarationWatcher>,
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

/// What a declaration read means for the tunnels.
enum Applied {
    /// Nothing to do, or done (an invalid file is logged).
    Continue,
    /// The declaration was deleted: withdraw the pool.
    Withdraw,
    /// The role refused the declaration (`RelayRole::set_declaration`), for this reason; the last
    /// good one stays.
    Refused(String),
}

/// Announces a changed declaration (`RelayRole::set_declaration`) and keeps the handler's and the
/// load source's declared models in step; logs an invalid file. The caller logs a refusal.
fn apply_declaration(
    event: DeclarationEvent,
    watcher: &DeclarationWatcher,
    role: &RelayRole,
    declared: &DeclaredModels,
    load: &FrontendLoadSource,
) -> Applied {
    match event {
        DeclarationEvent::Unchanged => Applied::Continue,
        DeclarationEvent::Changed(declaration) => {
            let names: Vec<String> = declaration
                .models
                .iter()
                .map(|model| model.name.clone())
                .collect();
            match role.set_declaration(declaration) {
                Ok(()) => {
                    if names != declared.names() {
                        tracing::info!(models = ?names, "L2 pool declaration changed");
                    }
                    declared.replace(names);
                    load.refresh();
                    role.load_changed();
                }
                Err(error) => return Applied::Refused(error.to_string()),
            }
            Applied::Continue
        }
        DeclarationEvent::Invalid(message) => {
            tracing::warn!(
                path = %watcher.path.display(),
                %message,
                "invalid L2 pool declaration; keeping the last good one"
            );
            Applied::Continue
        }
        DeclarationEvent::Deleted => Applied::Withdraw,
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07): while withdrawn, only a recreated declaration is applied.
/// Handles a declaration read while the role is withdrawn; returns whether the role rejoined. A
/// changed declaration that ends the withdrawal (`RelayRole::would_rejoin`: a higher generation,
/// or any generation after a withdrawal without one, or any valid declaration when the frontend
/// started without one) is announced (`RelayRole::set_declaration` returns the role to serving).
/// Any other changed declaration is logged once per change of the
/// file and not applied: the role keeps the withdrawn one, and a restart reads the file anyway.
/// An invalid file is logged; a deleted one changes nothing (the pool is withdrawn already).
fn apply_while_withdrawn(
    event: DeclarationEvent,
    watcher: &DeclarationWatcher,
    role: &RelayRole,
    declared: &DeclaredModels,
    load: &FrontendLoadSource,
) -> bool {
    let DeclarationEvent::Changed(declaration) = event else {
        apply_declaration(event, watcher, role, declared, load);
        return false;
    };
    let offered = declaration.generation;
    if !role.would_rejoin(offered) {
        tracing::info!(
            generation = ?offered,
            withdrawn_generation = ?role.withdrawn_generation(),
            "L2 pool declaration is back, but not with a higher generation than the withdrawn \
             one; the pool stays withdrawn until a higher generation or a restart"
        );
        return false;
    }
    let applied = apply_declaration(
        DeclarationEvent::Changed(declaration),
        watcher,
        role,
        declared,
        load,
    );
    if let Applied::Refused(reason) = applied {
        tracing::warn!(
            path = %watcher.path.display(),
            generation = ?offered,
            %reason,
            "recreated L2 pool declaration refused; the pool stays withdrawn"
        );
        return false;
    }
    // `set_declaration` applies the same rule under the role's phase lock: the phase decides.
    let rejoined = !matches!(role.phase(), RolePhase::Withdrawn { .. });
    if rejoined {
        tracing::info!(
            generation = ?offered,
            "L2 pool declaration recreated with a higher generation; rejoining Stargate"
        );
    }
    rejoined
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PRL-02 (SRD PRL-02), D-PRL-03 (SRD PRL-03), D-PRL-01 (SRD
// PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): the tunnels, the role's triggers, the declaration watch
// and the membership gate, in one task.
/// Runs the tunnels until the frontend shuts down or [`L2Tunnel::stop`] is called (then: the
/// draining report, then `tunnel_shutdown` and the drain), or until the [`L2Tunnel`] is dropped
/// (`tunnel_shutdown` at once); holds the graceful guard until the tunnels have drained. Before
/// dialing (or reading the discovery seed) it waits for the first model discovery sync
/// ([`hold_for_initial_sync`]); a shutdown during that wait ends the task without dialing. A role
/// without a declaration (the file did not exist at start) begins withdrawn: no tunnel until a
/// valid declaration is read, which joins as a rejoin does.
///
/// When the declaration is deleted it withdraws the pool (`RelayRole::withdraw`) and closes the
/// tunnels. When a Stargate replica refuses the announcement with `pool withdrawn`, the role
/// withdraws on its own and sends `withdraw` on its other streams; the task sees
/// [`RolePhase::Withdrawn`] on the phase watch, waits for those answers without sending
/// (`RelayRole::await_withdrawn`), and closes the tunnels too, unless a declaration read during
/// the wait ended the withdrawal ([`WithdrawnWait::NotWithdrawn`]: the tunnels stay and announce
/// it). Either way the readiness gate opens (the frontend serves direct clients), and the task
/// keeps reading the declaration file: a declaration that ends the withdrawal
/// (`RelayRole::would_rejoin`: a higher generation than the withdrawn one, or any generation
/// after a withdrawal without one, or any valid declaration when the frontend started without
/// one) is applied (`RelayRole::set_declaration`), and the tunnels are
/// dialed again, the readiness gate staying open (D-PRL-02, the embedder steps of pool-link's
/// `control` docs). With discovery, the rejoin waits up to [`REJOIN_LIST_WAIT`] for the seed's
/// fresh list. Any other declaration is not applied and leaves the pool withdrawn (logged once
/// per change of the file). SIGTERM during either wait for Stargate's answers ends it at once;
/// the task then stops while withdrawn, and sends no draining report, since a withdrawn role
/// announces nothing (also when SIGTERM came just after the role withdrew on its own).
async fn run_tunnel(task: TunnelTask) {
    let TunnelTask {
        links,
        role,
        load,
        joined,
        declared,
        mut watcher,
        frontend_shutdown,
        stop_requested,
        tunnel_shutdown,
        mut options,
    } = task;
    let _graceful = options.graceful.take();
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
    let mut membership = role.status_watch();
    let mut refusals = RefusalLog::default();
    let mut phase = role.phase_watch();
    let mut reading: Option<JoinHandle<DeclarationRead>> = None;
    // A rejoin dials the seed's fresh replica list, not the one from before the withdraw.
    let mut fresh_list = false;
    // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): a declaration file that did not
    // exist at start leaves the role without a declaration, withdrawn: no tunnel is dialed until a
    // valid declaration appears (the rejoin loop below reads the file).
    let mut serving = !matches!(role.phase(), RolePhase::Withdrawn { .. });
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
            let withdrawn = loop {
                tokio::select! {
                    () = &mut run => return,
                    () = frontend_shutdown.cancelled() => break false,
                    () = stop_requested.cancelled() => break false,
                    () = tunnel_shutdown.cancelled() => {
                        run.await;
                        return;
                    }
                    // D-PXY-05 (SRD PXY-08, MDL-02): the first membership opens the readiness gate.
                    status = membership.changed() => {
                        refusals.observe(&status);
                        if any_member(&status) {
                            joined.open();
                        }
                    }
                    // D-PRL-02 (SRD PRL-02, DSC-07): a Stargate replica refused the pool as
                    // withdrawn (a sibling replica withdrew it first); the role withdrew on its own
                    // and sent `withdraw` on its other streams. Handled as a deletion: wait for
                    // those answers (`RelayRole::await_withdrawn` sends nothing), then close the
                    // tunnels and keep reading the declaration file. A recreated declaration read
                    // during the wait rejoins on the open streams instead, and the tunnels stay.
                    now = phase.changed() => {
                        let RolePhase::Withdrawn { reason, generation } = now else { continue };
                        tracing::warn!(
                            %reason,
                            ?generation,
                            "a Stargate replica refuses this pool as withdrawn; closing the \
                             L2 tunnels until the declaration comes back with a higher \
                             generation; the frontend keeps serving direct HTTP clients"
                        );
                        // D-PXY-05 (SRD PXY-08): as after a withdraw, the frontend is ready for its
                        // direct clients: there is no membership left to wait for.
                        joined.open();
                        let wait = role.await_withdrawn(options.withdraw_timeout);
                        tokio::pin!(wait);
                        let waited = loop {
                            tokio::select! {
                                // Once a read below rejoined the role, the wait (then
                                // `NotWithdrawn`) ends before another read is handled here: the
                                // main loop applies later reads as usual, a deletion included.
                                biased;
                                () = &mut run => return,
                                waited = &mut wait => break Some(waited),
                                () = frontend_shutdown.cancelled() => break None,
                                () = stop_requested.cancelled() => break None,
                                _ = declaration_poll.tick(),
                                    if watcher.is_some() && reading.is_none() =>
                                {
                                    reading = watcher.as_ref().map(DeclarationWatcher::start_read);
                                }
                                read = read_done(&mut reading) => {
                                    reading = None;
                                    let Some(watcher) = watcher.as_mut() else { continue };
                                    let event = watcher.apply(read);
                                    // A recreated declaration ends the wait with `NotWithdrawn`.
                                    apply_while_withdrawn(event, watcher, &role, &declared, &load);
                                }
                            }
                        };
                        if waited == Some(WithdrawnWait::NotWithdrawn) {
                            tracing::info!(
                                "the L2 pool rejoined during the withdrawal; keeping the L2 tunnels"
                            );
                            continue;
                        }
                        break true;
                    }
                    // D-PXY-05 (SRD PXY-08): a model update reaches Stargate at once.
                    () = notified(model_updates.as_deref()) => {
                        load.refresh();
                        role.load_changed();
                    }
                    // D-PRL-03 (SRD PRL-03, PRL-10): counter and readiness changes, one snapshot
                    // per tick, and the role woken only when the shares changed.
                    _ = load_tick.tick() => {
                        if load.refresh() {
                            role.load_changed();
                        }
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
                        let applied = apply_declaration(event, watcher, &role, &declared, &load);
                        if let Applied::Refused(reason) = &applied {
                            tracing::warn!(
                                path = %watcher.path.display(),
                                %reason,
                                "L2 pool declaration refused; keeping the last good one"
                            );
                        }
                        if let Applied::Withdraw = applied {
                            // D-PRL-02 (SRD PRL-02, DSC-07): the pool's declaration is gone.
                            tracing::warn!(
                                path = %watcher.path.display(),
                                generation = ?role.declaration().generation,
                                "L2 pool declaration deleted; withdrawing the pool and closing the \
                                 L2 tunnels; the frontend keeps serving direct HTTP clients"
                            );
                            // D-PXY-05 (SRD PXY-08): after a withdraw the frontend is ready for its
                            // direct clients, joined or not.
                            joined.open();
                            let withdraw =
                                role.withdraw("pool declaration deleted", options.withdraw_timeout);
                            tokio::pin!(withdraw);
                            // SIGTERM only ends the wait for Stargate's answer sooner; the role is
                            // withdrawn already, and the task then stops while withdrawn.
                            tokio::select! {
                                () = &mut run => return,
                                _ = &mut withdraw => {}
                                () = frontend_shutdown.cancelled() => {}
                                () = stop_requested.cancelled() => {}
                            }
                            break true;
                        }
                    }
                }
            };

            if !withdrawn {
                // D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09, MDL-09): report draining while the
                // tunnels still serve, and wait for Stargate's answer (bounded), then drain them.
                // Nothing else cancels the tunnels before this report is answered or its bound
                // passed.
                tracing::info!(
                    "L2 pool proxy shutting down; reporting draining, then draining the tunnels"
                );
                // The accounting changes during the drain: every stream reads it fresh from now on.
                load.uncache();
                // D-PRL-02 (SRD PRL-02, DSC-07): a role that withdrew on its own (a `pool
                // withdrawn` refusal) just before the shutdown announces nothing: there is no
                // report to wait for.
                if !matches!(role.phase(), RolePhase::Withdrawn { .. }) {
                    let report = role.report_replica_draining(options.draining_report_timeout);
                    tokio::pin!(report);
                    tokio::select! {
                        () = &mut run => return,
                        () = tunnel_shutdown.cancelled() => {}
                        answered = &mut report => {
                            if !answered {
                                tracing::warn!(
                                    timeout_ms = options.draining_report_timeout.as_millis() as u64,
                                    "not every Stargate replica answered the draining \
                                     report in time"
                                );
                            }
                        }
                    }
                }
                session.cancel();
                run.await;
                return;
            }

            // Withdrawn: close the tunnels, and keep reading the declaration file.
            load.uncache();
            session.cancel();
            run.await;
        }
        // D-PRL-02 (SRD PRL-02, DSC-07): a recreated declaration (a higher generation), or the
        // first one, rejoins.
        let rejoin = loop {
            tokio::select! {
                () = frontend_shutdown.cancelled() => break false,
                () = stop_requested.cancelled() => break false,
                () = tunnel_shutdown.cancelled() => break false,
                _ = declaration_poll.tick(), if watcher.is_some() && reading.is_none() => {
                    reading = watcher.as_ref().map(DeclarationWatcher::start_read);
                }
                read = read_done(&mut reading) => {
                    reading = None;
                    let Some(watcher) = watcher.as_mut() else { continue };
                    let event = watcher.apply(read);
                    // Once per change of the file: an unchanged file is not reported again.
                    if apply_while_withdrawn(event, watcher, &role, &declared, &load) {
                        break true;
                    }
                }
            }
        };
        if !rejoin {
            return;
        }
        // D-PXY-05 (SRD PXY-08, MDL-02): the gate stays open: the frontend kept serving direct
        // clients through the withdrawal, and every replica rejoins at once.
        load.refresh();
        fresh_list = true;
        serving = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn not_member(reason: &str) -> MemberState {
        MemberState::NotMember {
            reason: reason.to_owned(),
        }
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a refusal is logged on its first appearance and on every
    // change of reason, never again while it stands (through `Joining` on a redial too), and
    // again after the replica was a member.
    #[test]
    fn refusals_are_logged_once_per_change_of_reason() {
        let mut log = RefusalLog::default();
        let logged = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            pairs
                .iter()
                .map(|(id, reason)| ((*id).to_owned(), (*reason).to_owned()))
                .collect()
        };
        let mut status = BTreeMap::from([
            ("sg-a".to_owned(), not_member("authentication failed")),
            ("sg-b".to_owned(), MemberState::Joining),
        ]);
        assert_eq!(
            log.observe(&status),
            logged(&[("sg-a", "authentication failed")])
        );
        assert!(log.observe(&status).is_empty(), "not again on a retry");
        // A redial passes through `Joining` and is refused alike: not again either.
        status.insert("sg-a".to_owned(), MemberState::Joining);
        assert!(log.observe(&status).is_empty());
        status.insert("sg-a".to_owned(), MemberState::Unresponsive);
        assert!(log.observe(&status).is_empty());
        status.insert("sg-a".to_owned(), not_member("authentication failed"));
        assert!(log.observe(&status).is_empty(), "not again after a redial");

        status.insert("sg-b".to_owned(), not_member("Stargate is going away"));
        assert_eq!(
            log.observe(&status),
            logged(&[("sg-b", "Stargate is going away")])
        );
        status.insert(
            "sg-a".to_owned(),
            not_member("identity lacks the publish right"),
        );
        assert_eq!(
            log.observe(&status),
            logged(&[("sg-a", "identity lacks the publish right")])
        );

        // A member again, then the same refusal: logged again.
        status.insert("sg-a".to_owned(), MemberState::Member);
        assert!(log.observe(&status).is_empty());
        status.insert(
            "sg-a".to_owned(),
            not_member("identity lacks the publish right"),
        );
        assert_eq!(
            log.observe(&status),
            logged(&[("sg-a", "identity lacks the publish right")])
        );
        status.clear();
        assert!(log.observe(&status).is_empty());
        assert!(
            log.logged.is_empty(),
            "replicas that are gone are forgotten"
        );
    }
}
