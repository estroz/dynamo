// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One tunnel per listed Stargate replica (SDD 3.7, D-DSC-03, D-DSC-04; SDD 3.3, D-SG-21; SDD
//! 3.5, D-PXY-01).
//!
//! New: Pylon registered over gRPC with each Stargate its watch listed and followed the tunnel
//! target the registration ack named (`pylon-lib/src/registration/discovery.rs`,
//! `reverse_tunnel.rs`); an L2 pool proxy dials every listed replica directly, at its
//! `ingress_address` with SNI `sni_name`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::watch;
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::client::{
    Backoff, ReplicaEnd, ReplicaStatus, ReplicaTarget, TunnelClient, TunnelHandler,
};
use crate::control::{REFUSAL_NOT_AUTHORIZED, refusal_code};
use crate::discovery::follow::{DiscoveryStatus, ReplicaListWatch};
use crate::discovery::list::{Replica, ReplicaKey, ReplicaList, ReplicaState};

/// The name the replica-list seed has in the control hook's status
/// ([`crate::relay::Relay::status`]) while it refuses the relay's credential
/// ([`TunnelSet::run`]). Not a Stargate ID (those have no space), so it never takes a listed
/// replica's entry.
pub const SEED_STATUS_KEY: &str = "replica-list seed";

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09): which seed failures refuse the pool.
/// The seed's standing credential refusal after `status`, given the one before (`standing`): a
/// reason the refusal codes read as `not_authorized` (`UNAUTHENTICATED`, `PERMISSION_DENIED`)
/// stands until the seed answers again (`Live`); an outage or a reconnect changes nothing.
fn seed_credential_refusal(status: &DiscoveryStatus, standing: Option<String>) -> Option<String> {
    match status {
        DiscoveryStatus::Unavailable { reason, .. } | DiscoveryStatus::Refused { reason, .. }
            if refusal_code(reason) == REFUSAL_NOT_AUTHORIZED =>
        {
            Some(reason.clone())
        }
        DiscoveryStatus::Live { .. } => None,
        _ => standing,
    }
}

/// Default time a replica that sent `goAway` is not redialed while the list still shows it
/// serving (see [`TunnelSet::with_go_away_hold`]).
pub const DEFAULT_GO_AWAY_HOLD: Duration = Duration::from_secs(30);

/// What the [`TunnelSet`] does about one listed replica.
///
/// Non-exhaustive: later states are additive.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TunnelState {
    /// A tunnel runs; its own status (connected, or retrying with backoff).
    Running(ReplicaStatus),
    /// The tunnel drains: the replica left the list, turned `DRAINING`, or its address
    /// changed (then it is dialed again at the new address once the drain is done).
    Stopping,
    /// Stargate sent `goAway` (D-SG-21): the replica is not dialed again until the list shows it
    /// draining and then serving again, or leaves and comes back, or the hold passes with the
    /// list still showing it serving.
    GoneAway,
    /// Listed but not dialed: `DRAINING`, or no address to dial.
    NotDialed {
        /// Why.
        reason: String,
    },
    /// The replica's tunnel ended abnormally (its task panicked, or it returned while the
    /// replica was still wanted); it is started again after a backoff.
    Restarting {
        /// Time left before the restart.
        restart_in: Duration,
        /// Why the tunnel ended (the panic message, for a panic).
        reason: String,
    },
}

#[derive(Debug)]
enum Phase {
    /// Nothing runs; the next reconciliation decides.
    Idle,
    NotDialed(String),
    Running {
        generation: u64,
        target: ReplicaTarget,
        stop: CancellationToken,
        status: watch::Receiver<ReplicaStatus>,
        /// When the tunnel task started, for the restart backoff's reset.
        started: Instant,
    },
    Stopping {
        generation: u64,
    },
    GoneAway {
        until: Instant,
        seen_draining: bool,
    },
    Restarting {
        until: Instant,
        reason: String,
    },
}

/// How a tunnel task ended.
#[derive(Debug)]
enum TunnelEnd {
    /// `ReplicaTunnel::run` returned.
    Returned(ReplicaEnd),
    /// The task panicked, with the panic message.
    Panicked(String),
}

/// The running tunnels' tasks, with the replica and generation each one serves.
#[derive(Default)]
struct Tunnels {
    set: JoinSet<ReplicaEnd>,
    running: HashMap<tokio::task::Id, (ReplicaKey, u64)>,
}

impl Tunnels {
    fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// The next tunnel task that ended, and how.
    async fn join_next(&mut self) -> Option<(ReplicaKey, u64, TunnelEnd)> {
        loop {
            let (id, end) = match self.set.join_next_with_id().await? {
                Ok((id, end)) => (id, TunnelEnd::Returned(end)),
                Err(error) => {
                    let id = error.id();
                    let end = match error.try_into_panic() {
                        Ok(payload) => TunnelEnd::Panicked(panic_message(payload.as_ref())),
                        // Cancelled: only when the set itself is dropped.
                        Err(_) => TunnelEnd::Returned(ReplicaEnd::Shutdown),
                    };
                    (id, end)
                }
            };
            if let Some((key, generation)) = self.running.remove(&id) {
                return Some((key, generation, end));
            }
        }
    }
}

/// The message of a panic payload (`panic!` with a literal or a formatted message).
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_owned())
}

/// What a reconciliation does with one slot.
enum Action {
    Keep,
    Stopped(u64),
    SeenDraining,
    Decide,
}

#[derive(Debug)]
struct Slot {
    replica: Replica,
    phase: Phase,
    /// Restarts after abnormal ends: the client's backoff schedule, per replica.
    restarts: Backoff,
}

// D-DSC-03 (SRD PRL-05, RES-07): dial every listed replica, drop removed ones.
/// One [`crate::client::ReplicaTunnel`] per listed replica that is not `DRAINING`, kept in step
/// with a [`crate::discovery::Discovery`] list.
///
/// Every tunnel comes from one [`TunnelClient`], so all of them share its token provider, its
/// control-stream hook (the relay's; a pool proxy has none) and its `ConnectedStargates`
/// registry: each control stream announces every Stargate replica the relay is connected to
/// (D-DSC-05).
///
/// Building it starts nothing (D-PXY-13); [`Self::run`] does the work. Cheap to clone; clones
/// share the status.
pub struct TunnelSet<H> {
    client: TunnelClient<H>,
    list: ReplicaListWatch,
    go_away_hold: Duration,
    slots: Arc<Mutex<BTreeMap<ReplicaKey, Slot>>>,
}

impl<H> Clone for TunnelSet<H> {
    fn clone(&self) -> Self {
        Self {
            client: self.client.clone(),
            list: self.list.clone(),
            go_away_hold: self.go_away_hold,
            slots: self.slots.clone(),
        }
    }
}

impl<H> fmt::Debug for TunnelSet<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TunnelSet")
            .field("go_away_hold", &self.go_away_hold)
            .field("replicas", &self.lock().len())
            .finish_non_exhaustive()
    }
}

impl<H> TunnelSet<H> {
    fn lock(&self) -> MutexGuard<'_, BTreeMap<ReplicaKey, Slot>> {
        self.slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// What is done about each listed replica, and about replicas that left the list and are
    /// still draining.
    pub fn status(&self) -> BTreeMap<ReplicaKey, TunnelState> {
        self.lock()
            .iter()
            .filter_map(|(key, slot)| {
                let state = match &slot.phase {
                    Phase::Idle => return None,
                    Phase::NotDialed(reason) => TunnelState::NotDialed {
                        reason: reason.clone(),
                    },
                    Phase::Running { status, .. } => TunnelState::Running(status.borrow().clone()),
                    Phase::Stopping { .. } => TunnelState::Stopping,
                    Phase::GoneAway { .. } => TunnelState::GoneAway,
                    Phase::Restarting { until, reason } => TunnelState::Restarting {
                        restart_in: until.saturating_duration_since(Instant::now()),
                        reason: reason.clone(),
                    },
                };
                Some((key.clone(), state))
            })
            .collect()
    }
}

impl<H: TunnelHandler> TunnelSet<H> {
    /// Tunnels from `client` to the replicas `list` holds.
    pub fn new(client: TunnelClient<H>, list: ReplicaListWatch) -> Self {
        Self {
            client,
            list,
            go_away_hold: DEFAULT_GO_AWAY_HOLD,
            slots: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    // D-SG-21 (SRD RES-08, DSC-03): after goAway the list decides, within a bound.
    /// How long a replica that sent `goAway` stays undialed while the list still shows it
    /// serving (default 30 s). Stargate marks itself `DRAINING` in the list before it sends
    /// `goAway`, but the list reaches the pool through the seed later than `goAway` does; the
    /// hold covers that gap and is cut short by what the list shows.
    pub fn with_go_away_hold(mut self, hold: Duration) -> Self {
        self.go_away_hold = hold;
        self
    }

    // D-DSC-03 (SRD PRL-05, RES-07), D-DSC-04 (SRD DSC-09, RES-03): follow the list until
    // shutdown; a list that stops changing changes nothing.
    /// Keeps one tunnel per dialable listed replica until `shutdown` is cancelled, then drains
    /// every tunnel and returns once all have ended.
    ///
    /// - A replica that appears in the list (in any state but `DRAINING`, `WARMING` included)
    ///   is dialed at once, at its `ingress_address` with SNI `sni_name`; an unreachable one is
    ///   retried with the client's jittered backoff (D-PXY-01).
    /// - A replica that leaves the list, or turns `DRAINING`, has its tunnel drained: no new
    ///   request streams, in-flight ones finish, then the control stream ends.
    /// - A replica whose address changes is drained, then dialed at the new address.
    /// - After `goAway` the tunnel is not redialed: see [`TunnelState::GoneAway`].
    /// - A tunnel that ends abnormally while its replica is still wanted (its task panicked, or
    ///   its `run` returned without being stopped) is started again after a per-replica backoff
    ///   ([`TunnelState::Restarting`]): the client's [`crate::client::BackoffConfig`], jittered,
    ///   from `initial` (1 s) doubling to `max` (30 s), reset once a tunnel ran for
    ///   `reset_after` (60 s). So a fault that ends every tunnel at once is not redialed in a
    ///   tight loop. Each restart is logged once at `warn` with the reason (the panic message).
    /// - The list's outages change nothing: tunnels follow its contents only (D-DSC-04).
    ///
    /// When a replica's tunnel ends for good, the control hook forgets it
    /// ([`crate::client::ControlStreamHook::forget`]), so the relay's status keeps no entry for a
    /// replica that is gone.
    ///
    /// A tunnel whose handshake Stargate refuses is reported to the control hook under the
    /// replica's listed ID ([`crate::client::ReplicaTunnel::listed_as`]). So is the seed, under
    /// [`SEED_STATUS_KEY`], while it refuses the pool's credential (`UNAUTHENTICATED` or
    /// `PERMISSION_DENIED`, the refusal code `not_authorized`) and the replica list is empty:
    /// with a token Stargate does not accept, the seed refuses first and no replica is ever
    /// listed, so this is the only status that says why (D-DEP-12). Once any replica is listed,
    /// the seed's entry goes, refusing or not: the listed replicas' own entries say what they make
    /// of this replica, and the seed is no Stargate replica to be covered (an operator would
    /// count it in coverage while the tunnels serve). The refusal itself stays on the follower's
    /// status ([`crate::discovery::Discovery::status`]) and in its log. The entry also goes when
    /// the seed answers again, or when the set stops; a seed outage neither adds nor removes it.
    pub async fn run(&self, shutdown: CancellationToken) {
        let mut list = self.list.clone();
        list.mark_changed();
        let mut seed = self.list.status();
        seed.mark_changed();
        let mut seed_open = true;
        // The seed's standing credential refusal, and the one reported to the control hook.
        let mut seed_refusal: Option<String> = None;
        let mut seed_reported: Option<String> = None;
        let mut tunnels = Tunnels::default();
        let mut generation = 0u64;
        let mut list_open = true;
        let mut current = ReplicaList::default();
        loop {
            if list_open {
                current = list.borrow_and_update();
            }
            self.report_seed(seed_refusal.as_deref(), &current, &mut seed_reported);
            let next_release = self.reconcile(&current, &mut tunnels, &mut generation, &shutdown);
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                Some((key, ended, end)) = tunnels.join_next(), if !tunnels.is_empty() => {
                    self.on_end(&key, ended, end, &current, shutdown.is_cancelled());
                }
                changed = list.changed(), if list_open => {
                    if changed.is_none() {
                        // The follower is gone: keep the tunnels as they are (D-DSC-04).
                        list_open = false;
                    }
                }
                changed = seed.changed(), if seed_open => {
                    if changed.is_err() {
                        seed_open = false;
                    } else {
                        let status = seed.borrow_and_update().clone();
                        seed_refusal = seed_credential_refusal(&status, seed_refusal);
                    }
                }
                () = sleep_until_or_pending(next_release) => {}
            }
        }
        // Every tunnel's stop token is a child of `shutdown`: they all drain now.
        while let Some((key, ended_generation, end)) = tunnels.join_next().await {
            self.on_end(&key, ended_generation, end, &ReplicaList::default(), true);
        }
        self.report_seed(None, &ReplicaList::default(), &mut seed_reported);
        self.lock().clear();
    }

    // D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09): the seed's verdict on the pool's
    // credential, in the relay's status only while it is the only verdict there is.
    /// Brings the seed's entry in the control hook's status in line: reported, with `refusal`,
    /// while the seed refuses the pool's credential and `list` is empty; otherwise forgotten.
    /// `reported` is what the hook holds.
    fn report_seed(
        &self,
        refusal: Option<&str>,
        list: &ReplicaList,
        reported: &mut Option<String>,
    ) {
        let Some(hook) = &self.client.control else {
            return;
        };
        match refusal.filter(|_| list.is_empty()) {
            Some(reason) if reported.as_deref() != Some(reason) => {
                hook.refused(SEED_STATUS_KEY, reason);
                *reported = Some(reason.to_owned());
            }
            Some(_) => {}
            None => {
                if reported.take().is_some() {
                    hook.forget(SEED_STATUS_KEY);
                }
            }
        }
    }

    /// Brings the tunnels in line with `list`; returns when the next `goAway` hold or restart
    /// backoff ends.
    fn reconcile(
        &self,
        list: &ReplicaList,
        tunnels: &mut Tunnels,
        generation: &mut u64,
        shutdown: &CancellationToken,
    ) -> Option<Instant> {
        let now = Instant::now();
        let mut slots = self.lock();
        // D-DSC-01 (SRD DSC-01): one tunnel per replica ID; a replica already served keeps it.
        let mut owners: BTreeMap<String, ReplicaKey> = BTreeMap::new();
        for (key, slot) in slots.iter() {
            if matches!(
                slot.phase,
                Phase::Running { .. }
                    | Phase::Stopping { .. }
                    | Phase::GoneAway { .. }
                    | Phase::Restarting { .. }
            ) {
                owners.entry(key.id.clone()).or_insert_with(|| key.clone());
            }
        }
        for replica in list.replicas() {
            let slot = slots.entry(replica.key.clone()).or_insert_with(|| Slot {
                replica: replica.clone(),
                phase: Phase::Idle,
                restarts: Backoff::new(self.client.config().backoff.clone()),
            });
            slot.replica = replica.clone();
            let wanted = replica.state.accepts_tunnels();
            let target = replica.target();
            let action = match &slot.phase {
                Phase::Idle | Phase::NotDialed(_) => Action::Decide,
                Phase::Running {
                    target: running,
                    stop,
                    generation,
                    ..
                } => {
                    if wanted && target.as_ref() == Some(running) {
                        Action::Keep
                    } else {
                        stop.cancel();
                        Action::Stopped(*generation)
                    }
                }
                Phase::Stopping { .. } => Action::Keep,
                Phase::GoneAway {
                    until,
                    seen_draining,
                } => {
                    if !wanted {
                        Action::SeenDraining
                    } else if !*seen_draining && now < *until {
                        Action::Keep
                    } else {
                        Action::Decide
                    }
                }
                // D-DSC-03 (SRD RES-07): an abnormal end is restarted after its backoff.
                Phase::Restarting { until, .. } => {
                    if wanted && now < *until {
                        Action::Keep
                    } else {
                        Action::Decide
                    }
                }
            };
            match action {
                Action::Keep => continue,
                Action::Stopped(generation) => {
                    info!(
                        replica = %replica.key,
                        state = ?replica.state,
                        "draining the tunnel to a Stargate replica that is draining or moved"
                    );
                    slot.phase = Phase::Stopping { generation };
                    continue;
                }
                Action::SeenDraining => {
                    if let Phase::GoneAway { seen_draining, .. } = &mut slot.phase {
                        *seen_draining = true;
                    }
                    continue;
                }
                Action::Decide => {}
            }
            let owner = owners
                .get(&replica.key.id)
                .filter(|owner| **owner != replica.key);
            slot.phase = match (wanted, target, owner) {
                (false, _, _) => Phase::NotDialed("the replica is draining".to_owned()),
                (true, None, _) => {
                    Phase::NotDialed("the list gives no ingress address for it".to_owned())
                }
                (true, Some(_), Some(owner)) => {
                    let reason = format!(
                        "its ID is also listed for region {:?}, whose replica is dialed; replica \
                         IDs must be unique across the environment",
                        owner.region
                    );
                    if !matches!(&slot.phase, Phase::NotDialed(was) if *was == reason) {
                        warn!(
                            replica = %replica.key,
                            %reason,
                            "not dialing a listed Stargate replica"
                        );
                    }
                    Phase::NotDialed(reason)
                }
                (true, Some(target), None) => {
                    owners.insert(replica.key.id.clone(), replica.key.clone());
                    self.start(replica, target, tunnels, generation, shutdown)
                }
            };
        }
        slots.retain(|key, slot| {
            if list.get(key).is_some() {
                return true;
            }
            match &slot.phase {
                Phase::Running {
                    stop, generation, ..
                } => {
                    info!(
                        replica = %key,
                        "draining the tunnel to a Stargate replica that left the list"
                    );
                    stop.cancel();
                    slot.phase = Phase::Stopping {
                        generation: *generation,
                    };
                    true
                }
                Phase::Stopping { .. } => true,
                Phase::Idle
                | Phase::NotDialed(_)
                | Phase::GoneAway { .. }
                | Phase::Restarting { .. } => false,
            }
        });
        slots
            .values()
            .filter_map(|slot| match slot.phase {
                Phase::GoneAway {
                    until,
                    seen_draining: false,
                }
                | Phase::Restarting { until, .. } => Some(until),
                _ => None,
            })
            .min()
    }

    fn start(
        &self,
        replica: &Replica,
        target: ReplicaTarget,
        tunnels: &mut Tunnels,
        generation: &mut u64,
        shutdown: &CancellationToken,
    ) -> Phase {
        let (tunnel, status) = match self.client.replica(target.clone()) {
            Ok(created) => created,
            Err(error) => {
                warn!(replica = %replica.key, %error, "cannot dial a listed Stargate replica");
                return Phase::NotDialed(error.to_string());
            }
        };
        *generation += 1;
        let key = replica.key.clone();
        let this_generation = *generation;
        let stop = shutdown.child_token();
        let tunnel = tunnel.stop_after_go_away().listed_as(key.id.clone());
        let run_until = stop.clone();
        info!(
            replica = %key,
            state = ?replica.state,
            dial_addr = %target.dial_addr,
            server_name = %target.server_name,
            "dialing a listed Stargate replica"
        );
        let task = tunnels.set.spawn(tunnel.run(run_until));
        tunnels.running.insert(task.id(), (key, this_generation));
        Phase::Running {
            generation: this_generation,
            target,
            stop,
            status,
            started: Instant::now(),
        }
    }

    /// A tunnel task ended. `shutting_down`: the whole set stops, so nothing restarts.
    fn on_end(
        &self,
        key: &ReplicaKey,
        ended: u64,
        end: TunnelEnd,
        list: &ReplicaList,
        shutting_down: bool,
    ) {
        let mut slots = self.lock();
        let Some(slot) = slots.get_mut(key) else {
            return;
        };
        let (current, started) = match slot.phase {
            Phase::Running {
                generation,
                started,
                ..
            } => (generation, Some(started)),
            Phase::Stopping { generation } => (generation, None),
            _ => return,
        };
        if current != ended {
            return;
        }
        slot.phase = match (started, end) {
            (Some(_), TunnelEnd::Returned(ReplicaEnd::GoneAway)) => {
                info!(
                    replica = %key,
                    "Stargate replica went away; the replica list decides when to dial it again"
                );
                Phase::GoneAway {
                    until: Instant::now() + self.go_away_hold,
                    seen_draining: list
                        .get(key)
                        .is_some_and(|replica| replica.state == ReplicaState::Draining),
                }
            }
            // D-DSC-03 (SRD PRL-05, RES-07), D-PXY-01 (SRD RES-07): a tunnel that ended while
            // still wanted is restarted after a backoff, never in a tight loop.
            (Some(started), end) if !shutting_down => {
                let reason = match end {
                    TunnelEnd::Panicked(message) => format!("the tunnel task panicked: {message}"),
                    TunnelEnd::Returned(_) => {
                        "the tunnel task returned while the replica was still wanted".to_owned()
                    }
                };
                if started.elapsed() >= self.client.config().backoff.reset_after {
                    slot.restarts.reset();
                }
                let attempt = slot.restarts.failures() + 1;
                let delay = slot.restarts.next_delay();
                warn!(
                    replica = %key,
                    %reason,
                    attempt,
                    restart_in_ms = delay.as_millis() as u64,
                    "a replica tunnel ended abnormally; restarting it after a backoff"
                );
                Phase::Restarting {
                    until: Instant::now() + delay,
                    reason,
                }
            }
            (_, TunnelEnd::Panicked(message)) => {
                warn!(replica = %key, panic = %message, "a stopping replica tunnel task panicked");
                Phase::Idle
            }
            (_, TunnelEnd::Returned(_)) => Phase::Idle,
        };
    }
}

async fn sleep_until_or_pending(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}
