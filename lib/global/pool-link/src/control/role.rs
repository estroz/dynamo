// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`RelayRole`]: the relay role's handle, its inputs and its lifecycle calls (SDD 3.6, D-PRL-01
//! to D-PRL-05; SDD 4.7, D-SEC-03; SDD 3.7, D-DSC-05; SDD 3.4, D-SG-23 and SDD 3.5, D-PXY-06 for
//! the pool's drain).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use tokio::sync::watch;
use tracing::info;

use crate::auth::TokenProvider;
use crate::client::{ConnectedStargates, ControlContext, ControlStreamHook};
use crate::control::session::run_session;
use crate::control::{PoolDeclaration, RelayError};
use crate::names::BackendKind;
use crate::state::PoolShare;
use crate::wire::control::Drain;

// D-PRL-05 (SRD PRL-07, PRL-09): the proxy's own accounting is the load every kind reports.
/// Where the relay role reads this replica's load: its own accounting (D-PXY-04), plus engine
/// metrics when the proxy has them, as one [`PoolShare`] per model (D-PRL-08).
///
/// Implementations read in-process counters and return at once (SRD PRL-10): the role calls
/// [`Self::shares`] on every control stream after each coalescing window and heartbeat. Each
/// share should fill `stats.queue_size`, `stats.queued_input_size` and
/// `stats.num_running_queries`: Stargate does not offer a model without them. Values the proxy
/// does not know stay `None` (SRD SEL-04). A declared model without a share is published with
/// every value unknown. Shares for models the pool does not declare are not sent.
///
/// Call [`RelayRole::load_changed`] when the accounting changes, for change-driven publication;
/// without it the role still publishes changes at every heartbeat.
pub trait LoadSource: Send + Sync + 'static {
    /// This replica's current share of each model it serves.
    fn shares(&self) -> Vec<PoolShare>;
}

/// The wall clock the role reads to schedule `tokenRefresh`. Tests replace it to control when a
/// token is due; [`SystemClock`] is the default.
pub trait WallClock: Send + Sync + 'static {
    /// The current wall-clock time.
    fn now(&self) -> SystemTime;
}

/// [`WallClock`] reading [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl WallClock for SystemClock {
    fn now(&self) -> SystemTime {
        SystemTime::now()
    }
}

// D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): change-driven, coalesced, with a heartbeat.
/// Timing of the relay role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayTiming {
    /// Least time between `stateUpdate`s triggered by load changes (D-PRL-03: 10 ms, Pylon's
    /// `--stats-update-coalesce-ms` default). The first change after a quiet period is sent at
    /// once; changes within the window after an update are sent together when it ends.
    pub coalesce: Duration,
    /// Heartbeat interval when the handshake ack names none (D-PRL-03: 1 s). The ack's
    /// `heartbeatMs` wins when present.
    pub default_heartbeat: Duration,
    /// How long to wait before offering a `tokenRefresh` again (default 5 s): when the token
    /// is due for refresh but the provider still returns the presented one (not rotated yet),
    /// or when Stargate refused the refresh. Retries stop when the presented token expires.
    pub token_retry: Duration,
    /// Bound on writing one control frame; a write that takes longer ends the control stream
    /// and drains its tunnel.
    pub write_timeout: Duration,
    /// Least time without any ack, while frames wait for one, after which Stargate counts as
    /// unresponsive: the control stream ends and its tunnel drains. The bound used is the larger
    /// of this and three heartbeat intervals (default 15 s).
    pub unresponsive_after: Duration,
    /// First delay before announcing again after Stargate refused a `poolHello` for a reason
    /// that invites a retry (default 1 s); it doubles, with jitter, up to
    /// [`Self::hello_retry_max`].
    pub hello_retry_initial: Duration,
    /// Largest delay between such retries (default 30 s).
    pub hello_retry_max: Duration,
}

impl Default for RelayTiming {
    fn default() -> Self {
        Self {
            coalesce: Duration::from_millis(10),
            default_heartbeat: Duration::from_secs(1),
            token_retry: Duration::from_secs(5),
            write_timeout: Duration::from_secs(10),
            unresponsive_after: Duration::from_secs(15),
            hello_retry_initial: Duration::from_secs(1),
            hello_retry_max: Duration::from_secs(30),
        }
    }
}

impl RelayTiming {
    fn validate(&self) -> Result<(), RelayError> {
        if self.coalesce.is_zero()
            || self.default_heartbeat.is_zero()
            || self.token_retry.is_zero()
            || self.write_timeout.is_zero()
            || self.unresponsive_after.is_zero()
            || self.hello_retry_initial.is_zero()
        {
            return Err(RelayError::InvalidTiming(
                "every relay timing must be non-zero".to_owned(),
            ));
        }
        if self.hello_retry_initial > self.hello_retry_max {
            return Err(RelayError::InvalidTiming(
                "hello_retry_initial must not exceed hello_retry_max".to_owned(),
            ));
        }
        Ok(())
    }
}

// D-PRL-02 (SRD PRL-02, DSC-07): the role's lifecycle; a withdrawal ends only for a newer
// declaration generation.
/// Where the relay role is in its life. A replica that drains does not return to serving. A
/// withdrawn pool is announced again only when a declaration with a higher generation arrives
/// ([`RelayRole::set_declaration`]; any generation is higher than none), back to serving, or to
/// draining if the replica drains; without generations on either side it stays withdrawn until
/// the process restarts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RolePhase {
    /// Announcing the pool and publishing state.
    Serving,
    /// This replica is shutting down: every model is reported as draining
    /// ([`RelayRole::report_replica_draining`]). The pool itself is not drained: that is
    /// Stargate's, top-down ([`RelayRole::pool_drain`]).
    ReplicaDraining,
    /// The pool's declaration was deleted, and nothing more is announced until a declaration
    /// with a generation above `generation` arrives. Either this replica read the deletion and
    /// sent `withdraw` on every stream ([`RelayRole::withdraw`]), or a Stargate replica refused
    /// its announcement with `pool withdrawn` (a sibling replica withdrew the pool first, and
    /// that Stargate replica holds its tombstone): the role then withdraws at the tombstone's
    /// generation and sends `withdraw` at it on its other streams, so Stargate replicas without
    /// the tombstone (restarted or new ones) get it too. The embedder handles both alike: it
    /// closes its tunnels. A role built without a declaration
    /// ([`RelayRole::builder_undeclared`]) also starts here, until its first declaration.
    Withdrawn {
        /// The reason sent in `withdraw`, or Stargate's refusal (`pool withdrawn at generation
        /// N`, or `pool withdrawn without a generation after this replica started`).
        reason: String,
        /// Generation of the withdrawn declaration (D-PRL-02): the one sent in `withdraw`, or
        /// the tombstone's from Stargate's refusal (the refused `poolHello`'s when the refusal
        /// names none). `None` when it had none: then a declaration with any generation rejoins,
        /// and without one only a restart ends the withdrawal. Also `None` for a role built
        /// without a declaration ([`RelayRole::builder_undeclared`], reason [`NO_DECLARATION`]),
        /// which any valid declaration ends.
        generation: Option<u64>,
    },
}

// D-PXY-05 (SRD PXY-08, MDL-02), D-PRL-01 (SRD PRL-01): whether a Stargate replica routes to this
// replica, for readiness and metrics.
/// What a Stargate replica makes of this pool proxy replica, as its control stream last showed
/// ([`RelayRole::status`]).
///
/// The status is keyed by Stargate ID alone, as `ConnectedStargates` and Stargate's coverage are:
/// IDs are unique across the environment (D-DSC-01). Two tunnels to replicas sharing an ID (a
/// misconfiguration) would share one entry; the discovery tunnel set dials only one replica per
/// ID for that reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemberState {
    /// `poolHello` sent, not answered yet.
    Joining,
    /// Stargate accepted the announcement: it routes to this replica.
    Member,
    /// Stargate does not count this replica as a member. `reason` is its refusal, why the
    /// control stream ended, or `pool withdrawn` once Stargate answered the `withdraw`
    /// ([`RelayRole::withdraw`]). A refusal that invites a retry is retried with backoff on the
    /// same stream; a permanent one (identity, routing key not the declared one, declaration,
    /// stale incarnation) is a configuration error and is not retried until the declaration
    /// changes.
    NotMember {
        /// Stargate's refusal, why the stream ended, or `pool withdrawn`.
        reason: String,
    },
    /// Stargate stopped answering control frames for longer than the liveness bound; the
    /// tunnel was drained and is redialed with backoff.
    Unresponsive,
}

impl MemberState {
    // D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the refusal as a bounded code, for status labels.
    /// For [`Self::NotMember`], its reason as one of [`crate::control::REFUSAL_CODES`]
    /// ([`crate::control::refusal_code`]); `None` for every other state.
    pub fn refusal_code(&self) -> Option<&'static str> {
        match self {
            Self::NotMember { reason } => Some(crate::control::refusal_code(reason)),
            Self::Joining | Self::Member | Self::Unresponsive => None,
        }
    }
}

/// What one control stream has confirmed, for the lifecycle calls that wait on every stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SessionReport {
    /// Stargate answered the update that first reported every model as draining.
    pub(crate) draining_reported: bool,
    /// Stargate answered the `withdraw`.
    pub(crate) withdraw_reported: bool,
}

/// Counters of the relay role across all control streams, for metrics and logs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RelayStats {
    /// Control streams opened.
    pub sessions: u64,
    /// `poolHello` frames sent.
    pub hellos: u64,
    /// `stateUpdate` frames sent with at least one model.
    pub state_updates: u64,
    /// `stateUpdate` frames sent with no model (heartbeats).
    pub heartbeats: u64,
    /// `tokenRefresh` frames sent.
    pub token_refreshes: u64,
    /// `withdraw` frames sent.
    pub withdraws: u64,
    /// Rejected frames, except "not a member" rejections the stream answered by announcing
    /// again (and those of frames sent before that announcement).
    pub rejections: u64,
    /// Times a stream re-announced after a "not a member" rejection.
    pub reannouncements: u64,
    /// Times a stream announced again after a refused `poolHello` that invited a retry.
    pub hello_retries: u64,
    /// Control streams ended because Stargate stopped answering.
    pub unresponsive: u64,
    /// `goAway` frames received.
    pub go_aways: u64,
    /// `drain` frames received (D-SG-23), on any control stream, whether they changed anything
    /// or not.
    pub drains_received: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Counters {
    pub(crate) sessions: AtomicU64,
    pub(crate) hellos: AtomicU64,
    pub(crate) state_updates: AtomicU64,
    pub(crate) heartbeats: AtomicU64,
    pub(crate) token_refreshes: AtomicU64,
    pub(crate) withdraws: AtomicU64,
    pub(crate) rejections: AtomicU64,
    pub(crate) reannouncements: AtomicU64,
    pub(crate) hello_retries: AtomicU64,
    pub(crate) unresponsive: AtomicU64,
    pub(crate) go_aways: AtomicU64,
    pub(crate) drains_received: AtomicU64,
}

impl Counters {
    pub(crate) fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> RelayStats {
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        RelayStats {
            sessions: read(&self.sessions),
            hellos: read(&self.hellos),
            state_updates: read(&self.state_updates),
            heartbeats: read(&self.heartbeats),
            token_refreshes: read(&self.token_refreshes),
            withdraws: read(&self.withdraws),
            rejections: read(&self.rejections),
            reannouncements: read(&self.reannouncements),
            hello_retries: read(&self.hello_retries),
            unresponsive: read(&self.unresponsive),
            go_aways: read(&self.go_aways),
            drains_received: read(&self.drains_received),
        }
    }
}

/// State shared by the role handle and every control stream it runs.
pub(crate) struct Shared {
    pub(crate) timing: RelayTiming,
    pub(crate) declaration: watch::Sender<PoolDeclaration>,
    pub(crate) load: Arc<dyn LoadSource>,
    /// Bumped by [`RelayRole::load_changed`].
    pub(crate) load_version: watch::Sender<u64>,
    pub(crate) token: Option<TokenProvider>,
    pub(crate) connected: ConnectedStargates,
    pub(crate) clock: Arc<dyn WallClock>,
    /// The last revision handed out. Every frame that changes state takes a new one, so
    /// revisions increase within the incarnation across all streams (D-SG-08).
    revision: AtomicU64,
    pub(crate) phase: watch::Sender<RolePhase>,
    /// Set by [`RelayRole::report_replica_draining`], in any phase, and only under the `phase`
    /// lock: a withdrawn role that rejoins returns to [`RolePhase::ReplicaDraining`], not to
    /// serving, when this replica was draining.
    replica_draining: AtomicBool,
    /// The role was built without a declaration ([`RelayRole::builder_undeclared`]) and none was
    /// applied yet: any valid declaration ends that withdrawal. Written only under the `phase`
    /// lock, so a reader holding a borrow of `phase` sees the value that goes with it.
    undeclared: AtomicBool,
    /// Why the role is withdrawn ([`WithdrawalCause`] as `u8`), meaningful only while the phase is
    /// `Withdrawn`. Written only under the `phase` lock, with the phase it explains.
    withdrawal_cause: AtomicU8,
    pub(crate) sessions: watch::Sender<BTreeMap<u64, SessionReport>>,
    /// Member state per Stargate ID, with the session that set it last.
    pub(crate) status: watch::Sender<BTreeMap<String, (u64, MemberState)>>,
    next_session: AtomicU64,
    pub(crate) counters: Counters,
    /// The latest `drain` of each live control stream, by session ID (D-SG-23). An entry goes
    /// when its stream ends ([`Self::forget_drain`]), so the role keeps no drain beyond what live
    /// Stargate streams said. Changed only together with `pool_drain`, under this lock.
    drains: Mutex<BTreeMap<u64, StreamDrain>>,
    /// The pool's drain merged from `drains` ([`merge_drains`]).
    pool_drain: watch::Sender<Option<PoolDrain>>,
}

/// The latest `drain` one control stream received, and from which Stargate replica.
#[derive(Debug, Clone)]
pub(crate) struct StreamDrain {
    /// The stream's key in [`RelayRole::status`].
    pub(crate) stargate: String,
    pub(crate) drain: Drain,
}

// D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-PXY-06 (SRD PXY-09, MDL-09): the pool's drain, as live
// Stargate replicas say.
/// The pool's drain as the live control streams report it ([`RelayRole::pool_drain`]): every
/// Stargate replica that says the pool drains, the earliest deadline among them and the drain
/// entries they name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolDrain {
    /// The earliest deadline among the streams that say the pool drains, Unix milliseconds;
    /// `None` when none of them sent one.
    pub deadline_unix_ms: Option<u64>,
    /// The drain entries those streams name, for logs.
    pub names: BTreeSet<String>,
    /// The Stargate replicas (keys of [`RelayRole::status`]) whose stream says the pool drains.
    /// Stargate replicas of one region read the same drain set, so a drain that only some
    /// replicas enforce is usually regional, a break-glass drain written in one region.
    pub stargates: BTreeSet<String>,
}

// D-SG-23 (SRD MDL-07, DSC-11): draining if any live stream says so, with the earliest deadline.
/// Merges the streams' drains: `None` when no stream says the pool drains.
pub(crate) fn merge_drains<'a>(
    drains: impl IntoIterator<Item = &'a StreamDrain>,
) -> Option<PoolDrain> {
    let mut merged: Option<PoolDrain> = None;
    for stream in drains.into_iter().filter(|stream| stream.drain.draining) {
        let pool = merged.get_or_insert_with(PoolDrain::default);
        pool.deadline_unix_ms = match (pool.deadline_unix_ms, stream.drain.deadline_unix_ms) {
            (Some(earliest), Some(deadline)) => Some(earliest.min(deadline)),
            (earliest, deadline) => earliest.or(deadline),
        };
        pool.names.extend(stream.drain.names.iter().cloned());
        pool.stargates.insert(stream.stargate.clone());
    }
    merged
}

// D-PRL-02 (SRD PRL-02, DSC-07): the order of declaration generations, as Stargate's fence has it.
/// Whether a declaration at generation `new` is newer than one at `than`: a higher generation,
/// or any generation where `than` has none.
pub(crate) fn is_higher_generation(new: Option<u64>, than: Option<u64>) -> bool {
    match (new, than) {
        (Some(new), Some(than)) => new > than,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

impl Shared {
    /// Whether the role has had no declaration yet ([`RelayRole::builder_undeclared`]). Written
    /// only under the `phase` lock: read it while holding a borrow of `phase` for the value that
    /// goes with that phase.
    pub(crate) fn is_undeclared(&self) -> bool {
        self.undeclared.load(Ordering::Relaxed)
    }

    // D-SG-23 (SRD MDL-07, DSC-11), D-PXY-06 (SRD PXY-09): the latest drain of one stream.
    /// Records `drain`, the latest `drain` session `id` (to `stargate`) received, replacing its
    /// earlier one, and updates the pool's drain.
    pub(crate) fn record_drain(&self, id: u64, stargate: &str, drain: Drain) {
        self.update_drains(|drains| {
            drains.insert(
                id,
                StreamDrain {
                    stargate: stargate.to_owned(),
                    drain,
                },
            );
        });
    }

    // D-SG-23 (SRD MDL-07, DSC-11): no drain state beyond what live Stargate streams said.
    /// Drops session `id`'s drain: its stream ended.
    pub(crate) fn forget_drain(&self, id: u64) {
        self.update_drains(|drains| {
            drains.remove(&id);
        });
    }

    /// Applies `update` to the streams' drains and publishes the merged pool drain, logging when
    /// the pool drain starts, changes or ends.
    fn update_drains(&self, update: impl FnOnce(&mut BTreeMap<u64, StreamDrain>)) {
        // A poisoned lock only means a panic elsewhere; the map itself stays consistent.
        let mut drains = self
            .drains
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        update(&mut drains);
        let merged = merge_drains(drains.values());
        self.pool_drain.send_if_modified(|current| {
            if *current == merged {
                return false;
            }
            log_pool_drain(current.as_ref(), merged.as_ref());
            *current = merged;
            true
        });
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): a Stargate replica holds the pool's tombstone.
    /// A Stargate replica refused an announcement with `pool withdrawn`: a sibling replica
    /// withdrew the pool, at `generation` (the tombstone's). The role withdraws at it: every
    /// other stream sends `withdraw` at that generation, as after [`RelayRole::withdraw`].
    /// Returns whether it did: not when the role is withdrawn already, nor when the declaration
    /// is newer than the tombstone by now (its `poolHello` follows, and Stargate admits it).
    pub(crate) fn learn_withdrawal(&self, reason: &str, generation: Option<u64>) -> bool {
        self.phase.send_if_modified(|phase| {
            if matches!(phase, RolePhase::Withdrawn { .. }) {
                return false;
            }
            if is_higher_generation(self.declaration.borrow().generation, generation) {
                return false;
            }
            self.withdrawal_cause
                .store(WithdrawalCause::Refused as u8, Ordering::Relaxed);
            *phase = RolePhase::Withdrawn {
                reason: reason.to_owned(),
                generation,
            };
            true
        })
    }

    /// A revision greater than every revision handed out before.
    pub(crate) fn next_revision(&self) -> u64 {
        self.revision.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn register_session(&self) -> u64 {
        let id = self.next_session.fetch_add(1, Ordering::Relaxed);
        self.sessions.send_modify(|sessions| {
            sessions.insert(id, SessionReport::default());
        });
        Counters::bump(&self.counters.sessions);
        id
    }

    pub(crate) fn update_session(&self, id: u64, update: impl FnOnce(&mut SessionReport)) {
        self.sessions.send_modify(|sessions| {
            if let Some(report) = sessions.get_mut(&id) {
                update(report);
            }
        });
    }

    pub(crate) fn unregister_session(&self, id: u64) {
        self.sessions.send_modify(|sessions| {
            sessions.remove(&id);
        });
    }

    /// Records `state` for `stargate_id` on behalf of session `id`, which owns the entry from now.
    pub(crate) fn set_status(&self, id: u64, stargate_id: &str, state: MemberState) {
        self.status.send_if_modified(|status| {
            let entry = (id, state);
            if status.get(stargate_id) == Some(&entry) {
                return false;
            }
            status.insert(stargate_id.to_owned(), entry);
            true
        });
    }

    /// Removes `stargate_id`'s entry unless a control stream that is still running owns it (a
    /// newer tunnel to the same replica).
    pub(crate) fn forget_status(&self, stargate_id: &str) {
        let sessions = self.sessions.borrow();
        self.status.send_if_modified(|status| {
            let running = status
                .get(stargate_id)
                .is_some_and(|(owner, _)| sessions.contains_key(owner));
            !running && status.remove(stargate_id).is_some()
        });
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a refusal without a control stream, as a status.
    /// Records that `stargate_id` refused this replica without a control stream (a handshake
    /// NACK, or the replica-list seed's credential refusal): its entry becomes
    /// `NotMember { reason }`. A control stream that is still running to that replica keeps its
    /// entry. The entry's owner is a fresh ID that no session holds, so a later stream's entry
    /// replaces it and [`Self::forget_status`] removes it.
    pub(crate) fn refuse(&self, stargate_id: &str, reason: &str) {
        let id = self.next_session.fetch_add(1, Ordering::Relaxed);
        let sessions = self.sessions.borrow();
        self.status.send_if_modified(|status| {
            if let Some((owner, state)) = status.get(stargate_id) {
                let unchanged =
                    matches!(state, MemberState::NotMember { reason: was } if was == reason);
                if sessions.contains_key(owner) || unchanged {
                    return false;
                }
            }
            let state = MemberState::NotMember {
                reason: reason.to_owned(),
            };
            status.insert(stargate_id.to_owned(), (id, state));
            true
        });
    }

    /// Updates `stargate_id`'s state only if session `id` still owns the entry (a newer session to
    /// the same Stargate replica may have taken it over); `None` removes it.
    pub(crate) fn end_status(&self, id: u64, stargate_id: &str, state: Option<MemberState>) {
        self.status.send_if_modified(|status| {
            if status
                .get(stargate_id)
                .is_none_or(|(owner, _)| *owner != id)
            {
                return false;
            }
            match state {
                Some(state) => {
                    status.insert(stargate_id.to_owned(), (id, state));
                }
                None => {
                    status.remove(stargate_id);
                }
            }
            true
        });
    }
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): the relay role, one per pool proxy replica.
/// The relay role of one pool proxy replica: the [`ControlStreamHook`] that runs the control
/// stream of every tunnel connection the replica holds.
///
/// Build it with [`Self::builder`], register it on the tunnel client with
/// `TunnelClient::with_control_hook(role.hook())`, and give both the same
/// [`ConnectedStargates`]. Cheap to clone; clones share everything. Building it starts nothing
/// (D-PXY-13): each control stream runs inside the task the client starts for it.
#[derive(Clone)]
pub struct RelayRole {
    pub(crate) shared: Arc<Shared>,
}

impl fmt::Debug for RelayRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelayRole")
            .field("declaration", &*self.shared.declaration.borrow())
            .field("phase", &*self.shared.phase.borrow())
            .field("timing", &self.shared.timing)
            .field("token", &self.shared.token)
            .finish_non_exhaustive()
    }
}

/// Builds a [`RelayRole`].
pub struct RelayRoleBuilder {
    declaration: PoolDeclaration,
    /// Built by [`RelayRole::builder_undeclared`]: `declaration` is the empty placeholder.
    undeclared: bool,
    load: Arc<dyn LoadSource>,
    connected: ConnectedStargates,
    token: Option<TokenProvider>,
    timing: RelayTiming,
    clock: Arc<dyn WallClock>,
}

impl fmt::Debug for RelayRoleBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelayRoleBuilder")
            .field("declaration", &self.declaration)
            .field("token", &self.token)
            .field("timing", &self.timing)
            .finish_non_exhaustive()
    }
}

impl RelayRoleBuilder {
    // D-SEC-03 (SRD PSA-02, PSA-06): the provider `tokenRefresh` reads from.
    /// The pool token provider; the same one the tunnel client presents in its handshakes.
    /// Without it no `tokenRefresh` is sent.
    pub fn token(mut self, provider: TokenProvider) -> Self {
        self.token = Some(provider);
        self
    }

    /// Timing; the default is [`RelayTiming::default`].
    pub fn timing(mut self, timing: RelayTiming) -> Self {
        self.timing = timing;
        self
    }

    /// The wall clock for token scheduling; the default is [`SystemClock`].
    pub fn clock(mut self, clock: Arc<dyn WallClock>) -> Self {
        self.clock = clock;
        self
    }

    /// The role, after checking the declaration ([`PoolDeclaration::validate`]; not for
    /// [`RelayRole::builder_undeclared`]) and the timing.
    pub fn build(self) -> Result<RelayRole, RelayError> {
        if !self.undeclared {
            self.declaration.validate()?;
        }
        self.timing.validate()?;
        // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): without a declaration there
        // is nothing to announce: the role starts withdrawn.
        let phase = if self.undeclared {
            RolePhase::Withdrawn {
                reason: NO_DECLARATION.to_owned(),
                generation: None,
            }
        } else {
            RolePhase::Serving
        };
        Ok(RelayRole {
            shared: Arc::new(Shared {
                timing: self.timing,
                declaration: watch::Sender::new(self.declaration),
                load: self.load,
                load_version: watch::Sender::new(0),
                token: self.token,
                connected: self.connected,
                clock: self.clock,
                revision: AtomicU64::new(0),
                phase: watch::Sender::new(phase),
                replica_draining: AtomicBool::new(false),
                undeclared: AtomicBool::new(self.undeclared),
                withdrawal_cause: AtomicU8::new(WithdrawalCause::Undeclared as u8),
                sessions: watch::Sender::new(BTreeMap::new()),
                status: watch::Sender::new(BTreeMap::new()),
                next_session: AtomicU64::new(0),
                counters: Counters::default(),
                drains: Mutex::new(BTreeMap::new()),
                pool_drain: watch::Sender::new(None),
            }),
        })
    }
}

impl RelayRole {
    /// A builder for the role of a replica of the pool `declaration`, reading its load from
    /// `load` and its connected Stargate replicas from `connected` (the tunnel client's
    /// registry).
    pub fn builder(
        declaration: PoolDeclaration,
        load: Arc<dyn LoadSource>,
        connected: ConnectedStargates,
    ) -> RelayRoleBuilder {
        RelayRoleBuilder {
            declaration,
            undeclared: false,
            load,
            connected,
            token: None,
            timing: RelayTiming::default(),
            clock: Arc::new(SystemClock),
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): a proxy whose declaration file
    // does not exist yet.
    /// A builder for the role of a replica of a `backend_kind` pool whose declaration does not
    /// exist yet (for example a declaration file not mounted yet). The role starts
    /// [`RolePhase::Withdrawn`] with the reason [`NO_DECLARATION`] and no generation, and
    /// announces nothing; [`Self::declaration`] is an empty placeholder (no model). The first
    /// valid declaration passed to [`Self::set_declaration`] ends that withdrawal whatever its
    /// generation, with or without one ([`Self::would_rejoin`] answers so): the replica never
    /// announced, so no withdrawal of its own stands in the way (Stargate's fence still applies,
    /// and a `pool withdrawn` refusal then withdraws the role as usual). The embedder handles
    /// the start as after a withdrawal: no tunnels until the role leaves `Withdrawn`. A stream
    /// opened meanwhile anyway sends nothing, and its status reads
    /// `MemberState::NotMember { reason: NO_DECLARATION }` (refusal code `other`), never
    /// `pool withdrawn`: a pool that was never declared is not reported as withdrawn.
    pub fn builder_undeclared(
        backend_kind: BackendKind,
        load: Arc<dyn LoadSource>,
        connected: ConnectedStargates,
    ) -> RelayRoleBuilder {
        RelayRoleBuilder {
            undeclared: true,
            ..Self::builder(
                PoolDeclaration::new(backend_kind, Vec::<String>::new()),
                load,
                connected,
            )
        }
    }

    /// This role as the tunnel client's control-stream hook.
    pub fn hook(&self) -> Arc<dyn ControlStreamHook> {
        Arc::new(self.clone())
    }

    /// The current declaration.
    pub fn declaration(&self) -> PoolDeclaration {
        self.shared.declaration.borrow().clone()
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): the declaration changed; announced again on every
    // stream.
    // D-PRL-02 (SRD PRL-02, DSC-07): a higher generation ends a withdrawal.
    /// Replaces the declaration (for example when the mounted declaration file changed). Every
    /// control stream sends `poolHello` again if anything differs, then the state of models it
    /// had not published yet, or of every model when the hello raised the declaration
    /// generation (Stargate may have dropped this replica with the old generation and admitted
    /// it again as a new member, D-PRL-02). Fails, keeping the old declaration, when the new one
    /// is invalid.
    ///
    /// After a withdrawal ([`RolePhase::Withdrawn`]), the declaration is stored but not
    /// announced, except when its generation is higher than the withdrawn one, where any
    /// generation is higher than none: the declaration was recreated (D-PRL-02), so the role
    /// returns to [`RolePhase::Serving`] (to [`RolePhase::ReplicaDraining`] if this replica
    /// reported draining before) and every open control stream announces the pool again with a
    /// full `poolHello` and full state. A declaration with an equal or lower generation, or
    /// without one, leaves the role withdrawn (Stargate would refuse such an announcement anyway:
    /// it holds a tombstone for the withdrawn generation, or fences by incarnation). A role built
    /// without a declaration ([`Self::builder_undeclared`]) is joined by its first valid
    /// declaration, whatever its generation: it never announced, so it withdrew nothing.
    ///
    /// What the embedder does on a rejoin: if it closed its tunnels after the withdraw (as
    /// [`Self::withdraw`] advises), it dials them again (a new `TunnelSet::run` or replica
    /// tunnels); new streams announce at once. Watch for it with [`Self::phase_watch`], or check
    /// [`Self::phase`] after this call.
    ///
    /// A rejoin that comes before a stream sent its `withdraw` (the stream's ack window was
    /// full, or it saw the withdrawal and the rejoin as one phase change) supersedes that
    /// `withdraw`: the stream sends the new declaration's `poolHello` instead, and a pending
    /// [`Self::withdraw`] call returns `false` at its timeout.
    pub fn set_declaration(&self, declaration: PoolDeclaration) -> Result<(), RelayError> {
        declaration.validate()?;
        let generation = declaration.generation;
        self.shared.declaration.send_if_modified(|current| {
            if *current == declaration {
                return false;
            }
            *current = declaration;
            true
        });
        // The declaration is in place before any stream sees the phase change. A replica that
        // drains does not return to serving.
        self.shared.phase.send_if_modified(|phase| match phase {
            RolePhase::Withdrawn {
                generation: withdrawn,
                ..
            } if self.shared.undeclared.load(Ordering::Relaxed)
                || is_higher_generation(generation, *withdrawn) =>
            {
                self.shared.undeclared.store(false, Ordering::Relaxed);
                *phase = if self.shared.replica_draining.load(Ordering::Relaxed) {
                    RolePhase::ReplicaDraining
                } else {
                    RolePhase::Serving
                };
                true
            }
            _ => false,
        });
        Ok(())
    }

    // D-PRL-03 (SRD PRL-03, PRL-06): change-driven publication.
    /// Tells every control stream that the load changed. Changes within the coalescing window
    /// are published together; only models whose state differs are sent. Cheap; call it from
    /// the accounting whenever a counter moves.
    pub fn load_changed(&self) {
        self.shared.load_version.send_modify(|version| {
            *version = version.wrapping_add(1);
        });
    }

    /// The role's lifecycle phase.
    pub fn phase(&self) -> RolePhase {
        self.shared.phase.borrow().clone()
    }

    /// Notifications of changes to [`Self::phase`]: for example the return from
    /// [`RolePhase::Withdrawn`] to [`RolePhase::Serving`] when a recreated declaration arrives
    /// ([`Self::set_declaration`]), the embedder's cue to dial its tunnels again.
    pub fn phase_watch(&self) -> RolePhaseWatch {
        RolePhaseWatch {
            receiver: self.shared.phase.subscribe(),
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): what a recreated declaration must exceed.
    /// While the role is withdrawn, the generation of the withdrawn declaration: a declaration
    /// with a higher one rejoins ([`Self::set_declaration`]). `None` when the role is not
    /// withdrawn, or withdrew a declaration without a generation (then a declaration with any
    /// generation rejoins; without one, only a restart ends the withdrawal), or has had no
    /// declaration yet ([`Self::builder_undeclared`]: any declaration joins).
    pub fn withdrawn_generation(&self) -> Option<u64> {
        match &*self.shared.phase.borrow() {
            RolePhase::Withdrawn { generation, .. } => *generation,
            RolePhase::Serving | RolePhase::ReplicaDraining => None,
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): the withdrawal, for status.
    /// While the role is [`RolePhase::Withdrawn`]: why, and at which generation, read together.
    /// `None` when the role is not withdrawn. For an embedder's status and metrics: an operator
    /// tells from it when every replica has seen a deletion, and which replicas withdrew because
    /// a Stargate replica refused them.
    pub fn withdrawal(&self) -> Option<Withdrawal> {
        let phase = self.shared.phase.borrow();
        let RolePhase::Withdrawn { generation, .. } = &*phase else {
            return None;
        };
        let cause = match self.shared.withdrawal_cause.load(Ordering::Relaxed) {
            cause if cause == WithdrawalCause::Deleted as u8 => WithdrawalCause::Deleted,
            cause if cause == WithdrawalCause::Refused as u8 => WithdrawalCause::Refused,
            _ => WithdrawalCause::Undeclared,
        };
        Some(Withdrawal {
            cause,
            generation: *generation,
        })
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): the rejoin rule, for embedders that decide before applying.
    /// Whether a declaration at `generation` would end the current withdrawal if passed to
    /// [`Self::set_declaration`] now: the role is [`RolePhase::Withdrawn`], and `generation` is
    /// higher than the withdrawn one, where any generation is higher than none (as Stargate's
    /// fence orders them). For a role built without a declaration
    /// ([`Self::builder_undeclared`]) and none applied yet, any generation, or none. `false` when
    /// the role is not withdrawn: there is nothing to rejoin.
    ///
    /// The answer is about the phase at the time of the call. The role can withdraw on its own (a
    /// `pool withdrawn` refusal) or rejoin through another `set_declaration` call meanwhile, so
    /// an embedder that acts on it still checks [`Self::phase`] after `set_declaration`, which
    /// applies the same rule under the phase lock.
    pub fn would_rejoin(&self, generation: Option<u64>) -> bool {
        match &*self.shared.phase.borrow() {
            RolePhase::Withdrawn {
                generation: withdrawn,
                ..
            } => {
                self.shared.undeclared.load(Ordering::Relaxed)
                    || is_higher_generation(generation, *withdrawn)
            }
            RolePhase::Serving | RolePhase::ReplicaDraining => false,
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): wait, without sending, for a withdrawal to be answered.
    /// Waits, up to `timeout`, until Stargate answered the `withdraw` the role sent on every open
    /// control stream, and sends nothing itself. For an embedder that sees
    /// [`RolePhase::Withdrawn`] on [`Self::phase_watch`] without having called [`Self::withdraw`]:
    /// a Stargate replica refused the announcement with `pool withdrawn`, and the role then sent
    /// `withdraw` at the tombstone's generation on its other streams (the refusing stream sends
    /// nothing and counts as answered). Once this returns [`WithdrawnWait::Answered`], close the
    /// tunnels, as after `withdraw`.
    ///
    /// Use it rather than `withdraw` for that wait: `withdraw` sends a real pool-wide `withdraw`
    /// (of the current declaration) if the role has left `Withdrawn` meanwhile, while this call
    /// returns [`WithdrawnWait::NotWithdrawn`] at once when the role is not withdrawn, or as soon
    /// as a declaration with a higher generation ends the withdrawal ([`Self::set_declaration`]):
    /// the tunnels then serve the new declaration and must stay up. A stream opened while the
    /// role is withdrawn sends nothing and counts as answered.
    ///
    /// The result describes the role when it was computed. An embedder whose `set_declaration`
    /// can run on another task (a separate declaration watcher) checks that [`Self::phase`] is
    /// still [`RolePhase::Withdrawn`] right before it closes the tunnels, and keeps them
    /// otherwise: a rejoin can land between this call's return and the close.
    pub async fn await_withdrawn(&self, timeout: Duration) -> WithdrawnWait {
        let mut phase = self.shared.phase.subscribe();
        let mut sessions = self.shared.sessions.subscribe();
        let wait = async {
            loop {
                if !matches!(*phase.borrow_and_update(), RolePhase::Withdrawn { .. }) {
                    return WithdrawnWait::NotWithdrawn;
                }
                if sessions
                    .borrow_and_update()
                    .values()
                    .all(|report| report.withdraw_reported)
                {
                    // A rejoin on another task between the two checks leaves the sessions'
                    // reports set until each session resets them: the phase decides.
                    if !matches!(*phase.borrow(), RolePhase::Withdrawn { .. }) {
                        return WithdrawnWait::NotWithdrawn;
                    }
                    return WithdrawnWait::Answered;
                }
                // The senders live in `self.shared`: neither channel closes while this waits.
                tokio::select! {
                    _ = phase.changed() => {}
                    _ = sessions.changed() => {}
                }
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .unwrap_or(WithdrawnWait::TimedOut)
    }

    /// Counters across all control streams.
    pub fn stats(&self) -> RelayStats {
        self.shared.counters.snapshot()
    }

    // D-PXY-05 (SRD PXY-08, MDL-02): per-Stargate membership, for readiness and metrics.
    /// What each Stargate replica this replica has a control stream with makes of it, keyed by
    /// Stargate ID (the handshake ack's `stargateId`, else the replica's server name). An entry
    /// appears when a stream opens, follows its acks, and goes when the stream ends gracefully.
    /// It stays after an abnormal end (`NotMember` with the reason, or `Unresponsive`) and
    /// after a permanent refusal (`NotMember` with Stargate's reason, even when Stargate then
    /// closed the tunnel for want of an accepted hello), until a new stream to that replica
    /// opens or the tunnel to it ends for good (its `ReplicaTunnel::run` returns, for example
    /// when discovery drops the replica; [`ControlStreamHook::forget`]).
    ///
    /// A Stargate replica that refuses the tunnel handshake itself (a NACK, for example
    /// `authentication failed` for a pool token it does not accept) has an entry too,
    /// `NotMember` with its reason, from the refused attempt until a handshake is accepted
    /// ([`ControlStreamHook::refused`]; keyed by the replica's listed Stargate ID, else its server
    /// name). With `crate::discovery::TunnelSet`, so has the replica-list seed while it refuses
    /// the pool's credential and no replica is listed (`crate::discovery::SEED_STATUS_KEY`); once
    /// a replica is listed, only Stargate replicas have entries. A transient failure (dial, TLS,
    /// timeout, a seed outage) adds no entry.
    ///
    /// Readiness rule (D-PXY-05): a replica that is a `Member` of no Stargate replica receives no
    /// requests, so a proxy reports itself unready (Kubernetes readiness) until at least one entry
    /// first becomes `Member`. The gate is sticky: after that, readiness follows the proxy's own
    /// state only, so a Stargate or discovery outage never makes a whole pool NotReady (D-DSC-04).
    /// Never require every entry to be `Member`: Stargate replicas restart, drain and refuse
    /// independently. Export the entries as a metric instead.
    pub fn status(&self) -> BTreeMap<String, MemberState> {
        status_view(&self.shared.status.borrow())
    }

    /// Notifications of changes to [`Self::status`].
    pub fn status_watch(&self) -> RelayStatusWatch {
        RelayStatusWatch {
            receiver: self.shared.status.subscribe(),
        }
    }

    // D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-PXY-06 (SRD PXY-09, MDL-09): the pool's drain.
    /// The pool's drain as the live control streams report it: `Some` while at least one Stargate
    /// replica's latest `drain` says the pool drains, with the earliest deadline among those
    /// replicas and the drain entries they name; `None` otherwise, also before any `drain` came
    /// (a Stargate of protocol version 2 never sends one). A stream's drain goes when the stream
    /// ends, so a proxy keeps no drain beyond what live Stargate streams said; Stargate sends the
    /// drain again when a new stream opens.
    ///
    /// For logs, metrics and status: the role itself acts on each stream's own drain (each
    /// stream reports its models as draining only while its Stargate replica says the pool
    /// drains; see the `control` module docs), and admission is unchanged: Stargate enforces
    /// the drain, placing no new conversations, and this replica serves whatever reaches it.
    pub fn pool_drain(&self) -> Option<PoolDrain> {
        self.shared.pool_drain.borrow().clone()
    }

    /// Notifications of changes to [`Self::pool_drain`]: a drain that starts, ends, or changes
    /// its deadline, names or Stargate replicas.
    pub fn pool_drain_watch(&self) -> PoolDrainWatch {
        PoolDrainWatch {
            receiver: self.shared.pool_drain.subscribe(),
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-PXY-06 (SRD PXY-09, MDL-09): a replica's own shutdown.
    /// Starts this replica's shutdown: every control stream sends a `stateUpdate` reporting
    /// every declared model as `draining`, and keeps reporting them so. Stargate then sends this
    /// replica no new requests; the pool's other replicas take them. `withdraw` is not sent: it
    /// acts on the whole pool.
    ///
    /// Waits, up to `timeout`, until Stargate answered that update on every open control stream;
    /// returns whether it did. Then cancel the tunnel client's shutdown token: its tunnels refuse
    /// new request streams with `draining`, finish the in-flight ones, finish their control
    /// streams and close. After [`Self::withdraw`] nothing is sent, but the replica stays
    /// draining: if a declaration with a higher generation ends the withdrawal
    /// ([`Self::set_declaration`]), the role rejoins as [`RolePhase::ReplicaDraining`].
    pub async fn report_replica_draining(&self, timeout: Duration) -> bool {
        self.shared.phase.send_if_modified(|phase| {
            // Remembered while withdrawn too, for a rejoin (`set_declaration`).
            self.shared.replica_draining.store(true, Ordering::Relaxed);
            if *phase != RolePhase::Serving {
                return false;
            }
            *phase = RolePhase::ReplicaDraining;
            true
        });
        self.wait_for_sessions(timeout, |report| report.draining_reported)
            .await
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): the pool's declaration was deleted.
    /// The pool's declaration was deleted: every control stream sends `withdraw` with `reason`
    /// and the current declaration's generation, and from then on this process announces
    /// nothing (Stargate drops the whole pool at once, every replica included, and every replica
    /// reads the same deletion), until a declaration with a higher generation arrives
    /// ([`Self::set_declaration`]). Call it only for a deleted declaration, never for one
    /// replica's shutdown ([`Self::report_replica_draining`]).
    ///
    /// Waits, up to `timeout`, until Stargate answered on every open control stream; returns
    /// whether it did. An answered stream's status is then `NotMember` with the reason
    /// `pool withdrawn` ([`Self::status`]). Afterwards the tunnels may be shut down: Stargate
    /// closes a stream that announces nothing. Keep watching the declaration file to rejoin when
    /// it is recreated.
    ///
    /// If the role withdrew already because a Stargate replica refused its announcement with
    /// `pool withdrawn` ([`RolePhase::Withdrawn`]), its other streams sent `withdraw` at the
    /// tombstone's generation then: this call sends nothing more, and waits for those answers.
    pub async fn withdraw(&self, reason: impl Into<String>, timeout: Duration) -> bool {
        let reason = reason.into();
        let generation = self.shared.declaration.borrow().generation;
        self.shared.phase.send_if_modified(|phase| {
            if matches!(phase, RolePhase::Withdrawn { .. }) {
                return false;
            }
            self.shared
                .withdrawal_cause
                .store(WithdrawalCause::Deleted as u8, Ordering::Relaxed);
            *phase = RolePhase::Withdrawn { reason, generation };
            true
        });
        self.wait_for_sessions(timeout, |report| report.withdraw_reported)
            .await
    }

    async fn wait_for_sessions(
        &self,
        timeout: Duration,
        done: impl Fn(&SessionReport) -> bool,
    ) -> bool {
        let mut sessions = self.shared.sessions.subscribe();
        tokio::time::timeout(
            timeout,
            sessions.wait_for(|sessions| sessions.values().all(&done)),
        )
        .await
        .is_ok_and(|result| result.is_ok())
    }
}

fn status_view(status: &BTreeMap<String, (u64, MemberState)>) -> BTreeMap<String, MemberState> {
    status
        .iter()
        .map(|(stargate_id, (_, state))| (stargate_id.clone(), state.clone()))
        .collect()
}

/// Why a role is withdrawn ([`RelayRole::withdrawal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawalCause {
    /// The embedder read the declaration's deletion and called [`RelayRole::withdraw`]: every
    /// stream sent `withdraw`.
    Deleted = 1,
    /// A Stargate replica refused an announcement with `pool withdrawn` (a sibling replica read
    /// the deletion first): the role withdrew on its own and sent `withdraw` on its other
    /// streams.
    Refused = 2,
    /// The role was built without a declaration ([`RelayRole::builder_undeclared`]) and has
    /// had none yet.
    Undeclared = 3,
}

/// A role's withdrawal ([`RelayRole::withdrawal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Withdrawal {
    /// Why the role is withdrawn.
    pub cause: WithdrawalCause,
    /// The withdrawn generation ([`RelayRole::withdrawn_generation`]); `None` when the withdrawn
    /// declaration had none, or for [`WithdrawalCause::Undeclared`].
    pub generation: Option<u64>,
}

/// The [`RolePhase::Withdrawn`] reason of a role built without a declaration
/// ([`RelayRole::builder_undeclared`]) until its first declaration, and the
/// [`MemberState::NotMember`] reason of a stream opened meanwhile (refusal code `other`,
/// [`crate::control::refusal_code`]).
pub const NO_DECLARATION: &str = "no pool declaration";

/// How [`RelayRole::await_withdrawn`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawnWait {
    /// Stargate answered the `withdraw` on every open control stream (or there was none to
    /// answer): close the tunnels.
    Answered,
    /// The timeout passed first; the role is still withdrawn. Close the tunnels anyway, as after
    /// a [`RelayRole::withdraw`] that timed out.
    TimedOut,
    /// The role is not withdrawn: it was not when the call started, or a declaration with a
    /// higher generation ended the withdrawal during the wait. Keep the tunnels: they announce
    /// the new declaration.
    NotWithdrawn,
}

/// Notifications of changes to [`RelayRole::phase`].
#[derive(Debug)]
pub struct RolePhaseWatch {
    receiver: watch::Receiver<RolePhase>,
}

impl RolePhaseWatch {
    /// Waits until the phase changed since the last call (or since subscribing), then returns
    /// it.
    pub async fn changed(&mut self) -> RolePhase {
        if self.receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        self.receiver.borrow_and_update().clone()
    }
}

/// Notifications of changes to [`RelayRole::status`].
#[derive(Debug)]
pub struct RelayStatusWatch {
    receiver: watch::Receiver<BTreeMap<String, (u64, MemberState)>>,
}

impl RelayStatusWatch {
    /// Waits until the status changed since the last call (or since subscribing), then returns
    /// it.
    pub async fn changed(&mut self) -> BTreeMap<String, MemberState> {
        if self.receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        status_view(&self.receiver.borrow_and_update())
    }
}

/// Notifications of changes to [`RelayRole::pool_drain`].
#[derive(Debug)]
pub struct PoolDrainWatch {
    receiver: watch::Receiver<Option<PoolDrain>>,
}

impl PoolDrainWatch {
    /// Waits until the pool's drain changed since the last call (or since subscribing), then
    /// returns it.
    pub async fn changed(&mut self) -> Option<PoolDrain> {
        if self.receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        self.receiver.borrow_and_update().clone()
    }
}

// D-SG-23 (SRD MDL-07, DSC-11): the pool drain's start, changes and end, by name, for audit.
/// Logs a change of the pool's drain at `info`, with the drain entries' names, the deadline and
/// the Stargate replicas that say so.
fn log_pool_drain(before: Option<&PoolDrain>, after: Option<&PoolDrain>) {
    match (before, after) {
        (None, Some(drain)) => info!(
            names = ?drain.names,
            deadline_unix_ms = ?drain.deadline_unix_ms,
            stargate_ids = ?drain.stargates,
            "L2 pool drain started: Stargate places no new conversations on this pool and sends \
             its continuing turns until the deadline"
        ),
        (Some(_), Some(drain)) => info!(
            names = ?drain.names,
            deadline_unix_ms = ?drain.deadline_unix_ms,
            stargate_ids = ?drain.stargates,
            "L2 pool drain changed"
        ),
        (Some(drain), None) => info!(
            names = ?drain.names,
            deadline_unix_ms = ?drain.deadline_unix_ms,
            "L2 pool drain ended: no live control stream says this pool drains"
        ),
        (None, None) => {}
    }
}

impl ControlStreamHook for RelayRole {
    fn run(&self, control: ControlContext) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>> {
        Box::pin(run_session(self.shared.clone(), control))
    }

    // D-PXY-05 (SRD PXY-08): a status entry lives no longer than the tunnel to its replica.
    fn forget(&self, stargate_id: &str) {
        self.shared.forget_status(stargate_id);
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a refused handshake (or seed) reads as a refusal at once.
    fn refused(&self, stargate_id: &str, reason: &str) {
        self.shared.refuse(stargate_id, reason);
    }
}
