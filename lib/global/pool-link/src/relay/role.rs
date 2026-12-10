// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`Relay`]: the pool relay's handle, its inputs and its lifecycle calls (SDD 3.6, D-PRL-01 to
//! D-PRL-04, D-PRL-09; SDD 4.7, D-SEC-03; SDD 3.7, D-DSC-05; SDD 3.4, D-SG-23 for the pool's
//! drain). Moved here from the proxies' embedded relay role (`control`), which version 4 removed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::auth::TokenProvider;
use crate::client::{ConnectedStargates, ControlContext, ControlStreamHook};
use crate::control::{PoolDeclaration, RelayError};
use crate::feed::{FeedClient, FeedSink};
use crate::names::BackendKind;
use crate::relay::combine::{Combiner, PoolView, ProxyCoverage};
use crate::relay::session::run_session;
use crate::relay::sources::{PoolSnapshot, PoolStateSource, ProxyRoster};
use crate::wire::control::Drain;

/// The wall clock the relay reads to schedule `tokenRefresh`. Tests replace it to control when a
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

// D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): change-driven, coalesced, with a heartbeat and a
// periodic full refresh (Q-12).
/// Timing of the relay.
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
    /// Every control stream sends the relay's full state at least this often (default 30 s;
    /// D-PRL-03, Q-12): a safety net against any way Stargate's copy of the pool state could
    /// diverge from the relay's, besides the `joined` ack.
    pub full_refresh: Duration,
    /// A proxy replica's feed report counts for the pool total while it was received within
    /// this window (default 5 s, the freshness window of D-SG-07): complete or absent
    /// (D-PRL-09).
    pub source_freshness: Duration,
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
            full_refresh: Duration::from_secs(30),
            source_freshness: Duration::from_secs(5),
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
            || self.full_refresh.is_zero()
            || self.source_freshness.is_zero()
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

// D-PRL-02 (SRD PRL-02, DSC-07): the relay's lifecycle; a withdrawal ends only for a newer
// declaration generation.
/// Where the relay is in its life. A withdrawn pool is announced again only when a declaration
/// with a higher generation arrives ([`Relay::set_declaration`]; any generation is higher than
/// none); without generations on either side it stays withdrawn until the process restarts.
///
/// A relay replica's own shutdown is no phase: it finishes its control streams (cancel the
/// tunnel client's shutdown token) and reports nothing as draining, since the pool is not
/// draining and the other relay replicas keep publishing it (D-PRL-02: a single replica's
/// shutdown never sends `withdraw`, D-PRL-04: losing a relay replica removes nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelayPhase {
    /// Announcing the pool and publishing state.
    Serving,
    /// The pool's declaration was deleted, and nothing more is announced until a declaration
    /// with a generation above `generation` arrives. Either this replica read the deletion and
    /// sent `withdraw` on every stream ([`Relay::withdraw`]), or a Stargate replica refused its
    /// announcement with `pool withdrawn` (a sibling relay replica withdrew the pool first, and
    /// that Stargate replica holds its tombstone): the relay then withdraws at the tombstone's
    /// generation and sends `withdraw` at it on its other streams, so Stargate replicas without
    /// the tombstone (restarted or new ones) get it too. The binary handles both alike: it closes
    /// its tunnels. A relay built without a declaration ([`Relay::builder_undeclared`]) also
    /// starts here, until its first declaration.
    Withdrawn {
        /// The reason sent in `withdraw`, or Stargate's refusal (`pool withdrawn at generation
        /// N`, or `pool withdrawn without a generation after this replica started`).
        reason: String,
        /// Generation of the withdrawn declaration (D-PRL-02): the one sent in `withdraw`, or
        /// the tombstone's from Stargate's refusal (the refused `poolHello`'s when the refusal
        /// names none). `None` when it had none: then a declaration with any generation rejoins,
        /// and without one only a restart ends the withdrawal. Also `None` for a relay built
        /// without a declaration ([`Relay::builder_undeclared`], reason [`NO_DECLARATION`]),
        /// which any valid declaration ends.
        generation: Option<u64>,
    },
}

// D-PRL-09 (SRD PRL-01, PSA-10), D-PRL-01 (SRD PRL-01): whether a Stargate replica counts this
// relay replica a member of the pool, for readiness and metrics.
/// What a Stargate replica makes of this relay replica, as its control stream last showed
/// ([`Relay::status`]).
///
/// The status is keyed by Stargate ID alone, as `ConnectedStargates` and Stargate's coverage are:
/// IDs are unique across the environment (D-DSC-01). Two tunnels to replicas sharing an ID (a
/// misconfiguration) would share one entry; the discovery tunnel set dials only one replica per
/// ID for that reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemberState {
    /// `poolHello` sent, not answered yet.
    Joining,
    /// Stargate accepted the announcement: this relay replica is a member of the pool there,
    /// and its pool state is read.
    Member,
    /// Stargate does not count this replica as a member. `reason` is its refusal, why the
    /// control stream ended, or `pool withdrawn` once Stargate answered the `withdraw`
    /// ([`Relay::withdraw`]). A refusal that invites a retry is retried with backoff on the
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
    /// Stargate answered the `withdraw`.
    pub(crate) withdraw_reported: bool,
}

/// Counters of the relay across all control streams, for metrics and logs. The field order is
/// the order of [`crate::relay::metrics::RELAY_EVENTS`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RelayStats {
    /// Control streams opened.
    pub sessions: u64,
    /// `poolHello` frames sent.
    pub hellos: u64,
    /// `poolState` frames sent with at least one entry or a roster.
    pub pool_states: u64,
    /// `poolState` frames sent with nothing (heartbeats).
    pub heartbeats: u64,
    /// Full states published (after a hello, on `joined`, and every full refresh), each one or
    /// more `poolState` frames.
    pub full_states: u64,
    /// `poolHello` acks with `joined` (D-PRL-03, Q-12): Stargate admitted this relay replica
    /// holding no state for it, and the full state followed.
    pub joined: u64,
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
    /// Proxy feed reports received from proxy replicas in the roster (D-PXY-15), time-only ones
    /// included.
    pub feed_reports: u64,
    /// Pool state entries dropped because they did not fit a control frame on their own (each
    /// logged at `error`): a proxy replica's whole state or a model's pool-level state over the
    /// byte cap. Not one of [`crate::relay::metrics::RELAY_EVENTS`]; exported as
    /// [`crate::relay::metrics::DROPPED_ENTRIES_TOTAL`].
    pub dropped_entries: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Counters {
    pub(crate) sessions: AtomicU64,
    pub(crate) hellos: AtomicU64,
    pub(crate) pool_states: AtomicU64,
    pub(crate) heartbeats: AtomicU64,
    pub(crate) full_states: AtomicU64,
    pub(crate) joined: AtomicU64,
    pub(crate) token_refreshes: AtomicU64,
    pub(crate) withdraws: AtomicU64,
    pub(crate) rejections: AtomicU64,
    pub(crate) reannouncements: AtomicU64,
    pub(crate) hello_retries: AtomicU64,
    pub(crate) unresponsive: AtomicU64,
    pub(crate) go_aways: AtomicU64,
    pub(crate) drains_received: AtomicU64,
    pub(crate) dropped_entries: AtomicU64,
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
            pool_states: read(&self.pool_states),
            heartbeats: read(&self.heartbeats),
            full_states: read(&self.full_states),
            joined: read(&self.joined),
            token_refreshes: read(&self.token_refreshes),
            withdraws: read(&self.withdraws),
            rejections: read(&self.rejections),
            reannouncements: read(&self.reannouncements),
            hello_retries: read(&self.hello_retries),
            unresponsive: read(&self.unresponsive),
            go_aways: read(&self.go_aways),
            drains_received: read(&self.drains_received),
            feed_reports: 0,
            dropped_entries: read(&self.dropped_entries),
        }
    }
}

/// State shared by the relay handle and every control stream it runs.
pub(crate) struct Shared {
    pub(crate) timing: RelayTiming,
    pub(crate) declaration: watch::Sender<PoolDeclaration>,
    /// The proxies' feeds, combined (D-PRL-09).
    pub(crate) combiner: Arc<Combiner>,
    /// The pool-wide state from the binary's source (D-PRL-09); each stream clones it.
    pub(crate) source: watch::Receiver<PoolSnapshot>,
    /// The source itself, kept so its watch lives as long as the relay.
    _source_owner: Arc<dyn PoolStateSource>,
    pub(crate) token: Option<TokenProvider>,
    pub(crate) connected: ConnectedStargates,
    pub(crate) clock: Arc<dyn WallClock>,
    /// The last revision handed out. Every frame that changes state takes a new one, so
    /// revisions increase within the incarnation across all streams (D-SG-08).
    revision: AtomicU64,
    pub(crate) phase: watch::Sender<RelayPhase>,
    /// Set once any Stargate replica counted this relay replica a member: the readiness gate
    /// ([`Relay::has_joined`]).
    joined_once: AtomicBool,
    /// The relay was built without a declaration ([`Relay::builder_undeclared`]) and none was
    /// applied yet: any valid declaration ends that withdrawal. Written only under the `phase`
    /// lock, so a reader holding a borrow of `phase` sees the value that goes with it.
    undeclared: AtomicBool,
    /// Why the relay is withdrawn ([`WithdrawalCause`] as `u8`), meaningful only while the phase is
    /// `Withdrawn`. Written only under the `phase` lock, with the phase it explains.
    withdrawal_cause: AtomicU8,
    pub(crate) sessions: watch::Sender<BTreeMap<u64, SessionReport>>,
    /// Member state per Stargate ID, with the session that set it last.
    pub(crate) status: watch::Sender<BTreeMap<String, (u64, MemberState)>>,
    next_session: AtomicU64,
    pub(crate) counters: Counters,
    /// The latest `drain` of each live control stream, by session ID (D-SG-23). An entry goes
    /// when its stream ends ([`Self::forget_drain`]), so the relay keeps no drain beyond what live
    /// Stargate streams said. Changed only together with `pool_drain`, under this lock.
    drains: Mutex<BTreeMap<u64, StreamDrain>>,
    /// The pool's drain merged from `drains` ([`merge_drains`]).
    pool_drain: watch::Sender<Option<PoolDrain>>,
}

/// The latest `drain` one control stream received, and from which Stargate replica.
#[derive(Debug, Clone)]
pub(crate) struct StreamDrain {
    /// The stream's key in [`Relay::status`].
    pub(crate) stargate: String,
    pub(crate) drain: Drain,
}

// D-SG-23 (SRD MDL-07, DSC-11, UC-3): the pool's drain, as live
// Stargate replicas say.
/// The pool's drain as the live control streams report it ([`Relay::pool_drain`]): every
/// Stargate replica that says the pool drains, the earliest deadline among them and the drain
/// entries they name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolDrain {
    /// The earliest deadline among the streams that say the pool drains, Unix milliseconds;
    /// `None` when none of them sent one.
    pub deadline_unix_ms: Option<u64>,
    /// The drain entries those streams name, for logs.
    pub names: BTreeSet<String>,
    /// The Stargate replicas (keys of [`Relay::status`]) whose stream says the pool drains.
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
    /// Whether the relay has had no declaration yet ([`Relay::builder_undeclared`]). Written
    /// only under the `phase` lock: read it while holding a borrow of `phase` for the value that
    /// goes with that phase.
    pub(crate) fn is_undeclared(&self) -> bool {
        self.undeclared.load(Ordering::Relaxed)
    }

    // D-SG-23 (SRD MDL-07, DSC-11): the latest drain of one stream.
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
    /// withdrew the pool, at `generation` (the tombstone's). The relay withdraws at it: every
    /// other stream sends `withdraw` at that generation, as after [`Relay::withdraw`].
    /// Returns whether it did: not when the relay is withdrawn already, nor when the declaration
    /// is newer than the tombstone by now (its `poolHello` follows, and Stargate admits it).
    pub(crate) fn learn_withdrawal(&self, reason: &str, generation: Option<u64>) -> bool {
        self.phase.send_if_modified(|phase| {
            if matches!(phase, RelayPhase::Withdrawn { .. }) {
                return false;
            }
            if is_higher_generation(self.declaration.borrow().generation, generation) {
                return false;
            }
            self.withdrawal_cause
                .store(WithdrawalCause::Refused as u8, Ordering::Relaxed);
            *phase = RelayPhase::Withdrawn {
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
        if state == MemberState::Member {
            self.joined_once.store(true, Ordering::Relaxed);
        }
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

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-04, PRL-07, PRL-10, PSA-10), D-PRL-01 (SRD PRL-01, DSC-04,
// MDL-10): the separate relay's core, one per relay replica.
/// The pool relay of one relay replica: announcement and lease on a control stream to every
/// Stargate replica (the [`ControlStreamHook`] of its tunnel client), the proxies' feeds combined
/// ([`Self::feed_sink`]), and the pool's state published as deltas with revisions.
///
/// Build it with [`Self::builder`], register it on the relay's tunnel client with
/// `TunnelClient::with_control_hook(relay.hook())`, give both the same [`ConnectedStargates`],
/// and run the feed client into [`Self::feed_sink`] ([`Self::run_feed`]). Cheap to clone; clones
/// share everything. Building it starts nothing (D-PXY-13): each control stream runs inside the
/// task the tunnel client starts for it.
#[derive(Clone)]
pub struct Relay {
    pub(crate) shared: Arc<Shared>,
}

impl fmt::Debug for Relay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Relay")
            .field("declaration", &*self.shared.declaration.borrow())
            .field("phase", &*self.shared.phase.borrow())
            .field("timing", &self.shared.timing)
            .field("token", &self.shared.token)
            .finish_non_exhaustive()
    }
}

/// Builds a [`Relay`].
pub struct RelayBuilder {
    declaration: PoolDeclaration,
    /// Built by [`Relay::builder_undeclared`]: `declaration` is the empty placeholder.
    undeclared: bool,
    source: Arc<dyn PoolStateSource>,
    connected: ConnectedStargates,
    token: Option<TokenProvider>,
    timing: RelayTiming,
    clock: Arc<dyn WallClock>,
}

impl fmt::Debug for RelayBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelayBuilder")
            .field("declaration", &self.declaration)
            .field("token", &self.token)
            .field("timing", &self.timing)
            .finish_non_exhaustive()
    }
}

impl RelayBuilder {
    // D-SEC-03 (SRD PSA-02, PSA-06): the provider `tokenRefresh` reads from.
    /// The relay's Stargate token provider (its projected token with the `publish` right); the
    /// same one its tunnel client presents in its handshakes. Without it no `tokenRefresh` is
    /// sent.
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

    /// The relay, after checking the declaration ([`PoolDeclaration::validate`]; not for
    /// [`Relay::builder_undeclared`]) and the timing.
    pub fn build(self) -> Result<Relay, RelayError> {
        if !self.undeclared {
            self.declaration.validate()?;
        }
        self.timing.validate()?;
        // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): without a declaration there
        // is nothing to announce: the relay starts withdrawn.
        let phase = if self.undeclared {
            RelayPhase::Withdrawn {
                reason: NO_DECLARATION.to_owned(),
                generation: None,
            }
        } else {
            RelayPhase::Serving
        };
        Ok(Relay {
            shared: Arc::new(Shared {
                combiner: Arc::new(Combiner::new(self.timing.source_freshness)),
                source: self.source.subscribe(),
                _source_owner: self.source,
                timing: self.timing,
                declaration: watch::Sender::new(self.declaration),
                token: self.token,
                connected: self.connected,
                clock: self.clock,
                revision: AtomicU64::new(0),
                phase: watch::Sender::new(phase),
                joined_once: AtomicBool::new(false),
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

impl Relay {
    /// A builder for the relay of the pool `declaration` (read from the pool's declaration file,
    /// `crate::control::read_declaration`), with the pool-wide state from `source` and its
    /// connected Stargate replicas in `connected` (the tunnel client's registry).
    pub fn builder(
        declaration: PoolDeclaration,
        source: Arc<dyn PoolStateSource>,
        connected: ConnectedStargates,
    ) -> RelayBuilder {
        RelayBuilder {
            declaration,
            undeclared: false,
            source,
            connected,
            token: None,
            timing: RelayTiming::default(),
            clock: Arc::new(SystemClock),
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): a relay whose declaration file
    // does not exist yet.
    /// A builder for the relay of a `backend_kind` pool whose declaration does not exist yet
    /// (for example a declaration file not mounted yet). The relay starts
    /// [`RelayPhase::Withdrawn`] with the reason [`NO_DECLARATION`] and no generation, and
    /// announces nothing; [`Self::declaration`] is an empty placeholder (no model). The first
    /// valid declaration passed to [`Self::set_declaration`] ends that withdrawal whatever its
    /// generation, with or without one ([`Self::would_rejoin`] answers so): the relay never
    /// announced, so no withdrawal of its own stands in the way (Stargate's fence still applies,
    /// and a `pool withdrawn` refusal then withdraws the relay as usual). The binary handles the
    /// start as after a withdrawal: no tunnels until the relay leaves `Withdrawn`. A stream opened
    /// meanwhile anyway sends nothing, and its status reads
    /// `MemberState::NotMember { reason: NO_DECLARATION }` (refusal code `other`), never
    /// `pool withdrawn`: a pool that was never declared is not reported as withdrawn.
    pub fn builder_undeclared(
        backend_kind: BackendKind,
        source: Arc<dyn PoolStateSource>,
        connected: ConnectedStargates,
    ) -> RelayBuilder {
        RelayBuilder {
            undeclared: true,
            ..Self::builder(
                PoolDeclaration::new(backend_kind, Vec::<String>::new()),
                source,
                connected,
            )
        }
    }

    /// This relay as the tunnel client's control-stream hook.
    pub fn hook(&self) -> Arc<dyn ControlStreamHook> {
        Arc::new(self.clone())
    }

    // D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-PRL-09 (SRD PRL-04, PRL-07): where the feed client
    // delivers.
    /// The sink the feed client delivers the roster and the proxies' reports to
    /// ([`FeedClient::run`]); every control stream publishes from it.
    pub fn feed_sink(&self) -> Arc<dyn FeedSink> {
        self.shared.combiner.clone()
    }

    // D-PXY-15 (SRD PXY-07, PRL-07): the relay dials the proxies in its roster.
    /// Runs `feed` over `roster` into [`Self::feed_sink`] until `shutdown` is cancelled.
    pub async fn run_feed(
        &self,
        feed: &FeedClient,
        roster: &dyn ProxyRoster,
        shutdown: CancellationToken,
    ) {
        feed.run(roster.subscribe(), self.feed_sink(), shutdown)
            .await;
    }

    /// The pool as this relay sees it now (before each stream applies its Stargate replica's
    /// drain): for debugging and status endpoints.
    pub fn view(&self) -> PoolView {
        let declaration = self.shared.declaration.borrow().clone();
        let snapshot = self.shared.source.borrow().clone();
        self.shared
            .combiner
            .view(Instant::now(), &snapshot, &declaration.model_names())
    }

    // D-DSC-05 (SRD DSC-05, OBS-11): the feed's coverage, for metrics.
    /// How many proxy replicas of the roster the relay reads (connected, fresh).
    pub fn proxy_coverage(&self) -> ProxyCoverage {
        self.shared.combiner.coverage(Instant::now())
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
    /// had not published yet, or the full state when the hello raised the declaration generation
    /// (Stargate may have dropped this relay replica with the old generation and admitted it
    /// again as a new member, D-PRL-02). Fails, keeping the old declaration, when the new one is
    /// invalid.
    ///
    /// After a withdrawal ([`RelayPhase::Withdrawn`]), the declaration is stored but not
    /// announced, except when its generation is higher than the withdrawn one, where any
    /// generation is higher than none: the declaration was recreated (D-PRL-02), so the relay
    /// returns to [`RelayPhase::Serving`] and every open control stream announces the pool again
    /// with a full `poolHello` and full state. A declaration with an equal or lower generation,
    /// or without one, leaves the relay withdrawn (Stargate would refuse such an announcement
    /// anyway: it holds a tombstone for the withdrawn generation, or fences by incarnation). A
    /// relay built without a declaration ([`Self::builder_undeclared`]) is joined by its first
    /// valid declaration, whatever its generation.
    ///
    /// What the binary does on a rejoin: if it closed its tunnels after the withdraw (as
    /// [`Self::withdraw`] advises), it dials them again; new streams announce at once. Watch for
    /// it with [`Self::phase_watch`], or check [`Self::phase`] after this call.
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
        // The declaration is in place before any stream sees the phase change.
        self.shared.phase.send_if_modified(|phase| match phase {
            RelayPhase::Withdrawn {
                generation: withdrawn,
                ..
            } if self.shared.undeclared.load(Ordering::Relaxed)
                || is_higher_generation(generation, *withdrawn) =>
            {
                self.shared.undeclared.store(false, Ordering::Relaxed);
                *phase = RelayPhase::Serving;
                true
            }
            _ => false,
        });
        Ok(())
    }

    /// The relay's lifecycle phase.
    pub fn phase(&self) -> RelayPhase {
        self.shared.phase.borrow().clone()
    }

    /// Notifications of changes to [`Self::phase`]: for example the return from
    /// [`RelayPhase::Withdrawn`] to [`RelayPhase::Serving`] when a recreated declaration arrives
    /// ([`Self::set_declaration`]), the binary's cue to dial its tunnels again.
    pub fn phase_watch(&self) -> RelayPhaseWatch {
        RelayPhaseWatch {
            receiver: self.shared.phase.subscribe(),
        }
    }

    // D-PRL-09 (SRD PRL-01): the relay's readiness gate.
    /// Whether any Stargate replica has counted this relay replica a member since it started.
    /// Readiness rule (D-PRL-09): a relay replica is ready once it has read the declaration and
    /// is a member of at least one Stargate replica; the gate is sticky, so a Stargate or
    /// discovery outage never makes every relay replica unready (D-DSC-04). The binary reports
    /// ready when this is true and [`Self::phase`] is not `Withdrawn` with
    /// [`WithdrawalCause::Undeclared`].
    pub fn has_joined(&self) -> bool {
        self.shared.joined_once.load(Ordering::Relaxed)
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): what a recreated declaration must exceed.
    /// While the relay is withdrawn, the generation of the withdrawn declaration: a declaration
    /// with a higher one rejoins ([`Self::set_declaration`]). `None` when the relay is not
    /// withdrawn, or withdrew a declaration without a generation (then a declaration with any
    /// generation rejoins; without one, only a restart ends the withdrawal), or has had no
    /// declaration yet ([`Self::builder_undeclared`]: any declaration joins).
    pub fn withdrawn_generation(&self) -> Option<u64> {
        match &*self.shared.phase.borrow() {
            RelayPhase::Withdrawn { generation, .. } => *generation,
            RelayPhase::Serving => None,
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): the withdrawal, for status.
    /// While the relay is [`RelayPhase::Withdrawn`]: why, and at which generation, read together.
    /// `None` when the relay is not withdrawn. For the binary's status and metrics: an operator
    /// tells from it when every relay replica has seen a deletion, and which ones withdrew
    /// because a Stargate replica refused them.
    pub fn withdrawal(&self) -> Option<Withdrawal> {
        let phase = self.shared.phase.borrow();
        let RelayPhase::Withdrawn { generation, .. } = &*phase else {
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

    // D-PRL-02 (SRD PRL-02, DSC-07): the rejoin rule, for binaries that decide before applying.
    /// Whether a declaration at `generation` would end the current withdrawal if passed to
    /// [`Self::set_declaration`] now: the relay is [`RelayPhase::Withdrawn`], and `generation` is
    /// higher than the withdrawn one, where any generation is higher than none (as Stargate's
    /// fence orders them). For a relay built without a declaration ([`Self::builder_undeclared`])
    /// and none applied yet, any generation, or none. `false` when the relay is not withdrawn.
    ///
    /// The answer is about the phase at the time of the call; a binary that acts on it still
    /// checks [`Self::phase`] after `set_declaration`, which applies the same rule under the
    /// phase lock.
    pub fn would_rejoin(&self, generation: Option<u64>) -> bool {
        match &*self.shared.phase.borrow() {
            RelayPhase::Withdrawn {
                generation: withdrawn,
                ..
            } => {
                self.shared.undeclared.load(Ordering::Relaxed)
                    || is_higher_generation(generation, *withdrawn)
            }
            RelayPhase::Serving => false,
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): wait, without sending, for a withdrawal to be answered.
    /// Waits, up to `timeout`, until Stargate answered the `withdraw` the relay sent on every
    /// open control stream, and sends nothing itself. For a binary that sees
    /// [`RelayPhase::Withdrawn`] on [`Self::phase_watch`] without having called
    /// [`Self::withdraw`]: a Stargate replica refused the announcement with `pool withdrawn`, and
    /// the relay then sent `withdraw` at the tombstone's generation on its other streams (the
    /// refusing stream sends nothing and counts as answered). Once this returns
    /// [`WithdrawnWait::Answered`], close the tunnels, as after `withdraw`.
    ///
    /// Use it rather than `withdraw` for that wait: `withdraw` sends a real pool-wide `withdraw`
    /// (of the current declaration) if the relay has left `Withdrawn` meanwhile, while this call
    /// returns [`WithdrawnWait::NotWithdrawn`] at once when the relay is not withdrawn, or as soon
    /// as a declaration with a higher generation ends the withdrawal ([`Self::set_declaration`]):
    /// the tunnels then serve the new declaration and must stay up. A stream opened while the
    /// relay is withdrawn sends nothing and counts as answered.
    ///
    /// The result describes the relay when it was computed: a binary whose `set_declaration` runs
    /// on another task checks that [`Self::phase`] is still [`RelayPhase::Withdrawn`] right
    /// before it closes the tunnels.
    pub async fn await_withdrawn(&self, timeout: Duration) -> WithdrawnWait {
        let mut phase = self.shared.phase.subscribe();
        let mut sessions = self.shared.sessions.subscribe();
        let wait = async {
            loop {
                if !matches!(*phase.borrow_and_update(), RelayPhase::Withdrawn { .. }) {
                    return WithdrawnWait::NotWithdrawn;
                }
                if sessions
                    .borrow_and_update()
                    .values()
                    .all(|report| report.withdraw_reported)
                {
                    // A rejoin on another task between the two checks leaves the sessions'
                    // reports set until each session resets them: the phase decides.
                    if !matches!(*phase.borrow(), RelayPhase::Withdrawn { .. }) {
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

    /// Counters across all control streams, and the feed's reports.
    pub fn stats(&self) -> RelayStats {
        RelayStats {
            feed_reports: self.shared.combiner.reports(),
            ..self.shared.counters.snapshot()
        }
    }

    // D-PRL-09 (SRD PRL-01), D-DEP-12 (SRD MDL-16, OBS-11): per-Stargate membership, for readiness
    // and the membership metric the operators read (moved from the proxies).
    /// What each Stargate replica this relay replica has a control stream with makes of it,
    /// keyed by Stargate ID (the handshake ack's `stargateId`, else the replica's server name).
    /// An entry appears when a stream opens, follows its acks, and goes when the stream ends
    /// gracefully. It stays after an abnormal end (`NotMember` with the reason, or
    /// `Unresponsive`) and after a permanent refusal (`NotMember` with Stargate's reason, even
    /// when Stargate then closed the tunnel for want of an accepted hello), until a new stream to
    /// that replica opens or the tunnel to it ends for good ([`ControlStreamHook::forget`]).
    ///
    /// A Stargate replica that refuses the tunnel handshake itself (a NACK, for example
    /// `authentication failed` for a token it does not accept, or a relay identity without the
    /// `publish` right) has an entry too, `NotMember` with its reason, from the refused attempt
    /// until a handshake is accepted ([`ControlStreamHook::refused`]). With
    /// `crate::discovery::TunnelSet`, so has the replica-list seed while it refuses the relay's
    /// credential and no replica is listed (`crate::discovery::SEED_STATUS_KEY`). A transient
    /// failure (dial, TLS, timeout, a seed outage) adds no entry.
    ///
    /// Never require every entry to be `Member`: Stargate replicas restart, drain and refuse
    /// independently. Export the entries as a metric instead
    /// ([`crate::relay::metrics::STARGATE_REPLICAS`]).
    pub fn status(&self) -> BTreeMap<String, MemberState> {
        status_view(&self.shared.status.borrow())
    }

    /// Notifications of changes to [`Self::status`].
    pub fn status_watch(&self) -> RelayStatusWatch {
        RelayStatusWatch {
            receiver: self.shared.status.subscribe(),
        }
    }

    // D-SG-23 (SRD MDL-07, DSC-11, UC-3): the pool's drain, as live Stargate replicas say.
    /// The pool's drain as the live control streams report it: `Some` while at least one
    /// Stargate replica's latest `drain` says the pool drains, with the earliest deadline among
    /// those replicas and the drain entries they name; `None` otherwise. A stream's drain goes
    /// when the stream ends; Stargate sends the drain again when a new stream opens.
    ///
    /// For logs, metrics and status: each stream reports the pool's active models as draining to
    /// its own Stargate replica, at the pool level, only while that replica says the pool drains
    /// (see the `relay` module docs); Stargate enforces the drain, and the proxies need no drain
    /// frame.
    pub fn pool_drain(&self) -> Option<PoolDrain> {
        self.shared.pool_drain.borrow().clone()
    }

    /// Notifications of changes to [`Self::pool_drain`].
    pub fn pool_drain_watch(&self) -> PoolDrainWatch {
        PoolDrainWatch {
            receiver: self.shared.pool_drain.subscribe(),
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): the pool's declaration was deleted.
    /// The pool's declaration was deleted: every control stream sends `withdraw` with `reason`
    /// and the current declaration's generation, and from then on this relay announces nothing
    /// (Stargate drops the whole pool at once, and every relay replica reads the same deletion),
    /// until a declaration with a higher generation arrives ([`Self::set_declaration`]). Call it
    /// only for a deleted declaration, never for one relay replica's shutdown (cancel the tunnel
    /// client's shutdown token instead: the streams finish, and the other relay replicas keep the
    /// pool published).
    ///
    /// Waits, up to `timeout`, until Stargate answered on every open control stream; returns
    /// whether it did. An answered stream's status is then `NotMember` with the reason
    /// `pool withdrawn`. Afterwards the tunnels may be shut down: Stargate closes a stream that
    /// announces nothing. Keep watching the declaration file to rejoin when it is recreated.
    ///
    /// If the relay withdrew already because a Stargate replica refused its announcement with
    /// `pool withdrawn` ([`RelayPhase::Withdrawn`]), its other streams sent `withdraw` at the
    /// tombstone's generation then: this call sends nothing more, and waits for those answers.
    pub async fn withdraw(&self, reason: impl Into<String>, timeout: Duration) -> bool {
        let reason = reason.into();
        let generation = self.shared.declaration.borrow().generation;
        self.shared.phase.send_if_modified(|phase| {
            if matches!(phase, RelayPhase::Withdrawn { .. }) {
                return false;
            }
            self.shared
                .withdrawal_cause
                .store(WithdrawalCause::Deleted as u8, Ordering::Relaxed);
            *phase = RelayPhase::Withdrawn { reason, generation };
            true
        });
        let mut sessions = self.shared.sessions.subscribe();
        tokio::time::timeout(
            timeout,
            sessions.wait_for(|sessions| sessions.values().all(|report| report.withdraw_reported)),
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

/// Why a relay is withdrawn ([`Relay::withdrawal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawalCause {
    /// The binary read the declaration's deletion and called [`Relay::withdraw`]: every stream
    /// sent `withdraw`.
    Deleted = 1,
    /// A Stargate replica refused an announcement with `pool withdrawn` (a sibling relay replica
    /// read the deletion first): the relay withdrew on its own and sent `withdraw` on its other
    /// streams.
    Refused = 2,
    /// The relay was built without a declaration ([`Relay::builder_undeclared`]) and has had
    /// none yet.
    Undeclared = 3,
}

impl WithdrawalCause {
    /// A bounded label for metrics: `deleted`, `refused` or `undeclared`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Deleted => "deleted",
            Self::Refused => "refused",
            Self::Undeclared => "undeclared",
        }
    }
}

/// A relay's withdrawal ([`Relay::withdrawal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Withdrawal {
    /// Why the relay is withdrawn.
    pub cause: WithdrawalCause,
    /// The withdrawn generation ([`Relay::withdrawn_generation`]); `None` when the withdrawn
    /// declaration had none, or for [`WithdrawalCause::Undeclared`].
    pub generation: Option<u64>,
}

/// The [`RelayPhase::Withdrawn`] reason of a relay built without a declaration
/// ([`Relay::builder_undeclared`]) until its first declaration, and the
/// [`MemberState::NotMember`] reason of a stream opened meanwhile (refusal code `other`,
/// [`crate::control::refusal_code`]).
pub const NO_DECLARATION: &str = "no pool declaration";

/// How [`Relay::await_withdrawn`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithdrawnWait {
    /// Stargate answered the `withdraw` on every open control stream (or there was none to
    /// answer): close the tunnels.
    Answered,
    /// The timeout passed first; the relay is still withdrawn. Close the tunnels anyway, as after
    /// a [`Relay::withdraw`] that timed out.
    TimedOut,
    /// The relay is not withdrawn: it was not when the call started, or a declaration with a
    /// higher generation ended the withdrawal during the wait. Keep the tunnels: they announce
    /// the new declaration.
    NotWithdrawn,
}

/// Notifications of changes to [`Relay::phase`].
#[derive(Debug)]
pub struct RelayPhaseWatch {
    receiver: watch::Receiver<RelayPhase>,
}

impl RelayPhaseWatch {
    /// Waits until the phase changed since the last call (or since subscribing), then returns
    /// it.
    pub async fn changed(&mut self) -> RelayPhase {
        if self.receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        self.receiver.borrow_and_update().clone()
    }
}

/// Notifications of changes to [`Relay::status`].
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

/// Notifications of changes to [`Relay::pool_drain`].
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

impl ControlStreamHook for Relay {
    fn run(&self, control: ControlContext) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>> {
        Box::pin(run_session(self.shared.clone(), control))
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a status entry lives no longer than the tunnel to its replica.
    fn forget(&self, stargate_id: &str) {
        self.shared.forget_status(stargate_id);
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a refused handshake (or seed) reads as a refusal at once.
    fn refused(&self, stargate_id: &str, reason: &str) {
        self.shared.refuse(stargate_id, reason);
    }
}
