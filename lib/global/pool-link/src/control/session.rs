// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One control stream of the relay role: announce, publish, refresh, answer (SDD 3.6, D-PRL-01
//! to D-PRL-03; SDD 3.8, D-API-05; SDD 4.7, D-SEC-03), and follow the pool's drain as this
//! stream's Stargate replica sends it (SDD 3.4, D-SG-23; SDD 3.5, D-PXY-06).
//!
//! The rules of the Stargate side this follows are in nvcf
//! `src/libraries/rust/stargate/docs/pool-control-stream.md` ("What a Pool Proxy Must Send") and
//! `crates/stargate/src/tunnel/reverse/control.rs`: every proxy frame gets an `ack`, in order; a
//! frame is applied only if its revision is newer than the stream's (an empty `stateUpdate` may
//! repeat it); a `stateUpdate` from a replica that is not a member is rejected with
//! `not a member: send poolHello first`.
//!
//! Events (a load change, a declaration change, a timer) only record what the stream wants to
//! send; [`Session::pump`] sends it while fewer than [`MAX_UNANSWERED_FRAMES`] frames wait for
//! their ack. Stargate handles a stream's frames one at a time, so pacing on its acks bounds what
//! a slow Stargate has to work through, and state that changes meanwhile is sent once, as the
//! latest value per model, when a slot frees.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::time::Instant;
use tracing::{debug, info, warn};

use crate::auth::refresh_time;
use crate::client::{BackoffConfig, ControlContext, jittered_delay, random_unit};
use crate::control::role::{
    Counters, MemberState, NO_DECLARATION, RolePhase, Shared, is_higher_generation,
};
use crate::state::PoolShare;
use crate::wire::ProtocolError;
use crate::wire::control::{
    ControlFrame, Drain, ModelState, ModelStatus, PoolHello, StateUpdate, TokenRefresh, Withdraw,
    read_control_frame, write_control_frame,
};

/// Prefix of Stargate's rejection of a `stateUpdate` from a replica that is not a member
/// (nvcf `tunnel/reverse/control.rs`: `not a member: send poolHello first`).
pub(crate) const NOT_A_MEMBER: &str = "not a member";

// D-PRL-03 (SRD PRL-03, PRL-06): updates are paced on Stargate's acks.
/// Suffix of Stargate's rejection of a `tokenRefresh` that revoked the stream's credential; it
/// then ends the tunnel (nvcf `tunnel/reverse/control.rs` `on_token_refresh`).
const CREDENTIAL_REVOKED: &str = "credential revoked";

/// Frames one control stream may have waiting for Stargate's ack (4). Stargate handles a
/// stream's frames one at a time; while this many wait, changes are merged into one pending
/// update per model (the latest value) and no extra heartbeat is sent.
pub const MAX_UNANSWERED_FRAMES: usize = 4;

/// Heartbeat intervals without an ack, while frames wait, after which Stargate counts as
/// unresponsive (with [`crate::control::RelayTiming::unresponsive_after`] as the floor).
const UNRESPONSIVE_HEARTBEATS: u32 = 3;

// D-PRL-01 (SRD PRL-01, DSC-04), D-SEC-05 (SRD PSA-08, PSA-09, PSA-10, DSC-10), D-SEC-07 (SRD
// PSA-11), D-PRL-02 (SRD PRL-02, DSC-07): refusals a retry cannot fix.
/// Prefixes of `poolHello` refusals that announcing again cannot fix: the identity, the routing
/// key, the declaration or the incarnation is wrong, or the pool was withdrawn (Stargate holds its
/// tombstone: [`POOL_WITHDRAWN`], which also withdraws the role) (nvcf `tunnel/reverse/control.rs`
/// `on_hello`, `routing_state/pool_view.rs` `AdmitRefusal`). Any other refusal is retried with
/// backoff: `membership ended while joining; send poolHello again`; `pool already registers
/// over the registration stream` (a migration in progress); and `pool is a member under another
/// routing key`, which ends when the replicas announcing the other key leave (a rollout that
/// changes the key).
pub(crate) const PERMANENT_HELLO_REFUSALS: [&str; 6] = [
    "poolHello replica_id and incarnation must match the handshake",
    "identity lacks the publish right",
    "routing key is not the one declared for this pool",
    "unknown backend kind",
    "stale incarnation",
    POOL_WITHDRAWN,
];

fn is_permanent_refusal(reason: &str) -> bool {
    PERMANENT_HELLO_REFUSALS
        .iter()
        .any(|prefix| reason.starts_with(prefix))
}

/// The status reason of a stream whose pool was withdrawn ([`MemberState::NotMember`]), and the
/// prefix of Stargate's refusals of an announcement of a withdrawn pool (`pool withdrawn at
/// generation N`, `pool withdrawn without a generation after this replica started`).
pub(crate) const POOL_WITHDRAWN: &str = "pool withdrawn";

// D-PRL-02 (SRD PRL-02, DSC-07): the tombstone's generation, as Stargate's refusal names it.
/// The generation in a refusal `pool withdrawn at generation N` (nvcf `routing_state/pool_view.rs`
/// `FenceRefusal`): the tombstone's, which can be above the refused announcement's. `None` for
/// any other text, a number that does not fit, or 0 (no generation).
fn tombstone_generation(reason: &str) -> Option<u64> {
    let rest = reason.strip_prefix("pool withdrawn at generation ")?;
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .map_or(rest, |end| &rest[..end]);
    digits
        .parse::<u64>()
        .ok()
        .filter(|generation| *generation > 0)
}

/// Rejections logged at `warn` per stream before the log thins out to one in this many.
const REJECTION_LOG_FIRST: u64 = 5;
const REJECTION_LOG_EVERY: u64 = 100;

type FrameRead = Pin<
    Box<
        dyn Future<
                Output = (
                    Result<Option<ControlFrame>, ProtocolError>,
                    quinn::RecvStream,
                ),
            > + Send,
    >,
>;

/// Reads the next frame. The future owns the stream, so it survives the other events the
/// session waits on: a capnp read is not cancel-safe.
fn read_frame(mut recv: quinn::RecvStream) -> FrameRead {
    Box::pin(async move {
        let frame = read_control_frame(&mut recv).await;
        (frame, recv)
    })
}

async fn sleep_until_or_pending(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

fn unix_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Whether two shares report the same state: observation times aside, which change with every
/// sample and are refreshed by heartbeats anyway (D-SG-07).
fn same_state(a: &PoolShare, b: &PoolShare) -> bool {
    let values = |share: &PoolShare| {
        let mut stats = share.stats.clone();
        stats.stats_observed_at_unix_ms = None;
        (share.status, share.admission, stats)
    };
    values(a) == values(b)
}

/// A frame sent and not answered yet, with the stream's epoch when it was sent
/// ([`Session::epoch`]). Stargate answers frames in order.
#[derive(Debug, Clone)]
struct Awaiting {
    epoch: u64,
    sent: Sent,
}

/// What was sent.
#[derive(Debug, Clone)]
enum Sent {
    Hello {
        models: BTreeSet<String>,
        /// The declaration generation announced.
        generation: Option<u64>,
    },
    State {
        revision: u64,
        draining_report: bool,
    },
    Withdraw,
    TokenRefresh {
        expires_at: SystemTime,
    },
}

impl Sent {
    fn kind(&self) -> &'static str {
        match self {
            Self::Hello { .. } => "pool_hello",
            Self::State { .. } => "state_update",
            Self::Withdraw => "withdraw",
            Self::TokenRefresh { .. } => "token_refresh",
        }
    }
}

/// What a `stateUpdate` carries, in increasing order of strength: wanting a stronger one
/// includes the weaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Publish {
    /// Changed models, or an empty update if none (it renews freshness).
    Heartbeat,
    /// Models whose state differs from what this stream last sent; nothing if none.
    Changes,
    /// Every declared model.
    Full,
}

fn want(slot: &mut Option<Publish>, publish: Publish) {
    *slot = Some(slot.map_or(publish, |current| current.max(publish)));
}

/// What the stream wants to send next, in the order [`Session::pump`] sends it.
#[derive(Debug, Default)]
struct Wants {
    withdraw: Option<Withdraw>,
    hello: Option<Publish>,
    token: bool,
    state: Option<Publish>,
}

/// Why a session ended.
enum End {
    /// The connection's serving ended and the control stream was finished, or Stargate ended
    /// it after `goAway`.
    Closing,
    /// Stargate ended the control stream.
    StreamEnded,
    /// Reading or writing failed.
    Failed(String),
    /// No ack for the liveness bound while frames waited.
    Unresponsive(Duration),
}

// D-API-05 (SRD PRL-01, PRL-03, DSC-04, DSC-07): one control stream per v2 connection.
/// Runs the control stream of one connection until the connection's serving ends. When the
/// stream ends any other way (Stargate ended it, stopped answering, or it failed), drains the
/// tunnel so the replica redials with backoff and a new stream.
pub(crate) async fn run_session(shared: Arc<Shared>, ctx: ControlContext) {
    let id = shared.register_session();
    let stargate = ctx
        .session
        .stargate_id
        .clone()
        .unwrap_or_else(|| ctx.session.target.server_name.clone());
    shared.set_status(id, &stargate, MemberState::Joining);
    let mut registration = Registration {
        shared: shared.clone(),
        id,
        stargate: stargate.clone(),
        kept: None,
    };
    let opened = tokio::select! {
        biased;
        () = ctx.closing.cancelled() => None,
        opened = ctx.connection.open_bi() => Some(opened),
    };
    let (end, refusal) = match opened {
        None => (End::Closing, None),
        Some(Err(error)) => (
            End::Failed(format!("opening the control stream: {error}")),
            None,
        ),
        Some(Ok((send, recv))) => {
            let mut session = Session::new(shared.clone(), id, stargate.clone(), ctx.clone(), send);
            let end = session.run(recv).await;
            // A member whose declaration change was refused still had its earlier announcement.
            let refusal = session.refusal.take().filter(|_| !session.member);
            (end, refusal)
        }
    };
    // A permanent refusal outlives the stream in the status: it is what the operator must fix,
    // and Stargate closes such a tunnel after its hello timeout.
    let not_member = |reason: String| MemberState::NotMember {
        reason: refusal.clone().unwrap_or(reason),
    };
    match end {
        End::Closing => {
            debug!(stargate_id = %stargate, "control stream finished");
            registration.kept = refusal
                .clone()
                .map(|reason| MemberState::NotMember { reason });
        }
        End::StreamEnded => {
            info!(stargate_id = %stargate, "Stargate ended the control stream; draining the tunnel");
            ctx.drain.cancel();
            registration.kept = Some(not_member("Stargate ended the control stream".to_owned()));
        }
        End::Failed(reason) => {
            warn!(stargate_id = %stargate, reason, "control stream failed; draining the tunnel");
            ctx.drain.cancel();
            registration.kept = Some(not_member(reason));
        }
        // D-PRL-03 (SRD PRL-06), D-PXY-06 (SRD PXY-09): a Stargate that stopped answering gets no
        // new work from this replica; the tunnel drains (new streams refused, in-flight ones
        // finish) and is redialed with backoff.
        End::Unresponsive(bound) => {
            Counters::bump(&shared.counters.unresponsive);
            warn!(
                stargate_id = %stargate,
                bound_ms = bound.as_millis() as u64,
                "Stargate stopped answering the control stream; draining the tunnel"
            );
            ctx.drain.cancel();
            registration.kept = Some(MemberState::Unresponsive);
        }
    }
}

/// A session's entries in the role's lifecycle reports and status, removed when the session
/// ends, also when the client aborts it (after its close linger): a lifecycle call must not wait
/// for a stream that is gone.
struct Registration {
    shared: Arc<Shared>,
    id: u64,
    stargate: String,
    /// The status entry to leave behind; `None` removes it.
    kept: Option<MemberState>,
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.shared
            .end_status(self.id, &self.stargate, self.kept.take());
        // D-SG-23 (SRD MDL-07, DSC-11): the stream's drain ends with it.
        self.shared.forget_drain(self.id);
        self.shared.unregister_session(self.id);
    }
}

struct Session {
    shared: Arc<Shared>,
    id: u64,
    /// Key of this stream in [`crate::control::RelayRole::status`].
    stargate: String,
    ctx: ControlContext,
    send: quinn::SendStream,
    heartbeat: Duration,
    /// No ack for this long while frames wait: Stargate is unresponsive.
    liveness: Duration,
    /// Frames sent and not answered yet, oldest first; at most [`MAX_UNANSWERED_FRAMES`].
    awaiting: VecDeque<Awaiting>,
    /// Rejoins so far ([`Self::rejoin`]). An answer to a frame sent in an earlier epoch is about
    /// the withdrawn announcement, which Stargate dropped at the `withdraw`: it no longer counts.
    epoch: u64,
    /// Since when frames have waited without an ack (reset by every ack).
    waiting_since: Option<Instant>,
    wants: Wants,
    /// What this stream last published per model; Stargate keeps it until a later entry or a
    /// `poolHello` without the model.
    published: BTreeMap<String, PoolShare>,
    /// Models of the last `poolHello` sent.
    announced: BTreeSet<String>,
    /// Models of the last `poolHello` Stargate accepted.
    accepted: BTreeSet<String>,
    /// The last `poolHello` sent, revision zeroed, to skip re-sending an identical one.
    last_hello: Option<PoolHello>,
    last_hello_revision: u64,
    /// The declaration generation of the last `poolHello` sent on this stream.
    announced_generation: Option<u64>,
    /// Stargate counts this replica a member: a hello was accepted and no "not a member" came
    /// since.
    member: bool,
    state: MemberState,
    /// Stargate's reason for refusing the announcement for good: nothing is announced on this
    /// stream until the declaration changes.
    refusal: Option<String>,
    hello_retry_at: Option<Instant>,
    hello_failures: u32,
    last_update_at: Instant,
    coalesce_until: Option<Instant>,
    /// Expiry of the credential Stargate holds for this stream: the handshake's token, then each
    /// refreshed one it accepted.
    token_expires_at: Option<SystemTime>,
    next_token_check: Option<Instant>,
    token_in_flight: bool,
    rejections: u64,
    /// After `goAway` or `withdraw`: send nothing more (until a rejoin, after a `withdraw`).
    quiet: bool,
    /// Quiet because the pool was withdrawn (not because Stargate went away): a declaration
    /// with a higher generation ends it ([`Self::rejoin`]).
    withdrawn: bool,
    /// Stargate sent `goAway`.
    went_away: bool,
    /// The latest `drain` this stream's Stargate replica sent (D-SG-23); not draining until one
    /// says so.
    drain: Drain,
}

impl Session {
    fn new(
        shared: Arc<Shared>,
        id: u64,
        stargate: String,
        ctx: ControlContext,
        send: quinn::SendStream,
    ) -> Self {
        let heartbeat = ctx
            .session
            .heartbeat
            .unwrap_or(shared.timing.default_heartbeat);
        let liveness = (heartbeat * UNRESPONSIVE_HEARTBEATS).max(shared.timing.unresponsive_after);
        let token_expires_at = ctx.session.token_expires_at;
        Self {
            shared,
            id,
            stargate,
            ctx,
            send,
            heartbeat,
            liveness,
            awaiting: VecDeque::new(),
            epoch: 0,
            waiting_since: None,
            wants: Wants::default(),
            published: BTreeMap::new(),
            announced: BTreeSet::new(),
            accepted: BTreeSet::new(),
            last_hello: None,
            last_hello_revision: 0,
            announced_generation: None,
            member: false,
            state: MemberState::Joining,
            refusal: None,
            hello_retry_at: None,
            hello_failures: 0,
            last_update_at: Instant::now(),
            coalesce_until: None,
            token_expires_at,
            next_token_check: None,
            token_in_flight: false,
            rejections: 0,
            quiet: false,
            withdrawn: false,
            went_away: false,
            drain: Drain::default(),
        }
    }

    fn phase(&self) -> RolePhase {
        self.shared.phase.borrow().clone()
    }

    fn set_state(&mut self, state: MemberState) {
        if self.state != state {
            self.state = state.clone();
            self.shared.set_status(self.id, &self.stargate, state);
        }
    }

    /// Whether a `poolHello` may go out now.
    fn can_announce(&self) -> bool {
        self.refusal.is_none() && self.hello_retry_at.is_none()
    }

    /// Whether state may go out: Stargate counts this replica a member, or a hello it has not
    /// refused is on its way.
    fn can_publish(&self) -> bool {
        self.member || self.state == MemberState::Joining
    }

    async fn run(&mut self, recv: quinn::RecvStream) -> End {
        let mut declaration = self.shared.declaration.subscribe();
        let mut phase = self.shared.phase.subscribe();
        let mut load = self.shared.load_version.subscribe();
        let mut connected = self.shared.connected.subscribe();
        declaration.mark_unchanged();
        phase.mark_unchanged();
        load.mark_unchanged();
        connected.current();
        let mut read = read_frame(recv);
        self.start();
        loop {
            if let Err(end) = self.pump().await {
                return end;
            }
            let heartbeat_at =
                (!self.quiet && self.can_publish()).then(|| self.last_update_at + self.heartbeat);
            let unresponsive_at = self.waiting_since.map(|since| since + self.liveness);
            tokio::select! {
                biased;
                () = self.ctx.closing.cancelled() => {
                    // D-PRL-02 (SRD PRL-02, DSC-07): a graceful end is a finished stream, and it
                    // must reach Stargate before the connection closes (a close discards unsent
                    // data): wait until Stargate acknowledged the end, bounded by the write
                    // timeout (the client bounds the whole wait by its close linger).
                    if self.send.finish().is_ok() {
                        let _ = tokio::time::timeout(
                            self.shared.timing.write_timeout,
                            self.send.stopped(),
                        )
                        .await;
                    }
                    return End::Closing;
                }
                (frame, recv) = &mut read => match frame {
                    Ok(Some(frame)) => {
                        read = read_frame(recv);
                        self.on_frame(frame);
                    }
                    // After goAway Stargate finishes the stream and closes the tunnel once idle:
                    // an expected end, while the drain it started goes on.
                    Ok(None) | Err(_) if self.went_away => return End::Closing,
                    Ok(None) => return End::StreamEnded,
                    Err(error) => return End::Failed(format!("reading a control frame: {error}")),
                },
                // After the read: an ack already received counts, however late it is handled.
                () = sleep_until_or_pending(unresponsive_at) => {
                    self.set_state(MemberState::Unresponsive);
                    return End::Unresponsive(self.liveness);
                }
                Ok(()) = phase.changed() => {
                    phase.mark_unchanged();
                    self.on_phase();
                }
                Ok(()) = declaration.changed() => {
                    declaration.mark_unchanged();
                    // A new declaration may fix what Stargate refused.
                    self.refusal = None;
                    want(&mut self.wants.hello, Publish::Changes);
                }
                _ = connected.changed() => want(&mut self.wants.hello, Publish::Changes),
                // D-PRL-03 (SRD PRL-03, PRL-06): changes are sent at most once per coalescing
                // window, measured from the last update (Pylon's `stats_update_coalesce`): the
                // first change after a quiet period goes out at once.
                Ok(()) = load.changed(), if self.coalesce_until.is_none() => {
                    load.mark_unchanged();
                    let send_at = self.last_update_at + self.shared.timing.coalesce;
                    if Instant::now() >= send_at {
                        want(&mut self.wants.state, Publish::Changes);
                    } else {
                        self.coalesce_until = Some(send_at);
                    }
                }
                () = sleep_until_or_pending(self.coalesce_until) => {
                    self.coalesce_until = None;
                    // Everything changed until now is in this sample.
                    load.mark_unchanged();
                    want(&mut self.wants.state, Publish::Changes);
                }
                () = sleep_until_or_pending(heartbeat_at) => {
                    if self.awaiting.len() >= MAX_UNANSWERED_FRAMES {
                        // No extra heartbeat while the window is full: the update that goes
                        // out when an ack frees a slot renews freshness.
                        self.last_update_at = Instant::now();
                    } else {
                        want(&mut self.wants.state, Publish::Heartbeat);
                    }
                }
                () = sleep_until_or_pending(self.next_token_check) => {
                    self.next_token_check = None;
                    self.wants.token = true;
                }
                () = sleep_until_or_pending(self.hello_retry_at) => {
                    self.hello_retry_at = None;
                    Counters::bump(&self.shared.counters.hello_retries);
                    want(&mut self.wants.hello, Publish::Full);
                }
            }
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-03 (SRD PRL-03): hello, then every model's state.
    fn start(&mut self) {
        // D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): the status reason, read
        // with the phase it explains. A role that has had no declaration yet withdrew nothing: its
        // streams read `NO_DECLARATION` (code `other`), never `pool withdrawn`.
        let withdrawn = {
            let phase = self.shared.phase.borrow();
            matches!(*phase, RolePhase::Withdrawn { .. }).then(|| {
                if self.shared.is_undeclared() {
                    NO_DECLARATION
                } else {
                    POOL_WITHDRAWN
                }
            })
        };
        if let Some(reason) = withdrawn {
            // The pool's declaration is gone, or not there yet: nothing to announce, nothing to
            // withdraw.
            self.quiet = true;
            self.withdrawn = true;
            self.shared.update_session(self.id, |report| {
                report.withdraw_reported = true;
                report.draining_reported = true;
            });
            self.set_state(MemberState::NotMember {
                reason: reason.to_owned(),
            });
            return;
        }
        self.schedule_token_check();
        want(&mut self.wants.hello, Publish::Full);
    }

    // D-PRL-03 (SRD PRL-03, PRL-06): send what is wanted while the ack window has room.
    /// Sends the wanted frames, most important first, while fewer than
    /// [`MAX_UNANSWERED_FRAMES`] wait for their ack. What does not fit stays wanted and goes out
    /// when an ack frees a slot; state then carries the latest value per model.
    async fn pump(&mut self) -> Result<(), End> {
        while self.awaiting.len() < MAX_UNANSWERED_FRAMES {
            if let Some(withdraw) = self.wants.withdraw.take() {
                self.write(ControlFrame::Withdraw(withdraw), Sent::Withdraw)
                    .await?;
                Counters::bump(&self.shared.counters.withdraws);
                self.quiet = true;
                self.withdrawn = true;
                continue;
            }
            if self.quiet {
                self.wants = Wants::default();
                return Ok(());
            }
            if self.wants.hello.is_some() && self.can_announce() {
                let publish = self.wants.hello.take().unwrap_or(Publish::Changes);
                self.send_hello(publish).await?;
                continue;
            }
            if std::mem::take(&mut self.wants.token) {
                self.refresh_token().await?;
                continue;
            }
            if let Some(publish) = self.wants.state.take() {
                if self.can_publish() {
                    self.publish(publish).await?;
                }
                continue;
            }
            return Ok(());
        }
        Ok(())
    }

    async fn write(&mut self, frame: ControlFrame, sent: Sent) -> Result<(), End> {
        let written = tokio::time::timeout(
            self.shared.timing.write_timeout,
            write_control_frame(&mut self.send, &frame),
        )
        .await;
        match written {
            Ok(Ok(())) => {
                if self.awaiting.is_empty() {
                    self.waiting_since = Some(Instant::now());
                }
                self.awaiting.push_back(Awaiting {
                    epoch: self.epoch,
                    sent,
                });
                Ok(())
            }
            Ok(Err(error)) => Err(End::Failed(format!("writing a control frame: {error}"))),
            Err(_) => Err(End::Failed("writing a control frame timed out".to_owned())),
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-10), D-DSC-05 (SRD DSC-05, OBS-11), D-SG-08 (SRD DSC-07):
    // the announcement, with the handshake's identity, a fresh revision and the coverage.
    /// Sends `poolHello` (unless it would repeat the last one), then wants the state `publish`
    /// asks for. Models no longer declared are forgotten: Stargate drops their state on the hello.
    async fn send_hello(&mut self, publish: Publish) -> Result<(), End> {
        let declaration = self.shared.declaration.borrow().clone();
        let mut hello = declaration.hello(
            &self.ctx.session.replica_id,
            self.ctx.session.incarnation,
            0,
            self.shared.connected.ids(),
        );
        if publish != Publish::Full && self.last_hello.as_ref() == Some(&hello) {
            return Ok(());
        }
        self.last_hello = Some(hello.clone());
        let generation = hello.declaration_generation;
        // D-PRL-02 (SRD PRL-02, DSC-07): a recreated declaration. A sibling's `withdraw` may have
        // dropped this replica with the old generation, and Stargate then admits this hello as
        // from a new member, which holds no state yet, with the same ack as a re-announcement:
        // the full state follows.
        let publish = if is_higher_generation(generation, self.announced_generation) {
            Publish::Full
        } else {
            publish
        };
        let revision = self.shared.next_revision();
        hello.revision = revision;
        let models = declaration.model_names();
        let sent = Sent::Hello {
            models: models.clone(),
            generation,
        };
        self.write(ControlFrame::PoolHello(hello), sent).await?;
        Counters::bump(&self.shared.counters.hellos);
        self.last_hello_revision = revision;
        self.announced_generation = generation;
        if !self.member {
            self.set_state(MemberState::Joining);
        }
        self.announced = models;
        let announced = &self.announced;
        self.published.retain(|model, _| announced.contains(model));
        if publish == Publish::Full {
            self.published.clear();
        }
        want(&mut self.wants.state, publish.max(Publish::Changes));
        Ok(())
    }

    // D-PRL-03 (SRD PRL-03, PRL-06, PRL-10), D-PRL-05 (SRD PRL-07, PRL-09), D-PRL-08 (SRD PRL-03,
    // SEL-04): state from the load source; unknown stays unknown.
    async fn publish(&mut self, publish: Publish) -> Result<(), End> {
        let draining = match self.phase() {
            RolePhase::Withdrawn { .. } => return Ok(()),
            RolePhase::ReplicaDraining => true,
            RolePhase::Serving => false,
        };
        let pool_draining = self.drain.draining;
        let now_ms = unix_ms(SystemTime::now());
        let mut shares: BTreeMap<String, PoolShare> = BTreeMap::new();
        for share in self.shared.load.shares() {
            shares.entry(share.model.clone()).or_insert(share);
        }
        let mut entries = Vec::new();
        for model in &self.announced {
            let mut share = shares
                .remove(model)
                .unwrap_or_else(|| PoolShare::unknown(model.clone()));
            if draining {
                // D-PRL-02 (SRD PRL-02), D-PXY-06 (SRD PXY-09): the replica's own drain is its
                // models' status, never the pool's desired state.
                share.status = Some(ModelStatus::Draining);
                share.state_observed_at_unix_ms = Some(now_ms);
            } else if pool_draining && share.status == Some(ModelStatus::Active) {
                // D-SG-23 (SRD MDL-07, DSC-11), D-PXY-06 (SRD PXY-09, MDL-09): this stream's
                // Stargate drains the pool: an active model is reported draining to it. An
                // inactive or unknown one stays so (Stargate routes continuing turns to a
                // draining model during a pool drain). Admission is unchanged.
                share.status = Some(ModelStatus::Draining);
                share.state_observed_at_unix_ms = Some(now_ms);
            }
            let changed = publish == Publish::Full
                || self
                    .published
                    .get(model)
                    .is_none_or(|previous| !same_state(previous, &share));
            if changed {
                self.published.insert(model.clone(), share.clone());
                entries.push(ModelState::from(share));
            }
        }
        if entries.is_empty() && publish != Publish::Heartbeat {
            return Ok(());
        }
        // The declaration holds at most MAX_MODELS_PER_FRAME models, so one frame carries them.
        let revision = self.shared.next_revision();
        let empty = entries.is_empty();
        let update = StateUpdate {
            revision,
            models: entries,
            observed_at_unix_ms: Some(now_ms),
        };
        let sent = Sent::State {
            revision,
            draining_report: draining && publish == Publish::Full,
        };
        self.write(ControlFrame::StateUpdate(update), sent).await?;
        Counters::bump(if empty {
            &self.shared.counters.heartbeats
        } else {
            &self.shared.counters.state_updates
        });
        self.last_update_at = Instant::now();
        Ok(())
    }

    fn on_phase(&mut self) {
        let phase = self.phase();
        if !matches!(phase, RolePhase::Withdrawn { .. }) {
            // D-PRL-02 (SRD PRL-02, DSC-07): the withdrawal ended before this stream's `withdraw`
            // found a free slot in the ack window. It is superseded: sent now, it would drop the
            // pool the new declaration announces, and leave the stream quiet.
            self.wants.withdraw = None;
        }
        match phase {
            // D-PRL-02 (SRD PRL-02, DSC-07): a declaration with a higher generation ended the
            // withdrawal: announce it again, in full.
            RolePhase::Serving => {
                if self.withdrawn && !self.went_away {
                    self.rejoin();
                }
            }
            RolePhase::ReplicaDraining => {
                // D-PRL-02 (SRD PRL-02, DSC-07): a draining replica rejoins draining.
                if self.withdrawn && !self.went_away {
                    self.rejoin();
                }
                if self.quiet || !self.can_publish() {
                    // Stargate does not route to this replica on this stream: nothing to report.
                    self.shared
                        .update_session(self.id, |report| report.draining_reported = true);
                } else {
                    want(&mut self.wants.state, Publish::Full);
                }
            }
            // D-PRL-02 (SRD PRL-02, DSC-07): the declaration was deleted.
            RolePhase::Withdrawn { reason, generation } => {
                if self.quiet {
                    self.withdrawn |= !self.went_away;
                    self.shared
                        .update_session(self.id, |report| report.withdraw_reported = true);
                } else {
                    self.wants.withdraw = Some(Withdraw {
                        reason,
                        declaration_generation: generation,
                    });
                }
            }
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): rejoin after a withdrawal, with the new declaration.
    /// The role left `Withdrawn`: Stargate dropped this pool at the withdraw, so the stream
    /// starts over as a new member would, with a full `poolHello` (the new generation) and full
    /// state, and its lifecycle reports reset for a later draining report or withdraw. A new
    /// epoch begins: answers to frames sent before it no longer count ([`Self::on_ack`]).
    ///
    /// Only a stream that sent its `withdraw` rejoins. One whose `withdraw` still waited for a
    /// slot in the ack window drops it ([`Self::on_phase`]); one that saw the withdrawal and its
    /// end as a single phase change (the phase watch keeps only the latest value) never sends
    /// it. Either way Stargate still counts it a member, and the new declaration reaches it as
    /// a `poolHello` with the new generation, as any declaration change does.
    fn rejoin(&mut self) {
        info!(
            stargate_id = %self.stargate,
            "the pool declaration is back with a higher generation; announcing the pool again"
        );
        self.epoch += 1;
        self.withdrawn = false;
        self.quiet = false;
        self.member = false;
        self.accepted.clear();
        self.published.clear();
        self.last_hello = None;
        self.refusal = None;
        self.hello_retry_at = None;
        self.hello_failures = 0;
        self.shared.update_session(self.id, |report| {
            report.withdraw_reported = false;
            report.draining_reported = false;
        });
        self.set_state(MemberState::Joining);
        self.schedule_token_check();
        want(&mut self.wants.hello, Publish::Full);
    }

    fn on_frame(&mut self, frame: ControlFrame) {
        match frame {
            ControlFrame::Ack(ack) => self.on_ack(ack.rejected_reason),
            ControlFrame::Drain(drain) => self.on_drain(drain),
            // D-SG-21 (SRD RES-08, DSC-03, SVC-03): Stargate drains; so does this tunnel.
            ControlFrame::GoAway(go_away) => {
                Counters::bump(&self.shared.counters.go_aways);
                info!(
                    stargate_id = %self.stargate,
                    reason = %go_away.reason,
                    drain_deadline_unix_ms = ?go_away.drain_deadline_unix_ms,
                    "Stargate is going away; draining its tunnel"
                );
                self.quiet = true;
                self.went_away = true;
                self.wants = Wants::default();
                self.coalesce_until = None;
                self.next_token_check = None;
                self.hello_retry_at = None;
                // Stargate stops answering after goAway: nothing waits for an ack any more.
                self.waiting_since = None;
                self.member = false;
                self.set_state(MemberState::NotMember {
                    reason: "Stargate is going away".to_owned(),
                });
                self.shared.update_session(self.id, |report| {
                    report.draining_reported = true;
                    report.withdraw_reported = true;
                });
                self.ctx.go_away.cancel();
                self.ctx.drain.cancel();
            }
            other => {
                self.note_rejection(None, &format!("unexpected {other} frame from Stargate"));
            }
        }
    }

    // D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-PXY-06 (SRD PXY-09, MDL-09): the pool's drain, top
    // down.
    /// Stargate sent the pool's drain. It replaces this stream's earlier one, in the role's
    /// shared state too ([`crate::control::RelayRole::pool_drain`]), and when it starts or ends a
    /// drain, the models' status follows on this stream with the next update. Not an answer to
    /// anything: the ack window (`awaiting`) is untouched, and nothing is sent back.
    fn on_drain(&mut self, drain: Drain) {
        Counters::bump(&self.shared.counters.drains_received);
        debug!(
            stargate_id = %self.stargate,
            draining = drain.draining,
            deadline_unix_ms = ?drain.deadline_unix_ms,
            names = ?drain.names,
            "drain received"
        );
        let changed = drain.draining != self.drain.draining;
        self.shared
            .record_drain(self.id, &self.stargate, drain.clone());
        self.drain = drain;
        if changed {
            want(&mut self.wants.state, Publish::Changes);
        }
    }

    fn on_ack(&mut self, rejected_reason: Option<String>) {
        let Some(Awaiting { epoch, sent }) = self.awaiting.pop_front() else {
            self.note_rejection(None, "ack without a frame to answer");
            return;
        };
        self.waiting_since = (!self.awaiting.is_empty()).then(Instant::now);
        // D-PRL-02 (SRD PRL-02, DSC-07): an answer from before the latest rejoin says nothing
        // about the pool as announced now, nor about a later `withdraw` or draining report. Only
        // a token refresh, which is about the connection's credential, still counts.
        if epoch != self.epoch && !matches!(sent, Sent::TokenRefresh { .. }) {
            return;
        }
        // Answered, accepted or not: the lifecycle waiters only need Stargate to have seen it.
        match &sent {
            Sent::State {
                draining_report: true,
                ..
            } => self
                .shared
                .update_session(self.id, |report| report.draining_reported = true),
            // D-PRL-02 (SRD PRL-02, DSC-07): Stargate dropped the pool, this replica included;
            // the status says so before the waiter in `withdraw` returns.
            Sent::Withdraw => {
                self.member = false;
                self.set_state(MemberState::NotMember {
                    reason: POOL_WITHDRAWN.to_owned(),
                });
                self.shared
                    .update_session(self.id, |report| report.withdraw_reported = true);
            }
            _ => {}
        }
        match (sent, rejected_reason) {
            // D-PRL-02 (SRD PRL-02, DSC-07): an announcement answered after this stream withdrew
            // the pool (its `withdraw` sent, or the withdrawal learned from a refusal) does not
            // make it a member again: nothing more is announced on it.
            (Sent::Hello { .. }, None) if self.withdrawn => {}
            (Sent::Hello { models, .. }, None) => {
                self.member = true;
                self.accepted = models;
                // A later hello was accepted: an earlier refusal no longer applies.
                self.refusal = None;
                self.hello_retry_at = None;
                self.hello_failures = 0;
                self.set_state(MemberState::Member);
            }
            (Sent::Hello { generation, .. }, Some(reason)) => {
                self.on_hello_refused(generation, reason);
            }
            (Sent::State { revision, .. }, Some(reason)) if reason.starts_with(NOT_A_MEMBER) => {
                self.on_not_a_member(revision, reason);
            }
            // D-SEC-03 (SRD PSA-06): the new credential counts only once Stargate accepted it.
            (Sent::TokenRefresh { expires_at }, None) => {
                self.token_in_flight = false;
                self.token_expires_at = Some(expires_at);
                debug!(stargate_id = %self.stargate, "tokenRefresh accepted");
                self.schedule_token_check();
            }
            // D-SEC-03 (SRD PSA-06): a refused refresh (for example a signing key Stargate has not
            // loaded yet) leaves the presented credential in place: offer again, while it lasts.
            (Sent::TokenRefresh { .. }, Some(reason)) => {
                self.token_in_flight = false;
                self.note_rejection(Some("token_refresh"), &reason);
                if reason.ends_with(CREDENTIAL_REVOKED) {
                    // Stargate ends the tunnel; the replica redials with a fresh token.
                    warn!(
                        stargate_id = %self.stargate,
                        reason,
                        "Stargate revoked this tunnel's credential"
                    );
                } else {
                    self.next_token_check = Some(Instant::now() + self.shared.timing.token_retry);
                }
            }
            (sent, Some(reason)) => self.note_rejection(Some(sent.kind()), &reason),
            (_, None) => {}
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04): a refused announcement is retried only when retrying can
    // help; otherwise it is a configuration error, reported in the status.
    fn on_hello_refused(&mut self, generation: Option<u64>, reason: String) {
        self.note_rejection(Some("pool_hello"), &reason);
        if reason.starts_with(POOL_WITHDRAWN) {
            self.on_pool_withdrawn(generation, reason);
            return;
        }
        if self.member {
            // Stargate keeps the announcement it accepted last: keep publishing for its models.
            self.announced = self.accepted.clone();
            let announced = &self.announced;
            self.published.retain(|model, _| announced.contains(model));
            self.last_hello = None;
        } else {
            // Stargate holds no state of this stream: the next accepted hello is followed by all
            // of it.
            self.wants.state = None;
            self.published.clear();
            self.set_state(MemberState::NotMember {
                reason: reason.clone(),
            });
            self.report_unrouted();
        }
        if is_permanent_refusal(&reason) {
            self.refusal = Some(reason.clone());
            warn!(
                stargate_id = %self.stargate,
                reason,
                "Stargate refuses this pool's announcement; fix the pool declaration or identity"
            );
            return;
        }
        let backoff = BackoffConfig {
            initial: self.shared.timing.hello_retry_initial,
            max: self.shared.timing.hello_retry_max,
            reset_after: Duration::ZERO,
        };
        let delay = jittered_delay(&backoff, self.hello_failures, random_unit());
        self.hello_failures = self.hello_failures.saturating_add(1);
        self.hello_retry_at = Some(Instant::now() + delay);
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): this Stargate replica holds the pool's tombstone: a sibling
    // replica read the deletion first.
    /// Stargate refused the `poolHello` announcing `generation` with `pool withdrawn`. The role
    /// withdraws at the tombstone's generation (named in the refusal; else the refused
    /// announcement's): this stream goes quiet and sends nothing (its Stargate replica knows),
    /// the other streams send `withdraw` at that generation ([`Self::on_phase`]) so Stargate
    /// replicas without the tombstone get it, the embedder sees [`RolePhase::Withdrawn`] and
    /// closes its tunnels, and only a declaration with a higher generation rejoins. When the
    /// declaration is newer than the tombstone already, the refusal is of an older announcement:
    /// the new one goes out instead.
    fn on_pool_withdrawn(&mut self, announced: Option<u64>, reason: String) {
        let generation = tombstone_generation(&reason).or(announced);
        if self.shared.learn_withdrawal(&reason, generation) {
            warn!(
                stargate_id = %self.stargate,
                reason,
                generation = ?generation,
                "Stargate refuses this pool's announcement: the pool was withdrawn; withdrawing it \
                 on every stream until a declaration with a higher generation arrives"
            );
            // Quiet before this stream sees the phase change, so it sends no `withdraw`.
            self.quiet = true;
            self.withdrawn = true;
            self.member = false;
            self.wants = Wants::default();
            self.set_state(MemberState::NotMember { reason });
            self.shared
                .update_session(self.id, |report| report.withdraw_reported = true);
            return;
        }
        if matches!(self.phase(), RolePhase::Withdrawn { .. }) {
            return;
        }
        self.member = false;
        self.wants.state = None;
        self.published.clear();
        self.set_state(MemberState::NotMember { reason });
        want(&mut self.wants.hello, Publish::Full);
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): Stargate cleared this replica (for example the pool was
    // withdrawn by another replica): announce again, with the full state.
    fn on_not_a_member(&mut self, revision: u64, reason: String) {
        // Sent before the latest hello, which answers it already.
        if revision < self.last_hello_revision {
            return;
        }
        self.member = false;
        if self.quiet {
            return;
        }
        self.published.clear();
        self.wants.state = None;
        if !self.can_announce() {
            // The latest hello was refused itself: it is retried on its own schedule, or (refused
            // for good) not at all. The status keeps the hello's refusal, the reason to act on.
            self.note_rejection(Some("state_update"), &reason);
            if !matches!(self.state, MemberState::NotMember { .. }) {
                let reason = self.refusal.clone().unwrap_or(reason);
                self.set_state(MemberState::NotMember { reason });
            }
            self.report_unrouted();
            return;
        }
        if !matches!(self.state, MemberState::NotMember { .. }) {
            Counters::bump(&self.shared.counters.reannouncements);
            info!(
                stargate_id = %self.stargate,
                "Stargate no longer counts this replica as a member; announcing again"
            );
            self.set_state(MemberState::NotMember { reason });
        }
        want(&mut self.wants.hello, Publish::Full);
    }

    /// While the replica drains, a stream whose Stargate does not count it a member, and that
    /// announces nothing for now, has nothing to report: Stargate routes nothing to it.
    fn report_unrouted(&self) {
        if self.phase() == RolePhase::ReplicaDraining {
            self.shared
                .update_session(self.id, |report| report.draining_reported = true);
        }
    }

    /// Counts a rejection and logs it, the first few per stream at `warn`, then one in
    /// [`REJECTION_LOG_EVERY`].
    fn note_rejection(&mut self, frame: Option<&'static str>, reason: &str) {
        Counters::bump(&self.shared.counters.rejections);
        self.rejections += 1;
        let frame = frame.unwrap_or("none");
        if self.rejections <= REJECTION_LOG_FIRST
            || self.rejections.is_multiple_of(REJECTION_LOG_EVERY)
        {
            warn!(
                stargate_id = %self.stargate,
                frame,
                reason,
                rejections = self.rejections,
                "control frame rejected"
            );
        } else {
            debug!(stargate_id = %self.stargate, frame, reason, "control frame rejected");
        }
    }

    // D-SEC-03 (SRD PSA-02, PSA-06): when the presented credential is due for refresh.
    fn schedule_token_check(&mut self) {
        self.next_token_check = match (&self.shared.token, self.token_expires_at) {
            (Some(_), Some(expires_at)) => {
                let now = self.shared.clock.now();
                let due = refresh_time(expires_at, now);
                Some(Instant::now() + due.duration_since(now).unwrap_or(Duration::ZERO))
            }
            _ => None,
        };
    }

    // D-SEC-03 (SRD PSA-02, PSA-06): present the rotated token before the current one expires;
    // retried every `token_retry` until it is accepted or the presented token has expired.
    async fn refresh_token(&mut self) -> Result<(), End> {
        let (Some(provider), Some(presented)) = (self.shared.token.clone(), self.token_expires_at)
        else {
            return Ok(());
        };
        if self.token_in_flight {
            return Ok(());
        }
        if self.shared.clock.now() >= presented {
            warn!(
                stargate_id = %self.stargate,
                "the presented pool token has expired; Stargate closes the tunnel and it is redialed"
            );
            return Ok(());
        }
        let retry = Instant::now() + self.shared.timing.token_retry;
        let token = match provider.token().await {
            Ok(token) => token,
            Err(error) => {
                warn!(%error, "reading the pool token for tokenRefresh failed");
                self.next_token_check = Some(retry);
                return Ok(());
            }
        };
        match token.expires_at() {
            Some(expires_at) if expires_at > presented => {
                let frame = ControlFrame::TokenRefresh(TokenRefresh {
                    token: token.expose().to_owned(),
                });
                self.write(frame, Sent::TokenRefresh { expires_at }).await?;
                self.token_in_flight = true;
                Counters::bump(&self.shared.counters.token_refreshes);
                // D-SEC-10 (SRD SEC-L2-06, OBS-06): the token itself is never logged.
                debug!(stargate_id = %self.stargate, "sent tokenRefresh");
            }
            _ => {
                debug!("pool token not rotated yet; checking again");
                self.next_token_check = Some(retry);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::control::{Admission, ModelStats};

    fn share(queue: u64) -> PoolShare {
        PoolShare {
            model: "model-a".to_owned(),
            status: Some(ModelStatus::Active),
            admission: Some(Admission::Open),
            state_observed_at_unix_ms: Some(1),
            stats: ModelStats {
                queue_size: Some(queue),
                stats_observed_at_unix_ms: Some(1),
                ..ModelStats::default()
            },
            stats_observed_at_unix_ms: Some(1),
        }
    }

    // D-PRL-03 (SRD PRL-03): a change is a change of value, not of observation time.
    #[test]
    fn observation_times_alone_are_not_a_change() {
        let mut later = share(3);
        later.state_observed_at_unix_ms = Some(2);
        later.stats_observed_at_unix_ms = Some(2);
        later.stats.stats_observed_at_unix_ms = Some(2);
        assert!(same_state(&share(3), &later));
        assert!(!same_state(&share(3), &share(4)));
        let mut draining = share(3);
        draining.status = Some(ModelStatus::Draining);
        assert!(!same_state(&share(3), &draining));
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-02 (SRD PRL-02, DSC-07): Stargate's hello refusals
    // (nvcf `tunnel/reverse/control.rs` `on_hello` and `join`, `routing_state/pool_view.rs` for
    // the withdrawal fence), sorted into those a retry cannot fix and those it can.
    #[test]
    fn hello_refusals_are_permanent_or_transient() {
        for permanent in [
            "poolHello replica_id and incarnation must match the handshake",
            "identity lacks the publish right",
            "routing key is not the one declared for this pool",
            "unknown backend kind \"vllm-x\"",
            "stale incarnation: this replica was seen with incarnation 7",
            "pool withdrawn at generation 5",
            "pool withdrawn without a generation after this replica started",
        ] {
            assert!(is_permanent_refusal(permanent), "{permanent}");
        }
        for transient in [
            "membership ended while joining; send poolHello again",
            "pool already registers over the registration stream",
            "pool is a member under another routing key",
            "inference_server_id 'pool-a' is already registered",
            "not a member: send poolHello first",
        ] {
            assert!(!is_permanent_refusal(transient), "{transient}");
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): the tombstone's generation, from Stargate's refusal text;
    // anything unexpected is no generation, never a panic.
    #[test]
    fn the_tombstone_generation_is_read_from_the_refusal() {
        for (reason, generation) in [
            ("pool withdrawn at generation 7", Some(7)),
            (
                "pool withdrawn at generation 1796083200000",
                Some(1_796_083_200_000),
            ),
            (
                "pool withdrawn at generation 18446744073709551615",
                Some(u64::MAX),
            ),
            ("pool withdrawn at generation 12 (tombstone held)", Some(12)),
            ("pool withdrawn at generation 12; retry later", Some(12)),
            ("pool withdrawn at generation 0", None),
            ("pool withdrawn at generation 18446744073709551616", None),
            ("pool withdrawn at generation ", None),
            ("pool withdrawn at generation", None),
            ("pool withdrawn at generation -3", None),
            ("pool withdrawn at generation x7", None),
            ("pool withdrawn at generation +7", None),
            ("pool withdrawn at generation \u{0661}\u{0662}", None),
            (
                "pool withdrawn without a generation after this replica started",
                None,
            ),
            ("pool withdrawn", None),
            ("POOL WITHDRAWN AT GENERATION 7", None),
            ("", None),
        ] {
            assert_eq!(tombstone_generation(reason), generation, "{reason:?}");
        }
    }
}
