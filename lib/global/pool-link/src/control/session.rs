// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One control stream of the relay role: announce, publish, refresh, answer (SDD 3.6, D-PRL-01
//! to D-PRL-03; SDD 3.8, D-API-05; SDD 4.7, D-SEC-03).
//!
//! The rules of the Stargate side this follows are in nvcf
//! `src/libraries/rust/stargate/docs/pool-control-stream.md` ("What a Pool Proxy Must Send") and
//! `crates/stargate/src/tunnel/reverse/control.rs`: every proxy frame gets an `ack`, in order; a
//! frame is applied only if its revision is newer than the stream's (an empty `stateUpdate` may
//! repeat it); a `stateUpdate` from a replica that is not a member is rejected with
//! `not a member: send poolHello first`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::time::Instant;
use tracing::{debug, info, warn};

use crate::auth::refresh_time;
use crate::client::ControlContext;
use crate::control::role::{Counters, RolePhase, Shared};
use crate::state::PoolShare;
use crate::wire::ProtocolError;
use crate::wire::control::{
    ControlFrame, MAX_MODELS_PER_FRAME, ModelState, ModelStatus, PoolHello, StateUpdate,
    TokenRefresh, Withdraw, read_control_frame, write_control_frame,
};

/// Prefix of Stargate's rejection of a `stateUpdate` from a replica that is not a member
/// (nvcf `tunnel/reverse/control.rs`: `not a member: send poolHello first`).
pub(crate) const NOT_A_MEMBER: &str = "not a member";

/// Rejections logged at `warn` per stream before the log thins out to one in this many.
const REJECTION_LOG_FIRST: u64 = 5;
const REJECTION_LOG_EVERY: u64 = 100;

/// Frames that may wait for their ack. Stargate answers each frame at once; this many
/// unanswered frames means it stopped reading, and the stream ends.
const MAX_UNANSWERED: usize = 1024;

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

/// A frame sent and not answered yet. Stargate answers frames in order.
#[derive(Debug, Clone, Copy)]
enum Sent {
    Hello,
    State {
        revision: u64,
        draining_report: bool,
    },
    Withdraw,
    TokenRefresh,
}

impl Sent {
    fn kind(self) -> &'static str {
        match self {
            Self::Hello => "pool_hello",
            Self::State { .. } => "state_update",
            Self::Withdraw => "withdraw",
            Self::TokenRefresh => "token_refresh",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Publish {
    /// Every declared model.
    Full,
    /// Models whose state differs from what this stream last sent; nothing if none.
    Changes,
    /// Changed models, or an empty update if none (it renews freshness).
    Heartbeat,
}

/// Why a session ended.
enum End {
    /// The connection's serving ended; the control stream was finished.
    Closing,
    /// Stargate ended the control stream.
    StreamEnded,
    /// Reading or writing failed.
    Failed(String),
}

// D-API-05 (SRD PRL-01, PRL-03, DSC-04, DSC-07): one control stream per v2 connection.
/// Runs the control stream of one connection until the connection's serving ends. When the
/// stream ends any other way (Stargate ended it, or it failed), drains the tunnel so the replica
/// reconnects with a new stream.
pub(crate) async fn run_session(shared: Arc<Shared>, ctx: ControlContext) {
    let id = shared.register_session();
    let opened = tokio::select! {
        biased;
        () = ctx.closing.cancelled() => None,
        opened = ctx.connection.open_bi() => Some(opened),
    };
    let end = match opened {
        None => End::Closing,
        Some(Err(error)) => End::Failed(format!("opening the control stream: {error}")),
        Some(Ok((send, recv))) => {
            Session::new(shared.clone(), id, ctx.clone(), send)
                .run(recv)
                .await
        }
    };
    let stargate_id = ctx.session.stargate_id.as_deref().unwrap_or_default();
    match end {
        End::Closing => debug!(stargate_id, "control stream finished"),
        End::StreamEnded => {
            info!(
                stargate_id,
                "Stargate ended the control stream; draining the tunnel"
            );
            ctx.drain.cancel();
        }
        End::Failed(reason) => {
            warn!(
                stargate_id,
                reason, "control stream failed; draining the tunnel"
            );
            ctx.drain.cancel();
        }
    }
    shared.unregister_session(id);
}

struct Session {
    shared: Arc<Shared>,
    id: u64,
    ctx: ControlContext,
    send: quinn::SendStream,
    heartbeat: Duration,
    /// Frames sent and not answered yet, oldest first.
    awaiting: VecDeque<Sent>,
    /// What this stream last published per model; Stargate keeps it until a later entry or a
    /// `poolHello` without the model.
    published: BTreeMap<String, PoolShare>,
    /// Models of the last `poolHello`.
    announced: BTreeSet<String>,
    /// The last `poolHello` sent, revision zeroed, to skip re-sending an identical one.
    last_hello: Option<PoolHello>,
    last_hello_revision: u64,
    hello_rejected: bool,
    last_update_at: Instant,
    coalesce_until: Option<Instant>,
    /// Expiry of the credential Stargate holds for this stream: the handshake's token, then each
    /// refreshed one.
    token_expires_at: Option<SystemTime>,
    next_token_check: Option<Instant>,
    rejections: u64,
    /// After `goAway` or `withdraw`: send nothing more.
    quiet: bool,
}

impl Session {
    fn new(shared: Arc<Shared>, id: u64, ctx: ControlContext, send: quinn::SendStream) -> Self {
        let heartbeat = ctx
            .session
            .heartbeat
            .unwrap_or(shared.timing.default_heartbeat);
        let token_expires_at = ctx.session.token_expires_at;
        Self {
            shared,
            id,
            ctx,
            send,
            heartbeat,
            awaiting: VecDeque::new(),
            published: BTreeMap::new(),
            announced: BTreeSet::new(),
            last_hello: None,
            last_hello_revision: 0,
            hello_rejected: false,
            last_update_at: Instant::now(),
            coalesce_until: None,
            token_expires_at,
            next_token_check: None,
            rejections: 0,
            quiet: false,
        }
    }

    fn phase(&self) -> RolePhase {
        self.shared.phase.borrow().clone()
    }

    async fn run(mut self, recv: quinn::RecvStream) -> End {
        let mut declaration = self.shared.declaration.subscribe();
        let mut phase = self.shared.phase.subscribe();
        let mut load = self.shared.load_version.subscribe();
        let mut connected = self.shared.connected.subscribe();
        declaration.mark_unchanged();
        phase.mark_unchanged();
        load.mark_unchanged();
        connected.current();
        let mut read = read_frame(recv);
        if let Err(end) = self.start().await {
            return end;
        }
        loop {
            let heartbeat_at = (!self.quiet).then(|| self.last_update_at + self.heartbeat);
            let result = tokio::select! {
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
                        self.on_frame(frame).await
                    }
                    Ok(None) => return End::StreamEnded,
                    Err(error) => return End::Failed(format!("reading a control frame: {error}")),
                },
                Ok(()) = phase.changed() => {
                    phase.mark_unchanged();
                    self.on_phase().await
                }
                Ok(()) = declaration.changed() => {
                    declaration.mark_unchanged();
                    self.announce(Publish::Changes).await
                }
                _ = connected.changed() => self.announce(Publish::Changes).await,
                // D-PRL-03 (SRD PRL-03, PRL-06): changes are sent at most once per coalescing
                // window, measured from the last update (Pylon's `stats_update_coalesce`): the
                // first change after a quiet period goes out at once.
                Ok(()) = load.changed(), if self.coalesce_until.is_none() => {
                    load.mark_unchanged();
                    let send_at = self.last_update_at + self.shared.timing.coalesce;
                    if Instant::now() >= send_at {
                        self.publish(Publish::Changes).await
                    } else {
                        self.coalesce_until = Some(send_at);
                        Ok(())
                    }
                }
                () = sleep_until_or_pending(self.coalesce_until) => {
                    self.coalesce_until = None;
                    // Everything changed until now is in this sample.
                    load.mark_unchanged();
                    self.publish(Publish::Changes).await
                }
                () = sleep_until_or_pending(heartbeat_at) => self.publish(Publish::Heartbeat).await,
                () = sleep_until_or_pending(self.next_token_check) => self.check_token().await,
            };
            if let Err(end) = result {
                return end;
            }
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-PRL-03 (SRD PRL-03): hello, then every model's state.
    async fn start(&mut self) -> Result<(), End> {
        if matches!(self.phase(), RolePhase::Withdrawn { .. }) {
            // The pool's declaration is gone: nothing to announce, nothing to withdraw.
            self.quiet = true;
            self.shared.update_session(self.id, |report| {
                report.withdraw_reported = true;
                report.draining_reported = true;
            });
            return Ok(());
        }
        self.schedule_token_check();
        self.announce(Publish::Full).await
    }

    async fn write(&mut self, frame: ControlFrame, sent: Sent) -> Result<(), End> {
        if self.awaiting.len() >= MAX_UNANSWERED {
            return Err(End::Failed(format!(
                "Stargate left {MAX_UNANSWERED} control frames unanswered"
            )));
        }
        let written = tokio::time::timeout(
            self.shared.timing.write_timeout,
            write_control_frame(&mut self.send, &frame),
        )
        .await;
        match written {
            Ok(Ok(())) => {
                self.awaiting.push_back(sent);
                Ok(())
            }
            Ok(Err(error)) => Err(End::Failed(format!("writing a control frame: {error}"))),
            Err(_) => Err(End::Failed("writing a control frame timed out".to_owned())),
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-09), D-DSC-05 (SRD DSC-05, OBS-11), D-SG-08 (SRD DSC-07):
    // the announcement, with the handshake's identity, a fresh revision and the coverage.
    /// Sends `poolHello` (unless it would repeat the last one), then the state `publish` asks
    /// for. Models no longer declared are forgotten: Stargate drops their state on the hello.
    async fn announce(&mut self, publish: Publish) -> Result<(), End> {
        if self.quiet || matches!(self.phase(), RolePhase::Withdrawn { .. }) {
            return Ok(());
        }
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
        let revision = self.shared.next_revision();
        hello.revision = revision;
        self.write(ControlFrame::PoolHello(hello), Sent::Hello)
            .await?;
        Counters::bump(&self.shared.counters.hellos);
        self.last_hello_revision = revision;
        self.hello_rejected = false;
        self.announced = declaration.model_names();
        let announced = &self.announced;
        self.published.retain(|model, _| announced.contains(model));
        self.publish(publish).await
    }

    // D-PRL-03 (SRD PRL-03, PRL-06, PRL-10), D-PRL-05 (SRD PRL-07, PRL-09), D-PRL-08 (SRD PRL-03,
    // SEL-04): state from the load source; unknown stays unknown.
    async fn publish(&mut self, publish: Publish) -> Result<(), End> {
        if self.quiet {
            return Ok(());
        }
        let draining = match self.phase() {
            RolePhase::Withdrawn { .. } => return Ok(()),
            RolePhase::ReplicaDraining => true,
            RolePhase::Serving => false,
        };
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
        let draining_report = draining && publish == Publish::Full;
        let chunks: Vec<Vec<ModelState>> = if entries.is_empty() {
            vec![Vec::new()]
        } else {
            entries
                .chunks(MAX_MODELS_PER_FRAME)
                .map(<[ModelState]>::to_vec)
                .collect()
        };
        let last = chunks.len() - 1;
        for (index, models) in chunks.into_iter().enumerate() {
            let revision = self.shared.next_revision();
            let empty = models.is_empty();
            let update = StateUpdate {
                revision,
                models,
                observed_at_unix_ms: Some(now_ms),
            };
            let sent = Sent::State {
                revision,
                draining_report: draining_report && index == last,
            };
            self.write(ControlFrame::StateUpdate(update), sent).await?;
            Counters::bump(if empty {
                &self.shared.counters.heartbeats
            } else {
                &self.shared.counters.state_updates
            });
        }
        self.last_update_at = Instant::now();
        Ok(())
    }

    async fn on_phase(&mut self) -> Result<(), End> {
        match self.phase() {
            RolePhase::Serving => Ok(()),
            RolePhase::ReplicaDraining => {
                if self.quiet {
                    self.shared
                        .update_session(self.id, |report| report.draining_reported = true);
                    return Ok(());
                }
                self.publish(Publish::Full).await
            }
            // D-PRL-02 (SRD PRL-02, DSC-07): the declaration was deleted.
            RolePhase::Withdrawn { reason } => {
                if self.quiet {
                    self.shared
                        .update_session(self.id, |report| report.withdraw_reported = true);
                    return Ok(());
                }
                self.write(ControlFrame::Withdraw(Withdraw { reason }), Sent::Withdraw)
                    .await?;
                Counters::bump(&self.shared.counters.withdraws);
                self.quiet = true;
                Ok(())
            }
        }
    }

    async fn on_frame(&mut self, frame: ControlFrame) -> Result<(), End> {
        match frame {
            ControlFrame::Ack(ack) => self.on_ack(ack.rejected_reason).await,
            // D-SG-21 (SRD RES-08, DSC-03, SVC-03): Stargate drains; so does this tunnel.
            ControlFrame::GoAway(go_away) => {
                Counters::bump(&self.shared.counters.go_aways);
                info!(
                    stargate_id = self.ctx.session.stargate_id.as_deref().unwrap_or_default(),
                    reason = %go_away.reason,
                    drain_deadline_unix_ms = ?go_away.drain_deadline_unix_ms,
                    "Stargate is going away; draining its tunnel"
                );
                self.quiet = true;
                self.coalesce_until = None;
                self.next_token_check = None;
                self.shared.update_session(self.id, |report| {
                    report.draining_reported = true;
                    report.withdraw_reported = true;
                });
                self.ctx.drain.cancel();
                Ok(())
            }
            other => {
                self.note_rejection(None, &format!("unexpected {other} frame from Stargate"));
                Ok(())
            }
        }
    }

    async fn on_ack(&mut self, rejected_reason: Option<String>) -> Result<(), End> {
        let Some(sent) = self.awaiting.pop_front() else {
            self.note_rejection(None, "ack without a frame to answer");
            return Ok(());
        };
        // Answered, accepted or not: the lifecycle waiters only need Stargate to have seen it.
        match sent {
            Sent::State {
                draining_report: true,
                ..
            } => self
                .shared
                .update_session(self.id, |report| report.draining_reported = true),
            Sent::Withdraw => self
                .shared
                .update_session(self.id, |report| report.withdraw_reported = true),
            _ => {}
        }
        let Some(reason) = rejected_reason else {
            if let Sent::Hello = sent {
                self.hello_rejected = false;
            }
            return Ok(());
        };
        if reason.starts_with(NOT_A_MEMBER) {
            return self.on_not_a_member(sent).await;
        }
        if let Sent::Hello = sent {
            self.hello_rejected = true;
        }
        self.note_rejection(Some(sent), &reason);
        Ok(())
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): Stargate cleared this replica (for example the pool was
    // withdrawn by another replica): announce again, with the full state.
    async fn on_not_a_member(&mut self, sent: Sent) -> Result<(), End> {
        let Sent::State { revision, .. } = sent else {
            self.note_rejection(Some(sent), NOT_A_MEMBER);
            return Ok(());
        };
        // Sent before the latest hello, which answers it already.
        if revision < self.last_hello_revision || self.quiet {
            return Ok(());
        }
        // The latest hello was refused itself: announcing again would be refused too. Wait for
        // the next change, or for Stargate to close the stream for want of a hello.
        if self.hello_rejected {
            self.note_rejection(Some(sent), NOT_A_MEMBER);
            return Ok(());
        }
        Counters::bump(&self.shared.counters.reannouncements);
        info!(
            stargate_id = self.ctx.session.stargate_id.as_deref().unwrap_or_default(),
            "Stargate no longer counts this replica as a member; announcing again"
        );
        self.published.clear();
        self.announce(Publish::Full).await
    }

    /// Counts a rejection and logs it, the first few per stream at `warn`, then one in
    /// [`REJECTION_LOG_EVERY`].
    fn note_rejection(&mut self, sent: Option<Sent>, reason: &str) {
        Counters::bump(&self.shared.counters.rejections);
        self.rejections += 1;
        let frame = sent.map_or("none", Sent::kind);
        let stargate_id = self.ctx.session.stargate_id.as_deref().unwrap_or_default();
        if self.rejections <= REJECTION_LOG_FIRST
            || self.rejections.is_multiple_of(REJECTION_LOG_EVERY)
        {
            warn!(
                stargate_id,
                frame,
                reason,
                rejections = self.rejections,
                "control frame rejected"
            );
        } else {
            debug!(stargate_id, frame, reason, "control frame rejected");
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

    // D-SEC-03 (SRD PSA-02, PSA-06): present the rotated token before the current one expires.
    async fn check_token(&mut self) -> Result<(), End> {
        self.next_token_check = None;
        let (Some(provider), Some(presented)) = (self.shared.token.clone(), self.token_expires_at)
        else {
            return Ok(());
        };
        if self.quiet {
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
                self.write(frame, Sent::TokenRefresh).await?;
                Counters::bump(&self.shared.counters.token_refreshes);
                // D-SEC-10 (SRD SEC-L2-06, OBS-06): the token itself is never logged.
                debug!(
                    stargate_id = self.ctx.session.stargate_id.as_deref().unwrap_or_default(),
                    "sent tokenRefresh"
                );
                self.token_expires_at = Some(expires_at);
                self.schedule_token_check();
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
}
