// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One long-running tunnel to one Stargate replica: connect, serve, reconnect with jittered
//! backoff, stop on shutdown (SDD 3.5, D-PXY-01; SRD PXY-01, RES-07).
//!
//! Ported from nvcf `pylon-lib/src/registration/reverse_tunnel.rs` `run_reverse_tunnel_loop` and
//! `wait_for_reverse_tunnel_retry`. Kept: a 1 s to 30 s backoff that doubles per failure, reset
//! after a connection that stayed up 60 s; a status channel the caller watches (Pylon's
//! `ReverseTunnelState`, used for readiness). Changed:
//!
//! - Every delay is jittered (SRD RES-07); Pylon's was not.
//! - No registration coupling: Pylon followed the endpoint its gRPC registration ack named, while
//!   an L2 pool proxy is given the replica directly (from discovery, D-DSC-01). Following the
//!   discovered set (D-DSC-03) is `crate::discovery::TunnelSet`, which builds its tunnels with
//!   [`ReplicaTunnel::stop_after_go_away`].
//! - When [`ReplicaTunnel::run`] returns, the control hook forgets the replica
//!   ([`crate::client::ControlStreamHook::forget`]): the relay's status keeps no entry for a
//!   replica whose tunnel ended for good (D-PXY-05).
//! - New (SDD 5, D-DEP-12; SRD MDL-16, OBS-11): a refused handshake is reported to the control
//!   hook ([`crate::client::ControlStreamHook::refused`]), so a pool token Stargate does not
//!   accept shows in the relay's status and the membership metrics, not only in the log.

use std::collections::BTreeSet;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::client::{
    BackoffConfig, ConnectionEnd, ReplicaTarget, TunnelClient, TunnelError, TunnelHandler,
    TunnelSession,
};

/// Where a [`ReplicaTunnel`] stands, published on its status channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplicaStatus {
    /// Created; [`ReplicaTunnel::run`] has not started.
    Idle,
    /// Dialing and handshaking; `attempt` counts consecutive attempts, from 1.
    Connecting { attempt: u32 },
    /// Handshake accepted; serving request streams.
    Connected(TunnelSession),
    /// The last attempt failed or the connection ended; the next attempt starts after
    /// `retry_in`. `error` describes the failure (never the token, D-SEC-10).
    Retrying {
        attempt: u32,
        retry_in: Duration,
        error: String,
    },
    /// [`ReplicaTunnel::run`] returned: shutdown was requested.
    Stopped,
}

// D-PXY-01 (SRD PXY-01, RES-07): the per-replica connection, kept up until shutdown.
/// A tunnel to one Stargate replica, kept up until shutdown. Created by
/// [`TunnelClient::replica`]; does nothing until [`Self::run`].
pub struct ReplicaTunnel<H> {
    client: TunnelClient<H>,
    target: ReplicaTarget,
    status: watch::Sender<ReplicaStatus>,
    stop_after_go_away: bool,
    /// The Stargate ID the replica is listed under ([`Self::listed_as`]).
    listed_as: Option<String>,
}

impl<H> std::fmt::Debug for ReplicaTunnel<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplicaTunnel")
            .field("target", &self.target)
            .field("status", &*self.status.borrow())
            .finish_non_exhaustive()
    }
}

impl<H: TunnelHandler> ReplicaTunnel<H> {
    pub(crate) fn new(
        client: TunnelClient<H>,
        target: ReplicaTarget,
    ) -> (Self, watch::Receiver<ReplicaStatus>) {
        let (status, receiver) = watch::channel(ReplicaStatus::Idle);
        (
            Self {
                client,
                target,
                status,
                stop_after_go_away: false,
                listed_as: None,
            },
            receiver,
        )
    }

    /// The replica this tunnel dials.
    pub fn target(&self) -> &ReplicaTarget {
        &self.target
    }

    // D-SG-21 (SRD RES-08, DSC-03), D-DSC-03 (SRD PRL-05): after goAway the replica list decides.
    /// Makes [`Self::run`] return [`ReplicaEnd::GoneAway`] when Stargate's `goAway` drained the
    /// connection, or Stargate closed it with the GoAway code
    /// ([`crate::client::is_go_away_close`]; a pool proxy of protocol version 4 has no control
    /// stream), instead of redialing a replica that is leaving. For a caller that follows
    /// the replica list (`crate::discovery::TunnelSet`), which dials the replica again only
    /// when the list shows it back. Without it, the tunnel redials with backoff.
    pub fn stop_after_go_away(mut self) -> Self {
        self.stop_after_go_away = true;
        self
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): the name a refused handshake is reported under.
    /// The Stargate ID this replica is listed under (the replica list's `stargateId`). A refused
    /// handshake carries no Stargate ID, so the control hook learns the refusal under this name
    /// ([`crate::client::ControlStreamHook::refused`]); without it, under the replica's server
    /// name. `crate::discovery::TunnelSet` sets it for every listed replica.
    pub fn listed_as(mut self, stargate_id: impl Into<String>) -> Self {
        self.listed_as = Some(stargate_id.into());
        self
    }

    // D-PXY-01 (SRD PXY-01, RES-07): connect, serve, back off with jitter, repeat.
    /// Connects to the replica, serves its request streams, and reconnects whenever the
    /// connection fails or ends, until `shutdown` is cancelled. Returns after a graceful drain
    /// (see [`crate::client::TunnelConnection::serve`]) with the status [`ReplicaStatus::Stopped`],
    /// after telling the control hook to forget the replica
    /// ([`crate::client::ControlStreamHook::forget`]).
    ///
    /// Backoff (SRD RES-07): after the `n`-th consecutive failure (from 0) the delay is drawn
    /// uniformly from `[max(initial, hi / 2), hi]` with `hi = min(max, initial * 2^(n + 1))`, so
    /// with the defaults the delays are 1-2 s, 2-4 s, 4-8 s, 8-16 s, then 15-30 s. A rejected
    /// handshake counts as a failure, and so does every connection that ended, closed or drained,
    /// before it stayed up for [`BackoffConfig::reset_after`]; one that stayed up that long
    /// resets the schedule. So a connection that Stargate keeps ending early (a refused
    /// announcement, a replica going away, an unresponsive control stream) is redialed at a
    /// growing interval, never in a fast loop.
    ///
    /// A handshake Stargate refuses (a NACK, for example `authentication failed` for a pool
    /// token it does not accept) is reported to the control hook at once
    /// ([`crate::client::ControlStreamHook::refused`], under [`Self::listed_as`] or the server
    /// name), so the relay's status shows it within the attempt; it stands until a handshake is
    /// accepted or the tunnel ends. A transient failure (dial, TLS, timeout, a connection lost
    /// during the handshake) is not a refusal and changes no status.
    pub async fn run(self, shutdown: CancellationToken) -> ReplicaEnd {
        let config = self.client.config.clone();
        let mut backoff = Backoff::new(config.backoff.clone());
        // Names the control hook knows this replica by, one per connection that served or
        // handshake that was refused.
        let mut known_as = BTreeSet::new();
        // The name a standing refusal was reported under.
        let mut refused_as: Option<String> = None;
        let mut ended = ReplicaEnd::Shutdown;
        while !shutdown.is_cancelled() {
            let attempt = backoff.failures() + 1;
            self.status
                .send_replace(ReplicaStatus::Connecting { attempt });
            let error = tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                connected = self.client.connect(&self.target) => match connected {
                    Ok(connection) => {
                        let session = connection.session().clone();
                        info!(
                            server_name = %self.target.server_name,
                            remote_addr = %session.remote_address,
                            stargate_id = ?session.stargate_id,
                            protocol_version = session.protocol_version,
                            "tunnel to Stargate replica connected"
                        );
                        // An accepted handshake ends a standing refusal; a control stream, if
                        // any, reports from now on.
                        if let (Some(hook), Some(name)) = (&self.client.control, refused_as.take())
                        {
                            hook.forget(&name);
                        }
                        known_as.insert(
                            session
                                .stargate_id
                                .clone()
                                .unwrap_or_else(|| self.target.server_name.clone()),
                        );
                        self.status.send_replace(ReplicaStatus::Connected(session));
                        let went_away = connection.go_away_signal();
                        let connected_at = Instant::now();
                        let end = connection.serve(&shutdown).await;
                        if resets_backoff(&end, connected_at.elapsed(), config.backoff.reset_after) {
                            backoff.reset();
                        }
                        match end {
                            ConnectionEnd::Shutdown(_) => break,
                            // D-SG-21 (SRD RES-08, DSC-03): the replica is leaving (its `goAway`
                            // drained the tunnel, or it closed the tunnel with the GoAway code);
                            // whoever follows the replica list decides when to dial it again.
                            ConnectionEnd::Drained(_) | ConnectionEnd::Closed(_)
                                if self.stop_after_go_away && went_away.is_cancelled() =>
                            {
                                info!(
                                    server_name = %self.target.server_name,
                                    "Stargate replica went away; not redialing it"
                                );
                                ended = ReplicaEnd::GoneAway;
                                break;
                            }
                            ConnectionEnd::Drained(_) => "connection drained".to_owned(),
                            ConnectionEnd::Closed(error) => format!("connection closed: {error}"),
                        }
                    }
                    // D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09, PSA-10): Stargate
                    // answered and refused: that is this replica's status with it, at once.
                    Err(TunnelError::Rejected { reason }) => {
                        let name = self
                            .listed_as
                            .clone()
                            .unwrap_or_else(|| self.target.server_name.clone());
                        if let Some(hook) = &self.client.control {
                            hook.refused(&name, &reason);
                        }
                        known_as.insert(name.clone());
                        refused_as = Some(name);
                        TunnelError::Rejected { reason }.to_string()
                    }
                    Err(error) => error.to_string(),
                },
            };
            let retry_in = backoff.next_delay();
            warn!(
                server_name = %self.target.server_name,
                dial_addr = %self.target.dial_addr,
                error = %error,
                retry_in_ms = retry_in.as_millis(),
                "tunnel to Stargate replica down; reconnecting"
            );
            self.status.send_replace(ReplicaStatus::Retrying {
                attempt,
                retry_in,
                error,
            });
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                () = tokio::time::sleep(retry_in) => {}
            }
        }
        // D-PXY-05 (SRD PXY-08): what the control hook kept about this replica goes with the
        // tunnel, so a replica that is gone leaves no entry behind.
        if let Some(hook) = &self.client.control {
            for stargate_id in &known_as {
                hook.forget(stargate_id);
            }
        }
        self.status.send_replace(ReplicaStatus::Stopped);
        ended
    }
}

/// Why [`ReplicaTunnel::run`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicaEnd {
    /// `shutdown` was cancelled.
    Shutdown,
    /// Stargate sent `goAway` and the tunnel drained, or Stargate closed the tunnel with the
    /// GoAway code; returned only by a tunnel built with [`ReplicaTunnel::stop_after_go_away`].
    GoneAway,
}

// D-PXY-01 (SRD RES-07): which ends of a connection start the schedule over.
/// Whether a connection that ended with `end` after `lived` resets the backoff: only one that
/// stayed up at least `reset_after`, whether it closed or drained. A short-lived drain (after
/// `goAway`, an unresponsive or refused control stream) keeps backing off. A shutdown ends the
/// loop and resets nothing.
pub(crate) fn resets_backoff(end: &ConnectionEnd, lived: Duration, reset_after: Duration) -> bool {
    match end {
        ConnectionEnd::Shutdown(_) => false,
        ConnectionEnd::Drained(_) | ConnectionEnd::Closed(_) => lived >= reset_after,
    }
}

// D-PXY-01 (SRD RES-07): jittered exponential backoff.
/// Consecutive-failure counter and delay schedule of [`ReplicaTunnel::run`].
#[derive(Debug)]
pub(crate) struct Backoff {
    config: BackoffConfig,
    failures: u32,
}

impl Backoff {
    pub(crate) fn new(config: BackoffConfig) -> Self {
        Self {
            config,
            failures: 0,
        }
    }

    pub(crate) fn failures(&self) -> u32 {
        self.failures
    }

    pub(crate) fn reset(&mut self) {
        self.failures = 0;
    }

    /// The delay before the next attempt, with fresh jitter; counts one more failure.
    pub(crate) fn next_delay(&mut self) -> Duration {
        let delay = jittered_delay(&self.config, self.failures, random_unit());
        self.failures = self.failures.saturating_add(1);
        delay
    }
}

/// The delay after `failures` consecutive failures for a random `unit` in `[0, 1]`: uniform over
/// `[max(initial, hi / 2), hi]` with `hi = min(max, initial * 2^(failures + 1))`.
pub(crate) fn jittered_delay(config: &BackoffConfig, failures: u32, unit: f64) -> Duration {
    let doubling = 2u32.saturating_pow(failures.saturating_add(1));
    let hi = config
        .initial
        .checked_mul(doubling)
        .unwrap_or(config.max)
        .min(config.max);
    let lo = (hi / 2).max(config.initial).min(hi);
    lo + (hi - lo).mul_f64(unit.clamp(0.0, 1.0))
}

/// A uniform value in `[0, 1)`. Jitter needs spread, not unpredictability: `RandomState` is seeded
/// per process from the OS and each new one differs, so an empty hash of it is a fresh value.
pub(crate) fn random_unit() -> f64 {
    let bits = RandomState::new().build_hasher().finish() >> 11;
    bits as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(value: f64) -> Duration {
        Duration::from_secs_f64(value)
    }

    // D-PXY-01 (SRD RES-07): delays stay within 1 s to 30 s, double, and carry jitter.
    #[test]
    fn backoff_schedule_is_bounded_doubling_and_jittered() {
        let config = BackoffConfig::default();
        let expected = [
            (1.0, 2.0),
            (2.0, 4.0),
            (4.0, 8.0),
            (8.0, 16.0),
            (15.0, 30.0),
            (15.0, 30.0),
        ];
        for (failures, (lo, hi)) in expected.into_iter().enumerate() {
            let failures = failures as u32;
            assert_eq!(jittered_delay(&config, failures, 0.0), secs(lo));
            assert_eq!(jittered_delay(&config, failures, 1.0), secs(hi));
            let mid = jittered_delay(&config, failures, 0.5);
            assert!(secs(lo) < mid && mid < secs(hi));
        }
        assert_eq!(jittered_delay(&config, u32::MAX, 1.0), secs(30.0));
        assert_eq!(jittered_delay(&config, 40, 0.0), secs(15.0));

        let mut backoff = Backoff::new(config.clone());
        let delays: Vec<_> = (0..64).map(|_| backoff.next_delay()).collect();
        assert!(delays.iter().all(|d| secs(1.0) <= *d && *d <= secs(30.0)));
        assert!(
            delays[10..].windows(2).any(|pair| pair[0] != pair[1]),
            "jitter makes repeated delays differ"
        );
        assert_eq!(backoff.failures(), 64);
        backoff.reset();
        let first = backoff.next_delay();
        assert!(secs(1.0) <= first && first <= secs(2.0));
    }

    // D-PXY-01 (SRD RES-07): a connection that lived `reset_after`, closed or drained, starts the
    // schedule over; a short-lived one keeps backing off.
    #[test]
    fn backoff_resets_only_after_a_long_connection() {
        use crate::client::DrainReport;
        let reset_after = Duration::from_secs(60);
        let closed = || ConnectionEnd::Closed(quinn::ConnectionError::TimedOut);
        assert!(!resets_backoff(
            &closed(),
            Duration::from_secs(59),
            reset_after
        ));
        assert!(resets_backoff(
            &closed(),
            Duration::from_secs(60),
            reset_after
        ));
        assert!(
            !resets_backoff(
                &ConnectionEnd::Drained(DrainReport::default()),
                Duration::from_secs(5),
                reset_after
            ),
            "a short-lived drain keeps backing off"
        );
        assert!(resets_backoff(
            &ConnectionEnd::Drained(DrainReport::default()),
            Duration::from_secs(60),
            reset_after
        ));
        assert!(!resets_backoff(
            &ConnectionEnd::Shutdown(DrainReport::default()),
            Duration::from_secs(600),
            reset_after
        ));
    }

    #[test]
    fn backoff_with_equal_bounds_is_constant() {
        let config = BackoffConfig {
            initial: Duration::from_millis(50),
            max: Duration::from_millis(50),
            reset_after: Duration::from_secs(1),
        };
        for failures in 0..5 {
            assert_eq!(
                jittered_delay(&config, failures, 0.7),
                Duration::from_millis(50)
            );
        }
    }

    #[test]
    fn random_unit_is_in_range_and_varies() {
        let values: Vec<f64> = (0..32).map(|_| random_unit()).collect();
        assert!(values.iter().all(|value| (0.0..1.0).contains(value)));
        assert!(values.windows(2).any(|pair| pair[0] != pair[1]));
    }
}
