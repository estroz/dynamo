// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The accounting feed: how a pool proxy replica tells its pool's relay replicas what it is
//! doing, and how a relay replica reads every proxy replica of its pool.
//!
//! Since the separate relay (SDD 0.68), a pool proxy publishes nothing to Stargate itself: its
//! tunnels carry requests only, and its readiness, accounting and drain reach Stargate through
//! this feed and the relay's control streams (`crate::relay`). The relay dials the proxies, not
//! the other way round: each relay replica watches the proxy Service's endpoints (its roster) and
//! dials every proxy replica's feed port, so proxies need no discovery of the relay.
//!
//! Implements:
//! - SDD 3.5, D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the proxy side ([`FeedServer`]): a QUIC
//!   listener with TLS on the feed port; the relay's first frame carries its projected
//!   service-account token (audience [`FEED_TOKEN_AUDIENCE`]), which the proxy checks through a
//!   [`FeedTokenValidator`] (the Kubernetes TokenReview API in production, [`token_review`]) and
//!   accepts only from the configured relay service account
//!   ([`FeedServerConfig::relay_account`]); then reports of the proxy's whole accounting per
//!   model, change-driven and coalesced ([`FeedServerConfig::coalesce`], default 50 ms, within the
//!   SDD's 10 to 100 ms), with a heartbeat ([`FeedServerConfig::heartbeat`], 1 s) that refreshes
//!   their time. The relay side ([`FeedClient`]): dial every roster endpoint, reconnect with
//!   jittered backoff, hand each report to a [`FeedSink`] (the relay's combiner) with its receipt
//!   time, which governs freshness.
//! - SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09): the proxy's own accounting is the load every kind
//!   reports, read from a [`LoadSource`] (moved here from the embedded relay role).
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): a replica's own drain ([`FeedServer::set_draining`])
//!   reports every model as draining over the feed; the relay forwards it.
//! - SDD 4.7, D-SEC-02 (SRD SEC-L2-02, PSA-01): the feed runs over TLS 1.3; the relay verifies the
//!   proxy's certificate against [`FeedClientConfig::trust`] and the endpoint's server name, so
//!   its token goes only to a verified proxy. Insecure trust is refused unless
//!   [`FeedClientConfig::allow_insecure_trust`] is set (development only; logged once at `warn`).
//! - SDD 3.4, D-SG-17 (SRD SEC-L2-08): a peer that has not authenticated holds only one of
//!   [`FeedServerConfig::max_pending_opens`] slots, for at most the open timeout; the relay slots
//!   ([`FeedServerConfig::max_connections`]) are taken after authentication.
//! - SDD 4.7, D-SEC-10 (SRD SEC-L2-06, OBS-06): the relay's token is never logged; refusals log
//!   the relay replica ID and the identity the validator returned, never the token.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): building a [`FeedServer`] or a [`FeedClient`] opens
//!   nothing; only [`FeedServer::bind`] (or [`FeedServer::run`]) binds a socket and
//!   [`FeedClient::run`] dials.
//!
//! # Wire
//!
//! The frames are `crate::wire::feed` (Cap'n Proto, in `schema/pool_link.capnp`): one QUIC
//! connection per relay replica and proxy replica, ALPN [`FEED_ALPN`], one bidirectional stream
//! the relay opens. Relay: `open` (version, token, relay replica ID). Proxy: `accept` (its replica
//! ID and incarnation as in its tunnel handshake, its heartbeat) or a refusal, then `report`s: the
//! whole accounting when a value changed, else, at the heartbeat, a report without models that
//! only advances the time. The proxy closes a connection whose token has expired
//! ([`FEED_CLOSE_TOKEN_EXPIRED`]); the relay then reconnects at once with its current token.
//!
//! # What a proxy does (the Dynamo frontend, Pylon)
//!
//! ```text
//! let server = FeedServer::new(config, validator, load_source)?;  // opens nothing
//! let bound = server.bind()?;                                       // the feed port
//! tokio::spawn(bound.serve(shutdown.clone()));
//! // whenever the accounting changes:
//! server.load_changed();
//! // on SIGTERM, before draining the tunnels:
//! server.set_draining(true);
//! server.await_reported(Duration::from_secs(2)).await;   // the report left for every relay
//! tokio::time::sleep(RELAY_PUBLISH_GRACE).await;         // the relays publish it to Stargate
//! // now drain the tunnels
//! ```
//!
//! # Design notes
//!
//! - Design note (D-PXY-15): the SDD lists "in flight and queued by phase and priority". The
//!   report carries what Stargate reads, Stargate's `ModelStats` fields: queued and in flight by
//!   phase (`queue_size`, `input_processing_queries`, `output_generation_queries`), queue time by
//!   priority (`queue_time_estimate_ms_by_priority`), token rates, max concurrency. Counts per
//!   priority have no reader yet and are not carried; adding them is an additive field.
//! - Design note (D-PXY-15, D-SEC-02): the proxy's server certificate is the binary's to supply
//!   ([`FeedServerTls`]): a certificate for the proxy Service's DNS name from the cluster's
//!   issuer, which the relay verifies with [`FeedClientConfig::trust`] and the roster's server
//!   name. The relay authenticates with its token; the proxy's certificate keeps the relay from
//!   reading a feed from anything but a proxy, and the NetworkPolicy limits the port to relay pods.
//! - Design note (D-PXY-15): the token is checked once per connection, and the connection ends
//!   when the token's `exp` passes ([`FEED_CLOSE_TOKEN_EXPIRED`]), so a relay keeps reading only
//!   while its credential is valid without a token refresh frame on the feed. The relay redials
//!   at once; the gap is far shorter than the freshness window.
//! - Design note (D-PRL-04, D-PXY-15): a report carries the whole accounting, not per-model
//!   deltas: the relay forwards it whole into its per-proxy entry (`ProxyState`), which Stargate
//!   takes whole. A pool proxy serves few models, so the cost is small.

mod auth;
mod client;
mod server;

#[cfg(test)]
mod tests;

use std::time::Duration;

pub use auth::{
    FeedAuthError, FeedTokenValidator, ServiceAccountName, StaticTokenValidator, token_review,
};
pub use client::{
    DEFAULT_FEED_IDLE_TIMEOUT, FeedClient, FeedClientConfig, FeedSink, FeedState, ProxyEndpoint,
    ProxyReport,
};
pub use server::{
    BoundFeedServer, DEFAULT_FEED_MAX_CONNECTIONS, DEFAULT_FEED_MAX_PENDING_OPENS,
    DEFAULT_FEED_OPEN_TIMEOUT, DEFAULT_FEED_WRITE_TIMEOUT, FeedServer, FeedServerConfig,
    FeedServerStats, FeedServerTls,
};

use crate::state::PoolShare;

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed's names, shared by both sides.
/// The audience of the relay's projected service-account token for the feed (decided
/// 2026-12-09). No other service accepts it, so the token grants nothing but the feed.
pub const FEED_TOKEN_AUDIENCE: &str = "l2-feed";

/// The ALPN protocol of the feed's QUIC connections, so a feed connection can never be taken for
/// a tunnel (which offers none) or the other way round.
pub const FEED_ALPN: &[u8] = b"l2-feed/1";

/// Default proxy heartbeat: a report at least this often (1 s, as the control stream's).
pub const DEFAULT_FEED_HEARTBEAT: Duration = Duration::from_secs(1);

/// Default coalescing window of change-driven reports (50 ms, within the SDD's 10 to 100 ms).
pub const DEFAULT_FEED_COALESCE: Duration = Duration::from_millis(50);

// D-PXY-06 (SRD PXY-09, MDL-09), D-PRL-03 (SRD PRL-03, PRL-10): how long a draining report takes
// from the relay to Stargate.
/// How long a proxy waits, after [`FeedServer::await_reported`] returned, before it drains its
/// tunnels on SIGTERM (1 s): the relay publishes a change within its coalescing window (10 ms) once
/// its ack window has room, and every heartbeat (1 s) at the latest. Waiting less costs retries
/// (a draining tunnel refuses new streams with a retryable refusal), never failures.
pub const RELAY_PUBLISH_GRACE: Duration = Duration::from_secs(1);

/// The QUIC close code of a normal end (a shutdown on either side).
pub const FEED_CLOSE_DONE: u32 = 0;
/// The QUIC close code after a refused `open`.
pub const FEED_CLOSE_REFUSED: u32 = 1;
/// The QUIC close code when the relay's token expired: the relay redials at once with its
/// current token.
pub const FEED_CLOSE_TOKEN_EXPIRED: u32 = 2;

// D-PRL-05 (SRD PRL-07, PRL-09): the proxy's own accounting is the load every kind reports.
/// Where a pool proxy reads its accounting for the feed: one [`PoolShare`] per model it serves
/// (D-PRL-08), from its own counters (D-PXY-04) plus engine metrics when it has them.
///
/// Implementations read in-process counters and return at once (SRD PRL-10): the feed calls
/// [`Self::shares`] for every report on every relay connection, at most once per coalescing
/// window and once per heartbeat. Values the proxy does not know stay `None` (SRD SEL-04). Each
/// share should fill `stats.queue_size`, `stats.queued_input_size` and
/// `stats.num_running_queries`: Stargate does not offer a model without them, and the relay's
/// pool total is absent without them.
///
/// Call [`FeedServer::load_changed`] when the accounting changes, for change-driven reports;
/// without it, changes still go out at every heartbeat.
///
/// Compatibility kept: the same trait the embedded relay role read (`control::LoadSource`), so a
/// proxy's implementation moves unchanged.
pub trait LoadSource: Send + Sync + 'static {
    /// This replica's current accounting of each model it serves.
    fn shares(&self) -> Vec<PoolShare>;
}

/// Why the feed refused its inputs or could not start.
#[derive(Debug, thiserror::Error)]
pub enum FeedError {
    /// A configuration value breaks a rule of the feed's configuration.
    #[error("invalid feed configuration: {0}")]
    Config(String),
    /// The TLS configuration could not be built.
    #[error("feed TLS: {0}")]
    Tls(String),
    /// The feed port could not be bound.
    #[error("binding the feed port {addr}: {source}")]
    Bind {
        /// The address.
        addr: std::net::SocketAddr,
        /// The I/O error.
        source: std::io::Error,
    },
}
