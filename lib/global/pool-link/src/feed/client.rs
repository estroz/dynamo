// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay side of the accounting feed: dial every proxy replica in the roster, read its
//! reports, reconnect with backoff (SDD 3.5, D-PXY-15; SDD 3.6, D-PRL-09; SDD 3.5, D-PXY-01 for
//! the backoff; SDD 4.7, D-SEC-02, D-SEC-03, D-SEC-10).
//!
//! [`FeedClient::run`] follows the roster (the proxy Service's endpoints, from the binary's
//! `relay::ProxyRoster`): one task per listed proxy replica, started when it is listed and ended
//! when it leaves or its endpoint changes. Each task dials the endpoint (QUIC, TLS verified
//! against [`FeedClientConfig::trust`] and the endpoint's server name, ALPN
//! [`crate::feed::FEED_ALPN`]), sends `open` with the relay's current token, checks that the proxy
//! answers with the replica ID the roster names, and hands every report to the [`FeedSink`] with
//! its receipt time. A connection that stays silent for [`FeedClientConfig::idle_timeout`] (at
//! least three of the proxy's heartbeats) is dropped and redialed. Every failure backs off with
//! jitter from 1 s to 30 s (RES-07); a token expiry closes nothing for long: the relay redials at
//! once with its current token.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use quinn::VarInt;
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::auth::TokenProvider;
use crate::client::{
    Backoff, BackoffConfig, QuicTransportSettings, ReplicaTarget, TlsTrust,
    build_quic_client_config_with_alpn, dial, ordered_dial_candidates,
};
use crate::feed::{FEED_ALPN, FEED_CLOSE_DONE, FEED_CLOSE_TOKEN_EXPIRED, FeedError};
use crate::state::ModelState;
use crate::wire::feed::{
    FEED_PROTOCOL_VERSION, FeedFrame, FeedOpen, read_feed_frame, write_feed_frame,
};

/// Default bound on silence from a proxy before its connection is redialed (5 s; at least three
/// of the proxy's heartbeats are waited for whatever this says).
pub const DEFAULT_FEED_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

/// Default bound on dialing a proxy and reading its `accept` (5 s).
const DEFAULT_FEED_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

// D-PXY-15 (SRD PXY-07, PRL-07): one entry of the relay's roster.
/// One proxy replica the relay expects: from the proxy Service's EndpointSlices (the pod's UID
/// and address, the feed port).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProxyEndpoint {
    /// The proxy replica's ID, exactly as its tunnel handshake sends it (pod UID; the
    /// EndpointSlice endpoint's `targetRef.uid`). The proxy's `accept` must name the same.
    pub replica_id: String,
    /// `host:port` of the proxy's feed port (the pod IP and the feed port).
    pub dial_addr: String,
    /// The name the proxy's certificate is verified against (for example the proxy Service's DNS
    /// name, which a certificate for the Service carries).
    pub server_name: String,
}

impl ProxyEndpoint {
    /// The proxy replica `replica_id`, reached at `dial_addr`, verified as `server_name`.
    pub fn new(
        replica_id: impl Into<String>,
        dial_addr: impl Into<String>,
        server_name: impl Into<String>,
    ) -> Self {
        Self {
            replica_id: replica_id.into(),
            dial_addr: dial_addr.into(),
            server_name: server_name.into(),
        }
    }

    fn target(&self) -> ReplicaTarget {
        ReplicaTarget::new(self.dial_addr.clone(), self.server_name.clone())
    }
}

// D-PXY-15 (SRD PXY-07, PRL-10): a report as the relay received it, with its receipt time.
/// One proxy report, as the feed client hands it to the [`FeedSink`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProxyReport {
    /// The proxy replica's incarnation, from its `accept`.
    pub incarnation: Option<u64>,
    /// The report's sequence on its connection.
    pub sequence: u64,
    /// When the proxy sampled it, Unix milliseconds (forwarded to Stargate).
    pub observed_at_unix_ms: Option<u64>,
    /// When the relay received it (monotonic): freshness at the relay is measured from it, so
    /// clock skew between proxy and relay does not decide completeness.
    pub received_at: Instant,
    /// `None`: unchanged since the previous report on the same connection; only the time
    /// advances. Otherwise the proxy's whole accounting. The first report of every connection is
    /// whole.
    pub models: Option<Vec<ModelState>>,
}

/// Where the feed to one proxy replica stands, for metrics and logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedState {
    /// Dialing, or waiting for the proxy's `accept`.
    Connecting,
    /// The proxy accepted; reports flow.
    Connected,
    /// The proxy refused the relay (its reason; for example a token it does not accept, or
    /// another identity than the configured relay account). Retried with backoff.
    Refused {
        /// The proxy's reason.
        reason: String,
    },
    /// Dialing or reading failed, or the proxy went silent. Retried with backoff.
    Failed {
        /// What failed (never the token).
        error: String,
    },
}

impl FeedState {
    /// A bounded label for metrics: `connecting`, `connected`, `refused` or `failed`.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Connecting => "connecting",
            Self::Connected => "connected",
            Self::Refused { .. } => "refused",
            Self::Failed { .. } => "failed",
        }
    }
}

// D-PRL-09 (SRD PRL-07, PRL-10), D-PXY-15 (SRD PXY-07): where the relay's combiner plugs in.
/// Receives what the feed client learns: the roster, every proxy report, and each feed's state.
/// The relay's combiner implements it (`crate::relay::Relay::feed_sink`). Calls are quick and
/// never block: they happen on the feed's tasks.
pub trait FeedSink: Send + Sync + 'static {
    /// The expected proxy replicas, by replica ID; `None` until the roster is known.
    fn roster(&self, replicas: Option<BTreeSet<String>>);
    /// A report from the proxy replica `replica_id` (in the roster when it was dialed).
    fn report(&self, replica_id: &str, report: ProxyReport);
    /// The feed to `replica_id` changed state. The default does nothing.
    fn feed_state(&self, replica_id: &str, state: &FeedState) {
        let _ = (replica_id, state);
    }
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): what the relay configures for its feed client.
/// Configuration of the relay's feed client.
#[derive(Debug, Clone)]
pub struct FeedClientConfig {
    /// The relay replica's ID (pod UID), sent in `open` for the proxy's logs.
    pub relay_replica_id: String,
    /// The relay's projected service-account token, audience
    /// [`crate::feed::FEED_TOKEN_AUDIENCE`]; read again for every connection.
    pub token: TokenProvider,
    /// How the proxies' certificates are verified (D-SEC-02).
    pub trust: TlsTrust,
    /// Bound on dialing a proxy and reading its `accept`.
    pub connect_timeout: Duration,
    /// Reconnect backoff (default 1 s to 30 s, jittered, reset after a connection that stayed up
    /// 60 s or ended on a token expiry).
    pub backoff: BackoffConfig,
    /// Silence after which a connection is redialed: the larger of this and three of the proxy's
    /// heartbeats.
    pub idle_timeout: Duration,
    // D-SEC-02 (SRD SEC-L2-02, PSA-01): the token goes only to a verified proxy.
    /// Allow [`TlsTrust::InsecureSkipVerify`], for local development only (default `false`):
    /// without verification the relay's feed token goes to whatever answers at the dial address.
    /// [`FeedClient::new`] refuses insecure trust unless this is set, and logs a warning once when
    /// it is used. Production configuration checks must keep it off (D-SEC-02).
    pub allow_insecure_trust: bool,
}

impl FeedClientConfig {
    /// A configuration with the defaults for everything but the identity, the token and the
    /// trust.
    pub fn new(relay_replica_id: impl Into<String>, token: TokenProvider, trust: TlsTrust) -> Self {
        Self {
            relay_replica_id: relay_replica_id.into(),
            token,
            trust,
            connect_timeout: DEFAULT_FEED_CONNECT_TIMEOUT,
            backoff: BackoffConfig::default(),
            idle_timeout: DEFAULT_FEED_IDLE_TIMEOUT,
            allow_insecure_trust: false,
        }
    }

    fn validate(&self) -> Result<(), FeedError> {
        if self.relay_replica_id.is_empty() {
            return Err(FeedError::Config(
                "relay_replica_id must not be empty".to_owned(),
            ));
        }
        if matches!(self.trust, TlsTrust::InsecureSkipVerify) && !self.allow_insecure_trust {
            return Err(FeedError::Config(
                "insecure trust would send the feed token to an unverified peer; set \
                 allow_insecure_trust for local development only"
                    .to_owned(),
            ));
        }
        if self.connect_timeout.is_zero()
            || self.idle_timeout.is_zero()
            || self.backoff.initial.is_zero()
            || self.backoff.initial > self.backoff.max
        {
            return Err(FeedError::Config(
                "timeouts must be non-zero and the backoff's initial delay at most its max"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn quic(&self) -> Result<quinn::ClientConfig, FeedError> {
        // The proxy opens no stream; reports are bounded by the control-frame cap.
        let transport = QuicTransportSettings {
            max_concurrent_streams: 0,
            receive_window: 4 * 1024 * 1024,
            stream_receive_window: 2 * 1024 * 1024,
            ..QuicTransportSettings::default()
        };
        build_quic_client_config_with_alpn(&self.trust, &transport, vec![FEED_ALPN.to_vec()])
            .map_err(|error| FeedError::Tls(error.to_string()))
    }
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the relay dials the proxies.
/// The relay's feed client. Inert until [`Self::run`] (D-PXY-13); cheap to clone.
#[derive(Debug, Clone)]
pub struct FeedClient {
    config: Arc<FeedClientConfig>,
    /// Set once the insecure-trust warning was logged.
    insecure_warned: Arc<AtomicBool>,
}

impl FeedClient {
    /// A client for `config`. Validates it (insecure trust is refused unless
    /// [`FeedClientConfig::allow_insecure_trust`]) and builds a trial QUIC configuration; opens
    /// nothing.
    pub fn new(config: FeedClientConfig) -> Result<Self, FeedError> {
        config.validate()?;
        config.quic()?;
        Ok(Self {
            config: Arc::new(config),
            insecure_warned: Arc::default(),
        })
    }

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): say so when the token goes to an unverified peer.
    /// Logs once per client, without the token, that the feed token goes to proxies whose
    /// certificate is not verified (as the tunnel client does for the pool token).
    fn warn_if_unverified(&self) {
        if matches!(self.config.trust, TlsTrust::InsecureSkipVerify)
            && !self.insecure_warned.swap(true, Ordering::Relaxed)
        {
            warn!(
                relay_replica_id = %self.config.relay_replica_id,
                "feed token sent without proxy certificate verification \
                 (TlsTrust::InsecureSkipVerify); for development only"
            );
        }
    }

    /// The configuration.
    pub fn config(&self) -> &FeedClientConfig {
        &self.config
    }

    // D-PXY-15 (SRD PXY-07, PRL-07): a proxy in the roster is dialed; one that leaves is dropped.
    /// Follows `roster` until `shutdown` is cancelled: tells `sink` every roster change (as a set
    /// of replica IDs; `None` while the roster is unknown), keeps one feed per listed proxy
    /// replica, and hands `sink` every report. A proxy replica listed twice is dialed once (the
    /// first entry). When the roster's sender goes away, the last roster stays.
    pub async fn run(
        &self,
        mut roster: watch::Receiver<Option<Vec<ProxyEndpoint>>>,
        sink: Arc<dyn FeedSink>,
        shutdown: CancellationToken,
    ) {
        self.warn_if_unverified();
        let mut feeds: BTreeMap<String, (ProxyEndpoint, CancellationToken)> = BTreeMap::new();
        let mut tasks = tokio::task::JoinSet::new();
        let mut roster_open = true;
        loop {
            let listed = roster.borrow_and_update().clone();
            let mut wanted: BTreeMap<String, ProxyEndpoint> = BTreeMap::new();
            for endpoint in listed.iter().flatten() {
                if wanted.contains_key(&endpoint.replica_id) {
                    warn!(
                        replica_id = %endpoint.replica_id,
                        "proxy replica listed twice in the roster; dialing its first entry"
                    );
                    continue;
                }
                wanted.insert(endpoint.replica_id.clone(), endpoint.clone());
            }
            sink.roster(listed.as_ref().map(|_| wanted.keys().cloned().collect()));
            feeds.retain(|replica_id, (endpoint, stop)| {
                let keep = wanted.get(replica_id) == Some(endpoint);
                if !keep {
                    stop.cancel();
                }
                keep
            });
            for (replica_id, endpoint) in wanted {
                if feeds.contains_key(&replica_id) {
                    continue;
                }
                let stop = shutdown.child_token();
                feeds.insert(replica_id, (endpoint.clone(), stop.clone()));
                tasks.spawn(follow_proxy(
                    self.config.clone(),
                    endpoint,
                    sink.clone(),
                    stop,
                ));
            }
            while tasks.try_join_next().is_some() {}
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                changed = roster.changed(), if roster_open => {
                    if changed.is_err() {
                        roster_open = false;
                    }
                }
                Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
            }
        }
        for (_, stop) in feeds.values() {
            stop.cancel();
        }
        while tasks.join_next().await.is_some() {}
    }
}

/// How one feed connection ended.
enum FeedEnd {
    /// The relay stopped following the proxy (shutdown or roster change).
    Stopped,
    /// The proxy closed the connection because the token expired: redial at once.
    TokenExpired,
    /// The proxy refused the `open`.
    Refused(String),
    /// Anything else.
    Failed(String),
}

// D-PXY-15 (SRD PXY-07, PRL-10), D-PXY-01 (SRD RES-07): one proxy's feed, redialed with jittered
// backoff until the relay stops following it.
async fn follow_proxy(
    config: Arc<FeedClientConfig>,
    endpoint: ProxyEndpoint,
    sink: Arc<dyn FeedSink>,
    stop: CancellationToken,
) {
    let mut backoff = Backoff::new(config.backoff.clone());
    while !stop.is_cancelled() {
        sink.feed_state(&endpoint.replica_id, &FeedState::Connecting);
        let started = Instant::now();
        let end = feed_once(&config, &endpoint, sink.as_ref(), &stop).await;
        let state = match end {
            FeedEnd::Stopped => break,
            FeedEnd::TokenExpired => {
                // The proxy ended a healthy connection for a fresh token: redial at once.
                backoff.reset();
                debug!(replica_id = %endpoint.replica_id, "feed token expired; redialing");
                continue;
            }
            FeedEnd::Refused(reason) => {
                warn!(
                    replica_id = %endpoint.replica_id,
                    dial_addr = %endpoint.dial_addr,
                    reason = %reason,
                    "proxy refused the relay's feed"
                );
                FeedState::Refused { reason }
            }
            FeedEnd::Failed(error) => {
                if started.elapsed() >= config.backoff.reset_after {
                    backoff.reset();
                }
                debug!(
                    replica_id = %endpoint.replica_id,
                    dial_addr = %endpoint.dial_addr,
                    error = %error,
                    "proxy feed down"
                );
                FeedState::Failed { error }
            }
        };
        sink.feed_state(&endpoint.replica_id, &state);
        tokio::select! {
            biased;
            () = stop.cancelled() => break,
            () = tokio::time::sleep(backoff.next_delay()) => {}
        }
    }
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-SEC-02 (SRD SEC-L2-02): dial, open with the token,
// check the proxy's identity, read reports.
async fn feed_once(
    config: &FeedClientConfig,
    endpoint: &ProxyEndpoint,
    sink: &dyn FeedSink,
    stop: &CancellationToken,
) -> FeedEnd {
    let opened = tokio::select! {
        biased;
        () = stop.cancelled() => return FeedEnd::Stopped,
        opened = tokio::time::timeout(config.connect_timeout, open(config, endpoint)) => opened,
    };
    let (quic_endpoint, connection, recv, accept) = match opened {
        Ok(Ok(opened)) => opened,
        Ok(Err(end)) => return end,
        Err(_) => {
            return FeedEnd::Failed(format!(
                "no feed accept within {} ms",
                config.connect_timeout.as_millis()
            ));
        }
    };
    let close = |code: u32, reason: &'static [u8]| {
        connection.close(VarInt::from_u32(code), reason);
        quic_endpoint.close(VarInt::from_u32(code), reason);
    };
    sink.feed_state(&endpoint.replica_id, &FeedState::Connected);
    info!(replica_id = %endpoint.replica_id, "reading the proxy's accounting feed");
    let heartbeat = accept
        .heartbeat_ms
        .map(|ms| Duration::from_millis(ms.into()))
        .unwrap_or(crate::feed::DEFAULT_FEED_HEARTBEAT);
    let idle = config.idle_timeout.max(heartbeat * 3);
    let end = read_reports(endpoint, accept.incarnation, recv, idle, sink, stop).await;
    // A token expiry is the proxy's close, reported as the connection's close reason.
    let end = match (end, connection.close_reason()) {
        (FeedEnd::Failed(_), Some(quinn::ConnectionError::ApplicationClosed(close_frame)))
            if close_frame.error_code == VarInt::from_u32(FEED_CLOSE_TOKEN_EXPIRED) =>
        {
            FeedEnd::TokenExpired
        }
        (end, _) => end,
    };
    close(FEED_CLOSE_DONE, b"relay feed closed");
    end
}

type Opened = (
    quinn::Endpoint,
    quinn::Connection,
    quinn::RecvStream,
    crate::wire::feed::FeedAccept,
);

async fn open(config: &FeedClientConfig, endpoint: &ProxyEndpoint) -> Result<Opened, FeedEnd> {
    let target = endpoint.target();
    target
        .validate()
        .map_err(|error| FeedEnd::Failed(error.to_string()))?;
    let resolved: Vec<SocketAddr> = tokio::net::lookup_host(&endpoint.dial_addr)
        .await
        .map_err(|error| FeedEnd::Failed(format!("resolving {}: {error}", endpoint.dial_addr)))?
        .collect();
    let candidates = ordered_dial_candidates(resolved);
    if candidates.is_empty() {
        return Err(FeedEnd::Failed(format!(
            "{} resolved to no address",
            endpoint.dial_addr
        )));
    }
    let quic = config
        .quic()
        .map_err(|error| FeedEnd::Failed(error.to_string()))?;
    let (quic_endpoint, connection) = dial(
        &candidates,
        &endpoint.server_name,
        &quic,
        config.connect_timeout,
    )
    .await
    .map_err(FeedEnd::Failed)?;
    let failed = |error: String| {
        connection.close(VarInt::from_u32(FEED_CLOSE_DONE), b"feed open failed");
        FeedEnd::Failed(error)
    };
    // D-SEC-03 (SRD PSA-02, PSA-06): the current token, read for every connection; never logged.
    let token = config
        .token
        .token()
        .await
        .map_err(|error| failed(format!("reading the feed token: {error}")))?;
    let (mut send, mut recv) = connection
        .open_bi()
        .await
        .map_err(|error| failed(format!("opening the feed stream: {error}")))?;
    let open = FeedFrame::Open(FeedOpen {
        version: FEED_PROTOCOL_VERSION,
        token: token.expose().to_owned(),
        relay_replica_id: config.relay_replica_id.clone(),
    });
    write_feed_frame(&mut send, &open)
        .await
        .map_err(|error| failed(format!("writing the feed open: {error}")))?;
    let _ = send.finish();
    let accept = match read_feed_frame(&mut recv).await {
        Ok(Some(FeedFrame::Accept(accept))) => accept,
        Ok(Some(frame)) => return Err(failed(format!("expected the feed accept, got {frame}"))),
        Ok(None) => return Err(failed("the proxy ended the feed stream".to_owned())),
        Err(error) => return Err(failed(format!("reading the feed accept: {error}"))),
    };
    if !accept.accepted {
        connection.close(VarInt::from_u32(FEED_CLOSE_DONE), b"feed refused");
        return Err(FeedEnd::Refused(
            accept
                .reason
                .unwrap_or_else(|| "no reason given".to_owned()),
        ));
    }
    // D-PRL-09 (SRD PRL-04): the proxy's accounting is keyed by the replica ID its tunnels use;
    // an endpoint that answers as another replica is not the one the roster expects.
    if accept.replica_id != endpoint.replica_id {
        return Err(failed(format!(
            "the proxy at {} answered as replica {:?}, the roster expects {:?}",
            endpoint.dial_addr, accept.replica_id, endpoint.replica_id
        )));
    }
    Ok((quic_endpoint, connection, recv, accept))
}

type FrameRead = std::pin::Pin<
    Box<
        dyn std::future::Future<
                Output = (
                    Result<Option<FeedFrame>, crate::wire::ProtocolError>,
                    quinn::RecvStream,
                ),
            > + Send,
    >,
>;

/// Reads the next frame. The future owns the stream, so it survives the timers the reader waits
/// on: a capnp read is not cancel-safe.
fn read_frame(mut recv: quinn::RecvStream) -> FrameRead {
    Box::pin(async move {
        let frame = read_feed_frame(&mut recv).await;
        (frame, recv)
    })
}

async fn read_reports(
    endpoint: &ProxyEndpoint,
    incarnation: Option<u64>,
    recv: quinn::RecvStream,
    idle: Duration,
    sink: &dyn FeedSink,
    stop: &CancellationToken,
) -> FeedEnd {
    let mut read = read_frame(recv);
    let mut last_sequence = 0;
    loop {
        let deadline = Instant::now() + idle;
        tokio::select! {
            biased;
            () = stop.cancelled() => return FeedEnd::Stopped,
            (frame, recv) = &mut read => {
                read = read_frame(recv);
                match frame {
                    Ok(Some(FeedFrame::Report(report))) => {
                        if report.sequence <= last_sequence {
                            return FeedEnd::Failed(format!(
                                "report sequence {} after {last_sequence}",
                                report.sequence
                            ));
                        }
                        last_sequence = report.sequence;
                        sink.report(
                            &endpoint.replica_id,
                            ProxyReport {
                                incarnation,
                                sequence: report.sequence,
                                observed_at_unix_ms: report.observed_at_unix_ms,
                                received_at: Instant::now(),
                                models: report.models,
                            },
                        );
                    }
                    Ok(Some(frame)) => {
                        return FeedEnd::Failed(format!("unexpected {frame} on the feed"));
                    }
                    Ok(None) => return FeedEnd::Failed("the proxy ended the feed".to_owned()),
                    Err(error) => return FeedEnd::Failed(format!("reading the feed: {error}")),
                }
            }
            () = tokio::time::sleep_until(deadline) => {
                return FeedEnd::Failed(format!("no report for {} ms", idle.as_millis()));
            }
        }
    }
}

impl fmt::Display for ProxyEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {}", self.replica_id, self.dial_addr)
    }
}
