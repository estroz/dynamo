// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The proxy side of the accounting feed: the feed port, the relay's token check, and the
//! reports (SDD 3.5, D-PXY-15, D-PXY-06; SDD 3.6, D-PRL-05; SDD 4.7, D-SEC-02, D-SEC-10).
//!
//! One task per relay connection. Until it is authenticated, a connection holds one of
//! [`FeedServerConfig::max_pending_opens`] slots, for at most [`FeedServerConfig::open_timeout`]
//! in all: the QUIC handshake, the relay's `open`, and the [`FeedTokenValidator`]'s answer. Only
//! [`FeedServerConfig::relay_account`] is accepted, and only then does the connection take one of
//! [`FeedServerConfig::max_connections`] relay slots, so unauthenticated peers can never hold the
//! slots the relay needs (D-SG-17). Then it reports. A report samples the
//! [`LoadSource`]; it carries the whole accounting when a value changed since the last whole
//! report on that connection, and otherwise, at the heartbeat, nothing but its time. Changes
//! signalled with [`FeedServer::load_changed`] go out at most once per coalescing window, the first
//! after a quiet period at once. Each connection keeps its own state and pace, so a slow relay
//! replica never delays the other (it simply gets fewer, always current, reports).

use std::collections::BTreeMap;
use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quinn::{Endpoint, VarInt};
use rustls::pki_types::pem::PemObject as _;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::auth::PoolToken;
use crate::feed::{
    DEFAULT_FEED_COALESCE, DEFAULT_FEED_HEARTBEAT, FEED_ALPN, FEED_CLOSE_DONE, FEED_CLOSE_REFUSED,
    FEED_CLOSE_TOKEN_EXPIRED, FeedError, FeedTokenValidator, LoadSource, ServiceAccountName,
};
use crate::state::{ModelState, ModelStatus, same_model_values};
use crate::wire::ProtocolError;
use crate::wire::feed::{
    FEED_PROTOCOL_VERSION, FeedAccept, FeedFrame, FeedOpen, FeedReport, read_feed_frame,
    write_feed_frame,
};

/// Default bound on reading the relay's `open` and checking its token (5 s).
pub const DEFAULT_FEED_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
/// Default bound on writing one report (5 s); a write that takes longer ends the connection.
pub const DEFAULT_FEED_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Default bound on concurrent authenticated relay connections (16): a pool has a few relay
/// replicas, and each holds one connection.
pub const DEFAULT_FEED_MAX_CONNECTIONS: usize = 16;
/// Default bound on connections not authenticated yet (64), each held for at most the open
/// timeout.
pub const DEFAULT_FEED_MAX_PENDING_OPENS: usize = 64;

// D-SEC-02 (SRD SEC-L2-02, PSA-01): the proxy's certificate on the feed port.
/// The feed port's certificate chain and private key.
#[derive(Clone)]
pub struct FeedServerTls {
    /// The certificate chain, leaf first.
    pub cert_chain: Vec<CertificateDer<'static>>,
    /// The leaf's private key.
    pub key: Arc<PrivateKeyDer<'static>>,
}

impl fmt::Debug for FeedServerTls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FeedServerTls")
            .field("certificates", &self.cert_chain.len())
            .field("key", &"<redacted>")
            .finish()
    }
}

impl FeedServerTls {
    /// The chain and key from PEM (every `CERTIFICATE` section of `cert_pem`, leaf first; the
    /// first private key of `key_pem`, PKCS#8, PKCS#1 or SEC1). Fails when either is missing or
    /// does not parse.
    pub fn from_pem(cert_pem: &[u8], key_pem: &[u8]) -> Result<Self, FeedError> {
        let cert_chain = CertificateDer::pem_slice_iter(cert_pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| FeedError::Tls(format!("failed to parse the certificate: {error}")))?;
        if cert_chain.is_empty() {
            return Err(FeedError::Tls("no certificate in the PEM".to_owned()));
        }
        let key = PrivateKeyDer::from_pem_slice(key_pem)
            .map_err(|error| FeedError::Tls(format!("failed to parse the private key: {error}")))?;
        Ok(Self {
            cert_chain,
            key: Arc::new(key),
        })
    }
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): what a proxy configures for its feed port.
/// Configuration of a proxy's feed port.
#[derive(Debug, Clone)]
pub struct FeedServerConfig {
    /// Where to listen (the feed port of the proxy pod; the NetworkPolicy admits relay pods only).
    pub listen_addr: SocketAddr,
    /// The port's certificate.
    pub tls: FeedServerTls,
    /// The only identity allowed to read the feed: the pool's relay service account (from the
    /// operator's environment).
    pub relay_account: ServiceAccountName,
    /// This proxy replica's ID, exactly as its tunnel handshake sends it (pod UID): Stargate joins
    /// the relay's per-proxy state with its tunnels by it.
    pub replica_id: String,
    /// This proxy replica's incarnation, as its tunnel handshake sends it.
    pub incarnation: u64,
    /// A report at least this often (default [`DEFAULT_FEED_HEARTBEAT`]).
    pub heartbeat: Duration,
    /// Least time between change-driven reports (default [`DEFAULT_FEED_COALESCE`]).
    pub coalesce: Duration,
    /// Bound on everything before a connection is authenticated: the QUIC handshake, reading the
    /// relay's `open`, checking its token, and answering a refusal.
    pub open_timeout: Duration,
    /// Bound on writing one frame.
    pub write_timeout: Duration,
    /// Most authenticated relay connections at once; another authenticated relay is refused
    /// (`too many relay connections`).
    pub max_connections: usize,
    /// Most connections not authenticated yet; more are refused at the QUIC handshake. Kept apart
    /// from [`Self::max_connections`], so peers that cannot authenticate never take a relay's slot.
    pub max_pending_opens: usize,
}

impl FeedServerConfig {
    /// A configuration with the defaults for everything but the identities, the address and the
    /// certificate.
    pub fn new(
        listen_addr: SocketAddr,
        tls: FeedServerTls,
        relay_account: ServiceAccountName,
        replica_id: impl Into<String>,
        incarnation: u64,
    ) -> Self {
        Self {
            listen_addr,
            tls,
            relay_account,
            replica_id: replica_id.into(),
            incarnation,
            heartbeat: DEFAULT_FEED_HEARTBEAT,
            coalesce: DEFAULT_FEED_COALESCE,
            open_timeout: DEFAULT_FEED_OPEN_TIMEOUT,
            write_timeout: DEFAULT_FEED_WRITE_TIMEOUT,
            max_connections: DEFAULT_FEED_MAX_CONNECTIONS,
            max_pending_opens: DEFAULT_FEED_MAX_PENDING_OPENS,
        }
    }

    fn validate(&self) -> Result<(), FeedError> {
        if self.replica_id.is_empty() {
            return Err(FeedError::Config("replica_id must not be empty".to_owned()));
        }
        if self.incarnation == 0 {
            return Err(FeedError::Config("incarnation must not be 0".to_owned()));
        }
        if self.heartbeat.is_zero()
            || self.coalesce.is_zero()
            || self.open_timeout.is_zero()
            || self.write_timeout.is_zero()
            || self.max_connections == 0
            || self.max_pending_opens == 0
        {
            return Err(FeedError::Config(
                "heartbeat, coalesce, timeouts, max_connections and max_pending_opens must be \
                 non-zero"
                    .to_owned(),
            ));
        }
        if self.coalesce >= self.heartbeat {
            return Err(FeedError::Config(
                "coalesce must be shorter than heartbeat".to_owned(),
            ));
        }
        if u32::try_from(self.heartbeat.as_millis()).is_err() {
            return Err(FeedError::Config("heartbeat is too long".to_owned()));
        }
        Ok(())
    }

    fn quic_server_config(&self) -> Result<quinn::ServerConfig, FeedError> {
        let provider = crate::client::config_crypto_provider();
        let mut tls = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|error| FeedError::Tls(error.to_string()))?
            .with_no_client_auth()
            .with_single_cert(self.tls.cert_chain.clone(), self.tls.key.clone_key())
            .map_err(|error| FeedError::Tls(error.to_string()))?;
        tls.alpn_protocols = vec![FEED_ALPN.to_vec()];
        let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls)
            .map_err(|error| FeedError::Tls(error.to_string()))?;
        let mut config = quinn::ServerConfig::with_crypto(Arc::new(crypto));
        let mut transport = quinn::TransportConfig::default();
        transport.keep_alive_interval(Some(crate::client::DEFAULT_KEEP_ALIVE_INTERVAL));
        transport.max_idle_timeout(Some(
            quinn::IdleTimeout::try_from(crate::client::DEFAULT_MAX_IDLE_TIMEOUT)
                .map_err(|_| FeedError::Config("idle timeout out of range".to_owned()))?,
        ));
        // D-SG-17 (SRD SEC-L2-08): the relay opens one stream and sends one small frame.
        transport.max_concurrent_bidi_streams(VarInt::from_u32(1));
        transport.max_concurrent_uni_streams(VarInt::from_u32(0));
        transport.stream_receive_window(VarInt::from_u32(64 * 1024));
        transport.receive_window(VarInt::from_u32(128 * 1024));
        config.transport_config(Arc::new(transport));
        Ok(config)
    }
}

/// Counters of a proxy's feed port, for metrics and logs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FeedServerStats {
    /// Relay connections whose `open` was accepted.
    pub accepted: u64,
    /// Relay connections refused: bad `open`, a token not accepted, another identity, too many
    /// connections.
    pub refused: u64,
    /// Reports with the whole accounting.
    pub reports: u64,
    /// Reports that only advanced the time.
    pub heartbeats: u64,
    /// Connections ended because the relay's token expired.
    pub token_expiries: u64,
    /// Relay connections open now.
    pub open_connections: u64,
}

#[derive(Debug, Default)]
struct Counters {
    accepted: AtomicU64,
    refused: AtomicU64,
    reports: AtomicU64,
    heartbeats: AtomicU64,
    token_expiries: AtomicU64,
    open_connections: AtomicU64,
}

fn bump(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

struct Shared {
    config: FeedServerConfig,
    validator: Arc<dyn FeedTokenValidator>,
    load: Arc<dyn LoadSource>,
    /// Bumped by [`FeedServer::load_changed`] and [`FeedServer::set_draining`].
    load_version: watch::Sender<u64>,
    draining: AtomicBool,
    counters: Counters,
    /// Per authenticated relay connection, the `load_version` its latest report reflects
    /// ([`FeedServer::await_reported`]).
    reported: watch::Sender<BTreeMap<u64, u64>>,
    next_connection: AtomicU64,
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the proxy's feed port.
/// A pool proxy replica's feed port: what its pool's relay replicas read its accounting from.
///
/// Inert until used (D-PXY-13): [`Self::new`] validates and stores; only [`Self::bind`] (or
/// [`Self::run`]) binds the port. Cheap to clone; clones share everything.
#[derive(Clone)]
pub struct FeedServer {
    shared: Arc<Shared>,
}

impl fmt::Debug for FeedServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FeedServer")
            .field("config", &self.shared.config)
            .field("draining", &self.shared.draining.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl FeedServer {
    /// A feed port for `config`, accepting relays `validator` authenticates as
    /// [`FeedServerConfig::relay_account`], reporting `load`. Validates the configuration and the
    /// certificate; opens nothing.
    pub fn new(
        config: FeedServerConfig,
        validator: Arc<dyn FeedTokenValidator>,
        load: Arc<dyn LoadSource>,
    ) -> Result<Self, FeedError> {
        config.validate()?;
        config.quic_server_config()?;
        Ok(Self {
            shared: Arc::new(Shared {
                config,
                validator,
                load,
                load_version: watch::Sender::new(0),
                draining: AtomicBool::new(false),
                counters: Counters::default(),
                reported: watch::Sender::new(BTreeMap::new()),
                next_connection: AtomicU64::new(0),
            }),
        })
    }

    // D-PRL-03 (SRD PRL-03, PRL-06), D-PXY-15 (SRD PRL-10): change-driven reports.
    /// Tells every relay connection that the accounting changed: a report follows within the
    /// coalescing window, if a value differs. Cheap; call it whenever a counter moves.
    pub fn load_changed(&self) {
        self.shared
            .load_version
            .send_modify(|version| *version = version.wrapping_add(1));
    }

    // D-PXY-06 (SRD PXY-09, MDL-09): the replica's own drain reaches Stargate through the relay.
    /// Starts (or ends) this replica's drain: from the next report on, every model is reported
    /// `draining`, so Stargate sends this replica no new requests once the relay forwards it.
    /// Call it on SIGTERM before draining the tunnels (they refuse new streams meanwhile).
    pub fn set_draining(&self, draining: bool) {
        if self.shared.draining.swap(draining, Ordering::Relaxed) != draining {
            self.load_changed();
        }
    }

    /// Whether [`Self::set_draining`] set this replica draining.
    pub fn is_draining(&self) -> bool {
        self.shared.draining.load(Ordering::Relaxed)
    }

    // D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07, PRL-10): the proxy knows its report
    // left.
    /// Waits, up to `timeout`, until every authenticated relay connection has written a report
    /// that reflects the latest [`Self::load_changed`] or [`Self::set_draining`] (or found
    /// nothing changed since its last report, which the relay holds already); returns whether
    /// they all did. `true` at once without relay connections.
    ///
    /// On SIGTERM: `set_draining(true)`, then `await_reported(timeout)` (2 s is ample: a report
    /// goes out within the coalescing window, 50 ms), then wait [`crate::feed::RELAY_PUBLISH_GRACE`]
    /// for the relays to publish it to Stargate, then drain the tunnels. Admission at the proxy
    /// stays final meanwhile, and a draining tunnel refuses new streams with a retryable refusal,
    /// so a shorter wait costs retries, never failures.
    pub async fn await_reported(&self, timeout: Duration) -> bool {
        let target = *self.shared.load_version.borrow();
        let mut reported = self.shared.reported.subscribe();
        tokio::time::timeout(
            timeout,
            reported.wait_for(|connections| connections.values().all(|version| *version >= target)),
        )
        .await
        .is_ok_and(|result| result.is_ok())
    }

    /// Counters since the server was built.
    pub fn stats(&self) -> FeedServerStats {
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let counters = &self.shared.counters;
        FeedServerStats {
            accepted: read(&counters.accepted),
            refused: read(&counters.refused),
            reports: read(&counters.reports),
            heartbeats: read(&counters.heartbeats),
            token_expiries: read(&counters.token_expiries),
            open_connections: read(&counters.open_connections),
        }
    }

    /// Binds the feed port. Serves nothing until [`BoundFeedServer::serve`].
    pub fn bind(&self) -> Result<BoundFeedServer, FeedError> {
        let config = self.shared.config.quic_server_config()?;
        let addr = self.shared.config.listen_addr;
        let endpoint =
            Endpoint::server(config, addr).map_err(|source| FeedError::Bind { addr, source })?;
        Ok(BoundFeedServer {
            server: self.clone(),
            endpoint,
        })
    }

    /// Binds the feed port and serves it until `shutdown` is cancelled.
    pub async fn run(&self, shutdown: CancellationToken) -> Result<(), FeedError> {
        self.bind()?.serve(shutdown).await;
        Ok(())
    }
}

/// A bound feed port ([`FeedServer::bind`]).
#[derive(Debug)]
pub struct BoundFeedServer {
    server: FeedServer,
    endpoint: Endpoint,
}

impl BoundFeedServer {
    /// The address the port is bound to (useful with port 0).
    pub fn local_addr(&self) -> SocketAddr {
        self.endpoint
            .local_addr()
            .unwrap_or(self.server.shared.config.listen_addr)
    }

    // D-PXY-15 (SRD PXY-07, PRL-10): one task per relay connection, until shutdown.
    /// Accepts relay connections until `shutdown` is cancelled, then ends every connection
    /// (finishing its stream) and closes the port.
    pub async fn serve(self, shutdown: CancellationToken) {
        let shared = self.server.shared.clone();
        let pending = Arc::new(Semaphore::new(shared.config.max_pending_opens));
        let relays = Arc::new(Semaphore::new(shared.config.max_connections));
        let mut connections = tokio::task::JoinSet::new();
        loop {
            while connections.try_join_next().is_some() {}
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                incoming = self.endpoint.accept() => {
                    let Some(incoming) = incoming else { break };
                    // D-SG-17 (SRD SEC-L2-08): unauthenticated peers hold pending slots only, each
                    // for at most the open timeout.
                    let Ok(permit) = pending.clone().try_acquire_owned() else {
                        bump(&shared.counters.refused);
                        warn!(
                            remote_addr = %incoming.remote_address(),
                            "refusing a feed connection: too many connections opening"
                        );
                        incoming.refuse();
                        continue;
                    };
                    let shared = shared.clone();
                    let shutdown = shutdown.clone();
                    let relays = relays.clone();
                    connections.spawn(async move {
                        serve_connection(shared, incoming, permit, relays, shutdown).await;
                    });
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
        // Each connection sees the shutdown and finishes; bounded by the write timeout.
        let _ = tokio::time::timeout(shared.config.write_timeout, async {
            while connections.join_next().await.is_some() {}
        })
        .await;
        connections.abort_all();
        self.endpoint
            .close(VarInt::from_u32(FEED_CLOSE_DONE), b"proxy feed closed");
        let _ = tokio::time::timeout(shared.config.write_timeout, self.endpoint.wait_idle()).await;
    }
}

fn unix_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

struct OpenCount<'a>(&'a AtomicU64);

impl Drop for OpenCount<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// How a connection's unauthenticated phase ended.
enum Opening {
    /// The configured relay, authenticated.
    Accepted {
        connection: quinn::Connection,
        send: quinn::SendStream,
        open: FeedOpen,
        token_expires_at: Option<SystemTime>,
    },
    /// Refused with `reason`, answered on `send`.
    Refused {
        connection: quinn::Connection,
        send: quinn::SendStream,
        reason: String,
        relay_replica_id: Option<String>,
    },
    /// Nothing to answer on.
    Lost(String),
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the QUIC handshake, the `open`, and the token's
// identity.
async fn open_connection(shared: &Shared, incoming: quinn::Incoming) -> Opening {
    let connection = match incoming.await {
        Ok(connection) => connection,
        Err(error) => return Opening::Lost(format!("handshake failed: {error}")),
    };
    let (send, mut recv) = match connection.accept_bi().await {
        Ok(streams) => streams,
        Err(error) => return Opening::Lost(format!("no feed stream: {error}")),
    };
    let open = match read_feed_frame(&mut recv).await {
        Ok(Some(FeedFrame::Open(open))) => open,
        Ok(other) => {
            let what = other.map_or("the end of the stream".to_owned(), |frame| {
                frame.to_string()
            });
            return Opening::Refused {
                connection,
                send,
                reason: format!("expected an open frame, got {what}"),
                relay_replica_id: None,
            };
        }
        Err(error) => {
            return Opening::Refused {
                connection,
                send,
                reason: format!("unreadable open frame: {error}"),
                relay_replica_id: None,
            };
        }
    };
    match check_open(shared, &open).await {
        Ok(token_expires_at) => Opening::Accepted {
            connection,
            send,
            open,
            token_expires_at,
        },
        Err(reason) => Opening::Refused {
            connection,
            send,
            reason,
            relay_replica_id: Some(open.relay_replica_id),
        },
    }
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): only the pool's relay reads the feed.
// D-SG-17 (SRD SEC-L2-08): an unauthenticated peer holds a pending slot only, for at most the
// open timeout; a relay slot is taken once the relay is authenticated.
async fn serve_connection(
    shared: Arc<Shared>,
    incoming: quinn::Incoming,
    pending: OwnedSemaphorePermit,
    relays: Arc<Semaphore>,
    shutdown: CancellationToken,
) {
    let remote_addr = incoming.remote_address();
    let config = &shared.config;
    let opening = tokio::time::timeout(config.open_timeout, open_connection(&shared, incoming))
        .await
        .unwrap_or_else(|_| Opening::Lost("no authenticated open in time".to_owned()));
    let (connection, mut send, open, token_expires_at) = match opening {
        Opening::Accepted {
            connection,
            send,
            open,
            token_expires_at,
        } => (connection, send, open, token_expires_at),
        Opening::Refused {
            connection,
            mut send,
            reason,
            relay_replica_id,
        } => {
            warn!(
                %remote_addr,
                relay_replica_id = ?relay_replica_id,
                reason = %reason,
                "refusing a relay's feed connection"
            );
            refuse(&shared, &connection, &mut send, reason).await;
            return;
        }
        Opening::Lost(reason) => {
            bump(&shared.counters.refused);
            debug!(%remote_addr, reason, "feed connection ended before it was authenticated");
            return;
        }
    };
    let relay_replica_id = open.relay_replica_id.clone();
    let Ok(_relay_slot) = relays.try_acquire_owned() else {
        warn!(
            %remote_addr,
            relay_replica_id = %relay_replica_id,
            "refusing a relay's feed connection: too many relay connections"
        );
        let reason = "too many relay connections".to_owned();
        refuse(&shared, &connection, &mut send, reason).await;
        return;
    };
    drop(pending);
    let version = open.version.min(FEED_PROTOCOL_VERSION);
    let accept = FeedFrame::Accept(FeedAccept {
        accepted: true,
        reason: None,
        version,
        replica_id: config.replica_id.clone(),
        incarnation: Some(config.incarnation),
        heartbeat_ms: u32::try_from(config.heartbeat.as_millis()).ok(),
    });
    if tokio::time::timeout(config.write_timeout, write_feed_frame(&mut send, &accept))
        .await
        .map_or(true, |written| written.is_err())
    {
        debug!(%remote_addr, "writing the feed accept failed");
        return;
    }
    bump(&shared.counters.accepted);
    shared
        .counters
        .open_connections
        .fetch_add(1, Ordering::Relaxed);
    let _open = OpenCount(&shared.counters.open_connections);
    info!(
        %remote_addr,
        relay_replica_id = %relay_replica_id,
        "relay reads the accounting feed"
    );
    let end = Reporter::new(shared.clone(), send)
        .run(&connection, &shutdown, token_expires_at)
        .await;
    match end {
        ReportEnd::Shutdown => {
            connection.close(VarInt::from_u32(FEED_CLOSE_DONE), b"proxy shutting down");
        }
        ReportEnd::TokenExpired => {
            bump(&shared.counters.token_expiries);
            debug!(relay_replica_id = %relay_replica_id, "the relay's feed token expired");
            connection.close(
                VarInt::from_u32(FEED_CLOSE_TOKEN_EXPIRED),
                b"feed token expired",
            );
        }
        ReportEnd::Lost(reason) => {
            debug!(relay_replica_id = %relay_replica_id, reason, "feed connection ended");
            connection.close(VarInt::from_u32(FEED_CLOSE_DONE), b"feed ended");
        }
    }
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10), D-SEC-10 (SRD SEC-L2-06): the version, then the
// token's identity; the token itself is never logged.
/// Checks an `open`: a version this proxy speaks, and a token the validator authenticates as the
/// configured relay account. Returns the token's expiry (its JWT `exp`), when known; else the
/// refusal's reason, as the `accept` frame says it (never with the token).
async fn check_open(shared: &Shared, open: &FeedOpen) -> Result<Option<SystemTime>, String> {
    if open.version == 0 {
        return Err("feed version 0 is not supported".to_owned());
    }
    if open.token.is_empty() {
        return Err("no feed token".to_owned());
    }
    // Bounded by the open timeout of the whole unauthenticated phase.
    match shared.validator.validate(&open.token).await {
        Ok(account) if account == shared.config.relay_account => {
            let expires_at = PoolToken::new(open.token.clone()).expires_at();
            // A token past its `exp` would be closed at once; refusing it makes the relay back
            // off instead of redialing in a loop until its token file is rotated.
            if expires_at.is_some_and(|expires_at| expires_at <= SystemTime::now()) {
                return Err("the feed token has expired".to_owned());
            }
            Ok(expires_at)
        }
        Ok(account) => Err(format!("{account} is not this pool's relay")),
        Err(error) => Err(error.to_string()),
    }
}

async fn refuse(
    shared: &Shared,
    connection: &quinn::Connection,
    send: &mut quinn::SendStream,
    reason: String,
) {
    bump(&shared.counters.refused);
    let frame = FeedFrame::Accept(FeedAccept {
        accepted: false,
        reason: Some(reason),
        version: FEED_PROTOCOL_VERSION,
        replica_id: shared.config.replica_id.clone(),
        incarnation: Some(shared.config.incarnation),
        heartbeat_ms: None,
    });
    let delivered = async {
        write_feed_frame(send, &frame).await?;
        send.finish()
            .map_err(|error| ProtocolError::Io(std::io::Error::other(error)))?;
        let _ = send.stopped().await;
        Ok::<(), ProtocolError>(())
    };
    // Still unauthenticated: bounded like the rest of the opening.
    let _ = tokio::time::timeout(shared.config.open_timeout, delivered).await;
    connection.close(VarInt::from_u32(FEED_CLOSE_REFUSED), b"feed refused");
}

enum ReportEnd {
    Shutdown,
    TokenExpired,
    Lost(String),
}

async fn sleep_until_or_pending(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

/// One relay connection's reports.
struct Reporter {
    shared: Arc<Shared>,
    /// This connection's key in `Shared::reported`.
    id: u64,
    send: quinn::SendStream,
    sequence: u64,
    /// The last whole accounting sent on this connection.
    sent: Option<Vec<ModelState>>,
    last_report_at: Instant,
    coalesce_until: Option<Instant>,
}

impl Reporter {
    fn new(shared: Arc<Shared>, send: quinn::SendStream) -> Self {
        let id = shared.next_connection.fetch_add(1, Ordering::Relaxed);
        shared.reported.send_modify(|reported| {
            reported.insert(id, 0);
        });
        Self {
            shared,
            id,
            send,
            sequence: 0,
            sent: None,
            last_report_at: Instant::now(),
            coalesce_until: None,
        }
    }

    // D-PRL-03 (SRD PRL-03, PRL-06), D-PXY-15 (SRD PRL-10): the whole accounting at once, then
    // changes coalesced, and a heartbeat.
    async fn run(
        mut self,
        connection: &quinn::Connection,
        shutdown: &CancellationToken,
        token_expires_at: Option<SystemTime>,
    ) -> ReportEnd {
        let mut load = self.shared.load_version.subscribe();
        load.mark_unchanged();
        // An expiry too far away to represent is no expiry.
        let expiry = token_expires_at.and_then(|expires_at| {
            Instant::now().checked_add(
                expires_at
                    .duration_since(SystemTime::now())
                    .unwrap_or(Duration::ZERO),
            )
        });
        if let Err(end) = self.report(true).await {
            return end;
        }
        loop {
            let heartbeat_at = self.last_report_at + self.shared.config.heartbeat;
            tokio::select! {
                biased;
                () = shutdown.cancelled() => {
                    let _ = self.send.finish();
                    let _ = tokio::time::timeout(
                        self.shared.config.write_timeout,
                        self.send.stopped(),
                    )
                    .await;
                    return ReportEnd::Shutdown;
                }
                error = connection.closed() => return ReportEnd::Lost(error.to_string()),
                () = sleep_until_or_pending(expiry) => return ReportEnd::TokenExpired,
                Ok(()) = load.changed(), if self.coalesce_until.is_none() => {
                    load.mark_unchanged();
                    let send_at = self.last_report_at + self.shared.config.coalesce;
                    if Instant::now() >= send_at {
                        if let Err(end) = self.report(false).await {
                            return end;
                        }
                    } else {
                        self.coalesce_until = Some(send_at);
                    }
                }
                () = sleep_until_or_pending(self.coalesce_until) => {
                    self.coalesce_until = None;
                    load.mark_unchanged();
                    if let Err(end) = self.report(false).await {
                        return end;
                    }
                }
                () = tokio::time::sleep_until(heartbeat_at) => {
                    if let Err(end) = self.report(true).await {
                        return end;
                    }
                }
            }
        }
    }

    // D-PXY-06 (SRD PXY-09, MDL-09): a draining replica reports every model draining.
    /// The accounting now, sorted by model, one entry per model.
    fn sample(&self, now_ms: u64) -> Vec<ModelState> {
        let draining = self.shared.draining.load(Ordering::Relaxed);
        let mut models: BTreeMap<String, ModelState> = BTreeMap::new();
        for share in self.shared.load.shares() {
            let mut state = ModelState::from(share);
            if draining {
                state.status = Some(ModelStatus::Draining);
                state.state_observed_at_unix_ms = Some(now_ms);
            }
            models.entry(state.model.clone()).or_insert(state);
        }
        models.into_values().collect()
    }

    /// Sends the whole accounting when a value changed since the last whole report; else, when
    /// `heartbeat`, a report that only advances the time; else nothing.
    async fn report(&mut self, heartbeat: bool) -> Result<(), ReportEnd> {
        // Read before sampling: the sample reflects at least this version.
        let version = *self.shared.load_version.borrow();
        let now_ms = unix_ms(SystemTime::now());
        let models = self.sample(now_ms);
        let changed = self
            .sent
            .as_ref()
            .is_none_or(|sent| !same_model_values(sent, &models));
        if !changed && !heartbeat {
            // The relay holds these values already.
            self.mark_reported(version);
            return Ok(());
        }
        self.sequence += 1;
        let report = FeedReport {
            sequence: self.sequence,
            observed_at_unix_ms: Some(now_ms),
            models: changed.then(|| models.clone()),
        };
        let written = tokio::time::timeout(
            self.shared.config.write_timeout,
            write_feed_frame(&mut self.send, &FeedFrame::Report(report)),
        )
        .await;
        match written {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(ReportEnd::Lost(format!("writing a report: {error}"))),
            Err(_) => return Err(ReportEnd::Lost("writing a report timed out".to_owned())),
        }
        if changed {
            bump(&self.shared.counters.reports);
            self.sent = Some(models);
        } else {
            bump(&self.shared.counters.heartbeats);
        }
        self.last_report_at = Instant::now();
        self.mark_reported(version);
        Ok(())
    }

    fn mark_reported(&self, version: u64) {
        self.shared
            .reported
            .send_if_modified(|reported| match reported.get_mut(&self.id) {
                Some(current) if *current < version => {
                    *current = version;
                    true
                }
                _ => false,
            });
    }
}

impl Drop for Reporter {
    fn drop(&mut self) {
        self.shared.reported.send_modify(|reported| {
            reported.remove(&self.id);
        });
    }
}
