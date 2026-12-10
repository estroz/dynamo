// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dial and handshake: [`TunnelClient::connect`] resolves a replica's address, dials the ordered
//! candidates over raw QUIC with the replica's name as SNI, sends handshake v2 and reads the ack
//! (SDD 3.5, D-PXY-01; SDD 3.8, D-API-04; SDD 4.7, D-SEC-02, D-SEC-03).
//!
//! Ported from nvcf `pylon-lib/src/quic_http_tunnel/reverse.rs` (`connect_reverse_quic_endpoint`,
//! `connect_first_reverse_quic_candidate`, `reverse_quic_dial_candidates`, the handshake half of
//! `start_reverse_quic_tunnel`) and `stargate-tls` (`ordered_dial_candidates`,
//! `quic_client_bind_addr`). Kept: IPv4 candidates first, each family in resolver order; one QUIC
//! endpoint per attempt, bound to the unspecified address of the candidate's family; the handshake
//! on the first bidirectional stream, finished before the ack is read; a NACK is an error carrying
//! Stargate's reason. Changed:
//!
//! - The handshake is v2 (D-API-04): protocol version, pool token, replica ID (also as the legacy
//!   `inferenceServerId`) and incarnation. The token is read just before the handshake is
//!   written, so every connection presents the current one (D-SEC-03).
//! - The ack's v2 fields become a [`TunnelSession`]; a v1 ack (no version) is accepted as a legacy
//!   session (SVC-04), and an ack selecting a version above the offer is an error.
//! - One timeout bounds resolution, dial and handshake together (Pylon applied its 5 s timeout
//!   around the same steps in `registration/reverse_tunnel.rs`), and each dial candidate gets an
//!   equal share of it, so an unreachable first address no longer uses up the whole attempt
//!   (Pylon waited for quinn's handshake timeout on each candidate in turn).
//! - No HTTP/3 or WebTransport path: raw QUIC is the only L2 transport.

use std::future::Future;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use quinn::{Connection, Endpoint, VarInt};
use tokio::sync::watch;
use tracing::{debug, warn};

use crate::client::registry::ConnectedStargates;
use crate::client::replica::{ReplicaStatus, ReplicaTunnel};
use crate::client::serve::{ControlStreamHook, TunnelConnection};
use crate::client::{
    ReplicaTarget, TunnelClientConfig, TunnelError, TunnelHandler, build_quic_client_config,
};
use crate::wire::{
    HandshakeAck, LEGACY_PROTOCOL_VERSION, ProtocolError, StreamStopCode, read_handshake_ack,
    write_handshake,
};

// D-PXY-01 (SRD PXY-01, RES-07): the shared tunnel client every pool proxy runs.
/// Dials Stargate replicas and serves their request streams with one handler.
///
/// Inert until used (D-PXY-13): [`Self::new`] and [`Self::replica`] validate and store; only
/// [`Self::connect`] and [`ReplicaTunnel::run`] resolve, bind sockets, dial or start tasks. Cheap
/// to clone; clones share the handler.
pub struct TunnelClient<H> {
    pub(crate) config: Arc<TunnelClientConfig>,
    pub(crate) handler: Arc<H>,
    pub(crate) control: Option<Arc<dyn ControlStreamHook>>,
    pub(crate) connected: ConnectedStargates,
    /// Set once the insecure-trust warning was logged, so it is logged once per client.
    insecure_warned: Arc<AtomicBool>,
}

impl<H> Clone for TunnelClient<H> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            handler: self.handler.clone(),
            control: self.control.clone(),
            connected: self.connected.clone(),
            insecure_warned: self.insecure_warned.clone(),
        }
    }
}

impl<H> std::fmt::Debug for TunnelClient<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TunnelClient")
            .field("config", &self.config)
            .field("control_hook", &self.control.is_some())
            .finish_non_exhaustive()
    }
}

impl<H: TunnelHandler> TunnelClient<H> {
    /// A client for `config` that serves every request stream with `handler`. Validates the
    /// configuration ([`TunnelClientConfig::validate`], and a trial
    /// [`build_quic_client_config`]); opens nothing.
    ///
    /// The QUIC client configuration is built again for every connection attempt, so it uses the
    /// rustls crypto provider installed when the attempt starts (Pylon installs aws-lc-rs after
    /// building its tunnel configuration); without one, ring. Rebuilding also discards rustls's
    /// session cache, so a reconnect never resumes a TLS session; at reconnect rates (one attempt
    /// per backoff step) a full handshake costs nothing that matters.
    pub fn new(config: TunnelClientConfig, handler: H) -> Result<Self, TunnelError> {
        config.validate()?;
        build_quic_client_config(&config.tls, &config.transport)?;
        Ok(Self {
            config: Arc::new(config),
            handler: Arc::new(handler),
            control: None,
            connected: ConnectedStargates::new(),
            insecure_warned: Arc::default(),
        })
    }

    // D-API-05 (SRD PRL-01, PRL-03), D-PRL-09 (SRD PRL-01): the relay's control stream.
    /// Sets the hook that runs the control stream on every connection that is not a legacy v1
    /// session (see [`ControlStreamHook`]): the pool relay's (`crate::relay::Relay::hook`).
    /// Without one, no control stream is opened, as on every pool proxy's tunnel from protocol
    /// version 4.
    pub fn with_control_hook(mut self, hook: Arc<dyn ControlStreamHook>) -> Self {
        self.control = Some(hook);
        self
    }

    // D-DSC-05 (SRD DSC-05, OBS-11): the registry the relay announces.
    /// Shares `registry` as this client's set of connected Stargate replicas: every connection it
    /// serves adds its Stargate ID for as long as it serves. Give the same registry to the relay
    /// (`crate::relay::Relay`). Without this call the client keeps a registry of its
    /// own ([`Self::connected_stargates`]).
    pub fn with_connected_stargates(mut self, registry: ConnectedStargates) -> Self {
        self.connected = registry;
        self
    }

    /// The set of Stargate replicas this client's connections serve.
    pub fn connected_stargates(&self) -> &ConnectedStargates {
        &self.connected
    }

    /// The configuration this client was built with.
    pub fn config(&self) -> &TunnelClientConfig {
        &self.config
    }

    /// The handler every request stream is dispatched to.
    pub fn handler(&self) -> &Arc<H> {
        &self.handler
    }

    // D-PXY-01 (SRD PXY-01): the per-replica connection API.
    /// A long-running tunnel to one replica, which connects, serves and reconnects when
    /// [`ReplicaTunnel::run`] is called, plus a receiver of its [`ReplicaStatus`] (initially
    /// [`ReplicaStatus::Idle`]). Does nothing until `run`.
    ///
    /// Following the full discovered set of replicas (dialing new ones, dropping removed ones,
    /// D-DSC-03) is `crate::discovery::TunnelSet` (feature `discovery`), which holds one
    /// `ReplicaTunnel` per listed replica.
    ///
    /// Fails when `target` is malformed ([`ReplicaTarget::validate`]), so a configuration error
    /// is reported here instead of being retried forever.
    pub fn replica(
        &self,
        target: ReplicaTarget,
    ) -> Result<(ReplicaTunnel<H>, watch::Receiver<ReplicaStatus>), TunnelError> {
        target.validate()?;
        Ok(ReplicaTunnel::new(self.clone(), target))
    }

    // D-PXY-01 (SRD PXY-01), D-API-04 (SRD PXY-01, SVC-04): one dial and handshake.
    /// One connection attempt: resolve `target.dial_addr`, dial the candidates in order with
    /// `target.server_name` as SNI, then send handshake v2 and read the ack, all within
    /// [`TunnelClientConfig::connect_timeout`]. The returned connection serves nothing until
    /// [`TunnelConnection::serve`].
    ///
    /// Fails with [`TunnelError::Rejected`] on a NACK, and with the other [`TunnelError`]
    /// variants on resolution, dial, token, framing or timeout failures. No retry here;
    /// [`ReplicaTunnel::run`] retries with backoff.
    pub async fn connect(
        &self,
        target: &ReplicaTarget,
    ) -> Result<TunnelConnection<H>, TunnelError> {
        let timeout = self.config.connect_timeout;
        tokio::time::timeout(timeout, self.connect_unbounded(target))
            .await
            .map_err(|_| TunnelError::ConnectTimeout {
                addr: target.dial_addr.clone(),
                timeout,
            })?
    }

    async fn connect_unbounded(
        &self,
        target: &ReplicaTarget,
    ) -> Result<TunnelConnection<H>, TunnelError> {
        target.validate()?;
        let server_name = target.server_name.as_str();
        let resolved: Vec<SocketAddr> = tokio::net::lookup_host(&target.dial_addr)
            .await
            .map_err(|source| TunnelError::Resolve {
                addr: target.dial_addr.clone(),
                source,
            })?
            .collect();
        let candidates = ordered_dial_candidates(resolved);
        if candidates.is_empty() {
            return Err(TunnelError::NoResolvedAddress {
                addr: target.dial_addr.clone(),
            });
        }
        debug!(
            dial_addr = %target.dial_addr,
            server_name = %server_name,
            candidates = ?candidates,
            "dialing Stargate replica"
        );
        let quic = build_quic_client_config(&self.config.tls, &self.config.transport)?;
        self.warn_if_token_unverified();
        let (endpoint, connection) =
            dial(&candidates, server_name, &quic, self.config.connect_timeout)
                .await
                .map_err(|failures| TunnelError::Connect {
                    addr: target.dial_addr.clone(),
                    failures,
                })?;

        match handshake(&connection, &self.config, target).await {
            Ok(session) => Ok(TunnelConnection::new(
                self.clone(),
                session,
                connection,
                endpoint,
            )),
            Err(error) => {
                connection.close(VarInt::from(StreamStopCode::Ok), b"handshake failed");
                Err(error)
            }
        }
    }
}

impl<H> TunnelClient<H> {
    // D-SEC-02 (SRD SEC-L2-02, PSA-01): say so when a token goes to an unverified server.
    /// Logs once per client, without the token, that the pool token is sent to a server whose
    /// certificate is not verified ([`crate::client::TlsTrust::InsecureSkipVerify`]).
    fn warn_if_token_unverified(&self) {
        if matches!(self.config.tls, crate::client::TlsTrust::InsecureSkipVerify)
            && self.config.token.is_some()
            && !self.insecure_warned.swap(true, Ordering::Relaxed)
        {
            warn!(
                replica_id = %self.config.replica_id,
                "pool token sent without server certificate verification \
                 (TlsTrust::InsecureSkipVerify); for development only"
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn warned_insecure_token(&self) -> bool {
        self.insecure_warned.load(Ordering::Relaxed)
    }
}

// D-PXY-01 (SRD PXY-01): dial candidate order kept from `stargate-tls`.
/// IPv4 addresses first, then IPv6, each family in resolver order (nvcf `stargate-tls`
/// `ordered_dial_candidates`). Nothing is dropped, so an IPv6-only target still dials.
pub fn ordered_dial_candidates(resolved: impl IntoIterator<Item = SocketAddr>) -> Vec<SocketAddr> {
    let (mut ipv4, ipv6): (Vec<_>, Vec<_>) = resolved.into_iter().partition(SocketAddr::is_ipv4);
    ipv4.extend(ipv6);
    ipv4
}

/// An ephemeral unspecified local address of `remote`'s family (nvcf `stargate-tls`
/// `quic_client_bind_addr`).
fn quic_client_bind_addr(remote: SocketAddr) -> SocketAddr {
    match remote {
        SocketAddr::V4(_) => SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), 0),
        SocketAddr::V6(_) => SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), 0),
    }
}

/// Tries `connect` on each candidate in order and returns the first success. On total failure,
/// returns every candidate's error, in order (Pylon's `connect_first_reverse_quic_candidate`).
pub(crate) async fn connect_first<T, Connect, ConnectFuture>(
    candidates: &[SocketAddr],
    mut connect: Connect,
) -> Result<(SocketAddr, T), String>
where
    Connect: FnMut(SocketAddr) -> ConnectFuture,
    ConnectFuture: Future<Output = Result<T, String>>,
{
    let mut failures = Vec::new();
    for candidate in candidates {
        match connect(*candidate).await {
            Ok(connected) => return Ok((*candidate, connected)),
            Err(error) => failures.push(format!("{candidate}: {error}")),
        }
    }
    Err(failures.join("; "))
}

// D-PXY-01 (SRD PXY-01): ordered candidates, each with a share of the attempt's budget.
/// Dials `candidates` in order and returns the first connection. With several candidates each
/// gets `budget / candidates.len()`, so one unreachable address cannot use the whole budget
/// before the next is tried; a single candidate is bounded only by the caller's timeout. On
/// failure, returns every candidate's error in order.
pub(crate) async fn dial(
    candidates: &[SocketAddr],
    server_name: &str,
    quic: &quinn::ClientConfig,
    budget: Duration,
) -> Result<(Endpoint, Connection), String> {
    let per_candidate = (candidates.len() > 1).then(|| budget / candidates.len() as u32);
    let (_, connected) = connect_first(candidates, |candidate| {
        let attempt = dial_candidate(candidate, server_name, quic.clone());
        async move {
            let Some(share) = per_candidate else {
                return attempt.await;
            };
            tokio::time::timeout(share, attempt)
                .await
                .unwrap_or_else(|_| Err(format!("timed out after {} ms", share.as_millis())))
        }
    })
    .await?;
    Ok(connected)
}

async fn dial_candidate(
    candidate: SocketAddr,
    server_name: &str,
    config: quinn::ClientConfig,
) -> Result<(Endpoint, Connection), String> {
    let endpoint = Endpoint::client(quic_client_bind_addr(candidate))
        .map_err(|error| format!("binding a QUIC client endpoint failed: {error}"))?;
    let connecting = endpoint
        .connect_with(config, candidate, server_name)
        .map_err(|error| format!("starting the QUIC connection failed: {error}"))?;
    let connection = connecting
        .await
        .map_err(|error| format!("QUIC connection failed: {error}"))?;
    debug!(
        remote_addr = %connection.remote_address(),
        server_name,
        stable_id = connection.stable_id(),
        "Stargate replica QUIC connection established"
    );
    Ok((endpoint, connection))
}

// D-API-04 (SRD PXY-01, SVC-04): handshake v2. D-SEC-03 (SRD PSA-02, PSA-06): presents the
// current token on every handshake; renewing it in band is the relay's `tokenRefresh`.
async fn handshake(
    connection: &Connection,
    config: &TunnelClientConfig,
    target: &ReplicaTarget,
) -> Result<TunnelSession, TunnelError> {
    let token = match &config.token {
        Some(provider) => Some(provider.token().await?),
        None => None,
    };
    let token_expires_at = token.as_ref().and_then(|token| token.expires_at());
    if let Some(expires_at) = token.as_ref().and_then(|token| token.expires_at())
        && expires_at <= SystemTime::now()
    {
        // D-SEC-10 (SRD SEC-L2-06): the token itself is never logged.
        warn!(
            replica_id = %config.replica_id,
            "presenting a pool token whose expiry has passed by this host's clock"
        );
    }
    let request = config.handshake_request(token.map(|token| token.expose().to_owned()));

    let (mut send, mut recv) =
        connection
            .open_bi()
            .await
            .map_err(|source| TunnelError::Connection {
                context: "opening the handshake stream",
                source,
            })?;
    write_handshake(&mut send, &request)
        .await
        .map_err(|source| TunnelError::Handshake {
            context: "writing the handshake",
            source,
        })?;
    send.finish().map_err(|error| TunnelError::Handshake {
        context: "finishing the handshake stream",
        source: ProtocolError::Io(std::io::Error::other(error)),
    })?;
    let ack = read_handshake_ack(&mut recv)
        .await
        .map_err(|source| TunnelError::Handshake {
            context: "reading the handshake ack",
            source,
        })?;
    session_from_ack(
        ack,
        request.protocol_version,
        Presented {
            target: target.clone(),
            remote_address: connection.remote_address(),
            replica_id: config.replica_id.clone(),
            incarnation: config.incarnation,
            token_expires_at,
        },
    )
}

/// What the client presented in the handshake, carried into the [`TunnelSession`].
pub(crate) struct Presented {
    pub(crate) target: ReplicaTarget,
    pub(crate) remote_address: SocketAddr,
    pub(crate) replica_id: String,
    pub(crate) incarnation: u64,
    pub(crate) token_expires_at: Option<SystemTime>,
}

// D-API-04 (SRD PXY-01, SVC-04): ack handling, including NACKs and legacy v1 acks.
pub(crate) fn session_from_ack(
    ack: HandshakeAck,
    offered: u16,
    presented: Presented,
) -> Result<TunnelSession, TunnelError> {
    if !ack.accepted {
        return Err(TunnelError::Rejected { reason: ack.reason });
    }
    // A v1 Stargate leaves the field at 0; both 0 and 1 mean the legacy protocol.
    let selected = ack.protocol_version.max(LEGACY_PROTOCOL_VERSION);
    // D-PRL-09 (SRD PRL-01): versions 2 and 3 (the embedded relay role) are not spoken any more:
    // a Stargate selecting one expects a control stream from every proxy.
    if selected > offered || !crate::wire::is_supported_protocol_version(selected) {
        return Err(TunnelError::UnsupportedVersion { selected, offered });
    }
    let millis = |value: u32| (value > 0).then(|| Duration::from_millis(value.into()));
    Ok(TunnelSession {
        target: presented.target,
        remote_address: presented.remote_address,
        protocol_version: selected,
        stargate_id: ack.stargate_id,
        lease: millis(ack.lease_ms),
        heartbeat: millis(ack.heartbeat_ms),
        replica_id: presented.replica_id,
        incarnation: presented.incarnation,
        token_expires_at: presented.token_expires_at,
    })
}

// D-API-04 (SRD SVC-04), D-SG-08 (SRD DSC-07): what the handshake established.
/// The result of an accepted handshake with one Stargate replica.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunnelSession {
    /// The replica dialed.
    pub target: ReplicaTarget,
    /// The address the connection reached (one of the dial candidates).
    pub remote_address: SocketAddr,
    /// The negotiated protocol version: 1 for a released (v1) Stargate, else the version the ack
    /// selected, never above [`crate::wire::PROTOCOL_VERSION`].
    pub protocol_version: u16,
    /// The accepting Stargate replica's ID; `None` from a v1 Stargate.
    pub stargate_id: Option<String>,
    /// Membership lease after the last control stream closes; `None` when Stargate did not send
    /// one (use Stargate's default).
    pub lease: Option<Duration>,
    /// Interval of `stateUpdate` heartbeats on the control stream; `None` when Stargate did not
    /// send one (use the proxy's default, D-PRL-03).
    pub heartbeat: Option<Duration>,
    /// The replica ID this client presented (`replicaId`, also `inferenceServerId`).
    pub replica_id: String,
    /// The incarnation this client presented.
    pub incarnation: u64,
    /// Expiry of the pool token presented in the handshake (its JWT `exp`); `None` without a
    /// token or without a known expiry. The relay schedules `tokenRefresh` from it
    /// (D-SEC-03).
    pub token_expires_at: Option<SystemTime>,
}

impl TunnelSession {
    /// Whether the peer is a released v1 Stargate: request streams only, no control stream.
    pub fn is_legacy(&self) -> bool {
        crate::wire::is_legacy_protocol_version(self.protocol_version)
    }

    /// Whether this connection may carry a control stream (D-API-05): not a legacy v1 session.
    /// From protocol version 4 only a relay opens one (its client has a control hook); a pool
    /// proxy's client has none, so its tunnels carry requests only (D-PRL-09).
    pub fn control_stream_negotiated(&self) -> bool {
        !self.is_legacy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::PROTOCOL_VERSION;

    fn addr(value: &str) -> SocketAddr {
        value.parse().unwrap()
    }

    // D-PXY-01 (SRD PXY-01): IPv4 first, each family in resolver order, nothing dropped.
    #[test]
    fn dial_candidates_prefer_ipv4_and_keep_ipv6() {
        let resolved = [
            addr("[2001:db8::1]:443"),
            addr("10.0.0.1:443"),
            addr("[2001:db8::2]:443"),
            addr("10.0.0.2:443"),
        ];
        assert_eq!(
            ordered_dial_candidates(resolved),
            [resolved[1], resolved[3], resolved[0], resolved[2]]
        );
        assert_eq!(
            ordered_dial_candidates([resolved[0]]),
            [resolved[0]],
            "an IPv6-only target keeps its address"
        );
        assert!(ordered_dial_candidates([]).is_empty());
        assert_eq!(
            quic_client_bind_addr(resolved[0]),
            addr("[::]:0"),
            "IPv6 candidates bind an IPv6 socket"
        );
        assert_eq!(quic_client_bind_addr(resolved[1]), addr("0.0.0.0:0"));
    }

    // D-PXY-01 (SRD PXY-01): a failed candidate moves on to the next one.
    #[tokio::test]
    async fn connect_first_tries_candidates_in_order() {
        let candidates = [addr("10.0.0.1:1"), addr("10.0.0.2:1"), addr("10.0.0.3:1")];
        let mut tried = Vec::new();
        let (winner, value) = connect_first(&candidates, |candidate| {
            tried.push(candidate);
            async move {
                if candidate == candidates[1] {
                    Ok("connected")
                } else {
                    Err("refused".to_owned())
                }
            }
        })
        .await
        .unwrap();
        assert_eq!((winner, value), (candidates[1], "connected"));
        assert_eq!(tried, candidates[..2]);

        let error = connect_first(&candidates, |_| async {
            Err::<(), _>("refused".to_owned())
        })
        .await
        .unwrap_err();
        assert_eq!(
            error,
            "10.0.0.1:1: refused; 10.0.0.2:1: refused; 10.0.0.3:1: refused"
        );
    }

    fn ack(protocol_version: u16) -> HandshakeAck {
        HandshakeAck {
            accepted: true,
            reason: String::new(),
            protocol_version,
            stargate_id: Some("stargate-us-east-0".to_owned()),
            lease_ms: 30_000,
            heartbeat_ms: 1_000,
        }
    }

    fn session(ack: HandshakeAck) -> Result<TunnelSession, TunnelError> {
        session_from_ack(
            ack,
            PROTOCOL_VERSION,
            Presented {
                target: ReplicaTarget::new("127.0.0.1:1", "stargate-0"),
                remote_address: addr("127.0.0.1:1"),
                replica_id: "pod-uid-1".to_owned(),
                incarnation: 7,
                token_expires_at: None,
            },
        )
    }

    // D-API-04 (SRD SVC-04): version 4 acks carry the session fields and the selected version;
    // v1 acks read as legacy.
    #[test]
    fn ack_fields_become_the_session() {
        let v4 = session(ack(4)).unwrap();
        assert_eq!(v4.protocol_version, 4);
        assert_eq!(v4.stargate_id.as_deref(), Some("stargate-us-east-0"));
        assert_eq!(v4.lease, Some(Duration::from_secs(30)));
        assert_eq!(v4.heartbeat, Some(Duration::from_secs(1)));
        assert_eq!(v4.incarnation, 7);
        assert!(v4.control_stream_negotiated());

        for version in [0, 1] {
            let legacy = session(HandshakeAck {
                accepted: true,
                protocol_version: version,
                ..Default::default()
            })
            .unwrap();
            assert_eq!(legacy.protocol_version, 1, "ack version {version}");
            assert!(legacy.is_legacy());
            assert!(!legacy.control_stream_negotiated());
            assert_eq!((legacy.lease, legacy.heartbeat), (None, None));
            assert_eq!(legacy.stargate_id, None);
        }
    }

    // D-API-04 (SRD PXY-01): a NACK is an error with Stargate's reason; a version above the offer
    // is refused.
    #[test]
    fn nack_and_unoffered_versions_are_errors() {
        let error = session(HandshakeAck {
            accepted: false,
            reason: "authentication failed".to_owned(),
            ..ack(2)
        })
        .unwrap_err();
        assert!(
            matches!(&error, TunnelError::Rejected { reason } if reason == "authentication failed")
        );

        // D-API-04 (SRD SVC-04): this build offers 4; a Stargate that selects more is refused.
        let error = session(ack(PROTOCOL_VERSION + 1)).unwrap_err();
        assert!(matches!(
            error,
            TunnelError::UnsupportedVersion {
                selected: 5,
                offered: 4
            }
        ));
        // D-PRL-09 (SRD PRL-01): versions 2 and 3 ran the relay role in every proxy; a Stargate
        // selecting one is refused rather than served without the control stream it expects.
        for selected in [2, 3] {
            let error = session(ack(selected)).unwrap_err();
            assert!(
                matches!(error, TunnelError::UnsupportedVersion { selected: s, offered: 4 } if s == selected),
                "{error}"
            );
        }
    }
}
