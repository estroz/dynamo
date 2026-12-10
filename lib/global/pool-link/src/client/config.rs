// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tunnel client configuration: identity, token, TLS trust, QUIC transport, timeouts, backoff and
//! the replica target (SDD 3.5, D-PXY-01; SDD 4.7, D-SEC-02, D-SEC-03).
//!
//! [`build_quic_client_config`] is the client half of nvcf `stargate-tls`
//! (`build_quic_client_config`, `build_trusted_quic_client_config_with_alpn`,
//! `build_insecure_quic_client_config_with_alpn`) together with the transport settings of Pylon's
//! `quic_http_tunnel/endpoint.rs` `build_trusted_client_config`. Changes from those:
//!
//! - The client now sets QUIC keep-alive and idle timeout (D-PXY-01: "QUIC keep-alive moves to the
//!   client side as well"), with Stargate's reverse-listener defaults (5 s and 15 s, nvcf
//!   `stargate/src/tunnel/mod.rs` `ReverseTunnelLiveness`). Pylon set neither.
//! - The rustls crypto provider is the process default when one is installed (Pylon installs
//!   aws-lc-rs), else ring; this crate never installs a process-wide default itself.
//! - TLS 1.3 only (QUIC requires it) and no ALPN: raw QUIC negotiates none, and released
//!   Stargates reject a raw QUIC client that offers one (D-API-04).
//! - The insecure mode still checks the handshake signature against the presented certificate;
//!   only the chain and name checks are skipped.
//!
//! [`ReplicaTarget::from_dial_addr`] keeps Pylon's `derive_sni`: an IP literal or `localhost`
//! dials with the server name `stargate`.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject as _;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};

use crate::auth::TokenProvider;
use crate::client::TunnelError;
use crate::wire::{
    HandshakeRequest, PROTOCOL_VERSION, TunnelTransportProtocol, new_incarnation_for_process_start,
};

// D-PXY-01 (SRD PXY-01): Stargate's reverse-listener liveness defaults, now on the client too.
/// QUIC keep-alive interval, as Stargate's reverse listener (`ReverseTunnelLiveness`).
pub const DEFAULT_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(5);
/// QUIC idle timeout, as Stargate's reverse listener. QUIC uses the smaller of the two peers'
/// values, so a tunnel whose Stargate vanished is detected within this bound.
pub const DEFAULT_MAX_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
/// Request streams Stargate may have open on one tunnel at once (nvcf `stargate-tls`
/// `MAX_CONCURRENT_TUNNEL_STREAMS`). Each proxied request holds one stream until it finishes, so
/// quinn's default of 100 would cap a pool far below its concurrency.
pub const MAX_CONCURRENT_TUNNEL_STREAMS: u32 = 16_384;
/// Bound on resolution, dial and handshake of one connection attempt (Pylon's
/// `REVERSE_TUNNEL_CONNECT_TIMEOUT`).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Bound on the wait for in-flight requests on shutdown (Pylon's
/// `DEFAULT_SHUTDOWN_DRAIN_TIMEOUT`).
pub const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(90);
/// Bound on the wait, after a response is finished, until Stargate acknowledges its last bytes
/// (Pylon's raw QUIC `RESPONSE_DELIVERY_TIMEOUT`).
pub const DEFAULT_RESPONSE_DELIVERY_TIMEOUT: Duration = Duration::from_secs(90);
/// How long a draining connection waits for Stargate to close it before closing it itself, so a
/// relay in front of Stargate can pass on the last response bytes (Pylon's
/// `REVERSE_TUNNEL_CLOSE_LINGER`).
pub const DEFAULT_CLOSE_LINGER: Duration = Duration::from_secs(1);
/// Server name used when the dial address is an IP literal or `localhost` (Pylon's `derive_sni`).
pub const FALLBACK_SERVER_NAME: &str = "stargate";
/// Bound on the wait for a request stream's head after Stargate opened the stream. Stargate
/// writes the head right after opening, so this only frees a task held by a stalled or faulty
/// peer.
pub const DEFAULT_REQUEST_HEAD_TIMEOUT: Duration = Duration::from_secs(10);

// D-SG-17 (SRD SEC-L2-08): decoded heads live outside the flow-control window, so their number is
// bounded per connection.
/// Request heads one tunnel decodes at once (64). With the 1 MiB head cap
/// (`wire::protocol::MAX_REQUEST_HEAD_BYTES`) at most 64 MiB of heads are being decoded per
/// tunnel; further streams wait unread, their bytes held by the receive window. A real head is a
/// few KiB, so the limit only matters against a faulty peer.
pub const MAX_CONCURRENT_HEAD_READS: usize = 64;

// D-SG-17 (SRD SEC-L2-08): flow-control windows bound what Stargate can make a pool proxy buffer.
/// Connection receive window: request bytes (heads and bodies, all streams together) Stargate
/// may have sent on one tunnel that handlers have not read yet (64 MiB). quinn's default is
/// unbounded.
pub const DEFAULT_RECEIVE_WINDOW: u64 = 64 * 1024 * 1024;
/// Stream receive window: unread request bytes per stream (2 MiB, about quinn's default of
/// 1.25 MB rounded up), enough for one round trip of upload at 160 Mbit/s and 100 ms.
pub const DEFAULT_STREAM_RECEIVE_WINDOW: u64 = 2 * 1024 * 1024;

// D-PXY-01 (SRD PXY-01): QUIC transport settings of a tunnel connection.
/// QUIC transport settings of every tunnel connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuicTransportSettings {
    /// Interval of QUIC PING frames while the connection is otherwise idle. Must be shorter than
    /// `max_idle_timeout`.
    pub keep_alive_interval: Duration,
    /// Idle time after which the connection is considered lost. QUIC uses the smaller of this and
    /// Stargate's value.
    pub max_idle_timeout: Duration,
    /// Bidirectional streams Stargate may open concurrently (one per request).
    pub max_concurrent_streams: u32,
    /// Connection-level flow-control window, in bytes. It bounds the request data (heads and
    /// bodies) buffered for this tunnel and not yet read by handlers, across all streams:
    /// Stargate cannot send more until handlers read. Must be non-zero, at least
    /// `stream_receive_window`, and below 2^62.
    pub receive_window: u64,
    /// Per-stream flow-control window, in bytes: unread request data buffered for one stream.
    /// Must be non-zero.
    pub stream_receive_window: u64,
}

impl Default for QuicTransportSettings {
    fn default() -> Self {
        Self {
            keep_alive_interval: DEFAULT_KEEP_ALIVE_INTERVAL,
            max_idle_timeout: DEFAULT_MAX_IDLE_TIMEOUT,
            max_concurrent_streams: MAX_CONCURRENT_TUNNEL_STREAMS,
            receive_window: DEFAULT_RECEIVE_WINDOW,
            stream_receive_window: DEFAULT_STREAM_RECEIVE_WINDOW,
        }
    }
}

// D-PXY-01 (SRD RES-07): reconnect backoff bounds.
/// Reconnect backoff of a replica tunnel. Every delay lies in `[initial, max]` and carries random
/// jitter (SRD RES-07); see [`crate::client::ReplicaTunnel::run`] for the schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackoffConfig {
    /// Smallest delay, and the start of the schedule. Default 1 s.
    pub initial: Duration,
    /// Largest delay. Default 30 s.
    pub max: Duration,
    /// A connection that stayed up at least this long resets the schedule to `initial` when it
    /// drops, as Pylon does. Default 60 s.
    pub reset_after: Duration,
}

impl Default for BackoffConfig {
    fn default() -> Self {
        Self {
            initial: Duration::from_secs(1),
            max: Duration::from_secs(30),
            reset_after: Duration::from_secs(60),
        }
    }
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): how the client verifies Stargate's certificate.
/// How the client verifies the Stargate replica's TLS certificate.
#[derive(Clone)]
pub enum TlsTrust {
    /// Verify the certificate chain against these trust anchors (the L2 private CA bundle) and
    /// the certificate's name against the replica's server name (D-SEC-02).
    Roots(Vec<CertificateDer<'static>>),
    /// Accept any certificate. For local development only, as Pylon's `--quic-insecure`: D-SEC-02
    /// requires production configuration checks to reject it. The TLS handshake signature is
    /// still verified against the presented certificate.
    InsecureSkipVerify,
}

impl fmt::Debug for TlsTrust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Roots(roots) => write!(f, "Roots({} certificates)", roots.len()),
            Self::InsecureSkipVerify => f.write_str("InsecureSkipVerify"),
        }
    }
}

impl TlsTrust {
    /// Trust anchors from a PEM bundle (every `CERTIFICATE` section). Fails when the bundle holds
    /// no certificate or a section does not parse.
    pub fn from_pem(pem: &[u8]) -> Result<Self, TunnelError> {
        let roots = CertificateDer::pem_slice_iter(pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| TunnelError::Tls(format!("failed to parse trust bundle: {error}")))?;
        if roots.is_empty() {
            return Err(TunnelError::Tls(
                "trust bundle contains no certificates".to_owned(),
            ));
        }
        Ok(Self::Roots(roots))
    }
}

// D-PXY-01 (SRD PXY-01): one Stargate replica to dial.
/// One Stargate replica: where to dial and which name to present.
///
/// D-DSC-01 lists, per replica, its regional ingress address and SNI name; the regional router
/// (stargate-k8s-router) routes each QUIC connection by SNI to the named replica.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReplicaTarget {
    /// `host:port` of the replica's regional ingress, or of the replica itself. Resolved again on
    /// every dial.
    pub dial_addr: String,
    /// The replica's name: sent as TLS SNI and checked against its certificate. Must be a DNS
    /// name or IP address. With an IP address rustls sends no SNI, so a regional router that
    /// routes by SNI (stargate-k8s-router) cannot route the connection: use IP names only when
    /// dialing a replica directly.
    pub server_name: String,
}

impl ReplicaTarget {
    /// A replica reached at `dial_addr` under the name `server_name`.
    pub fn new(dial_addr: impl Into<String>, server_name: impl Into<String>) -> Self {
        Self {
            dial_addr: dial_addr.into(),
            server_name: server_name.into(),
        }
    }

    /// A replica whose name is the host of `dial_addr`, or [`FALLBACK_SERVER_NAME`] when that host
    /// is an IP literal or `localhost` (Pylon's `derive_sni`, kept for Pylon's existing
    /// configuration).
    pub fn from_dial_addr(dial_addr: impl Into<String>) -> Self {
        let dial_addr = dial_addr.into();
        let server_name = derive_server_name(&dial_addr);
        Self {
            dial_addr,
            server_name,
        }
    }

    /// Checks that `dial_addr` ends in a non-zero port (`host:port` or `[v6]:port`) and that
    /// `server_name` is a DNS name or IP address, as TLS requires. Resolution happens later.
    pub fn validate(&self) -> Result<(), TunnelError> {
        let port = self
            .dial_addr
            .rsplit_once(':')
            .and_then(|(host, port)| (!host.is_empty()).then_some(port))
            .and_then(|port| port.parse::<u16>().ok())
            .filter(|port| *port != 0);
        if port.is_none() {
            return Err(TunnelError::Config(format!(
                "dial address {:?} is not host:port",
                self.dial_addr
            )));
        }
        ServerName::try_from(self.server_name.as_str()).map_err(|_| {
            TunnelError::Config(format!(
                "server name {:?} is not a DNS name or IP address",
                self.server_name
            ))
        })?;
        Ok(())
    }
}

pub(crate) fn derive_server_name(dial_addr: &str) -> String {
    let host = dial_addr
        .strip_prefix('[')
        .and_then(|rest| rest.split_once(']').map(|(host, _)| host))
        .or_else(|| dial_addr.rsplit_once(':').map(|(host, _)| host))
        .unwrap_or(dial_addr);
    if host.parse::<std::net::IpAddr>().is_ok() || host == "localhost" {
        FALLBACK_SERVER_NAME.to_owned()
    } else {
        host.to_owned()
    }
}

// D-PXY-01 (SRD PXY-01, RES-07), D-SEC-03 (SRD PSA-02): everything one pool proxy replica needs
// to dial Stargate replicas.
/// Configuration of a [`crate::client::TunnelClient`].
///
/// Build it with [`Self::new`] and adjust the public fields. [`Self::validate`] states the rules;
/// [`crate::client::TunnelClient::new`] calls it.
#[derive(Debug, Clone)]
pub struct TunnelClientConfig {
    /// This pool proxy replica's ID (the pod UID). Sent as `replicaId` and, for released
    /// Stargates, as `inferenceServerId` (D-API-04). Must not be empty.
    pub replica_id: String,
    /// This process's incarnation (D-SG-08). [`Self::new`] sets it from
    /// [`new_incarnation_for_process_start`]; it stays the same across reconnects and changes
    /// only with a restart. Must not be 0.
    pub incarnation: u64,
    /// Source of the pool token (D-SEC-03), read for every handshake. `None` sends no token,
    /// which only a Stargate that allows unauthenticated pools accepts (D-SEC-06).
    pub token: Option<TokenProvider>,
    /// How Stargate's certificate is verified (D-SEC-02).
    pub tls: TlsTrust,
    /// QUIC keep-alive, idle timeout and stream limit.
    pub transport: QuicTransportSettings,
    /// Bound on resolution, dial and handshake of one attempt. Must not be zero.
    pub connect_timeout: Duration,
    /// Reconnect backoff of [`crate::client::ReplicaTunnel::run`].
    pub backoff: BackoffConfig,
    /// On shutdown or drain, how long in-flight requests may take before they are cancelled.
    /// Streams Stargate opens meanwhile are refused at once (see
    /// [`crate::client::TunnelConnection::serve`]).
    pub drain_timeout: Duration,
    /// Bound on the wait for a request head after Stargate opened the stream. Must not be zero.
    pub request_head_timeout: Duration,
    /// After a finished response, how long its stream waits for Stargate's acknowledgement.
    pub response_delivery_timeout: Duration,
    /// After draining, how long to wait for Stargate to close the connection first.
    pub close_linger: Duration,
}

impl TunnelClientConfig {
    /// Defaults for everything but the identity and the trust: incarnation from
    /// [`new_incarnation_for_process_start`], no token, and the `DEFAULT_*` constants of this
    /// module.
    pub fn new(replica_id: impl Into<String>, tls: TlsTrust) -> Self {
        Self {
            replica_id: replica_id.into(),
            incarnation: new_incarnation_for_process_start(),
            token: None,
            tls,
            transport: QuicTransportSettings::default(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            backoff: BackoffConfig::default(),
            drain_timeout: DEFAULT_DRAIN_TIMEOUT,
            request_head_timeout: DEFAULT_REQUEST_HEAD_TIMEOUT,
            response_delivery_timeout: DEFAULT_RESPONSE_DELIVERY_TIMEOUT,
            close_linger: DEFAULT_CLOSE_LINGER,
        }
    }

    /// Checks the rules documented on the fields, plus: the keep-alive interval is non-zero and
    /// shorter than the idle timeout (as Stargate requires of its own), the idle timeout fits
    /// QUIC's transport parameter, the stream limit and receive windows follow
    /// [`QuicTransportSettings`], and the backoff has `0 < initial <= max`.
    pub fn validate(&self) -> Result<(), TunnelError> {
        let invalid = |message: &str| Err(TunnelError::Config(message.to_owned()));
        if self.replica_id.is_empty() {
            return invalid("replica_id must not be empty");
        }
        if self.incarnation == 0 {
            return invalid("incarnation must not be 0");
        }
        let transport = &self.transport;
        if transport.keep_alive_interval.is_zero()
            || transport.keep_alive_interval >= transport.max_idle_timeout
        {
            return invalid("keep_alive_interval must be non-zero and below max_idle_timeout");
        }
        if quinn::IdleTimeout::try_from(transport.max_idle_timeout).is_err() {
            return invalid("max_idle_timeout does not fit QUIC transport parameters");
        }
        if transport.max_concurrent_streams == 0 {
            return invalid("max_concurrent_streams must not be 0");
        }
        if transport.stream_receive_window == 0
            || transport.receive_window < transport.stream_receive_window
            || quinn::VarInt::from_u64(transport.receive_window).is_err()
        {
            return invalid(
                "receive windows must have 0 < stream_receive_window <= receive_window < 2^62",
            );
        }
        if self.request_head_timeout.is_zero() {
            return invalid("request_head_timeout must not be zero");
        }
        if self.connect_timeout.is_zero() {
            return invalid("connect_timeout must not be zero");
        }
        if self.backoff.initial.is_zero() || self.backoff.initial > self.backoff.max {
            return invalid("backoff must have 0 < initial <= max");
        }
        Ok(())
    }

    // D-API-04 (SRD PXY-01, SVC-04): the v2 handshake every L2 pool proxy sends.
    /// The handshake this client sends: protocol version [`PROTOCOL_VERSION`], the token, the
    /// replica ID (also as the legacy `inferenceServerId`) and the incarnation.
    pub(crate) fn handshake_request(&self, auth_token: Option<String>) -> HandshakeRequest {
        HandshakeRequest {
            inference_server_id: self.replica_id.clone(),
            auth_token,
            protocol_version: PROTOCOL_VERSION,
            replica_id: Some(self.replica_id.clone()),
            incarnation: self.incarnation,
        }
    }
}

pub(crate) fn crypto_provider() -> Arc<CryptoProvider> {
    CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::ring::default_provider()))
}

// D-PXY-01 (SRD PXY-01), D-SEC-02 (SRD SEC-L2-02, PSA-01): the QUIC client config of every tunnel.
/// The QUIC client configuration of a tunnel: TLS 1.3 with `trust`, no ALPN (raw QUIC, as
/// released Stargates expect), and `transport`'s keep-alive, idle timeout, stream limit and
/// receive windows. The crypto provider is the process default rustls provider at the time of the
/// call when one is installed, else ring.
///
/// Pure: builds the configuration and opens nothing. Fails when `trust` has no usable anchor or
/// `transport` breaks the rules of [`TunnelClientConfig::validate`].
pub fn build_quic_client_config(
    trust: &TlsTrust,
    transport: &QuicTransportSettings,
) -> Result<quinn::ClientConfig, TunnelError> {
    // D-API-04 (SRD SVC-04): raw QUIC offers no ALPN, as released Stargates expect.
    build_quic_client_config_with_alpn(
        trust,
        transport,
        TunnelTransportProtocol::RawQuic.alpn_protocols(),
    )
}

/// [`build_quic_client_config`] offering `alpn` (the accounting feed offers its own, D-PXY-15).
pub(crate) fn build_quic_client_config_with_alpn(
    trust: &TlsTrust,
    transport: &QuicTransportSettings,
    alpn: Vec<Vec<u8>>,
) -> Result<quinn::ClientConfig, TunnelError> {
    let provider = crypto_provider();
    let builder = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|error| TunnelError::Tls(error.to_string()))?;
    let mut tls = match trust {
        TlsTrust::Roots(roots) => {
            let mut store = rustls::RootCertStore::empty();
            for root in roots {
                store.add(root.clone()).map_err(|error| {
                    TunnelError::Tls(format!("failed to add trust anchor: {error}"))
                })?;
            }
            if store.is_empty() {
                return Err(TunnelError::Tls("no trust anchors configured".to_owned()));
            }
            builder.with_root_certificates(store).with_no_client_auth()
        }
        TlsTrust::InsecureSkipVerify => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(SkipCertificateChecks { provider }))
            .with_no_client_auth(),
    };
    tls.alpn_protocols = alpn;

    let crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls)
        .map_err(|error| TunnelError::Tls(error.to_string()))?;
    let mut config = quinn::ClientConfig::new(Arc::new(crypto));

    let mut quic_transport = quinn::TransportConfig::default();
    quic_transport.keep_alive_interval(Some(transport.keep_alive_interval));
    quic_transport.max_idle_timeout(Some(
        quinn::IdleTimeout::try_from(transport.max_idle_timeout).map_err(|_| {
            TunnelError::Config("max_idle_timeout does not fit QUIC transport parameters".into())
        })?,
    ));
    quic_transport.max_concurrent_bidi_streams(transport.max_concurrent_streams.into());
    // D-SG-17 (SRD SEC-L2-08): bounded flow control; quinn's connection window is unbounded.
    let window = |bytes: u64| {
        quinn::VarInt::from_u64(bytes)
            .map_err(|_| TunnelError::Config("receive window does not fit a QUIC varint".into()))
    };
    quic_transport.receive_window(window(transport.receive_window)?);
    quic_transport.stream_receive_window(window(transport.stream_receive_window)?);
    config.transport_config(Arc::new(quic_transport));
    Ok(config)
}

/// Accepts any certificate chain and name, but still verifies the handshake signature with the
/// presented certificate (development only, see [`TlsTrust::InsecureSkipVerify`]).
#[derive(Debug)]
struct SkipCertificateChecks {
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for SkipCertificateChecks {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TunnelClientConfig {
        TunnelClientConfig::new("pod-uid-1", TlsTrust::InsecureSkipVerify)
    }

    // D-PXY-01 (SRD PXY-01): Stargate's liveness values and stream limit are the defaults.
    #[test]
    fn defaults_match_stargate() {
        let config = config();
        assert_eq!(config.transport.keep_alive_interval, Duration::from_secs(5));
        assert_eq!(config.transport.max_idle_timeout, Duration::from_secs(15));
        assert_eq!(config.transport.max_concurrent_streams, 16_384);
        assert_eq!(config.transport.receive_window, 64 * 1024 * 1024);
        assert_eq!(config.transport.stream_receive_window, 2 * 1024 * 1024);
        assert_eq!(config.request_head_timeout, Duration::from_secs(10));
        assert_eq!(config.backoff.initial, Duration::from_secs(1));
        assert_eq!(config.backoff.max, Duration::from_secs(30));
        assert_eq!(config.incarnation, new_incarnation_for_process_start());
        assert_ne!(config.incarnation, 0);
        assert!(config.token.is_none());
        config.validate().unwrap();
        build_quic_client_config(&config.tls, &config.transport).unwrap();
    }

    #[test]
    fn validate_rejects_each_broken_rule() {
        type BreakRule = fn(&mut TunnelClientConfig);
        let cases: [(&str, BreakRule); 12] = [
            ("replica_id", |c| c.replica_id.clear()),
            ("incarnation", |c| c.incarnation = 0),
            ("keep_alive_interval", |c| {
                c.transport.keep_alive_interval = c.transport.max_idle_timeout
            }),
            ("keep_alive_interval", |c| {
                c.transport.keep_alive_interval = Duration::ZERO
            }),
            ("max_idle_timeout", |c| {
                c.transport.max_idle_timeout = Duration::from_secs(u64::MAX / 2)
            }),
            ("max_concurrent_streams", |c| {
                c.transport.max_concurrent_streams = 0
            }),
            ("connect_timeout", |c| c.connect_timeout = Duration::ZERO),
            ("request_head_timeout", |c| {
                c.request_head_timeout = Duration::ZERO
            }),
            ("receive windows", |c| c.transport.stream_receive_window = 0),
            ("receive windows", |c| {
                c.transport.receive_window = c.transport.stream_receive_window - 1
            }),
            ("receive windows", |c| c.transport.receive_window = u64::MAX),
            ("backoff", |c| c.backoff.initial = c.backoff.max * 2),
        ];
        for (field, break_rule) in cases {
            let mut config = config();
            break_rule(&mut config);
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains(field), "{field}: {error}");
        }
    }

    // D-API-04 (SRD PXY-01, SVC-04): the client's handshake is a valid v2 handshake.
    #[test]
    fn handshake_request_is_v2() {
        let mut config = config();
        config.incarnation = 42;
        let request = config.handshake_request(Some("pool-token".to_owned()));
        assert_eq!(request.protocol_version, PROTOCOL_VERSION);
        assert_eq!(request.inference_server_id, "pod-uid-1");
        assert_eq!(request.replica_id.as_deref(), Some("pod-uid-1"));
        assert_eq!(request.incarnation, 42);
        assert_eq!(request.auth_token.as_deref(), Some("pool-token"));
        request.validate().unwrap();
        assert!(!request.is_legacy());
    }

    // D-PXY-01 (SRD PXY-01): Pylon's SNI derivation for configured dial addresses.
    #[test]
    fn server_name_derivation_matches_pylon() {
        for (addr, expected) in [
            (
                "stargate-0.us-east.l2.example:4433",
                "stargate-0.us-east.l2.example",
            ),
            ("127.0.0.1:4433", "stargate"),
            ("[::1]:4433", "stargate"),
            ("localhost:4433", "stargate"),
            ("stargate-ingress", "stargate-ingress"),
        ] {
            assert_eq!(ReplicaTarget::from_dial_addr(addr).server_name, expected);
        }
    }

    #[test]
    fn replica_target_validation() {
        for (addr, name) in [
            ("127.0.0.1:4433", "stargate-0.l2.test"),
            ("[::1]:4433", "stargate"),
            ("stargate.us-east.l2.example:4433", "10.0.0.7"),
        ] {
            ReplicaTarget::new(addr, name).validate().unwrap();
        }
        for (addr, name) in [
            ("127.0.0.1:4433", "not a name"),
            ("127.0.0.1:4433", ""),
            ("stargate-ingress", "stargate"),
            ("stargate-ingress:0", "stargate"),
            ("stargate-ingress:https", "stargate"),
            (":4433", "stargate"),
        ] {
            let error = ReplicaTarget::new(addr, name).validate().unwrap_err();
            assert!(matches!(error, TunnelError::Config(_)), "{addr} {name}");
        }
    }

    // D-SEC-02 (SRD SEC-L2-02): the trust bundle must hold at least one certificate.
    #[test]
    fn trust_bundle_from_pem() {
        let certified = rcgen::generate_simple_self_signed(vec!["stargate".to_owned()]).unwrap();
        let pem = format!("{}{}", certified.cert.pem(), certified.cert.pem());
        let TlsTrust::Roots(roots) = TlsTrust::from_pem(pem.as_bytes()).unwrap() else {
            panic!("expected roots");
        };
        assert_eq!(roots.len(), 2);
        let trust = TlsTrust::Roots(roots);
        assert_eq!(format!("{trust:?}"), "Roots(2 certificates)");
        build_quic_client_config(&trust, &QuicTransportSettings::default()).unwrap();

        assert!(TlsTrust::from_pem(b"").is_err());
        assert!(TlsTrust::from_pem(b"not pem").is_err());
        assert!(
            build_quic_client_config(&TlsTrust::Roots(Vec::new()), &Default::default()).is_err()
        );
    }
}
