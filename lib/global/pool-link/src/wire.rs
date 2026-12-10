// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! L2 tunnel wire format: request-stream frames, handshake v2, control-stream frames, and the
//! accounting feed from a pool proxy to its relay ([`feed`]).
//!
//! Implements SDD 3.8, D-API-04 (tunnel wire protocol v2) and D-API-05 (control stream), SDD 3.6,
//! D-PRL-09 (the relay's `poolState`, protocol version 4) and SDD 3.5, D-PXY-15 (the feed's
//! frames), and is the `wire` row of the SDD 2.1 module table (D-DEP-07). Satisfies SRD PXY-01 (one tunnel format
//! for every pool proxy), SVC-04 (versioned interface, compatibility with released peers),
//! DSC-13 (version rules) and SEC-L2-08 (size caps before parsing). The control frames carry
//! the announcement and state of D-PRL-01..03 with the lease semantics of D-SG-08 (SDD 3.3, 3.6).
//!
//! # Origin and compatibility
//!
//! This module is Stargate's `stargate-protocol` crate (NVIDIA/nvcf,
//! `src/libraries/rust/stargate/crates/protocol`) moved here wire-compatibly, so that crate can
//! become `pub use dynamo_pool_link::wire::*;`. Kept unchanged:
//!
//! - every public name and module path below `wire` (`protocol`, `stream`, `common`,
//!   `tunnel_contract`, `webtransport`, `webtransport_http`, and the root re-exports), except
//!   `protocol::ALPN_PROTOCOL`, removed (see below);
//! - the Cap'n Proto schema's file ID and every released struct, field, ordinal and type
//!   (`schema/pool_link.capnp`, continuing nvcf's `quic.capnp`);
//! - the optimized header and body encoders, which emit exactly the bytes the capnp builder does;
//! - the released v0.19.2 fixtures in `released_contract_fixtures`, which must keep decoding.
//!
//! Not source-compatible: [`HandshakeRequest`] and [`HandshakeAck`] gained public fields (handshake
//! v2), so struct literals that name only the v1 fields stop compiling. The nvcf re-export must
//! add `..Default::default()` at the three such sites in the nvcf Stargate workspace:
//! `crates/stargate/src/tunnel/reverse/handshake.rs` lines 128 and 153 (`HandshakeAck`) and
//! `crates/pylon-lib/src/quic_http_tunnel/reverse.rs` line 304 (`HandshakeRequest`). With the
//! defaults they encode a handshake that decodes exactly as the v1 one did (the encoding itself
//! is longer: the v2 data section and pointer are present, zeroed).
//!
//! Two facts of the existing protocol that its schema comments got wrong, kept as behaviour:
//!
//! - Raw QUIC request streams carry the HTTP request line as the pseudo headers `x-method` and
//!   `x-path`, and responses carry `x-status`; the old schema comments said `path` and
//!   `status_code`. Response trailers do carry `status_code`.
//! - Raw QUIC negotiates no ALPN ([`TunnelTransportProtocol::alpn_protocols`] returns an empty
//!   list for it); HTTP/3 and WebTransport use [`HTTP3_ALPN`]. `stargate-protocol` also defined
//!   `ALPN_PROTOCOL = "stargate-quic/1"`, which nothing referenced. D-API-04 says to use it as
//!   `stargate-quic/2` or remove it; it is removed here (nvcf never imports it). Using it would
//!   need Stargate to accept "no ALPN or stargate-quic/2" for as long as released peers exist,
//!   for no gain.
//!
//! # Versions (SVC-04, DSC-13)
//!
//! [`PROTOCOL_VERSION`] is 4. The handshake carries it both ways ([`HandshakeRequest`],
//! [`HandshakeAck`]); a peer that sends 0 (field absent) or 1 is a legacy v1 peer: request streams
//! only, no control stream, membership through the gRPC registration path (PSA-13). A version 4
//! Stargate answers a version 4 offer with 4 and a legacy offer with 1
//! ([`negotiate_protocol_version`]), so each side knows whether a control stream may exist and
//! which frames it may carry. The control stream is versioned by the handshake; its frames carry
//! no version of their own.
//!
//! | Version | Adds |
//! |---|---|
//! | 1 | Request streams (released v0.19.x) |
//! | 2 | Handshake v2 fields and the control stream (D-API-04, D-API-05) |
//! | 3 | The `drain` control frame, Stargate to proxy (D-SG-23, D-API-05); `PoolHello.desiredState` and `drainDeadlineUnixMs` deprecated |
//! | 4 | The separate pool relay (D-PRL-09): only relay replicas open a control stream, and publish `poolState` (the pool keyed by proxy replica) instead of `stateUpdate`; the `poolHello` ack carries `joined` (D-PRL-03, Q-12); pool proxies open no control stream, their tunnels carry requests only, and Stargate ends a tunnel it leaves with a connection close carrying `StreamStopCode::GoAway` (D-SG-21) |
//!
//! Deviation (SVC-04, decided with the separate relay, SDD 0.68): version 4 does not accept
//! versions 2 and 3. In those versions every pool proxy ran the relay role on its own control
//! stream, which a version 4 Stargate refuses on a serving tunnel, and there are no released L2
//! peers to stay compatible with (all L2 code is built together). So the oldest L2 version this
//! build accepts is [`MIN_SUPPORTED_PROTOCOL_VERSION`] (4), and a handshake offering 2 or 3 is
//! refused, by the acceptor ([`negotiate_protocol_version`]) and by the client (an ack selecting
//! 2 or 3). The legacy version 1 (released Pylon sidecars on the registration path, PSA-13)
//! stays accepted: [`negotiate_protocol_version`] still answers 1 to a legacy offer.
//!
//! # Incarnation (D-SG-08)
//!
//! A v2 client sets `incarnation` to `(process start time in Unix ms << 16) | 16 random bits`,
//! never 0 ([`protocol::new_incarnation_for_process_start`]). Incarnations are then ordered:
//! a restarted replica has a higher one (barring clock steps larger than the restart time), so
//! Stargate keeps state from the highest incarnation it has seen for a replica ID and drops
//! frames from lower ones. [`HandshakeRequest::validate`] rejects v2 handshakes without a replica
//! ID or with incarnation 0; the acceptor calls it and NACKs with its message.
//!
//! Rules for changing this module's wire contract (also at the top of the schema):
//!
//! 1. Never remove, rename, renumber or retype a field, enumerant or union member, and never
//!    change a default value.
//! 2. Add a field only with the next unused ordinal of its struct; its zero or null value must
//!    mean "sent by an older writer", and readers must keep their current behaviour on it.
//! 3. A new enumerant or union member, or a new field that readers must act on, alters what
//!    readers must do: ship it after every reader in the fleet decodes it, then bump
//!    [`PROTOCOL_VERSION`] and send it only to peers that negotiated the new version.
//! 4. Readers support the current and the two previous versions (SVC-04).
//! 5. Add a released fixture for every release that writes a new frame shape; never regenerate a
//!    released fixture from the candidate.
//!
//! # Deviations from the SDD
//!
//! - D-API-05 shows `withdraw @2 :Text` and `tokenRefresh @3 :Text`. They are structs here
//!   ([`control::Withdraw`], [`control::TokenRefresh`]) so they can gain fields under rule 2; a
//!   union member's type can never change later.
//! - The handshake read is capped at [`protocol::MAX_HANDSHAKE_BYTES`] instead of the 1 GB
//!   traversal limit the request-stream reader keeps (SEC-L2-08: the handshake is read before
//!   authentication).
//! - D-SG-17's "traversal limit set per message type" is implemented per stream type (64 KiB
//!   handshake, 256 KiB control frame, 1 GB request frame) plus per-list element limits on
//!   control frames, because a byte cap alone does not bound decoded memory in Cap'n Proto
//!   (lists of zero-sized structs cost no bytes). See [`control`].
//! - D-SG-08's "random 64-bit incarnation" is replaced by the ordered form above, because a
//!   random value would make a restarted replica lose to its old incarnation half the time.
//! - `ALPN_PROTOCOL` is removed (see above).

#[allow(dead_code, clippy::all, missing_docs)]
pub mod pool_link_capnp {
    //! Code generated by `capnpc` from `schema/pool_link.capnp`, checked in under
    //! `src/wire/generated/` so that building this crate needs no `capnp` binary. Regenerate it
    //! with `scripts/regen-capnp.sh`; `tests/capnp_generated.rs` fails when it is stale.
    include!("wire/generated/pool_link_capnp.rs");
}

use serde::{Deserialize, Serialize};

pub mod common;
pub mod control;
pub mod feed;
pub mod protocol;
pub mod stream;
pub mod tunnel_contract;
pub mod webtransport;
pub mod webtransport_http;

// Crate-visible so the tunnel client's compatibility test reads with the released v0.19.2 code.
#[cfg(test)]
pub(crate) mod released_contract_fixtures;
#[cfg(test)]
mod test_support;

pub use control::{
    ControlFrame, MAX_CONTROL_FRAME_BYTES, decode_control_frame, encode_control_frame,
    read_control_frame, write_control_frame,
};
pub use feed::{FEED_PROTOCOL_VERSION, FeedFrame, decode_feed_frame, encode_feed_frame};
pub use protocol::{
    HandshakeAck, HandshakeRequest, StreamStopCode, new_incarnation_for_process_start,
    read_handshake, read_handshake_ack, write_handshake, write_handshake_ack,
};
pub use stream::{RecvBodyFrame, RecvStream, SendStream};
pub use webtransport::{
    WebTransportBidiHeader, read_webtransport_bidi_header,
    write_precomputed_webtransport_bidi_header, write_webtransport_bidi_header,
};
pub use webtransport_http::{
    WebTransportHttpRequestHead, WebTransportHttpResponseHead, finish_webtransport_http_stream,
    read_webtransport_http_body_chunk, read_webtransport_http_request_head,
    read_webtransport_http_response_head, write_webtransport_http_body,
    write_webtransport_http_request_head_after_prefix, write_webtransport_http_response_head,
};

// D-API-04 (SRD SVC-04); D-DSC-06 (SRD DSC-13, SVC-04): the tunnel protocol version this build
// speaks.
/// Tunnel protocol version written by this build: 2 adds the handshake v2 fields and the control
/// stream (D-API-04, D-API-05); 3 adds the `drain` control frame (D-SG-23, D-API-05); 4 moves the
/// control stream to the separate pool relay (D-PRL-09): `poolState`, the `joined` ack, and
/// proxies without a control stream.
///
/// Bump only under the rules in the module docs. Readers accept the legacy version 1 and every
/// version from [`MIN_SUPPORTED_PROTOCOL_VERSION`] to this one.
pub const PROTOCOL_VERSION: u16 = 4;

// D-API-05 (SRD DSC-11), D-SG-23 (SRD MDL-07, DSC-11): the writer gate of the `drain` frame.
/// The first protocol version whose readers decode [`control::ControlFrame::Drain`]: Stargate
/// sends `drain` only on a tunnel whose negotiated version ([`negotiate_protocol_version`]) is at
/// least this (rule 3 of the module docs). Below it a reader would read the new union member as
/// an unknown discriminant and fail its control stream.
pub const DRAIN_PROTOCOL_VERSION: u16 = 3;

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-04), D-API-05 (SRD PRL-01, PRL-03): the separate relay's
// version.
/// The first protocol version of the separate pool relay (D-PRL-09): only relay replicas open a
/// control stream, they publish [`control::ControlFrame::PoolState`], and the `poolHello` ack
/// carries [`control::Ack::joined`]. A relay writes `poolState` only on a control stream whose
/// negotiated version is at least this.
pub const RELAY_PROTOCOL_VERSION: u16 = 4;

/// The released Stargate/Pylon tunnel protocol: request streams only, no control stream. A
/// handshake whose `protocolVersion` is 0 (absent) is also version 1.
pub const LEGACY_PROTOCOL_VERSION: u16 = 1;

// D-API-04 (SRD SVC-04), D-PRL-09 (SRD PRL-01): versions 2 and 3 (the embedded relay role) are
// no longer accepted.
/// Oldest L2 protocol version (2 or later) this build accepts: 4, the separate relay. Versions 2
/// and 3 ran the relay role in every pool proxy, which this version removed (see "Versions" in
/// the module docs); the legacy version 1 ([`LEGACY_PROTOCOL_VERSION`]) is accepted besides.
pub const MIN_SUPPORTED_PROTOCOL_VERSION: u16 = RELAY_PROTOCOL_VERSION;

// D-API-04 (SRD SVC-04): legacy detection shared by both ends of the handshake.
/// Whether a version read from a handshake or ack denotes a legacy v1 peer. 0 is what a v1
/// writer leaves in the field.
pub fn is_legacy_protocol_version(version: u16) -> bool {
    version <= LEGACY_PROTOCOL_VERSION
}

// D-API-04 (SRD SVC-04), D-PRL-09 (SRD PRL-01): which versions a handshake may select.
/// Whether this build speaks `version` (as offered or selected): the legacy version (0 or 1), or
/// [`MIN_SUPPORTED_PROTOCOL_VERSION`] to [`PROTOCOL_VERSION`]. Versions 2 and 3 are not.
pub fn is_supported_protocol_version(version: u16) -> bool {
    is_legacy_protocol_version(version)
        || (MIN_SUPPORTED_PROTOCOL_VERSION..=PROTOCOL_VERSION).contains(&version)
}

// D-API-04 (SRD SVC-04): version selection on the accepting side.
/// The version an accepting Stargate selects for a client that offered `offered`: 1 for a legacy
/// offer (0 or 1), else the lower of the offer and [`PROTOCOL_VERSION`]. The result is what the
/// ack carries; a control stream may exist only when it is at least
/// [`MIN_SUPPORTED_PROTOCOL_VERSION`], and Stargate sends `drain` only when it is at least
/// [`DRAIN_PROTOCOL_VERSION`]. `None` when the offer is 2 or 3 (the embedded relay role, no
/// longer accepted): the acceptor rejects the handshake.
pub fn negotiate_protocol_version(offered: u16) -> Option<u16> {
    if is_legacy_protocol_version(offered) {
        return Some(LEGACY_PROTOCOL_VERSION);
    }
    (offered >= MIN_SUPPORTED_PROTOCOL_VERSION).then(|| offered.min(PROTOCOL_VERSION))
}

/// ALPN used by the HTTP/3 and WebTransport tunnel transports.
pub const HTTP3_ALPN: &[u8] = b"h3";
/// WebTransport bidirectional stream type (draft-ietf-webtrans-http3), the first varint written
/// on every WebTransport bidi stream.
pub const WEBTRANSPORT_BIDI_STREAM_TYPE: u64 = 0x41;

const EXPLICIT_HTTP_URI_ERROR: &str = "URI must be an explicit http:// or https:// authority";

/// Parses an HTTP(S) dial URI without inventing a transport scheme.
///
/// gRPC control-plane endpoints are authorities, not HTTP resource paths. Keeping this
/// validation shared prevents a scheme-less remote Watch address from silently becoming
/// plaintext in one component while another component treats it as TLS.
pub fn parse_explicit_http_uri(value: &str) -> Result<String, String> {
    let value = value.trim();
    let uri = value
        .parse::<http::Uri>()
        .map_err(|_| EXPLICIT_HTTP_URI_ERROR.to_string())?;
    if !matches!(uri.scheme_str(), Some("http" | "https")) {
        return Err(EXPLICIT_HTTP_URI_ERROR.to_string());
    }
    let authority = uri
        .authority()
        .filter(|authority| !authority.host().is_empty())
        .ok_or_else(|| EXPLICIT_HTTP_URI_ERROR.to_string())?;
    if authority.as_str().contains('@') {
        return Err(EXPLICIT_HTTP_URI_ERROR.to_string());
    }
    let authority_value = authority.as_str();
    let has_explicit_port = if authority_value.starts_with('[') {
        authority_value
            .split_once(']')
            .is_some_and(|(_, suffix)| suffix.starts_with(':'))
    } else {
        authority_value.contains(':')
    };
    if has_explicit_port && authority.port_u16().filter(|port| *port > 0).is_none() {
        return Err(EXPLICIT_HTTP_URI_ERROR.to_string());
    }
    if uri
        .path_and_query()
        .is_some_and(|path_and_query| path_and_query.as_str() != "/")
    {
        return Err(EXPLICIT_HTTP_URI_ERROR.to_string());
    }
    Ok(value.to_string())
}

#[cfg(test)]
mod explicit_http_uri_tests {
    use super::parse_explicit_http_uri;

    #[test]
    fn accepts_only_explicit_http_authority_uris() {
        for valid in [
            "https://region-b.example.test:50071",
            "http://127.0.0.1:50071",
            "https://[::1]",
            "https://[::1]:50071/",
        ] {
            assert_eq!(parse_explicit_http_uri(valid).as_deref(), Ok(valid));
        }

        for invalid in [
            "region-b.example.test:50071",
            "ftp://region-b.example.test:50071",
            "https://",
            "https://user@region-b.example.test:50071",
            "https://region-b.example.test:50071/watch",
            "https://region-b.example.test:50071?region=b",
            "https://region-b.example.test:0",
            "https://[::1]:0",
            "https://region-b.example.test:",
            "https://region-b.example.test:65536",
        ] {
            assert!(
                parse_explicit_http_uri(invalid).is_err(),
                "unexpected valid URI: {invalid}"
            );
        }
    }
}

/// Which side establishes the long-lived tunnel connection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BackendConnectivity {
    /// Stargate connects to a QUIC listener advertised by pylon.
    #[default]
    Direct,
    /// Pylon connects to a reverse-tunnel listener advertised by Stargate.
    Reverse,
}

impl std::fmt::Display for BackendConnectivity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Direct => f.write_str("direct"),
            Self::Reverse => f.write_str("reverse"),
        }
    }
}

impl Serialize for BackendConnectivity {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for BackendConnectivity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

impl std::str::FromStr for BackendConnectivity {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "direct" => Ok(Self::Direct),
            "reverse" => Ok(Self::Reverse),
            other => Err(format!(
                "unsupported backend connectivity '{other}', expected 'direct' or 'reverse'"
            )),
        }
    }
}

/// Transport that carries tunnel request streams. L2 pool proxies use [`Self::RawQuic`] with the
/// Cap'n Proto framing of [`protocol`]; the others are kept for released Stargate deployments.
///
/// Serialized as its canonical name (`raw-quic`, `http3`, `webtransport`); parsing also accepts
/// the aliases `h3`, `web-transport` and `wt`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TunnelTransportProtocol {
    /// Cap'n Proto frames on raw QUIC bidirectional streams; no ALPN.
    #[default]
    RawQuic,
    /// HTTP/3 requests over the tunnel connection; ALPN `h3`.
    Http3,
    /// WebTransport session with the `SGWTHTP1` head codec of [`webtransport_http`]; ALPN `h3`.
    WebTransport,
}

impl std::fmt::Display for TunnelTransportProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RawQuic => f.write_str("raw-quic"),
            Self::Http3 => f.write_str("http3"),
            Self::WebTransport => f.write_str("webtransport"),
        }
    }
}

impl Serialize for TunnelTransportProtocol {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TunnelTransportProtocol {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

impl std::str::FromStr for TunnelTransportProtocol {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "raw-quic" => Ok(Self::RawQuic),
            "http3" | "h3" => Ok(Self::Http3),
            "webtransport" | "web-transport" | "wt" => Ok(Self::WebTransport),
            other => Err(format!(
                "unsupported tunnel protocol '{other}', expected 'raw-quic', 'http3', or 'webtransport'"
            )),
        }
    }
}

impl TunnelTransportProtocol {
    /// ALPN protocols to offer for this transport. Empty for raw QUIC: released Stargates and
    /// Pylons negotiate no ALPN there, so offering one would break interop with them.
    pub fn alpn_protocols(self) -> Vec<Vec<u8>> {
        match self {
            Self::RawQuic => Vec::new(),
            Self::Http3 | Self::WebTransport => vec![HTTP3_ALPN.to_vec()],
        }
    }
}

/// Every failure of the tunnel wire format. Kept variant-for-variant from `stargate-protocol` so
/// exhaustive matches in nvcf keep compiling; oversize frames are a [`Self::ProtocolViolation`]
/// or, when rejected by the Cap'n Proto reader limit, a [`Self::Capnp`] error.
#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    #[error("stream I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("capnp serialization failed: {0}")]
    Capnp(#[from] capnp::Error),
    #[error("invalid header: {0}")]
    InvalidHeader(String),
    #[error("protocol violation: {0}")]
    ProtocolViolation(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_and_connectivity_deserialize_from_owned_and_escaped_inputs() {
        for protocol in [
            TunnelTransportProtocol::RawQuic,
            TunnelTransportProtocol::Http3,
            TunnelTransportProtocol::WebTransport,
        ] {
            assert_eq!(
                serde_json::from_value::<TunnelTransportProtocol>(
                    serde_json::to_value(protocol).unwrap()
                )
                .unwrap(),
                protocol
            );
        }
        for mode in [BackendConnectivity::Direct, BackendConnectivity::Reverse] {
            let json = serde_json::to_string(&mode).unwrap();
            assert_eq!(
                serde_json::from_reader::<_, BackendConnectivity>(json.as_bytes()).unwrap(),
                mode
            );
        }
        assert_eq!(
            serde_json::from_str::<TunnelTransportProtocol>(r#""http\u0033""#).unwrap(),
            TunnelTransportProtocol::Http3
        );
        assert_eq!(
            serde_json::from_str::<BackendConnectivity>(r#""rev\u0065rse""#).unwrap(),
            BackendConnectivity::Reverse
        );
        for invalid in [serde_json::json!("unsupported"), serde_json::json!(3)] {
            assert!(serde_json::from_value::<TunnelTransportProtocol>(invalid.clone()).is_err());
            assert!(serde_json::from_value::<BackendConnectivity>(invalid).is_err());
        }
    }

    #[test]
    fn tunnel_protocol_accepts_webtransport_aliases() {
        for alias in ["webtransport", "web-transport", "wt"] {
            assert_eq!(
                alias.parse::<TunnelTransportProtocol>().unwrap(),
                TunnelTransportProtocol::WebTransport
            );
        }
        assert_eq!(
            TunnelTransportProtocol::WebTransport.to_string(),
            "webtransport"
        );
        assert_eq!(
            TunnelTransportProtocol::WebTransport.alpn_protocols(),
            vec![HTTP3_ALPN.to_vec()]
        );
    }

    #[test]
    fn tunnel_protocol_uses_raw_quic_as_the_only_direct_transport_name() {
        assert_eq!(
            "raw-quic".parse::<TunnelTransportProtocol>().unwrap(),
            TunnelTransportProtocol::RawQuic
        );
        assert_eq!(TunnelTransportProtocol::RawQuic.to_string(), "raw-quic");
        assert_eq!(
            TunnelTransportProtocol::RawQuic.alpn_protocols(),
            Vec::<Vec<u8>>::new()
        );
    }

    #[test]
    fn tunnel_protocol_serde_uses_canonical_display_strings() {
        for (protocol, canonical) in [
            (TunnelTransportProtocol::RawQuic, "\"raw-quic\""),
            (TunnelTransportProtocol::Http3, "\"http3\""),
            (TunnelTransportProtocol::WebTransport, "\"webtransport\""),
        ] {
            assert_eq!(serde_json::to_string(&protocol).unwrap(), canonical);
        }
        for (alias, protocol) in [
            ("\"h3\"", TunnelTransportProtocol::Http3),
            ("\"web-transport\"", TunnelTransportProtocol::WebTransport),
        ] {
            assert_eq!(
                serde_json::from_str::<TunnelTransportProtocol>(alias).unwrap(),
                protocol
            );
        }
    }

    #[test]
    fn backend_connectivity_uses_explicit_direct_and_reverse_values() {
        assert_eq!(BackendConnectivity::default(), BackendConnectivity::Direct);
        assert_eq!(
            "direct".parse::<BackendConnectivity>().unwrap(),
            BackendConnectivity::Direct
        );
        assert_eq!(
            "reverse".parse::<BackendConnectivity>().unwrap(),
            BackendConnectivity::Reverse
        );
        assert_eq!(BackendConnectivity::Direct.to_string(), "direct");
        assert_eq!(BackendConnectivity::Reverse.to_string(), "reverse");
        assert!("edge".parse::<BackendConnectivity>().is_err());
        assert!("cloud".parse::<BackendConnectivity>().is_err());
    }

    #[test]
    fn backend_connectivity_serde_uses_canonical_values() {
        assert_eq!(
            serde_json::to_string(&BackendConnectivity::Direct).unwrap(),
            "\"direct\""
        );
        assert_eq!(
            serde_json::from_str::<BackendConnectivity>("\"reverse\"").unwrap(),
            BackendConnectivity::Reverse
        );
    }
}
