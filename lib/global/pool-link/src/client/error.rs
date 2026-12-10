// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Errors of the tunnel client (SDD 3.5, D-PXY-01).
//!
//! Ported from nvcf `pylon-lib/src/quic_http_tunnel/endpoint.rs` `TunnelError`, without the
//! WebTransport variant (raw QUIC is the only L2 transport) and with typed sources instead of
//! `anyhow`. [`StreamError`] is new: it is what a [`crate::client::TunnelHandler`] sees when it
//! reads a request or writes a response.
//!
//! No variant carries the pool token (D-SEC-10): token failures carry the token file path only.

use std::time::Duration;

use crate::auth::TokenError;
use crate::wire::ProtocolError;

/// Why a tunnel connection could not be set up, or a configuration was refused.
#[derive(Debug, thiserror::Error)]
pub enum TunnelError {
    /// The configuration breaks a rule documented on its field.
    #[error("invalid tunnel client configuration: {0}")]
    Config(String),
    /// The trust anchors or the TLS or QUIC client configuration could not be built.
    #[error("TLS configuration failed: {0}")]
    Tls(String),
    /// DNS resolution of the dial address failed.
    #[error("resolving {addr} failed: {source}")]
    Resolve {
        addr: String,
        #[source]
        source: std::io::Error,
    },
    /// DNS resolution returned no address.
    #[error("{addr} resolved to no address")]
    NoResolvedAddress { addr: String },
    /// Every dial candidate failed; `failures` lists each candidate with its error, in order.
    #[error("connecting to {addr} failed for every resolved address: {failures}")]
    Connect { addr: String, failures: String },
    /// Resolution, dial and handshake together took longer than the connect timeout.
    #[error("connecting to {addr} timed out after {} ms", timeout.as_millis())]
    ConnectTimeout { addr: String, timeout: Duration },
    /// The pool token could not be read; the error names the file, never the token.
    #[error("reading the pool token failed: {0}")]
    Token(#[from] TokenError),
    /// Writing the handshake or reading the ack failed at the framing level.
    #[error("tunnel handshake failed while {context}: {source}")]
    Handshake {
        context: &'static str,
        #[source]
        source: ProtocolError,
    },
    /// The QUIC connection failed during the handshake.
    #[error("tunnel connection failed while {context}: {source}")]
    Connection {
        context: &'static str,
        #[source]
        source: quinn::ConnectionError,
    },
    /// Stargate answered the handshake with a NACK; `reason` is its message, for example
    /// `authentication failed`.
    #[error("Stargate rejected the tunnel handshake: {reason}")]
    Rejected { reason: String },
    /// Stargate's ack selected a protocol version this client did not offer, or one it does not
    /// speak (2 and 3, the embedded relay role, `crate::wire::is_supported_protocol_version`).
    #[error(
        "Stargate selected tunnel protocol version {selected}, which this client (offering {offered}) does not speak"
    )]
    UnsupportedVersion { selected: u16, offered: u16 },
}

/// Why reading a request or writing a response on one request stream failed.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// Framing, ordering or stream I/O failure, including a peer that reset or stopped the stream
    /// and a lost connection.
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    /// The request head lacks the named pseudo header (`x-method` or `x-path`) or its value is not
    /// valid.
    #[error("request head has a missing or invalid `{0}` pseudo header")]
    InvalidHead(&'static str),
    /// The request head did not arrive within
    /// [`crate::client::TunnelClientConfig::request_head_timeout`].
    #[error("request head did not arrive within {} ms", .0.as_millis())]
    HeadTimeout(Duration),
    /// [`crate::client::RequestBody::collect`] stopped at its limit.
    #[error("request body exceeds {limit} bytes")]
    BodyTooLarge { limit: usize },
}
