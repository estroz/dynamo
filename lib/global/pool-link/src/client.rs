// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The L2 tunnel client: how a pool proxy connects out to a Stargate replica and serves the
//! requests Stargate sends over that connection.
//!
//! Pool proxies can only dial out (SRD PXY-01), so every request reaches a pool over a QUIC
//! connection the pool opened. This module is that client, shared by Pylon and the Dynamo frontend
//! so both stay wire-identical with Stargate.
//!
//! Implements:
//! - SDD 3.5, D-PXY-01 (SRD PXY-01, RES-07): dial a replica over raw QUIC with its name as SNI and
//!   ordered dial candidates ([`TunnelClient::connect`]), QUIC keep-alive and stream limits on the
//!   client ([`QuicTransportSettings`], [`build_quic_client_config`]), handshake v2, one task per
//!   request stream ([`TunnelConnection::serve`]), and reconnects with jittered backoff from 1 s
//!   to 30 s ([`ReplicaTunnel::run`]).
//! - SDD 3.5, D-PXY-02 (SRD PXY-02, PXY-03, BKD-01, BKD-02, BKD-03): the handler trait
//!   [`TunnelHandler`], called per request stream with the decoded [`RequestHead`], a streaming
//!   [`RequestBody`] and a [`TunnelResponse`]. The Pylon and Dynamo adapters are not here.
//! - SDD 3.8, D-API-04 (SRD PXY-01, SVC-04): the client side of handshake v2 (version, pool
//!   token, replica ID, incarnation; ack with Stargate ID, lease and heartbeat) using the `wire`
//!   codec, and the unchanged request-stream framing, with request heads capped at
//!   `wire::protocol::MAX_REQUEST_HEAD_BYTES` (1 MiB) before they are allocated.
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): the tunnel side of a replica drain. New streams get
//!   a retryable `draining` refusal before any response byte ([`draining_refusal`]) while
//!   in-flight requests finish within the drain timeout ([`TunnelConnection::serve`]).
//! - SDD 3.4, D-SG-17 (SRD SEC-L2-08): what one Stargate replica can make a pool proxy hold is
//!   bounded: request heads by the 1 MiB cap and a head timeout, unread request data by the QUIC
//!   receive windows ([`QuicTransportSettings::receive_window`], 64 MiB per tunnel), streams by
//!   the 16,384 limit.
//! - SDD 3.8, D-API-05 (SRD PRL-01, PRL-03): the hook that runs the control stream,
//!   [`ControlStreamHook`]; the pool relay (`crate::relay::Relay`, D-PRL-01..04, D-PRL-09)
//!   implements it. A pool proxy's client has none from protocol version 4: its tunnels carry
//!   requests only. The client tells the hook when to finish the stream ([`ControlContext::closing`]) and
//!   waits for it before it closes the connection.
//! - SDD 3.7, D-DSC-05 (SRD DSC-05, OBS-11): every served connection adds its Stargate ID to the
//!   client's [`ConnectedStargates`] for as long as it serves; the relay announces the set.
//! - SDD 4.7, D-SEC-02 (SRD SEC-L2-02, PSA-01): Stargate's certificate is verified against the
//!   configured trust anchors and the replica's name ([`TlsTrust`]).
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): the pool token is read from its provider
//!   (`crate::auth`) for every handshake, and the session records the presented token's expiry
//!   ([`TunnelSession::token_expires_at`]) for the relay's `tokenRefresh`.
//! - SDD 3.3, D-SG-21 (SRD RES-08, DSC-03, SVC-03): a pool proxy, which has no control stream
//!   from protocol version 4, learns that a Stargate replica leaves from the connection close
//!   with the GoAway code ([`is_go_away_close`]); a replica tunnel built to stop after go-away
//!   then stops instead of redialing.
//! - SDD 4.7, D-SEC-10 (SRD SEC-L2-06, OBS-06): neither the token nor any body is logged; logs
//!   carry stream IDs, request IDs, addresses and error messages only.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): inert unless used. Constructing a [`TunnelClient`],
//!   a [`TunnelClientConfig`] or a [`ReplicaTunnel`] opens nothing and starts nothing; only
//!   [`TunnelClient::connect`] and [`ReplicaTunnel::run`] resolve, bind, dial or spawn. The module
//!   does not use the `dynamo` feature, so Pylon links it without Dynamo code (PXY-12).
//! - SDD 2.1, D-DEP-07 (SRD PXY-01, PSA-02, SVC-04, PXY-12) and D-DEP-01 (SRD PRC-03, SVC-07):
//!   the `client` row of the pool-link module table; it is here because both pool proxies must
//!   run exactly this code.
//!
//! # Use
//!
//! ```no_run
//! # async fn example(handler: impl dynamo_pool_link::client::TunnelHandler) -> Result<(), Box<dyn std::error::Error>> {
//! use dynamo_pool_link::auth::TokenProvider;
//! use dynamo_pool_link::client::{ReplicaTarget, TlsTrust, TunnelClient, TunnelClientConfig};
//! use tokio_util::sync::CancellationToken;
//!
//! let mut config = TunnelClientConfig::new("pod-uid", TlsTrust::from_pem(b"...")?);
//! config.token = Some(TokenProvider::File("/var/run/secrets/stargate/token".into()));
//! let client = TunnelClient::new(config, handler)?;
//! let (replica, status) = client.replica(ReplicaTarget::new(
//!     "stargate.us-east.l2.example:4433",
//!     "stargate-0.us-east.l2.example",
//! ))?;
//! let shutdown = CancellationToken::new();
//! let task = tokio::spawn(replica.run(shutdown.clone()));
//! // ... watch `status` for readiness; on SIGTERM:
//! shutdown.cancel();
//! task.await?;
//! # drop(status);
//! # Ok(())
//! # }
//! ```
//!
//! # Source in nvcf and what changed
//!
//! Extracted from Pylon's reverse-tunnel client, nvcf `src/libraries/rust/stargate/crates/`:
//! `pylon-lib/src/quic_http_tunnel/{reverse,raw_quic,core,endpoint}.rs`,
//! `pylon-lib/src/registration/reverse_tunnel.rs` (reconnect loop) and the client half of
//! `stargate-tls`. Each submodule's docs list what it kept and changed. In short:
//!
//! - Raw QUIC only: the HTTP/3 and WebTransport transports are not ported (L2 uses raw QUIC).
//! - Handshake v2 instead of v1; v1 acks from released Stargates still work (below).
//! - The client sets QUIC keep-alive (5 s) and idle timeout (15 s), Stargate's values, besides
//!   the 16,384 stream limit Pylon set.
//! - Pylon's `TunnelServerApp` coupling becomes the [`TunnelHandler`] trait, so Pylon's request
//!   forwarding stays in Pylon.
//! - Reconnect delays are jittered (RES-07), and shutdown bounds the in-flight wait.
//! - A drain refuses new streams with a retryable response instead of relying on a registration
//!   close, which an L2 pool proxy does not have.
//! - Request heads are capped (1 MiB) and time-bounded, and the QUIC receive windows are bounded
//!   (quinn's connection window is unbounded by default).
//!
//! # Compatibility kept
//!
//! - Request streams use the released framing unchanged (`wire::stream`): pseudo headers
//!   `x-method` and `x-path` on requests, `x-status` on responses, body frames, end of stream;
//!   a failed stream is reset with code 0, as released Pylon does. A request upload the client
//!   will not read (a refusal, or a body the handler dropped) is read and dropped until Stargate
//!   ends it, never stopped early: today's Stargate reads a response head only if its body upload
//!   has not failed first.
//! - The draining refusal uses the released refusal headers (`x-stargate-retryable: true` and a
//!   reason, 503). Stargate retries it on a sibling replica of the same pool first, and on
//!   another pool only when the pool has no untried replica left (see
//!   `crate::refusal::RETRY_REASON_DRAINING`).
//! - Raw QUIC offers no ALPN, as released Stargates require.
//! - Handshake v2 against a released (v1) Stargate: the v2 fields use new ordinals, so a v1
//!   reader (the generated code of the released `quic.capnp`) reads `inferenceServerId` and
//!   `authToken` as before and skips the rest; `inferenceServerId` carries the replica ID. A v1
//!   ack has no version and reads as a legacy session (protocol 1): request streams only, no
//!   control stream. The test `client::tests::released_v1_acceptor_accepts_v2_handshake`
//!   runs this against the released v0.19.2 reader and writer.
//!
//! # Deviations and design notes
//!
//! - D-PXY-01 says the client "opens the control stream" after the handshake. The client runs
//!   whatever [`ControlStreamHook`] it is given (the relay opens the stream); a tunnel without a
//!   hook (every pool proxy's, from protocol version 4) carries request streams only.
//! - Design note (D-SG-21, D-PRL-09): tunnel shutdown without a proxy control stream. Stargate
//!   stops opening streams on a tunnel it leaves, finishes the in-flight ones, then closes the
//!   connection with application code `StreamStopCode::GoAway` (D-SG-21 already names that close).
//!   The proxy reads the code ([`is_go_away_close`]) as the go-away signal. QUIC has no GOAWAY
//!   frame of its own; an extra stream or a datagram to say it earlier would add wire for
//!   nothing the proxy acts on: Stargate sends no new requests on the tunnel meanwhile, and the
//!   proxy holds tunnels to every other listed replica already.
//! - Design note (RES-07, D-PXY-01): "backoff with jitter from 1 s to 30 s" does not fix the
//!   jitter. Each delay is uniform over the upper half of a doubling window, clamped to
//!   `[1 s, 30 s]` (see [`ReplicaTunnel::run`]), so no delay is below 1 s and synchronized
//!   proxies spread over a factor of two.
//! - Design note (D-SEC-02): trust anchors are fixed for the client's life. Rotating the L2 CA
//!   bundle without a restart (PSA-06 "rotating ... Stargate certificates shall fail no request"
//!   holds for leaf rotation, not CA rotation) needs a reloadable trust store; not built.
//! - Design note (D-SEC-02): [`TlsTrust::InsecureSkipVerify`] is kept for Pylon's
//!   `--quic-insecure`; D-SEC-02 requires production configuration checks to reject it.
//! - Design note (D-API-04, PSA-13): a released Stargate decodes the v2 handshake, but it also
//!   requires a gRPC registration whose `inferenceServerId` equals the handshake's (it NACKs
//!   `unauthorized inference_server_id` otherwise). A v2 client therefore reaches a v1 Stargate
//!   only where the legacy registration path names the replica ID; that is a deployment matter of
//!   the migration window, not of the wire format.
//! - Design note (D-PXY-06, D-SG-04): until the control stream reports draining, nothing tells
//!   Stargate that a replica drains, so it keeps opening streams on the tunnel. Each gets the
//!   `draining` refusal and is retried elsewhere at the cost of one round trip (on a sibling
//!   replica of the same pool first, so one serving pool with another replica still serves it).
//!   A stream that failed instead (a reset, or a connection closed under it) would not be
//!   retried by today's Stargate once it sent the body: it treats the failure as an ambiguous
//!   delivery (nvcf `http_proxy/retry.rs`), although a pool-side reset before the head means the
//!   engine never saw the request. The SDD's D-SG-04 should say Stargate changes that
//!   classification; until then pool proxies must refuse with a response, never with a reset.
//! - Design note (D-SEC-03, PSA-06): a connection presents its pool token in the handshake and
//!   renews it in band only through the relay's `tokenRefresh`. A pool proxy has no control
//!   stream from protocol version 4 (nor against a v1 Stargate): Stargate's close of a connection whose token expired (when idle, or
//!   after its grace of up to 5 min) cuts streams that outlive the grace; the replica tunnel then
//!   reconnects with the current token. Make-before-break reconnection is not used: today's
//!   Stargate NACKs a second tunnel for the same replica as `duplicate connection`.
//! - Design note (D-API-04, D-SG-17): the 1 MiB head cap applies to request heads the client
//!   reads. The same cap would suit response heads that Stargate reads
//!   (`wire::RecvStream::recv_header_with_limit`); Stargate still reads them with the released
//!   1 GB limit.

mod config;
mod connect;
mod error;
mod handler;
mod registry;
mod replica;
mod serve;

#[cfg(test)]
pub(crate) mod tests;

pub use config::{
    BackoffConfig, DEFAULT_CLOSE_LINGER, DEFAULT_CONNECT_TIMEOUT, DEFAULT_DRAIN_TIMEOUT,
    DEFAULT_KEEP_ALIVE_INTERVAL, DEFAULT_MAX_IDLE_TIMEOUT, DEFAULT_RECEIVE_WINDOW,
    DEFAULT_REQUEST_HEAD_TIMEOUT, DEFAULT_RESPONSE_DELIVERY_TIMEOUT, DEFAULT_STREAM_RECEIVE_WINDOW,
    FALLBACK_SERVER_NAME, MAX_CONCURRENT_HEAD_READS, MAX_CONCURRENT_TUNNEL_STREAMS,
    QuicTransportSettings, ReplicaTarget, TlsTrust, TunnelClientConfig, build_quic_client_config,
};
pub(crate) use config::{
    build_quic_client_config_with_alpn, crypto_provider as config_crypto_provider,
};
pub(crate) use connect::dial;
pub use connect::{TunnelClient, TunnelSession, ordered_dial_candidates};
pub use error::{StreamError, TunnelError};
pub use handler::{
    HEADER_METHOD, HEADER_PATH, HEADER_STATUS, HandlerError, RequestBody, RequestHead,
    TunnelHandler, TunnelRequest, TunnelResponse,
};
pub use registry::{ConnectedGuard, ConnectedStargates, ConnectedStargatesWatch};
pub(crate) use replica::Backoff;
pub use replica::{ReplicaEnd, ReplicaStatus, ReplicaTunnel};
pub(crate) use replica::{jittered_delay, random_unit};
pub use serve::{
    ConnectionEnd, ControlContext, ControlStreamHook, DRAINING_RETRY_AFTER_MS, DrainReport,
    MAX_DISCARD_BYTES, MAX_DISCARD_DURATION, TunnelConnection, draining_refusal, is_go_away_close,
};
