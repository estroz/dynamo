// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serving an established tunnel: one task per request stream, dispatched to the
//! [`TunnelHandler`], graceful drain on shutdown, and the control-stream seam (SDD 3.5, D-PXY-01,
//! D-PXY-02; SDD 3.8, D-API-05).
//!
//! Ported from nvcf `pylon-lib/src/quic_http_tunnel/core.rs` `serve_bidi_streams`, `raw_quic.rs`
//! `handle_stream` and the `ReverseQuicTunnelHandle` shutdown and drain of `reverse.rs`. Kept:
//! every accepted bidirectional stream gets its own task; a stream whose head cannot be decoded,
//! or whose handler fails, is dropped, which resets it with code 0 as released Pylon does; after a
//! successful response the task waits up to the delivery timeout for Stargate's acknowledgement,
//! because the stream can hold the last reference to the connection; a drained connection lingers
//! briefly so a relay can pass on the last bytes. Changed:
//!
//! - Shutdown stops accepting at once and bounds the wait for in-flight requests by
//!   [`crate::client::TunnelClientConfig::drain_timeout`], then cancels what is left; Pylon waited
//!   without a bound in the tunnel and bounded it in its caller.
//! - A connection that is lost cancels its in-flight handlers at once instead of letting them run
//!   on: nothing they write can arrive (BKD-02, stop work on cancellation).
//! - The control-stream seam ([`ControlStreamHook`]) is new.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use quinn::{Connection, Endpoint, VarInt};
use tokio::task::{JoinError, JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::client::{
    RequestBody, RequestHead, StreamError, TunnelClient, TunnelHandler, TunnelRequest,
    TunnelResponse, TunnelSession,
};
use crate::wire::{RecvStream, SendStream, StreamStopCode};

// D-API-05 (SRD PRL-01, PRL-03, DSC-07): the seam where the control slice (D-PRL-01..03) plugs in.
/// Runs the control stream of one tunnel connection.
///
/// This is a seam only: this slice implements no control-stream behaviour, and without a hook a
/// tunnel carries request streams only, as a v1 tunnel does. The relay role (`control`,
/// D-PRL-01..03) implements it: open the control stream with `open_bi` on
/// [`ControlContext::connection`] (it is the first stream this client opens after the
/// handshake), send `poolHello`, publish `stateUpdate`s at the session's heartbeat, send
/// `tokenRefresh` before the token expires (D-SEC-03), and cancel [`ControlContext::drain`] on
/// `goAway` (D-SG-21).
///
/// [`TunnelConnection::serve`] calls [`Self::run`] once, after the handshake and before it
/// accepts the first request stream, only when the session negotiated protocol version 2 or
/// later ([`TunnelSession::control_stream_negotiated`]). The future runs in its own task beside
/// the request streams and is cancelled when the connection's serving ends.
pub trait ControlStreamHook: Send + Sync + 'static {
    /// Runs the control stream for one connection until the connection ends.
    fn run(&self, control: ControlContext) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>>;
}

/// What a [`ControlStreamHook`] gets for one connection.
#[derive(Debug, Clone)]
pub struct ControlContext {
    /// The handshake's outcome: Stargate ID, negotiated version, lease and heartbeat.
    pub session: TunnelSession,
    /// The tunnel connection, to open the control stream on.
    pub connection: Connection,
    /// Cancel to drain this connection: it stops accepting request streams, finishes in-flight
    /// ones (bounded by the drain timeout) and closes; a [`crate::client::ReplicaTunnel`] then
    /// reconnects. Cancelled too when the client shuts down.
    pub drain: CancellationToken,
}

/// How [`TunnelConnection::serve`] ended.
#[derive(Debug)]
pub enum ConnectionEnd {
    /// The shutdown token was cancelled. In-flight requests finished, except `aborted_streams`
    /// that were still running at the drain deadline and were cancelled.
    Shutdown { aborted_streams: usize },
    /// The control-stream hook drained the connection (for example on `goAway`); in-flight
    /// requests were handled as for [`Self::Shutdown`].
    Drained { aborted_streams: usize },
    /// The connection closed: Stargate closed it, it idled out, or the network failed. In-flight
    /// requests were cancelled.
    Closed(quinn::ConnectionError),
}

// D-PXY-01 (SRD PXY-01): an established tunnel, ready to accept request streams.
/// A connection to one Stargate replica whose handshake was accepted. Serves nothing until
/// [`Self::serve`]; dropping it closes the connection.
pub struct TunnelConnection<H> {
    client: TunnelClient<H>,
    session: TunnelSession,
    connection: Connection,
    endpoint: Endpoint,
}

impl<H> std::fmt::Debug for TunnelConnection<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TunnelConnection")
            .field("session", &self.session)
            .field("stable_id", &self.connection.stable_id())
            .finish_non_exhaustive()
    }
}

impl<H: TunnelHandler> TunnelConnection<H> {
    pub(crate) fn new(
        client: TunnelClient<H>,
        session: TunnelSession,
        connection: Connection,
        endpoint: Endpoint,
    ) -> Self {
        Self {
            client,
            session,
            connection,
            endpoint,
        }
    }

    /// What the handshake established.
    pub fn session(&self) -> &TunnelSession {
        &self.session
    }

    // D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD PXY-02, PXY-03): one task per request stream until
    // shutdown, drain or connection loss.
    /// Accepts request streams and dispatches each to the handler in its own task, until
    /// `shutdown` is cancelled, the control hook drains the connection, or the connection closes.
    ///
    /// On shutdown or drain: stops accepting at once (streams Stargate opens afterwards are never
    /// read and fail when the connection closes, before any response byte, so Stargate may retry
    /// them elsewhere, D-SG-04), waits for in-flight requests up to the drain timeout and cancels the rest,
    /// waits up to the close linger for Stargate to close the connection, then closes it with
    /// code 0. On connection loss, cancels in-flight requests at once.
    pub async fn serve(self, shutdown: &CancellationToken) -> ConnectionEnd {
        let config = self.client.config.clone();
        let drain = shutdown.child_token();
        let control = self.start_control(&drain);

        let mut streams = JoinSet::new();
        let closed = loop {
            tokio::select! {
                biased;
                () = drain.cancelled() => break None,
                accepted = self.connection.accept_bi() => match accepted {
                    Ok((send, recv)) => {
                        streams.spawn(dispatch_stream(
                            self.client.handler.clone(),
                            send,
                            recv,
                            config.response_delivery_timeout,
                        ));
                    }
                    Err(error) => break Some(error),
                },
                Some(joined) = streams.join_next(), if !streams.is_empty() => log_join(joined),
            }
        };

        let end = match closed {
            Some(error) => {
                cancel_all(&mut streams).await;
                debug!(stargate_id = ?self.session.stargate_id, %error, "tunnel connection closed");
                ConnectionEnd::Closed(error)
            }
            None => {
                let aborted_streams = drain_streams(&mut streams, config.drain_timeout).await;
                // A relay in front of Stargate acknowledges bytes before passing them on.
                let _ = tokio::time::timeout(config.close_linger, self.connection.closed()).await;
                if shutdown.is_cancelled() {
                    ConnectionEnd::Shutdown { aborted_streams }
                } else {
                    ConnectionEnd::Drained { aborted_streams }
                }
            }
        };
        if let Some(control) = control {
            control.abort();
        }
        self.connection.close(
            VarInt::from(StreamStopCode::Ok),
            b"pool proxy closed the tunnel",
        );
        let _ = tokio::time::timeout(config.close_linger, self.endpoint.wait_idle()).await;
        end
    }

    // D-API-05 (SRD PRL-01, PRL-03): the control stream exists only on v2 sessions.
    fn start_control(&self, drain: &CancellationToken) -> Option<JoinHandle<()>> {
        let hook = self.client.control.as_ref()?;
        if !self.session.control_stream_negotiated() {
            return None;
        }
        Some(tokio::spawn(hook.run(ControlContext {
            session: self.session.clone(),
            connection: self.connection.clone(),
            drain: drain.clone(),
        })))
    }
}

fn log_join(joined: Result<(), JoinError>) {
    if let Err(error) = joined
        && error.is_panic()
    {
        warn!("tunnel request handler panicked");
    }
}

async fn cancel_all(streams: &mut JoinSet<()>) {
    streams.abort_all();
    while streams.join_next().await.is_some() {}
}

/// Waits for every stream task up to `timeout`, then cancels the rest. Returns how many were
/// cancelled.
async fn drain_streams(streams: &mut JoinSet<()>, timeout: Duration) -> usize {
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            joined = streams.join_next() => match joined {
                Some(joined) => log_join(joined),
                None => return 0,
            },
            () = &mut deadline => {
                let aborted = streams.len();
                warn!(aborted, "tunnel drain deadline reached; cancelling in-flight requests");
                cancel_all(streams).await;
                return aborted;
            }
        }
    }
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-02): decode the head, call the handler, finish and confirm
// delivery; the released raw QUIC framing on both halves.
async fn dispatch_stream<H: TunnelHandler>(
    handler: Arc<H>,
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    delivery_timeout: Duration,
) {
    let stream_id = send.id();
    let mut recv = RecvStream::new(recv);
    let mut response = TunnelResponse::new(SendStream::new(send));
    let head = match recv
        .recv_header()
        .await
        .map_err(StreamError::from)
        .and_then(RequestHead::from_tunnel_headers)
    {
        Ok(head) => head,
        Err(error) => {
            warn!(%stream_id, %error, "tunnel request stream has no valid head; resetting it");
            return;
        }
    };
    let request_id = head.request_id().unwrap_or_default().to_owned();
    let request = TunnelRequest {
        head,
        body: RequestBody::new(recv),
    };
    match handler.handle(request, &mut response).await {
        Ok(()) if response.is_head_sent() => {}
        Ok(()) => {
            warn!(%stream_id, request_id, "tunnel handler sent no response head; resetting the stream");
            return;
        }
        Err(error) => {
            warn!(%stream_id, request_id, %error, "tunnel handler failed; resetting the stream");
            return;
        }
    }
    if let Err(error) = response.finish() {
        debug!(%stream_id, request_id, %error, "finishing the tunnel response failed");
        return;
    }
    // The stream can hold the last reference to the connection; dropping it early can discard
    // response bytes Stargate has not acknowledged (Pylon `raw_quic.rs`).
    match tokio::time::timeout(delivery_timeout, response.delivered()).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            debug!(%stream_id, request_id, %error, "tunnel response delivery not confirmed");
        }
        Err(_) => warn!(%stream_id, request_id, "tunnel response delivery wait timed out"),
    }
}
