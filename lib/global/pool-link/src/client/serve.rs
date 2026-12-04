// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serving an established tunnel: one task per request stream, dispatched to the
//! [`TunnelHandler`], graceful drain with refusals, and the control-stream seam (SDD 3.5,
//! D-PXY-01, D-PXY-02, D-PXY-06; SDD 3.8, D-API-04, D-API-05).
//!
//! Ported from nvcf `pylon-lib/src/quic_http_tunnel/core.rs` `serve_bidi_streams`, `raw_quic.rs`
//! `handle_stream` and the `ReverseQuicTunnelHandle` shutdown and drain of `reverse.rs`. Kept:
//! every accepted bidirectional stream gets its own task; a stream whose head cannot be decoded,
//! or whose handler fails, is dropped, which resets it with code 0 as released Pylon does; a
//! request stream stays open until its response is delivered, and after a successful response
//! the task waits up to the delivery timeout for Stargate's acknowledgement, because the stream
//! can hold the last reference to the connection; a drained connection lingers briefly so a relay
//! can pass on the last bytes. Changed:
//!
//! - Drain (shutdown, or the control hook) keeps accepting streams and answers each new one at
//!   once with a retryable `draining` refusal ([`draining_refusal`]), before any response byte, so
//!   Stargate retries it on another pool. Pylon stopped Stargate from routing to it by closing its
//!   gRPC registration first; an L2 pool proxy has no registration, and until the control stream
//!   reports draining (D-PXY-06) Stargate keeps sending. A stream left unread would fail when the
//!   connection closes, and today's Stargate does not retry such a failure once it sent the body
//!   (nvcf `http_proxy/retry.rs`, `AmbiguousDelivery`).
//! - The wait for in-flight requests is bounded by
//!   [`crate::client::TunnelClientConfig::drain_timeout`]; what is left is then cancelled. Pylon
//!   waited without a bound in the tunnel and bounded it in its caller.
//! - A connection that is lost, also during a drain, cancels its in-flight handlers at once:
//!   nothing they write can arrive (BKD-02, stop work on cancellation).
//! - Request heads are read with a size cap ([`MAX_REQUEST_HEAD_BYTES`]) and a time bound
//!   ([`crate::client::TunnelClientConfig::request_head_timeout`]); Pylon read them with the
//!   1 GB request-stream limit and no time bound.
//! - The control-stream seam ([`ControlStreamHook`]) is new.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use http::StatusCode;
use quinn::{Connection, Endpoint, VarInt};
use tokio::sync::oneshot;
use tokio::task::{JoinError, JoinHandle, JoinSet};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::client::{
    RequestBody, RequestHead, StreamError, TunnelClient, TunnelClientConfig, TunnelHandler,
    TunnelRequest, TunnelResponse, TunnelSession,
};
use crate::refusal::{Refusal, RetryReason};
use crate::wire::protocol::MAX_REQUEST_HEAD_BYTES;
use crate::wire::tunnel_contract::HEADER_MODEL;
use crate::wire::{RecvStream, SendStream, StreamStopCode};

// D-PXY-06 (SRD PXY-09, MDL-08): how long Stargate is asked to keep new requests away.
/// `x-stargate-retry-after-ms` of a draining refusal (1 s). Short, because the refusal is about
/// this replica, not the pool: other replicas of the pool keep serving.
pub const DRAINING_RETRY_AFTER_MS: u64 = 1_000;

// D-PXY-06 (SRD PXY-09, MDL-08), D-API-10 (SRD PXY-04): the refusal a draining replica answers
// new streams with; D-SG-04 (SRD ING-08, SEL-08): retryable because no response byte was sent.
/// The refusal a draining tunnel answers every new request stream with: 503,
/// `x-stargate-retryable: true`, reason `draining`, scope `transient`, retry-after
/// [`DRAINING_RETRY_AFTER_MS`]. Today's Stargate retries it on another pool
/// (`decide_upstream_response_retry`, `AlternateCluster`).
pub fn draining_refusal() -> Refusal {
    Refusal::new(StatusCode::SERVICE_UNAVAILABLE, RetryReason::Draining)
        .with_retry_after_ms(Some(DRAINING_RETRY_AFTER_MS))
}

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

/// What a drain did, reported by [`ConnectionEnd::Shutdown`] and [`ConnectionEnd::Drained`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrainReport {
    /// In-flight requests cancelled: still running at the drain deadline, or when the connection
    /// was lost during the drain.
    pub aborted_streams: usize,
    /// Streams Stargate opened during the drain, answered with [`draining_refusal`].
    pub refused_streams: usize,
    /// The connection was lost before in-flight requests finished; the drain ended at once.
    pub connection_lost: bool,
}

/// How [`TunnelConnection::serve`] ended.
#[derive(Debug)]
pub enum ConnectionEnd {
    /// The shutdown token was cancelled and the connection drained.
    Shutdown(DrainReport),
    /// The control-stream hook drained the connection (for example on `goAway`).
    Drained(DrainReport),
    /// The connection closed while serving: Stargate closed it, it idled out, or the network
    /// failed. In-flight requests were cancelled.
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
    /// On shutdown or drain the connection keeps accepting streams but answers every new one at
    /// once with [`draining_refusal`], before any response byte and without reading its body, so
    /// Stargate retries it on another pool (D-SG-04). In-flight requests run on until they finish
    /// or the drain timeout passes; then they are cancelled. Refusing continues for the close
    /// linger, which gives Stargate the chance to close first; then the client closes the
    /// connection with code 0. If the connection is lost during the drain, the drain ends at once
    /// and in-flight requests are cancelled. On connection loss while serving, in-flight requests
    /// are cancelled at once.
    pub async fn serve(self, shutdown: &CancellationToken) -> ConnectionEnd {
        let config = self.client.config.clone();
        let drain = shutdown.child_token();
        let control = self.start_control(&drain);

        let mut handlers = JoinSet::new();
        let lost = loop {
            tokio::select! {
                biased;
                () = drain.cancelled() => break None,
                accepted = self.connection.accept_bi() => match accepted {
                    Ok((send, recv)) => {
                        handlers.spawn(dispatch_stream(
                            self.client.handler.clone(),
                            send,
                            recv,
                            config.clone(),
                        ));
                    }
                    Err(error) => break Some(error),
                },
                Some(joined) = handlers.join_next(), if !handlers.is_empty() => log_join(joined),
            }
        };

        let end = match lost {
            Some(error) => {
                cancel_all(&mut handlers).await;
                debug!(stargate_id = ?self.session.stargate_id, %error, "tunnel connection closed");
                ConnectionEnd::Closed(error)
            }
            None => {
                let report = self.drain(&mut handlers, &config).await;
                if shutdown.is_cancelled() {
                    ConnectionEnd::Shutdown(report)
                } else {
                    ConnectionEnd::Drained(report)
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

    // D-PXY-06 (SRD PXY-09, MDL-08): drain without losing requests: refuse new streams, let
    // in-flight ones finish within the deadline.
    async fn drain(
        &self,
        handlers: &mut JoinSet<()>,
        config: &Arc<TunnelClientConfig>,
    ) -> DrainReport {
        let deadline = Instant::now() + config.drain_timeout;
        let mut refusals = JoinSet::new();
        let mut report = DrainReport::default();
        // Set once in-flight requests are done (or cancelled at the deadline): from then on only
        // the close linger remains.
        let mut linger_until: Option<Instant> = None;
        loop {
            if linger_until.is_none() && handlers.is_empty() {
                linger_until = Some(Instant::now() + config.close_linger);
            }
            let phase_end = linger_until.unwrap_or(deadline);
            tokio::select! {
                biased;
                _ = self.connection.closed() => {
                    if linger_until.is_none() {
                        reap(handlers);
                        report.aborted_streams += handlers.len();
                        report.connection_lost = true;
                        cancel_all(handlers).await;
                    }
                    cancel_all(&mut refusals).await;
                    return report;
                }
                () = tokio::time::sleep_until(phase_end) => {
                    if linger_until.is_some() {
                        break;
                    }
                    reap(handlers);
                    report.aborted_streams += handlers.len();
                    warn!(
                        aborted = handlers.len(),
                        "tunnel drain deadline reached; cancelling in-flight requests"
                    );
                    cancel_all(handlers).await;
                }
                // An error here means the connection is gone: the branch is disabled for this
                // turn, and the `closed` branch reports it.
                Ok((send, recv)) = self.connection.accept_bi() => {
                    report.refused_streams += 1;
                    refusals.spawn(refuse_stream(send, recv, config.clone()));
                }
                Some(joined) = handlers.join_next(), if !handlers.is_empty() => log_join(joined),
                Some(joined) = refusals.join_next(), if !refusals.is_empty() => log_join(joined),
            }
        }
        // Refusals already sent get the close linger once more to be acknowledged.
        let _ = tokio::time::timeout(config.close_linger, async {
            while let Some(joined) = refusals.join_next().await {
                log_join(joined);
            }
        })
        .await;
        cancel_all(&mut refusals).await;
        if report.refused_streams > 0 {
            debug!(
                refused = report.refused_streams,
                "tunnel drain refused new requests"
            );
        }
        report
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
        warn!("tunnel request task panicked");
    }
}

/// Collects tasks that already finished, so `len` counts only running ones.
fn reap(tasks: &mut JoinSet<()>) {
    while let Some(joined) = tasks.try_join_next() {
        log_join(joined);
    }
}

async fn cancel_all(tasks: &mut JoinSet<()>) {
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
}

// D-API-04 (SRD PXY-01, SVC-04), D-SG-17 (SRD SEC-L2-08): a request head bounded in size before
// it is allocated, and in time.
/// Reads and decodes a request head: at most [`MAX_REQUEST_HEAD_BYTES`], within
/// `config.request_head_timeout`.
async fn read_request_head(
    recv: &mut RecvStream,
    config: &TunnelClientConfig,
) -> Result<RequestHead, StreamError> {
    let head = tokio::time::timeout(
        config.request_head_timeout,
        recv.recv_header_with_limit(MAX_REQUEST_HEAD_BYTES),
    )
    .await
    .map_err(|_| StreamError::HeadTimeout(config.request_head_timeout))??;
    RequestHead::from_tunnel_headers(head)
}

/// Finishes `response` and waits, up to the delivery timeout, for Stargate to acknowledge it.
async fn finish_and_confirm(
    response: &mut TunnelResponse,
    stream_id: quinn::StreamId,
    request_id: &str,
    timeout: Duration,
) {
    if let Err(error) = response.finish() {
        debug!(%stream_id, request_id, %error, "finishing the tunnel response failed");
        return;
    }
    // The stream can hold the last reference to the connection; dropping it early can discard
    // response bytes Stargate has not acknowledged (Pylon `raw_quic.rs`).
    match tokio::time::timeout(timeout, response.delivered()).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            debug!(%stream_id, request_id, %error, "tunnel response delivery not confirmed");
        }
        Err(_) => warn!(%stream_id, request_id, "tunnel response delivery wait timed out"),
    }
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-02): decode the head, call the handler, finish and confirm
// delivery; the released raw QUIC framing on both halves.
async fn dispatch_stream<H: TunnelHandler>(
    handler: Arc<H>,
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    config: Arc<TunnelClientConfig>,
) {
    let stream_id = send.id();
    let mut recv = RecvStream::new(recv);
    let mut response = TunnelResponse::new(SendStream::new(send));
    let head = match read_request_head(&mut recv, &config).await {
        Ok(head) => head,
        Err(error) => {
            warn!(%stream_id, %error, "tunnel request stream has no valid head; resetting it");
            return;
        }
    };
    let request_id = head.request_id().unwrap_or_default().to_owned();
    // Holds the request stream, if the handler drops the body unread, until the response is
    // delivered (see `RequestBody`).
    let (keeper, _kept) = oneshot::channel();
    let request = TunnelRequest {
        head,
        body: RequestBody::new(recv, keeper),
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
    finish_and_confirm(
        &mut response,
        stream_id,
        &request_id,
        config.response_delivery_timeout,
    )
    .await;
}

// D-PXY-06 (SRD PXY-09, MDL-08), D-SG-04 (SRD ING-08, SEL-08): a stream opened during a drain gets
// a retryable refusal before any response byte; its body is never read.
async fn refuse_stream(
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    config: Arc<TunnelClientConfig>,
) {
    let stream_id = send.id();
    // Kept open, unread, until the refusal is delivered: today's Stargate reads the head only if
    // its body upload has not failed first.
    let mut recv = RecvStream::new(recv);
    let mut response = TunnelResponse::new(SendStream::new(send));
    let head = match read_request_head(&mut recv, &config).await {
        Ok(head) => head,
        Err(error) => {
            warn!(%stream_id, %error, "tunnel request stream has no valid head; resetting it");
            return;
        }
    };
    let request_id = head.request_id().map(str::to_owned);
    let model = head
        .headers
        .get(HEADER_MODEL)
        .and_then(|value| value.to_str().ok());
    let refusal = draining_refusal().response(request_id.as_deref(), model);
    let sent = async {
        response.send_head(refusal.status, refusal.headers).await?;
        response.send_body(refusal.body.into()).await
    };
    if let Err(error) = sent.await {
        debug!(%stream_id, %error, "sending the draining refusal failed");
        return;
    }
    finish_and_confirm(
        &mut response,
        stream_id,
        request_id.as_deref().unwrap_or_default(),
        config.response_delivery_timeout,
    )
    .await;
}
