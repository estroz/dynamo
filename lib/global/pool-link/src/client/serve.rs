// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serving an established tunnel: one task per request stream, dispatched to the
//! [`TunnelHandler`], graceful drain with refusals, and the control-stream hook (SDD 3.5,
//! D-PXY-01, D-PXY-02, D-PXY-06; SDD 3.8, D-API-04, D-API-05).
//!
//! Ported from nvcf `pylon-lib/src/quic_http_tunnel/core.rs` `serve_bidi_streams`, `raw_quic.rs`
//! `handle_stream` and the `ReverseQuicTunnelHandle` shutdown and drain of `reverse.rs`. Kept:
//! every accepted bidirectional stream gets its own task; a stream whose head cannot be decoded,
//! or whose handler fails, is reset with code 0 as released Pylon does; after a successful
//! response the task waits up to the delivery timeout for Stargate's acknowledgement, because the
//! stream can hold the last reference to the connection; a drained connection lingers briefly so
//! a relay can pass on the last bytes. Changed:
//!
//! - Drain (shutdown, or the control hook) keeps accepting streams and answers each new one at once
//!   with a retryable `draining` refusal ([`draining_refusal`]), before any response byte, so
//!   Stargate retries it on a sibling replica of the same pool, or on another pool when none is
//!   left. Pylon stopped Stargate from routing to it by closing its gRPC registration first; an L2
//!   pool proxy has no registration, and until the control stream reports draining (D-PXY-06)
//!   Stargate keeps sending. A stream left unread would fail when the connection closes, and
//!   today's Stargate does not retry such a failure once it sent the body (nvcf
//!   `http_proxy/retry.rs`, `AmbiguousDelivery`). The refused body is read and dropped until
//!   Stargate ends its upload, and the connection closes only after the refusals are done.
//! - A request body the handler drops unread is discarded the same way, at once, so it holds no
//!   flow-control credit; the stream is never stopped early (Pylon kept it unread until the
//!   response ended).
//! - The wait for in-flight requests is bounded by
//!   [`crate::client::TunnelClientConfig::drain_timeout`]; what is left is then cancelled. Pylon
//!   waited without a bound in the tunnel and bounded it in its caller.
//! - A connection that is lost, also during a drain, cancels its in-flight handlers at once:
//!   nothing they write can arrive (BKD-02, stop work on cancellation).
//! - Request heads are read with a size cap ([`MAX_REQUEST_HEAD_BYTES`]), a time bound
//!   ([`crate::client::TunnelClientConfig::request_head_timeout`]) and at most
//!   [`MAX_CONCURRENT_HEAD_READS`] at once per connection; Pylon read them with the 1 GB
//!   request-stream limit and no other bound.
//! - The control-stream hook ([`ControlStreamHook`]) is new, and so is the registry of connected
//!   Stargate replicas it reads (`crate::client::ConnectedStargates`).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use http::StatusCode;
use quinn::{Connection, Endpoint, VarInt};
use tokio::sync::{Semaphore, oneshot};
use tokio::task::{JoinError, JoinHandle, JoinSet};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::client::{
    MAX_CONCURRENT_HEAD_READS, RequestBody, RequestHead, StreamError, TunnelClient,
    TunnelClientConfig, TunnelHandler, TunnelRequest, TunnelResponse, TunnelSession,
};
use crate::refusal::{Refusal, RetryReason};
use crate::wire::protocol::MAX_REQUEST_HEAD_BYTES;
use crate::wire::stream::DiscardEnd;
use crate::wire::tunnel_contract::HEADER_MODEL;
use crate::wire::{RecvStream, SendStream, StreamStopCode};

// D-SG-04 (SRD ING-08, SEL-08): bounds on letting Stargate end an upload the pool will not read.
/// Most bytes of one request body the client reads and drops after a refusal, or after the
/// handler dropped the body unread, before it stops the stream: 65 MiB, Stargate's 64 MiB replay
/// buffer plus 1 MiB for the framing around it (each body frame adds a few dozen bytes).
pub const MAX_DISCARD_BYTES: u64 = 65 * 1024 * 1024;
/// Longest time the client reads and drops one request body before it stops the stream (30 s).
pub const MAX_DISCARD_DURATION: Duration = Duration::from_secs(30);

// D-PXY-06 (SRD PXY-09, MDL-09): how long Stargate is asked to keep new requests away.
/// `x-stargate-retry-after-ms` of a draining refusal (1 s). Short, because the refusal is about
/// this replica, not the pool: other replicas of the pool keep serving.
pub const DRAINING_RETRY_AFTER_MS: u64 = 1_000;

// D-PXY-06 (SRD PXY-09, MDL-09), D-API-10 (SRD PXY-04): the refusal a draining replica answers
// new streams with; D-SG-04 (SRD ING-08, SEL-08): retryable because no response byte was sent.
/// The refusal a draining tunnel answers every new request stream with: 503,
/// `x-stargate-retryable: true`, reason `draining`, scope `transient`, retry-after
/// [`DRAINING_RETRY_AFTER_MS`].
///
/// Stargate retries it on a sibling replica of the same pool first
/// (`decide_upstream_response_retry`, `AlternateBackend`), and on another pool only when the pool
/// has no untried replica left (see [`crate::refusal::RETRY_REASON_DRAINING`]).
pub fn draining_refusal() -> Refusal {
    Refusal::new(StatusCode::SERVICE_UNAVAILABLE, RetryReason::Draining)
        .with_retry_after_ms(Some(DRAINING_RETRY_AFTER_MS))
}

// D-API-05 (SRD PRL-01, PRL-03, DSC-07): where the relay (D-PRL-01..04, D-PRL-09) plugs in.
/// Runs the control stream of one tunnel connection.
///
/// Without a hook a tunnel carries request streams only, as a v1 tunnel does, and as every pool
/// proxy's tunnel does from protocol version 4. The pool relay (`crate::relay::Relay`)
/// implements it: it opens the control stream with `open_bi` on
/// [`ControlContext::connection`] (the first stream this client opens after the handshake),
/// sends `poolHello` and the pool's state, `tokenRefresh` before the token expires (D-SEC-03), cancels
/// [`ControlContext::drain`] on `goAway` (D-SG-21), and finishes the stream when
/// [`ControlContext::closing`] is cancelled.
///
/// [`TunnelConnection::serve`] calls [`Self::run`] once, after the handshake and before it
/// accepts the first request stream, only when the session negotiated protocol version 2 or
/// later ([`TunnelSession::control_stream_negotiated`]). The future runs in its own task beside
/// the request streams; when serving ends the client cancels `closing`, waits up to the close
/// linger for the future, then cancels it.
pub trait ControlStreamHook: Send + Sync + 'static {
    /// Runs the control stream for one connection until the connection ends.
    fn run(&self, control: ControlContext) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

    /// The tunnel to the Stargate replica known as `stargate_id` (the handshake ack's
    /// `stargateId`, else the replica's server name) ended for good: its
    /// [`crate::client::ReplicaTunnel::run`] returned. Forget what was kept about that replica
    /// after its last control stream ended. Called after every control stream of that tunnel
    /// has ended or been cancelled. The default does nothing.
    fn forget(&self, stargate_id: &str) {
        let _ = stargate_id;
    }

    // D-DEP-12 (SRD MDL-16, OBS-11): a refusal that comes without a connection.
    /// The Stargate replica known as `stargate_id` refused this replica without a connection that
    /// could carry a control stream: it answered the tunnel handshake with a NACK (`reason` is its
    /// text, for example `authentication failed` for a pool token it does not accept), or, for
    /// `crate::discovery::TunnelSet`, the replica-list seed refused the pool's credential. Called
    /// once per refused attempt, never for a transient failure (a dial, TLS, timeout or connection
    /// error). The refusal stands until a connection to that replica serves, or [`Self::forget`]
    /// is called; the tunnel calls one of them. The default does nothing.
    fn refused(&self, stargate_id: &str, reason: &str) {
        let _ = (stargate_id, reason);
    }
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
    /// Cancel, together with [`Self::drain`], when Stargate sent `goAway` (D-SG-21). It is
    /// [`TunnelConnection::go_away_signal`], which the connection also cancels when Stargate
    /// closes it with the GoAway code ([`is_go_away_close`]): a replica tunnel built with
    /// [`crate::client::ReplicaTunnel::stop_after_go_away`] then stops after the drain instead
    /// of redialing, and the replica list decides whether to dial that replica again.
    pub go_away: CancellationToken,
    /// Cancelled when the connection is about to end: during a drain as soon as the in-flight
    /// requests are done (before the close linger, so Stargate can drop the member and close
    /// first), and when the connection was lost. Finish the control stream and return; the client
    /// waits up to [`crate::client::TunnelClientConfig::close_linger`] for the hook before it
    /// closes the connection, so a graceful end reaches Stargate as a finished control stream
    /// (D-PRL-02).
    pub closing: CancellationToken,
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
    go_away: CancellationToken,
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
            go_away: CancellationToken::new(),
        }
    }

    /// What the handshake established.
    pub fn session(&self) -> &TunnelSession {
        &self.session
    }

    // D-SG-21 (SRD RES-08, DSC-03, SVC-03): tells the caller that the drain was Stargate's.
    /// Cancelled when the control-stream hook reports Stargate's `goAway`
    /// ([`ControlContext::go_away`]), and when Stargate closes the connection with the GoAway
    /// code ([`is_go_away_close`]; a pool proxy of protocol version 4 has no control stream).
    /// Take it before [`Self::serve`]; after a [`ConnectionEnd::Drained`] or
    /// [`ConnectionEnd::Closed`] it tells whether Stargate is leaving.
    pub fn go_away_signal(&self) -> CancellationToken {
        self.go_away.clone()
    }

    // D-PXY-01 (SRD PXY-01), D-PXY-02 (SRD PXY-02, PXY-03): one task per request stream until
    // shutdown, drain or connection loss.
    /// Accepts request streams and dispatches each to the handler in its own task, until
    /// `shutdown` is cancelled, the control hook drains the connection, or the connection closes.
    ///
    /// On shutdown or drain the connection keeps accepting streams but answers every new one at
    /// once with [`draining_refusal`], before any response byte, so Stargate retries it elsewhere
    /// (D-SG-04: a sibling replica of the same pool first). Its body is read and dropped until
    /// Stargate ends the upload. In-flight requests run on until they finish or the drain timeout
    /// passes; then they are cancelled. Then the control stream (if any) is finished
    /// ([`ControlContext::closing`]) and refusing continues for the close linger, which gives
    /// Stargate the chance to close first; the refusals then get until the drain deadline (or one
    /// more close linger) to complete, and the client closes the connection with code 0. If the
    /// connection is lost during the drain, the drain ends at once and in-flight requests are
    /// cancelled. On connection loss while serving, in-flight requests are cancelled at once.
    pub async fn serve(self, shutdown: &CancellationToken) -> ConnectionEnd {
        let config = self.client.config.clone();
        let drain = shutdown.child_token();
        let closing = CancellationToken::new();
        // D-DSC-05 (SRD DSC-05, OBS-11): this Stargate counts as connected while the connection
        // serves; registered before the control stream starts, so its first poolHello lists it.
        let _connected = self
            .session
            .stargate_id
            .as_ref()
            .map(|stargate_id| self.client.connected.connect(stargate_id.clone()));
        let control = self.start_control(&drain, &closing);

        let streams = Arc::new(StreamLimits {
            config: config.clone(),
            head_reads: Semaphore::new(MAX_CONCURRENT_HEAD_READS),
        });
        let mut handlers = JoinSet::new();
        let lost = loop {
            // Reaped here, not only in the `join_next` branch: a burst of new streams would
            // otherwise keep finished tasks counted (the accept branch is polled first).
            reap(&mut handlers);
            tokio::select! {
                biased;
                () = drain.cancelled() => break None,
                accepted = self.connection.accept_bi() => match accepted {
                    Ok((send, recv)) => {
                        handlers.spawn(dispatch_stream(
                            self.client.handler.clone(),
                            send,
                            recv,
                            streams.clone(),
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
                // D-SG-21 (SRD RES-08, DSC-03, SVC-03): from protocol version 4 a proxy has no
                // control stream to hear `goAway` on; Stargate's close with the GoAway code says
                // the replica is leaving, so a tunnel that follows the list does not redial it.
                if is_go_away_close(&error) {
                    info!(
                        stargate_id = ?self.session.stargate_id,
                        "Stargate replica closed the tunnel going away"
                    );
                    self.go_away.cancel();
                } else {
                    debug!(stargate_id = ?self.session.stargate_id, %error, "tunnel connection closed");
                }
                ConnectionEnd::Closed(error)
            }
            None => {
                let report = self.drain(&mut handlers, &streams, &closing).await;
                if shutdown.is_cancelled() {
                    ConnectionEnd::Shutdown(report)
                } else {
                    ConnectionEnd::Drained(report)
                }
            }
        };
        // D-PRL-02 (SRD PRL-02, DSC-07): the control stream ends after the in-flight work, and
        // before the connection closes.
        closing.cancel();
        if let Some(mut control) = control
            && tokio::time::timeout(config.close_linger, &mut control)
                .await
                .is_err()
        {
            control.abort();
        }
        self.connection.close(
            VarInt::from(StreamStopCode::Ok),
            b"pool proxy closed the tunnel",
        );
        let _ = tokio::time::timeout(config.close_linger, self.endpoint.wait_idle()).await;
        end
    }

    // D-PXY-06 (SRD PXY-09, MDL-09): drain without losing requests: refuse new streams, let
    // in-flight ones finish within the deadline.
    async fn drain(
        &self,
        handlers: &mut JoinSet<()>,
        streams: &Arc<StreamLimits>,
        closing: &CancellationToken,
    ) -> DrainReport {
        let config = &streams.config;
        let deadline = Instant::now() + config.drain_timeout;
        let mut refusals = JoinSet::new();
        let mut report = DrainReport::default();
        // Set once in-flight requests are done (or cancelled at the deadline): from then on only
        // the close linger remains.
        let mut linger_until: Option<Instant> = None;
        loop {
            reap(handlers);
            reap(&mut refusals);
            if linger_until.is_none() && handlers.is_empty() {
                linger_until = Some(Instant::now() + config.close_linger);
                // D-PRL-02 (SRD PRL-02, DSC-07): in-flight work is done; the control stream ends
                // now, so Stargate drops this member and can close the tunnel within the linger.
                closing.cancel();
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
                    refusals.spawn(refuse_stream(send, recv, streams.clone()));
                }
                Some(joined) = handlers.join_next(), if !handlers.is_empty() => log_join(joined),
                Some(joined) = refusals.join_next(), if !refusals.is_empty() => log_join(joined),
            }
        }
        // D-SG-04 (SRD ING-08, SEL-08): close only after Stargate has seen the refusals and ended
        // their uploads; closing earlier would fail those requests. The wait lasts until the drain
        // deadline, or one more close linger once it has passed; each refusal is bounded on its own.
        // New streams arriving meanwhile are still refused, not left to fail at the close.
        let refusals_until = deadline.max(Instant::now() + config.close_linger);
        loop {
            reap(&mut refusals);
            if refusals.is_empty() {
                break;
            }
            tokio::select! {
                biased;
                _ = self.connection.closed() => break,
                () = tokio::time::sleep_until(refusals_until) => break,
                Ok((send, recv)) = self.connection.accept_bi() => {
                    report.refused_streams += 1;
                    refusals.spawn(refuse_stream(send, recv, streams.clone()));
                }
                Some(joined) = refusals.join_next() => log_join(joined),
            }
        }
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
    fn start_control(
        &self,
        drain: &CancellationToken,
        closing: &CancellationToken,
    ) -> Option<JoinHandle<()>> {
        let hook = self.client.control.as_ref()?;
        if !self.session.control_stream_negotiated() {
            return None;
        }
        Some(tokio::spawn(hook.run(ControlContext {
            session: self.session.clone(),
            connection: self.connection.clone(),
            drain: drain.clone(),
            closing: closing.clone(),
            go_away: self.go_away.clone(),
        })))
    }
}

// D-SG-21 (SRD RES-08, DSC-03, SVC-03): tunnel shutdown without a proxy control stream.
/// Whether Stargate closed the connection because it is going away: an application close with
/// [`StreamStopCode::GoAway`] (D-SG-21: Stargate stops opening streams on a tunnel it leaves,
/// finishes the in-flight ones, then closes it with that code). From protocol version 4 this is
/// how a pool proxy, which opens no control stream, learns that a Stargate replica left; a relay
/// hears `goAway` on its control stream as well.
pub fn is_go_away_close(error: &quinn::ConnectionError) -> bool {
    matches!(
        error,
        quinn::ConnectionError::ApplicationClosed(close)
            if close.error_code == VarInt::from(StreamStopCode::GoAway)
    )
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

/// What every request stream of one connection shares: the configuration and the head-read
/// budget.
pub(crate) struct StreamLimits {
    config: Arc<TunnelClientConfig>,
    /// Permits for concurrent head reads ([`MAX_CONCURRENT_HEAD_READS`]).
    head_reads: Semaphore,
}

// D-API-04 (SRD PXY-01, SVC-04), D-SG-17 (SRD SEC-L2-08): a request head bounded in size before
// it is allocated, in time, and in how many are decoded at once.
/// Reads and decodes a request head: at most [`MAX_REQUEST_HEAD_BYTES`], within
/// `request_head_timeout`, while holding one of the connection's [`MAX_CONCURRENT_HEAD_READS`]
/// permits. A stream waiting for a permit is not read at all; its bytes stay in the QUIC receive
/// window. The timeout starts once the permit is held, so a flood of stalled heads delays other
/// heads but does not fail them.
async fn read_request_head(
    recv: &mut RecvStream,
    limits: &StreamLimits,
) -> Result<RequestHead, StreamError> {
    let _permit = limits
        .head_reads
        .acquire()
        .await
        .expect("the head-read semaphore is never closed");
    let timeout = limits.config.request_head_timeout;
    let head = tokio::time::timeout(timeout, recv.recv_header_with_limit(MAX_REQUEST_HEAD_BYTES))
        .await
        .map_err(|_| StreamError::HeadTimeout(timeout))??;
    RequestHead::from_tunnel_headers(head)
}

// D-SG-04 (SRD ING-08, SEL-08): a refused or unread upload ends on Stargate's side, never by an
// early STOP_SENDING from the pool.
/// Reads and drops the rest of a request stream until Stargate finishes or resets it, at most
/// [`MAX_DISCARD_BYTES`] or [`MAX_DISCARD_DURATION`], then releases it. Only when a bound is hit
/// does the release stop the stream.
async fn discard_request(mut recv: RecvStream, stream_id: quinn::StreamId) {
    match tokio::time::timeout(MAX_DISCARD_DURATION, recv.discard_to_end(MAX_DISCARD_BYTES)).await {
        Ok(DiscardEnd::Finished | DiscardEnd::Closed) => {}
        Ok(DiscardEnd::LimitReached) => {
            debug!(%stream_id, "request body discard limit reached; stopping the stream");
        }
        Err(_) => debug!(%stream_id, "request body discard timed out; stopping the stream"),
    }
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
    limits: Arc<StreamLimits>,
) {
    let stream_id = send.id();
    let mut recv = RecvStream::new(recv);
    let mut response = TunnelResponse::new(SendStream::new(send));
    let head = match read_request_head(&mut recv, &limits).await {
        Ok(head) => head,
        Err(error) => {
            warn!(%stream_id, %error, "tunnel request stream has no valid head; resetting it");
            return;
        }
    };
    let request_id = head.request_id().unwrap_or_default().to_owned();
    // A body dropped before its end comes back here and is discarded at once, beside the
    // handler, so its flow-control credit returns and Stargate ends its upload (see
    // `RequestBody`).
    let (keeper, kept) = oneshot::channel();
    let request = TunnelRequest {
        head,
        body: RequestBody::new(recv, keeper),
    };
    let delivery_timeout = limits.config.response_delivery_timeout;
    let respond = async move {
        match handler.handle(request, &mut response).await {
            Ok(()) if response.is_head_sent() => {
                finish_and_confirm(&mut response, stream_id, &request_id, delivery_timeout).await;
            }
            Ok(()) => {
                warn!(%stream_id, request_id, "tunnel handler sent no response head; resetting the stream");
            }
            Err(error) => {
                warn!(%stream_id, request_id, %error, "tunnel handler failed; resetting the stream");
            }
        }
        // Dropping an unfinished response resets it.
        drop(response);
    };
    let discard = async move {
        if let Ok(recv) = kept.await {
            discard_request(recv, stream_id).await;
        }
    };
    tokio::join!(respond, discard);
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-SG-04 (SRD ING-08, SEL-08): a stream opened during a drain gets
// a retryable refusal before any response byte; its body is discarded until Stargate ends it.
async fn refuse_stream(
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    limits: Arc<StreamLimits>,
) {
    let stream_id = send.id();
    let mut recv = RecvStream::new(recv);
    let mut response = TunnelResponse::new(SendStream::new(send));
    let head = match read_request_head(&mut recv, &limits).await {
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
    let delivery_timeout = limits.config.response_delivery_timeout;
    let refuse = async {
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
            delivery_timeout,
        )
        .await;
    };
    tokio::join!(refuse, discard_request(recv, stream_id));
}
