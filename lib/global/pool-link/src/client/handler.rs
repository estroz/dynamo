// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The request handler trait and the request and response halves it receives (SDD 3.5, D-PXY-02;
//! SRD PXY-02, PXY-03, BKD-01, BKD-02, BKD-03).
//!
//! pool-link accepts one QUIC stream per request and calls a [`TunnelHandler`] with the decoded
//! request head, a streaming [`RequestBody`] and a [`TunnelResponse`] to write into. The adapters
//! are not here: Pylon's handler is its `forward_tunnel_request` (nvcf `pylon-lib`
//! `quic_http_tunnel/core.rs`), and the Dynamo frontend's turns the request into an
//! `http::Request` for its own axum router (D-PXY-02). Adding a backend kind is a new handler
//! (BKD-03).
//!
//! # Source and compatibility
//!
//! Replaces Pylon's `TunnelServerApp` coupling: in nvcf every transport calls
//! `forward_tunnel_request(&TunnelServerApp, TunnelRequestParts, &mut impl
//! TunnelRequestTransport)`. [`RequestHead`] is `TunnelRequestParts`, and [`RequestBody`] plus
//! [`TunnelResponse`] cover `TunnelRequestTransport` and `ResponseBodyEventSink`:
//! `read_request_body` is [`RequestBody::collect`], `send_response_head` is
//! [`TunnelResponse::send_head`], `send_body_event` is [`TunnelResponse::send_body`],
//! `finish_response` is [`TunnelResponse::finish`] and `response_stopped` is
//! [`TunnelResponse::stopped`].
//!
//! The framing is exactly what released Stargate sends and expects (nvcf `pylon-lib`
//! `quic_http_tunnel/raw_quic.rs` and `stargate/src/tunnel/raw_quic.rs`, `body.rs`), written and
//! read with `crate::wire::stream`: the request is a headers frame whose pseudo headers
//! [`HEADER_METHOD`] and [`HEADER_PATH`] carry the request line, then body frames, then the end of
//! the stream; the response is a headers frame with [`HEADER_STATUS`], body frames, and the end
//! of the stream. Responses carry no trailers (Pylon sends none, and Stargate ends the body at a
//! trailers frame). A request body the handler drops unread is read and discarded by the client
//! until Stargate ends its upload, never stopped early (see [`RequestBody`]).
//!
//! One rule is stricter than Pylon's: an empty `x-path` is refused ([`RequestHead::from_tunnel_headers`]).
//! Pylon accepted it; released Stargates always send a path, so nothing they send is refused.
//!
//! Design note (D-PXY-02): [`RequestHead::headers`] no longer contains the pseudo headers. Pylon
//! passed them through and dropped them in `should_forward_header`; the shared header policy
//! (`crate::headers`) drops them too, so removing them here changes no forwarded request and
//! gives handlers an ordinary HTTP header map.

use std::future::Future;

use bytes::{Bytes, BytesMut};
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use tokio::sync::oneshot;

use crate::client::StreamError;
use crate::wire::tunnel_contract::HEADER_REQUEST_ID;
use crate::wire::{RecvBodyFrame, RecvStream, SendStream};

/// Pseudo header carrying the request method on raw QUIC request streams.
pub const HEADER_METHOD: &str = "x-method";
/// Pseudo header carrying the request path and query on raw QUIC request streams.
pub const HEADER_PATH: &str = "x-path";
/// Pseudo header carrying the response status code on raw QUIC response streams.
pub const HEADER_STATUS: &str = "x-status";

/// Error a handler returns. The stream is then reset, as Pylon's was (see [`TunnelHandler`]).
pub type HandlerError = Box<dyn std::error::Error + Send + Sync + 'static>;

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-01, BKD-03): the seam between the shared tunnel client and
// each backend kind.
/// Serves one request that arrived over a tunnel.
///
/// The client calls [`Self::handle`] once per request stream, each call in its own task, so calls
/// run concurrently (up to the stream limit of
/// [`crate::client::QuicTransportSettings::max_concurrent_streams`]).
///
/// Contract:
///
/// - Send the response head with [`TunnelResponse::send_head`] before any body, then body chunks,
///   then return `Ok(())`. The client finishes the response if the handler did not, and then
///   waits (bounded) until Stargate acknowledges the last bytes.
/// - Returning `Ok(())` without a head, or returning `Err`, resets the stream. Stargate then sees
///   a failed attempt. D-SG-04 lets Stargate retry it elsewhere because no response byte was
///   sent, but today's Stargate does not: once it handed the request body to the tunnel, it
///   classifies a transport failure as an ambiguous delivery and answers 502 (nvcf
///   `http_proxy/retry.rs`). To refuse a request so that Stargate retries it, send a refusal
///   response built with `crate::refusal` instead (D-API-10, D-PXY-03).
/// - Read the request body to its end before finishing a success response: today's Stargate
///   keeps uploading after a 2xx head and fails the response at its end if the upload failed
///   (nvcf `tunnel/body.rs`). The client discards a body the handler drops unread, so this holds
///   either way, but reading it is the handler's job.
/// - Stop the request's work when [`TunnelResponse::stopped`] completes or a write fails: Stargate
///   cancelled the request (D-SG-05) or the connection is gone (BKD-02). On shutdown past the drain
///   deadline, and when the connection is lost, the handler's future is dropped.
/// - Never log bodies (D-SEC-10).
pub trait TunnelHandler: Send + Sync + 'static {
    /// Serves `request`, writing the answer into `response`.
    fn handle(
        &self,
        request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> impl Future<Output = Result<(), HandlerError>> + Send;
}

/// One request: its head and its streaming body.
#[derive(Debug)]
pub struct TunnelRequest {
    /// Method, path and headers, complete before the handler is called.
    pub head: RequestHead,
    /// The body, streamed as Stargate sends it; owned, so it can move into an HTTP body type.
    pub body: RequestBody,
}

// D-PXY-02 (SRD PXY-02, PXY-03): the decoded request head handed to the handler.
/// The request line and headers, decoded from the request's headers frame.
#[derive(Debug, Clone)]
pub struct RequestHead {
    /// From the [`HEADER_METHOD`] pseudo header.
    pub method: Method,
    /// Path and query, as Stargate received them; from the [`HEADER_PATH`] pseudo header.
    pub path_and_query: String,
    /// The remaining headers: the caller's headers after Stargate's filtering, plus the ones
    /// Stargate adds (`x-request-id`, `x-model`, `x-input-tokens`, `x-stargate-*`). The pseudo
    /// headers are removed. Apply the header policy (`crate::headers`) before forwarding.
    pub headers: HeaderMap,
}

impl RequestHead {
    /// Splits the pseudo headers off a request headers frame. Fails when [`HEADER_METHOD`] or
    /// [`HEADER_PATH`] is missing, not visible ASCII, or (for the method) not a valid method.
    pub fn from_tunnel_headers(mut headers: HeaderMap) -> Result<Self, StreamError> {
        let method = headers
            .remove(HEADER_METHOD)
            .and_then(|value| Method::from_bytes(value.as_bytes()).ok())
            .ok_or(StreamError::InvalidHead(HEADER_METHOD))?;
        let path_and_query = headers
            .remove(HEADER_PATH)
            .and_then(|value| value.to_str().ok().map(str::to_owned))
            .filter(|path| !path.is_empty())
            .ok_or(StreamError::InvalidHead(HEADER_PATH))?;
        Ok(Self {
            method,
            path_and_query,
            headers,
        })
    }

    /// The `x-request-id` header, when present and visible ASCII. Safe to log.
    pub fn request_id(&self) -> Option<&str> {
        self.headers
            .get(HEADER_REQUEST_ID)
            .and_then(|value| value.to_str().ok())
    }
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-02): the request body, streamed as Stargate sends it.
/// The request body, read frame by frame as it arrives; nothing is buffered here beyond the
/// stream's flow-control window
/// ([`crate::client::QuicTransportSettings::stream_receive_window`]).
///
/// Dropping the body before its end never stops Stargate's upload. The client takes the stream
/// back at once and reads and drops the rest, beside the handler, until Stargate finishes or
/// resets the upload; only after [`crate::client::MAX_DISCARD_BYTES`] or
/// [`crate::client::MAX_DISCARD_DURATION`] does it stop the stream. Two reasons:
///
/// - Today's Stargate polls its body upload before the response head and drops the head if the
///   upload failed first (nvcf `tunnel/body/upload.rs`, `ResponseHeadRaceBias::SendFirst`). An
///   early STOP_SENDING, even one sent after the response was acknowledged, can therefore turn a
///   refusal into a failed attempt that is not retried. Stargate resets the upload itself once
///   it has read a non-success head.
/// - Unread bytes would hold flow-control credit: a few streams with unread bodies could fill
///   the connection window and freeze the whole tunnel.
pub struct RequestBody {
    recv: Option<RecvStream>,
    ended: bool,
    keeper: Option<oneshot::Sender<RecvStream>>,
}

impl Drop for RequestBody {
    fn drop(&mut self) {
        // D-PXY-03 (SRD PXY-04, OVL-03): a refusal sent before the body was read must reach
        // Stargate, so the dispatcher, not this drop, ends the stream.
        if !self.ended
            && let (Some(recv), Some(keeper)) = (self.recv.take(), self.keeper.take())
        {
            let _ = keeper.send(recv);
        }
    }
}

impl std::fmt::Debug for RequestBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestBody")
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

impl RequestBody {
    /// A body read from `recv`. When dropped before its end, it hands `recv` to `keeper`; the
    /// dispatcher then discards the rest until Stargate ends the upload.
    pub(crate) fn new(recv: RecvStream, keeper: oneshot::Sender<RecvStream>) -> Self {
        Self {
            recv: Some(recv),
            ended: false,
            keeper: Some(keeper),
        }
    }

    /// The next body chunk, or `None` once the body has ended. A trailers frame also ends the
    /// body; released Stargates send none, and its contents are not exposed.
    pub async fn next_chunk(&mut self) -> Result<Option<Bytes>, StreamError> {
        if self.ended {
            return Ok(None);
        }
        let recv = self
            .recv
            .as_mut()
            .expect("the stream is present until the body is dropped");
        match recv.recv_body().await? {
            RecvBodyFrame::Body(chunk) => Ok(Some(chunk)),
            RecvBodyFrame::TrailersReady | RecvBodyFrame::End => {
                self.ended = true;
                Ok(None)
            }
        }
    }

    /// Whether [`Self::next_chunk`] has returned `None`.
    pub fn is_end(&self) -> bool {
        self.ended
    }

    /// Reads the whole body, failing with [`StreamError::BodyTooLarge`] as soon as it exceeds
    /// `limit` bytes (Pylon's `read_request_body` with `max_request_body_bytes`).
    pub async fn collect(mut self, limit: usize) -> Result<Bytes, StreamError> {
        let mut body = BytesMut::new();
        while let Some(chunk) = self.next_chunk().await? {
            if body.len().saturating_add(chunk.len()) > limit {
                return Err(StreamError::BodyTooLarge { limit });
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body.freeze())
    }
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-02): the response half handed to the handler.
/// Where a handler writes its response.
pub struct TunnelResponse {
    send: SendStream,
    head_sent: bool,
    finished: bool,
}

impl std::fmt::Debug for TunnelResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TunnelResponse")
            .field("head_sent", &self.head_sent)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl TunnelResponse {
    pub(crate) fn new(send: SendStream) -> Self {
        Self {
            send,
            head_sent: false,
            finished: false,
        }
    }

    /// Sends the response head: `headers` plus [`HEADER_STATUS`] set to `status` (any existing
    /// value is replaced). Fails when a head was already sent.
    pub async fn send_head(
        &mut self,
        status: StatusCode,
        mut headers: HeaderMap,
    ) -> Result<(), StreamError> {
        headers.insert(
            HeaderName::from_static(HEADER_STATUS),
            HeaderValue::from(status.as_u16()),
        );
        self.send.send_header(headers).await?;
        self.head_sent = true;
        Ok(())
    }

    /// Sends one body chunk as one body frame. Fails before the head, after [`Self::finish`], or
    /// when Stargate stopped the stream.
    pub async fn send_body(&mut self, chunk: Bytes) -> Result<(), StreamError> {
        if self.finished {
            return Err(crate::wire::ProtocolError::ProtocolViolation(
                "response already finished".to_owned(),
            )
            .into());
        }
        self.send.send_body(chunk).await?;
        Ok(())
    }

    /// Ends the response. Idempotent. Fails before the head.
    pub fn finish(&mut self) -> Result<(), StreamError> {
        if !self.head_sent {
            return Err(crate::wire::ProtocolError::ProtocolViolation(
                "must send the response head before finishing".to_owned(),
            )
            .into());
        }
        self.send.finish()?;
        self.finished = true;
        Ok(())
    }

    /// Completes when nobody will read more of the response: Stargate stopped or reset the
    /// stream (the request was cancelled), the connection is gone, or the finished response was
    /// fully acknowledged. Independent of `self`, so it can be awaited beside writes.
    pub fn stopped(&self) -> impl Future<Output = ()> + Send + 'static {
        let stopped = self.send.stopped();
        async move {
            let _ = stopped.await;
        }
    }

    /// Whether [`Self::send_head`] succeeded.
    pub fn is_head_sent(&self) -> bool {
        self.head_sent
    }

    /// Whether [`Self::finish`] succeeded.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Waits until Stargate acknowledges the finished response, or it stops the stream.
    pub(crate) async fn delivered(&self) -> Result<(), quinn::StoppedError> {
        self.send.stopped().await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(entries: &[(&str, &str)]) -> HeaderMap {
        entries
            .iter()
            .map(|(name, value)| {
                (
                    HeaderName::from_bytes(name.as_bytes()).unwrap(),
                    HeaderValue::from_str(value).unwrap(),
                )
            })
            .collect()
    }

    // D-PXY-02 (SRD PXY-02, PXY-03): the request line comes from the pseudo headers, which the
    // handler does not see as headers.
    #[test]
    fn request_head_splits_off_pseudo_headers() {
        let head = RequestHead::from_tunnel_headers(frame(&[
            ("x-method", "POST"),
            ("x-path", "/v1/chat/completions?stream=true"),
            ("x-request-id", "req-1"),
            ("x-model", "model-a"),
        ]))
        .unwrap();
        assert_eq!(head.method, Method::POST);
        assert_eq!(head.path_and_query, "/v1/chat/completions?stream=true");
        assert_eq!(head.request_id(), Some("req-1"));
        assert!(!head.headers.contains_key(HEADER_METHOD));
        assert!(!head.headers.contains_key(HEADER_PATH));
        assert_eq!(head.headers.len(), 2);
    }

    #[test]
    fn request_head_requires_valid_pseudo_headers() {
        for (entries, missing) in [
            (&[("x-path", "/v1/models")][..], HEADER_METHOD),
            (&[("x-method", "GE T"), ("x-path", "/")][..], HEADER_METHOD),
            (&[("x-method", "GET")][..], HEADER_PATH),
            (&[("x-method", "GET"), ("x-path", "")][..], HEADER_PATH),
        ] {
            let Err(StreamError::InvalidHead(name)) =
                RequestHead::from_tunnel_headers(frame(entries))
            else {
                panic!("expected an invalid head for {entries:?}");
            };
            assert_eq!(name, missing);
        }
    }
}
