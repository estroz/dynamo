// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed request-stream halves that enforce frame order: headers, body, optional trailers
//! (SDD 3.8, D-API-04; SRD PXY-01).
//!
//! Moved unchanged from nvcf `stargate-protocol/src/stream.rs`, plus one addition:
//! [`RecvStream::recv_header_with_limit`], a head read with a caller-chosen size cap (the tunnel
//! client's request heads, D-SG-17). Dropping a stream before it is
//! finished resets (send) or stops (receive) it with code 0.

use crate::wire::ProtocolError;
use crate::wire::protocol::{
    QuicBodyOrTrailer, QuicMessage, expect_stream_end, read_body_or_trailer_from_stream,
    read_from_stream, read_header_map_from_stream, read_header_map_from_stream_with_limit,
    write_body_to_stream, write_header_map_to_stream, write_trailer_map_to_stream,
};
use quinn::{StoppedError, VarInt};
use tracing::warn;

fn protocol_violation(message: &'static str) -> ProtocolError {
    ProtocolError::ProtocolViolation(message.to_string())
}

pub struct SendStream {
    sent_headers: bool,
    send: quinn::SendStream,
    eos: bool,
}

impl SendStream {
    pub fn new(send: quinn::SendStream) -> Self {
        Self {
            sent_headers: false,
            send,
            eos: false,
        }
    }

    pub async fn send_header(&mut self, header: http::HeaderMap) -> Result<(), ProtocolError> {
        if self.sent_headers {
            return Err(protocol_violation("headers already sent"));
        }
        write_header_map_to_stream(&mut self.send, &header).await?;
        self.sent_headers = true;
        Ok(())
    }

    pub async fn send_body(&mut self, body: bytes::Bytes) -> Result<(), ProtocolError> {
        if !self.sent_headers {
            return Err(protocol_violation("must send headers before sending body"));
        }
        write_body_to_stream(&mut self.send, body).await
    }

    pub async fn send_trailer(&mut self, trailer: http::HeaderMap) -> Result<(), ProtocolError> {
        if !self.sent_headers {
            return Err(protocol_violation(
                "must send headers before sending trailer",
            ));
        }
        if self.eos {
            return Err(protocol_violation("stream already finished"));
        }
        write_trailer_map_to_stream(&mut self.send, &trailer).await
    }

    pub fn finish(&mut self) -> Result<(), ProtocolError> {
        if self.eos {
            return Ok(());
        }
        self.send
            .finish()
            .map_err(|e| ProtocolError::Io(std::io::Error::other(e)))?;
        self.eos = true;
        Ok(())
    }

    pub fn stopped(
        &self,
    ) -> impl Future<Output = Result<Option<VarInt>, StoppedError>> + Send + Sync + 'static {
        self.send.stopped()
    }
}

impl Drop for SendStream {
    fn drop(&mut self) {
        if !self.eos {
            warn!("SendStream: dropped before finishing");
            let _ = self.send.reset(0_u8.into());
        }
    }
}

pub struct RecvStream {
    recv: Option<quinn::RecvStream>,
    received_header: bool,
    received_trailer: Option<http::HeaderMap>,
    eos: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecvBodyFrame {
    /// A body chunk read from the stream.
    Body(bytes::Bytes),
    /// A trailer frame was read and buffered; call `recv_trailer` to retrieve it.
    TrailersReady,
    /// The peer finished the stream without sending more body or trailers.
    End,
}

impl RecvBodyFrame {
    /// Returns the body bytes when this frame is `Body`.
    pub fn into_body(self) -> Option<bytes::Bytes> {
        match self {
            Self::Body(body) => Some(body),
            Self::TrailersReady | Self::End => None,
        }
    }
}

impl RecvStream {
    pub fn new(recv: quinn::RecvStream) -> Self {
        Self {
            recv: Some(recv),
            received_header: false,
            received_trailer: None,
            eos: false,
        }
    }

    fn recv_mut(&mut self) -> Result<&mut quinn::RecvStream, ProtocolError> {
        self.recv
            .as_mut()
            .ok_or_else(|| protocol_violation("stream already stopped or dropped"))
    }

    pub async fn recv_header(&mut self) -> Result<http::HeaderMap, ProtocolError> {
        self.recv_header_bounded(None).await
    }

    // D-SG-17 (SRD SEC-L2-08): a head larger than the caller's bound is refused unallocated.
    /// Like [`Self::recv_header`], but refuses a headers frame larger than `max_bytes` before
    /// allocating it ([`crate::wire::protocol::read_header_map_from_stream_with_limit`]). The tunnel
    /// client reads request heads with [`crate::wire::protocol::MAX_REQUEST_HEAD_BYTES`].
    pub async fn recv_header_with_limit(
        &mut self,
        max_bytes: usize,
    ) -> Result<http::HeaderMap, ProtocolError> {
        self.recv_header_bounded(Some(max_bytes)).await
    }

    async fn recv_header_bounded(
        &mut self,
        max_bytes: Option<usize>,
    ) -> Result<http::HeaderMap, ProtocolError> {
        if self.received_header {
            return Err(protocol_violation("recv_header called more than once"));
        }
        let recv = self.recv_mut()?;
        let header_map = match max_bytes {
            Some(max_bytes) => read_header_map_from_stream_with_limit(recv, max_bytes).await?,
            None => read_header_map_from_stream(recv).await?,
        };
        let Some(header_map) = header_map else {
            return Err(protocol_violation("expected header message, got none"));
        };
        self.received_header = true;
        Ok(header_map)
    }

    pub async fn recv_body(&mut self) -> Result<RecvBodyFrame, ProtocolError> {
        if !self.received_header {
            return Err(protocol_violation(
                "must call recv_header once before recv_body",
            ));
        }
        match read_body_or_trailer_from_stream(self.recv_mut()?).await? {
            Some(QuicBodyOrTrailer::Body(body)) => Ok(RecvBodyFrame::Body(body)),
            Some(QuicBodyOrTrailer::Trailer(trailer)) => {
                self.received_trailer = Some(trailer);
                Ok(RecvBodyFrame::TrailersReady)
            }
            None => {
                self.eos = true;
                Ok(RecvBodyFrame::End)
            }
        }
    }

    pub async fn recv_trailer(&mut self) -> Result<Option<http::HeaderMap>, ProtocolError> {
        if !self.received_header {
            return Err(protocol_violation(
                "must call recv_header once before recv_trailer",
            ));
        }
        let trailer = match (self.received_trailer.take(), self.eos) {
            (Some(t), _) => Some(t),
            (None, true) => None,
            (None, false) => match read_body_or_trailer_from_stream(self.recv_mut()?).await? {
                Some(QuicBodyOrTrailer::Trailer(trailer)) => Some(trailer),
                None => {
                    self.eos = true;
                    None
                }
                Some(QuicBodyOrTrailer::Body(_)) => {
                    return Err(protocol_violation("expected trailer message, got body"));
                }
            },
        };

        if !self.eos {
            expect_stream_end(self.recv_mut()?).await?;
            self.eos = true;
        }

        Ok(trailer)
    }

    pub async fn recv_any(&mut self) -> Result<Option<QuicMessage>, ProtocolError> {
        let Some(reader) = read_from_stream(self.recv_mut()?).await? else {
            self.eos = true;
            return Ok(None);
        };
        QuicMessage::from_reader(reader).map(Some)
    }

    pub async fn stop(mut self, code: u32) -> Option<VarInt> {
        let mut recv = self.recv.take()?;
        if recv.stop(code.into()).is_err() {
            return None;
        }
        recv.received_reset().await.unwrap_or(None)
    }
}

impl Drop for RecvStream {
    fn drop(&mut self) {
        if !self.eos {
            warn!("RecvStream: dropped before eos");
        }
        if let Some(mut recv) = self.recv.take() {
            let _ = recv.stop(0_u8.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use std::future::Future;

    use crate::wire::test_support::{QuicPair, quic_pair};

    async fn recv_stream_from_writer<F, Fut>(write: F) -> (RecvStream, QuicPair)
    where
        F: FnOnce(SendStream) -> Fut,
        Fut: Future<Output = ()>,
    {
        let quic = quic_pair().await;
        let (client_send, _) = quic.0.open_bi().await.unwrap();
        write(SendStream::new(client_send)).await;
        let (_, server_recv) = quic.1.accept_bi().await.unwrap();
        (RecvStream::new(server_recv), quic)
    }

    async fn recv_header_only_stream() -> (RecvStream, QuicPair) {
        recv_stream_from_writer(|mut send| async move {
            send.send_header(headers()).await.unwrap();
            send.finish().unwrap();
        })
        .await
    }

    fn headers() -> http::HeaderMap {
        [(
            http::HeaderName::from_static("x-test"),
            "value".parse().unwrap(),
        )]
        .into_iter()
        .collect()
    }

    fn assert_protocol_violation<T>(result: Result<T, ProtocolError>, expected: &str) {
        let Err(ProtocolError::ProtocolViolation(message)) = result else {
            panic!("expected protocol violation")
        };
        assert!(
            message.contains(expected),
            "expected {expected:?}, got {message:?}"
        );
    }

    #[tokio::test]
    async fn send_stream_rejects_ordering_violations_and_finish_is_idempotent() {
        let quic = quic_pair().await;
        let (client_send, _) = quic.0.open_bi().await.unwrap();
        let mut send = SendStream::new(client_send);

        assert_protocol_violation(
            send.send_body(Bytes::from_static(b"early")).await,
            "must send headers before sending body",
        );
        assert_protocol_violation(
            send.send_trailer(headers()).await,
            "must send headers before sending trailer",
        );

        send.send_header(headers()).await.unwrap();
        assert_protocol_violation(send.send_header(headers()).await, "headers already sent");
        send.send_body(Bytes::from_static(b"body")).await.unwrap();
        send.finish().unwrap();
        send.finish().unwrap();
        assert_protocol_violation(
            send.send_trailer(headers()).await,
            "stream already finished",
        );
    }

    // D-SG-17 (SRD SEC-L2-08): a bounded head read accepts heads within the bound and refuses a
    // larger declared size from the segment table alone.
    #[tokio::test]
    async fn recv_header_with_limit_bounds_the_declared_size() {
        let (mut recv, _quic) = recv_header_only_stream().await;
        assert_eq!(
            recv.recv_header_with_limit(crate::wire::protocol::MAX_REQUEST_HEAD_BYTES)
                .await
                .unwrap(),
            headers()
        );

        let quic = quic_pair().await;
        let (mut client_send, _) = quic.0.open_bi().await.unwrap();
        // Segment table only: one segment of 2^20 words (8 MiB), no segment data.
        let mut table = [0u8; 8];
        table[4..].copy_from_slice(&(1u32 << 20).to_le_bytes());
        client_send.write_all(&table).await.unwrap();
        let (_, server_recv) = quic.1.accept_bi().await.unwrap();
        let mut recv = RecvStream::new(server_recv);
        let Err(ProtocolError::Capnp(error)) = recv.recv_header_with_limit(1024 * 1024).await
        else {
            panic!("expected the declared size to be refused");
        };
        assert!(error.to_string().contains("too large"), "{error}");
    }

    #[tokio::test]
    async fn recv_stream_rejects_ordering_violations() {
        let (mut recv, _quic) = recv_header_only_stream().await;

        assert_protocol_violation(
            recv.recv_body().await,
            "must call recv_header once before recv_body",
        );
        assert_protocol_violation(
            recv.recv_trailer().await,
            "must call recv_header once before recv_trailer",
        );

        recv.recv_header().await.unwrap();
        assert_protocol_violation(
            recv.recv_header().await,
            "recv_header called more than once",
        );
    }

    #[tokio::test]
    async fn recv_trailer_returns_buffered_trailer_after_body_read() {
        let (mut recv, _quic) = recv_stream_from_writer(|mut send| async move {
            let mut trailers = http::HeaderMap::new();
            trailers.insert("x-trailer", "done".parse().unwrap());
            send.send_header(headers()).await.unwrap();
            send.send_body(Bytes::from_static(b"body")).await.unwrap();
            send.send_trailer(trailers).await.unwrap();
            send.finish().unwrap();
        })
        .await;

        recv.recv_header().await.unwrap();
        assert_eq!(
            recv.recv_body().await.unwrap(),
            RecvBodyFrame::Body(Bytes::from_static(b"body"))
        );
        assert_eq!(
            recv.recv_body().await.unwrap(),
            RecvBodyFrame::TrailersReady
        );
        let trailers = recv.recv_trailer().await.unwrap().unwrap();
        assert_eq!(trailers.get("x-trailer").unwrap(), "done");
    }

    #[tokio::test]
    async fn recv_body_returns_explicit_end_on_clean_eof() {
        let (mut recv, _quic) = recv_header_only_stream().await;

        recv.recv_header().await.unwrap();
        assert_eq!(recv.recv_body().await.unwrap(), RecvBodyFrame::End);
    }

    #[tokio::test]
    async fn recv_trailer_returns_none_on_clean_eof() {
        let (mut recv, _quic) = recv_header_only_stream().await;

        recv.recv_header().await.unwrap();
        assert!(recv.recv_trailer().await.unwrap().is_none());
        assert!(recv.recv_trailer().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn recv_trailer_rejects_body_before_trailers() {
        let (mut recv, _quic) = recv_stream_from_writer(|mut send| async move {
            send.send_header(headers()).await.unwrap();
            send.send_body(Bytes::from_static(b"body")).await.unwrap();
            send.finish().unwrap();
        })
        .await;

        recv.recv_header().await.unwrap();
        assert_protocol_violation(
            recv.recv_trailer().await,
            "expected trailer message, got body",
        );
    }

    #[tokio::test]
    async fn recv_trailer_rejects_frames_after_trailer() {
        let (mut recv, _quic) = recv_stream_from_writer(|mut send| async move {
            send.send_header(headers()).await.unwrap();
            send.send_trailer(headers()).await.unwrap();
            send.send_body(Bytes::from_static(b"late body"))
                .await
                .unwrap();
            send.finish().unwrap();
        })
        .await;

        recv.recv_header().await.unwrap();
        assert_protocol_violation(
            recv.recv_trailer().await,
            "expected none after trailer, got Body",
        );
    }
}
