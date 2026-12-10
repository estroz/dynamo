// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accounting-feed frames: what a pool proxy replica tells its pool relay replicas (SDD 3.5,
//! D-PXY-15; SRD PXY-07, PRL-07, PRL-10).
//!
//! The relay dials every proxy replica in its roster (the proxy Service's endpoints) over QUIC
//! with TLS and opens one bidirectional stream. Each frame on it is one Cap'n Proto
//! [`FeedFrame`], framed and size-capped as control frames are (`crate::wire::control`): the
//! relay sends [`FeedOpen`] with its projected service-account token (audience
//! `l2-feed`, never logged) and the feed version; the proxy answers [`FeedAccept`] (its replica
//! ID and incarnation, as in its tunnel handshake, and its heartbeat) or a refusal, and then sends
//! [`FeedReport`]s: change-driven and coalesced, with a heartbeat. The transport, the token check
//! and the publication rules are `crate::feed`'s; this module is the codec only.
//!
//! A report carries the proxy replica's whole accounting, one [`ModelState`] per model it serves
//! (the same type as the control stream, so the relay forwards it unchanged into
//! [`crate::wire::control::ProxyState`]), or nothing ([`FeedReport::models`] `None`): unchanged,
//! only its time advances (a heartbeat).
//!
//! Size limits (SRD SEC-L2-08, D-SG-17): a frame is at most
//! [`crate::wire::MAX_CONTROL_FRAME_BYTES`]; a report lists at most
//! [`crate::wire::control::MAX_MODELS_PER_FRAME`] models; the token at most
//! [`MAX_FEED_TOKEN_BYTES`]. All are checked on write and, before the data they bound is
//! allocated, on read.
//!
//! Versions: [`FEED_PROTOCOL_VERSION`] (1). The proxy selects the lower of the relay's version and
//! its own; the schema's change rules apply (`schema/pool_link.capnp`).

use std::fmt;

use bytes::Bytes;
use capnp::message::{TypedBuilder, TypedReader};

use crate::wire::ProtocolError;
use crate::wire::control::{
    MAX_CONTROL_FRAME_BYTES, MAX_MODELS_PER_FRAME, ModelState, read_model_states,
    write_model_states,
};
use crate::wire::pool_link_capnp as schema;
use crate::wire::protocol::{
    io_error, protocol_text, read_from_stream_with_options, typed_builder,
};

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed's own version, carried in open and accept.
/// The feed protocol version this build speaks (1).
pub const FEED_PROTOCOL_VERSION: u16 = 1;

// D-SG-17 (SRD SEC-L2-08): the token is read before the relay is authenticated.
/// Longest token accepted in [`FeedOpen`] (16 KiB; a projected service-account token is about
/// 1 KiB).
pub const MAX_FEED_TOKEN_BYTES: usize = 16 * 1024;

const CAPNP_BYTES_PER_WORD: usize = 8;

const FEED_READER_OPTIONS: capnp::message::ReaderOptions = capnp::message::ReaderOptions {
    traversal_limit_in_words: Some(MAX_CONTROL_FRAME_BYTES / CAPNP_BYTES_PER_WORD),
    nesting_limit: 16,
};

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed's frame union.
/// One frame of the accounting feed.
#[derive(Debug, Clone, PartialEq)]
pub enum FeedFrame {
    /// Relay to proxy, the first and only relay frame: who is asking, with which token.
    Open(FeedOpen),
    /// Proxy to relay: the answer to [`Self::Open`].
    Accept(FeedAccept),
    /// Proxy to relay, after an accepted open: the proxy replica's accounting.
    Report(FeedReport),
}

impl fmt::Display for FeedFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Open(_) => "FeedOpen",
            Self::Accept(_) => "FeedAccept",
            Self::Report(_) => "FeedReport",
        })
    }
}

/// The relay's opening frame.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct FeedOpen {
    /// The feed version the relay speaks.
    pub version: u16,
    /// The relay's projected service-account token, audience `l2-feed`. Redacted from `Debug`;
    /// never logged (D-SEC-10).
    pub token: String,
    /// The relay replica's ID (pod UID), for the proxy's logs.
    pub relay_replica_id: String,
}

impl fmt::Debug for FeedOpen {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FeedOpen")
            .field("version", &self.version)
            .field("token", &"<redacted>")
            .field("relay_replica_id", &self.relay_replica_id)
            .finish()
    }
}

/// The proxy's answer to [`FeedOpen`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeedAccept {
    /// Whether the relay may read the feed.
    pub accepted: bool,
    /// Why not; `None` when accepted.
    pub reason: Option<String>,
    /// The feed version selected: the lower of the two.
    pub version: u16,
    /// The proxy replica's ID, as in its tunnel handshake (pod UID).
    pub replica_id: String,
    /// The proxy replica's incarnation, as in its tunnel handshake; `None` when unknown.
    pub incarnation: Option<u64>,
    /// The proxy sends a report at least this often, milliseconds; `None` when not sent.
    pub heartbeat_ms: Option<u32>,
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the proxy replica's whole accounting, or a heartbeat.
/// One report of the proxy replica's accounting.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FeedReport {
    /// Rises with every report on the stream.
    pub sequence: u64,
    /// When the proxy sampled this report, Unix milliseconds. Every value of the stream's last
    /// whole report is current as of this time.
    pub observed_at_unix_ms: Option<u64>,
    /// `None`: unchanged since the previous report on this stream (a heartbeat). Otherwise the
    /// whole accounting, one entry per model the proxy serves, at most
    /// [`MAX_MODELS_PER_FRAME`].
    pub models: Option<Vec<ModelState>>,
}

fn violation(message: impl Into<String>) -> ProtocolError {
    ProtocolError::ProtocolViolation(message.into())
}

fn nonzero(value: u64) -> Option<u64> {
    (value != 0).then_some(value)
}

impl FeedFrame {
    /// Builds the Cap'n Proto message for this frame. Fails on a token over
    /// [`MAX_FEED_TOKEN_BYTES`] and on a report over [`MAX_MODELS_PER_FRAME`] models. Does not
    /// check the size cap; [`encode_feed_frame`] does.
    pub fn to_builder(&self) -> Result<TypedBuilder<schema::feed_frame::Owned>, ProtocolError> {
        let mut builder = typed_builder::<schema::feed_frame::Owned>();
        let root = builder.get_root()?;
        match self {
            Self::Open(open) => {
                if open.token.len() > MAX_FEED_TOKEN_BYTES {
                    return Err(violation(format!(
                        "feed token too long: {} bytes, limit {MAX_FEED_TOKEN_BYTES}",
                        open.token.len()
                    )));
                }
                let mut out = root.init_open();
                out.set_version(open.version);
                out.set_token(&open.token);
                out.set_relay_replica_id(&open.relay_replica_id);
            }
            Self::Accept(accept) => {
                let mut out = root.init_accept();
                out.set_accepted(accept.accepted);
                if let Some(reason) = &accept.reason {
                    out.set_reason(reason);
                }
                out.set_version(accept.version);
                out.set_replica_id(&accept.replica_id);
                out.set_incarnation(accept.incarnation.unwrap_or(0));
                out.set_heartbeat_ms(accept.heartbeat_ms.unwrap_or(0));
            }
            Self::Report(report) => {
                let mut out = root.init_report();
                out.set_sequence(report.sequence);
                out.set_observed_at_unix_ms(report.observed_at_unix_ms.unwrap_or(0));
                if let Some(models) = &report.models {
                    if models.len() > MAX_MODELS_PER_FRAME {
                        return Err(violation(format!(
                            "too many models in feed report: {}, limit {MAX_MODELS_PER_FRAME}",
                            models.len()
                        )));
                    }
                    write_model_states(out.init_models(models.len() as u32), models)?;
                }
            }
        }
        Ok(builder)
    }

    /// Decodes a frame. Unknown union members and enumerants, non-UTF-8 text, a token over
    /// [`MAX_FEED_TOKEN_BYTES`] and a report over [`MAX_MODELS_PER_FRAME`] models are protocol
    /// violations, each checked before the data is copied.
    pub fn from_reader<S: capnp::message::ReaderSegments>(
        reader: TypedReader<S, schema::feed_frame::Owned>,
    ) -> Result<Self, ProtocolError> {
        use schema::feed_frame::Which;
        let root = reader.get()?;
        let which = root
            .which()
            .map_err(|error| violation(format!("unknown FeedFrame discriminant: {error}")))?;
        Ok(match which {
            Which::Open(open) => {
                let open = open?;
                let token = open.get_token()?;
                if token.len() > MAX_FEED_TOKEN_BYTES {
                    return Err(violation(format!(
                        "feed token too long: {} bytes, limit {MAX_FEED_TOKEN_BYTES}",
                        token.len()
                    )));
                }
                Self::Open(FeedOpen {
                    version: open.get_version(),
                    token: protocol_text(token, "feed token")?,
                    relay_replica_id: protocol_text(
                        open.get_relay_replica_id()?,
                        "feed relay replica id",
                    )?,
                })
            }
            Which::Accept(accept) => {
                let accept = accept?;
                Self::Accept(FeedAccept {
                    accepted: accept.get_accepted(),
                    reason: accept
                        .has_reason()
                        .then(|| protocol_text(accept.get_reason()?, "feed accept reason"))
                        .transpose()?,
                    version: accept.get_version(),
                    replica_id: protocol_text(accept.get_replica_id()?, "feed replica id")?,
                    incarnation: nonzero(accept.get_incarnation()),
                    heartbeat_ms: (accept.get_heartbeat_ms() != 0)
                        .then(|| accept.get_heartbeat_ms()),
                })
            }
            Which::Report(report) => {
                let report = report?;
                let mut budget = MAX_MODELS_PER_FRAME;
                Self::Report(FeedReport {
                    sequence: report.get_sequence(),
                    observed_at_unix_ms: nonzero(report.get_observed_at_unix_ms()),
                    models: report
                        .has_models()
                        .then(|| read_model_states(report.get_models()?, &mut budget, "models"))
                        .transpose()?,
                })
            }
        })
    }
}

// D-SG-17 (SRD SEC-L2-08): writers refuse frames that readers would reject.
/// Serializes a feed frame to the bytes written on the feed stream. Fails with
/// [`ProtocolError::ProtocolViolation`] when the frame's segments exceed
/// [`MAX_CONTROL_FRAME_BYTES`].
pub fn encode_feed_frame(frame: &FeedFrame) -> Result<Bytes, ProtocolError> {
    let builder = frame.to_builder()?;
    let segment_words: usize = builder
        .borrow_inner()
        .get_segments_for_output()
        .iter()
        .map(|segment| segment.len() / CAPNP_BYTES_PER_WORD)
        .sum();
    if segment_words * CAPNP_BYTES_PER_WORD > MAX_CONTROL_FRAME_BYTES {
        return Err(violation(format!(
            "{frame} feed frame too large: {} bytes, limit {MAX_CONTROL_FRAME_BYTES}",
            segment_words * CAPNP_BYTES_PER_WORD
        )));
    }
    Ok(Bytes::from(capnp::serialize::write_message_to_words(
        builder.borrow_inner(),
    )))
}

// D-SG-17 (SRD SEC-L2-08): readers reject oversize frames from the segment table.
/// Decodes one feed frame from `bytes`, which must hold exactly one message.
pub fn decode_feed_frame(bytes: &[u8]) -> Result<FeedFrame, ProtocolError> {
    let mut slice = bytes;
    let message = capnp::serialize::read_message(&mut slice, FEED_READER_OPTIONS)?;
    if !slice.is_empty() {
        return Err(violation(format!(
            "trailing bytes after feed frame: {}",
            slice.len()
        )));
    }
    FeedFrame::from_reader(TypedReader::new(message))
}

/// Writes one feed frame. Does not finish the stream.
pub async fn write_feed_frame(
    tx: &mut quinn::SendStream,
    frame: &FeedFrame,
) -> Result<(), ProtocolError> {
    tx.write_chunk(encode_feed_frame(frame)?)
        .await
        .map_err(io_error)
}

/// Reads the next feed frame; `None` when the peer finished the stream cleanly between frames.
/// Frames over [`MAX_CONTROL_FRAME_BYTES`] fail before their segments are allocated.
pub async fn read_feed_frame(
    rx: &mut quinn::RecvStream,
) -> Result<Option<FeedFrame>, ProtocolError> {
    let Some(reader) =
        read_from_stream_with_options::<schema::feed_frame::Owned>(rx, FEED_READER_OPTIONS).await?
    else {
        return Ok(None);
    };
    FeedFrame::from_reader(reader).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::control::{Admission, ModelStats, ModelStatus};

    fn assert_violation<T: fmt::Debug>(result: Result<T, ProtocolError>, expected: &str) {
        match result {
            Err(ProtocolError::ProtocolViolation(message)) => assert!(
                message.contains(expected),
                "expected {expected:?}, got {message:?}"
            ),
            other => panic!("expected protocol violation {expected:?}, got {other:?}"),
        }
    }

    fn every_feed_frame() -> Vec<FeedFrame> {
        vec![
            FeedFrame::Open(FeedOpen {
                version: FEED_PROTOCOL_VERSION,
                token: "relay-token".to_owned(),
                relay_replica_id: "relay-pod-1".to_owned(),
            }),
            FeedFrame::Open(FeedOpen::default()),
            FeedFrame::Accept(FeedAccept {
                accepted: true,
                reason: None,
                version: 1,
                replica_id: "proxy-pod-1".to_owned(),
                incarnation: Some(0xfeed_0001),
                heartbeat_ms: Some(1_000),
            }),
            FeedFrame::Accept(FeedAccept {
                accepted: false,
                reason: Some("not the pool's relay".to_owned()),
                ..FeedAccept::default()
            }),
            FeedFrame::Report(FeedReport {
                sequence: 3,
                observed_at_unix_ms: Some(1_764_720_000_000),
                models: Some(vec![
                    ModelState {
                        model: "model-a".to_owned(),
                        status: Some(ModelStatus::Active),
                        admission: Some(Admission::Open),
                        state_observed_at_unix_ms: Some(1_764_720_000_000),
                        stats: Some(ModelStats {
                            queue_size: Some(2),
                            num_running_queries: Some(5),
                            max_engine_concurrency: Some(64),
                            ..ModelStats::default()
                        }),
                        stats_observed_at_unix_ms: Some(1_764_720_000_000),
                    },
                    ModelState {
                        model: "model-b".to_owned(),
                        ..ModelState::default()
                    },
                ]),
            }),
            // An empty whole report (the proxy serves nothing) and a heartbeat differ.
            FeedFrame::Report(FeedReport {
                sequence: 4,
                observed_at_unix_ms: Some(1),
                models: Some(Vec::new()),
            }),
            FeedFrame::Report(FeedReport {
                sequence: 5,
                observed_at_unix_ms: Some(2),
                models: None,
            }),
        ]
    }

    // D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): every feed frame round-trips, and a heartbeat
    // (models null) stays distinct from an empty whole report.
    #[test]
    fn every_feed_frame_round_trips() {
        for frame in every_feed_frame() {
            let encoded = encode_feed_frame(&frame).unwrap();
            assert_eq!(decode_feed_frame(&encoded).unwrap(), frame, "{frame}");
        }
    }

    // D-PXY-15 (SRD PXY-07): the union's members keep their ordinals (open 0, accept 1,
    // report 2), so a reader built from another copy of the schema agrees.
    #[test]
    fn feed_union_members_are_pinned() {
        for (frame, discriminant) in [
            (FeedFrame::Open(FeedOpen::default()), 0_u16),
            (FeedFrame::Accept(FeedAccept::default()), 1),
            (FeedFrame::Report(FeedReport::default()), 2),
        ] {
            let encoded = encode_feed_frame(&frame).unwrap();
            assert_eq!(u16::from_le_bytes([encoded[16], encoded[17]]), discriminant);
        }
        assert_eq!(FEED_PROTOCOL_VERSION, 1);
    }

    // D-SG-17 (SRD SEC-L2-08): the token and the report's models are bounded on write and on
    // read; D-SEC-10 (SRD SEC-L2-06): the token never shows in `Debug`.
    #[test]
    fn feed_limits_are_enforced_and_the_token_is_redacted() {
        let long = FeedFrame::Open(FeedOpen {
            token: "t".repeat(MAX_FEED_TOKEN_BYTES + 1),
            ..FeedOpen::default()
        });
        assert_violation(encode_feed_frame(&long), "feed token too long");
        let raw = capnp::serialize::write_message_to_words(
            {
                let mut builder = typed_builder::<schema::feed_frame::Owned>();
                builder
                    .get_root()
                    .unwrap()
                    .init_open()
                    .set_token("t".repeat(MAX_FEED_TOKEN_BYTES + 1).as_str());
                builder
            }
            .borrow_inner(),
        );
        assert_violation(decode_feed_frame(&raw), "feed token too long");

        let many = FeedFrame::Report(FeedReport {
            models: Some(vec![ModelState::default(); MAX_MODELS_PER_FRAME + 1]),
            ..FeedReport::default()
        });
        assert_violation(encode_feed_frame(&many), "too many models");
        let raw = capnp::serialize::write_message_to_words(
            {
                let mut builder = typed_builder::<schema::feed_frame::Owned>();
                builder
                    .get_root()
                    .unwrap()
                    .init_report()
                    .init_models((MAX_MODELS_PER_FRAME + 1) as u32);
                builder
            }
            .borrow_inner(),
        );
        assert_violation(decode_feed_frame(&raw), "too many models");

        let rendered = format!(
            "{:?}",
            FeedFrame::Open(FeedOpen {
                token: "secret-token".to_owned(),
                ..FeedOpen::default()
            })
        );
        assert!(!rendered.contains("secret-token"), "{rendered}");
    }
}
