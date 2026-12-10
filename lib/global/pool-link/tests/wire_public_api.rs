// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public API of `dynamo_pool_link::wire` that nvcf's `stargate-protocol` re-exports.
//!
//! Ported from nvcf `stargate-protocol/tests/public_api.rs`, plus a compile-time list of every
//! name the nvcf workspace uses today, so a rename here fails this test instead of nvcf's build
//! (D-API-04, SRD SVC-04).

use bytes::Bytes;
use dynamo_pool_link::wire::ProtocolError;
use dynamo_pool_link::wire::protocol::{
    QuicBody, QuicHeader, QuicMessage, QuicTrailer, write_to_stream,
};
use dynamo_pool_link::wire::stream::RecvStream;

#[test]
fn raw_message_construction_remains_public() {
    let message = QuicMessage::Body(QuicBody {
        content: Bytes::from_static(b"body"),
    });

    assert_eq!(message.to_string(), "Body");
    drop(message.to_builder().expect("public message should build"));
}

#[test]
fn public_header_and_trailer_builders_enforce_entry_limit() {
    const LIMIT: usize = 4096;
    for trailer in [false, true] {
        let message = |len| {
            let entries = vec![("x".to_owned(), "y".to_owned()); len];
            if trailer {
                QuicMessage::Trailer(QuicTrailer { entries })
            } else {
                QuicMessage::Header(QuicHeader { entries })
            }
        };
        assert!(message(LIMIT).to_builder().is_ok());
        let Err(ProtocolError::ProtocolViolation(error)) = message(LIMIT + 1).to_builder() else {
            panic!("entry count above limit must be a protocol violation")
        };
        assert_eq!(error, "too many raw QUIC tunnel headers: 4097");
    }
}

#[allow(dead_code)]
async fn raw_stream_methods_remain_public(send: &mut quinn::SendStream, recv: &mut RecvStream) {
    let message = QuicMessage::Body(QuicBody {
        content: Bytes::new(),
    });
    write_to_stream(send, message.to_builder().unwrap())
        .await
        .unwrap();
    let _ = recv.recv_any().await.unwrap();
}

// D-API-04 (SRD SVC-04): the public API kept from `stargate-protocol`. Every name nvcf's
// Stargate and Pylon import from `stargate_protocol` resolves under `wire` with the same path.
// `pub use dynamo_pool_link::wire::*;` is a source-compatible replacement except for three
// struct literals that must add `..Default::default()` (see the `wire` module docs).
#[allow(unused_imports)]
mod nvcf_names {
    use dynamo_pool_link::wire::common::{
        append_header_entry, append_header_entry_bytes, connection_header_names,
        entries_from_header_map, has_available_engine_slot, header_map_from_entries,
        header_value_to_str, is_hop_by_hop_header, queue_time_delta_ms, valid_last_mean_input_tps,
    };
    use dynamo_pool_link::wire::protocol::{
        QuicBodyOrTrailer, read_body_or_trailer_from_stream, read_from_stream,
        read_header_map_from_stream, write_body_to_stream, write_header_map_to_stream,
        write_trailer_map_to_stream,
    };
    use dynamo_pool_link::wire::tunnel_contract::{
        HEADER_INFERENCE_SERVER_ID, HEADER_INPUT_TOKENS, HEADER_MODEL, HEADER_PRIORITY,
        HEADER_REQUEST_ID, HEADER_REVERSE_AUTH_TOKEN, HEADER_ROUTING_KEY,
        HEADER_STARGATE_ERROR_CODE, HEADER_STARGATE_EXPECTED_QUEUE_MS,
        HEADER_STARGATE_LAST_CLUSTER_ID, HEADER_STARGATE_RETRY_AFTER_MS,
        HEADER_STARGATE_RETRY_REASON, HEADER_STARGATE_RETRYABLE,
        HEADER_STARGATE_UPSTREAM_RETRYABLE, REQUIRED_REQUEST_HEADERS,
        RETRY_REASON_CHAT_USAGE_REWRITE_SATURATED, RETRY_REASON_LOCAL_CONNECT_FAILURE,
        RETRY_REASON_MODEL_GENERATION_UNAVAILABLE, RETRY_REASON_QUEUE_ESTIMATE_MISMATCH,
        RETRY_REASON_UPSTREAM_ADMISSION_REJECTED, RETRY_REASON_UPSTREAM_MODEL_UNREGISTERED,
        RETRY_REASON_UPSTREAM_OVERLOADED, RETRY_REASON_UPSTREAM_UNAVAILABLE,
        WEBTRANSPORT_TUNNEL_PATH, is_internal_control_header,
    };
    use dynamo_pool_link::wire::{
        BackendConnectivity, HTTP3_ALPN, HandshakeAck, HandshakeRequest, ProtocolError,
        RecvBodyFrame, RecvStream, SendStream, StreamStopCode, TunnelTransportProtocol,
        WEBTRANSPORT_BIDI_STREAM_TYPE, WebTransportBidiHeader, WebTransportHttpRequestHead,
        WebTransportHttpResponseHead, finish_webtransport_http_stream, parse_explicit_http_uri,
        read_handshake, read_handshake_ack, read_webtransport_bidi_header,
        read_webtransport_http_body_chunk, read_webtransport_http_request_head,
        read_webtransport_http_response_head, write_handshake, write_handshake_ack,
        write_precomputed_webtransport_bidi_header, write_webtransport_bidi_header,
        write_webtransport_http_body, write_webtransport_http_request_head_after_prefix,
        write_webtransport_http_response_head,
    };
    use dynamo_pool_link::wire::{stream, webtransport, webtransport_http};
}

// D-API-04 (SRD SVC-04): v1 construction sites in nvcf compile against v2 types once they add
// `..Default::default()`, and then decode as a v1 handshake.
#[test]
fn v1_construction_with_defaults_is_legacy() {
    let request = dynamo_pool_link::wire::HandshakeRequest {
        inference_server_id: "pylon-a".to_owned(),
        auth_token: None,
        ..Default::default()
    };
    assert!(request.is_legacy());
    let ack = dynamo_pool_link::wire::HandshakeAck {
        accepted: true,
        reason: String::new(),
        ..Default::default()
    };
    assert!(ack.is_legacy());
}

// D-API-04 (SRD SVC-04), D-API-05 (SRD DSC-11, PRL-01), D-PRL-09 (SRD PRL-01): the version gate.
// This build speaks 4 (the separate relay) and the legacy 1 (PSA-13), and refuses 2 and 3 (the
// embedded relay role, removed); an acceptor selects the lower of the two sides; `drain` and
// `poolState` go only to version 4 streams.
#[test]
fn protocol_versions_and_the_relay_gate() {
    use dynamo_pool_link::wire::{
        DRAIN_PROTOCOL_VERSION, LEGACY_PROTOCOL_VERSION, MIN_SUPPORTED_PROTOCOL_VERSION,
        PROTOCOL_VERSION, RELAY_PROTOCOL_VERSION, is_supported_protocol_version,
        negotiate_protocol_version,
    };
    assert_eq!(PROTOCOL_VERSION, 4);
    assert_eq!(RELAY_PROTOCOL_VERSION, 4);
    assert_eq!(MIN_SUPPORTED_PROTOCOL_VERSION, RELAY_PROTOCOL_VERSION);
    assert_eq!(LEGACY_PROTOCOL_VERSION, 1);
    assert_eq!(DRAIN_PROTOCOL_VERSION, 3);
    for (offered, selected) in [
        (0, Some(1)),
        (1, Some(1)),
        (2, None),
        (3, None),
        (4, Some(4)),
        (7, Some(4)),
    ] {
        assert_eq!(
            negotiate_protocol_version(offered),
            selected,
            "offered {offered}"
        );
    }
    for version in [0, 1, 4] {
        assert!(is_supported_protocol_version(version), "{version}");
    }
    for version in [2, 3, 5] {
        assert!(!is_supported_protocol_version(version), "{version}");
    }
    const { assert!(RELAY_PROTOCOL_VERSION >= DRAIN_PROTOCOL_VERSION) };
    let relay_stream = |offered| {
        negotiate_protocol_version(offered).is_some_and(|version| version >= RELAY_PROTOCOL_VERSION)
    };
    assert!(!relay_stream(0) && !relay_stream(1) && !relay_stream(3));
    assert!(relay_stream(4) && relay_stream(5));
}

// D-PRL-09 (SRD PRL-03, PRL-04), D-PRL-03 (SRD PRL-03): the names nvcf's Stargate uses to read a
// relay's pool state and to answer a hello with `joined`, resolvable from the public paths.
#[allow(unused_imports, dead_code)]
mod relay_names {
    use dynamo_pool_link::wire::RELAY_PROTOCOL_VERSION;
    use dynamo_pool_link::wire::control::{
        Ack, ControlFrame, MAX_POOL_PROXIES, MAX_PROXY_STATES_PER_FRAME,
        MAX_STATE_ENTRIES_PER_FRAME, PoolModelState, PoolState, ProxyState, RoleState,
    };

    fn joined(accepted_revision: u64) -> ControlFrame {
        ControlFrame::Ack(Ack {
            accepted_revision,
            rejected_reason: None,
            joined: true,
        })
    }
}

// D-SG-23 (SRD MDL-07, DSC-11), D-API-05 (SRD DSC-11): the names nvcf's Stargate uses to send the
// pool's drain (slice B2), resolvable from the public paths.
#[allow(unused_imports)]
mod drain_names {
    use dynamo_pool_link::wire::DRAIN_PROTOCOL_VERSION;
    use dynamo_pool_link::wire::control::{ControlFrame, Drain, MAX_DRAIN_NAMES};

    #[allow(dead_code)]
    fn frame(deadline_unix_ms: u64, names: Vec<String>) -> ControlFrame {
        ControlFrame::Drain(Drain::in_force(deadline_unix_ms, names))
    }
}
