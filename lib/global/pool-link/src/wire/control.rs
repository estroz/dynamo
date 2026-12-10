// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control-stream frames (SDD 3.8, D-API-05; SRD PRL-01, PRL-03, DSC-04, DSC-07, DSC-11, DSC-12).
//!
//! The control stream is the first bidirectional stream a pool relay replica opens after a
//! handshake that negotiated protocol version 4 (SDD 3.6, D-PRL-09); pool proxies open none, and
//! their tunnels carry requests only. It is framed like request streams: a sequence of Cap'n
//! Proto messages, each one [`ControlFrame`]. The relay sends [`PoolHello`] first and on any change
//! of its announcement (D-PRL-01), then [`PoolState`]s, change-driven with a heartbeat and a
//! periodic full refresh (D-PRL-03, D-PRL-09), and [`Withdraw`] when its pool declaration is
//! deleted (D-PRL-02). Stargate answers with [`Ack`] (with [`Ack::joined`] on a hello that admitted
//! a member it held no state for), sends [`Drain`] with the pool's drain (D-SG-23), and, on
//! shutdown, [`GoAway`] (D-SG-21). Membership rules are in SDD 3.3, D-SG-08. Incarnations are
//! ordered (`wire` module docs, "Incarnation"): Stargate keeps the highest it has seen per replica
//! ID and drops frames from lower ones. [`PoolHello`] must carry a replica ID and a non-zero
//! incarnation.
//!
//! In protocol versions 2 and 3 every pool proxy replica ran the relay role and published its
//! own share with [`StateUpdate`]. Version 4 replaces it with [`PoolState`]; [`StateUpdate`] stays
//! in the codec so frames of older writers decode, and no version 4 writer sends it.
//!
//! This module defines the frames and their codec only. The relay that sends them
//! (`crate::relay`, D-PRL-01..04, D-PRL-09) and the Stargate acceptor that consumes them live
//! elsewhere; the pool state type (`crate::state`, D-PRL-08) maps to and from [`ModelState`].
//!
//! Size limits (SRD SEC-L2-08, D-SG-17), both checked by readers before the data they bound is
//! allocated, and by writers before sending:
//!
//! - every frame is at most [`MAX_CONTROL_FRAME_BYTES`] of Cap'n Proto segments, checked from the
//!   segment table (not the 1 GB request-stream limit);
//! - every list has an element limit ([`MAX_MODELS_PER_FRAME`], [`MAX_FEATURES`],
//!   [`MAX_CONNECTED_STARGATES`], [`MAX_METADATA_ENTRIES_PER_MODEL`], [`MAX_PRIORITIES`],
//!   [`MAX_STATS_LABELS`], [`MAX_DRAIN_NAMES`], [`MAX_POOL_PROXIES`],
//!   [`MAX_PROXY_STATES_PER_FRAME`], [`MAX_ROLES_PER_MODEL`]), checked from the list pointer before
//!   any element is read; a [`PoolState`] also bounds its model entries across all its lists
//!   ([`MAX_STATE_ENTRIES_PER_FRAME`]); drain names, which proxies log, also have a length limit
//!   ([`MAX_DRAIN_NAME_BYTES`]), checked before any is copied.
//!
//! The byte cap alone does not bound decoded memory: a list of zero-sized structs costs no bytes
//! and one traversal word per element, so a 56-byte frame can declare 32,000 models. With the
//! element limits, and the traversal limit of one word per element across all lists, a decoded
//! frame stays under about 2 MiB.
//!
//! Freshness (D-SG-07, D-PRL-03, SEL-04). For [`StateUpdate`], the observation time that governs a
//! value's freshness is, in order: the group's own time in [`ModelState`]
//! (`state_observed_at_unix_ms` for status and admission, `stats_observed_at_unix_ms` for stats)
//! when present; else the update's [`StateUpdate::observed_at_unix_ms`]; else the time Stargate
//! received the update. Every update, including an empty one (a heartbeat), also confirms that all
//! values this replica incarnation reported earlier and did not list are still current as of the
//! update's observation time, so they refresh to it. [`PoolState`] has no such implicit refresh:
//! each entry carries its own times ([`ProxyState::observed_at_unix_ms`], which a later entry for
//! the same proxy replica advances; [`PoolModelState`]'s status and total times; [`RoleState`]'s),
//! because a relay's heartbeat says nothing about whether a proxy or an engine still reports.
//! [`ModelStats::stats_observed_at_unix_ms`] (protobuf field 15) is the engine-reported time,
//! carried for compatibility; it does not govern freshness.
//!
//! Absent means unknown (SRD SEL-04): every optional value decodes to `None`, never to zero.
//!
//! Design notes:
//! - "Per-model metadata" in D-API-05 is not specified further; [`ModelAnnouncement::metadata`]
//!   is a free-form string map until the SDD names its keys.
//! - D-PRL-03 says heartbeats "carry changed values or nothing". This codec makes the unit of
//!   change one model ([`StateUpdate`]) or one proxy replica ([`PoolState`]): each entry replaces
//!   its subject's state as a whole, subjects not listed are unchanged, and an empty update is a
//!   heartbeat. Per-field deltas would make "absent" ambiguous between "unchanged" and "unknown",
//!   which SEL-04 forbids.
//! - Design note (D-PRL-04, D-PRL-09): a [`ProxyState`] carries the proxy replica's whole state
//!   rather than per-model deltas, so Stargate takes each proxy replica's state whole from one
//!   relay entry and never mixes fields across relay replicas (D-PRL-04). A pool's proxies serve
//!   few models each, so the cost is small; [`ProxyState::models`] `None` (null on the wire)
//!   refreshes the time alone.
//! - D-API-05 shows `withdraw` and `tokenRefresh` as `Text`; they are structs here so they can
//!   gain fields compatibly.
//!
//! # Drains (protocol version 3; SDD 3.4, D-SG-23; SDD 3.5, D-PXY-06)
//!
//! Drains are managed top-down (SDD 0.62): Stargate holds each pool's drain from the L2 control
//! plane and enforces it whatever the pool reports, and tells every control stream of the pool
//! (from version 4 the relay's) with [`ControlFrame::Drain`]: when the pool's control stream
//! opens, and whenever the pool's drain changes (state or deadline). Stargate sends it only on a
//! stream that negotiated [`crate::wire::DRAIN_PROTOCOL_VERSION`] (3) or later (schema rule 4).
//! The relay acknowledges nothing: `ack` answers sender frames only, and a relay never sends
//! `drain` (Stargate treats one as a protocol violation).
//!
//! Deprecated since version 3: [`PoolHello::desired_state`], [`PoolHello::drain_deadline_unix_ms`]
//! and [`DesiredState`], the bottom-up path in which the pool declaration's desired state was
//! announced (D-PRL-06, retired). They stay in the schema and in this codec, so frames from older
//! writers decode, but writers leave them `None` (on the wire `unknown` and 0) and Stargate
//! ignores them.
//!
//! # Pool state (protocol version 4; SDD 3.6, D-PRL-09, D-PRL-04)
//!
//! [`ControlFrame::PoolState`] is the relay's publication: the pool's state keyed by proxy replica
//! ID ([`ProxyState`], from each proxy's feed, D-PXY-15), the expected proxy replicas
//! ([`PoolState::roster`]), and per model the pool-level status, the pool total (complete or
//! absent) and, for disaggregated pools, the engine state per role ([`PoolModelState`],
//! [`RoleState`]). Stargate sends version 4 frames only on a stream that negotiated
//! [`crate::wire::RELAY_PROTOCOL_VERSION`], and a relay writes `poolState` only there.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bytes::Bytes;
use capnp::message::{TypedBuilder, TypedReader};

use crate::wire::ProtocolError;
use crate::wire::pool_link_capnp as schema;
use crate::wire::protocol::{
    io_error, protocol_text, read_from_stream_with_options, typed_builder,
};

// D-SG-17 (SRD SEC-L2-08): per-message-type cap for control frames.
/// Largest control frame accepted or sent, in bytes of Cap'n Proto segments (256 KiB).
///
/// Sized for a `poolHello` or full `stateUpdate` of a pool serving a few hundred models with
/// stats; one model's full state is under 1 KiB. A frame over the cap fails with
/// [`ProtocolError::ProtocolViolation`] on write and a [`ProtocolError::Capnp`] error
/// ("Message is too large") on read, before the reader allocates the frame's segments. This cap
/// bounds the received bytes only; the list limits below bound decoded memory.
pub const MAX_CONTROL_FRAME_BYTES: usize = 256 * 1024;

// D-SG-17 (SRD SEC-L2-08): per-list element limits; together with the traversal limit they bound
// decoded memory, which the byte cap alone does not.
/// Most models in one [`PoolHello`] or [`StateUpdate`]. Larger pools than this are not expected
/// in the POC scale envelope (D-PERF-02); raise it with the frame cap if they appear.
pub const MAX_MODELS_PER_FRAME: usize = 1024;
/// Most feature names in one [`PoolHello`]. The `names` registry has a few dozen.
pub const MAX_FEATURES: usize = 256;
/// Most Stargate replica IDs in [`PoolHello::connected_stargates`] (every replica in every
/// region).
pub const MAX_CONNECTED_STARGATES: usize = 256;
/// Most metadata entries per [`ModelAnnouncement`].
pub const MAX_METADATA_ENTRIES_PER_MODEL: usize = 64;
/// Most entries in [`ModelStats::queue_time_estimate_ms_by_priority`].
pub const MAX_PRIORITIES: usize = 64;
/// Most labels in [`ModelStats::stats_capabilities`] and in [`ModelStats::stats_sources`].
pub const MAX_STATS_LABELS: usize = 64;
/// Most drain entry names in one [`Drain`] (64). The names are for logs only; a writer with more
/// matching entries sends the first 64 in sorted order ([`Drain::in_force`] does).
pub const MAX_DRAIN_NAMES: usize = 64;
// D-SG-17 (SRD SEC-L2-08), D-SG-23 (SRD MDL-07, DSC-11): drain names stay small enough to log.
/// Longest drain entry name in one [`Drain`], in bytes of UTF-8 (253): the longest Kubernetes
/// ConfigMap key. A drain's name is its key in the drain ConfigMap without `.yaml` (D-SG-23), so a
/// real name is shorter. Checked on write and on read, so a proxy logs at most
/// [`MAX_DRAIN_NAMES`] x 253 bytes of names per drain change.
pub const MAX_DRAIN_NAME_BYTES: usize = 253;

// D-SG-17 (SRD SEC-L2-08), D-PRL-09 (SRD PRL-04): the relay's pool state stays bounded.
/// Most proxy replica IDs in [`PoolState::roster`] (1024): every proxy replica of one pool.
pub const MAX_POOL_PROXIES: usize = 1024;
/// Most [`ProxyState`] entries in one [`PoolState`] (256). A relay with more changed proxy
/// replicas sends them in several frames.
pub const MAX_PROXY_STATES_PER_FRAME: usize = 256;
/// Most [`RoleState`] entries per [`PoolModelState`] (8); a disaggregated pool has two roles.
pub const MAX_ROLES_PER_MODEL: usize = 8;
/// Most model entries in one [`PoolState`], across every list: the proxies' [`ModelState`]s,
/// the [`PoolModelState`]s and their [`RoleState`]s together (1024, as [`MAX_MODELS_PER_FRAME`]).
/// Checked before each list is decoded.
pub const MAX_STATE_ENTRIES_PER_FRAME: usize = 1024;

const CAPNP_BYTES_PER_WORD: usize = 8;

const CONTROL_READER_OPTIONS: capnp::message::ReaderOptions = capnp::message::ReaderOptions {
    traversal_limit_in_words: Some(MAX_CONTROL_FRAME_BYTES / CAPNP_BYTES_PER_WORD),
    nesting_limit: 16,
};

/// Weight values above this are invalid (D-SG-25: 0 to 100 percent).
pub const MAX_POOL_WEIGHT: u8 = 100;

const PRESENCE_WEIGHT: u8 = 1;

// D-API-05 (SRD PRL-01, PRL-03, DSC-04, DSC-07, DSC-11, DSC-12): the control-stream union.
/// One control-stream frame. See the module docs for who sends which variant.
#[derive(Debug, Clone, PartialEq)]
pub enum ControlFrame {
    /// Proxy to Stargate: the pool's announcement (D-PRL-01).
    PoolHello(PoolHello),
    /// Proxy to Stargate: per-model state (D-PRL-03).
    StateUpdate(StateUpdate),
    /// Proxy to Stargate: end membership now (D-PRL-02, D-SG-08).
    Withdraw(Withdraw),
    /// Proxy to Stargate: a fresh pool token before the current one expires.
    TokenRefresh(TokenRefresh),
    /// Stargate to proxy: accepted revision or rejection reason.
    Ack(Ack),
    /// Stargate to proxy: Stargate is draining (D-SG-21).
    GoAway(GoAway),
    /// Stargate to proxy: the pool's drain (D-SG-23). Protocol version 3 and later only
    /// ([`crate::wire::DRAIN_PROTOCOL_VERSION`]); not acknowledged.
    Drain(Drain),
    /// Relay to Stargate: the pool's state keyed by proxy replica (D-PRL-09). Protocol version 4
    /// and later only ([`crate::wire::RELAY_PROTOCOL_VERSION`]).
    PoolState(PoolState),
}

impl fmt::Display for ControlFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::PoolHello(_) => "PoolHello",
            Self::StateUpdate(_) => "StateUpdate",
            Self::Withdraw(_) => "Withdraw",
            Self::TokenRefresh(_) => "TokenRefresh",
            Self::Ack(_) => "Ack",
            Self::GoAway(_) => "GoAway",
            Self::Drain(_) => "Drain",
            Self::PoolState(_) => "PoolState",
        })
    }
}

/// Deprecated since protocol version 3: the pool's desired state, as older proxies announced it
/// from their pool declaration in [`PoolHello::desired_state`].
///
/// Drains are managed top-down now (SDD 3.4, D-SG-23): Stargate takes a pool's drain from the L2
/// control plane, ignores this value, and tells the proxy with [`ControlFrame::Drain`]. Kept, as
/// the schema keeps `enum DesiredState`, so hellos from older writers still decode; writers do not
/// set it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesiredState {
    /// Take new and continuing conversations.
    Active,
    /// Take no new conversations; continuing turns until the drain deadline.
    Draining,
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): the announcement; D-SG-08 (SRD DSC-07): incarnation and
// revision; D-DSC-05 (SRD DSC-05, OBS-11): connected Stargate replicas.
/// The pool's announcement, sent first on the control stream and again on any change (DSC-14).
/// Each hello replaces everything earlier hellos of the same incarnation said.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolHello {
    /// Pool proxy replica ID (pod UID); same value as the handshake's `replica_id`.
    pub replica_id: String,
    /// Replica incarnation (random, non-zero, chosen at process start).
    pub incarnation: u64,
    /// Revision within the incarnation, shared with [`StateUpdate::revision`]; increases with
    /// every frame that changes state. Stargate tracks revisions per control stream, so a proxy
    /// that reconnects starts its new stream with a `PoolHello` and a full `StateUpdate`.
    pub revision: u64,
    /// Backend kind name from pool-link `names` (D-PRL-07).
    pub backend_kind: String,
    /// Feature names from pool-link `names` that every replica of the pool supports (D-SG-24).
    pub features: Vec<String>,
    /// Routing key of the pool; `None` when it has none.
    pub routing_key: Option<String>,
    /// Models the pool serves.
    pub models: Vec<ModelAnnouncement>,
    /// Deprecated since protocol version 3 (D-SG-23; D-PRL-06 retired): writers leave it `None`
    /// (on the wire `unknown`) and Stargate ignores it. Decoded only so hellos from older
    /// writers, which announced the pool declaration's desired state here, still read.
    pub desired_state: Option<DesiredState>,
    /// Deprecated since protocol version 3, with [`Self::desired_state`]: writers leave it `None`
    /// (on the wire 0) and Stargate ignores it. Older writers sent the declaration's drain
    /// deadline here, Unix milliseconds.
    pub drain_deadline_unix_ms: Option<u64>,
    /// Ramp weight in percent, 0 to [`MAX_POOL_WEIGHT`] (D-SG-25); `None` means unknown, which
    /// Stargate treats as 100.
    pub weight: Option<u8>,
    /// IDs of the Stargate replicas this proxy replica holds tunnels to.
    pub connected_stargates: Vec<String>,
    /// Generation of the pool declaration announced (D-PRL-02), at least 1; `None` when the
    /// declaration carries none (written as 0). Stargate refuses an announcement at or below
    /// the generation of a `withdraw` it holds a tombstone for.
    pub declaration_generation: Option<u64>,
}

/// One model in a [`PoolHello`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelAnnouncement {
    /// Model name as clients request it.
    pub name: String,
    /// Per-model attributes, in order. Keys are free-form until the SDD names them.
    pub metadata: Vec<(String, String)>,
}

// D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): state publication; D-SG-07 (SRD SEL-04, PRL-04,
// RES-09): the observation time that keeps unchanged values fresh.
/// Per-model state. Each [`ModelState`] replaces that model's state; models not listed are
/// unchanged and stay current as of [`Self::observed_at_unix_ms`]. An update with no models is
/// a heartbeat that only renews freshness. See the module docs, "Freshness".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StateUpdate {
    /// Revision within the incarnation; Stargate acks the highest it applied. A heartbeat (no
    /// models) may repeat the current revision; any other frame that is not newer is acked
    /// without being applied.
    pub revision: u64,
    /// Changed models, at most [`MAX_MODELS_PER_FRAME`].
    pub models: Vec<ModelState>,
    /// When the sender sampled this update, Unix milliseconds. Refreshes every value this
    /// replica incarnation reported earlier and did not list here. `None`: the reader uses its
    /// receipt time.
    pub observed_at_unix_ms: Option<u64>,
}

impl StateUpdate {
    // D-SG-07 (SRD SEL-04): which observation time governs freshness.
    /// Observation time that governs the freshness of `entry`'s status and admission: its own
    /// time, else this update's, else `None` (use the receipt time).
    pub fn state_observed_at(&self, entry: &ModelState) -> Option<u64> {
        entry.state_observed_at_unix_ms.or(self.observed_at_unix_ms)
    }

    /// Observation time that governs the freshness of `entry`'s stats: its own time, else this
    /// update's, else `None` (use the receipt time).
    pub fn stats_observed_at(&self, entry: &ModelState) -> Option<u64> {
        entry.stats_observed_at_unix_ms.or(self.observed_at_unix_ms)
    }
}

/// Serving status of a model in a pool, as in Stargate's `InferenceServerStatus` plus draining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    /// Serving.
    Active,
    /// Registered but not serving.
    Inactive,
    /// Serving only continuing turns until its drain deadline (D-SG-23).
    Draining,
}

/// Admission state of a model in a pool (D-SG-12 uses it for first-turn placement).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Accepting new conversations and continuing turns.
    Open,
    /// Not accepting new conversations; continuing turns still admitted.
    NewFull,
    /// Not accepting any request.
    HardFull,
}

/// State of one model. Every field but `model` may be unknown (`None`); the two observation
/// times give each group its age (PRL-03), and `None` there means the age is unknown.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelState {
    /// Model name, as announced in [`PoolHello::models`].
    pub model: String,
    /// Serving status; `None` when unknown.
    pub status: Option<ModelStatus>,
    /// Admission state; `None` when unknown.
    pub admission: Option<Admission>,
    /// When `status` and `admission` were observed by the proxy, Unix milliseconds. Governs
    /// their freshness when present ([`StateUpdate::state_observed_at`]).
    pub state_observed_at_unix_ms: Option<u64>,
    /// Stats; `None` when no stats are known.
    pub stats: Option<ModelStats>,
    /// When the proxy collected `stats`, Unix milliseconds. Governs their freshness when
    /// present ([`StateUpdate::stats_observed_at`]); the engine's own time inside
    /// [`ModelStats::stats_observed_at_unix_ms`] does not.
    pub stats_observed_at_unix_ms: Option<u64>,
}

// D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): wire mirror of Stargate's ModelStats with
// presence per field, so absent decodes as unknown, never as zero.
/// Stats of one model in one pool proxy replica: the field set, names, units and meaning of
/// Stargate's protobuf `ModelStats` fields 1 to 18, each optional. On the wire, field N has
/// ordinal N and bit N of the presence mask says whether it is known.
///
/// Note that this mirrors protobuf meaning, including its own conventions: for example a known
/// `max_engine_concurrency` of 0 still means "the engine did not report it" to Stargate's
/// existing algorithms. The `state` module owns mapping to and from the pool state type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelStats {
    /// 1: sticky last valid mean input tokens per second.
    pub last_mean_input_tps: Option<f64>,
    /// 2: output tokens per second.
    pub output_tps: Option<f64>,
    /// 3: live requests that have not produced first output yet.
    pub queue_size: Option<u64>,
    /// 4: prompt tokens of queued requests.
    pub queued_input_size: Option<u64>,
    /// 5: maximum observed output tokens per second.
    pub max_output_tps: Option<f64>,
    /// 6: KV cache capacity, tokens.
    pub kv_cache_capacity_tokens: Option<u64>,
    /// 7: KV cache used, tokens.
    pub kv_cache_used_tokens: Option<u64>,
    /// 8: KV cache free, tokens.
    pub kv_cache_free_tokens: Option<u64>,
    /// 9: requests currently handled.
    pub num_running_queries: Option<u64>,
    /// 10: scheduler concurrency capacity.
    pub max_engine_concurrency: Option<u64>,
    /// 11: sum of input tokens across handled requests.
    pub total_query_input_size: Option<u64>,
    /// 12: queue-time estimates in milliseconds keyed by request priority.
    pub queue_time_estimate_ms_by_priority: Option<BTreeMap<u32, u64>>,
    /// 13: live requests in input/prefill processing.
    pub input_processing_queries: Option<u64>,
    /// 14: live requests in output/decode generation.
    pub output_generation_queries: Option<u64>,
    /// 15: engine-reported observation time, Unix milliseconds. Informational, copied from the
    /// protobuf; freshness uses [`ModelState::stats_observed_at_unix_ms`].
    pub stats_observed_at_unix_ms: Option<u64>,
    /// 16: sticky capability labels.
    pub stats_capabilities: Option<Vec<String>>,
    /// 17: sticky source labels.
    pub stats_sources: Option<Vec<String>>,
    /// 18: greatest max-eligible mean input tokens per second.
    pub max_input_tps: Option<f64>,
}

/// Ends the pool's membership at once (D-SG-08, D-PRL-02).
///
/// Send it only when the pool declaration is deleted. It removes the whole pool from Stargate's view,
/// including every other replica's routes, so a single replica's shutdown must not send it: that
/// replica reports its models as draining, finishes in-flight work and closes its control stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Withdraw {
    /// Human-readable reason, for logs and the operator API.
    pub reason: String,
    /// Generation of the deleted declaration (D-PRL-02), at least 1; `None` when it carried
    /// none (written as 0). Stargate tombstones the pool at this generation.
    pub declaration_generation: Option<u64>,
}

/// A fresh pool token, sent before the current one expires (D-SEC-03).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct TokenRefresh {
    /// The new bearer token. Redacted from `Debug` output.
    pub token: String,
}

impl fmt::Debug for TokenRefresh {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TokenRefresh")
            .field("token", &"<redacted>")
            .finish()
    }
}

/// Stargate's answer to a sender frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ack {
    /// Highest revision Stargate applied on this control stream from the replica's current
    /// incarnation.
    pub accepted_revision: u64,
    /// `None` when accepted; otherwise why the frame was rejected.
    pub rejected_reason: Option<String>,
    // D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): Q-12, the lost-state fix on re-admission.
    /// Protocol version 4: on the ack of an accepted `poolHello`, Stargate admitted a member it
    /// held no state for (a new member, or one it had dropped and admitted again at the same
    /// generation). The sender then sends its full state at once. `false` on every other ack,
    /// and from older writers (additive: a reader that ignores it behaves as before).
    pub joined: bool,
}

// D-SG-21 (SRD RES-08, DSC-03, SVC-03): Stargate drain notice.
/// Stargate is shutting down: keep serving in-flight streams until the deadline and dial the
/// rest of the discovered replicas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoAway {
    /// Human-readable reason, for logs.
    pub reason: String,
    /// Drain deadline, Unix milliseconds; `None` when not given.
    pub drain_deadline_unix_ms: Option<u64>,
}

// D-SG-23 (SRD MDL-07, DSC-11, UC-3), D-API-05 (SRD DSC-11): the pool's drain, sent top-down.
/// The pool's drain as the sending Stargate replica enforces it: draining or not, the deadline,
/// and the names of the drain entries that select the pool. Stargate sends it when the pool's
/// control stream opens and whenever the pool's drain changes (state or deadline), only on
/// tunnels that negotiated [`crate::wire::DRAIN_PROTOCOL_VERSION`] or later. Each frame replaces
/// the previous one of the same control stream.
///
/// While a pool drains, Stargate places no new conversations on it and keeps sending its
/// continuing turns until the deadline (D-SG-23). The proxy reports its models as draining to
/// that Stargate replica and keeps admitting what reaches it (D-PXY-06).
///
/// Invariants: a drain that is not in force carries no deadline; a deadline is never 0 (0 on the
/// wire means none); at most [`MAX_DRAIN_NAMES`] names of at most [`MAX_DRAIN_NAME_BYTES`] each.
/// The writer refuses a frame that breaks any of them. The reader rejects too many or too long
/// names, but reads a deadline on a drain that is not in force as none (see
/// [`ControlFrame::from_reader`]). Build one with [`Self::in_force`], or [`Default`] for no drain.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Drain {
    /// Whether the pool drains. `false`: no drain applies (one ended, or none ever did).
    pub draining: bool,
    /// When continuing turns stop reaching the pool, Unix milliseconds; at or before the
    /// reader's clock means at once (the eject case). `None` when not draining, or when a writer
    /// sent none.
    pub deadline_unix_ms: Option<u64>,
    /// Names of the drain entries that select the pool, for logs. Free-form; at most
    /// [`MAX_DRAIN_NAMES`], each at most [`MAX_DRAIN_NAME_BYTES`].
    pub names: Vec<String>,
}

impl Drain {
    /// A drain in force until `deadline_unix_ms` (Unix milliseconds; a deadline of 0, long past
    /// like any deadline before now, is sent as 1, since 0 on the wire means none), naming
    /// `names`: each cut to [`MAX_DRAIN_NAME_BYTES`] on a character boundary, then sorted,
    /// without duplicates, and only the first [`MAX_DRAIN_NAMES`] kept, so the frame always fits
    /// its limits.
    pub fn in_force<I, S>(deadline_unix_ms: u64, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let names: BTreeSet<String> = names
            .into_iter()
            .map(|name| {
                let mut name: String = name.into();
                if name.len() > MAX_DRAIN_NAME_BYTES {
                    let end = (0..=MAX_DRAIN_NAME_BYTES)
                        .rev()
                        .find(|end| name.is_char_boundary(*end))
                        .unwrap_or(0);
                    name.truncate(end);
                }
                name
            })
            .collect();
        Self {
            draining: true,
            deadline_unix_ms: Some(deadline_unix_ms.max(1)),
            names: names.into_iter().take(MAX_DRAIN_NAMES).collect(),
        }
    }

    /// The writer's check of the deadline invariants of the type docs.
    fn check_deadline(draining: bool, deadline_unix_ms: Option<u64>) -> Result<(), ProtocolError> {
        match (draining, deadline_unix_ms) {
            (_, Some(0)) => Err(violation(
                "drain deadline 0: 0 means none, a deadline is at least 1",
            )),
            (false, Some(_)) => Err(violation("drain deadline without a drain in force")),
            _ => Ok(()),
        }
    }
}

// D-SG-17 (SRD SEC-L2-08): a per-element byte limit, for lists whose elements are logged.
/// Checks that every value is at most `max_bytes` long.
fn check_text_lengths(
    values: impl IntoIterator<Item = usize>,
    max_bytes: usize,
    label: &str,
) -> Result<(), ProtocolError> {
    match values.into_iter().find(|len| *len > max_bytes) {
        Some(len) => Err(violation(format!(
            "{label} too long in control frame: {len} bytes, limit {max_bytes}"
        ))),
        None => Ok(()),
    }
}

fn violation(message: impl Into<String>) -> ProtocolError {
    ProtocolError::ProtocolViolation(message.into())
}

fn nonzero(value: u64) -> Option<u64> {
    (value != 0).then_some(value)
}

// D-SG-17 (SRD SEC-L2-08): every list length is checked against its limit, on write and on
// read before any element is decoded or any vector is allocated.
/// Checks a list length against its limit and returns it as a Cap'n Proto list length.
fn list_len(len: usize, max: usize, label: &str) -> Result<u32, ProtocolError> {
    if len > max {
        return Err(violation(format!(
            "too many {label} in control frame: {len}, limit {max}"
        )));
    }
    // Every limit is far below u32::MAX.
    Ok(len as u32)
}

/// Index into a list whose length already passed [`list_len`].
fn list_index(index: usize) -> u32 {
    index as u32
}

fn text_list(
    list: capnp::text_list::Reader<'_>,
    max: usize,
    label: &str,
) -> Result<Vec<String>, ProtocolError> {
    list_len(list.len() as usize, max, label)?;
    list.iter()
        .map(|text| protocol_text(text?, label))
        .collect()
}

fn init_text_list<'a>(
    list: impl FnOnce(u32) -> capnp::text_list::Builder<'a>,
    values: &[String],
    max: usize,
    label: &str,
) -> Result<(), ProtocolError> {
    let mut list = list(list_len(values.len(), max, label)?);
    for (index, value) in values.iter().enumerate() {
        list.set(list_index(index), value);
    }
    Ok(())
}

// D-SG-08 (SRD DSC-07, PRL-02): announcements must identify replica and incarnation.
fn check_replica_identity(replica_id: &str, incarnation: u64) -> Result<(), ProtocolError> {
    if replica_id.is_empty() {
        return Err(violation("pool hello without replica_id"));
    }
    if incarnation == 0 {
        return Err(violation("pool hello with incarnation 0"));
    }
    Ok(())
}

impl ControlFrame {
    /// Builds the Cap'n Proto message for this frame. Fails on values the schema cannot carry
    /// meaningfully (weight over 100, a generation or drain deadline of 0, a drain deadline
    /// without a drain) and on lists over their limit. Does not check the size cap;
    /// [`encode_control_frame`] does.
    pub fn to_builder(&self) -> Result<TypedBuilder<schema::control_frame::Owned>, ProtocolError> {
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        let root = builder.get_root()?;
        match self {
            Self::PoolHello(hello) => hello.write(root.init_pool_hello())?,
            Self::StateUpdate(update) => update.write(root.init_state_update())?,
            Self::Withdraw(withdraw) => {
                let mut out = root.init_withdraw();
                out.set_reason(&withdraw.reason);
                out.set_declaration_generation(write_generation(withdraw.declaration_generation)?);
            }
            Self::TokenRefresh(refresh) => root.init_token_refresh().set_token(&refresh.token),
            Self::Ack(ack) => {
                let mut out = root.init_ack();
                out.set_accepted_revision(ack.accepted_revision);
                if let Some(reason) = &ack.rejected_reason {
                    out.set_rejected_reason(reason);
                }
                out.set_joined(ack.joined);
            }
            Self::GoAway(go_away) => {
                let mut out = root.init_go_away();
                out.set_reason(&go_away.reason);
                out.set_drain_deadline_unix_ms(go_away.drain_deadline_unix_ms.unwrap_or(0));
            }
            // D-SG-23 (SRD MDL-07, DSC-11): the pool's drain, checked before it is written: the
            // writer is strict, so no reader has to forgive it.
            Self::Drain(drain) => {
                Drain::check_deadline(drain.draining, drain.deadline_unix_ms)?;
                check_text_lengths(
                    drain.names.iter().map(String::len),
                    MAX_DRAIN_NAME_BYTES,
                    "drain name",
                )?;
                let mut out = root.init_drain();
                out.set_draining(drain.draining);
                out.set_deadline_unix_ms(drain.deadline_unix_ms.unwrap_or(0));
                init_text_list(
                    |len| out.reborrow().init_names(len),
                    &drain.names,
                    MAX_DRAIN_NAMES,
                    "drain names",
                )?;
            }
            Self::PoolState(state) => state.write(root.init_pool_state())?,
        }
        Ok(builder)
    }

    /// Decodes a frame. Unknown union members and enumerants (from a newer writer that broke
    /// rule 3 of the module docs) are protocol violations, as is non-UTF-8 text. One harmless
    /// inconsistency is forgiven rather than ending the stream: a deadline on a [`Drain`] that is
    /// not in force is read as none.
    pub fn from_reader<S: capnp::message::ReaderSegments>(
        reader: TypedReader<S, schema::control_frame::Owned>,
    ) -> Result<Self, ProtocolError> {
        use schema::control_frame::Which;
        let root = reader.get()?;
        let which = root
            .which()
            .map_err(|error| violation(format!("unknown ControlFrame discriminant: {error}")))?;
        Ok(match which {
            Which::PoolHello(hello) => Self::PoolHello(PoolHello::read(hello?)?),
            Which::StateUpdate(update) => Self::StateUpdate(StateUpdate::read(update?)?),
            Which::Withdraw(withdraw) => {
                let withdraw = withdraw?;
                Self::Withdraw(Withdraw {
                    reason: protocol_text(withdraw.get_reason()?, "withdraw reason")?,
                    declaration_generation: nonzero(withdraw.get_declaration_generation()),
                })
            }
            Which::TokenRefresh(refresh) => Self::TokenRefresh(TokenRefresh {
                token: protocol_text(refresh?.get_token()?, "token refresh token")?,
            }),
            Which::Ack(ack) => {
                let ack = ack?;
                Self::Ack(Ack {
                    accepted_revision: ack.get_accepted_revision(),
                    rejected_reason: ack
                        .has_rejected_reason()
                        .then(|| protocol_text(ack.get_rejected_reason()?, "ack rejected reason"))
                        .transpose()?,
                    joined: ack.get_joined(),
                })
            }
            Which::GoAway(go_away) => {
                let go_away = go_away?;
                Self::GoAway(GoAway {
                    reason: protocol_text(go_away.get_reason()?, "goAway reason")?,
                    drain_deadline_unix_ms: nonzero(go_away.get_drain_deadline_unix_ms()),
                })
            }
            // D-SG-23 (SRD MDL-07, DSC-11): the names are bounded, in count and in length, before
            // any is copied. A deadline on a drain that is not in force is ignored, not refused:
            // the field is harmless there, and a protocol violation ends the control stream and
            // drains the tunnel, so a Stargate that kept sending it (a writer bug) would make the
            // tunnel flap on every redial. The writer stays strict.
            Which::Drain(drain) => {
                let drain = drain?;
                let draining = drain.get_draining();
                let names = drain.get_names()?;
                list_len(names.len() as usize, MAX_DRAIN_NAMES, "drain names")?;
                check_text_lengths(
                    names
                        .iter()
                        .map(|name| name.map(|name| name.len()))
                        .collect::<Result<Vec<_>, _>>()?,
                    MAX_DRAIN_NAME_BYTES,
                    "drain name",
                )?;
                Self::Drain(Drain {
                    draining,
                    deadline_unix_ms: if draining {
                        nonzero(drain.get_deadline_unix_ms())
                    } else {
                        None
                    },
                    names: text_list(names, MAX_DRAIN_NAMES, "drain names")?,
                })
            }
            Which::PoolState(state) => Self::PoolState(PoolState::read(state?)?),
        })
    }
}

impl PoolHello {
    fn write(&self, mut out: schema::pool_hello::Builder<'_>) -> Result<(), ProtocolError> {
        check_replica_identity(&self.replica_id, self.incarnation)?;
        out.set_replica_id(&self.replica_id);
        out.set_incarnation(self.incarnation);
        out.set_revision(self.revision);
        out.set_backend_kind(&self.backend_kind);
        init_text_list(
            |len| out.reborrow().init_features(len),
            &self.features,
            MAX_FEATURES,
            "features",
        )?;
        if let Some(routing_key) = &self.routing_key {
            out.set_routing_key(routing_key);
        }
        let mut models = out.reborrow().init_models(list_len(
            self.models.len(),
            MAX_MODELS_PER_FRAME,
            "models",
        )?);
        for (index, model) in self.models.iter().enumerate() {
            let mut entry = models.reborrow().get(list_index(index));
            entry.set_name(&model.name);
            let mut metadata = entry.init_metadata().init_entries(list_len(
                model.metadata.len(),
                MAX_METADATA_ENTRIES_PER_MODEL,
                "metadata entries",
            )?);
            for (index, (key, value)) in model.metadata.iter().enumerate() {
                let mut pair = metadata.reborrow().get(list_index(index));
                pair.set_key(key)?;
                pair.set_value(value)?;
            }
        }
        out.set_desired_state(match self.desired_state {
            None => schema::DesiredState::Unknown,
            Some(DesiredState::Active) => schema::DesiredState::Active,
            Some(DesiredState::Draining) => schema::DesiredState::Draining,
        });
        out.set_drain_deadline_unix_ms(self.drain_deadline_unix_ms.unwrap_or(0));
        if let Some(weight) = self.weight {
            if weight > MAX_POOL_WEIGHT {
                return Err(violation(format!("pool weight {weight} exceeds 100")));
            }
            out.set_weight(weight);
            out.set_presence(PRESENCE_WEIGHT);
        }
        init_text_list(
            |len| out.reborrow().init_connected_stargates(len),
            &self.connected_stargates,
            MAX_CONNECTED_STARGATES,
            "connected stargates",
        )?;
        out.set_declaration_generation(write_generation(self.declaration_generation)?);
        Ok(())
    }

    fn read(hello: schema::pool_hello::Reader<'_>) -> Result<Self, ProtocolError> {
        let replica_id = protocol_text(hello.get_replica_id()?, "pool hello replica_id")?;
        check_replica_identity(&replica_id, hello.get_incarnation())?;
        let model_list = hello.get_models()?;
        let mut models =
            Vec::with_capacity(
                list_len(model_list.len() as usize, MAX_MODELS_PER_FRAME, "models")? as usize,
            );
        for model in model_list {
            let mut metadata = Vec::new();
            if model.has_metadata() {
                let entries = model.get_metadata()?.get_entries()?;
                metadata.reserve(list_len(
                    entries.len() as usize,
                    MAX_METADATA_ENTRIES_PER_MODEL,
                    "metadata entries",
                )? as usize);
                for entry in entries {
                    metadata.push((
                        protocol_text(entry.get_key()?, "model metadata key")?,
                        protocol_text(entry.get_value()?, "model metadata value")?,
                    ));
                }
            }
            models.push(ModelAnnouncement {
                name: protocol_text(model.get_name()?, "model name")?,
                metadata,
            });
        }
        let desired_state = match hello
            .get_desired_state()
            .map_err(|error| violation(format!("unknown desired state: {error}")))?
        {
            schema::DesiredState::Unknown => None,
            schema::DesiredState::Active => Some(DesiredState::Active),
            schema::DesiredState::Draining => Some(DesiredState::Draining),
        };
        // D-SG-25 (SRD MDL-03): weight is known only with its presence bit, and is 0 to 100.
        let weight = if hello.get_presence() & PRESENCE_WEIGHT != 0 {
            let weight = hello.get_weight();
            if weight > MAX_POOL_WEIGHT {
                return Err(violation(format!("pool weight {weight} exceeds 100")));
            }
            Some(weight)
        } else {
            None
        };
        Ok(Self {
            replica_id,
            incarnation: hello.get_incarnation(),
            revision: hello.get_revision(),
            backend_kind: protocol_text(hello.get_backend_kind()?, "pool hello backend kind")?,
            features: text_list(hello.get_features()?, MAX_FEATURES, "features")?,
            routing_key: hello
                .has_routing_key()
                .then(|| protocol_text(hello.get_routing_key()?, "pool hello routing key"))
                .transpose()?,
            models,
            desired_state,
            drain_deadline_unix_ms: nonzero(hello.get_drain_deadline_unix_ms()),
            weight,
            connected_stargates: text_list(
                hello.get_connected_stargates()?,
                MAX_CONNECTED_STARGATES,
                "connected stargates",
            )?,
            declaration_generation: nonzero(hello.get_declaration_generation()),
        })
    }
}

// D-API-05 (SRD DSC-07), D-PRL-02 (SRD PRL-02, DSC-07): the generation on the wire, 0 for none.
/// The wire value of a declaration generation: `None` is 0, which is why `Some(0)` cannot be
/// written.
fn write_generation(generation: Option<u64>) -> Result<u64, ProtocolError> {
    match generation {
        Some(0) => Err(violation(
            "declaration generation 0: generations start at 1 (0 means none)",
        )),
        generation => Ok(generation.unwrap_or(0)),
    }
}

impl StateUpdate {
    fn write(&self, mut out: schema::state_update::Builder<'_>) -> Result<(), ProtocolError> {
        out.set_revision(self.revision);
        out.set_observed_at_unix_ms(self.observed_at_unix_ms.unwrap_or(0));
        let models = out.init_models(list_len(self.models.len(), MAX_MODELS_PER_FRAME, "models")?);
        write_model_states(models, &self.models)
    }

    fn read(update: schema::state_update::Reader<'_>) -> Result<Self, ProtocolError> {
        let entries = update.get_models()?;
        let mut budget = MAX_MODELS_PER_FRAME;
        Ok(Self {
            revision: update.get_revision(),
            models: read_model_states(entries, &mut budget, "models")?,
            observed_at_unix_ms: nonzero(update.get_observed_at_unix_ms()),
        })
    }
}

fn write_model_status(status: Option<ModelStatus>) -> schema::ModelStatus {
    match status {
        None => schema::ModelStatus::Unknown,
        Some(ModelStatus::Active) => schema::ModelStatus::Active,
        Some(ModelStatus::Inactive) => schema::ModelStatus::Inactive,
        Some(ModelStatus::Draining) => schema::ModelStatus::Draining,
    }
}

fn read_model_status(
    status: Result<schema::ModelStatus, capnp::NotInSchema>,
) -> Result<Option<ModelStatus>, ProtocolError> {
    Ok(
        match status.map_err(|error| violation(format!("unknown model status: {error}")))? {
            schema::ModelStatus::Unknown => None,
            schema::ModelStatus::Active => Some(ModelStatus::Active),
            schema::ModelStatus::Inactive => Some(ModelStatus::Inactive),
            schema::ModelStatus::Draining => Some(ModelStatus::Draining),
        },
    )
}

/// Writes `states` into a list already sized to `states.len()` (its length checked by the
/// caller).
pub(crate) fn write_model_states(
    mut models: capnp::struct_list::Builder<'_, schema::model_state::Owned>,
    states: &[ModelState],
) -> Result<(), ProtocolError> {
    for (index, state) in states.iter().enumerate() {
        let mut entry = models.reborrow().get(list_index(index));
        entry.set_model(&state.model);
        entry.set_status(write_model_status(state.status));
        entry.set_admission(match state.admission {
            None => schema::Admission::Unknown,
            Some(Admission::Open) => schema::Admission::Open,
            Some(Admission::NewFull) => schema::Admission::NewFull,
            Some(Admission::HardFull) => schema::Admission::HardFull,
        });
        entry.set_state_observed_at_unix_ms(state.state_observed_at_unix_ms.unwrap_or(0));
        entry.set_stats_observed_at_unix_ms(state.stats_observed_at_unix_ms.unwrap_or(0));
        if let Some(stats) = &state.stats {
            stats.write(entry.init_stats())?;
        }
    }
    Ok(())
}

// D-SG-17 (SRD SEC-L2-08): a list of model states is checked against what is left of its frame's
// entry budget before any entry is decoded.
/// Reads a list of model states, after taking its length from `budget` (a violation, naming
/// `label`, when the list is longer than what is left).
pub(crate) fn read_model_states(
    entries: capnp::struct_list::Reader<'_, schema::model_state::Owned>,
    budget: &mut usize,
    label: &str,
) -> Result<Vec<ModelState>, ProtocolError> {
    let len = take_entries(budget, entries.len() as usize, label)?;
    let mut models = Vec::with_capacity(len);
    for entry in entries {
        let admission = match entry
            .get_admission()
            .map_err(|error| violation(format!("unknown admission state: {error}")))?
        {
            schema::Admission::Unknown => None,
            schema::Admission::Open => Some(Admission::Open),
            schema::Admission::NewFull => Some(Admission::NewFull),
            schema::Admission::HardFull => Some(Admission::HardFull),
        };
        models.push(ModelState {
            model: protocol_text(entry.get_model()?, "state update model")?,
            status: read_model_status(entry.get_status())?,
            admission,
            state_observed_at_unix_ms: nonzero(entry.get_state_observed_at_unix_ms()),
            stats: entry
                .has_stats()
                .then(|| ModelStats::read(entry.get_stats()?))
                .transpose()?,
            stats_observed_at_unix_ms: nonzero(entry.get_stats_observed_at_unix_ms()),
        });
    }
    Ok(models)
}

/// Takes `len` entries from `budget`, or fails naming `label` (the limit is the budget left).
fn take_entries(budget: &mut usize, len: usize, label: &str) -> Result<usize, ProtocolError> {
    match budget.checked_sub(len) {
        Some(left) => {
            *budget = left;
            Ok(len)
        }
        None => Err(violation(format!(
            "too many {label} in control frame: {len}, limit {budget}"
        ))),
    }
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-04, PRL-07, PRL-10), D-PRL-04 (SRD PRL-04): the relay's
// publication, keyed by proxy replica.
/// The pool's state as one relay replica sees it (protocol version 4), as a delta: each listed
/// [`ProxyState`] replaces what this relay said about that proxy replica, as a whole; each listed
/// [`PoolModelState`] replaces this relay's pool-level state of that model, as a whole; what is
/// not listed keeps its last state. An update that lists nothing is a heartbeat. See the module
/// docs, "Pool state" and "Freshness".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolState {
    /// Revision within the relay replica's incarnation, shared with [`PoolHello::revision`];
    /// Stargate acks the highest it applied. A heartbeat may repeat the current revision.
    pub revision: u64,
    /// When the relay sampled this update, Unix milliseconds; informational (entries carry their
    /// own times).
    pub observed_at_unix_ms: Option<u64>,
    /// `None`: unchanged. Otherwise the complete set of proxy replica IDs this relay replica
    /// expects (at most [`MAX_POOL_PROXIES`]); Stargate drops this relay's entries of every other
    /// proxy replica. Sent with every full state and whenever the roster changes.
    pub roster: Option<Vec<String>>,
    /// Proxy replicas whose state changed, at most [`MAX_PROXY_STATES_PER_FRAME`].
    pub proxies: Vec<ProxyState>,
    /// Models whose pool-level state changed.
    pub models: Vec<PoolModelState>,
}

impl PoolState {
    /// Whether the update lists nothing: a heartbeat.
    pub fn is_heartbeat(&self) -> bool {
        self.roster.is_none() && self.proxies.is_empty() && self.models.is_empty()
    }

    /// The model entries the frame carries across its lists (proxies' models, pool models and
    /// their roles), as [`MAX_STATE_ENTRIES_PER_FRAME`] counts them.
    pub fn entry_count(&self) -> usize {
        self.proxies
            .iter()
            .map(|proxy| proxy.models.as_ref().map_or(0, Vec::len))
            .sum::<usize>()
            + self
                .models
                .iter()
                .map(|model| 1 + model.roles.len())
                .sum::<usize>()
    }

    fn write(&self, mut out: schema::pool_state::Builder<'_>) -> Result<(), ProtocolError> {
        if self.entry_count() > MAX_STATE_ENTRIES_PER_FRAME {
            return Err(violation(format!(
                "too many state entries in control frame: {}, limit {MAX_STATE_ENTRIES_PER_FRAME}",
                self.entry_count()
            )));
        }
        out.set_revision(self.revision);
        out.set_observed_at_unix_ms(self.observed_at_unix_ms.unwrap_or(0));
        if let Some(roster) = &self.roster {
            init_text_list(
                |len| out.reborrow().init_roster(len),
                roster,
                MAX_POOL_PROXIES,
                "roster proxies",
            )?;
        }
        let mut proxies = out.reborrow().init_proxies(list_len(
            self.proxies.len(),
            MAX_PROXY_STATES_PER_FRAME,
            "proxy states",
        )?);
        for (index, proxy) in self.proxies.iter().enumerate() {
            let mut entry = proxies.reborrow().get(list_index(index));
            if proxy.replica_id.is_empty() {
                return Err(violation("proxy state without replica_id"));
            }
            entry.set_replica_id(&proxy.replica_id);
            entry.set_incarnation(proxy.incarnation.unwrap_or(0));
            entry.set_observed_at_unix_ms(proxy.observed_at_unix_ms.unwrap_or(0));
            if let Some(models) = &proxy.models {
                let list = entry.init_models(list_len(
                    models.len(),
                    MAX_MODELS_PER_FRAME,
                    "proxy models",
                )?);
                write_model_states(list, models)?;
            }
        }
        let mut models = out.init_models(list_len(
            self.models.len(),
            MAX_MODELS_PER_FRAME,
            "pool models",
        )?);
        for (index, model) in self.models.iter().enumerate() {
            let mut entry = models.reborrow().get(list_index(index));
            entry.set_model(&model.model);
            entry.set_status(write_model_status(model.status));
            entry.set_status_observed_at_unix_ms(model.status_observed_at_unix_ms.unwrap_or(0));
            entry.set_total_observed_at_unix_ms(model.total_observed_at_unix_ms.unwrap_or(0));
            if let Some(total) = &model.total {
                total.write(entry.reborrow().init_total())?;
            }
            let mut roles =
                entry.init_roles(list_len(model.roles.len(), MAX_ROLES_PER_MODEL, "roles")?);
            for (index, role) in model.roles.iter().enumerate() {
                let mut out = roles.reborrow().get(list_index(index));
                out.set_role(&role.role);
                out.set_observed_at_unix_ms(role.observed_at_unix_ms.unwrap_or(0));
                if let Some(stats) = &role.stats {
                    stats.write(out.init_stats())?;
                }
            }
        }
        Ok(())
    }

    // D-SG-17 (SRD SEC-L2-08): every list is checked against its limit, and the model entries of
    // the whole frame against one budget, before any entry is decoded.
    fn read(state: schema::pool_state::Reader<'_>) -> Result<Self, ProtocolError> {
        let mut budget = MAX_STATE_ENTRIES_PER_FRAME;
        let roster = state
            .has_roster()
            .then(|| text_list(state.get_roster()?, MAX_POOL_PROXIES, "roster proxies"))
            .transpose()?;
        let proxy_list = state.get_proxies()?;
        let mut proxies = Vec::with_capacity(list_len(
            proxy_list.len() as usize,
            MAX_PROXY_STATES_PER_FRAME,
            "proxy states",
        )? as usize);
        for entry in proxy_list {
            let replica_id = protocol_text(entry.get_replica_id()?, "proxy state replica_id")?;
            if replica_id.is_empty() {
                return Err(violation("proxy state without replica_id"));
            }
            let models = entry
                .has_models()
                .then(|| read_model_states(entry.get_models()?, &mut budget, "state entries"))
                .transpose()?;
            proxies.push(ProxyState {
                replica_id,
                incarnation: nonzero(entry.get_incarnation()),
                observed_at_unix_ms: nonzero(entry.get_observed_at_unix_ms()),
                models,
            });
        }
        let model_list = state.get_models()?;
        take_entries(&mut budget, model_list.len() as usize, "state entries")?;
        let mut models = Vec::with_capacity(model_list.len() as usize);
        for entry in model_list {
            let role_list = entry.get_roles()?;
            list_len(role_list.len() as usize, MAX_ROLES_PER_MODEL, "roles")?;
            take_entries(&mut budget, role_list.len() as usize, "state entries")?;
            let mut roles = Vec::with_capacity(role_list.len() as usize);
            for role in role_list {
                roles.push(RoleState {
                    role: protocol_text(role.get_role()?, "role name")?,
                    stats: role
                        .has_stats()
                        .then(|| ModelStats::read(role.get_stats()?))
                        .transpose()?,
                    observed_at_unix_ms: nonzero(role.get_observed_at_unix_ms()),
                });
            }
            models.push(PoolModelState {
                model: protocol_text(entry.get_model()?, "pool state model")?,
                status: read_model_status(entry.get_status())?,
                status_observed_at_unix_ms: nonzero(entry.get_status_observed_at_unix_ms()),
                total: entry
                    .has_total()
                    .then(|| ModelStats::read(entry.get_total()?))
                    .transpose()?,
                total_observed_at_unix_ms: nonzero(entry.get_total_observed_at_unix_ms()),
                roles,
            });
        }
        Ok(Self {
            revision: state.get_revision(),
            observed_at_unix_ms: nonzero(state.get_observed_at_unix_ms()),
            roster,
            proxies,
            models,
        })
    }
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-PRL-04 (SRD PRL-04): one proxy replica's accounting,
// whole, with the time its proxy sampled it.
/// One proxy replica's state in a [`PoolState`], from its feed to the relay (D-PXY-15).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProxyState {
    /// The proxy replica's ID, as in its tunnel handshake (pod UID). Never empty.
    pub replica_id: String,
    /// The proxy replica's incarnation, from its feed; `None` when unknown (written as 0).
    pub incarnation: Option<u64>,
    /// When the proxy sampled its newest report this relay holds, Unix milliseconds. Every value
    /// of the proxy replica's last whole entry from this relay is current as of the latest such
    /// time, so a value's age runs from the later of its own group time and this; Stargate keeps,
    /// per proxy replica, the entry with the newest time across the pool's relay replicas
    /// (D-PRL-04). `None` (0 on the wire): the values have no age and count as stale.
    pub observed_at_unix_ms: Option<u64>,
    /// `None`: unchanged since this relay's last entry for the proxy replica (only the time
    /// advances). Otherwise the proxy replica's whole state, one entry per model; a model not
    /// listed is unknown for it.
    pub models: Option<Vec<ModelState>>,
}

// D-PRL-09 (SRD PRL-03, PRL-04, PRL-07): pool-level state of one model: readiness, the complete
// or absent total, the engine state per role.
/// One model's pool-level state in a [`PoolState`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolModelState {
    /// The model, as announced in [`PoolHello::models`].
    pub model: String,
    /// Pool-level readiness (unknown `None`, not ready `Inactive`, ready `Active`), or `Draining`
    /// while the receiving Stargate replica drains the pool (D-SG-23).
    pub status: Option<ModelStatus>,
    /// When `status` was observed, Unix milliseconds; `None`: unknown (use the receipt time).
    pub status_observed_at_unix_ms: Option<u64>,
    /// The pool total, complete or absent field by field (D-PRL-09): summed proxy accounting,
    /// engine KV capacity and use, max concurrency. `None` when no field is complete.
    pub total: Option<ModelStats>,
    /// The oldest observation among the sources in `total`, Unix milliseconds; governs its
    /// freshness.
    pub total_observed_at_unix_ms: Option<u64>,
    /// Disaggregated pools: the engine state per role, at most [`MAX_ROLES_PER_MODEL`]; empty for
    /// aggregated pools.
    pub roles: Vec<RoleState>,
}

/// The engine state of one role of a disaggregated pool (D-PRL-09: Stargate takes concurrency
/// and KV capacity from the decode role).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoleState {
    /// A role name from `crate::names` ([`crate::names::ROLE_PREFILL`],
    /// [`crate::names::ROLE_DECODE`]).
    pub role: String,
    /// KV capacity and use, max concurrency; `None` when absent.
    pub stats: Option<ModelStats>,
    /// When the relay's state source observed it, Unix milliseconds; `None` when unknown.
    pub observed_at_unix_ms: Option<u64>,
}

/// Presence bit of ModelStats field `n` (bit n, matching the protobuf field number).
const fn stat_bit(field: u32) -> u64 {
    1 << field
}

impl ModelStats {
    // D-PRL-08 (SRD SEL-04): writer side of "absent means unknown": a field's bit is set only
    // when its value is known, and unknown list fields stay null.
    fn write(&self, mut out: schema::model_stats::Builder<'_>) -> Result<(), ProtocolError> {
        let mut presence = 0_u64;
        macro_rules! scalar {
            ($field:ident, $setter:ident, $number:expr) => {
                if let Some(value) = self.$field {
                    out.$setter(value);
                    presence |= stat_bit($number);
                }
            };
        }
        scalar!(last_mean_input_tps, set_last_mean_input_tps, 1);
        scalar!(output_tps, set_output_tps, 2);
        scalar!(queue_size, set_queue_size, 3);
        scalar!(queued_input_size, set_queued_input_size, 4);
        scalar!(max_output_tps, set_max_output_tps, 5);
        scalar!(kv_cache_capacity_tokens, set_kv_cache_capacity_tokens, 6);
        scalar!(kv_cache_used_tokens, set_kv_cache_used_tokens, 7);
        scalar!(kv_cache_free_tokens, set_kv_cache_free_tokens, 8);
        scalar!(num_running_queries, set_num_running_queries, 9);
        scalar!(max_engine_concurrency, set_max_engine_concurrency, 10);
        scalar!(total_query_input_size, set_total_query_input_size, 11);
        if let Some(map) = &self.queue_time_estimate_ms_by_priority {
            let mut list = out
                .reborrow()
                .init_queue_time_estimate_ms_by_priority(list_len(
                    map.len(),
                    MAX_PRIORITIES,
                    "priorities",
                )?);
            for (index, (priority, queue_time_ms)) in map.iter().enumerate() {
                let mut entry = list.reborrow().get(list_index(index));
                entry.set_priority(*priority);
                entry.set_queue_time_ms(*queue_time_ms);
            }
            presence |= stat_bit(12);
        }
        scalar!(input_processing_queries, set_input_processing_queries, 13);
        scalar!(output_generation_queries, set_output_generation_queries, 14);
        scalar!(stats_observed_at_unix_ms, set_stats_observed_at_unix_ms, 15);
        if let Some(values) = &self.stats_capabilities {
            init_text_list(
                |len| out.reborrow().init_stats_capabilities(len),
                values,
                MAX_STATS_LABELS,
                "stats capabilities",
            )?;
            presence |= stat_bit(16);
        }
        if let Some(values) = &self.stats_sources {
            init_text_list(
                |len| out.reborrow().init_stats_sources(len),
                values,
                MAX_STATS_LABELS,
                "stats sources",
            )?;
            presence |= stat_bit(17);
        }
        scalar!(max_input_tps, set_max_input_tps, 18);
        out.set_presence(presence);
        Ok(())
    }

    // D-PRL-08 (SRD SEL-04): reader side: a field whose presence bit is clear decodes as `None`
    // whatever value the slot holds.
    fn read(stats: schema::model_stats::Reader<'_>) -> Result<Self, ProtocolError> {
        let presence = stats.get_presence();
        let known = |field: u32| presence & stat_bit(field) != 0;
        macro_rules! scalar {
            ($getter:ident, $number:expr) => {
                known($number).then(|| stats.$getter())
            };
        }
        let queue_time_estimate_ms_by_priority = if known(12) {
            let entries = stats.get_queue_time_estimate_ms_by_priority()?;
            list_len(entries.len() as usize, MAX_PRIORITIES, "priorities")?;
            let mut map = BTreeMap::new();
            for entry in entries {
                map.insert(entry.get_priority(), entry.get_queue_time_ms());
            }
            Some(map)
        } else {
            None
        };
        let stats_capabilities = known(16)
            .then(|| {
                text_list(
                    stats.get_stats_capabilities()?,
                    MAX_STATS_LABELS,
                    "stats capabilities",
                )
            })
            .transpose()?;
        let stats_sources = known(17)
            .then(|| {
                text_list(
                    stats.get_stats_sources()?,
                    MAX_STATS_LABELS,
                    "stats sources",
                )
            })
            .transpose()?;
        Ok(Self {
            last_mean_input_tps: scalar!(get_last_mean_input_tps, 1),
            output_tps: scalar!(get_output_tps, 2),
            queue_size: scalar!(get_queue_size, 3),
            queued_input_size: scalar!(get_queued_input_size, 4),
            max_output_tps: scalar!(get_max_output_tps, 5),
            kv_cache_capacity_tokens: scalar!(get_kv_cache_capacity_tokens, 6),
            kv_cache_used_tokens: scalar!(get_kv_cache_used_tokens, 7),
            kv_cache_free_tokens: scalar!(get_kv_cache_free_tokens, 8),
            num_running_queries: scalar!(get_num_running_queries, 9),
            max_engine_concurrency: scalar!(get_max_engine_concurrency, 10),
            total_query_input_size: scalar!(get_total_query_input_size, 11),
            queue_time_estimate_ms_by_priority,
            input_processing_queries: scalar!(get_input_processing_queries, 13),
            output_generation_queries: scalar!(get_output_generation_queries, 14),
            stats_observed_at_unix_ms: scalar!(get_stats_observed_at_unix_ms, 15),
            stats_capabilities,
            stats_sources,
            max_input_tps: scalar!(get_max_input_tps, 18),
        })
    }
}

// D-SG-17 (SRD SEC-L2-08): writers refuse frames that readers would reject.
/// Serializes a frame to the bytes written on the control stream (standard Cap'n Proto stream
/// framing). Fails with [`ProtocolError::ProtocolViolation`] when the frame's segments exceed
/// [`MAX_CONTROL_FRAME_BYTES`].
pub fn encode_control_frame(frame: &ControlFrame) -> Result<Bytes, ProtocolError> {
    let builder = frame.to_builder()?;
    let segment_words: usize = builder
        .borrow_inner()
        .get_segments_for_output()
        .iter()
        .map(|segment| segment.len() / CAPNP_BYTES_PER_WORD)
        .sum();
    if segment_words * CAPNP_BYTES_PER_WORD > MAX_CONTROL_FRAME_BYTES {
        return Err(violation(format!(
            "{frame} control frame too large: {} bytes, limit {MAX_CONTROL_FRAME_BYTES}",
            segment_words * CAPNP_BYTES_PER_WORD
        )));
    }
    Ok(Bytes::from(capnp::serialize::write_message_to_words(
        builder.borrow_inner(),
    )))
}

// D-SG-17 (SRD SEC-L2-08): readers reject oversize frames from the segment table.
/// Decodes one control frame from `bytes`, which must hold exactly one message. Oversize frames
/// are rejected from their segment table, before the segments are read.
pub fn decode_control_frame(bytes: &[u8]) -> Result<ControlFrame, ProtocolError> {
    let mut slice = bytes;
    // `read_message` checks the segment table against the traversal limit before copying, and
    // copies into aligned segments, so `bytes` needs no alignment.
    let message = capnp::serialize::read_message(&mut slice, CONTROL_READER_OPTIONS)?;
    if !slice.is_empty() {
        return Err(violation(format!(
            "trailing bytes after control frame: {}",
            slice.len()
        )));
    }
    ControlFrame::from_reader(TypedReader::new(message))
}

/// Writes one control frame. Does not finish the stream.
pub async fn write_control_frame(
    tx: &mut quinn::SendStream,
    frame: &ControlFrame,
) -> Result<(), ProtocolError> {
    tx.write_chunk(encode_control_frame(frame)?)
        .await
        .map_err(io_error)
}

/// Reads the next control frame; `None` when the peer finished the stream cleanly between
/// frames. Frames over [`MAX_CONTROL_FRAME_BYTES`] fail before their segments are allocated.
pub async fn read_control_frame(
    rx: &mut quinn::RecvStream,
) -> Result<Option<ControlFrame>, ProtocolError> {
    let Some(reader) =
        read_from_stream_with_options::<schema::control_frame::Owned>(rx, CONTROL_READER_OPTIONS)
            .await?
    else {
        return Ok(None);
    };
    ControlFrame::from_reader(reader).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::protocol::{
        HandshakeAck, HandshakeRequest, read_handshake, read_handshake_ack, write_handshake,
        write_handshake_ack,
    };
    use crate::wire::test_support::quic_pair;

    fn full_stats() -> ModelStats {
        ModelStats {
            last_mean_input_tps: Some(1500.5),
            output_tps: Some(220.25),
            queue_size: Some(3),
            queued_input_size: Some(4096),
            max_output_tps: Some(400.0),
            kv_cache_capacity_tokens: Some(1_000_000),
            kv_cache_used_tokens: Some(250_000),
            kv_cache_free_tokens: Some(750_000),
            num_running_queries: Some(12),
            max_engine_concurrency: Some(64),
            total_query_input_size: Some(65_536),
            queue_time_estimate_ms_by_priority: Some(BTreeMap::from([(0, 120), (3600, 15)])),
            input_processing_queries: Some(2),
            output_generation_queries: Some(10),
            stats_observed_at_unix_ms: Some(1_764_720_000_000),
            stats_capabilities: Some(vec!["queue_time".to_owned(), "kv".to_owned()]),
            stats_sources: Some(vec!["proxy".to_owned()]),
            max_input_tps: Some(3000.0),
        }
    }

    fn pool_hello() -> PoolHello {
        PoolHello {
            replica_id: "pod-uid-1".to_owned(),
            incarnation: 0xfeed_beef_0000_0001,
            revision: 7,
            backend_kind: "dynamo".to_owned(),
            features: vec!["kv-routing".to_owned()],
            routing_key: Some("rk-1".to_owned()),
            models: vec![
                ModelAnnouncement {
                    name: "llama-3-70b".to_owned(),
                    metadata: vec![
                        ("max_context".to_owned(), "131072".to_owned()),
                        ("tier".to_owned(), "a".to_owned()),
                    ],
                },
                ModelAnnouncement {
                    name: "mistral".to_owned(),
                    metadata: Vec::new(),
                },
            ],
            // Deprecated fields, as an older writer sent them: they still round-trip.
            desired_state: Some(DesiredState::Draining),
            drain_deadline_unix_ms: Some(1_764_720_300_000),
            weight: Some(25),
            connected_stargates: vec!["sg-a-0".to_owned(), "sg-b-1".to_owned()],
            declaration_generation: Some(42),
        }
    }

    fn every_frame() -> Vec<ControlFrame> {
        vec![
            ControlFrame::PoolHello(pool_hello()),
            ControlFrame::PoolHello(PoolHello {
                replica_id: "r".to_owned(),
                incarnation: 1,
                ..Default::default()
            }),
            ControlFrame::StateUpdate(StateUpdate {
                observed_at_unix_ms: Some(1_764_720_000_200),
                revision: 8,
                models: vec![
                    ModelState {
                        model: "llama-3-70b".to_owned(),
                        status: Some(ModelStatus::Active),
                        admission: Some(Admission::NewFull),
                        state_observed_at_unix_ms: Some(1_764_720_000_100),
                        stats: Some(full_stats()),
                        stats_observed_at_unix_ms: Some(1_764_720_000_050),
                    },
                    ModelState {
                        model: "mistral".to_owned(),
                        status: Some(ModelStatus::Draining),
                        admission: Some(Admission::HardFull),
                        ..Default::default()
                    },
                    ModelState {
                        model: "unknown-everything".to_owned(),
                        stats: Some(ModelStats::default()),
                        ..Default::default()
                    },
                    ModelState {
                        model: "inactive".to_owned(),
                        status: Some(ModelStatus::Inactive),
                        admission: Some(Admission::Open),
                        ..Default::default()
                    },
                ],
            }),
            ControlFrame::StateUpdate(StateUpdate {
                revision: 9,
                models: Vec::new(),
                observed_at_unix_ms: Some(1_764_720_001_200),
            }),
            ControlFrame::StateUpdate(StateUpdate::default()),
            ControlFrame::Withdraw(Withdraw {
                reason: "declaration deleted".to_owned(),
                declaration_generation: Some(42),
            }),
            ControlFrame::Withdraw(Withdraw {
                reason: "declaration deleted".to_owned(),
                declaration_generation: None,
            }),
            ControlFrame::TokenRefresh(TokenRefresh {
                token: "new-token".to_owned(),
            }),
            ControlFrame::Ack(Ack {
                accepted_revision: 9,
                rejected_reason: None,
                joined: false,
            }),
            ControlFrame::Ack(Ack {
                accepted_revision: 7,
                rejected_reason: Some("stale incarnation".to_owned()),
                joined: false,
            }),
            // D-PRL-03 (SRD PRL-03): Q-12, the ack of a hello that admitted a member Stargate
            // held no state for.
            ControlFrame::Ack(Ack {
                accepted_revision: 10,
                rejected_reason: None,
                joined: true,
            }),
            ControlFrame::GoAway(GoAway {
                reason: "shutdown".to_owned(),
                drain_deadline_unix_ms: Some(1_764_720_600_000),
            }),
            ControlFrame::GoAway(GoAway::default()),
            // D-SG-23 (SRD MDL-07, DSC-11): a drain in force, one ended, and none.
            ControlFrame::Drain(Drain::in_force(
                1_764_720_900_000,
                ["driver-upgrade-cluster-a", "INC-1234"],
            )),
            ControlFrame::Drain(Drain {
                draining: true,
                deadline_unix_ms: None,
                names: Vec::new(),
            }),
            ControlFrame::Drain(Drain {
                draining: false,
                deadline_unix_ms: None,
                names: vec!["driver-upgrade-cluster-a".to_owned()],
            }),
            ControlFrame::Drain(Drain::default()),
            // D-PRL-09 (SRD PRL-03, PRL-04): a full pool state, a delta and a heartbeat.
            ControlFrame::PoolState(pool_state()),
            ControlFrame::PoolState(PoolState {
                revision: 12,
                observed_at_unix_ms: Some(1_764_720_002_000),
                roster: None,
                proxies: vec![ProxyState {
                    replica_id: "proxy-uid-2".to_owned(),
                    incarnation: None,
                    observed_at_unix_ms: Some(1_764_720_001_900),
                    models: None,
                }],
                models: Vec::new(),
            }),
            ControlFrame::PoolState(PoolState::default()),
            ControlFrame::PoolState(PoolState {
                revision: 13,
                roster: Some(Vec::new()),
                ..PoolState::default()
            }),
        ]
    }

    fn pool_state() -> PoolState {
        PoolState {
            revision: 11,
            observed_at_unix_ms: Some(1_764_720_001_000),
            roster: Some(vec!["proxy-uid-1".to_owned(), "proxy-uid-2".to_owned()]),
            proxies: vec![
                ProxyState {
                    replica_id: "proxy-uid-1".to_owned(),
                    incarnation: Some(0xfeed_0001),
                    observed_at_unix_ms: Some(1_764_720_000_900),
                    models: Some(vec![
                        ModelState {
                            model: "llama-3-70b".to_owned(),
                            status: Some(ModelStatus::Active),
                            admission: Some(Admission::Open),
                            state_observed_at_unix_ms: Some(1_764_720_000_900),
                            stats: Some(full_stats()),
                            stats_observed_at_unix_ms: Some(1_764_720_000_800),
                        },
                        ModelState {
                            model: "mistral".to_owned(),
                            ..Default::default()
                        },
                    ]),
                },
                // A proxy replica that reported serving nothing: an empty whole state, not a
                // time refresh.
                ProxyState {
                    replica_id: "proxy-uid-2".to_owned(),
                    incarnation: Some(0xfeed_0002),
                    observed_at_unix_ms: Some(1_764_720_000_950),
                    models: Some(Vec::new()),
                },
            ],
            models: vec![
                PoolModelState {
                    model: "llama-3-70b".to_owned(),
                    status: Some(ModelStatus::Active),
                    status_observed_at_unix_ms: Some(1_764_720_000_700),
                    total: Some(full_stats()),
                    total_observed_at_unix_ms: Some(1_764_720_000_800),
                    roles: vec![
                        RoleState {
                            role: crate::names::ROLE_PREFILL.to_owned(),
                            stats: Some(ModelStats {
                                kv_cache_capacity_tokens: Some(500_000),
                                ..ModelStats::default()
                            }),
                            observed_at_unix_ms: Some(1_764_720_000_600),
                        },
                        RoleState {
                            role: crate::names::ROLE_DECODE.to_owned(),
                            stats: None,
                            observed_at_unix_ms: None,
                        },
                    ],
                },
                PoolModelState {
                    model: "mistral".to_owned(),
                    ..Default::default()
                },
            ],
        }
    }

    fn assert_violation<T: fmt::Debug>(result: Result<T, ProtocolError>, expected: &str) {
        match result {
            Err(ProtocolError::ProtocolViolation(message)) => assert!(
                message.contains(expected),
                "expected {expected:?}, got {message:?}"
            ),
            other => panic!("expected protocol violation {expected:?}, got {other:?}"),
        }
    }

    /// A `poolHello` and a `withdraw` as the writer before `declarationGeneration` encoded them
    /// (pool-link at dynamo l2-sdd-poc 6355c7a29a, which the l2-sdd-poc Stargate builds): the
    /// hello of [`frames_written_before_the_generation_decode_without_one`], then the withdraw.
    const PRE_GENERATION_HELLO: &str = concat!(
        "000000001d00000000000000010001000000000000000000000000000400060007000000000000000300",
        "000000000000010032010000000000000000000000001500000032000000150000003a00000015000000",
        "0e000000210000003a0000002100000017000000350000000e000000706f642d3100000064796e616d6f",
        "0000010000009a0000006b765f61776172655f73656c656374696f6e0000000000007465616d2d610000",
        "0400000000000200050000004200000004000000000001006d6f64656c2d610001000000070000000000",
        "000000000200010000006a00000075732d656173742f73672d3000000000",
    );
    const PRE_GENERATION_WITHDRAW: &str = concat!(
        "000000000700000000000000010001000200000000000000000000000000010001000000a20000006465",
        "636c61726174696f6e2064656c657465640000000000",
    );

    fn hex_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
            .collect()
    }

    // D-API-05 (SRD DSC-07), D-PRL-02 (SRD PRL-02, DSC-07): frames from a writer that predates
    // `declarationGeneration` decode with no generation and every other field intact; the field
    // is additive (rule 2 of the schema).
    #[test]
    fn frames_written_before_the_generation_decode_without_one() {
        let hello = decode_control_frame(&hex_bytes(PRE_GENERATION_HELLO)).unwrap();
        assert_eq!(
            hello,
            ControlFrame::PoolHello(PoolHello {
                replica_id: "pod-1".to_owned(),
                incarnation: 7,
                revision: 3,
                backend_kind: "dynamo".to_owned(),
                features: vec!["kv_aware_selection".to_owned()],
                routing_key: Some("team-a".to_owned()),
                models: vec![ModelAnnouncement {
                    name: "model-a".to_owned(),
                    metadata: Vec::new(),
                }],
                desired_state: Some(DesiredState::Active),
                drain_deadline_unix_ms: None,
                weight: Some(50),
                connected_stargates: vec!["us-east/sg-0".to_owned()],
                declaration_generation: None,
            })
        );
        let withdraw = decode_control_frame(&hex_bytes(PRE_GENERATION_WITHDRAW)).unwrap();
        assert_eq!(
            withdraw,
            ControlFrame::Withdraw(Withdraw {
                reason: "declaration deleted".to_owned(),
                declaration_generation: None,
            })
        );
    }

    // D-API-05 (SRD DSC-07), D-PRL-02 (SRD PRL-02, DSC-07): 0 is the wire's "no generation", so
    // generation 0 cannot be written; any other value round-trips.
    #[test]
    fn declaration_generation_zero_is_absent_and_cannot_be_written() {
        let hello = |generation| {
            ControlFrame::PoolHello(PoolHello {
                declaration_generation: generation,
                ..pool_hello()
            })
        };
        let withdraw = |generation| {
            ControlFrame::Withdraw(Withdraw {
                reason: "deleted".to_owned(),
                declaration_generation: generation,
            })
        };
        assert_violation(encode_control_frame(&hello(Some(0))), "generation 0");
        assert_violation(encode_control_frame(&withdraw(Some(0))), "generation 0");
        for generation in [None, Some(1), Some(u64::MAX)] {
            for frame in [hello(generation), withdraw(generation)] {
                let encoded = encode_control_frame(&frame).unwrap();
                assert_eq!(decode_control_frame(&encoded).unwrap(), frame);
            }
        }
    }

    // D-API-05 (SRD PRL-01, PRL-03, DSC-07, DSC-11, DSC-12): every frame variant round-trips.
    #[test]
    fn every_control_frame_round_trips() {
        for frame in every_frame() {
            let encoded = encode_control_frame(&frame).unwrap();
            assert_eq!(decode_control_frame(&encoded).unwrap(), frame, "{frame}");
        }
    }

    // D-PRL-08 (SRD SEL-04): known zeros stay zeros and unknown stays unknown, per field.
    #[test]
    fn stats_distinguish_zero_from_unknown() {
        let zeros = ModelStats {
            last_mean_input_tps: Some(0.0),
            queue_size: Some(0),
            max_engine_concurrency: Some(0),
            queue_time_estimate_ms_by_priority: Some(BTreeMap::new()),
            stats_capabilities: Some(Vec::new()),
            ..Default::default()
        };
        let frame = ControlFrame::StateUpdate(StateUpdate {
            revision: 1,
            models: vec![ModelState {
                model: "m".to_owned(),
                stats: Some(zeros.clone()),
                ..Default::default()
            }],
            observed_at_unix_ms: None,
        });
        let ControlFrame::StateUpdate(decoded) =
            decode_control_frame(&encode_control_frame(&frame).unwrap()).unwrap()
        else {
            panic!("expected stateUpdate");
        };
        let stats = decoded.models[0].stats.clone().unwrap();
        assert_eq!(stats, zeros);
        assert_eq!(stats.output_tps, None);
        assert_eq!(stats.stats_sources, None);
        assert_eq!(stats.max_input_tps, None);
    }

    // D-PRL-08 (SRD SEL-04): a value whose presence bit is clear decodes as unknown, even when
    // the slot holds a non-zero value.
    #[test]
    fn stats_without_presence_bit_are_unknown() {
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut entry = builder
                .get_root()
                .unwrap()
                .init_state_update()
                .init_models(1)
                .get(0);
            entry.set_model("m");
            let mut stats = entry.init_stats();
            stats.set_queue_size(42);
            stats.set_output_tps(9.5);
            stats.set_presence(stat_bit(2));
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        let ControlFrame::StateUpdate(update) = decode_control_frame(&encoded).unwrap() else {
            panic!("expected stateUpdate");
        };
        let stats = update.models[0].stats.clone().unwrap();
        assert_eq!(stats.output_tps, Some(9.5));
        assert_eq!(stats.queue_size, None);
    }

    // D-SG-25 (SRD MDL-03): weight is 0 to 100; absent is unknown.
    #[test]
    fn pool_weight_is_validated_and_optional() {
        let hello = |weight| {
            ControlFrame::PoolHello(PoolHello {
                weight,
                ..pool_hello()
            })
        };
        for weight in [None, Some(0), Some(100)] {
            let frame = hello(weight);
            assert_eq!(
                decode_control_frame(&encode_control_frame(&frame).unwrap()).unwrap(),
                frame
            );
        }
        assert_violation(encode_control_frame(&hello(Some(101))), "exceeds 100");

        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut out = builder.get_root().unwrap().init_pool_hello();
            out.set_replica_id("r");
            out.set_incarnation(1);
            out.set_weight(101);
            out.set_presence(PRESENCE_WEIGHT);
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(decode_control_frame(&encoded), "exceeds 100");
    }

    // D-SG-17 (SRD SEC-L2-08): writers refuse, and readers reject before parsing, frames over
    // the control cap; frames just under it still decode.
    #[test]
    fn control_frames_are_size_capped() {
        let frame_with_name = |len| {
            ControlFrame::Withdraw(Withdraw {
                reason: "x".repeat(len),
                declaration_generation: None,
            })
        };
        let near_cap = frame_with_name(MAX_CONTROL_FRAME_BYTES - 1024);
        let encoded = encode_control_frame(&near_cap).unwrap();
        assert_eq!(decode_control_frame(&encoded).unwrap(), near_cap);

        let oversize = frame_with_name(MAX_CONTROL_FRAME_BYTES);
        assert_violation(encode_control_frame(&oversize), "control frame too large");

        // Every byte is present, so only the size limit can reject this frame.
        let raw =
            capnp::serialize::write_message_to_words(oversize.to_builder().unwrap().borrow_inner());
        assert_too_large(decode_control_frame(&raw));

        // A segment table that claims 1 GiB is rejected as too large, not as truncated: the
        // check runs on the segment table, before the claimed bytes are read.
        let mut header = vec![0_u8; 8];
        header[4..8].copy_from_slice(&(128_u32 * 1024 * 1024).to_le_bytes());
        assert_too_large(decode_control_frame(&header));
    }

    fn assert_too_large<T: fmt::Debug>(result: Result<T, ProtocolError>) {
        match result {
            Err(ProtocolError::Capnp(error)) => assert!(
                error.to_string().contains("too large"),
                "expected the size limit to reject the frame, got {error}"
            ),
            other => panic!("expected a capnp size error, got {other:?}"),
        }
    }

    /// Serializes one segment of words with the standard stream framing.
    fn frame_from_words(words: &[u64]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + words.len() * 8);
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    // D-SG-17 (SRD SEC-L2-08): the review's 56-byte frame declares 32,000 zero-sized models.
    // It fits the byte cap and the traversal limit, so only the list limit can reject it, and it
    // does so before any ModelState is decoded or allocated.
    #[test]
    fn zero_sized_list_amplification_is_rejected() {
        let amplified = |union_discriminant: u64| {
            frame_from_words(&[
                0x0001_0001_0000_0000, // root: struct, 1 data word, 1 pointer
                union_discriminant,    // ControlFrame union discriminant
                0x0001_0001_0000_0000, // member struct: 1 data word, 1 pointer
                0,                     // first data word of the member
                0x0000_0007_0000_0001, // list pointer: inline composite, 0 words of content
                32_000 << 2,           // tag: 32,000 elements of 0 data words, 0 pointers
            ])
        };
        let state_update = amplified(1);
        assert_eq!(state_update.len(), 56);
        assert_violation(
            decode_control_frame(&state_update),
            "too many models in control frame: 32000, limit 1024",
        );
        // In PoolHello, pointer 0 is replicaId, so the same layout hits the identity check
        // first; build a PoolHello whose models list is amplified instead.
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut hello = builder.get_root().unwrap().init_pool_hello();
            hello.set_replica_id("r");
            hello.set_incarnation(1);
            hello.init_models((MAX_MODELS_PER_FRAME + 1) as u32);
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(decode_control_frame(&encoded), "too many models");
    }

    // D-SG-17 (SRD SEC-L2-08): every list limit is enforced on write and on read.
    #[test]
    fn every_list_limit_is_enforced() {
        let labels = |count: usize| (0..count).map(|i| i.to_string()).collect::<Vec<_>>();
        let hello = || PoolHello {
            replica_id: "r".to_owned(),
            incarnation: 1,
            ..Default::default()
        };
        let stats_frame = |stats: ModelStats| {
            ControlFrame::StateUpdate(StateUpdate {
                models: vec![ModelState {
                    model: "m".to_owned(),
                    stats: Some(stats),
                    ..Default::default()
                }],
                ..Default::default()
            })
        };
        let cases = [
            (
                ControlFrame::PoolHello(PoolHello {
                    features: labels(MAX_FEATURES + 1),
                    ..hello()
                }),
                "too many features",
            ),
            (
                ControlFrame::PoolHello(PoolHello {
                    connected_stargates: labels(MAX_CONNECTED_STARGATES + 1),
                    ..hello()
                }),
                "too many connected stargates",
            ),
            (
                ControlFrame::PoolHello(PoolHello {
                    models: vec![ModelAnnouncement::default(); MAX_MODELS_PER_FRAME + 1],
                    ..hello()
                }),
                "too many models",
            ),
            (
                ControlFrame::PoolHello(PoolHello {
                    models: vec![ModelAnnouncement {
                        name: "m".to_owned(),
                        metadata: vec![
                            ("k".to_owned(), "v".to_owned());
                            MAX_METADATA_ENTRIES_PER_MODEL + 1
                        ],
                    }],
                    ..hello()
                }),
                "too many metadata entries",
            ),
            (
                ControlFrame::StateUpdate(StateUpdate {
                    models: vec![ModelState::default(); MAX_MODELS_PER_FRAME + 1],
                    ..Default::default()
                }),
                "too many models",
            ),
            (
                stats_frame(ModelStats {
                    queue_time_estimate_ms_by_priority: Some(
                        (0..=MAX_PRIORITIES as u32).map(|p| (p, 1)).collect(),
                    ),
                    ..Default::default()
                }),
                "too many priorities",
            ),
            (
                stats_frame(ModelStats {
                    stats_capabilities: Some(labels(MAX_STATS_LABELS + 1)),
                    ..Default::default()
                }),
                "too many stats capabilities",
            ),
            (
                stats_frame(ModelStats {
                    stats_sources: Some(labels(MAX_STATS_LABELS + 1)),
                    ..Default::default()
                }),
                "too many stats sources",
            ),
        ];
        for (frame, expected) in cases {
            assert_violation(encode_control_frame(&frame), expected);
        }

        // Read side: lists over their limit written with the raw builder are rejected.
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut hello = builder.get_root().unwrap().init_pool_hello();
            hello.set_replica_id("r");
            hello.set_incarnation(1);
            hello.reborrow().init_features((MAX_FEATURES + 1) as u32);
            hello.init_connected_stargates(1);
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(decode_control_frame(&encoded), "too many features");

        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut stats = builder
                .get_root()
                .unwrap()
                .init_state_update()
                .init_models(1)
                .get(0)
                .init_stats();
            stats.set_presence(stat_bit(12) | stat_bit(17));
            stats
                .reborrow()
                .init_queue_time_estimate_ms_by_priority((MAX_PRIORITIES + 1) as u32);
            stats.init_stats_sources((MAX_STATS_LABELS + 1) as u32);
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(decode_control_frame(&encoded), "too many priorities");

        // Exactly at the limits is accepted.
        let at_limits = ControlFrame::PoolHello(PoolHello {
            features: labels(MAX_FEATURES),
            connected_stargates: labels(MAX_CONNECTED_STARGATES),
            ..hello()
        });
        assert_eq!(
            decode_control_frame(&encode_control_frame(&at_limits).unwrap()).unwrap(),
            at_limits
        );
    }

    // D-SG-08 (SRD DSC-07, PRL-02): a hello without replica ID or with incarnation 0 is
    // refused on write and rejected on read.
    #[test]
    fn pool_hello_requires_replica_identity() {
        for (replica_id, incarnation, expected) in
            [("", 1, "without replica_id"), ("r", 0, "incarnation 0")]
        {
            let frame = ControlFrame::PoolHello(PoolHello {
                replica_id: replica_id.to_owned(),
                incarnation,
                ..Default::default()
            });
            assert_violation(encode_control_frame(&frame), expected);

            let mut builder = typed_builder::<schema::control_frame::Owned>();
            {
                let mut hello = builder.get_root().unwrap().init_pool_hello();
                hello.set_replica_id(replica_id);
                hello.set_incarnation(incarnation);
            }
            let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
            assert_violation(decode_control_frame(&encoded), expected);
        }
    }

    // D-SG-07 (SRD SEL-04): a group's own observation time wins; else the update's; else none.
    #[test]
    fn freshness_uses_group_time_then_update_time() {
        let update = StateUpdate {
            revision: 1,
            observed_at_unix_ms: Some(2_000),
            models: vec![
                ModelState {
                    model: "own".to_owned(),
                    state_observed_at_unix_ms: Some(1_500),
                    stats_observed_at_unix_ms: Some(1_200),
                    ..Default::default()
                },
                ModelState {
                    model: "inherit".to_owned(),
                    ..Default::default()
                },
            ],
        };
        let decoded = match decode_control_frame(
            &encode_control_frame(&ControlFrame::StateUpdate(update.clone())).unwrap(),
        )
        .unwrap()
        {
            ControlFrame::StateUpdate(decoded) => decoded,
            other => panic!("expected stateUpdate, got {other}"),
        };
        assert_eq!(decoded, update);
        assert_eq!(decoded.state_observed_at(&decoded.models[0]), Some(1_500));
        assert_eq!(decoded.stats_observed_at(&decoded.models[0]), Some(1_200));
        assert_eq!(decoded.state_observed_at(&decoded.models[1]), Some(2_000));
        assert_eq!(decoded.stats_observed_at(&decoded.models[1]), Some(2_000));
        let unstamped = StateUpdate::default();
        assert_eq!(unstamped.state_observed_at(&decoded.models[1]), None);
    }

    #[test]
    fn decode_rejects_trailing_bytes_and_unknown_union_members() {
        let mut encoded = encode_control_frame(&ControlFrame::Ack(Ack::default()))
            .unwrap()
            .to_vec();
        encoded.extend_from_slice(&[0; 8]);
        assert_violation(decode_control_frame(&encoded), "trailing bytes");

        let mut encoded = encode_control_frame(&ControlFrame::Ack(Ack::default()))
            .unwrap()
            .to_vec();
        // Segment table (8 bytes) + root pointer (8 bytes); the union discriminant is the first
        // data field of the root struct.
        encoded[16..18].copy_from_slice(&u16::MAX.to_le_bytes());
        assert_violation(
            decode_control_frame(&encoded),
            "unknown ControlFrame discriminant",
        );
    }

    // D-SG-23 (SRD MDL-07, DSC-11), D-API-05 (SRD DSC-11): `drain` is union member 6, as the
    // schema numbers it; a reader of protocol version 2 does not know it, which is why Stargate
    // sends it only at version 3 and later.
    #[test]
    fn drain_is_union_member_six() {
        let encoded = encode_control_frame(&ControlFrame::Drain(Drain::default())).unwrap();
        // Segment table (8 bytes) + root pointer (8 bytes); the discriminant comes next.
        assert_eq!(u16::from_le_bytes([encoded[16], encoded[17]]), 6);
        assert_eq!(crate::wire::DRAIN_PROTOCOL_VERSION, 3);
        assert_eq!(ControlFrame::Drain(Drain::default()).to_string(), "Drain");
    }

    // D-SG-23 (SRD MDL-07, DSC-11), D-SG-17 (SRD SEC-L2-08): the writer sends a deadline only
    // with a drain in force and never 0, and the reader ignores one without a drain; the names
    // are bounded in count and length, on write and on read. `Drain::in_force` always builds a
    // frame that fits.
    #[test]
    fn drain_invariants_are_enforced_both_ways() {
        let frame = |draining, deadline_unix_ms, names: Vec<String>| {
            ControlFrame::Drain(Drain {
                draining,
                deadline_unix_ms,
                names,
            })
        };
        assert_violation(
            encode_control_frame(&frame(false, Some(5), Vec::new())),
            "drain deadline without a drain in force",
        );
        assert_violation(
            encode_control_frame(&frame(true, Some(0), Vec::new())),
            "drain deadline 0",
        );
        let names = |count: usize| (0..count).map(|i| format!("drain-{i:03}")).collect();
        assert_violation(
            encode_control_frame(&frame(true, Some(5), names(MAX_DRAIN_NAMES + 1))),
            "too many drain names",
        );
        let at_limit = frame(true, Some(5), names(MAX_DRAIN_NAMES));
        assert_eq!(
            decode_control_frame(&encode_control_frame(&at_limit).unwrap()).unwrap(),
            at_limit
        );

        // Read side, written with the raw builder.
        let raw = |draining: bool, deadline: u64, count: u32| {
            let mut builder = typed_builder::<schema::control_frame::Owned>();
            {
                let mut drain = builder.get_root().unwrap().init_drain();
                drain.set_draining(draining);
                drain.set_deadline_unix_ms(deadline);
                drain.init_names(count);
            }
            capnp::serialize::write_message_to_words(builder.borrow_inner())
        };
        // D-SG-23 (SRD DSC-11): lenient on a harmless field: the deadline of a drain that is
        // not in force is ignored, so the stream (and the tunnel) stays up.
        assert_eq!(
            decode_control_frame(&raw(false, 5, 0)).unwrap(),
            ControlFrame::Drain(Drain::default())
        );
        assert_violation(
            decode_control_frame(&raw(true, 5, (MAX_DRAIN_NAMES + 1) as u32)),
            "too many drain names",
        );
        assert_eq!(
            decode_control_frame(&raw(true, 0, 0)).unwrap(),
            frame(true, None, Vec::new()),
            "a drain without a deadline decodes as one"
        );

        // Each name is at most MAX_DRAIN_NAME_BYTES, on write and on read.
        let long = "n".repeat(MAX_DRAIN_NAME_BYTES + 1);
        assert_violation(
            encode_control_frame(&frame(true, Some(5), vec![long.clone()])),
            "drain name too long in control frame: 254 bytes, limit 253",
        );
        let longest = frame(true, Some(5), vec!["n".repeat(MAX_DRAIN_NAME_BYTES)]);
        assert_eq!(
            decode_control_frame(&encode_control_frame(&longest).unwrap()).unwrap(),
            longest
        );
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut drain = builder.get_root().unwrap().init_drain();
            drain.set_draining(true);
            drain.init_names(1).set(0, &long);
        }
        assert_violation(
            decode_control_frame(&capnp::serialize::write_message_to_words(
                builder.borrow_inner(),
            )),
            "drain name too long",
        );

        // `in_force`: sorted, without duplicates, the first MAX_DRAIN_NAMES; deadline 0 is 1.
        let built = Drain::in_force(0, ["b", "a", "b"]);
        assert_eq!(built.names, ["a", "b"]);
        assert_eq!(built.deadline_unix_ms, Some(1));
        let many = Drain::in_force(7, (0..200).rev().map(|i| format!("drain-{i:03}")));
        assert_eq!(many.names.len(), MAX_DRAIN_NAMES);
        assert_eq!(many.names[0], "drain-000");
        encode_control_frame(&ControlFrame::Drain(many)).unwrap();
        // A long name is cut to the limit on a character boundary (a 2-byte character straddles
        // it here), and still fits.
        let straddling = format!("{}\u{e9}", "n".repeat(MAX_DRAIN_NAME_BYTES - 1));
        let cut = Drain::in_force(7, [straddling, long]);
        assert_eq!(
            cut.names,
            [
                "n".repeat(MAX_DRAIN_NAME_BYTES - 1),
                "n".repeat(MAX_DRAIN_NAME_BYTES)
            ]
        );
        encode_control_frame(&ControlFrame::Drain(cut)).unwrap();
    }

    #[test]
    fn token_refresh_debug_redacts_the_token() {
        let rendered = format!(
            "{:?}",
            ControlFrame::TokenRefresh(TokenRefresh {
                token: "secret-token".to_owned()
            })
        );
        assert!(!rendered.contains("secret-token"), "{rendered}");
        assert!(rendered.contains("<redacted>"));
    }

    // D-PRL-09 (SRD PRL-03, PRL-04), D-API-05 (SRD PRL-01, PRL-03): `poolState` is union member
    // 7, as the schema numbers it; a reader of protocol version 3 does not know it, which is why
    // a relay sends it only at version 4.
    #[test]
    fn pool_state_is_union_member_seven() {
        let encoded = encode_control_frame(&ControlFrame::PoolState(PoolState::default())).unwrap();
        assert_eq!(u16::from_le_bytes([encoded[16], encoded[17]]), 7);
        assert_eq!(crate::wire::RELAY_PROTOCOL_VERSION, 4);
        assert_eq!(
            ControlFrame::PoolState(PoolState::default()).to_string(),
            "PoolState"
        );
        assert!(PoolState::default().is_heartbeat());
        assert!(
            !PoolState {
                roster: Some(Vec::new()),
                ..PoolState::default()
            }
            .is_heartbeat()
        );
    }

    /// An `ack` as the writer before `joined` encoded it (protocol version 3, pool-link at dynamo
    /// l2-sdd-poc 3c6107005e): accepted revision 9, no rejection. One segment of five words: the
    /// root pointer, the union's discriminant (4, `ack`), its pointer, and the `Ack` struct with
    /// one data word and a null `rejectedReason`; no room for `joined`.
    const PRE_JOINED_ACK: &str = concat!(
        "0000000005000000",
        "0000000001000100",
        "0400000000000000",
        "0000000001000100",
        "0900000000000000",
        "0000000000000000",
    );

    // D-PRL-03 (SRD PRL-03): Q-12. `joined` is additive (schema rule 2): an ack from an older
    // writer decodes with `joined` false, and a reader that ignores the field reads the rest as
    // before.
    #[test]
    fn an_ack_without_joined_decodes_as_not_joined() {
        let decoded = decode_control_frame(&hex_bytes(PRE_JOINED_ACK)).unwrap();
        assert_eq!(
            decoded,
            ControlFrame::Ack(Ack {
                accepted_revision: 9,
                rejected_reason: None,
                joined: false,
            })
        );
        let joined = ControlFrame::Ack(Ack {
            accepted_revision: 9,
            rejected_reason: None,
            joined: true,
        });
        assert_eq!(
            decode_control_frame(&encode_control_frame(&joined).unwrap()).unwrap(),
            joined
        );
    }

    // D-SG-17 (SRD SEC-L2-08), D-PRL-09 (SRD PRL-04): the pool state's lists are bounded on write
    // and on read, the model entries of the whole frame by one budget, and a proxy entry always
    // names its replica.
    #[test]
    fn pool_state_limits_are_enforced() {
        let proxy = |models: usize| ProxyState {
            replica_id: "p".to_owned(),
            models: Some(vec![ModelState::default(); models]),
            ..ProxyState::default()
        };
        let cases = [
            (
                PoolState {
                    roster: Some(vec!["p".to_owned(); MAX_POOL_PROXIES + 1]),
                    ..PoolState::default()
                },
                "too many roster proxies",
            ),
            (
                PoolState {
                    proxies: vec![proxy(0); MAX_PROXY_STATES_PER_FRAME + 1],
                    ..PoolState::default()
                },
                "too many proxy states",
            ),
            (
                PoolState {
                    proxies: vec![proxy(600), proxy(600)],
                    ..PoolState::default()
                },
                "too many state entries",
            ),
            (
                PoolState {
                    models: vec![PoolModelState {
                        roles: vec![RoleState::default(); MAX_ROLES_PER_MODEL + 1],
                        ..PoolModelState::default()
                    }],
                    ..PoolState::default()
                },
                "too many roles",
            ),
            (
                PoolState {
                    proxies: vec![ProxyState::default()],
                    ..PoolState::default()
                },
                "proxy state without replica_id",
            ),
        ];
        for (state, expected) in cases {
            assert_violation(
                encode_control_frame(&ControlFrame::PoolState(state)),
                expected,
            );
        }

        // Read side: two proxies whose models together exceed the frame's entry budget, each
        // under its own list limit, written with the raw builder.
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        {
            let mut proxies = builder
                .get_root()
                .unwrap()
                .init_pool_state()
                .init_proxies(2);
            for index in 0..2 {
                let mut proxy = proxies.reborrow().get(index);
                proxy.set_replica_id("p");
                proxy.init_models(600);
            }
        }
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(decode_control_frame(&encoded), "too many state entries");

        let mut builder = typed_builder::<schema::control_frame::Owned>();
        builder
            .get_root()
            .unwrap()
            .init_pool_state()
            .init_proxies(1)
            .get(0)
            .init_models(1);
        let encoded = capnp::serialize::write_message_to_words(builder.borrow_inner());
        assert_violation(
            decode_control_frame(&encoded),
            "proxy state without replica_id",
        );

        // Exactly at the entry budget is accepted.
        let at_budget = ControlFrame::PoolState(PoolState {
            proxies: vec![proxy(512), proxy(512)],
            ..PoolState::default()
        });
        assert_eq!(
            decode_control_frame(&encode_control_frame(&at_budget).unwrap()).unwrap(),
            at_budget
        );
    }

    // D-PRL-04 (SRD PRL-04), D-SG-07 (SRD SEL-04): a proxy entry without models (a time refresh)
    // stays distinct from one whose whole state is empty, and unknown stays unknown.
    #[test]
    fn a_time_refresh_differs_from_an_empty_proxy_state() {
        for models in [None, Some(Vec::new())] {
            let frame = ControlFrame::PoolState(PoolState {
                revision: 1,
                proxies: vec![ProxyState {
                    replica_id: "p".to_owned(),
                    incarnation: None,
                    observed_at_unix_ms: Some(5),
                    models: models.clone(),
                }],
                ..PoolState::default()
            });
            let ControlFrame::PoolState(decoded) =
                decode_control_frame(&encode_control_frame(&frame).unwrap()).unwrap()
            else {
                panic!("expected poolState");
            };
            assert_eq!(decoded.proxies[0].models, models);
            assert_eq!(decoded.proxies[0].incarnation, None);
        }
    }

    // D-API-04, D-API-05 (SRD PXY-01, PRL-01): the v2 sequence over a real QUIC stream:
    // handshake, ack, then control frames until the stream finishes.
    #[tokio::test]
    async fn handshake_and_control_frames_over_quic() {
        let (client, server, _client_endpoint, _server_endpoint) = quic_pair().await;
        let request = HandshakeRequest {
            inference_server_id: "pod-uid-1".to_owned(),
            auth_token: Some("pool-token".to_owned()),
            protocol_version: crate::wire::PROTOCOL_VERSION,
            replica_id: Some("pod-uid-1".to_owned()),
            incarnation: 99,
        };
        let ack = HandshakeAck {
            accepted: true,
            reason: String::new(),
            protocol_version: crate::wire::negotiate_protocol_version(request.protocol_version)
                .unwrap(),
            stargate_id: Some("sg-a-0".to_owned()),
            lease_ms: 30_000,
            heartbeat_ms: 1_000,
        };

        let (mut handshake_tx, mut handshake_rx) = client.open_bi().await.unwrap();
        write_handshake(&mut handshake_tx, &request).await.unwrap();
        let (mut server_tx, mut server_rx) = server.accept_bi().await.unwrap();
        assert_eq!(read_handshake(&mut server_rx).await.unwrap(), request);
        write_handshake_ack(&mut server_tx, &ack).await.unwrap();
        assert_eq!(read_handshake_ack(&mut handshake_rx).await.unwrap(), ack);

        let (mut control_tx, _control_rx) = client.open_bi().await.unwrap();
        let frames = every_frame();
        for frame in &frames {
            write_control_frame(&mut control_tx, frame).await.unwrap();
        }
        control_tx.finish().unwrap();
        let (_server_control_tx, mut server_control_rx) = server.accept_bi().await.unwrap();
        for frame in &frames {
            assert_eq!(
                read_control_frame(&mut server_control_rx)
                    .await
                    .unwrap()
                    .as_ref(),
                Some(frame)
            );
        }
        assert_eq!(
            read_control_frame(&mut server_control_rx).await.unwrap(),
            None
        );
    }

    // D-SG-17 (SRD SEC-L2-08): stream readers reject oversize control frames and handshakes
    // from the segment table, before reading or allocating the claimed size.
    #[tokio::test]
    async fn stream_readers_reject_oversize_frames_before_allocation() {
        let (client, server, _client_endpoint, _server_endpoint) = quic_pair().await;
        let mut claim = vec![0_u8; 8];
        claim[4..8].copy_from_slice(&(64_u32 * 1024 * 1024).to_le_bytes());

        let (mut tx, _rx) = client.open_bi().await.unwrap();
        tx.write_all(&claim).await.unwrap();
        let (_server_tx, mut server_rx) = server.accept_bi().await.unwrap();
        assert_too_large(read_control_frame(&mut server_rx).await);

        let (mut tx, _rx) = client.open_bi().await.unwrap();
        tx.write_all(&claim).await.unwrap();
        let (_server_tx, mut server_rx) = server.accept_bi().await.unwrap();
        assert_too_large(read_handshake(&mut server_rx).await);
    }
}
