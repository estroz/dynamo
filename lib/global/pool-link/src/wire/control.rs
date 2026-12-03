// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control-stream frames (SDD 3.8, D-API-05; SRD PRL-01, PRL-03, DSC-04, DSC-07, DSC-11, DSC-12).
//!
//! The control stream is the first bidirectional stream a pool proxy opens after a handshake that
//! negotiated protocol version 2 or later. It is framed like request streams: a sequence of
//! Cap'n Proto messages, each one [`ControlFrame`]. The proxy sends [`PoolHello`] first and on any
//! change of its announcement (D-PRL-01), then [`StateUpdate`]s, change-driven with a heartbeat
//! (D-PRL-03), and [`Withdraw`] when its pool declaration is deleted (D-PRL-02). Stargate answers
//! with [`Ack`] and, on shutdown, [`GoAway`] (D-SG-21). Membership and incarnation rules are in
//! SDD 3.3, D-SG-08: a higher incarnation replaces a replica's state, a lower one is dropped.
//!
//! This module defines the frames and their codec only. The relay role that sends them
//! (`control`, D-PRL-01..03) and the Stargate acceptor that consumes them live elsewhere, and the
//! pool state type (`state`, D-PRL-08) maps to and from [`ModelStats`] in a later step.
//!
//! Size cap (SRD SEC-L2-08, D-SG-17): every frame is at most [`MAX_CONTROL_FRAME_BYTES`]. Readers
//! reject a larger frame from its segment table, before allocating or parsing it; writers refuse
//! to send one. The cap is not the 1 GB request-stream limit.
//!
//! Absent means unknown (SRD SEL-04): every optional value decodes to `None`, never to zero.
//!
//! Design notes:
//! - "Per-model metadata" in D-API-05 is not specified further; [`ModelAnnouncement::metadata`]
//!   is a free-form string map until the SDD names its keys.
//! - D-PRL-03 says heartbeats "carry changed values or nothing". This codec makes the unit of
//!   change one model: each [`ModelState`] replaces that model's state as a whole, models not
//!   listed are unchanged, and an empty update is a heartbeat. Per-field deltas would make
//!   "absent" ambiguous between "unchanged" and "unknown", which SEL-04 forbids.
//! - D-API-05 shows `withdraw` and `tokenRefresh` as `Text`; they are structs here so they can
//!   gain fields compatibly.

use std::collections::BTreeMap;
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
/// [`ProtocolError::ProtocolViolation`] on write and a [`ProtocolError::Capnp`] error on read,
/// and the reader never allocates more than the cap for it.
pub const MAX_CONTROL_FRAME_BYTES: usize = 256 * 1024;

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
        })
    }
}

/// Desired state from the pool declaration (D-PRL-06, D-SG-23).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesiredState {
    /// Take new and continuing conversations.
    Active,
    /// Take no new conversations; continuing turns until the drain deadline.
    Draining,
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-09): the announcement; D-SG-08 (SRD DSC-07): incarnation and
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
    /// every frame that changes state.
    pub revision: u64,
    /// Backend kind name from pool-link `names` (D-PRL-07).
    pub backend_kind: String,
    /// Feature names from pool-link `names` that every replica of the pool supports (D-SG-24).
    pub features: Vec<String>,
    /// Routing key of the pool; `None` when it has none.
    pub routing_key: Option<String>,
    /// Models the pool serves.
    pub models: Vec<ModelAnnouncement>,
    /// Desired state; `None` when the writer did not say (Stargate then keeps its last value).
    pub desired_state: Option<DesiredState>,
    /// Drain deadline in Unix milliseconds; `None` for no deadline (Stargate default applies).
    pub drain_deadline_unix_ms: Option<u64>,
    /// Ramp weight in percent, 0 to [`MAX_POOL_WEIGHT`] (D-SG-25); `None` means unknown, which
    /// Stargate treats as 100.
    pub weight: Option<u8>,
    /// IDs of the Stargate replicas this proxy replica holds tunnels to.
    pub connected_stargates: Vec<String>,
}

/// One model in a [`PoolHello`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelAnnouncement {
    /// Model name as clients request it.
    pub name: String,
    /// Per-model attributes, in order. Keys are free-form until the SDD names them.
    pub metadata: Vec<(String, String)>,
}

// D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): state publication.
/// Per-model state. Each [`ModelState`] replaces that model's state; models not listed are
/// unchanged. An update with no models is a heartbeat that only renews freshness.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StateUpdate {
    /// Revision within the incarnation; Stargate acks the highest it applied.
    pub revision: u64,
    /// Changed models.
    pub models: Vec<ModelState>,
}

/// Serving status of a model in a pool, as in Stargate's `InferenceServerStatus` plus draining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    Active,
    Inactive,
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
    pub model: String,
    pub status: Option<ModelStatus>,
    pub admission: Option<Admission>,
    /// When `status` and `admission` were observed, Unix milliseconds.
    pub state_observed_at_unix_ms: Option<u64>,
    pub stats: Option<ModelStats>,
    /// When `stats` were observed, Unix milliseconds.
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
    /// 15: engine-side observation time, Unix milliseconds.
    pub stats_observed_at_unix_ms: Option<u64>,
    /// 16: sticky capability labels.
    pub stats_capabilities: Option<Vec<String>>,
    /// 17: sticky source labels.
    pub stats_sources: Option<Vec<String>>,
    /// 18: greatest max-eligible mean input tokens per second.
    pub max_input_tps: Option<f64>,
}

/// Ends the pool's membership at once (D-SG-08, D-PRL-02).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Withdraw {
    /// Human-readable reason, for logs and the operator API.
    pub reason: String,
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

/// Stargate's answer to a proxy frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ack {
    /// Highest revision Stargate applied from the replica's current incarnation.
    pub accepted_revision: u64,
    /// `None` when accepted; otherwise why the frame was rejected.
    pub rejected_reason: Option<String>,
}

// D-SG-21 (SRD RES-08, DSC-03, SVC-03): Stargate drain notice.
/// Stargate is shutting down: keep serving in-flight streams until the deadline and dial the
/// rest of the discovered replicas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoAway {
    pub reason: String,
    /// Drain deadline, Unix milliseconds; `None` when not given.
    pub drain_deadline_unix_ms: Option<u64>,
}

fn violation(message: impl Into<String>) -> ProtocolError {
    ProtocolError::ProtocolViolation(message.into())
}

fn nonzero(value: u64) -> Option<u64> {
    (value != 0).then_some(value)
}

fn list_len(len: usize, label: &str) -> Result<u32, ProtocolError> {
    // The frame cap bounds every list far below u32::MAX; this only guards the cast.
    u32::try_from(len).map_err(|_| violation(format!("too many {label} in control frame")))
}

fn text_list(
    list: capnp::text_list::Reader<'_>,
    label: &str,
) -> Result<Vec<String>, ProtocolError> {
    list.iter()
        .map(|text| protocol_text(text?, label))
        .collect()
}

fn set_text_list(
    mut list: capnp::text_list::Builder<'_>,
    values: &[String],
) -> Result<(), ProtocolError> {
    for (index, value) in values.iter().enumerate() {
        list.set(list_len(index, "entries")?, value);
    }
    Ok(())
}

impl ControlFrame {
    /// Builds the Cap'n Proto message for this frame. Fails on values the schema cannot carry
    /// meaningfully (weight over 100). Does not check the size cap; [`encode_control_frame`] does.
    pub fn to_builder(&self) -> Result<TypedBuilder<schema::control_frame::Owned>, ProtocolError> {
        let mut builder = typed_builder::<schema::control_frame::Owned>();
        let root = builder.get_root()?;
        match self {
            Self::PoolHello(hello) => hello.write(root.init_pool_hello())?,
            Self::StateUpdate(update) => update.write(root.init_state_update())?,
            Self::Withdraw(withdraw) => root.init_withdraw().set_reason(&withdraw.reason),
            Self::TokenRefresh(refresh) => root.init_token_refresh().set_token(&refresh.token),
            Self::Ack(ack) => {
                let mut out = root.init_ack();
                out.set_accepted_revision(ack.accepted_revision);
                if let Some(reason) = &ack.rejected_reason {
                    out.set_rejected_reason(reason);
                }
            }
            Self::GoAway(go_away) => {
                let mut out = root.init_go_away();
                out.set_reason(&go_away.reason);
                out.set_drain_deadline_unix_ms(go_away.drain_deadline_unix_ms.unwrap_or(0));
            }
        }
        Ok(builder)
    }

    /// Decodes a frame. Unknown union members and enumerants (from a newer writer that broke
    /// rule 3 of the module docs) are protocol violations, as is non-UTF-8 text.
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
            Which::Withdraw(withdraw) => Self::Withdraw(Withdraw {
                reason: protocol_text(withdraw?.get_reason()?, "withdraw reason")?,
            }),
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
                })
            }
            Which::GoAway(go_away) => {
                let go_away = go_away?;
                Self::GoAway(GoAway {
                    reason: protocol_text(go_away.get_reason()?, "goAway reason")?,
                    drain_deadline_unix_ms: nonzero(go_away.get_drain_deadline_unix_ms()),
                })
            }
        })
    }
}

impl PoolHello {
    fn write(&self, mut out: schema::pool_hello::Builder<'_>) -> Result<(), ProtocolError> {
        out.set_replica_id(&self.replica_id);
        out.set_incarnation(self.incarnation);
        out.set_revision(self.revision);
        out.set_backend_kind(&self.backend_kind);
        set_text_list(
            out.reborrow()
                .init_features(list_len(self.features.len(), "features")?),
            &self.features,
        )?;
        if let Some(routing_key) = &self.routing_key {
            out.set_routing_key(routing_key);
        }
        let mut models = out
            .reborrow()
            .init_models(list_len(self.models.len(), "models")?);
        for (index, model) in self.models.iter().enumerate() {
            let mut entry = models.reborrow().get(list_len(index, "models")?);
            entry.set_name(&model.name);
            let mut metadata = entry
                .init_metadata()
                .init_entries(list_len(model.metadata.len(), "metadata entries")?);
            for (index, (key, value)) in model.metadata.iter().enumerate() {
                let mut pair = metadata
                    .reborrow()
                    .get(list_len(index, "metadata entries")?);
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
        set_text_list(
            out.reborrow().init_connected_stargates(list_len(
                self.connected_stargates.len(),
                "connected stargates",
            )?),
            &self.connected_stargates,
        )?;
        Ok(())
    }

    fn read(hello: schema::pool_hello::Reader<'_>) -> Result<Self, ProtocolError> {
        let mut models = Vec::new();
        for model in hello.get_models()? {
            let mut metadata = Vec::new();
            if model.has_metadata() {
                for entry in model.get_metadata()?.get_entries()? {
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
            replica_id: protocol_text(hello.get_replica_id()?, "pool hello replica_id")?,
            incarnation: hello.get_incarnation(),
            revision: hello.get_revision(),
            backend_kind: protocol_text(hello.get_backend_kind()?, "pool hello backend kind")?,
            features: text_list(hello.get_features()?, "pool hello feature")?,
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
                "pool hello connected stargate",
            )?,
        })
    }
}

impl StateUpdate {
    fn write(&self, mut out: schema::state_update::Builder<'_>) -> Result<(), ProtocolError> {
        out.set_revision(self.revision);
        let mut models = out.init_models(list_len(self.models.len(), "models")?);
        for (index, state) in self.models.iter().enumerate() {
            let mut entry = models.reborrow().get(list_len(index, "models")?);
            entry.set_model(&state.model);
            entry.set_status(match state.status {
                None => schema::ModelStatus::Unknown,
                Some(ModelStatus::Active) => schema::ModelStatus::Active,
                Some(ModelStatus::Inactive) => schema::ModelStatus::Inactive,
                Some(ModelStatus::Draining) => schema::ModelStatus::Draining,
            });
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

    fn read(update: schema::state_update::Reader<'_>) -> Result<Self, ProtocolError> {
        let mut models = Vec::new();
        for entry in update.get_models()? {
            let status = match entry
                .get_status()
                .map_err(|error| violation(format!("unknown model status: {error}")))?
            {
                schema::ModelStatus::Unknown => None,
                schema::ModelStatus::Active => Some(ModelStatus::Active),
                schema::ModelStatus::Inactive => Some(ModelStatus::Inactive),
                schema::ModelStatus::Draining => Some(ModelStatus::Draining),
            };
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
                status,
                admission,
                state_observed_at_unix_ms: nonzero(entry.get_state_observed_at_unix_ms()),
                stats: entry
                    .has_stats()
                    .then(|| ModelStats::read(entry.get_stats()?))
                    .transpose()?,
                stats_observed_at_unix_ms: nonzero(entry.get_stats_observed_at_unix_ms()),
            });
        }
        Ok(Self {
            revision: update.get_revision(),
            models,
        })
    }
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
                .init_queue_time_estimate_ms_by_priority(list_len(map.len(), "priorities")?);
            for (index, (priority, queue_time_ms)) in map.iter().enumerate() {
                let mut entry = list.reborrow().get(list_len(index, "priorities")?);
                entry.set_priority(*priority);
                entry.set_queue_time_ms(*queue_time_ms);
            }
            presence |= stat_bit(12);
        }
        scalar!(input_processing_queries, set_input_processing_queries, 13);
        scalar!(output_generation_queries, set_output_generation_queries, 14);
        scalar!(stats_observed_at_unix_ms, set_stats_observed_at_unix_ms, 15);
        if let Some(values) = &self.stats_capabilities {
            set_text_list(
                out.reborrow()
                    .init_stats_capabilities(list_len(values.len(), "capabilities")?),
                values,
            )?;
            presence |= stat_bit(16);
        }
        if let Some(values) = &self.stats_sources {
            set_text_list(
                out.reborrow()
                    .init_stats_sources(list_len(values.len(), "sources")?),
                values,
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
            let mut map = BTreeMap::new();
            for entry in stats.get_queue_time_estimate_ms_by_priority()? {
                map.insert(entry.get_priority(), entry.get_queue_time_ms());
            }
            Some(map)
        } else {
            None
        };
        let stats_capabilities = known(16)
            .then(|| text_list(stats.get_stats_capabilities()?, "stats capability"))
            .transpose()?;
        let stats_sources = known(17)
            .then(|| text_list(stats.get_stats_sources()?, "stats source"))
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
            desired_state: Some(DesiredState::Draining),
            drain_deadline_unix_ms: Some(1_764_720_300_000),
            weight: Some(25),
            connected_stargates: vec!["sg-a-0".to_owned(), "sg-b-1".to_owned()],
        }
    }

    fn every_frame() -> Vec<ControlFrame> {
        vec![
            ControlFrame::PoolHello(pool_hello()),
            ControlFrame::PoolHello(PoolHello::default()),
            ControlFrame::StateUpdate(StateUpdate {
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
            }),
            ControlFrame::Withdraw(Withdraw {
                reason: "declaration deleted".to_owned(),
            }),
            ControlFrame::TokenRefresh(TokenRefresh {
                token: "new-token".to_owned(),
            }),
            ControlFrame::Ack(Ack {
                accepted_revision: 9,
                rejected_reason: None,
            }),
            ControlFrame::Ack(Ack {
                accepted_revision: 7,
                rejected_reason: Some("stale incarnation".to_owned()),
            }),
            ControlFrame::GoAway(GoAway {
                reason: "shutdown".to_owned(),
                drain_deadline_unix_ms: Some(1_764_720_600_000),
            }),
            ControlFrame::GoAway(GoAway::default()),
        ]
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
            })
        };
        let near_cap = frame_with_name(MAX_CONTROL_FRAME_BYTES - 1024);
        let encoded = encode_control_frame(&near_cap).unwrap();
        assert_eq!(decode_control_frame(&encoded).unwrap(), near_cap);

        let oversize = frame_with_name(MAX_CONTROL_FRAME_BYTES);
        assert_violation(encode_control_frame(&oversize), "control frame too large");

        let raw =
            capnp::serialize::write_message_to_words(oversize.to_builder().unwrap().borrow_inner());
        assert!(matches!(
            decode_control_frame(&raw),
            Err(ProtocolError::Capnp(_))
        ));

        // A segment table that claims 1 GiB is rejected without the bytes being present.
        let mut header = vec![0_u8; 8];
        header[4..8].copy_from_slice(&(128_u32 * 1024 * 1024).to_le_bytes());
        assert!(matches!(
            decode_control_frame(&header),
            Err(ProtocolError::Capnp(_))
        ));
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
            protocol_version: crate::wire::negotiate_protocol_version(request.protocol_version),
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
        assert!(matches!(
            read_control_frame(&mut server_rx).await,
            Err(ProtocolError::Capnp(_))
        ));

        let (mut tx, _rx) = client.open_bi().await.unwrap();
        tx.write_all(&claim).await.unwrap();
        let (_server_tx, mut server_rx) = server.accept_bi().await.unwrap();
        assert!(matches!(
            read_handshake(&mut server_rx).await,
            Err(ProtocolError::Capnp(_))
        ));
    }
}
