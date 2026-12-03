// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `PoolShare`: the one pool state type L2 uses, and its conversions.
//!
//! Today the same facts have four shapes (Stargate's `ModelStats`, Dynamo's `FrontendLoadFrame`,
//! kvrelay's `ServingLoadUpdate`, the global router's `LoadReport`), and every conversion between
//! them can drop a field or turn "missing" into zero. This module defines the one type and writes
//! each conversion once.
//!
//! Implements:
//! - SDD 3.6, D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): [`PoolShare`], one pool proxy
//!   replica's share of one model's state: status, admission state, and the Stargate
//!   `ModelStats` fields 1 to 18 with the same names and meanings, each group with its observation
//!   time. Every value is an `Option`: `None` means unknown, never zero (SRD SEL-04).
//! - SDD 3.6, D-PRL-03 (SRD PRL-03): the content of `stateUpdate` (per-model status, ModelStats
//!   fields, admission state, observation times); the wire encoding is in `wire`.
//! - SDD 3.6, D-PRL-05 (SRD PRL-07): load comes from the proxy's own accounting; engine metrics
//!   are optional additions in the same type.
//!
//! Conversions, written once:
//! - [`LegacyModelStats`], a plain struct with exactly the protobuf `ModelStats` field types
//!   (nvcf `stargate.proto`), so nvcf maps its generated protobuf type in one place without
//!   pool-link depending on nvcf: [`PoolShare::from_legacy`] and [`PoolShare::to_legacy`].
//! - Dynamo's `FrontendLoadFrame` (crate `dynamo-metrics`), behind the `dynamo` feature, so Pylon
//!   links no Dynamo code (SRD PXY-12): `pool_shares_from_frontend_load`.
//!
//! # Which `ModelStats` fields `FrontendLoadFrame` fills
//!
//! | # | Field | From `FrontendLoadFrame` |
//! |---|---|---|
//! | 1 | `last_mean_input_tps` | `None`: the frame has token totals, not prefill throughput |
//! | 2 | `output_tps` | Growth of `totals.output_tokens` over the time since the previous frame of the same frontend incarnation; `None` without one |
//! | 3 | `queue_size` | `gauges.requests_awaiting_first_token` (same meaning as Pylon: includes prefilling requests) |
//! | 4 | `queued_input_size` | `gauges.awaiting_first_token_input_tokens` |
//! | 5 | `max_output_tps` | `None` |
//! | 6-8 | `kv_cache_*_tokens` | `None`: worker KV state is not in the frame |
//! | 9 | `num_running_queries` | `requests_awaiting_first_token + requests_generating` |
//! | 10 | `max_engine_concurrency` | `None` |
//! | 11 | `total_query_input_size` | `gauges.inflight_input_tokens` |
//! | 12 | `queue_time_estimate_ms_by_priority` | `None` |
//! | 13 | `input_processing_queries` | `gauges.requests_awaiting_first_token` (the frontend cannot tell queued from prefilling) |
//! | 14 | `output_generation_queries` | `gauges.requests_generating` |
//! | 15 | `stats_observed_at_unix_ms` | The caller's observation time of the frame |
//! | 16 | `stats_capabilities` | `None` |
//! | 17 | `stats_sources` | `["frontend_load"]` |
//! | 18 | `max_input_tps` | `None` |
//!
//! Status comes from `is_serving_ready && model.is_ready` and the caller's draining flag; the
//! admission state is not in the frame and stays `None` (the relay role sets it from its own
//! admission, D-PXY-03).
//!
//! Design note (D-PRL-08): the SDD lists "queued" and "awaiting first token" as separate counters.
//! Neither Pylon's `ModelStats` nor the Dynamo frontend distinguishes them today (`queue_size`
//! already includes prefilling requests), so this type keeps the ModelStats fields only and adds
//! no separate queued counter; one can be added with its own field number when a proxy measures it.

use std::collections::BTreeMap;

/// Readiness of a model on a pool proxy replica (SRD PRL-03).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelStatus {
    /// Ready and accepting new work.
    Active,
    /// Not ready (engine down, model not loaded, or not yet connected).
    Inactive,
    /// Finishing accepted work; accepts no new conversations (D-PXY-06).
    Draining,
}

impl ModelStatus {
    /// Stable wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Inactive => "inactive",
            Self::Draining => "draining",
        }
    }
}

/// The pool-published coarse admission state (D-SG-12, research D6 section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdmissionState {
    /// Accepts new conversations and continuing turns.
    Open,
    /// Accepts continuing turns only; new conversations go elsewhere.
    NewFull,
    /// Accepts nothing new.
    HardFull,
}

impl AdmissionState {
    /// Stable wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::NewFull => "new_full",
            Self::HardFull => "hard_full",
        }
    }
}

/// Load counters and rates: `ModelStats` fields 1-5, 9-11 and 13-18, same names and meanings.
///
/// The group's observation time is field 15, `stats_observed_at_unix_ms`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadStats {
    /// 1. Sticky last valid mean input (prefill) tokens per second. Valid means > 0 and finite.
    pub last_mean_input_tps: Option<f64>,
    /// 2. Output tokens per second.
    pub output_tps: Option<f64>,
    /// 3. Live requests that have not produced first output yet (includes prefilling ones).
    pub queue_size: Option<u64>,
    /// 4. Prompt tokens of the requests counted in `queue_size`.
    pub queued_input_size: Option<u64>,
    /// 5. Maximum observed output tokens per second (fallback routing capacity).
    pub max_output_tps: Option<f64>,
    /// 9. Requests in flight.
    pub num_running_queries: Option<u64>,
    /// 10. Scheduler concurrency capacity.
    pub max_engine_concurrency: Option<u64>,
    /// 11. Prompt tokens of every request in flight.
    pub total_query_input_size: Option<u64>,
    /// 13. Live requests still in input/prefill processing.
    pub input_processing_queries: Option<u64>,
    /// 14. Live requests in output/decode generation.
    pub output_generation_queries: Option<u64>,
    /// 15. When these values were observed, Unix milliseconds.
    pub stats_observed_at_unix_ms: Option<u64>,
    /// 16. Sticky capability labels of the stat surfaces observed.
    pub stats_capabilities: Option<Vec<String>>,
    /// 17. Sticky source labels of the stat observations seen.
    pub stats_sources: Option<Vec<String>>,
    /// 18. Greatest max-eligible `last_mean_input_tps` of the current model generation.
    pub max_input_tps: Option<f64>,
}

/// Shared engine KV state: `ModelStats` fields 6-8, with its own observation time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvStats {
    /// 6. KV cache capacity in tokens.
    pub kv_cache_capacity_tokens: Option<u64>,
    /// 7. KV cache tokens in use.
    pub kv_cache_used_tokens: Option<u64>,
    /// 8. KV cache tokens free.
    pub kv_cache_free_tokens: Option<u64>,
    /// When the KV values were observed, Unix milliseconds.
    pub observed_at_unix_ms: Option<u64>,
}

/// Queue-time estimates: `ModelStats` field 12, with its own observation time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueEstimates {
    /// 12. Estimated queue time in milliseconds, by request priority rank.
    pub queue_time_estimate_ms_by_priority: Option<BTreeMap<u32, u64>>,
    /// When the estimates were observed, Unix milliseconds.
    pub observed_at_unix_ms: Option<u64>,
}

// D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): the one pool state type; absent means unknown.
/// One pool proxy replica's share of one model's state.
///
/// Stargate sums shares across a pool's replicas (D-PRL-04, D-SG-07). Every value is optional:
/// `None` is unknown and must never be read as zero (SRD SEL-04). Each group carries its own
/// observation time, so a stale group can be dropped without dropping the others.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolShare {
    /// The model name as the pool serves it.
    pub model: String,
    /// Readiness.
    pub status: Option<ModelStatus>,
    /// Coarse admission state.
    pub admission: Option<AdmissionState>,
    /// When `status` and `admission` were observed, Unix milliseconds.
    pub readiness_observed_at_unix_ms: Option<u64>,
    /// Load counters and rates.
    pub load: LoadStats,
    /// Engine KV state.
    pub kv: KvStats,
    /// Engine queue-time estimates.
    pub queue: QueueEstimates,
}

/// Stargate's `ModelStats` with exactly its protobuf field types (nvcf `stargate.proto`,
/// fields 1-18), so nvcf's mapping to and from its generated type is a field-by-field copy.
///
/// Proto3 scalars cannot be absent, so zero is ambiguous here; [`PoolShare::from_legacy`] decides
/// once which zeros mean "not reported".
#[derive(Clone, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct LegacyModelStats {
    pub last_mean_input_tps: f64,
    pub output_tps: f64,
    pub queue_size: u64,
    pub queued_input_size: u64,
    pub max_output_tps: f64,
    pub kv_cache_capacity_tokens: u64,
    pub kv_cache_used_tokens: u64,
    pub kv_cache_free_tokens: u64,
    pub num_running_queries: u64,
    pub max_engine_concurrency: u64,
    pub total_query_input_size: u64,
    pub queue_time_estimate_ms_by_priority: BTreeMap<u32, u64>,
    pub input_processing_queries: u64,
    pub output_generation_queries: u64,
    pub stats_observed_at_unix_ms: u64,
    pub stats_capabilities: Vec<String>,
    pub stats_sources: Vec<String>,
    pub max_input_tps: Option<f64>,
}

/// Legacy `InferenceServerStatus` (nvcf `stargate.proto`): `UNKNOWN = 0`, `ACTIVE = 1`,
/// `INACTIVE = 2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LegacyStatus {
    /// `INFERENCE_SERVER_STATUS_UNKNOWN`.
    #[default]
    Unknown,
    /// `INFERENCE_SERVER_STATUS_ACTIVE`.
    Active,
    /// `INFERENCE_SERVER_STATUS_INACTIVE`.
    Inactive,
}

fn non_zero(value: u64) -> Option<u64> {
    (value != 0).then_some(value)
}

fn valid_rate(value: f64) -> Option<f64> {
    (value > 0.0 && value.is_finite()).then_some(value)
}

fn non_empty<T>(values: Vec<T>) -> Option<Vec<T>> {
    (!values.is_empty()).then_some(values)
}

impl PoolShare {
    /// An all-unknown share for `model`.
    pub fn unknown(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    // D-PRL-08 (SRD SEL-04): the one place that decides which legacy zeros mean "not reported".
    /// Convert a legacy `ModelStats` (Stargate, for PSA-13 sidecars).
    ///
    /// Zeros read as unknown, following the proto comments and Pylon's producers:
    /// `last_mean_input_tps` and `max_output_tps` (0 is not a valid rate), `max_engine_concurrency`
    /// ("0 means the backend did not report"), `stats_observed_at_unix_ms` ("0 means the backend
    /// did not report freshness"), the KV group when `kv_cache_capacity_tokens` is 0, an empty
    /// queue-estimate map and empty label lists. Every other zero is a real zero (an idle pool).
    /// The legacy status has no draining value and no admission state; `Unknown` maps to `None`.
    pub fn from_legacy(
        model: impl Into<String>,
        status: LegacyStatus,
        stats: LegacyModelStats,
    ) -> Self {
        let observed_at = non_zero(stats.stats_observed_at_unix_ms);
        let kv_known = stats.kv_cache_capacity_tokens != 0;
        Self {
            model: model.into(),
            status: match status {
                LegacyStatus::Unknown => None,
                LegacyStatus::Active => Some(ModelStatus::Active),
                LegacyStatus::Inactive => Some(ModelStatus::Inactive),
            },
            admission: None,
            readiness_observed_at_unix_ms: observed_at,
            load: LoadStats {
                last_mean_input_tps: valid_rate(stats.last_mean_input_tps),
                output_tps: stats.output_tps.is_finite().then_some(stats.output_tps),
                queue_size: Some(stats.queue_size),
                queued_input_size: Some(stats.queued_input_size),
                max_output_tps: valid_rate(stats.max_output_tps),
                num_running_queries: Some(stats.num_running_queries),
                max_engine_concurrency: non_zero(stats.max_engine_concurrency),
                total_query_input_size: Some(stats.total_query_input_size),
                input_processing_queries: Some(stats.input_processing_queries),
                output_generation_queries: Some(stats.output_generation_queries),
                stats_observed_at_unix_ms: observed_at,
                stats_capabilities: non_empty(stats.stats_capabilities),
                stats_sources: non_empty(stats.stats_sources),
                max_input_tps: stats.max_input_tps,
            },
            kv: KvStats {
                kv_cache_capacity_tokens: kv_known.then_some(stats.kv_cache_capacity_tokens),
                kv_cache_used_tokens: kv_known.then_some(stats.kv_cache_used_tokens),
                kv_cache_free_tokens: kv_known.then_some(stats.kv_cache_free_tokens),
                observed_at_unix_ms: kv_known.then_some(observed_at).flatten(),
            },
            queue: QueueEstimates {
                observed_at_unix_ms: (!stats.queue_time_estimate_ms_by_priority.is_empty())
                    .then_some(observed_at)
                    .flatten(),
                queue_time_estimate_ms_by_priority: (!stats
                    .queue_time_estimate_ms_by_priority
                    .is_empty())
                .then_some(stats.queue_time_estimate_ms_by_priority),
            },
        }
    }

    /// Convert to a legacy `ModelStats` and status, for Stargate's existing algorithms.
    ///
    /// Lossy by construction: every `None` becomes the proto default (0, empty), which those
    /// algorithms already read as "not reported" for the fields listed in [`Self::from_legacy`];
    /// for the counters, unknown becomes 0. `Draining` maps to `Inactive` (the legacy enum has no
    /// draining value). Use it only at the boundary to legacy code.
    pub fn to_legacy(&self) -> (LegacyStatus, LegacyModelStats) {
        let status = match self.status {
            None => LegacyStatus::Unknown,
            Some(ModelStatus::Active) => LegacyStatus::Active,
            Some(ModelStatus::Inactive | ModelStatus::Draining) => LegacyStatus::Inactive,
        };
        let load = &self.load;
        let stats = LegacyModelStats {
            last_mean_input_tps: load.last_mean_input_tps.unwrap_or_default(),
            output_tps: load.output_tps.unwrap_or_default(),
            queue_size: load.queue_size.unwrap_or_default(),
            queued_input_size: load.queued_input_size.unwrap_or_default(),
            max_output_tps: load.max_output_tps.unwrap_or_default(),
            kv_cache_capacity_tokens: self.kv.kv_cache_capacity_tokens.unwrap_or_default(),
            kv_cache_used_tokens: self.kv.kv_cache_used_tokens.unwrap_or_default(),
            kv_cache_free_tokens: self.kv.kv_cache_free_tokens.unwrap_or_default(),
            num_running_queries: load.num_running_queries.unwrap_or_default(),
            max_engine_concurrency: load.max_engine_concurrency.unwrap_or_default(),
            total_query_input_size: load.total_query_input_size.unwrap_or_default(),
            queue_time_estimate_ms_by_priority: self
                .queue
                .queue_time_estimate_ms_by_priority
                .clone()
                .unwrap_or_default(),
            input_processing_queries: load.input_processing_queries.unwrap_or_default(),
            output_generation_queries: load.output_generation_queries.unwrap_or_default(),
            stats_observed_at_unix_ms: load.stats_observed_at_unix_ms.unwrap_or_default(),
            stats_capabilities: load.stats_capabilities.clone().unwrap_or_default(),
            stats_sources: load.stats_sources.clone().unwrap_or_default(),
            max_input_tps: load.max_input_tps,
        };
        (status, stats)
    }
}

/// Source label for shares built from the Dynamo frontend's load frame.
pub const FRONTEND_LOAD_SOURCE: &str = "frontend_load";

#[cfg(feature = "dynamo")]
pub use dynamo_conversion::{FrontendLoadObservation, pool_shares_from_frontend_load};

#[cfg(feature = "dynamo")]
mod dynamo_conversion {
    use dynamo_metrics::load::{FrontendLoadFrame, FrontendModelLoad};

    use super::{FRONTEND_LOAD_SOURCE, LoadStats, ModelStatus, PoolShare};

    /// A `FrontendLoadFrame` together with when it was observed.
    #[derive(Clone, Copy, Debug)]
    pub struct FrontendLoadObservation<'a> {
        /// The frame, from `Metrics::frontend_load`.
        pub frame: &'a FrontendLoadFrame,
        /// When the relay role read it, Unix milliseconds.
        pub observed_at_unix_ms: u64,
    }

    // D-PRL-08 (SRD PRL-07, SEL-04): FrontendLoadFrame -> PoolShare, unknown fields stay None.
    /// Convert the Dynamo frontend's load frame into one [`PoolShare`] per model.
    ///
    /// `draining` is the frontend's own state (`ServiceStage::Draining`), which the frame does not
    /// carry. `previous` is the relay role's previous observation; when it is from the same
    /// frontend instance and incarnation and older, `output_tps` is the growth of
    /// `totals.output_tokens` divided by the elapsed time. Otherwise `output_tps` is `None`. The
    /// module docs list which `ModelStats` fields this fills. Only the relay role calls this
    /// (D-PXY-13); the existing `frontend_load` publisher is untouched.
    pub fn pool_shares_from_frontend_load(
        current: FrontendLoadObservation<'_>,
        draining: bool,
        previous: Option<FrontendLoadObservation<'_>>,
    ) -> Vec<PoolShare> {
        let comparable = previous.filter(|previous| {
            previous.frame.frontend_instance_id == current.frame.frontend_instance_id
                && previous.frame.incarnation == current.frame.incarnation
                && previous.observed_at_unix_ms < current.observed_at_unix_ms
        });
        current
            .frame
            .models
            .iter()
            .map(|model| {
                let previous_model = comparable.and_then(|previous| {
                    previous
                        .frame
                        .models
                        .iter()
                        .find(|candidate| candidate.model == model.model)
                        .map(|found| (found, previous.observed_at_unix_ms))
                });
                model_share(current, model, draining, previous_model)
            })
            .collect()
    }

    fn model_share(
        current: FrontendLoadObservation<'_>,
        model: &FrontendModelLoad,
        draining: bool,
        previous: Option<(&FrontendModelLoad, u64)>,
    ) -> PoolShare {
        let gauges = model.gauges;
        let status = if draining {
            ModelStatus::Draining
        } else if current.frame.is_serving_ready && model.is_ready {
            ModelStatus::Active
        } else {
            ModelStatus::Inactive
        };
        let output_tps = previous.map(|(previous, previous_at)| {
            let grown = model.totals.growth_since(&previous.totals).output_tokens;
            let elapsed_s = (current.observed_at_unix_ms - previous_at) as f64 / 1000.0;
            grown as f64 / elapsed_s
        });
        let observed_at = Some(current.observed_at_unix_ms);
        PoolShare {
            model: model.model.clone(),
            status: Some(status),
            admission: None,
            readiness_observed_at_unix_ms: observed_at,
            load: LoadStats {
                output_tps,
                queue_size: Some(gauges.requests_awaiting_first_token),
                queued_input_size: Some(gauges.awaiting_first_token_input_tokens),
                num_running_queries: Some(
                    gauges
                        .requests_awaiting_first_token
                        .saturating_add(gauges.requests_generating),
                ),
                total_query_input_size: Some(gauges.inflight_input_tokens),
                input_processing_queries: Some(gauges.requests_awaiting_first_token),
                output_generation_queries: Some(gauges.requests_generating),
                stats_observed_at_unix_ms: observed_at,
                stats_sources: Some(vec![FRONTEND_LOAD_SOURCE.to_owned()]),
                ..LoadStats::default()
            },
            ..PoolShare::default()
        }
    }

    #[cfg(test)]
    mod tests {
        use dynamo_metrics::load::{RequestGauges, RequestTotals};

        use super::*;
        use crate::state::{KvStats, QueueEstimates};

        fn frame(incarnation: u64, output_tokens: u64, ready: bool) -> FrontendLoadFrame {
            FrontendLoadFrame {
                frontend_instance_id: 7,
                incarnation,
                sequence: 1,
                is_serving_ready: true,
                models: vec![FrontendModelLoad {
                    model: "llama".to_owned(),
                    is_ready: ready,
                    gauges: RequestGauges {
                        requests_awaiting_first_token: 3,
                        requests_generating: 5,
                        awaiting_first_token_input_tokens: 300,
                        inflight_input_tokens: 800,
                    },
                    totals: RequestTotals {
                        output_tokens,
                        ..RequestTotals::default()
                    },
                }],
            }
        }

        // D-PRL-08 (SRD PRL-07, SEL-04): fields the frame cannot fill stay None, never zero.
        #[test]
        fn frontend_load_fills_counters_and_leaves_the_rest_unknown() {
            let current = frame(1, 5_000, true);
            let shares = pool_shares_from_frontend_load(
                FrontendLoadObservation {
                    frame: &current,
                    observed_at_unix_ms: 10_000,
                },
                false,
                None,
            );
            assert_eq!(shares.len(), 1);
            let share = &shares[0];
            assert_eq!(share.model, "llama");
            assert_eq!(share.status, Some(ModelStatus::Active));
            assert_eq!(share.admission, None);
            assert_eq!(share.load.queue_size, Some(3));
            assert_eq!(share.load.queued_input_size, Some(300));
            assert_eq!(share.load.num_running_queries, Some(8));
            assert_eq!(share.load.total_query_input_size, Some(800));
            assert_eq!(share.load.input_processing_queries, Some(3));
            assert_eq!(share.load.output_generation_queries, Some(5));
            assert_eq!(share.load.stats_observed_at_unix_ms, Some(10_000));
            assert_eq!(share.load.output_tps, None);
            assert_eq!(share.load.last_mean_input_tps, None);
            assert_eq!(share.load.max_output_tps, None);
            assert_eq!(share.load.max_engine_concurrency, None);
            assert_eq!(share.load.max_input_tps, None);
            assert_eq!(share.load.stats_capabilities, None);
            assert_eq!(share.kv, KvStats::default());
            assert_eq!(share.queue, QueueEstimates::default());
        }

        #[test]
        fn frontend_load_output_rate_needs_a_comparable_previous_frame() {
            let previous = frame(1, 1_000, true);
            let current = frame(1, 3_000, false);
            let observe = |frame, at| FrontendLoadObservation {
                frame,
                observed_at_unix_ms: at,
            };
            let shares = pool_shares_from_frontend_load(
                observe(&current, 12_000),
                false,
                Some(observe(&previous, 10_000)),
            );
            assert_eq!(shares[0].load.output_tps, Some(1_000.0));
            assert_eq!(shares[0].status, Some(ModelStatus::Inactive));

            // A new incarnation restarts the counters: no rate.
            let restarted = frame(2, 3_000, true);
            let shares = pool_shares_from_frontend_load(
                observe(&restarted, 12_000),
                true,
                Some(observe(&previous, 10_000)),
            );
            assert_eq!(shares[0].load.output_tps, None);
            assert_eq!(shares[0].status, Some(ModelStatus::Draining));

            // Same or earlier observation time: no rate (no division by zero).
            let shares = pool_shares_from_frontend_load(
                observe(&current, 10_000),
                false,
                Some(observe(&previous, 10_000)),
            );
            assert_eq!(shares[0].load.output_tps, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pylon_stats() -> LegacyModelStats {
        LegacyModelStats {
            last_mean_input_tps: 1200.5,
            output_tps: 0.0,
            queue_size: 0,
            queued_input_size: 0,
            max_output_tps: 900.0,
            kv_cache_capacity_tokens: 100_000,
            kv_cache_used_tokens: 25_000,
            kv_cache_free_tokens: 75_000,
            num_running_queries: 4,
            max_engine_concurrency: 0,
            total_query_input_size: 4096,
            queue_time_estimate_ms_by_priority: BTreeMap::from([(0, 15), (5, 120)]),
            input_processing_queries: 1,
            output_generation_queries: 3,
            stats_observed_at_unix_ms: 1_767_225_600_000,
            stats_capabilities: vec!["kv_cache".to_owned()],
            stats_sources: vec!["engine_stats_stream".to_owned()],
            max_input_tps: Some(1500.0),
        }
    }

    // D-PRL-08 (SRD SEL-04): legacy zeros that mean "not reported" become None; real zeros stay.
    #[test]
    fn legacy_stats_keep_real_zeros_and_drop_unreported_ones() {
        let share = PoolShare::from_legacy("m", LegacyStatus::Active, pylon_stats());
        assert_eq!(share.status, Some(ModelStatus::Active));
        assert_eq!(share.load.output_tps, Some(0.0));
        assert_eq!(share.load.queue_size, Some(0));
        assert_eq!(share.load.max_engine_concurrency, None);
        assert_eq!(share.load.last_mean_input_tps, Some(1200.5));
        assert_eq!(share.kv.kv_cache_used_tokens, Some(25_000));
        assert_eq!(share.kv.observed_at_unix_ms, Some(1_767_225_600_000));
        assert_eq!(
            share.queue.queue_time_estimate_ms_by_priority,
            Some(BTreeMap::from([(0, 15), (5, 120)]))
        );

        let empty = PoolShare::from_legacy("m", LegacyStatus::Unknown, LegacyModelStats::default());
        assert_eq!(empty.status, None);
        assert_eq!(empty.load.last_mean_input_tps, None);
        assert_eq!(empty.load.max_output_tps, None);
        assert_eq!(empty.load.stats_observed_at_unix_ms, None);
        assert_eq!(empty.kv, KvStats::default());
        assert_eq!(empty.queue, QueueEstimates::default());
        assert_eq!(empty.load.stats_sources, None);
        assert_eq!(empty.load.num_running_queries, Some(0));
    }

    // D-PRL-08: the legacy mapping round-trips every value a legacy producer can express.
    #[test]
    fn legacy_round_trip_is_identity_for_reported_values() {
        let stats = pylon_stats();
        let share = PoolShare::from_legacy("m", LegacyStatus::Inactive, stats.clone());
        assert_eq!(share.to_legacy(), (LegacyStatus::Inactive, stats));
        let empty = LegacyModelStats::default();
        assert_eq!(
            PoolShare::from_legacy("m", LegacyStatus::Unknown, empty.clone()).to_legacy(),
            (LegacyStatus::Unknown, empty)
        );
    }

    #[test]
    fn draining_maps_to_legacy_inactive_and_unknown_share_is_all_none() {
        let mut share = PoolShare::unknown("m");
        assert_eq!(share.model, "m");
        assert_eq!(share.load, LoadStats::default());
        share.status = Some(ModelStatus::Draining);
        assert_eq!(share.to_legacy().0, LegacyStatus::Inactive);
        assert_eq!(ModelStatus::Draining.as_str(), "draining");
        assert_eq!(AdmissionState::NewFull.as_str(), "new_full");
    }
}
