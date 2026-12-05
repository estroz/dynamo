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
//!   `ModelStats` fields 1 to 18 with the same names and meanings, each value an `Option`: `None`
//!   means unknown, never zero (SRD SEL-04).
//! - SDD 3.6, D-PRL-03 (SRD PRL-03): the content of `stateUpdate`. [`PoolShare`] maps field for
//!   field onto the wire's [`ModelState`] ([`From`] both ways), so the control-stream encoding is
//!   a direct mapping.
//! - SDD 3.6, D-PRL-05 (SRD PRL-07): load comes from the proxy's own accounting; engine metrics
//!   are optional additions in the same type.
//!
//! # One type system with the wire
//!
//! The enums [`ModelStatus`] and [`Admission`] and the stats struct [`ModelStats`] are the wire
//! module's (`crate::wire::control`), re-exported here; there is one definition of each.
//! Freshness follows the wire too. A share carries two observation times, both taken by the pool
//! proxy:
//!
//! - `state_observed_at_unix_ms`: when status and admission were observed;
//! - `stats_observed_at_unix_ms`: when the proxy collected the stats. This governs their
//!   freshness (D-SG-07).
//!
//! `ModelStats::stats_observed_at_unix_ms` (field 15) is the engine's own observation time, copied
//! from the protobuf and informational only. KV fields and queue-time estimates have no separate
//! time: they belong to the stats group and share its collection time.
//!
//! # Conversions, written once
//!
//! - The wire's [`ModelState`]: `From<PoolShare>` and `From<ModelState>`.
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
//! | 1 | `last_mean_input_tps` | Growth of `totals.input_tokens` (prompt tokens, counted when tokenized) over the monotonic time since the previous frame of the same frontend incarnation, at least 1 s apart. `None` without one, if the total went backwards, or if it did not grow (an idle interval publishes no rate, never 0) |
//! | 2 | `output_tps` | Growth of `totals.output_tokens` over the monotonic time since the previous frame of the same frontend incarnation, at least 1 s apart; `None` without one, or if the total went backwards |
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
//! | 15 | `stats_observed_at_unix_ms` | `None`: there is no separate engine time; the frame's collection time is the share's `stats_observed_at_unix_ms` |
//! | 16 | `stats_capabilities` | `None` |
//! | 17 | `stats_sources` | `["frontend_load"]` |
//! | 18 | `max_input_tps` | With [`RateBaseline`] only: the highest `last_mean_input_tps` it measured, decaying (below). `None` until a rate was measured, and once forgotten |
//!
//! Rule for `max_input_tps` (D-PRL-08, D-SG-12): Stargate weighs a pool for first-turn
//! placement by its most stable capacity signal, `max_input_tps` before `last_mean_input_tps`,
//! and skips a pool with neither. [`RateBaseline`] keeps, per model, the highest input rate it
//! measured and publishes it while the replica is idle, so an idle pool keeps a weight. So that a
//! burst cannot count as capacity forever, the maximum halves every
//! [`MAX_INPUT_TPS_HALF_LIFE`] (15 min) after it was measured, in steps of
//! [`MAX_INPUT_TPS_DECAY_STEP`] (1 min, so an idle replica's value changes at most once a minute),
//! and is forgotten ([`None`]) [`MAX_INPUT_TPS_FORGET`] (2 h) after it was measured. A higher
//! rate replaces it at once; a new frontend instance or incarnation forgets it.
//!
//! Status is `Inactive` when the frontend or the model is not ready, else `Draining` when the
//! frontend drains, else `Active`. The admission state is not in the frame and stays `None` (the
//! relay role sets it from its own admission, D-PXY-03).
//!
//! Design note (D-PRL-08): the SDD lists "queued" and "awaiting first token" as separate counters.
//! Neither Pylon's `ModelStats` nor the Dynamo frontend distinguishes them today (`queue_size`
//! already includes prefilling requests), so this type keeps the ModelStats fields only.
//!
//! Design note (D-PRL-08): a sidecar built before `ModelStats` fields 13 and 14 existed sends 0 for
//! both while requests run. [`PoolShare::from_legacy`] reads them as real zeros, as Stargate does
//! today; the field docs of `stargate.proto` give no "not reported" value for them.

use std::time::Duration;

pub use crate::wire::control::{Admission, ModelState, ModelStats, ModelStatus};

// D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): the one pool state type; absent means unknown.
/// One pool proxy replica's share of one model's state.
///
/// Stargate sums shares across a pool's replicas (D-PRL-04, D-SG-07). Every value is optional:
/// `None` is unknown and must never be read as zero (SRD SEL-04).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoolShare {
    /// The model name as the pool announced it.
    pub model: String,
    /// Serving status.
    pub status: Option<ModelStatus>,
    /// Coarse admission state.
    pub admission: Option<Admission>,
    /// When the proxy observed `status` and `admission`, Unix milliseconds; `None`: the reader
    /// uses the time it received them.
    pub state_observed_at_unix_ms: Option<u64>,
    /// `ModelStats` fields 1-18. All `None` when no stats are known.
    pub stats: ModelStats,
    /// When the proxy collected `stats`, Unix milliseconds; governs their freshness. `None`: the
    /// reader uses the time it received them.
    pub stats_observed_at_unix_ms: Option<u64>,
}

// D-PRL-08 (SRD PRL-03): PoolShare -> wire ModelState, a direct field mapping.
impl From<PoolShare> for ModelState {
    /// Stats with every field unknown are sent as no stats.
    fn from(share: PoolShare) -> Self {
        Self {
            model: share.model,
            status: share.status,
            admission: share.admission,
            state_observed_at_unix_ms: share.state_observed_at_unix_ms,
            stats: (share.stats != ModelStats::default()).then_some(share.stats),
            stats_observed_at_unix_ms: share.stats_observed_at_unix_ms,
        }
    }
}

// D-PRL-08 (SRD PRL-03): wire ModelState -> PoolShare, a direct field mapping.
impl From<ModelState> for PoolShare {
    /// No stats (`None`) and stats with every field unknown (`Some(ModelStats::default())`)
    /// both become stats with every field unknown; converting back gives `None`. The two wire
    /// forms mean the same (no known value), so this is the only normalisation in the mapping.
    fn from(state: ModelState) -> Self {
        Self {
            model: state.model,
            status: state.status,
            admission: state.admission,
            state_observed_at_unix_ms: state.state_observed_at_unix_ms,
            stats: state.stats.unwrap_or_default(),
            stats_observed_at_unix_ms: state.stats_observed_at_unix_ms,
        }
    }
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
    pub queue_time_estimate_ms_by_priority: std::collections::BTreeMap<u32, u64>,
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

/// A rate that may be zero (an idle pool): finite and not negative.
fn rate(value: f64) -> Option<f64> {
    (value.is_finite() && value >= 0.0).then_some(value)
}

/// A rate where zero means "not reported": finite and positive.
fn positive_rate(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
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
    /// Read as unknown: `last_mean_input_tps`, `max_output_tps` and `max_input_tps` unless
    /// positive and finite (0 is not a valid rate), `output_tps` unless finite and not negative,
    /// `max_engine_concurrency` 0 ("0 means the backend did not report"),
    /// `stats_observed_at_unix_ms` 0 ("0 means the backend did not report freshness"), the KV
    /// fields when `kv_cache_capacity_tokens` is 0, an empty queue-estimate map and empty label
    /// lists. Every other zero is a real zero (an idle pool). Field 15 stays the engine's time;
    /// both proxy observation times are `None` (the reader uses its receipt time). The legacy
    /// status has no draining value and no admission state; `Unknown` maps to `None`.
    pub fn from_legacy(
        model: impl Into<String>,
        status: LegacyStatus,
        stats: LegacyModelStats,
    ) -> Self {
        let kv_known = stats.kv_cache_capacity_tokens != 0;
        Self {
            model: model.into(),
            status: match status {
                LegacyStatus::Unknown => None,
                LegacyStatus::Active => Some(ModelStatus::Active),
                LegacyStatus::Inactive => Some(ModelStatus::Inactive),
            },
            admission: None,
            state_observed_at_unix_ms: None,
            stats: ModelStats {
                last_mean_input_tps: positive_rate(stats.last_mean_input_tps),
                output_tps: rate(stats.output_tps),
                queue_size: Some(stats.queue_size),
                queued_input_size: Some(stats.queued_input_size),
                max_output_tps: positive_rate(stats.max_output_tps),
                kv_cache_capacity_tokens: kv_known.then_some(stats.kv_cache_capacity_tokens),
                kv_cache_used_tokens: kv_known.then_some(stats.kv_cache_used_tokens),
                kv_cache_free_tokens: kv_known.then_some(stats.kv_cache_free_tokens),
                num_running_queries: Some(stats.num_running_queries),
                max_engine_concurrency: non_zero(stats.max_engine_concurrency),
                total_query_input_size: Some(stats.total_query_input_size),
                queue_time_estimate_ms_by_priority: (!stats
                    .queue_time_estimate_ms_by_priority
                    .is_empty())
                .then_some(stats.queue_time_estimate_ms_by_priority),
                input_processing_queries: Some(stats.input_processing_queries),
                output_generation_queries: Some(stats.output_generation_queries),
                stats_observed_at_unix_ms: non_zero(stats.stats_observed_at_unix_ms),
                stats_capabilities: non_empty(stats.stats_capabilities),
                stats_sources: non_empty(stats.stats_sources),
                max_input_tps: stats.max_input_tps.and_then(positive_rate),
            },
            stats_observed_at_unix_ms: None,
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
        let stats = &self.stats;
        let legacy = LegacyModelStats {
            last_mean_input_tps: stats.last_mean_input_tps.unwrap_or_default(),
            output_tps: stats.output_tps.unwrap_or_default(),
            queue_size: stats.queue_size.unwrap_or_default(),
            queued_input_size: stats.queued_input_size.unwrap_or_default(),
            max_output_tps: stats.max_output_tps.unwrap_or_default(),
            kv_cache_capacity_tokens: stats.kv_cache_capacity_tokens.unwrap_or_default(),
            kv_cache_used_tokens: stats.kv_cache_used_tokens.unwrap_or_default(),
            kv_cache_free_tokens: stats.kv_cache_free_tokens.unwrap_or_default(),
            num_running_queries: stats.num_running_queries.unwrap_or_default(),
            max_engine_concurrency: stats.max_engine_concurrency.unwrap_or_default(),
            total_query_input_size: stats.total_query_input_size.unwrap_or_default(),
            queue_time_estimate_ms_by_priority: stats
                .queue_time_estimate_ms_by_priority
                .clone()
                .unwrap_or_default(),
            input_processing_queries: stats.input_processing_queries.unwrap_or_default(),
            output_generation_queries: stats.output_generation_queries.unwrap_or_default(),
            stats_observed_at_unix_ms: stats.stats_observed_at_unix_ms.unwrap_or_default(),
            stats_capabilities: stats.stats_capabilities.clone().unwrap_or_default(),
            stats_sources: stats.stats_sources.clone().unwrap_or_default(),
            max_input_tps: stats.max_input_tps,
        };
        (status, legacy)
    }
}

/// Source label for shares built from the Dynamo frontend's load frame.
pub const FRONTEND_LOAD_SOURCE: &str = "frontend_load";

/// Shortest interval over which an output or input rate is computed from two load frames.
/// Shorter intervals (the relay coalesces state to 10 ms) give spiky rates, so they yield `None`.
pub const MIN_RATE_INTERVAL: Duration = Duration::from_secs(1);

/// Half-life of the `max_input_tps` a [`RateBaseline`] publishes (see the module docs).
pub const MAX_INPUT_TPS_HALF_LIFE: Duration = Duration::from_secs(15 * 60);

/// Step in which `max_input_tps` decays: its value changes at most this often.
pub const MAX_INPUT_TPS_DECAY_STEP: Duration = Duration::from_secs(60);

/// Age at which a measured `max_input_tps` is forgotten (eight half-lives).
pub const MAX_INPUT_TPS_FORGET: Duration = Duration::from_secs(2 * 60 * 60);

#[cfg(feature = "dynamo")]
pub use dynamo_conversion::{PreviousFrontendLoad, RateBaseline, pool_shares_from_frontend_load};

#[cfg(feature = "dynamo")]
mod dynamo_conversion {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use dynamo_metrics::load::{FrontendLoadFrame, FrontendModelLoad};

    use super::{
        FRONTEND_LOAD_SOURCE, MAX_INPUT_TPS_DECAY_STEP, MAX_INPUT_TPS_FORGET,
        MAX_INPUT_TPS_HALF_LIFE, MIN_RATE_INTERVAL, ModelStats, ModelStatus, PoolShare,
    };

    /// The relay role's previous frame, for rates. It must be at least [`MIN_RATE_INTERVAL`]
    /// old, so passing the immediately previous frame of a 10 ms coalescing loop gives no rate;
    /// [`RateBaseline`] keeps a suitable frame.
    #[derive(Clone, Copy, Debug)]
    pub struct PreviousFrontendLoad<'a> {
        /// The previous frame.
        pub frame: &'a FrontendLoadFrame,
        /// Monotonic time since it was read (for example `Instant::elapsed`); a wall-clock step
        /// cannot distort a rate.
        pub elapsed: Duration,
    }

    // D-PRL-08 (SRD PRL-07, SEL-04): rate baselines that are always at least MIN_RATE_INTERVAL old.
    /// Keeps the baseline frames a relay role needs for `output_tps`, so every conversion after
    /// the first [`MIN_RATE_INTERVAL`] or two gets a rate, however often the relay publishes.
    ///
    /// It holds two frames: the newest baseline, which advances to the current frame only once
    /// it is [`MIN_RATE_INTERVAL`] old, and the baseline before it, which the rate is measured
    /// against (so it is between one and two intervals old). A frame from another frontend
    /// instance or incarnation resets both. The caller passes monotonic `Instant`s; nothing here
    /// reads a clock.
    ///
    /// It also keeps each model's highest measured input rate and publishes it, decaying, as
    /// `max_input_tps` (the rule is in the module docs); the stateless
    /// [`pool_shares_from_frontend_load`] leaves that field unknown.
    #[derive(Clone, Debug, Default)]
    pub struct RateBaseline {
        newest: Option<(FrontendLoadFrame, Instant)>,
        older: Option<(FrontendLoadFrame, Instant)>,
        /// Per model: the highest input rate measured and when.
        max_input: HashMap<String, (f64, Instant)>,
    }

    /// `peak`, measured at `at`, decayed to `now` in whole [`MAX_INPUT_TPS_DECAY_STEP`]s; `None`
    /// once [`MAX_INPUT_TPS_FORGET`] old.
    fn decayed(peak: f64, at: Instant, now: Instant) -> Option<f64> {
        let age = now.saturating_duration_since(at);
        if age >= MAX_INPUT_TPS_FORGET {
            return None;
        }
        let steps = (age.as_secs_f64() / MAX_INPUT_TPS_DECAY_STEP.as_secs_f64()).floor();
        let half_lives =
            steps * MAX_INPUT_TPS_DECAY_STEP.as_secs_f64() / MAX_INPUT_TPS_HALF_LIFE.as_secs_f64();
        Some(peak * 0.5f64.powf(half_lives))
    }

    impl RateBaseline {
        /// An empty baseline: the first conversions have no rate.
        pub fn new() -> Self {
            Self::default()
        }

        /// Convert `frame`, read at monotonic `now` and wall time `collected_at_unix_ms`, with
        /// rates against the baseline, then advance the baseline if it is old enough.
        pub fn pool_shares(
            &mut self,
            frame: &FrontendLoadFrame,
            now: Instant,
            collected_at_unix_ms: u64,
            draining: bool,
        ) -> Vec<PoolShare> {
            let same_source = |(baseline, _): &(FrontendLoadFrame, Instant)| {
                baseline.frontend_instance_id == frame.frontend_instance_id
                    && baseline.incarnation == frame.incarnation
            };
            if !self.newest.as_ref().is_some_and(same_source) {
                self.older = None;
                self.newest = Some((frame.clone(), now));
                self.max_input.clear();
            }
            let previous = self
                .older
                .as_ref()
                .map(|(baseline, at)| PreviousFrontendLoad {
                    frame: baseline,
                    elapsed: now.saturating_duration_since(*at),
                });
            let mut shares =
                pool_shares_from_frontend_load(frame, collected_at_unix_ms, draining, previous);
            // D-PRL-08 (SRD PRL-07, SEL-04), D-SG-12 (SRD SEL-06): the input capacity seen, kept
            // while idle, decaying so a burst does not count forever.
            self.max_input
                .retain(|model, _| frame.models.iter().any(|load| load.model == *model));
            for share in &mut shares {
                share.stats.max_input_tps =
                    self.max_input_tps(&share.model, share.stats.last_mean_input_tps, now);
            }
            if let Some((_, at)) = &self.newest
                && now.saturating_duration_since(*at) >= MIN_RATE_INTERVAL
            {
                self.older = self.newest.replace((frame.clone(), now));
            }
            shares
        }

        /// `model`'s `max_input_tps` at `now`, after taking `measured` (a positive rate or
        /// `None`) into account.
        fn max_input_tps(
            &mut self,
            model: &str,
            measured: Option<f64>,
            now: Instant,
        ) -> Option<f64> {
            let current = self
                .max_input
                .get(model)
                .and_then(|(peak, at)| decayed(*peak, *at, now));
            match measured {
                Some(rate) if rate > current.unwrap_or(0.0) => {
                    self.max_input.insert(model.to_owned(), (rate, now));
                    Some(rate)
                }
                _ => {
                    if current.is_none() {
                        self.max_input.remove(model);
                    }
                    current
                }
            }
        }
    }

    // D-PRL-08 (SRD PRL-07, SEL-04): FrontendLoadFrame -> PoolShare, unknown fields stay None.
    /// Convert the Dynamo frontend's load frame into one [`PoolShare`] per model.
    ///
    /// `collected_at_unix_ms` is when the relay role read the frame (the share's state and stats
    /// observation times). `draining` is the frontend's own state (`ServiceStage::Draining`),
    /// which the frame does not carry. `previous` gives `output_tps` when it is from the same
    /// frontend instance and incarnation, at least [`MIN_RATE_INTERVAL`] old, and the model's
    /// output total did not go backwards; otherwise `output_tps` is `None`. It gives
    /// `last_mean_input_tps` on the same terms, and only when the input total grew (an idle
    /// interval has no input rate, never 0). `max_input_tps` stays `None`: it needs the history
    /// [`RateBaseline`] keeps. The module docs list which `ModelStats` fields this fills. Only the
    /// relay role calls this (D-PXY-13); the existing `frontend_load` publisher is untouched.
    pub fn pool_shares_from_frontend_load(
        frame: &FrontendLoadFrame,
        collected_at_unix_ms: u64,
        draining: bool,
        previous: Option<PreviousFrontendLoad<'_>>,
    ) -> Vec<PoolShare> {
        let comparable = previous.filter(|previous| {
            previous.frame.frontend_instance_id == frame.frontend_instance_id
                && previous.frame.incarnation == frame.incarnation
                && previous.elapsed >= MIN_RATE_INTERVAL
        });
        frame
            .models
            .iter()
            .map(|model| {
                let previous_model = comparable.and_then(|previous| {
                    previous
                        .frame
                        .models
                        .iter()
                        .find(|candidate| candidate.model == model.model)
                        .map(|found| (found, previous.elapsed))
                });
                model_share(frame, model, collected_at_unix_ms, draining, previous_model)
            })
            .collect()
    }

    fn model_share(
        frame: &FrontendLoadFrame,
        model: &FrontendModelLoad,
        collected_at_unix_ms: u64,
        draining: bool,
        previous: Option<(&FrontendModelLoad, Duration)>,
    ) -> PoolShare {
        let gauges = model.gauges;
        // A model that cannot serve is inactive, draining or not: Stargate keeps sending
        // continuing turns to draining pools (D-SG-23).
        let status = if !(frame.is_serving_ready && model.is_ready) {
            ModelStatus::Inactive
        } else if draining {
            ModelStatus::Draining
        } else {
            ModelStatus::Active
        };
        let output_tps = previous.and_then(|(previous, elapsed)| {
            let current = model.totals.output_tokens;
            let before = previous.totals.output_tokens;
            // A total that went backwards (an alias unregistered) gives no rate, not a fake 0.
            (current >= before).then(|| (current - before) as f64 / elapsed.as_secs_f64())
        });
        // D-PRL-08 (SRD PRL-07, SEL-04), D-SG-12 (SRD SEL-06): the input rate Stargate weighs a
        // pool by; unknown rather than 0 when no prompt arrived in the interval.
        let last_mean_input_tps = previous.and_then(|(previous, elapsed)| {
            let current = model.totals.input_tokens;
            let before = previous.totals.input_tokens;
            (current > before).then(|| (current - before) as f64 / elapsed.as_secs_f64())
        });
        let collected_at = Some(collected_at_unix_ms);
        PoolShare {
            model: model.model.clone(),
            status: Some(status),
            admission: None,
            state_observed_at_unix_ms: collected_at,
            stats: ModelStats {
                last_mean_input_tps,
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
                stats_sources: Some(vec![FRONTEND_LOAD_SOURCE.to_owned()]),
                ..ModelStats::default()
            },
            stats_observed_at_unix_ms: collected_at,
        }
    }

    #[cfg(test)]
    mod tests {
        use dynamo_metrics::load::{RequestGauges, RequestTotals};

        use super::*;

        fn frame(incarnation: u64, output_tokens: u64, ready: bool) -> FrontendLoadFrame {
            input_frame(incarnation, output_tokens, 0, ready)
        }

        fn input_frame(
            incarnation: u64,
            output_tokens: u64,
            input_tokens: u64,
            ready: bool,
        ) -> FrontendLoadFrame {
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
                        input_tokens,
                        ..RequestTotals::default()
                    },
                }],
            }
        }

        fn previous(frame: &FrontendLoadFrame, secs: u64) -> Option<PreviousFrontendLoad<'_>> {
            Some(PreviousFrontendLoad {
                frame,
                elapsed: Duration::from_secs(secs),
            })
        }

        // D-PRL-08 (SRD PRL-07, SEL-04): fields the frame cannot fill stay None, never zero.
        #[test]
        fn frontend_load_fills_counters_and_leaves_the_rest_unknown() {
            let current = frame(1, 5_000, true);
            let shares = pool_shares_from_frontend_load(&current, 10_000, false, None);
            assert_eq!(shares.len(), 1);
            let share = &shares[0];
            assert_eq!(share.model, "llama");
            assert_eq!(share.status, Some(ModelStatus::Active));
            assert_eq!(share.admission, None);
            assert_eq!(share.state_observed_at_unix_ms, Some(10_000));
            assert_eq!(share.stats_observed_at_unix_ms, Some(10_000));
            let stats = &share.stats;
            assert_eq!(stats.queue_size, Some(3));
            assert_eq!(stats.queued_input_size, Some(300));
            assert_eq!(stats.num_running_queries, Some(8));
            assert_eq!(stats.total_query_input_size, Some(800));
            assert_eq!(stats.input_processing_queries, Some(3));
            assert_eq!(stats.output_generation_queries, Some(5));
            assert_eq!(stats.stats_sources, Some(vec!["frontend_load".to_owned()]));
            let unknown = ModelStats {
                queue_size: stats.queue_size,
                queued_input_size: stats.queued_input_size,
                num_running_queries: stats.num_running_queries,
                total_query_input_size: stats.total_query_input_size,
                input_processing_queries: stats.input_processing_queries,
                output_generation_queries: stats.output_generation_queries,
                stats_sources: stats.stats_sources.clone(),
                ..ModelStats::default()
            };
            // Every other field, including the engine time (field 15), is unknown.
            assert_eq!(stats, &unknown);
        }

        #[test]
        fn frontend_load_output_rate_needs_a_comparable_previous_frame() {
            let before = frame(1, 1_000, true);
            let current = frame(1, 3_000, true);
            let shares =
                pool_shares_from_frontend_load(&current, 12_000, false, previous(&before, 2));
            assert_eq!(shares[0].stats.output_tps, Some(1_000.0));

            // A new incarnation restarts the counters: no rate.
            let restarted = frame(2, 3_000, true);
            let shares =
                pool_shares_from_frontend_load(&restarted, 12_000, false, previous(&before, 2));
            assert_eq!(shares[0].stats.output_tps, None);

            // Shorter than MIN_RATE_INTERVAL: no rate.
            let short = Some(PreviousFrontendLoad {
                frame: &before,
                elapsed: Duration::from_millis(10),
            });
            assert_eq!(
                pool_shares_from_frontend_load(&current, 12_000, false, short)[0]
                    .stats
                    .output_tps,
                None
            );

            // A total that went backwards within the incarnation: no rate, never a fake 0.
            let shrunk = frame(1, 500, true);
            let shares =
                pool_shares_from_frontend_load(&shrunk, 12_000, false, previous(&before, 2));
            assert_eq!(shares[0].stats.output_tps, None);
        }

        // D-PRL-08 (SRD PRL-07, SEL-04): a 10 ms publish loop still gets a rate once the baseline
        // is old enough, and a new incarnation resets it.
        #[test]
        fn rate_baseline_gives_rates_at_any_publish_rate() {
            let start = Instant::now();
            let mut baseline = RateBaseline::new();
            let at = |ms: u64| start + Duration::from_millis(ms);
            let mut rates = Vec::new();
            // 2,000 output tokens per second, published every 10 ms for 3 s.
            for step in 0..=300u64 {
                let current = frame(1, step * 20, true);
                let shares = baseline.pool_shares(&current, at(step * 10), step * 10, false);
                rates.push(shares[0].stats.output_tps);
            }
            assert!(
                rates[..100].iter().all(Option::is_none),
                "no rate before 1 s"
            );
            for rate in &rates[200..] {
                let rate = rate.expect("a rate once the older baseline exists");
                assert!((rate - 2_000.0).abs() < 1e-6, "{rate}");
            }
            // A new incarnation resets the baseline: no rate until it is old enough again.
            let restarted = frame(2, 10, true);
            let shares = baseline.pool_shares(&restarted, at(3_010), 3_010, false);
            assert_eq!(shares[0].stats.output_tps, None);
        }

        // D-PRL-08 (SRD PRL-07, SEL-04): the input rate comes from the input totals; an interval
        // without input has no rate, never 0, and the stateless conversion has no maximum.
        #[test]
        fn frontend_load_input_rate_from_the_input_totals() {
            let before = input_frame(1, 0, 1_000, true);
            let current = input_frame(1, 0, 5_000, true);
            let stats =
                &pool_shares_from_frontend_load(&current, 1, false, previous(&before, 2))[0].stats;
            assert_eq!(stats.last_mean_input_tps, Some(2_000.0));
            assert_eq!(stats.max_input_tps, None);

            let idle = input_frame(1, 0, 1_000, true);
            let stats =
                &pool_shares_from_frontend_load(&idle, 1, false, previous(&before, 2))[0].stats;
            assert_eq!(stats.last_mean_input_tps, None);
            assert_eq!(stats.output_tps, Some(0.0));

            let shrunk = input_frame(1, 0, 500, true);
            let stats =
                &pool_shares_from_frontend_load(&shrunk, 1, false, previous(&before, 2))[0].stats;
            assert_eq!(stats.last_mean_input_tps, None);
            assert_eq!(
                pool_shares_from_frontend_load(&current, 1, false, None)[0]
                    .stats
                    .last_mean_input_tps,
                None
            );
        }

        // D-PRL-08 (SRD PRL-07, SEL-04), D-SG-12 (SRD SEL-06): the maximum input rate is kept
        // while idle, halves every 15 minutes in one-minute steps, is forgotten after two hours,
        // is replaced by a higher rate, and is forgotten on a new incarnation.
        #[test]
        fn rate_baseline_keeps_a_decaying_maximum_input_rate() {
            let start = Instant::now();
            let mut baseline = RateBaseline::new();
            let at = |ms: u64| start + Duration::from_millis(ms);
            let publish = |baseline: &mut RateBaseline, ms: u64, input: u64| {
                let shares =
                    baseline.pool_shares(&input_frame(1, 0, input, true), at(ms), ms, false);
                (
                    shares[0].stats.last_mean_input_tps,
                    shares[0].stats.max_input_tps,
                )
            };
            let close = |value: Option<f64>, expected: f64| {
                value.is_some_and(|value| (value - expected).abs() < 1e-6)
            };
            // No basis yet: both unknown.
            assert_eq!(publish(&mut baseline, 0, 0), (None, None));
            // 10,000 prompt tokens per second for 3 s, published every 100 ms.
            let mut last = (None, None);
            for step in 1..=30u64 {
                last = publish(&mut baseline, step * 100, step * 1_000);
            }
            assert!(close(last.0, 10_000.0), "{last:?}");
            assert!(close(last.1, 10_000.0), "{last:?}");
            // Idle: once the baseline is past the load, no mean (never 0); the maximum stays.
            let idle = 30_000;
            for ms in (3_100..=6_000).step_by(100) {
                last = publish(&mut baseline, ms, idle);
            }
            assert_eq!(last.0, None);
            assert!(close(last.1, 10_000.0), "{last:?}");
            // Under a minute after the measurement: unchanged (it decays in one-minute steps).
            assert!(close(publish(&mut baseline, 61_000, idle).1, 10_000.0));
            // Fifteen minutes after it: half.
            let (mean, max) = publish(&mut baseline, 3_000 + 15 * 60_000, idle);
            assert_eq!(mean, None);
            assert!(close(max, 5_000.0), "{max:?}");
            // Two hours after it: forgotten, unknown, never 0.
            assert_eq!(
                publish(&mut baseline, 3_000 + 120 * 60_000, idle),
                (None, None)
            );

            // A new measurement sets it again at once.
            let base = 3_000 + 121 * 60_000;
            publish(&mut baseline, base, idle);
            publish(&mut baseline, base + 1_000, idle);
            let (mean, max) = publish(&mut baseline, base + 2_000, idle + 4_000);
            assert!(
                close(mean, 2_000.0) && close(max, 2_000.0),
                "{mean:?} {max:?}"
            );
            // A new incarnation forgets it.
            let restarted = input_frame(2, 0, idle + 4_000, true);
            let shares = baseline.pool_shares(&restarted, at(base + 3_000), 0, false);
            assert_eq!(shares[0].stats.max_input_tps, None);
        }

        // D-PRL-08 (SRD PRL-03): draining never hides a model that cannot serve.
        #[test]
        fn frontend_load_status_prefers_not_ready_over_draining() {
            let ready = frame(1, 0, true);
            let not_ready = frame(1, 0, false);
            let status = |frame: &FrontendLoadFrame, draining| {
                pool_shares_from_frontend_load(frame, 1, draining, None)[0].status
            };
            assert_eq!(status(&ready, false), Some(ModelStatus::Active));
            assert_eq!(status(&ready, true), Some(ModelStatus::Draining));
            assert_eq!(status(&not_ready, false), Some(ModelStatus::Inactive));
            assert_eq!(status(&not_ready, true), Some(ModelStatus::Inactive));
            let mut frontend_down = frame(1, 0, true);
            frontend_down.is_serving_ready = false;
            assert_eq!(status(&frontend_down, true), Some(ModelStatus::Inactive));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::wire::control::{ControlFrame, StateUpdate};
    use crate::wire::{decode_control_frame, encode_control_frame};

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

    fn full_share() -> PoolShare {
        PoolShare {
            state_observed_at_unix_ms: Some(1_767_225_600_100),
            stats_observed_at_unix_ms: Some(1_767_225_600_050),
            admission: Some(Admission::NewFull),
            ..PoolShare::from_legacy("m", LegacyStatus::Active, pylon_stats())
        }
    }

    // D-PRL-08 (SRD SEL-04): legacy zeros that mean "not reported" become None; real zeros stay.
    #[test]
    fn legacy_stats_keep_real_zeros_and_drop_unreported_ones() {
        let share = PoolShare::from_legacy("m", LegacyStatus::Active, pylon_stats());
        assert_eq!(share.status, Some(ModelStatus::Active));
        assert_eq!(share.stats.output_tps, Some(0.0));
        assert_eq!(share.stats.queue_size, Some(0));
        assert_eq!(share.stats.max_engine_concurrency, None);
        assert_eq!(share.stats.last_mean_input_tps, Some(1200.5));
        assert_eq!(share.stats.kv_cache_used_tokens, Some(25_000));
        // Field 15 stays the engine's time; the proxy times are unknown (receipt time is used).
        assert_eq!(
            share.stats.stats_observed_at_unix_ms,
            Some(1_767_225_600_000)
        );
        assert_eq!(share.stats_observed_at_unix_ms, None);
        assert_eq!(share.state_observed_at_unix_ms, None);
        assert_eq!(
            share.stats.queue_time_estimate_ms_by_priority,
            Some(BTreeMap::from([(0, 15), (5, 120)]))
        );

        let empty = PoolShare::from_legacy("m", LegacyStatus::Unknown, LegacyModelStats::default());
        assert_eq!(empty.status, None);
        assert_eq!(empty.stats.last_mean_input_tps, None);
        assert_eq!(empty.stats.max_output_tps, None);
        assert_eq!(empty.stats.stats_observed_at_unix_ms, None);
        assert_eq!(empty.stats.kv_cache_capacity_tokens, None);
        assert_eq!(empty.stats.kv_cache_used_tokens, None);
        assert_eq!(empty.stats.queue_time_estimate_ms_by_priority, None);
        assert_eq!(empty.stats.stats_sources, None);
        assert_eq!(empty.stats.num_running_queries, Some(0));
    }

    #[test]
    fn legacy_rates_must_be_finite_and_not_negative() {
        let share = PoolShare::from_legacy(
            "m",
            LegacyStatus::Active,
            LegacyModelStats {
                output_tps: -1.0,
                max_input_tps: Some(f64::NAN),
                last_mean_input_tps: f64::INFINITY,
                max_output_tps: -5.0,
                ..LegacyModelStats::default()
            },
        );
        assert_eq!(share.stats.output_tps, None);
        assert_eq!(share.stats.max_input_tps, None);
        assert_eq!(share.stats.last_mean_input_tps, None);
        assert_eq!(share.stats.max_output_tps, None);
        let zero_max = PoolShare::from_legacy(
            "m",
            LegacyStatus::Active,
            LegacyModelStats {
                max_input_tps: Some(0.0),
                ..LegacyModelStats::default()
            },
        );
        assert_eq!(zero_max.stats.max_input_tps, None);
    }

    // D-PRL-08 (SRD SEL-04): the legacy mapping round-trips every value a legacy producer can
    // express.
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

    // D-PRL-08 (SRD PRL-03): PoolShare <-> wire ModelState is a direct, lossless mapping.
    #[test]
    fn model_state_round_trips() {
        let share = full_share();
        let state = ModelState::from(share.clone());
        assert_eq!(state.status, Some(ModelStatus::Active));
        assert_eq!(state.admission, Some(Admission::NewFull));
        assert_eq!(state.state_observed_at_unix_ms, Some(1_767_225_600_100));
        assert_eq!(state.stats_observed_at_unix_ms, Some(1_767_225_600_050));
        assert_eq!(state.stats.as_ref(), Some(&share.stats));
        assert_eq!(PoolShare::from(state.clone()), share);

        // No stats: absent on the wire, all-unknown in the share, both ways.
        let bare = PoolShare {
            status: Some(ModelStatus::Draining),
            ..PoolShare::unknown("m")
        };
        let bare_state = ModelState::from(bare.clone());
        assert_eq!(bare_state.stats, None);
        assert_eq!(PoolShare::from(bare_state.clone()), bare);
        assert_eq!(
            ModelState::from(PoolShare::from(bare_state.clone())),
            bare_state
        );
        assert_eq!(ModelState::from(PoolShare::from(state.clone())), state);

        // The one normalisation: stats with every field unknown are the same as no stats.
        let empty_stats = ModelState {
            model: "m".to_owned(),
            stats: Some(ModelStats::default()),
            ..ModelState::default()
        };
        let share = PoolShare::from(empty_stats.clone());
        assert_eq!(share, PoolShare::unknown("m"));
        assert_eq!(
            ModelState::from(share),
            ModelState {
                stats: None,
                ..empty_stats
            }
        );
    }

    // D-PRL-08 (SRD PRL-03, SEL-04): a share survives the control-stream encoding unchanged.
    #[test]
    fn pool_share_survives_state_update_encoding() {
        let shares = vec![
            full_share(),
            PoolShare {
                status: Some(ModelStatus::Inactive),
                ..PoolShare::unknown("idle")
            },
        ];
        let frame = ControlFrame::StateUpdate(StateUpdate {
            revision: 3,
            models: shares.iter().cloned().map(ModelState::from).collect(),
            observed_at_unix_ms: Some(1_767_225_600_200),
        });
        let decoded = decode_control_frame(&encode_control_frame(&frame).unwrap()).unwrap();
        let ControlFrame::StateUpdate(update) = decoded else {
            panic!("decoded a different frame: {decoded:?}");
        };
        let decoded: Vec<PoolShare> = update.models.into_iter().map(PoolShare::from).collect();
        assert_eq!(decoded, shares);
    }

    #[test]
    fn draining_maps_to_legacy_inactive() {
        let mut share = PoolShare::unknown("m");
        assert_eq!(share.stats, ModelStats::default());
        share.status = Some(ModelStatus::Draining);
        assert_eq!(share.to_legacy().0, LegacyStatus::Inactive);
    }
}
