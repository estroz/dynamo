// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend's load source for the L2 accounting feed: this replica's share of each model,
//! built from the frontend's own accounting (SDD 3.6, D-PRL-05, D-PRL-08; SDD 3.5, D-PXY-04,
//! D-PXY-05, D-PXY-15).
//!
//! Implements:
//! - SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09): the load is the proxy's own accounting.
//!   [`FrontendLoadSource`] reads `Metrics::frontend_load_snapshot` with the model manager's
//!   `committed_model_views` (the frame the `frontend_load` publisher sends, without advancing
//!   its sequence), and needs no engine metrics.
//! - SDD 3.6, D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): the frame becomes pool-link's
//!   `PoolShare` through pool-link's conversion and `RateBaseline` (the `dynamo` feature), written
//!   once in pool-link. Each share fills `queue_size`, `queued_input_size` and
//!   `num_running_queries` (Stargate does not offer a model without them) and `output_tps`, and
//!   leaves what the frame does not know `None`.
//! - SDD 3.6, D-PRL-08 (SRD PRL-07, BKD-08) and SDD 3.2, D-SG-12 (SRD SEL-06): the input rates
//!   Stargate weighs pools by, meaning what Pylon's mean, since Stargate sums them across a pool's
//!   replicas whatever their proxy:
//!   - `last_mean_input_tps` is Pylon's measured prefill throughput: pool-link's
//!     `state::InputIntervalWindow` (ported from Pylon) over each request's prompt tokens
//!     (uncached ones once the engine reports its cache hits) and its time from the start of its
//!     time to first token to its first output, which the frontend's metrics report through an
//!     input-interval sink ([`FrontendLoadSource::input_interval_sink`]). The engine's cache
//!     report reaches the metrics with the first chunk when the engine sends it there (vLLM);
//!     for a model whose engine reported cache hits before, a request still without its report
//!     is held as pending, as Pylon does, until the report or the end of the request, so cached
//!     prompt tokens are never counted as prefill. The KV router's cache estimate is not used.
//!     The last rate stays until the next. Before the first, it is the configured capacity, as
//!     Pylon's `--initial-input-tps` seed, else unknown.
//!   - `max_input_tps` is the configured capacity only (`--l2-input-tps-capacity`), else
//!     unknown: a peak of arriving prompts measures demand, not capacity, and unlike Pylon's,
//!     the frontend's maximum is never raised by a measurement.
//!
//!   Without a configured capacity, Stargate's first-turn placement gives the pool the median of
//!   the others' weights only until its first mean is measured, and from then on weighs it by its
//!   live `last_mean_input_tps`, which moves with load (and lies below Pylon pools' measured
//!   maxima). Deployments next to Pylon pools should set `--l2-input-tps-capacity`; the L2 start
//!   logs when it is unset.
//! - SDD 3.5, D-PXY-04 (SRD PXY-07): per-model requests in flight, awaiting first token and
//!   generating, and input and output tokens, as the frontend already counts them; tunnel requests
//!   pass through the same handlers and are counted with everything else.
//! - SDD 3.5, D-PXY-05 (SRD PXY-08, MDL-02) and D-PXY-06 (SRD PXY-09, MDL-09): a model is active
//!   while the model manager has it ready to serve and the frontend is not draining; from
//!   `ServiceStage::Draining` on it is reported `draining`, and inactive once stopping. A declared
//!   model this replica has not registered is reported inactive, every other value unknown.
//! - SDD 3.6, D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): with the pool's declared models
//!   ([`FrontendLoadSource::with_declared_models`]) the source emits exactly one share per
//!   declared name. A declared alias gets the share of the model it resolves to
//!   (`ModelManager::resolve_canonical_name`), because the frontend counts an alias's requests
//!   under the model it serves (`committed_model_views`).
//!
//! D-PXY-13 (SRD PXY-12, PRC-03): constructing a source reads nothing and starts nothing, and only
//! the feed calls it. The snapshot does not advance the frame `sequence` of the `frontend_load`
//! publisher, which an L2 frontend does not run (D-PXY-15: one load path per pool; the HTTP
//! entrypoint turns it off when L2 is configured) and every other frontend runs unchanged.
//!
//! Design note (D-PRL-01, D-PRL-08): an alias and the model it resolves to, both declared, report
//! the same counters under two names; the frontend does not split load by the requested name.
//!
//! # The feed's load source
//!
//! [`FrontendLoadSource`] implements pool-link's `feed::LoadSource` (re-exported here as
//! [`LoadSource`]; the trait the embedded relay role read, moved unchanged) and is handed to the
//! feed port (`feed::FeedServer`) by `super::start`. That task calls
//! [`FrontendLoadSource::refresh`] on a short tick and when the model watcher reports an update,
//! and `FeedServer::load_changed` when the shares changed (or at once on an update), so changes
//! reach the relay replicas within that tick plus the feed's coalescing window (50 ms).
//!
//! Design note (D-PRL-03, D-PXY-15, PRL-10): once refreshed, the source answers every relay
//! connection from the refreshed shares, so one snapshot of the accounting per tick serves every
//! relay replica, and an idle frontend computes one snapshot per tick and wakes no connection.
//! Without a refresh (and after [`FrontendLoadSource::uncache`], during the drain) every read
//! takes a fresh snapshot.
//!
//! Design note (D-PRL-08, D-PXY-03): the admission state is set only when it is known: `HardFull`
//! from draining on (the frontend refuses every new request then, `track_inflight_inference` and
//! the tunnel's `draining` refusal), else `None`. The frontend's other refusals are decided per
//! request (all workers busy, queue deadline), and the frame carries no coarse admission state.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use dynamo_http_server::lifecycle::ServiceStage;
use dynamo_metrics::request::{InputIntervalSample, InputIntervalSink};
use dynamo_pool_link::state::{
    Admission, InputIntervalWindow, ModelStats, ModelStatus, PoolShare, RateBaseline,
    RequestInputInterval,
};
use parking_lot::Mutex;

use crate::http::service::l2_tunnel::DeclaredModels;
use crate::http::service::service_v2::State;

/// Re-exported: the feed's load source trait (pool-link `feed`).
pub use dynamo_pool_link::feed::LoadSource;

// D-PRL-05 (SRD PRL-07, PRL-09), D-PXY-04 (SRD PXY-07): the frontend's accounting as pool state.
/// The Dynamo frontend's [`LoadSource`]: its `frontend_load` frame, converted by pool-link, with
/// draining and admission from the service stage.
pub struct FrontendLoadSource {
    state: Arc<State>,
    frontend_instance_id: u64,
    /// The pool's declared model names; `None` emits one share per committed model.
    declared: Option<DeclaredModels>,
    /// Rate baselines for `output_tps`; shared by every relay connection that reads this source.
    baseline: Mutex<RateBaseline>,
    /// The shares of the last [`Self::refresh`], answered to every reader until the next one.
    cached: Mutex<Option<Vec<PoolShare>>>,
    /// This replica's configured prefill capacity, input tokens per second.
    input_tps_capacity: Option<f64>,
    /// The measured input rates.
    input_rates: Arc<InputRates>,
}

/// Most request samples kept between two snapshots; older ones are dropped first.
const MAX_PENDING_INPUT_SAMPLES: usize = 4_096;

// D-PRL-08 (SRD PRL-07, BKD-08): Pylon's measured input rate, per served model.
/// The input rates measured from the frontend's requests.
#[derive(Default)]
struct InputRates {
    /// Samples since the last snapshot, oldest first.
    pending: Mutex<VecDeque<InputIntervalSample>>,
    /// Per model label: its window and what it measured.
    models: Mutex<HashMap<String, ModelInputRate>>,
}

/// One model's input-rate window and what it measured.
#[derive(Default)]
struct ModelInputRate {
    window: InputIntervalWindow,
    /// The last rate measured.
    last: Option<f64>,
    /// The engine has reported its prefix-cache hits for this model before (Pylon's
    /// `chat_cache_details_observed`): a request without the report yet is held as pending.
    cache_details_observed: bool,
}

impl InputIntervalSink for InputRates {
    fn observe(&self, sample: InputIntervalSample) {
        let mut pending = self.pending.lock();
        if pending.len() >= MAX_PENDING_INPUT_SAMPLES {
            pending.pop_front();
        }
        pending.push_back(sample);
    }
}

impl InputRates {
    /// Applies the samples received since the last call; returns each model's last rate, for
    /// the models in `served` (the others' windows are dropped).
    fn rates(&self, served: &[PoolShare]) -> HashMap<String, f64> {
        let samples: Vec<InputIntervalSample> = self.pending.lock().drain(..).collect();
        let mut models = self.models.lock();
        for sample in samples {
            let model = models.entry(sample.model.clone()).or_default();
            model.cache_details_observed |= sample.cached_tokens.is_some();
            // Cached tokens above the prompt total are inconsistent: count the total, as Pylon.
            let uncached_tokens = sample
                .cached_tokens
                .and_then(|cached| sample.prompt_tokens.checked_sub(cached));
            // Pylon's pending requests: an engine known to report its cache hits will report
            // this request's later; until then it holds its place without being counted.
            let pending = sample.cached_tokens.is_none()
                && !sample.final_observation
                && model.cache_details_observed;
            if let Some(rate) = model.window.observe(RequestInputInterval {
                request: sample.request,
                submitted_at: sample.submitted_at,
                first_output_at: sample.first_output_at,
                prompt_tokens: sample.prompt_tokens,
                uncached_tokens,
                pending,
            }) {
                model.last = Some(rate);
            }
        }
        models.retain(|model, _| served.iter().any(|share| share.model == *model));
        models
            .iter()
            .filter_map(|(name, model)| model.last.map(|rate| (name.clone(), rate)))
            .collect()
    }
}

impl std::fmt::Debug for FrontendLoadSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrontendLoadSource")
            .field("frontend_instance_id", &self.frontend_instance_id)
            .finish_non_exhaustive()
    }
}

impl FrontendLoadSource {
    /// A source reading `state`'s metrics and model manager. `frontend_instance_id` labels the
    /// frames (the runtime's connection ID, as the `frontend_load` publisher uses); output rates
    /// restart when it or the metrics incarnation changes.
    pub fn new(state: Arc<State>, frontend_instance_id: u64) -> Self {
        Self {
            state,
            frontend_instance_id,
            declared: None,
            baseline: Mutex::new(RateBaseline::new()),
            cached: Mutex::new(None),
            input_tps_capacity: None,
            input_rates: Arc::default(),
        }
    }

    // D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07): a capacity is configured, never measured.
    /// Publish `capacity` (input tokens per second) as every served model's `max_input_tps`,
    /// and as its `last_mean_input_tps` until a rate is measured; `None` leaves both unknown
    /// until then.
    pub fn with_input_tps_capacity(mut self, capacity: Option<f64>) -> Self {
        self.input_tps_capacity = capacity;
        self
    }

    /// The sink the frontend's metrics report every request's prompt interval to
    /// (`Metrics::set_input_interval_sink`); this source measures `last_mean_input_tps` from them.
    pub fn input_interval_sink(&self) -> Arc<dyn InputIntervalSink> {
        self.input_rates.clone()
    }

    // D-PRL-01 (SRD PRL-01, DSC-04): one share per declared name, aliases resolved.
    /// Emit exactly one share per name `declared` holds (the pool declaration's, kept current):
    /// the share of the committed model the name resolves to, renamed to the declared name, or an
    /// inactive share with every other value unknown when this replica has not registered it.
    pub fn with_declared_models(mut self, declared: DeclaredModels) -> Self {
        self.declared = Some(declared);
        self
    }

    // D-PRL-03 (SRD PRL-03, PRL-10), D-PXY-15 (SRD PRL-10): one snapshot per tick for every relay
    // connection.
    /// Takes a snapshot of the shares and answers every read with it until the next refresh;
    /// returns whether the shares changed since the last refresh (timestamps aside), that is,
    /// whether the feed should be told the load changed.
    pub fn refresh(&self) -> bool {
        let shares = self.snapshot();
        let mut cached = self.cached.lock();
        let changed = cached
            .as_deref()
            .is_none_or(|previous| !same_shares(previous, &shares));
        *cached = Some(shares);
        changed
    }

    /// Stops answering from the last refresh: every read takes a fresh snapshot again.
    pub fn uncache(&self) {
        *self.cached.lock() = None;
    }

    fn snapshot(&self) -> Vec<PoolShare> {
        // D-PXY-05 (SRD PXY-08, MDL-02), D-PXY-06 (SRD PXY-09, MDL-09): a draining frontend still
        // serves its in-flight requests, so its models are draining, not inactive; once stopping
        // they are inactive.
        let stage = self.state.service_stage();
        let serving = stage != ServiceStage::Stopping;
        let draining = stage != ServiceStage::Ready;
        // D-PXY-13 (SRD PXY-12, PRC-03): the snapshot leaves the publisher's sequence alone.
        let frame = self.state.metrics_clone().frontend_load_snapshot(
            self.frontend_instance_id,
            serving,
            self.state.manager().committed_model_views(),
        );
        let collected_at_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as u64);
        let mut served = self.baseline.lock().pool_shares(
            &frame,
            Instant::now(),
            collected_at_unix_ms,
            draining,
        );
        // D-PRL-08 (SRD PRL-07, BKD-08), D-SG-12 (SRD SEL-06): Pylon's measured mean, seeded by
        // the configured capacity; the maximum is the capacity only.
        let rates = self.input_rates.rates(&served);
        for share in &mut served {
            share.stats.last_mean_input_tps =
                rates.get(&share.model).copied().or(self.input_tps_capacity);
            share.stats.max_input_tps = self.input_tps_capacity;
        }
        let mut shares = match &self.declared {
            None => served,
            Some(declared) => declared
                .names()
                .into_iter()
                .map(|name| {
                    let canonical = self.state.manager().resolve_canonical_name(&name);
                    match served.iter().find(|share| share.model == canonical) {
                        Some(share) => PoolShare {
                            model: name,
                            ..share.clone()
                        },
                        // D-PXY-05 (SRD PXY-08, MDL-02): declared but not served here.
                        None => PoolShare {
                            status: Some(ModelStatus::Inactive),
                            state_observed_at_unix_ms: Some(collected_at_unix_ms),
                            ..PoolShare::unknown(name)
                        },
                    }
                })
                .collect(),
        };
        if draining {
            for share in &mut shares {
                share.admission = Some(Admission::HardFull);
            }
        }
        shares
    }
}

impl LoadSource for FrontendLoadSource {
    fn shares(&self) -> Vec<PoolShare> {
        if let Some(shares) = self.cached.lock().as_ref() {
            return shares.clone();
        }
        self.snapshot()
    }
}

/// Whether two snapshots report the same state and counters, observation times aside.
fn same_shares(a: &[PoolShare], b: &[PoolShare]) -> bool {
    let values = |share: &PoolShare| {
        let stats = ModelStats {
            stats_observed_at_unix_ms: None,
            ..share.stats.clone()
        };
        (share.model.clone(), share.status, share.admission, stats)
    };
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| values(a) == values(b))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_pool_link::state::ModelStatus;

    use super::*;
    use crate::http::service::service_v2::HttpService;

    fn service_with_model(model: &str) -> HttpService {
        let service = HttpService::builder().build().unwrap();
        service
            .model_manager()
            .add_chat_completions_model(
                model,
                "checksum",
                Arc::new(StreamingEngineAdapter::new(make_echo_engine())),
            )
            .unwrap();
        service
    }

    // D-PRL-05 (SRD PRL-07), D-PRL-08 (SRD SEL-04): one share per committed model, with the
    // counters Stargate requires and the unknowns left unknown.
    #[tokio::test]
    async fn shares_fill_the_required_counters() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        let shares = source.shares();
        assert_eq!(shares.len(), 1);
        let share = &shares[0];
        assert_eq!(share.model, "model-a");
        assert_eq!(share.status, Some(ModelStatus::Active));
        assert_eq!(share.admission, None);
        assert_eq!(share.stats.queue_size, Some(0));
        assert_eq!(share.stats.queued_input_size, Some(0));
        assert_eq!(share.stats.num_running_queries, Some(0));
        assert_eq!(share.stats.kv_cache_capacity_tokens, None);
        assert!(share.stats_observed_at_unix_ms.is_some());
        assert_eq!(
            share.stats.stats_sources.as_deref(),
            Some(&["frontend_load".to_owned()][..])
        );
    }

    // D-PXY-06 (SRD PXY-09, MDL-09): the service stage drives draining and admission.
    #[tokio::test]
    async fn draining_and_stopping_follow_the_service_stage() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);

        service.state().start_draining();
        let share = source.shares().remove(0);
        assert_eq!(share.status, Some(ModelStatus::Draining));
        assert_eq!(share.admission, Some(Admission::HardFull));

        service.state().start_stopping();
        let share = source.shares().remove(0);
        assert_eq!(share.status, Some(ModelStatus::Inactive));
        assert_eq!(share.admission, Some(Admission::HardFull));
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-PXY-05 (SRD PXY-08): one share per declared name; an
    // alias gets the served model's share, an unregistered model an inactive one.
    #[tokio::test]
    async fn declared_names_get_one_share_each() {
        let service = service_with_model("model-a");
        assert!(service.model_manager().register_alias("alias-a", "model-a"));
        let source = FrontendLoadSource::new(service.state_clone(), 7)
            .with_declared_models(DeclaredModels::new(["model-a", "alias-a", "model-b"]));
        let shares = source.shares();
        let names: Vec<_> = shares.iter().map(|share| share.model.as_str()).collect();
        assert_eq!(names, ["model-a", "alias-a", "model-b"]);
        assert_eq!(shares[0].status, Some(ModelStatus::Active));
        assert_eq!(shares[1].status, Some(ModelStatus::Active));
        assert_eq!(shares[1].stats, shares[0].stats);
        assert_eq!(shares[2].status, Some(ModelStatus::Inactive));
        assert_eq!(shares[2].stats.queue_size, None);
        assert!(shares[2].state_observed_at_unix_ms.is_some());
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): reading the load never advances the publisher's sequence.
    #[tokio::test]
    async fn shares_leave_the_published_sequence_alone() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        source.shares();
        source.shares();
        let metrics = service.state().metrics_clone();
        assert_eq!(metrics.frontend_load(7, true, Vec::new()).sequence, 1);
    }

    // D-PRL-03 (SRD PRL-03, PRL-10): a refresh reports a change only when the shares changed,
    // and every read answers from it until the next refresh.
    #[tokio::test]
    async fn refresh_reports_changes_and_serves_every_reader() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        assert!(source.refresh(), "the first refresh is a change");
        assert!(!source.refresh(), "nothing changed");

        // Draining changes the status and the admission: a change, and the cached shares show it.
        service.state().start_draining();
        assert_eq!(source.shares()[0].status, Some(ModelStatus::Active));
        assert!(source.refresh());
        assert_eq!(source.shares()[0].status, Some(ModelStatus::Draining));
        assert!(!source.refresh());

        // Without the cache every read is fresh again.
        service.state().start_stopping();
        source.uncache();
        assert_eq!(source.shares()[0].status, Some(ModelStatus::Inactive));
    }

    fn interval(
        request: u64,
        prompt_tokens: u64,
        cached_tokens: Option<u64>,
    ) -> InputIntervalSample {
        let submitted_at = Instant::now();
        InputIntervalSample {
            model: "model-a".to_owned(),
            request,
            submitted_at,
            first_output_at: submitted_at + std::time::Duration::from_millis(100),
            prompt_tokens,
            cached_tokens,
            final_observation: cached_tokens.is_some(),
        }
    }

    // D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07): a configured capacity is the maximum, and the
    // mean until one is measured; without one both are unknown, never 0.
    #[tokio::test]
    async fn capacity_is_the_maximum_and_seeds_the_mean() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        let stats = source.shares().remove(0).stats;
        assert_eq!(
            (stats.last_mean_input_tps, stats.max_input_tps),
            (None, None)
        );

        let source = FrontendLoadSource::new(service.state_clone(), 7)
            .with_input_tps_capacity(Some(5_000.0));
        let stats = source.shares().remove(0).stats;
        assert_eq!(
            (stats.last_mean_input_tps, stats.max_input_tps),
            (Some(5_000.0), Some(5_000.0))
        );
    }

    // D-PRL-08 (SRD PRL-07, BKD-08): the mean is Pylon's measured prefill rate: prompt tokens over
    // the time to first output, uncached ones once the engine reports its cache hits; it stays
    // until the next rate, and the maximum stays the capacity.
    #[tokio::test]
    async fn the_mean_follows_the_requests() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7)
            .with_input_tps_capacity(Some(5_000.0));
        let sink = source.input_interval_sink();
        let first = interval(1, 4_000, None);
        sink.observe(first.clone());
        let stats = source.shares().remove(0).stats;
        let close = |value: Option<f64>, expected: f64| {
            value.is_some_and(|value| (value - expected).abs() < 1e-6)
        };
        assert!(close(stats.last_mean_input_tps, 40_000.0), "{stats:?}");
        assert_eq!(stats.max_input_tps, Some(5_000.0));

        // The engine reports 3,000 cached tokens: 1,000 uncached in 100 ms.
        sink.observe(InputIntervalSample {
            cached_tokens: Some(3_000),
            final_observation: true,
            ..first
        });
        assert!(close(
            source.shares().remove(0).stats.last_mean_input_tps,
            10_000.0
        ));
        // Idle: the last rate stays.
        assert!(close(
            source.shares().remove(0).stats.last_mean_input_tps,
            10_000.0
        ));
    }

    // D-PRL-08 (SRD PRL-07, BKD-08): once the engine has reported cache hits for a model, a
    // request still without its report is held, never counted with its cached tokens: the mean
    // waits for the report (or the request's end).
    #[tokio::test]
    async fn a_request_waits_for_its_late_cache_report() {
        let service = service_with_model("model-a");
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        let sink = source.input_interval_sink();
        let close = |value: Option<f64>, expected: f64| {
            value.is_some_and(|value| (value - expected).abs() < 1e-6)
        };
        let mean = || source.shares().remove(0).stats.last_mean_input_tps;
        let start = Instant::now();
        let at = |ms: u64| start + std::time::Duration::from_millis(ms);
        let sample = |request, from: u64, prompt_tokens, cached_tokens, final_observation| {
            InputIntervalSample {
                model: "model-a".to_owned(),
                request,
                submitted_at: at(from),
                first_output_at: at(from + 100),
                prompt_tokens,
                cached_tokens,
                final_observation,
            }
        };
        // The engine reports cache hits with the first chunk: 1,000 uncached tokens in 100 ms.
        sink.observe(sample(1, 0, 4_000, Some(3_000), true));
        assert!(close(mean(), 10_000.0));

        // A 10,000-token prompt, 9,000 cached, whose report comes only at the end.
        sink.observe(sample(2, 1_000, 10_000, None, false));
        // Newer requests resolve at once; the held request is never counted with its cached
        // tokens: the mean stays the last one measured before it, never about 10x high.
        for request in 3..12 {
            sink.observe(sample(request, request * 1_000, 1_000, Some(0), true));
            assert!(
                close(mean(), 10_000.0),
                "after request {request}: {:?}",
                mean()
            );
        }
        sink.observe(sample(2, 1_000, 10_000, Some(9_000), true));
        assert!(close(mean(), 10_000.0), "{:?}", mean());
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): no committed model, no share; the source invents nothing.
    #[tokio::test]
    async fn no_models_no_shares() {
        let service = HttpService::builder().build().unwrap();
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        assert!(source.shares().is_empty());
    }
}
