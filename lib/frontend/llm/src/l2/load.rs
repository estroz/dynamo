// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend's load source for the L2 relay role: this replica's share of each model, built
//! from the frontend's own accounting (SDD 3.6, D-PRL-05, D-PRL-08; SDD 3.5, D-PXY-04, D-PXY-05).
//!
//! Implements:
//! - SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09): the load is the proxy's own accounting.
//!   [`FrontendLoadSource`] reads `Metrics::frontend_load_snapshot` with the model manager's
//!   `committed_model_views` (the frame the `frontend_load` publisher sends, without advancing
//!   its sequence), and needs no engine metrics.
//! - SDD 3.6, D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): the frame becomes pool-link's
//!   `PoolShare` through pool-link's conversion and `RateBaseline` (the `dynamo` feature), written
//!   once in pool-link. Each share fills `queue_size`, `queued_input_size` and
//!   `num_running_queries` (Stargate does not offer a model without them) and leaves what the
//!   frame does not know `None`.
//! - SDD 3.5, D-PXY-04 (SRD PXY-07): per-model requests in flight, awaiting first token and
//!   generating, and input and output tokens, as the frontend already counts them; tunnel requests
//!   pass through the same handlers and are counted with everything else.
//! - SDD 3.5, D-PXY-05 (SRD PXY-08, MDL-02) and D-PXY-06 (SRD PXY-09, MDL-08): a model is active
//!   while the model manager has it ready to serve and the frontend is not draining; from
//!   `ServiceStage::Draining` on it is reported `draining`, and inactive once stopping. A declared
//!   model this replica has not registered is reported inactive, every other value unknown.
//! - SDD 3.6, D-PRL-01 (SRD PRL-01, DSC-04, MDL-09): with the pool's declared models
//!   ([`FrontendLoadSource::with_declared_models`]) the source emits exactly one share per
//!   declared name. A declared alias gets the share of the model it resolves to
//!   (`ModelManager::resolve_canonical_name`), because the frontend counts an alias's requests
//!   under the model it serves (`committed_model_views`).
//!
//! D-PXY-13 (SRD PXY-12, PRC-03): constructing a source reads nothing and starts nothing, and only
//! the relay role calls it. The existing `frontend_load` publisher and the Pool Relay are not
//! touched: the snapshot does not advance the frame `sequence`, so the publisher's first frame is
//! still sequence 1, which the Pool Relay reads as counting from zero.
//!
//! Design note (D-PRL-01, D-PRL-08): an alias and the model it resolves to, both declared, report
//! the same counters under two names; the frontend does not split load by the requested name.
//!
//! # Seam for the relay role
//!
//! [`LoadSource`] is a local copy of pool-link's `control::LoadSource` on `l2/control-role`
//! (same name, same single method). That branch is not merged, so this crate cannot name it yet.
//! When it merges, replace the trait below with `pub use dynamo_pool_link::control::LoadSource;`;
//! [`FrontendLoadSource`]'s impl then compiles unchanged and is passed to
//! `RelayRole::builder(declaration, Arc::new(source), connected)`.
//!
//! Design note (D-PRL-08, D-PXY-03): the admission state is set only when it is known: `HardFull`
//! from draining on (the frontend refuses every new request then, `track_inflight_inference` and
//! the tunnel's `draining` refusal), else `None`. The frontend's other refusals are decided per
//! request (all workers busy, queue deadline), and the frame carries no coarse admission state.
//!
//! Design note (D-PXY-05): "readiness changes are published at once" needs the relay role to be
//! told when a model's readiness changes (`RelayRole::load_changed`). The frontend learns that
//! in `entrypoint::input::http`'s model-update task; calling `load_changed` there is part of
//! wiring the role. Until then a change is published at the next heartbeat (1 s).

use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use dynamo_http_server::lifecycle::ServiceStage;
use dynamo_pool_link::state::{Admission, ModelStatus, PoolShare, RateBaseline};
use parking_lot::Mutex;

use crate::http::service::service_v2::State;

// D-PRL-05 (SRD PRL-07, PRL-09): the seam; identical in shape to pool-link's
// `control::LoadSource` (l2/control-role). Replace with a re-export once that branch merges.
/// Where the relay role reads this replica's load: one [`PoolShare`] per model it serves.
///
/// Implementations read in-process counters and return at once (SRD PRL-10); the role calls
/// [`Self::shares`] on every control stream after each coalescing window and heartbeat.
pub trait LoadSource: Send + Sync + 'static {
    /// This replica's current share of each model it serves.
    fn shares(&self) -> Vec<PoolShare>;
}

// D-PRL-05 (SRD PRL-07, PRL-09), D-PXY-04 (SRD PXY-07): the frontend's accounting as pool state.
/// The Dynamo frontend's [`LoadSource`]: its `frontend_load` frame, converted by pool-link, with
/// draining and admission from the service stage.
pub struct FrontendLoadSource {
    state: Arc<State>,
    frontend_instance_id: u64,
    /// The pool's declared model names; `None` emits one share per committed model.
    declared: Option<Vec<String>>,
    /// Rate baselines for `output_tps`; shared by every control stream that reads this source.
    baseline: Mutex<RateBaseline>,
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
        }
    }

    // D-PRL-01 (SRD PRL-01, DSC-04): one share per declared name, aliases resolved.
    /// Emit exactly one share per name in `models` (the pool declaration's): the share of the
    /// committed model the name resolves to, renamed to the declared name, or an inactive share
    /// with every other value unknown when this replica has not registered it.
    pub fn with_declared_models<I, S>(mut self, models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.declared = Some(models.into_iter().map(Into::into).collect());
        self
    }
}

impl LoadSource for FrontendLoadSource {
    fn shares(&self) -> Vec<PoolShare> {
        // D-PXY-05 (SRD PXY-08, MDL-02), D-PXY-06 (SRD PXY-09, MDL-08): a draining frontend still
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
        let served = self.baseline.lock().pool_shares(
            &frame,
            Instant::now(),
            collected_at_unix_ms,
            draining,
        );
        let mut shares = match &self.declared {
            None => served,
            Some(declared) => declared
                .iter()
                .map(|name| {
                    let canonical = self.state.manager().resolve_canonical_name(name);
                    match served.iter().find(|share| share.model == canonical) {
                        Some(share) => PoolShare {
                            model: name.clone(),
                            ..share.clone()
                        },
                        // D-PXY-05 (SRD PXY-08, MDL-02): declared but not served here.
                        None => PoolShare {
                            status: Some(ModelStatus::Inactive),
                            state_observed_at_unix_ms: Some(collected_at_unix_ms),
                            ..PoolShare::unknown(name.clone())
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

    // D-PXY-06 (SRD PXY-09, MDL-08): the service stage drives draining and admission.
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
            .with_declared_models(["model-a", "alias-a", "model-b"]);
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

    // D-PXY-13 (SRD PXY-12, PRC-03): no committed model, no share; the source invents nothing.
    #[tokio::test]
    async fn no_models_no_shares() {
        let service = HttpService::builder().build().unwrap();
        let source = FrontendLoadSource::new(service.state_clone(), 7);
        assert!(source.shares().is_empty());
    }
}
