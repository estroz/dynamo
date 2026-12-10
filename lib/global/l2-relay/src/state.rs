// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo pool's pool-wide state, as pool-link's `relay::PoolStateSource` (SDD 3.6,
//! D-PRL-09; SRD PRL-01, PRL-03, PRL-07).
//!
//! The facts come from `dynamo-pool-relay`'s serving state (`serving_state::ServingStateWatch`):
//! readiness per `(namespace, model)` from main's readiness evaluator
//! (`dynamo_model_card::readiness::evaluate_readiness`) over the discovery cards and instance
//! watches of the graph's namespaces, per LoRA adapter, and per serving endpoint its KV capacity
//! and concurrency from the cards and its KV usage from `kv_metrics`. [`pool_snapshot`] maps
//! them to one `relay::ModelSnapshot` per declared model name, following D-PRL-09's rules:
//!
//! - Model names: a declared name matches a served base model, an alias of one, or a served LoRA
//!   adapter (or its alias). A declared name that matches nothing in discovery is `NotReady`
//!   (announced inactive).
//! - Readiness: ready is `Ready` (active), unavailable is `NotReady` (inactive), unknown (an
//!   instance watch has not listed yet) is `None` (absent: not reported). An adapter is ready
//!   only under a ready base: it is `NotReady` when either is unavailable, `None` when either is
//!   unknown. A model served in several of the graph's namespaces is ready when any is, unknown
//!   when none is ready and any is unknown.
//! - Engine state, complete or absent field by field over the endpoints that serve the model and
//!   hold KV (aggregated or legacy workers; prefill and decode workers per role; never encode
//!   workers): KV capacity (blocks from the cards' runtime configuration times the block size,
//!   every rank declared), KV in use (the workers' `kv_metrics` over every declared rank, while
//!   the subscription lives), and max concurrency (`max_num_seqs` times the data-parallel size,
//!   every worker declaring it). A field one endpoint lacks is absent, never a partial sum; with
//!   no field known the engine state is absent.
//! - Disaggregated graphs: when the model's endpoints have prefill or decode workers, the state
//!   is reported per role (`names::ROLE_PREFILL`, `names::ROLE_DECODE`; the relay takes the
//!   pool's engine values from the decode role), and not as one engine.
//!
//! The state is re-sampled every [`DEFAULT_REFRESH`] (1 s) and on every change, so the times it
//! carries keep advancing while its sources live: Stargate ages a total out by its time
//! (D-SG-07), and a relay heartbeat refreshes nothing by itself. Once the serving state reports
//! a failure (its model-card watch ended, `ServingState::failure`) or its watch is gone, the
//! source stops sampling: the last snapshot stays with its times, so its values age out at
//! Stargate instead of being re-stamped as fresh (the relay process exits on that failure,
//! `crate::run_process`).
//!
//! Design notes:
//!
//! - Design note (D-PRL-09): "observed at" is the sampling time for the values the cards give
//!   (capacity, concurrency) and for readiness: the card and instance watches are live (an
//!   instance watch that fails makes the readiness unknown until it lists again), so the values
//!   are current as of the sample. For KV usage from `kv_metrics` too, while the subscription is
//!   up: the workers publish a rank's usage when it changes, so its last report stands until the
//!   next; a failed subscription makes it absent.
//! - Design note (D-PRL-09): KV in use is the workers' `kv_metrics` only. A worker idle since
//!   before the relay started has not reported yet, so the field stays absent until every rank
//!   has (complete or absent). The routers' scheduler views (`scheduler_load`, main's "router
//!   load": active requests' blocks and prefill tokens) are a different measure and are not
//!   published: pool-link's `EngineState` has no field for them. Main's relay publishes both;
//!   an optional router-load field (for example active decode blocks and prefill tokens per
//!   role) is a possible future addition to `EngineState` and the wire (D-PRL-09).
//! - Design note (D-PRL-09): an adapter's engine values are its base model's endpoints' (the KV
//!   cache and slots are shared), and aggregated endpoints of a model that also has prefill or
//!   decode endpoints are not reported (the roles describe the disaggregated route).
//! - Design note (D-PRL-03, D-PRL-09): re-stamping makes every sample a change, so the relay
//!   sends each declared model's pool-level entry to every Stargate replica every second even
//!   when no value changed; pool-link's `PoolStateSource` asks for a snapshot only on a change.
//!   Stargate needs the advancing times, since it ages these values by them and the relay's
//!   heartbeat refreshes nothing. A time-only refresh of pool-level entries (as `ProxyState`
//!   without models already does for proxies) would carry the same information at less cost;
//!   it needs a pool-link and D-PRL-03 change, so it is left for that item.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dynamo_pool_link::names::{ROLE_DECODE, ROLE_PREFILL};
use dynamo_pool_link::relay::{
    EngineState, ModelReadiness, ModelSnapshot, PoolSnapshot, PoolStateSource,
};
use dynamo_pool_relay::serving_state::{ServingEndpoint, ServingState};
use dynamo_pool_relay::{ModelTarget, TopologyEntry, TopologyReadinessState, WorkerRole};
use tokio::sync::watch;
use tokio::task::JoinHandle;

/// How often the state is re-sampled without a change, so its times advance (1 s).
pub const DEFAULT_REFRESH: Duration = Duration::from_secs(1);

/// What a declared name stands for in discovery.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Target {
    /// A base model.
    Base(String),
    /// A LoRA adapter (its served name) of a base model.
    Adapter { base: String, adapter: String },
}

impl Target {
    fn base(&self) -> &str {
        match self {
            Self::Base(base) | Self::Adapter { base, .. } => base,
        }
    }
}

/// Readiness as the topology states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tri {
    Ready,
    NotReady,
    Unknown,
}

impl From<TopologyReadinessState> for Tri {
    fn from(state: TopologyReadinessState) -> Self {
        match state {
            TopologyReadinessState::Ready => Self::Ready,
            TopologyReadinessState::Unavailable => Self::NotReady,
            TopologyReadinessState::Unknown => Self::Unknown,
        }
    }
}

/// Any ready is ready; else any unknown is unknown; else (or with none) not ready.
fn any_ready(states: impl IntoIterator<Item = Tri>) -> Tri {
    let mut unknown = false;
    for state in states {
        match state {
            Tri::Ready => return Tri::Ready,
            Tri::Unknown => unknown = true,
            Tri::NotReady => {}
        }
    }
    if unknown { Tri::Unknown } else { Tri::NotReady }
}

/// An adapter under its base: not ready when either is not, unknown when either is unknown.
fn under_base(base: Tri, adapter: Tri) -> Tri {
    match (base, adapter) {
        (Tri::NotReady, _) | (_, Tri::NotReady) => Tri::NotReady,
        (Tri::Unknown, _) | (_, Tri::Unknown) => Tri::Unknown,
        (Tri::Ready, Tri::Ready) => Tri::Ready,
    }
}

// D-PRL-09 (SRD PRL-01): declared names match served names or aliases.
/// Every name discovery serves, with what it stands for.
fn served_names(state: &ServingState) -> BTreeMap<String, BTreeSet<Target>> {
    let mut names: BTreeMap<String, BTreeSet<Target>> = BTreeMap::new();
    for endpoint in state.endpoints.values() {
        for registration in &endpoint.registrations {
            let target = match registration.target() {
                ModelTarget::Base { base_model } => Target::Base(base_model.as_str().to_owned()),
                ModelTarget::Lora { base_model, .. } => Target::Adapter {
                    base: base_model.as_str().to_owned(),
                    adapter: registration.model().as_str().to_owned(),
                },
            };
            let model = registration.model().as_str().to_owned();
            for name in std::iter::once(model).chain(
                registration
                    .aliases()
                    .iter()
                    .map(|alias| alias.as_str().to_owned()),
            ) {
                names.entry(name).or_default().insert(target.clone());
            }
        }
    }
    names
}

// D-PRL-09 (SRD PRL-01, PRL-03): unknown is absent, not ready inactive, ready active; LoRA per
// adapter under a ready base.
fn readiness(targets: &BTreeSet<Target>, entries: &[&TopologyEntry]) -> Tri {
    any_ready(targets.iter().flat_map(|target| {
        entries
            .iter()
            .filter(move |entry| entry.model.as_str() == target.base())
            .filter_map(move |entry| match target {
                Target::Base(_) => Some(Tri::from(entry.state)),
                Target::Adapter { adapter, .. } => entry
                    .adapters
                    .iter()
                    .find(|candidate| candidate.model.as_str() == adapter)
                    .map(|candidate| under_base(entry.state.into(), candidate.state.into())),
            })
    }))
}

/// Sums `field` over `endpoints`: `Some` only when every one has it.
fn sum_all(
    endpoints: &[&ServingEndpoint],
    field: impl Fn(&ServingEndpoint) -> Option<u64>,
) -> Option<u64> {
    endpoints.iter().try_fold(0u64, |sum, endpoint| {
        field(endpoint).map(|value| sum.saturating_add(value))
    })
}

// D-PRL-09 (SRD PRL-07): KV in use is the workers' report only.
/// One endpoint's KV blocks in use: the workers' report over every declared rank, while its
/// subscription lives; `None` otherwise.
fn used_blocks(endpoint: &ServingEndpoint) -> Option<u64> {
    let load = &endpoint.load;
    load.kv_live.then_some(load.kv.kv_used_blocks).flatten()
}

// D-PRL-09 (SRD PRL-03, PRL-07): engine values complete or absent, field by field.
/// The engine state of `endpoints`; `None` when none of its fields is known (or no endpoint).
fn engine_of(endpoints: &[&ServingEndpoint], now_ms: u64) -> Option<EngineState> {
    if endpoints.is_empty() {
        return None;
    }
    let tokens = |blocks: u64, endpoint: &ServingEndpoint| {
        endpoint
            .kv_block_size
            .map(|size| blocks.saturating_mul(u64::from(size)))
    };
    let capacity = sum_all(endpoints, |endpoint| {
        endpoint
            .load
            .kv
            .total_kv_blocks
            .and_then(|blocks| tokens(blocks, endpoint))
    });
    let used = sum_all(endpoints, |endpoint| {
        used_blocks(endpoint).and_then(|blocks| tokens(blocks, endpoint))
    });
    let concurrency = sum_all(endpoints, |endpoint| endpoint.max_concurrency);
    if capacity.is_none() && used.is_none() && concurrency.is_none() {
        return None;
    }
    Some(EngineState {
        kv_cache_capacity_tokens: capacity,
        kv_cache_used_tokens: used,
        max_engine_concurrency: concurrency,
        observed_at_unix_ms: Some(now_ms),
    })
}

fn has_role(endpoint: &ServingEndpoint, role: WorkerRole) -> bool {
    endpoint.roles.contains(&role)
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): one declared model's pool-wide state.
fn model_snapshot(
    targets: Option<&BTreeSet<Target>>,
    state: &ServingState,
    now_ms: u64,
) -> ModelSnapshot {
    // D-PRL-09 (SRD PRL-01): a declared model missing from discovery is announced inactive.
    let Some(targets) = targets else {
        return ModelSnapshot {
            readiness: Some(ModelReadiness::NotReady),
            readiness_observed_at_unix_ms: Some(now_ms),
            ..ModelSnapshot::default()
        };
    };
    let entries: Vec<&TopologyEntry> = state
        .topology
        .entries
        .iter()
        .filter(|entry| {
            targets
                .iter()
                .any(|target| entry.model.as_str() == target.base())
        })
        .collect();
    let readiness = match readiness(targets, &entries) {
        Tri::Ready => Some(ModelReadiness::Ready),
        Tri::NotReady => Some(ModelReadiness::NotReady),
        Tri::Unknown => None,
    };
    let keys: BTreeSet<String> = entries
        .iter()
        .flat_map(|entry| entry.members.iter())
        .map(|member| member.endpoint.to_string())
        .collect();
    let endpoints: Vec<&ServingEndpoint> = keys
        .iter()
        .filter_map(|key| state.endpoints.get(key))
        .collect();
    let prefill: Vec<&ServingEndpoint> = endpoints
        .iter()
        .copied()
        .filter(|endpoint| has_role(endpoint, WorkerRole::Prefill))
        .collect();
    let decode: Vec<&ServingEndpoint> = endpoints
        .iter()
        .copied()
        .filter(|endpoint| has_role(endpoint, WorkerRole::Decode))
        .collect();
    // D-PRL-09 (SRD PRL-07): engine values come only from KV-holding workers; encode workers
    // hold no KV and declare no slots.
    let aggregated: Vec<&ServingEndpoint> = endpoints
        .iter()
        .copied()
        .filter(|endpoint| {
            has_role(endpoint, WorkerRole::Aggregated) || has_role(endpoint, WorkerRole::Legacy)
        })
        .collect();
    // D-PRL-09 (SRD PRL-07): a disaggregated graph reports per role.
    let (engine, roles) = if prefill.is_empty() && decode.is_empty() {
        (engine_of(&aggregated, now_ms), BTreeMap::new())
    } else {
        let mut roles = BTreeMap::new();
        if !prefill.is_empty() {
            roles.insert(ROLE_PREFILL.to_owned(), engine_of(&prefill, now_ms));
        }
        if !decode.is_empty() {
            roles.insert(ROLE_DECODE.to_owned(), engine_of(&decode, now_ms));
        }
        (None, roles)
    };
    ModelSnapshot {
        readiness,
        readiness_observed_at_unix_ms: readiness.map(|_| now_ms),
        engine,
        roles,
    }
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): the Dynamo pool's state per declared model.
/// The pool-wide state of every `declared` model name, from `state`, sampled at `now_ms`; see
/// the module docs for the rules.
pub fn pool_snapshot(declared: &[String], state: &ServingState, now_ms: u64) -> PoolSnapshot {
    let names = served_names(state);
    PoolSnapshot {
        models: declared
            .iter()
            .map(|name| (name.clone(), model_snapshot(names.get(name), state, now_ms)))
            .collect(),
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
        })
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): the relay's pool-wide state source.
/// The Dynamo pool's [`PoolStateSource`]: [`pool_snapshot`] of the declared models over the
/// serving state, re-sampled on every change of either and every `refresh`, until the serving
/// state reports a failure or goes away (then the last snapshot stays, with its times).
/// Dropping it stops the sampling.
pub struct DynamoPoolState {
    sender: watch::Sender<PoolSnapshot>,
    task: JoinHandle<()>,
}

impl Drop for DynamoPoolState {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl DynamoPoolState {
    /// Samples `serving` for the names `declared` holds (the relay's current declaration's
    /// models). Must be called inside a Tokio runtime.
    pub fn start(
        mut serving: watch::Receiver<Arc<ServingState>>,
        mut declared: watch::Receiver<Vec<String>>,
        refresh: Duration,
    ) -> Arc<Self> {
        let sender = watch::Sender::new(PoolSnapshot::default());
        let publish = sender.clone();
        let task = tokio::spawn(async move {
            let mut tick = tokio::time::interval(refresh);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let (mut serving_open, mut declared_open) = (true, true);
            loop {
                let current = serving.borrow_and_update().clone();
                // D-PRL-09 (SRD PRL-03, PRL-07): facts that are no longer current are not
                // re-stamped; the last snapshot keeps its times and ages out at Stargate.
                if let Some(reason) = current
                    .failure
                    .as_deref()
                    .or((!serving_open).then_some("the serving-state watch is gone"))
                {
                    tracing::error!(
                        %reason,
                        "the pool-wide state is no longer current; it is not refreshed again"
                    );
                    return;
                }
                let snapshot = pool_snapshot(&declared.borrow_and_update(), &current, unix_ms());
                publish.send_if_modified(|current| {
                    if *current == snapshot {
                        return false;
                    }
                    *current = snapshot;
                    true
                });
                tokio::select! {
                    changed = serving.changed(), if serving_open => serving_open = changed.is_ok(),
                    changed = declared.changed(), if declared_open => declared_open = changed.is_ok(),
                    _ = tick.tick() => {}
                }
            }
        });
        Arc::new(Self { sender, task })
    }

    /// The snapshot now.
    pub fn get(&self) -> PoolSnapshot {
        self.sender.borrow().clone()
    }
}

impl PoolStateSource for DynamoPoolState {
    fn subscribe(&self) -> watch::Receiver<PoolSnapshot> {
        self.sender.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use dynamo_pool_relay::serving_state::{EndpointLoad, KvTotals};
    use dynamo_pool_relay::{
        AdapterReadiness, CanonicalModelId, CanonicalModelRegistration, ModelAlias, TopologyMember,
        TopologySnapshot,
    };
    use dynamo_runtime::protocols::EndpointId;

    use super::*;

    const NOW: u64 = 1_800_000_000_000;

    fn id(value: &str) -> CanonicalModelId {
        CanonicalModelId::new(value).unwrap()
    }

    fn endpoint_id(component: &str) -> EndpointId {
        EndpointId {
            namespace: "ns".to_owned(),
            component: component.to_owned(),
            name: "generate".to_owned(),
        }
    }

    /// An endpoint serving `model` with `aliases`, of `role`, with 100 blocks of 16 tokens,
    /// 8 slots, and `used` blocks reported live.
    fn endpoint(
        model: &str,
        aliases: &[&str],
        role: WorkerRole,
        used: Option<u64>,
    ) -> ServingEndpoint {
        ServingEndpoint {
            namespace: "ns".to_owned(),
            roles: vec![role],
            registrations: vec![CanonicalModelRegistration::new(
                id(model),
                aliases
                    .iter()
                    .map(|alias| ModelAlias::new(*alias).unwrap())
                    .collect(),
            )],
            kv_block_size: Some(16),
            max_concurrency: Some(8),
            load: EndpointLoad {
                kv: KvTotals {
                    kv_used_blocks: used,
                    total_kv_blocks: Some(100),
                    observed_ranks: usize::from(used.is_some()),
                    capacity_ranks: 1,
                    expected_ranks: 1,
                },
                kv_live: true,
                ..EndpointLoad::default()
            },
        }
    }

    fn entry(
        model: &str,
        state: TopologyReadinessState,
        members: &[(&str, WorkerRole)],
    ) -> TopologyEntry {
        TopologyEntry {
            namespace: "ns".to_owned(),
            model: id(model),
            state,
            present_roles: Vec::new(),
            missing_roles: Vec::new(),
            members: members
                .iter()
                .map(|(component, role)| TopologyMember {
                    endpoint: endpoint_id(component),
                    roles: vec![*role],
                    pool_id: None,
                })
                .collect(),
            duplicate_role_endpoints: Vec::new(),
            legacy_fallback_active: false,
            adapters: Vec::new(),
        }
    }

    fn state(entries: Vec<TopologyEntry>, endpoints: Vec<(&str, ServingEndpoint)>) -> ServingState {
        ServingState {
            topology: Arc::new(TopologySnapshot {
                revision: 1,
                entries,
            }),
            endpoints: endpoints
                .into_iter()
                .map(|(component, endpoint)| (endpoint_id(component).to_string(), endpoint))
                .collect(),
            failure: None,
        }
    }

    fn names(declared: &[&str]) -> Vec<String> {
        declared.iter().map(|name| (*name).to_owned()).collect()
    }

    // D-PRL-09 (SRD PRL-01, PRL-03): ready is active, unavailable inactive, unknown absent; a
    // declared model missing from discovery is inactive; an alias resolves to its model.
    #[test]
    fn readiness_maps_to_status() {
        for (topology, expected) in [
            (TopologyReadinessState::Ready, Some(ModelReadiness::Ready)),
            (
                TopologyReadinessState::Unavailable,
                Some(ModelReadiness::NotReady),
            ),
            (TopologyReadinessState::Unknown, None),
        ] {
            let state = state(
                vec![entry(
                    "model-a",
                    topology,
                    &[("worker", WorkerRole::Aggregated)],
                )],
                vec![(
                    "worker",
                    endpoint("model-a", &["alias-a"], WorkerRole::Aggregated, Some(10)),
                )],
            );
            let snapshot = pool_snapshot(&names(&["model-a", "alias-a", "model-x"]), &state, NOW);
            for name in ["model-a", "alias-a"] {
                let model = &snapshot.models[name];
                assert_eq!(model.readiness, expected, "{name} at {topology:?}");
                assert_eq!(
                    model.readiness_observed_at_unix_ms,
                    expected.map(|_| NOW),
                    "{name}"
                );
            }
            assert_eq!(
                snapshot.models["model-x"].readiness,
                Some(ModelReadiness::NotReady),
                "a declared model missing from discovery is inactive"
            );
            assert_eq!(snapshot.models["model-x"].engine, None);
        }
    }

    // D-PRL-09 (SRD PRL-01): LoRA adapters are evaluated per adapter, under a ready base.
    #[test]
    fn adapters_are_ready_only_under_a_ready_base() {
        let mut adapter_endpoint = endpoint("base", &[], WorkerRole::Aggregated, Some(1));
        adapter_endpoint
            .registrations
            .push(CanonicalModelRegistration::with_target(
                id("base-lora"),
                ModelTarget::Lora {
                    base_model: id("base"),
                    adapter: id("runtime-lora-7"),
                },
                vec![ModelAlias::new("lora-alias").unwrap()],
            ));
        let cases = [
            (
                TopologyReadinessState::Ready,
                TopologyReadinessState::Ready,
                Some(ModelReadiness::Ready),
            ),
            (
                TopologyReadinessState::Unavailable,
                TopologyReadinessState::Ready,
                Some(ModelReadiness::NotReady),
            ),
            (
                TopologyReadinessState::Ready,
                TopologyReadinessState::Unavailable,
                Some(ModelReadiness::NotReady),
            ),
            (
                TopologyReadinessState::Ready,
                TopologyReadinessState::Unknown,
                None,
            ),
            (
                TopologyReadinessState::Unknown,
                TopologyReadinessState::Ready,
                None,
            ),
        ];
        for (base, adapter, expected) in cases {
            let mut topology = entry("base", base, &[("worker", WorkerRole::Aggregated)]);
            topology.adapters = vec![AdapterReadiness {
                model: id("base-lora"),
                state: adapter,
                missing_roles: Vec::new(),
            }];
            let state = state(vec![topology], vec![("worker", adapter_endpoint.clone())]);
            let snapshot = pool_snapshot(&names(&["base-lora", "lora-alias"]), &state, NOW);
            for name in ["base-lora", "lora-alias"] {
                assert_eq!(
                    snapshot.models[name].readiness, expected,
                    "{name}: {base:?}/{adapter:?}"
                );
            }
            // The adapter's engine values are its base's endpoints'.
            assert_eq!(
                snapshot.models["base-lora"]
                    .engine
                    .as_ref()
                    .unwrap()
                    .kv_cache_capacity_tokens,
                Some(1_600)
            );
        }
    }

    // D-PRL-09 (SRD PRL-03, PRL-07): engine values summed over the model's endpoints, in tokens;
    // a field one endpoint lacks is absent, never a partial sum.
    #[test]
    fn engine_state_is_complete_or_absent() {
        let state_with = |second_used: Option<u64>| {
            state(
                vec![entry(
                    "model-a",
                    TopologyReadinessState::Ready,
                    &[
                        ("w1", WorkerRole::Aggregated),
                        ("w2", WorkerRole::Aggregated),
                    ],
                )],
                vec![
                    (
                        "w1",
                        endpoint("model-a", &[], WorkerRole::Aggregated, Some(10)),
                    ),
                    (
                        "w2",
                        endpoint("model-a", &[], WorkerRole::Aggregated, second_used),
                    ),
                ],
            )
        };
        let snapshot = pool_snapshot(&names(&["model-a"]), &state_with(Some(30)), NOW);
        let model = &snapshot.models["model-a"];
        assert!(model.roles.is_empty());
        assert_eq!(
            model.engine,
            Some(EngineState {
                kv_cache_capacity_tokens: Some(3_200),
                kv_cache_used_tokens: Some(640),
                max_engine_concurrency: Some(16),
                observed_at_unix_ms: Some(NOW),
            })
        );
        // One endpoint without a usage report: the usage is absent, the rest stays.
        let snapshot = pool_snapshot(&names(&["model-a"]), &state_with(None), NOW);
        let engine = snapshot.models["model-a"].engine.clone().unwrap();
        assert_eq!(engine.kv_cache_used_tokens, None);
        assert_eq!(engine.kv_cache_capacity_tokens, Some(3_200));
    }

    // D-PRL-09 (SRD PRL-07): KV in use is the workers' report only: the routers' scheduler view
    // never fills it, and a failed subscription makes it absent.
    #[test]
    fn kv_in_use_comes_only_from_the_workers() {
        let mut quiet = endpoint("model-a", &[], WorkerRole::Aggregated, None);
        quiet.load.active_decode_blocks = Some(5);
        quiet.load.scheduler_observed_at_unix_ms = Some(NOW - 700);
        let mut down = endpoint("model-a", &[], WorkerRole::Aggregated, Some(7));
        down.load.kv_live = false;
        for endpoint in [quiet, down] {
            let state = state(
                vec![entry(
                    "model-a",
                    TopologyReadinessState::Ready,
                    &[("w1", WorkerRole::Aggregated)],
                )],
                vec![("w1", endpoint)],
            );
            let engine = pool_snapshot(&names(&["model-a"]), &state, NOW).models["model-a"]
                .engine
                .clone()
                .unwrap();
            assert_eq!(engine.kv_cache_used_tokens, None);
            assert_eq!(engine.kv_cache_capacity_tokens, Some(1_600));
            assert_eq!(engine.observed_at_unix_ms, Some(NOW));
        }
    }

    // D-PRL-09 (SRD PRL-07): engine values come only from KV-holding workers: an encode worker of
    // a multimodal graph is never summed in (it declares no KV and no slots).
    #[test]
    fn encode_workers_hold_no_engine_values() {
        let mut encode = endpoint("model-a", &[], WorkerRole::Encode, None);
        encode.load.kv.total_kv_blocks = None;
        encode.max_concurrency = None;
        let state = state(
            vec![entry(
                "model-a",
                TopologyReadinessState::Ready,
                &[
                    ("encode", WorkerRole::Encode),
                    ("agg", WorkerRole::Aggregated),
                ],
            )],
            vec![
                ("encode", encode),
                (
                    "agg",
                    endpoint("model-a", &[], WorkerRole::Aggregated, Some(10)),
                ),
            ],
        );
        let engine = pool_snapshot(&names(&["model-a"]), &state, NOW).models["model-a"]
            .engine
            .clone()
            .unwrap();
        assert_eq!(engine.kv_cache_capacity_tokens, Some(1_600));
        assert_eq!(engine.kv_cache_used_tokens, Some(160));
        assert_eq!(engine.max_engine_concurrency, Some(8));
    }

    // D-PRL-09 (SRD PRL-07): a disaggregated graph reports its state per role; there is no single
    // engine.
    #[test]
    fn disaggregated_graphs_report_per_role() {
        let mut decode = endpoint("model-a", &[], WorkerRole::Decode, Some(20));
        decode.max_concurrency = Some(64);
        let state = state(
            vec![entry(
                "model-a",
                TopologyReadinessState::Ready,
                &[
                    ("prefill", WorkerRole::Prefill),
                    ("decode", WorkerRole::Decode),
                ],
            )],
            vec![
                (
                    "prefill",
                    endpoint("model-a", &[], WorkerRole::Prefill, Some(5)),
                ),
                ("decode", decode),
            ],
        );
        let model = pool_snapshot(&names(&["model-a"]), &state, NOW)
            .models
            .remove("model-a")
            .unwrap();
        assert_eq!(model.engine, None);
        assert_eq!(model.readiness, Some(ModelReadiness::Ready));
        let roles: Vec<&str> = model.roles.keys().map(String::as_str).collect();
        assert_eq!(roles, [ROLE_DECODE, ROLE_PREFILL]);
        let decode = model.roles[ROLE_DECODE].clone().unwrap();
        assert_eq!(decode.max_engine_concurrency, Some(64));
        assert_eq!(decode.kv_cache_used_tokens, Some(320));
        let prefill = model.roles[ROLE_PREFILL].clone().unwrap();
        assert_eq!(prefill.kv_cache_used_tokens, Some(80));
    }

    // D-PRL-09 (SRD PRL-01): a model served in two of the graph's namespaces is ready when one is.
    #[test]
    fn any_ready_namespace_makes_the_model_ready() {
        assert_eq!(any_ready([Tri::NotReady, Tri::Ready]), Tri::Ready);
        assert_eq!(any_ready([Tri::NotReady, Tri::Unknown]), Tri::Unknown);
        assert_eq!(any_ready([Tri::NotReady]), Tri::NotReady);
        assert_eq!(any_ready([]), Tri::NotReady);
    }

    // D-PRL-09 (SRD PRL-03): the source re-samples on a change of the declaration.
    #[tokio::test]
    async fn the_source_follows_the_declaration() {
        let serving = watch::Sender::new(Arc::new(state(
            vec![entry(
                "model-a",
                TopologyReadinessState::Ready,
                &[("w1", WorkerRole::Aggregated)],
            )],
            vec![(
                "w1",
                endpoint("model-a", &[], WorkerRole::Aggregated, Some(1)),
            )],
        )));
        let declared = watch::Sender::new(names(&["model-a"]));
        let source = DynamoPoolState::start(
            serving.subscribe(),
            declared.subscribe(),
            Duration::from_millis(50),
        );
        let mut snapshots = source.subscribe();
        tokio::time::timeout(
            Duration::from_secs(5),
            snapshots.wait_for(|snapshot| snapshot.models.contains_key("model-a")),
        )
        .await
        .unwrap()
        .unwrap();
        declared.send_replace(names(&["model-b"]));
        let snapshot = tokio::time::timeout(
            Duration::from_secs(5),
            snapshots.wait_for(|snapshot| snapshot.models.contains_key("model-b")),
        )
        .await
        .unwrap()
        .unwrap()
        .clone();
        assert_eq!(
            snapshot.models["model-b"].readiness,
            Some(ModelReadiness::NotReady)
        );
        assert!(!snapshot.models.contains_key("model-a"));
    }

    // D-PRL-09 (SRD PRL-03, PRL-07): facts whose watch ended are not re-stamped: the source stops
    // sampling and the last snapshot keeps its times.
    #[tokio::test]
    async fn a_failed_serving_state_is_not_refreshed() {
        let live = state(
            vec![entry(
                "model-a",
                TopologyReadinessState::Ready,
                &[("w1", WorkerRole::Aggregated)],
            )],
            vec![(
                "w1",
                endpoint("model-a", &[], WorkerRole::Aggregated, Some(1)),
            )],
        );
        let serving = watch::Sender::new(Arc::new(live.clone()));
        let declared = watch::Sender::new(names(&["model-a"]));
        let source = DynamoPoolState::start(
            serving.subscribe(),
            declared.subscribe(),
            Duration::from_millis(20),
        );
        let mut snapshots = source.subscribe();
        tokio::time::timeout(
            Duration::from_secs(5),
            snapshots.wait_for(|snapshot| snapshot.models.contains_key("model-a")),
        )
        .await
        .unwrap()
        .unwrap();
        serving.send_replace(Arc::new(ServingState {
            failure: Some("the model-card watch ended unexpectedly".to_owned()),
            ..live
        }));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let frozen = source.get();
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            source.get(),
            frozen,
            "a failed source must not re-stamp its values"
        );
    }
}
