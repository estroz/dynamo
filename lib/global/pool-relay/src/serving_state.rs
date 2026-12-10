// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Pool Relay's serving facts as a library, without its host: readiness from model cards
//! and instance watches, and engine load from the `kv_metrics` and `scheduler_load` collectors,
//! per serving endpoint of a set of Dynamo namespaces (L2 SDD 3.6, D-PRL-09; SRD PRL-01,
//! PRL-03, PRL-07).
//!
//! The separate L2 pool relay (`lib/global/l2-relay`, the `dynamo-l2-relay` binary) gathers a
//! Dynamo pool's state once per pool and publishes it to every Stargate replica. The SDD
//! (D-PRL-09, decided 2026-12-09) reuses this crate's state sources "as libraries, not as main's
//! relay process": a pool here exists only while a worker advertises an active KV event source,
//! and KV event ingest cannot be turned off, so a graph without KV events would never appear.
//! [`ServingStateWatch`] therefore runs only the parts that do not depend on KV events:
//!
//! - the model-card watch of the configured namespaces (`DcMembershipWatch`, the same projection
//!   of cards into endpoint membership, roles, registrations, aliases and adapters);
//! - the serving topology (`TopologyPublisher`): readiness per `(namespace, model)` with the
//!   frontend's algorithm (`dynamo_model_card::readiness::evaluate_readiness`), `Unknown` until
//!   every participating endpoint's instance watch delivered an authoritative listing, and per
//!   LoRA adapter;
//! - one instance watch per endpoint (the host's `instance_availability_watch`);
//! - per endpoint, the worker-authoritative KV usage from `kv_metrics` (`PoolLoadState`, complete
//!   or absent over the ranks the runtime configurations declare) and the routers' scheduler
//!   views from `scheduler_load` (`SchedulerLoadState`, complete only when every registered
//!   router has a fresh view of every declared rank, `Rosters`).
//!
//! It does not start the `PoolRelay` host, a CKF actor, KV event ingest, the publication hub or
//! the gRPC listener. Starting a watch opens discovery watches and event-plane subscriptions on
//! the given component's runtime; dropping it (or [`ServingStateWatch::shutdown`]) stops them.
//!
//! Failures (D-PRL-09: values are current only while their watch lives):
//!
//! - An endpoint's instance watch that fails is opened again with backoff (100 ms to 5 s);
//!   meanwhile its availability is unknown, so the readiness of every model it serves is
//!   `Unknown` (absent at the relay).
//! - A `kv_metrics` or `scheduler_load` subscription that fails is opened again with backoff; a
//!   failed `kv_metrics` subscription clears the endpoint's usage, so it is absent meanwhile.
//! - The end of the model-card watch itself is terminal, as in main's host ("membership watch
//!   closed unexpectedly"): the card watch retries its own discovery failures, so its end means
//!   its task stopped. The state then carries [`ServingState::failure`], no more updates follow,
//!   and [`ServingStateWatch::failed`] completes; a consumer must stop treating the facts as
//!   current (the L2 relay exits, and Kubernetes restarts it).
//!
//! Design note (D-PRL-09): `kv_metrics` is change-driven (each worker publishes a rank's usage
//! when it changes), so a rank's last report stays its usage while the subscription lives, as
//! the host keeps it; a failed subscription clears every observation. A worker idle since before
//! the watch started has not reported yet, so the usage stays absent until it changes.
//!
//! Design note (D-PRL-09): the routers' scheduler views (`scheduler_load`, main's "router load")
//! are gathered per endpoint ([`EndpointLoad::active_decode_blocks`],
//! [`EndpointLoad::active_prefill_tokens`]) for a future field of their own; they are not KV in
//! use (they count active requests' blocks, not the cache), so a consumer must not fold them
//! into it.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_runtime::component::Component;
use dynamo_runtime::discovery::EventChannelQuery;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::{Codec, EventSubscriber};
use dynamo_runtime::utils::retry::{Backoff, FailureStreak};
use dynamo_slot_tracker::host::SchedulerLoad;
use dynamo_state_sync::load::SCHEDULER_LOAD_SUBJECT;
use dynamo_state_sync::load::metrics_subscriber::KvMetricsSubscriber;
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::discovery::{DcMembershipView, EndpointMembership};
use crate::host::{PoolRelaySources, instance_availability_watch};
use crate::identity::{
    CanonicalModelRegistration, PoolCatalogSnapshot, PoolRelayIdentity, WorkerRole,
};
pub use crate::load::KvTotals;
use crate::load::{
    Coverage, PoolDeployment, PoolLoadState, SCHEDULER_FRESHNESS, SchedulerLoadState,
};
use crate::membership_watch::DcMembershipWatch;
use crate::namespace_source::discovery::PoolRelayDiscoveryConfig;
use crate::serving_load::roster::Rosters;
use crate::topology::{TopologyPublisher, TopologySnapshot};

/// How often the load values are sampled into a new [`ServingState`] (the topology publishes
/// at once).
pub const LOAD_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

const RETRY_INITIAL: Duration = Duration::from_millis(100);
const RETRY_MAX: Duration = Duration::from_secs(5);

/// What to watch: the Dynamo namespaces of one graph's components.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServingStateConfig {
    /// The Dynamo namespaces to watch (exact names, at least one).
    pub namespaces: Vec<String>,
}

/// The worker-reported KV usage and the routers' scheduler view of one serving endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EndpointLoad {
    /// KV usage and capacity in blocks over the ranks the endpoint's runtime configurations
    /// declare, each complete or absent.
    pub kv: KvTotals,
    /// Whether the endpoint's `kv_metrics` subscription is up: the last report of each rank is
    /// its current usage (reports are change-driven).
    pub kv_live: bool,
    /// The routers' KV blocks of decoding requests, summed over the declared ranks; `None`
    /// unless every registered router has a fresh view of every declared rank.
    pub active_decode_blocks: Option<u64>,
    /// The routers' prefill tokens in flight, complete or absent like
    /// [`Self::active_decode_blocks`].
    pub active_prefill_tokens: Option<u64>,
    /// The oldest publish time among the scheduler views counted, Unix milliseconds; `None`
    /// without a complete view.
    pub scheduler_observed_at_unix_ms: Option<u64>,
}

/// One serving endpoint of the watched namespaces, as its model cards and load describe it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServingEndpoint {
    /// Its Dynamo namespace.
    pub namespace: String,
    /// The worker roles its cards declare (aggregated, prefill, decode, encode, legacy).
    pub roles: Vec<WorkerRole>,
    /// The models it serves: base models and LoRA adapters, with their aliases.
    pub registrations: Vec<CanonicalModelRegistration>,
    /// Tokens per KV block, when the endpoint's cards resolve one indexer domain.
    pub kv_block_size: Option<u32>,
    /// Sum over its workers of `max_num_seqs` times their data-parallel size; `None` while a
    /// worker declares no `max_num_seqs`.
    pub max_concurrency: Option<u64>,
    /// Its load.
    pub load: EndpointLoad,
}

/// The serving facts of the watched namespaces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServingState {
    /// Readiness per `(namespace, model)`, with adapters (`TopologyEntry`).
    pub topology: Arc<TopologySnapshot>,
    /// Every serving endpoint, by its endpoint ID (`namespace/component/endpoint`).
    pub endpoints: BTreeMap<String, ServingEndpoint>,
    /// `Some` once the model-card watch ended unexpectedly (terminal): the facts above are the
    /// last known and no longer current, and no update follows. `None` while they are live.
    pub failure: Option<String>,
}

/// The mutable load of one endpoint, written by its collectors.
#[derive(Default)]
struct LoadState {
    load: PoolLoadState,
    scheduler: SchedulerLoadState,
    kv_live: bool,
}

/// The tasks of one endpoint; dropping it cancels them.
struct EndpointTasks {
    load: Arc<Mutex<LoadState>>,
    _cancel: DropGuard,
    _task: JoinHandle<()>,
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): the Dynamo pool's serving facts, gathered once.
/// Watches the serving facts of a set of Dynamo namespaces; see the module docs.
pub struct ServingStateWatch {
    receiver: watch::Receiver<Arc<ServingState>>,
    cancel: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl ServingStateWatch {
    /// Starts watching `config`'s namespaces with `component`'s runtime (its discovery and event
    /// plane). Fails when the namespaces are missing or invalid, or the card watch cannot start.
    pub async fn start(component: Component, config: ServingStateConfig) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !config.namespaces.is_empty(),
            "the serving state needs at least one Dynamo namespace"
        );
        let sources = PoolRelayDiscoveryConfig {
            namespaces: config.namespaces,
            endpoint_prefixes: Vec::new(),
            watch_all: false,
        };
        sources.validate()?;
        let cancel = component.drt().child_token();
        let membership = DcMembershipWatch::start_sources(
            component.drt().discovery(),
            PoolRelaySources::Discovery(sources),
            cancel.clone(),
        )
        .await?;
        let membership_rx = membership.subscribe();
        let topology = Arc::new(TopologyPublisher::new(
            membership_rx.borrow().clone(),
            &PoolCatalogSnapshot::new(PoolRelayIdentity::new(0, 0), 0, Vec::new()),
        ));
        let (sender, receiver) = watch::channel(Arc::new(ServingState::default()));
        let task = tokio::spawn(supervise(
            component,
            membership,
            membership_rx,
            topology,
            sender,
            cancel.clone(),
        ));
        Ok(Self {
            receiver,
            cancel,
            task: Some(task),
        })
    }

    /// The serving facts, and their changes.
    pub fn subscribe(&self) -> watch::Receiver<Arc<ServingState>> {
        self.receiver.clone()
    }

    /// The serving facts now.
    pub fn snapshot(&self) -> Arc<ServingState> {
        self.receiver.borrow().clone()
    }

    // D-PRL-09 (SRD PRL-01, PRL-03): facts are current only while their watch lives.
    /// Completes, with the reason, once the facts stopped being current: the model-card watch
    /// ended unexpectedly ([`ServingState::failure`]), or the watch's own task ended. Never
    /// completes while the watch runs.
    pub async fn failed(&self) -> String {
        let mut receiver = self.receiver.clone();
        match receiver.wait_for(|state| state.failure.is_some()).await {
            Ok(state) => state.failure.clone().unwrap_or_default(),
            Err(_) => "the serving-state task ended".to_owned(),
        }
    }

    /// Stops every watch and subscription.
    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for ServingStateWatch {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

async fn supervise(
    component: Component,
    membership: DcMembershipWatch,
    mut membership_rx: watch::Receiver<DcMembershipView>,
    topology: Arc<TopologyPublisher>,
    sender: watch::Sender<Arc<ServingState>>,
    cancel: CancellationToken,
) {
    let mut tasks: HashMap<EndpointId, EndpointTasks> = HashMap::new();
    let mut rosters = Rosters::<EndpointId>::default();
    let mut topology_rx = topology.watch();
    let mut sample = tokio::time::interval(LOAD_SAMPLE_INTERVAL);
    sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut next_incarnation = 1u64;
    loop {
        let view = membership_rx.borrow_and_update().clone();
        topology.replace_membership(view.clone());
        sync_endpoints(
            &component,
            &view,
            &topology,
            &mut tasks,
            &mut next_incarnation,
            &cancel,
        );
        rosters.sync(
            view.endpoints.keys().cloned().collect(),
            |endpoint| EventChannelQuery::endpoint_topic(endpoint.clone(), SCHEDULER_LOAD_SUBJECT),
            component.drt(),
        );
        publish(&sender, &view, &topology, &tasks, &rosters);
        loop {
            tokio::select! {
                () = cancel.cancelled() => {
                    membership.shutdown().await;
                    return;
                }
                changed = membership_rx.changed() => {
                    if changed.is_err() {
                        // D-PRL-09 (SRD PRL-01): terminal, as main's host treats it.
                        let reason = "the model-card watch ended unexpectedly".to_owned();
                        tracing::error!(%reason, "serving state: the facts are no longer current");
                        sender.send_modify(|state| {
                            let mut failed = ServingState::clone(state);
                            failed.failure = Some(reason);
                            *state = Arc::new(failed);
                        });
                        cancel.cancelled().await;
                        membership.shutdown().await;
                        return;
                    }
                    break;
                }
                changed = topology_rx.changed() => {
                    if changed.is_ok() {
                        publish(&sender, &view, &topology, &tasks, &rosters);
                    }
                }
                Some((endpoint, event)) = rosters.next() => {
                    rosters.apply(endpoint, event, Instant::now());
                }
                _ = sample.tick() => publish(&sender, &view, &topology, &tasks, &rosters),
            }
        }
    }
}

/// Starts the tasks of endpoints that joined, updates the declared ranks of every endpoint, and
/// stops the tasks of endpoints that left.
fn sync_endpoints(
    component: &Component,
    view: &DcMembershipView,
    topology: &Arc<TopologyPublisher>,
    tasks: &mut HashMap<EndpointId, EndpointTasks>,
    next_incarnation: &mut u64,
    cancel: &CancellationToken,
) {
    tasks.retain(|endpoint, _| view.endpoints.contains_key(endpoint));
    for (endpoint, membership) in view.endpoints.iter() {
        let entry = tasks.entry(endpoint.clone()).or_insert_with(|| {
            let incarnation = *next_incarnation;
            *next_incarnation = next_incarnation.saturating_add(1);
            topology.claim_availability(endpoint.clone(), incarnation);
            let load = Arc::new(Mutex::new(LoadState::default()));
            let endpoint_cancel = cancel.child_token();
            let task = tokio::spawn(run_endpoint(
                component.clone(),
                endpoint.clone(),
                incarnation,
                topology.clone(),
                load.clone(),
                endpoint_cancel.clone(),
            ));
            EndpointTasks {
                load,
                _cancel: endpoint_cancel.drop_guard(),
                _task: task,
            }
        });
        let mut load = entry.load.lock();
        if let Err(error) = load.load.replace_capacity(&membership.runtime_configs) {
            tracing::warn!(%endpoint, %error, "serving state: invalid runtime configuration");
        }
    }
}

/// Builds the current [`ServingState`] and sends it when it differs.
fn publish(
    sender: &watch::Sender<Arc<ServingState>>,
    view: &DcMembershipView,
    topology: &TopologyPublisher,
    tasks: &HashMap<EndpointId, EndpointTasks>,
    rosters: &Rosters<EndpointId>,
) {
    let now = Instant::now();
    let routers = rosters.recent(SCHEDULER_FRESHNESS, now);
    let endpoints = view
        .endpoints
        .iter()
        .map(|(endpoint, membership)| {
            let load = tasks
                .get(endpoint)
                .map_or_else(EndpointLoad::default, |tasks| {
                    endpoint_load(&mut tasks.load.lock(), routers.get(endpoint), now)
                });
            (endpoint.to_string(), serving_endpoint(membership, load))
        })
        .collect();
    let state = ServingState {
        topology: topology.snapshot(),
        endpoints,
        failure: None,
    };
    sender.send_if_modified(|current| {
        if **current == state {
            return false;
        }
        *current = Arc::new(state);
        true
    });
}

fn serving_endpoint(membership: &EndpointMembership, load: EndpointLoad) -> ServingEndpoint {
    ServingEndpoint {
        namespace: membership.namespace.clone(),
        roles: membership.roles.clone(),
        registrations: membership.registrations.clone(),
        kv_block_size: membership
            .domain
            .as_ref()
            .map(|domain| domain.query_semantics.kv_block_size()),
        max_concurrency: PoolDeployment::from_runtime_configs(&membership.runtime_configs)
            .max_concurrency,
        load,
    }
}

fn endpoint_load(
    state: &mut LoadState,
    routers: Option<&std::collections::HashSet<u64>>,
    now: Instant,
) -> EndpointLoad {
    state.scheduler.prune(now);
    let scheduler = state.scheduler.snapshot(&state.load, routers, now);
    let (active_decode_blocks, active_prefill_tokens, observed) = match scheduler.coverage {
        Coverage::Complete(gauges) => (
            Some(gauges.active_decode_blocks),
            Some(gauges.active_prefill_tokens),
            Some(scheduler.source_observed_ms),
        ),
        Coverage::Partial | Coverage::Missing => (None, None, None),
    };
    EndpointLoad {
        kv: state.load.totals(),
        kv_live: state.kv_live,
        active_decode_blocks,
        active_prefill_tokens,
        scheduler_observed_at_unix_ms: observed,
    }
}

/// The availability watch and the two load collectors of one endpoint, until `cancel`.
async fn run_endpoint(
    component: Component,
    endpoint: EndpointId,
    incarnation: u64,
    topology: Arc<TopologyPublisher>,
    load: Arc<Mutex<LoadState>>,
    cancel: CancellationToken,
) {
    tokio::join!(
        run_availability(&component, &endpoint, incarnation, &topology, &cancel),
        run_kv_metrics(&component, &endpoint, &load, &cancel),
        run_scheduler_load(&component, &endpoint, &load, &cancel),
    );
}

// D-PRL-09 (SRD PRL-01, PRL-03): unknown until the instance watch lists, then authoritative.
async fn run_availability(
    component: &Component,
    endpoint: &EndpointId,
    incarnation: u64,
    topology: &TopologyPublisher,
    cancel: &CancellationToken,
) {
    let mut retry = Backoff::new(RETRY_INITIAL, RETRY_MAX);
    loop {
        match instance_availability_watch(component, endpoint, cancel).await {
            Ok(mut watch) => {
                retry.reset();
                loop {
                    topology.replace_availability(
                        endpoint.clone(),
                        incarnation,
                        watch.availability(),
                    );
                    tokio::select! {
                        () = cancel.cancelled() => return,
                        changed = watch.changed() => if changed.is_err() { break },
                    }
                }
            }
            Err(error) => {
                tracing::debug!(%endpoint, %error, "serving state: instance watch failed");
            }
        }
        topology.replace_availability(endpoint.clone(), incarnation, None);
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(retry.next_delay()) => {}
        }
    }
}

// D-PRL-09 (SRD PRL-07): the workers' KV usage, as the host's load collector reads it.
async fn run_kv_metrics(
    component: &Component,
    endpoint: &EndpointId,
    load: &Mutex<LoadState>,
    cancel: &CancellationToken,
) {
    let mut retry = Backoff::new(RETRY_INITIAL, RETRY_MAX);
    let mut failures = FailureStreak::default();
    loop {
        let subscriber = tokio::select! {
            () = cancel.cancelled() => return,
            subscriber = KvMetricsSubscriber::for_endpoint_id(component, endpoint) => subscriber,
        };
        let error = match subscriber {
            Ok(mut subscriber) => {
                load.lock().kv_live = true;
                loop {
                    let event = tokio::select! {
                        () = cancel.cancelled() => return,
                        event = subscriber.next() => event,
                    };
                    match event {
                        Some(Ok(report)) => {
                            retry.reset();
                            failures.recover();
                            load.lock().load.observe(report);
                        }
                        Some(Err(error)) => break error,
                        None => break anyhow::anyhow!("stream closed"),
                    }
                }
            }
            Err(error) => error,
        };
        {
            let mut state = load.lock();
            state.kv_live = false;
            state.load.clear_observations();
        }
        let delay = retry.next_delay();
        if failures.fail() {
            tracing::warn!(%endpoint, %error, retry_ms = delay.as_millis(), "serving state: kv_metrics stream failed; resubscribing");
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(delay) => {}
        }
    }
}

// D-PRL-09 (SRD PRL-07): the routers' scheduler views, as the host's collector reads them.
async fn run_scheduler_load(
    component: &Component,
    endpoint: &EndpointId,
    load: &Mutex<LoadState>,
    cancel: &CancellationToken,
) {
    let mut retry = Backoff::new(RETRY_INITIAL, RETRY_MAX);
    let mut failures = FailureStreak::default();
    loop {
        let subscriber = tokio::select! {
            () = cancel.cancelled() => return,
            subscriber = EventSubscriber::for_endpoint_id(component.drt(), endpoint, SCHEDULER_LOAD_SUBJECT) => subscriber,
        };
        let error = match subscriber {
            Ok(mut subscriber) => loop {
                let envelope = tokio::select! {
                    () = cancel.cancelled() => return,
                    envelope = subscriber.next() => envelope,
                };
                let envelope = match envelope {
                    Some(Ok(envelope)) => envelope,
                    Some(Err(error)) => break error,
                    None => break anyhow::anyhow!("stream closed"),
                };
                retry.reset();
                failures.recover();
                match Codec::default().decode_payload::<Vec<SchedulerLoad>>(&envelope.payload) {
                    Ok(loads) => load
                        .lock()
                        .scheduler
                        .observe(&envelope, loads, Instant::now()),
                    Err(error) => {
                        tracing::debug!(%endpoint, %error, "serving state: undecodable scheduler-load report");
                    }
                }
            },
            Err(error) => error,
        };
        let delay = retry.next_delay();
        if failures.fail() {
            tracing::warn!(%endpoint, %error, retry_ms = delay.as_millis(), "serving state: scheduler_load stream failed; resubscribing");
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(delay) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_router_protocol::worker_type::WorkerType;
    use dynamo_runtime::component::TransportType;
    use dynamo_runtime::discovery::DiscoverySpec;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    use super::*;
    use crate::topology::TopologyReadinessState;

    async fn component(name: &str) -> Component {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        drt.namespace(format!("l2-relay-{name}"))
            .unwrap()
            .component("relay")
            .unwrap()
    }

    async fn wait_for(
        watch: &ServingStateWatch,
        what: &str,
        check: impl Fn(&ServingState) -> bool,
    ) -> Arc<ServingState> {
        let mut receiver = watch.subscribe();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let state = receiver.borrow_and_update().clone();
                if check(&state) {
                    return state;
                }
                receiver.changed().await.unwrap();
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}: {:?}", watch.snapshot()))
    }

    // D-PRL-09 (SRD PRL-01, PRL-03): a worker's card makes the model known: unknown until the
    // instance watch lists a live instance, ready with one, unavailable once it is gone; the
    // card's runtime configuration gives the endpoint's KV capacity and concurrency. Only the
    // configured namespace is watched.
    #[tokio::test]
    async fn cards_and_instances_make_a_model_ready() {
        let component = component("ready").await;
        let discovery = component.drt().discovery();
        let mut card = ModelDeploymentCard::with_name_only("model-a");
        card.source_path = Some("test/model-a".into());
        card.kv_cache_block_size = 16;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config = ModelRuntimeConfig {
            total_kv_blocks: Some(100),
            max_num_seqs: Some(8),
            data_parallel_size: 1,
            ..ModelRuntimeConfig::default()
        };
        for namespace in ["graph-ns", "other-ns"] {
            discovery
                .register(DiscoverySpec::Model {
                    namespace: namespace.into(),
                    component: "worker".into(),
                    endpoint: "generate".into(),
                    card_json: serde_json::to_value(&card).unwrap(),
                    model_suffix: None,
                })
                .await
                .unwrap();
        }
        let watch = ServingStateWatch::start(
            component.clone(),
            ServingStateConfig {
                namespaces: vec!["graph-ns".into()],
            },
        )
        .await
        .unwrap();
        let state = wait_for(&watch, "the model, unknown", |state| {
            state.topology.entries.iter().any(|entry| {
                entry.model.as_str() == "model-a" && entry.state == TopologyReadinessState::Unknown
            })
        })
        .await;
        assert_eq!(state.topology.entries.len(), 1, "one namespace watched");
        assert_eq!(state.endpoints.len(), 1, "{state:?}");
        let endpoint = state.endpoints.values().next().unwrap();
        assert_eq!(endpoint.namespace, "graph-ns");
        assert_eq!(endpoint.roles, [WorkerRole::Aggregated]);
        assert_eq!(endpoint.kv_block_size, Some(16));
        assert_eq!(endpoint.max_concurrency, Some(8));
        assert_eq!(endpoint.load.kv.total_kv_blocks, Some(100));
        assert_eq!(endpoint.load.kv.kv_used_blocks, None);

        let instance = discovery
            .register(DiscoverySpec::Endpoint {
                namespace: "graph-ns".into(),
                component: "worker".into(),
                endpoint: "generate".into(),
                transport: TransportType::Tcp("127.0.0.1:0".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
        wait_for(&watch, "the model, ready", |state| {
            state
                .topology
                .entries
                .iter()
                .any(|entry| entry.state == TopologyReadinessState::Ready)
        })
        .await;
        discovery.unregister(instance).await.unwrap();
        wait_for(&watch, "the model, unavailable", |state| {
            state
                .topology
                .entries
                .iter()
                .any(|entry| entry.state == TopologyReadinessState::Unavailable)
        })
        .await;
        watch.shutdown().await;
    }

    // D-PRL-09 (SRD PRL-01): a watch needs explicit namespaces.
    #[tokio::test]
    async fn namespaces_are_required() {
        let component = component("none").await;
        assert!(
            ServingStateWatch::start(component, ServingStateConfig::default())
                .await
                .is_err()
        );
    }
}
