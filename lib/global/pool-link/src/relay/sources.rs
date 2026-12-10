// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a relay binary supplies from its platform: the proxy roster and the pool-wide state
//! (SDD 3.6, D-PRL-09; SDD 3.5, D-PXY-15; SRD PRL-01, PRL-03, PRL-07, PXY-07).
//!
//! pool-link depends on neither the Dynamo runtime nor a Kubernetes client (D-DEP-01, decided
//! 2026-12-09), so both inputs are traits: the Dynamo relay (in dynamo) and the Pylon relay (in
//! nvcf) implement them from their platforms, and the in-memory implementations here
//! ([`InMemoryRoster`], [`InMemoryPoolState`]) serve tests, and binaries that compute the values
//! in their own tasks and push them.
//!
//! - [`ProxyRoster`]: the proxy replicas the relay expects, from the proxy Service's
//!   EndpointSlices: each ready or serving endpoint's pod UID (the replica ID the proxy sends in
//!   its tunnel handshake) and the pod IP with the feed port.
//! - [`PoolStateSource`]: per declared model, the pool-level readiness and the engine state (KV
//!   capacity and use, max concurrency), for disaggregated pools per role. The Dynamo relay reads
//!   it from dynamo's readiness evaluator over discovery cards and instance watches and from the
//!   `kv_metrics` and `scheduler_load` collectors; the Pylon relay from its engine `/health` and
//!   `/v1/models` checks.

use std::collections::BTreeMap;

use tokio::sync::watch;

use crate::feed::ProxyEndpoint;

// D-PXY-15 (SRD PXY-07, PRL-07): the expected roster, from the platform.
/// The proxy replicas the relay expects (the proxy Service's endpoints), as a watch: `None` until
/// the platform has listed them once, then the current list. A proxy replica in the list
/// without a fresh feed makes the pool totals absent (D-PRL-09); one that leaves the list is
/// dropped from the relay's report.
///
/// The Dynamo and Pylon relay binaries implement it with an EndpointSlice watch of the proxy
/// Service (label `kubernetes.io/service-name`), one [`ProxyEndpoint`] per endpoint whose
/// `conditions.serving` is not false: `targetRef.uid` as the replica ID, the endpoint address
/// and the feed port as the dial address, the Service's DNS name as the server name.
pub trait ProxyRoster: Send + Sync + 'static {
    /// The roster, and its changes.
    fn subscribe(&self) -> watch::Receiver<Option<Vec<ProxyEndpoint>>>;
}

/// A [`ProxyRoster`] the caller sets: unknown until the first [`Self::set`].
#[derive(Debug)]
pub struct InMemoryRoster {
    sender: watch::Sender<Option<Vec<ProxyEndpoint>>>,
}

impl Default for InMemoryRoster {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryRoster {
    /// A roster that is not known yet.
    pub fn new() -> Self {
        Self {
            sender: watch::Sender::new(None),
        }
    }

    /// Replaces the roster.
    pub fn set(&self, endpoints: Vec<ProxyEndpoint>) {
        self.sender.send_replace(Some(endpoints));
    }

    /// The roster now.
    pub fn get(&self) -> Option<Vec<ProxyEndpoint>> {
        self.sender.borrow().clone()
    }
}

impl ProxyRoster for InMemoryRoster {
    fn subscribe(&self) -> watch::Receiver<Option<Vec<ProxyEndpoint>>> {
        self.sender.subscribe()
    }
}

// D-PRL-09 (SRD PRL-01, PRL-03): the readiness mapping of the separate relay.
/// A model's pool-level readiness, as the relay's state source evaluates it. The relay announces
/// `Ready` as `active` and `NotReady` as `inactive`; a model without a readiness (unknown) is
/// reported without a status (absent), never as either (D-PRL-09: unknown is absent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelReadiness {
    /// The pool can serve the model.
    Ready,
    /// The pool cannot serve the model now (for Dynamo: the readiness evaluator says not ready;
    /// also a declared model missing from discovery).
    NotReady,
}

// D-PRL-09 (SRD PRL-03, PRL-07): engine state gathered once per pool.
/// The engine state of a pool (or of one role of a disaggregated pool), complete or absent: the
/// source returns it only when every engine rank the cards declare reported within its freshness
/// window; otherwise `None` in [`ModelSnapshot`]. Each value is `None` when the engines do not
/// report it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineState {
    /// KV cache capacity, tokens, summed over the engine ranks.
    pub kv_cache_capacity_tokens: Option<u64>,
    /// KV cache in use, tokens, summed over the engine ranks.
    pub kv_cache_used_tokens: Option<u64>,
    /// Maximum concurrent requests, summed over the engine ranks.
    pub max_engine_concurrency: Option<u64>,
    /// When the oldest of the summed values was observed, Unix milliseconds; governs the values'
    /// freshness at Stargate. Required: state without it cannot be aged, so the relay treats it
    /// as absent (it enters no total, and a role is reported without stats). Stamp it when the
    /// engine values were sampled, not when the snapshot is built.
    pub observed_at_unix_ms: Option<u64>,
}

/// One declared model's pool-wide state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSnapshot {
    /// Pool-level readiness; `None` when unknown (reported absent).
    pub readiness: Option<ModelReadiness>,
    /// When the readiness was evaluated, Unix milliseconds.
    pub readiness_observed_at_unix_ms: Option<u64>,
    /// The engine state of an aggregated pool; `None` when absent (incomplete or unknown). Not
    /// read when [`Self::roles`] is not empty.
    pub engine: Option<EngineState>,
    /// A disaggregated pool's engine state per role (`crate::names::ROLE_PREFILL`,
    /// `crate::names::ROLE_DECODE`), each `None` when absent. Stargate takes concurrency and KV
    /// capacity from the decode role, and so does the relay's pool total. Empty for aggregated
    /// pools.
    pub roles: BTreeMap<String, Option<EngineState>>,
}

/// The pool-wide state of every declared model the source knows, by model name. A declared model
/// the snapshot does not list is reported without a status and without engine values (absent).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolSnapshot {
    /// Per model name (as declared: a served name or alias; LoRA adapters each under their own
    /// name).
    pub models: BTreeMap<String, ModelSnapshot>,
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): the pool-wide state, from the platform.
/// The pool-wide state the relay gathers once per pool (D-PRL-09), as a watch the relay reads at
/// every publication: readiness per declared model and the engine state, per role for
/// disaggregated pools.
///
/// Rules for implementations (D-PRL-09):
/// - unknown readiness is `None` (absent), not ready is [`ModelReadiness::NotReady`], ready is
///   [`ModelReadiness::Ready`]; LoRA adapters are evaluated per adapter, under a ready base;
/// - each declared model must match a served name or alias; a declared model missing from
///   discovery is [`ModelReadiness::NotReady`];
/// - engine state is complete or absent: `None` unless every engine rank the cards declare
///   reported within its freshness window, never a partial sum;
/// - send a new snapshot only when something changed (the relay publishes on every change).
pub trait PoolStateSource: Send + Sync + 'static {
    /// The pool-wide state, and its changes.
    fn subscribe(&self) -> watch::Receiver<PoolSnapshot>;
}

/// A [`PoolStateSource`] the caller sets: empty (every model unknown) until the first
/// [`Self::set`].
#[derive(Debug)]
pub struct InMemoryPoolState {
    sender: watch::Sender<PoolSnapshot>,
}

impl Default for InMemoryPoolState {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryPoolState {
    /// A source that knows nothing yet.
    pub fn new() -> Self {
        Self {
            sender: watch::Sender::new(PoolSnapshot::default()),
        }
    }

    /// Replaces the snapshot (subscribers see a change only when it differs).
    pub fn set(&self, snapshot: PoolSnapshot) {
        self.sender.send_if_modified(|current| {
            let changed = *current != snapshot;
            *current = snapshot;
            changed
        });
    }

    /// Changes one model's state in place.
    pub fn update_model(&self, model: &str, update: impl FnOnce(&mut ModelSnapshot)) {
        self.sender.send_if_modified(|current| {
            let entry = current.models.entry(model.to_owned()).or_default();
            let before = entry.clone();
            update(entry);
            *entry != before
        });
    }

    /// The snapshot now.
    pub fn get(&self) -> PoolSnapshot {
        self.sender.borrow().clone()
    }
}

impl PoolStateSource for InMemoryPoolState {
    fn subscribe(&self) -> watch::Receiver<PoolSnapshot> {
        self.sender.subscribe()
    }
}
