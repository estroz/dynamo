// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Combining: the proxies' feeds and the pool-wide state into the relay's view of the pool
//! (SDD 3.6, D-PRL-09, D-PRL-04; SDD 3.5, D-PXY-15; SDD 3.3, D-SG-07; SRD PRL-03, PRL-04, PRL-07,
//! SEL-04).
//!
//! The [`Combiner`] is the feed client's [`FeedSink`]: it keeps the roster and, per proxy replica
//! in it, the newest report (the whole accounting, the proxy's incarnation, its sample time and
//! the relay's receipt time). [`Combiner::view`] turns that and a [`PoolSnapshot`] into a
//! [`PoolView`]: per proxy replica its whole state, and per declared model the pool-level status,
//! the pool total and the per-role engine state, as the control stream's `poolState` carries them.
//!
//! # Complete or absent (D-PRL-09)
//!
//! A pool total is never a partial sum. Field by field:
//!
//! - the summed proxy accounting (the `ModelStats` fields Stargate sums across a pool's
//!   backends, `cluster_snapshots.rs` `backend_aggregate`) is set only when the roster is known
//!   and not empty, every proxy replica in it has a report received within [`Combiner`]'s
//!   freshness window and stamped with its sample time, and every one of those reports gives the
//!   field for the model;
//! - the maxima Stargate takes (`max_output_tps`, `max_input_tps`, `stats_observed_at_unix_ms`)
//!   follow the same rule, as the maximum; the label lists are the union;
//! - the engine values (KV capacity, use and free, max concurrency) come from the pool state
//!   source only, already complete or absent there (it alone knows the engine ranks the cards
//!   declare); for a disaggregated pool from its decode role.
//!
//! The total's observation time is the oldest among its sources (the proxies' sample times and
//! the engine state's), so Stargate ages the total out as soon as any part of it would be stale.
//! A source without an observation time cannot be aged, so it never enters a total: a proxy
//! report without its sample time makes the summed fields absent, and engine or role state
//! without `observed_at_unix_ms` is absent (a role is then reported without stats). A total is
//! therefore never sent without a time, and a full refresh never makes stale values look fresh.
//!
//! Bounds (D-SG-17): a combined label list (`stats_capabilities`, `stats_sources`) over the
//! wire's `MAX_STATS_LABELS` is left absent in the total; a roster over `MAX_POOL_PROXIES` is
//! cut to its first entries in sorted order ([`PoolView::roster_truncated`]), the proxy replicas
//! beyond it are left out, and the totals' proxy fields are absent (logged at `warn` when the
//! roster changes); roles beyond `MAX_ROLES_PER_MODEL` are left out, in name order, the decode
//! role kept.
//!
//! Design note (D-PRL-09): a proxy's own `max_engine_concurrency` and KV values ("max concurrency
//! as the proxy sees it") stay in its own entry and are not summed into the total: every proxy of
//! a pool fronts the same engines, so a sum would count them once per proxy.
//!
//! Design note (D-PRL-09): the queue-time estimates by priority are not combined into the total
//! (Stargate weights them by each backend's input rate; it reads them from the per-proxy
//! entries). A one-proxy pool's total carries that proxy's map.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::Instant;

use crate::feed::{FeedSink, FeedState, ProxyReport};
use crate::names::ROLE_DECODE;
use crate::relay::sources::{EngineState, ModelReadiness, PoolSnapshot};
use crate::state::{ModelState, ModelStats, ModelStatus, same_model_values};
use crate::wire::control::{
    MAX_POOL_PROXIES, MAX_ROLES_PER_MODEL, MAX_STATS_LABELS, PoolModelState, RoleState,
};

/// The newest report of one proxy replica.
#[derive(Debug, Clone)]
struct ProxyFeed {
    incarnation: Option<u64>,
    /// The whole accounting, sorted by model.
    models: Vec<ModelState>,
    observed_at_unix_ms: Option<u64>,
    received_at: Instant,
}

#[derive(Debug, Default)]
struct State {
    roster: Option<BTreeSet<String>>,
    proxies: BTreeMap<String, ProxyFeed>,
    feeds: BTreeMap<String, FeedState>,
}

// D-PRL-09 (SRD PRL-04, PRL-07, PRL-10), D-PXY-15 (SRD PXY-07): the relay's memory of its feeds.
/// The relay's combiner: the roster and the newest report of each proxy replica in it.
#[derive(Debug)]
pub(crate) struct Combiner {
    state: Mutex<State>,
    /// Bumped whenever a value changed (the roster, a proxy's whole state or incarnation), not
    /// for a report that only advanced a time.
    changes: watch::Sender<u64>,
    /// A proxy replica's report counts for the total while received within this window.
    freshness: Duration,
    /// Reports received from proxy replicas in the roster.
    reports: AtomicU64,
}

/// A proxy replica's entry in a [`PoolView`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProxyView {
    /// Its incarnation, from its feed.
    pub incarnation: Option<u64>,
    /// When it sampled its newest report, Unix milliseconds.
    pub observed_at_unix_ms: Option<u64>,
    /// Whether that report arrived within the relay's freshness window.
    pub fresh: bool,
    /// Its whole accounting, sorted by model.
    pub models: Vec<ModelState>,
}

// D-PRL-09 (SRD PRL-03, PRL-04): what the relay publishes, before each stream applies its drain.
/// The pool as the relay sees it now.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolView {
    /// The expected proxy replicas, sorted; `None` until the roster is known.
    pub roster: Option<Vec<String>>,
    /// Every proxy replica in the roster that has reported, by replica ID.
    pub proxies: BTreeMap<String, ProxyView>,
    /// Per declared model: status, total, roles.
    pub models: BTreeMap<String, PoolModelState>,
    /// The roster had more than `MAX_POOL_PROXIES` proxy replicas: [`Self::roster`] holds the
    /// first ones in sorted order, the others are left out, and the totals' proxy fields are
    /// absent.
    pub roster_truncated: bool,
}

impl PoolView {
    /// Whether every proxy replica in the roster has a fresh report stamped with its sample
    /// time: the condition for a total's proxy fields (false while the roster is unknown, empty or
    /// truncated).
    pub fn proxies_complete(&self) -> bool {
        !self.roster_truncated
            && self.roster.as_ref().is_some_and(|roster| {
                !roster.is_empty()
                    && roster.iter().all(|id| {
                        self.proxies
                            .get(id)
                            .is_some_and(|proxy| proxy.fresh && proxy.observed_at_unix_ms.is_some())
                    })
            })
    }
}

/// How many expected proxy replicas the relay reads, for metrics and logs (D-DSC-05 coverage of
/// the feed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProxyCoverage {
    /// Proxy replicas in the roster; `None` while it is unknown.
    pub expected: Option<usize>,
    /// Of those, the ones whose feed is connected.
    pub connected: usize,
    /// Of those, the ones with a report within the freshness window.
    pub fresh: usize,
}

impl Combiner {
    pub(crate) fn new(freshness: Duration) -> Self {
        Self {
            state: Mutex::new(State::default()),
            changes: watch::Sender::new(0),
            freshness,
            reports: AtomicU64::new(0),
        }
    }

    /// Reports received from proxy replicas in the roster.
    pub(crate) fn reports(&self) -> u64 {
        self.reports.load(Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // A poisoned lock only means a panic elsewhere; the maps stay consistent.
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn bump(&self) {
        self.changes
            .send_modify(|version| *version = version.wrapping_add(1));
    }

    /// Notifications of value changes.
    pub(crate) fn subscribe(&self) -> watch::Receiver<u64> {
        self.changes.subscribe()
    }

    /// The feed coverage now.
    pub(crate) fn coverage(&self, now: Instant) -> ProxyCoverage {
        let state = self.lock();
        let Some(roster) = &state.roster else {
            return ProxyCoverage::default();
        };
        ProxyCoverage {
            expected: Some(roster.len()),
            connected: roster
                .iter()
                .filter(|id| state.feeds.get(*id) == Some(&FeedState::Connected))
                .count(),
            fresh: roster
                .iter()
                .filter(|id| {
                    state
                        .proxies
                        .get(*id)
                        .is_some_and(|proxy| self.is_fresh(proxy, now))
                })
                .count(),
        }
    }

    fn is_fresh(&self, proxy: &ProxyFeed, now: Instant) -> bool {
        now.saturating_duration_since(proxy.received_at) <= self.freshness
    }

    // D-PRL-09 (SRD PRL-03, PRL-04, PRL-07), D-PRL-04 (SRD PRL-04): the view each control stream
    // publishes from.
    /// The pool now: every reporting proxy replica in the roster, and for each of `models` its
    /// status, its complete-or-absent total and its roles from `snapshot`.
    pub(crate) fn view<'a>(
        &self,
        now: Instant,
        snapshot: &PoolSnapshot,
        models: impl IntoIterator<Item = &'a String>,
    ) -> PoolView {
        let state = self.lock();
        let proxies: BTreeMap<String, ProxyView> = state
            .proxies
            .iter()
            .map(|(id, proxy)| {
                (
                    id.clone(),
                    ProxyView {
                        incarnation: proxy.incarnation,
                        observed_at_unix_ms: proxy.observed_at_unix_ms,
                        fresh: self.is_fresh(proxy, now),
                        models: proxy.models.clone(),
                    },
                )
            })
            .collect();
        // D-SG-17 (SRD SEC-L2-08): the roster a frame can carry.
        let roster_truncated = state
            .roster
            .as_ref()
            .is_some_and(|roster| roster.len() > MAX_POOL_PROXIES);
        let roster: Option<Vec<String>> = state
            .roster
            .as_ref()
            .map(|roster| roster.iter().take(MAX_POOL_PROXIES).cloned().collect());
        drop(state);
        let mut proxies = proxies;
        if let Some(roster) = roster.as_ref().filter(|_| roster_truncated) {
            proxies.retain(|id, _| roster.binary_search(id).is_ok());
        }
        let mut view = PoolView {
            roster,
            proxies,
            models: BTreeMap::new(),
            roster_truncated,
        };
        let complete = view.proxies_complete();
        for model in models {
            let entry = model_state(model, &view, complete, snapshot);
            view.models.insert(model.clone(), entry);
        }
        view
    }
}

// D-PRL-09 (SRD PRL-03, PRL-04, PRL-07): one model's pool-level state.
fn model_state(
    model: &str,
    view: &PoolView,
    proxies_complete: bool,
    snapshot: &PoolSnapshot,
) -> PoolModelState {
    let source = snapshot.models.get(model);
    // D-PRL-09 (SRD PRL-01): unknown is absent, not ready is inactive, ready is active.
    let status = source
        .and_then(|source| source.readiness)
        .map(|readiness| match readiness {
            ModelReadiness::Ready => ModelStatus::Active,
            ModelReadiness::NotReady => ModelStatus::Inactive,
        });
    let status_observed_at_unix_ms = status
        .is_some()
        .then(|| source.and_then(|source| source.readiness_observed_at_unix_ms))
        .flatten();
    // D-SG-17 (SRD SEC-L2-08): at most MAX_ROLES_PER_MODEL roles, the decode role always kept.
    let roles: Vec<RoleState> = source
        .map(|source| {
            let mut kept: Vec<_> = source
                .roles
                .iter()
                .filter(|(role, _)| role.as_str() != ROLE_DECODE)
                .take(MAX_ROLES_PER_MODEL - usize::from(source.roles.contains_key(ROLE_DECODE)))
                .chain(source.roles.get_key_value(ROLE_DECODE))
                .map(|(role, engine)| RoleState {
                    role: role.clone(),
                    stats: engine.as_ref().and_then(engine_stats),
                    observed_at_unix_ms: engine
                        .as_ref()
                        .and_then(|engine| engine.observed_at_unix_ms)
                        .filter(|_| engine.as_ref().and_then(engine_stats).is_some()),
                })
                .collect();
            kept.sort_by(|a, b| a.role.cmp(&b.role));
            kept
        })
        .unwrap_or_default();
    // D-PRL-09 (SRD PRL-07): the engine values of a disaggregated pool are the decode role's.
    let engine: Option<&EngineState> = source.and_then(|source| {
        if source.roles.is_empty() {
            source.engine.as_ref()
        } else {
            source.roles.get(ROLE_DECODE).and_then(Option::as_ref)
        }
    });
    let summed = proxies_complete.then(|| sum_proxies(model, view)).flatten();
    let (total, total_observed_at_unix_ms) = total(summed, engine);
    PoolModelState {
        model: model.to_owned(),
        status,
        status_observed_at_unix_ms,
        total,
        total_observed_at_unix_ms,
        roles,
    }
}

// D-PRL-09 (SRD PRL-07, PRL-10), D-SG-07 (SRD SEL-04): engine values without a time cannot age, so
// they are absent.
/// The engine values as `ModelStats`; `None` when none is known, or when the state carries no
/// observation time.
fn engine_stats(engine: &EngineState) -> Option<ModelStats> {
    engine.observed_at_unix_ms?;
    let stats = ModelStats {
        kv_cache_capacity_tokens: engine.kv_cache_capacity_tokens,
        kv_cache_used_tokens: engine.kv_cache_used_tokens,
        kv_cache_free_tokens: engine
            .kv_cache_capacity_tokens
            .zip(engine.kv_cache_used_tokens)
            .map(|(capacity, used)| capacity.saturating_sub(used)),
        max_engine_concurrency: engine.max_engine_concurrency,
        ..ModelStats::default()
    };
    (stats != ModelStats::default()).then_some(stats)
}

/// The total from the summed proxy fields and the engine values, with the oldest observation
/// time among them.
fn total(
    summed: Option<(ModelStats, Option<u64>)>,
    engine: Option<&EngineState>,
) -> (Option<ModelStats>, Option<u64>) {
    let mut times = Vec::new();
    let mut total = ModelStats::default();
    if let Some((stats, observed)) = summed {
        total = stats;
        times.push(observed);
    }
    if let Some(engine_values) = engine.and_then(engine_stats) {
        total.kv_cache_capacity_tokens = engine_values.kv_cache_capacity_tokens;
        total.kv_cache_used_tokens = engine_values.kv_cache_used_tokens;
        total.kv_cache_free_tokens = engine_values.kv_cache_free_tokens;
        total.max_engine_concurrency = engine_values.max_engine_concurrency;
        times.push(engine.and_then(|engine| engine.observed_at_unix_ms));
    }
    if total == ModelStats::default() {
        return (None, None);
    }
    // The oldest time. Every part carries one (a timeless part never gets here); should one not,
    // the whole total is absent rather than timeless.
    match times
        .into_iter()
        .try_fold(u64::MAX, |oldest, time| time.map(|time| oldest.min(time)))
    {
        Some(observed) if observed != u64::MAX => (Some(total), Some(observed)),
        _ => (None, None),
    }
}

/// Sums `field` over `stats`: `Some` only when every element has it.
fn sum_u64(stats: &[&ModelStats], field: impl Fn(&ModelStats) -> Option<u64>) -> Option<u64> {
    stats.iter().try_fold(0_u64, |sum, stats| {
        field(stats).map(|value| sum.saturating_add(value))
    })
}

fn sum_f64(stats: &[&ModelStats], field: impl Fn(&ModelStats) -> Option<f64>) -> Option<f64> {
    stats
        .iter()
        .try_fold(0.0_f64, |sum, stats| field(stats).map(|value| sum + value))
        .filter(|sum| sum.is_finite())
}

/// The maximum of `field` over `stats`: `Some` only when every element has it (and the set is
/// not empty).
fn max_f64(stats: &[&ModelStats], field: impl Fn(&ModelStats) -> Option<f64>) -> Option<f64> {
    if stats.is_empty() {
        return None;
    }
    stats.iter().try_fold(f64::MIN, |max, stats| {
        field(stats).map(|value| max.max(value))
    })
}

// D-SG-17 (SRD SEC-L2-08): a union the wire cannot carry is absent, never cut.
/// The union of `field` over `stats`: `Some` only when every element has it and the union fits
/// the wire's `MAX_STATS_LABELS`.
fn union(
    stats: &[&ModelStats],
    field: impl Fn(&ModelStats) -> Option<&Vec<String>>,
) -> Option<Vec<String>> {
    if stats.is_empty() {
        return None;
    }
    let mut labels = BTreeSet::new();
    for stats in stats {
        labels.extend(field(stats)?.iter().cloned());
    }
    (labels.len() <= MAX_STATS_LABELS).then(|| labels.into_iter().collect())
}

// D-PRL-09 (SRD PRL-04, PRL-07), D-SG-07 (SRD SEL-04): the summed proxy accounting, complete or
// absent field by field, as Stargate's backend aggregation sums it.
/// The proxy fields of the total for `model` and the oldest sample time among the reports, when
/// the caller found the roster complete (not empty, every report fresh and stamped). `None` when
/// no field is known.
fn sum_proxies(model: &str, view: &PoolView) -> Option<(ModelStats, Option<u64>)> {
    let roster = view.roster.as_ref().filter(|roster| !roster.is_empty())?;
    let mut stats: Vec<&ModelStats> = Vec::with_capacity(roster.len());
    let empty = ModelStats::default();
    let mut oldest = u64::MAX;
    for id in roster {
        let proxy = view.proxies.get(id)?;
        oldest = oldest.min(proxy.observed_at_unix_ms?);
        // A proxy that does not list the model, or lists it without stats, knows none of its
        // fields: every summed field is then absent.
        let entry = proxy
            .models
            .iter()
            .find(|state| state.model == model)
            .and_then(|state| state.stats.as_ref())
            .unwrap_or(&empty);
        stats.push(entry);
    }
    let total = ModelStats {
        last_mean_input_tps: sum_f64(&stats, |s| s.last_mean_input_tps),
        output_tps: sum_f64(&stats, |s| s.output_tps),
        queue_size: sum_u64(&stats, |s| s.queue_size),
        queued_input_size: sum_u64(&stats, |s| s.queued_input_size),
        max_output_tps: max_f64(&stats, |s| s.max_output_tps),
        num_running_queries: sum_u64(&stats, |s| s.num_running_queries),
        total_query_input_size: sum_u64(&stats, |s| s.total_query_input_size),
        queue_time_estimate_ms_by_priority: match stats.as_slice() {
            [single] => single.queue_time_estimate_ms_by_priority.clone(),
            _ => None,
        },
        input_processing_queries: sum_u64(&stats, |s| s.input_processing_queries),
        output_generation_queries: sum_u64(&stats, |s| s.output_generation_queries),
        stats_observed_at_unix_ms: stats
            .iter()
            .try_fold(0_u64, |max, s| {
                s.stats_observed_at_unix_ms.map(|t| max.max(t))
            })
            .filter(|_| !stats.is_empty()),
        stats_capabilities: union(&stats, |s| s.stats_capabilities.as_ref()),
        stats_sources: union(&stats, |s| s.stats_sources.as_ref()),
        max_input_tps: max_f64(&stats, |s| s.max_input_tps.filter(|tps| *tps > 0.0)),
        ..ModelStats::default()
    };
    if total == ModelStats::default() {
        return None;
    }
    Some((total, Some(oldest)))
}

// D-PXY-15 (SRD PXY-07, PRL-07): the feed client's reports land here.
impl FeedSink for Combiner {
    // D-PXY-15 (SRD PXY-07): a proxy that leaves the roster is dropped.
    fn roster(&self, replicas: Option<BTreeSet<String>>) {
        let mut state = self.lock();
        if state.roster == replicas {
            return;
        }
        if let Some(roster) = replicas
            .as_ref()
            .filter(|roster| roster.len() > MAX_POOL_PROXIES)
        {
            tracing::warn!(
                proxies = roster.len(),
                limit = MAX_POOL_PROXIES,
                "the proxy roster is larger than a pool state can carry: the first proxy replicas \
                 by ID are published, and the pool totals are absent"
            );
        }
        if let Some(roster) = &replicas {
            state.proxies.retain(|id, _| roster.contains(id));
            state.feeds.retain(|id, _| roster.contains(id));
        }
        state.roster = replicas;
        drop(state);
        self.bump();
    }

    // D-PRL-04 (SRD PRL-04), D-PXY-15 (SRD PRL-10): the newest report of each proxy replica, whole.
    fn report(&self, replica_id: &str, report: ProxyReport) {
        let mut state = self.lock();
        if !state
            .roster
            .as_ref()
            .is_some_and(|roster| roster.contains(replica_id))
        {
            return;
        }
        self.reports.fetch_add(1, Ordering::Relaxed);
        let changed = match (state.proxies.get_mut(replica_id), report.models) {
            (Some(proxy), models) => {
                let mut changed = proxy.incarnation != report.incarnation;
                if let Some(mut models) = models {
                    models.sort_by(|a, b| a.model.cmp(&b.model));
                    changed |= !same_model_values(&proxy.models, &models);
                    proxy.models = models;
                }
                proxy.incarnation = report.incarnation;
                proxy.observed_at_unix_ms = report.observed_at_unix_ms;
                proxy.received_at = report.received_at;
                changed
            }
            (None, Some(mut models)) => {
                models.sort_by(|a, b| a.model.cmp(&b.model));
                state.proxies.insert(
                    replica_id.to_owned(),
                    ProxyFeed {
                        incarnation: report.incarnation,
                        models,
                        observed_at_unix_ms: report.observed_at_unix_ms,
                        received_at: report.received_at,
                    },
                );
                true
            }
            // A time-only report without a whole one before it (cannot happen: the first report
            // of every connection is whole); nothing to refresh.
            (None, None) => false,
        };
        drop(state);
        if changed {
            self.bump();
        }
    }

    fn feed_state(&self, replica_id: &str, feed: &FeedState) {
        let mut state = self.lock();
        if state
            .roster
            .as_ref()
            .is_some_and(|roster| roster.contains(replica_id))
        {
            state.feeds.insert(replica_id.to_owned(), feed.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::names::ROLE_PREFILL;
    use crate::relay::sources::ModelSnapshot;
    use crate::state::Admission;

    const MODEL: &str = "model-a";

    fn stats(queue: u64, running: u64) -> ModelStats {
        ModelStats {
            queue_size: Some(queue),
            queued_input_size: Some(queue * 10),
            num_running_queries: Some(running),
            total_query_input_size: Some(running * 100),
            input_processing_queries: Some(queue),
            output_generation_queries: Some(running - queue),
            last_mean_input_tps: Some(100.0),
            output_tps: Some(20.0),
            max_input_tps: Some(500.0),
            max_engine_concurrency: Some(64),
            stats_sources: Some(vec!["proxy".to_owned()]),
            ..ModelStats::default()
        }
    }

    fn state(model: &str, stats: Option<ModelStats>) -> ModelState {
        ModelState {
            model: model.to_owned(),
            status: Some(ModelStatus::Active),
            admission: Some(Admission::Open),
            state_observed_at_unix_ms: None,
            stats,
            stats_observed_at_unix_ms: None,
        }
    }

    fn report(observed: u64, received_at: Instant, models: Option<Vec<ModelState>>) -> ProxyReport {
        ProxyReport {
            incarnation: Some(7),
            sequence: 1,
            observed_at_unix_ms: Some(observed),
            received_at,
            models,
        }
    }

    fn roster(ids: &[&str]) -> Option<BTreeSet<String>> {
        Some(ids.iter().map(|id| (*id).to_owned()).collect())
    }

    fn models() -> Vec<String> {
        vec![MODEL.to_owned()]
    }

    fn total_of(view: &PoolView) -> Option<ModelStats> {
        view.models[MODEL].total.clone()
    }

    // D-PRL-09 (SRD PRL-04, PRL-07): complete or absent. While the roster is unknown, or any
    // proxy in it has not reported, the summed fields are absent; once every proxy reported,
    // they are the sums, and the total's time is the oldest report's.
    #[test]
    fn the_total_is_complete_or_absent() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        let snapshot = PoolSnapshot::default();
        assert_eq!(total_of(&combiner.view(now, &snapshot, &models())), None);
        combiner.roster(roster(&["p1", "p2"]));
        combiner.report(
            "p1",
            report(1_000, now, Some(vec![state(MODEL, Some(stats(2, 5)))])),
        );
        let view = combiner.view(now, &snapshot, &models());
        assert!(!view.proxies_complete());
        assert_eq!(total_of(&view), None, "p2 has not reported");
        assert_eq!(view.proxies.len(), 1, "p1's own entry is there");

        combiner.report(
            "p2",
            report(900, now, Some(vec![state(MODEL, Some(stats(1, 3)))])),
        );
        let view = combiner.view(now, &snapshot, &models());
        assert!(view.proxies_complete());
        let total = total_of(&view).unwrap();
        assert_eq!(total.queue_size, Some(3));
        assert_eq!(total.queued_input_size, Some(30));
        assert_eq!(total.num_running_queries, Some(8));
        assert_eq!(total.total_query_input_size, Some(800));
        assert_eq!(total.input_processing_queries, Some(3));
        assert_eq!(total.output_generation_queries, Some(5));
        assert_eq!(total.last_mean_input_tps, Some(200.0));
        assert_eq!(total.output_tps, Some(40.0));
        assert_eq!(total.max_input_tps, Some(500.0));
        assert_eq!(total.stats_sources, Some(vec!["proxy".to_owned()]));
        // D-PRL-09 (SRD PRL-07): the proxies' own max concurrency is not summed.
        assert_eq!(total.max_engine_concurrency, None);
        assert_eq!(view.models[MODEL].total_observed_at_unix_ms, Some(900));
    }

    // D-PRL-09 (SRD PRL-04), D-SG-07 (SRD SEL-04): a field one proxy does not know is absent in
    // the total, never a partial sum; a proxy that does not list the model makes every summed
    // field absent.
    #[test]
    fn a_field_any_proxy_lacks_is_absent() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        combiner.roster(roster(&["p1", "p2"]));
        let mut partial = stats(1, 3);
        partial.output_tps = None;
        combiner.report(
            "p1",
            report(1, now, Some(vec![state(MODEL, Some(stats(2, 5)))])),
        );
        combiner.report(
            "p2",
            report(1, now, Some(vec![state(MODEL, Some(partial))])),
        );
        let total = total_of(&combiner.view(now, &PoolSnapshot::default(), &models())).unwrap();
        assert_eq!(total.output_tps, None);
        assert_eq!(total.queue_size, Some(3));

        combiner.report(
            "p2",
            report(2, now, Some(vec![state("other", Some(stats(1, 1)))])),
        );
        assert_eq!(
            total_of(&combiner.view(now, &PoolSnapshot::default(), &models())),
            None
        );
    }

    // D-PRL-09 (SRD PRL-04), D-PXY-15 (SRD PRL-10): a proxy whose newest report is older than the
    // freshness window makes the total absent again; its own entry stays, marked stale, for
    // Stargate to age out by its time.
    #[test]
    fn a_stale_proxy_makes_the_total_absent() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let start = Instant::now();
        combiner.roster(roster(&["p1"]));
        combiner.report(
            "p1",
            report(1, start, Some(vec![state(MODEL, Some(stats(1, 2)))])),
        );
        let snapshot = PoolSnapshot::default();
        assert!(total_of(&combiner.view(start, &snapshot, &models())).is_some());
        let later = start + Duration::from_secs(6);
        let view = combiner.view(later, &snapshot, &models());
        assert_eq!(total_of(&view), None);
        assert!(!view.proxies["p1"].fresh);
        assert_eq!(
            combiner.coverage(later),
            ProxyCoverage {
                expected: Some(1),
                connected: 0,
                fresh: 0
            }
        );
        // A time-only report refreshes it.
        combiner.report("p1", report(2, later, None));
        let view = combiner.view(later, &snapshot, &models());
        assert!(view.proxies["p1"].fresh);
        assert_eq!(view.proxies["p1"].observed_at_unix_ms, Some(2));
        assert_eq!(total_of(&view).unwrap().queue_size, Some(1));
    }

    // D-PXY-15 (SRD PXY-07): roster join and leave: a proxy joining makes the total absent until
    // it reports; one leaving is dropped, with its report; reports from outside the roster are
    // ignored; an empty roster gives no proxy fields (SEL-04: absent, not an idle zero that a
    // stalled endpoint watch would keep fresh).
    #[test]
    fn roster_join_and_leave() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        let snapshot = PoolSnapshot::default();
        let mut changes = combiner.subscribe();
        combiner.report(
            "p1",
            report(1, now, Some(vec![state(MODEL, Some(stats(1, 2)))])),
        );
        assert!(combiner.view(now, &snapshot, &models()).proxies.is_empty());
        assert!(
            !changes.has_changed().unwrap(),
            "outside the roster: ignored"
        );

        combiner.roster(roster(&["p1"]));
        combiner.report(
            "p1",
            report(1, now, Some(vec![state(MODEL, Some(stats(1, 2)))])),
        );
        assert!(changes.has_changed().unwrap());
        changes.mark_unchanged();
        assert!(total_of(&combiner.view(now, &snapshot, &models())).is_some());

        combiner.roster(roster(&["p1", "p2"]));
        assert_eq!(total_of(&combiner.view(now, &snapshot, &models())), None);
        combiner.roster(roster(&["p2"]));
        let view = combiner.view(now, &snapshot, &models());
        assert!(view.proxies.is_empty(), "p1 left with its report");
        assert_eq!(view.roster, Some(vec!["p2".to_owned()]));

        combiner.roster(roster(&[]));
        let view = combiner.view(now, &snapshot, &models());
        assert!(!view.proxies_complete());
        assert_eq!(total_of(&view), None);
        assert_eq!(view.models[MODEL].total_observed_at_unix_ms, None);
    }

    // D-PRL-09 (SRD PRL-07, PRL-10), D-SG-07 (SRD SEL-04): a source without an observation time
    // cannot be aged, so it never enters a total: engine or role state without a time is absent,
    // and a proxy report without its sample time makes the summed fields absent. No total is
    // ever sent without a time.
    #[test]
    fn timeless_sources_never_enter_a_total() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        let timeless = EngineState {
            kv_cache_capacity_tokens: Some(1_000),
            kv_cache_used_tokens: Some(10),
            max_engine_concurrency: Some(8),
            observed_at_unix_ms: None,
        };
        let snapshot = PoolSnapshot {
            models: BTreeMap::from([
                (
                    MODEL.to_owned(),
                    ModelSnapshot {
                        readiness: Some(ModelReadiness::Ready),
                        engine: Some(timeless.clone()),
                        ..ModelSnapshot::default()
                    },
                ),
                (
                    "disaggregated".to_owned(),
                    ModelSnapshot {
                        roles: BTreeMap::from([(ROLE_DECODE.to_owned(), Some(timeless))]),
                        ..ModelSnapshot::default()
                    },
                ),
            ]),
        };
        let both = vec![MODEL.to_owned(), "disaggregated".to_owned()];
        let view = combiner.view(now, &snapshot, &both);
        assert_eq!(total_of(&view), None, "timeless engine state is absent");
        let role = &view.models["disaggregated"].roles[0];
        assert_eq!(
            (role.stats.as_ref(), role.observed_at_unix_ms),
            (None, None)
        );
        assert_eq!(view.models["disaggregated"].total, None);

        combiner.roster(roster(&["p1"]));
        combiner.report(
            "p1",
            ProxyReport {
                observed_at_unix_ms: None,
                ..report(0, now, Some(vec![state(MODEL, Some(stats(1, 2)))]))
            },
        );
        let view = combiner.view(now, &snapshot, &both);
        assert!(
            !view.proxies_complete(),
            "an unstamped report does not count"
        );
        assert_eq!(total_of(&view), None);
        for model in view.models.values() {
            assert_eq!(
                model.total.is_some(),
                model.total_observed_at_unix_ms.is_some()
            );
        }
    }

    // D-SG-17 (SRD SEC-L2-08), D-PRL-09 (SRD PRL-04): bounds the wire cannot exceed. A combined
    // label list over MAX_STATS_LABELS is absent; a roster over MAX_POOL_PROXIES is cut, with
    // the proxies beyond it left out and the totals' proxy fields absent; roles beyond
    // MAX_ROLES_PER_MODEL are left out, the decode role kept.
    #[test]
    fn combined_values_stay_within_the_wire_limits() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        let labels = |prefix: &str| {
            Some(
                (0..40)
                    .map(|index| format!("{prefix}-{index}"))
                    .collect::<Vec<_>>(),
            )
        };
        combiner.roster(roster(&["p1", "p2"]));
        for (id, prefix) in [("p1", "a"), ("p2", "b")] {
            let mut stats = stats(1, 2);
            stats.stats_sources = labels(prefix);
            combiner.report(id, report(1, now, Some(vec![state(MODEL, Some(stats))])));
        }
        let total = total_of(&combiner.view(now, &PoolSnapshot::default(), &models())).unwrap();
        assert_eq!(total.stats_sources, None, "80 labels do not fit; absent");
        assert_eq!(total.queue_size, Some(2), "the other fields stay");

        let ids: Vec<String> = (0..=MAX_POOL_PROXIES).map(|i| format!("p{i:04}")).collect();
        combiner.roster(Some(ids.iter().cloned().collect()));
        for id in &ids {
            combiner.report(
                id,
                report(1, now, Some(vec![state(MODEL, Some(stats(1, 1)))])),
            );
        }
        let view = combiner.view(now, &PoolSnapshot::default(), &models());
        assert!(view.roster_truncated);
        assert_eq!(view.roster.as_ref().unwrap().len(), MAX_POOL_PROXIES);
        assert_eq!(view.proxies.len(), MAX_POOL_PROXIES);
        assert!(!view.proxies.contains_key(&ids[MAX_POOL_PROXIES]));
        assert_eq!(total_of(&view), None);

        let engine = Some(EngineState {
            max_engine_concurrency: Some(1),
            observed_at_unix_ms: Some(1),
            ..EngineState::default()
        });
        let mut roles: BTreeMap<String, Option<EngineState>> = (0..12)
            .map(|index| (format!("a-role-{index:02}"), engine.clone()))
            .collect();
        roles.insert(ROLE_DECODE.to_owned(), engine.clone());
        let snapshot = PoolSnapshot {
            models: BTreeMap::from([(
                MODEL.to_owned(),
                ModelSnapshot {
                    roles,
                    ..ModelSnapshot::default()
                },
            )]),
        };
        let view = combiner.view(now, &snapshot, &models());
        let roles = &view.models[MODEL].roles;
        assert_eq!(roles.len(), MAX_ROLES_PER_MODEL);
        assert!(roles.iter().any(|role| role.role == ROLE_DECODE));
    }

    // D-PRL-04 (SRD PRL-04): the newest report replaces the proxy's state whole; a time-only one
    // keeps the values and advances the time, and is no value change.
    #[test]
    fn the_newest_report_wins_whole() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        combiner.roster(roster(&["p1"]));
        let mut changes = combiner.subscribe();
        combiner.report(
            "p1",
            report(
                1,
                now,
                Some(vec![
                    state(MODEL, Some(stats(1, 2))),
                    state("model-b", Some(stats(0, 1))),
                ]),
            ),
        );
        changes.mark_unchanged();
        combiner.report(
            "p1",
            report(2, now, Some(vec![state(MODEL, Some(stats(4, 4)))])),
        );
        assert!(changes.has_changed().unwrap());
        changes.mark_unchanged();
        let view = combiner.view(now, &PoolSnapshot::default(), &models());
        let proxy = &view.proxies["p1"];
        assert_eq!(
            proxy.models.len(),
            1,
            "model-b is gone: the report is whole"
        );
        assert_eq!(proxy.models[0].stats.as_ref().unwrap().queue_size, Some(4));

        combiner.report("p1", report(3, now, None));
        assert!(
            !changes.has_changed().unwrap(),
            "a time-only report changes no value"
        );
        let view = combiner.view(now, &PoolSnapshot::default(), &models());
        assert_eq!(view.proxies["p1"].observed_at_unix_ms, Some(3));
        assert_eq!(view.proxies["p1"].models.len(), 1);
    }

    // D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): readiness maps unknown to absent, not ready to
    // inactive, ready to active; per-role engine state is reported per role, and the total takes
    // the engine values from the decode role; an aggregated pool's from its engine state.
    #[test]
    fn readiness_engine_state_and_roles() {
        let combiner = Combiner::new(Duration::from_secs(5));
        let now = Instant::now();
        let engine = |capacity: u64, used: u64, concurrency: u64, at: u64| EngineState {
            kv_cache_capacity_tokens: Some(capacity),
            kv_cache_used_tokens: Some(used),
            max_engine_concurrency: Some(concurrency),
            observed_at_unix_ms: Some(at),
        };
        let all = vec![
            MODEL.to_owned(),
            "not-ready".to_owned(),
            "unknown".to_owned(),
            "aggregated".to_owned(),
        ];
        let snapshot = PoolSnapshot {
            models: BTreeMap::from([
                (
                    MODEL.to_owned(),
                    ModelSnapshot {
                        readiness: Some(ModelReadiness::Ready),
                        readiness_observed_at_unix_ms: Some(50),
                        engine: Some(engine(1, 1, 1, 1)),
                        roles: BTreeMap::from([
                            (ROLE_PREFILL.to_owned(), Some(engine(1_000, 100, 8, 40))),
                            (ROLE_DECODE.to_owned(), Some(engine(9_000, 3_000, 32, 45))),
                        ]),
                    },
                ),
                (
                    "not-ready".to_owned(),
                    ModelSnapshot {
                        readiness: Some(ModelReadiness::NotReady),
                        ..ModelSnapshot::default()
                    },
                ),
                (
                    "aggregated".to_owned(),
                    ModelSnapshot {
                        readiness: Some(ModelReadiness::Ready),
                        engine: Some(engine(4_000, 1_000, 16, 60)),
                        ..ModelSnapshot::default()
                    },
                ),
            ]),
        };
        let view = combiner.view(now, &snapshot, &all);
        let model = &view.models[MODEL];
        assert_eq!(model.status, Some(ModelStatus::Active));
        assert_eq!(model.status_observed_at_unix_ms, Some(50));
        assert_eq!(model.roles.len(), 2);
        assert_eq!(model.roles[0].role, ROLE_DECODE);
        assert_eq!(model.roles[1].role, ROLE_PREFILL);
        assert_eq!(
            model.roles[1].stats.as_ref().unwrap().kv_cache_free_tokens,
            Some(900)
        );
        // The roster is unknown: no proxy fields, but the engine values from the decode role.
        let total = model.total.as_ref().unwrap();
        assert_eq!(total.kv_cache_capacity_tokens, Some(9_000));
        assert_eq!(total.kv_cache_free_tokens, Some(6_000));
        assert_eq!(total.max_engine_concurrency, Some(32));
        assert_eq!(total.queue_size, None);
        assert_eq!(model.total_observed_at_unix_ms, Some(45));

        assert_eq!(view.models["not-ready"].status, Some(ModelStatus::Inactive));
        assert_eq!(view.models["unknown"].status, None);
        assert_eq!(view.models["unknown"].total, None);
        let aggregated = &view.models["aggregated"];
        assert!(aggregated.roles.is_empty());
        assert_eq!(
            aggregated.total.as_ref().unwrap().max_engine_concurrency,
            Some(16)
        );

        // With the proxies complete too, the time is the oldest of all parts.
        combiner.roster(roster(&["p1"]));
        combiner.report(
            "p1",
            report(30, now, Some(vec![state(MODEL, Some(stats(1, 2)))])),
        );
        let view = combiner.view(now, &snapshot, &all);
        let model = &view.models[MODEL];
        assert_eq!(model.total.as_ref().unwrap().queue_size, Some(1));
        assert_eq!(
            model.total.as_ref().unwrap().max_engine_concurrency,
            Some(32)
        );
        assert_eq!(model.total_observed_at_unix_ms, Some(30));
    }
}
