// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay role's counters and membership as Prometheus metrics (SDD 4.6, observability of
//! SDD 3.6, D-PRL-01..03, D-DSC-05; SDD 3.5, D-PXY-05).
//!
//! Registered into the HTTP service's registry when the L2 tunnel starts, so a frontend without
//! L2 exposes none of them (D-PXY-13). Labels are bounded: `event` takes the eleven
//! `RelayStats` fields, `state` the four `MemberState` kinds; no series carries a Stargate ID or
//! a model.
//!
//! | Metric | Type | Labels | Meaning |
//! |---|---|---|---|
//! | `dynamo_frontend_l2_relay_events_total` | counter | `event` | Relay-role events since start (`RelayRole::stats`) |
//! | `dynamo_frontend_l2_stargate_replicas` | gauge | `state` | Stargate replicas by what they make of this replica (`RelayRole::status`) |
//!
//! Both are read from the role at scrape time; nothing is updated on the request path.

use dynamo_metrics::prometheus_names::{frontend_service, labels, name_prefix};
use dynamo_pool_link::control::{MemberState, RelayRole, RelayStats};
use prometheus::core::{Collector, Desc};
use prometheus::proto::MetricFamily;
use prometheus::{IntCounterVec, IntGaugeVec, Opts, Registry};

/// The `event` label values, one per `RelayStats` field.
pub const RELAY_EVENTS: [&str; 11] = [
    "session",
    "hello",
    "state_update",
    "heartbeat",
    "token_refresh",
    "withdraw",
    "rejection",
    "reannouncement",
    "hello_retry",
    "unresponsive",
    "go_away",
];

/// The `state` label values, one per `MemberState` kind.
pub const MEMBER_STATES: [&str; 4] = ["joining", "member", "not_member", "unresponsive"];

fn event_counts(stats: &RelayStats) -> [u64; 11] {
    [
        stats.sessions,
        stats.hellos,
        stats.state_updates,
        stats.heartbeats,
        stats.token_refreshes,
        stats.withdraws,
        stats.rejections,
        stats.reannouncements,
        stats.hello_retries,
        stats.unresponsive,
        stats.go_aways,
    ]
}

fn state_label(state: &MemberState) -> &'static str {
    match state {
        MemberState::Joining => "joining",
        MemberState::Member => "member",
        MemberState::NotMember { .. } => "not_member",
        MemberState::Unresponsive => "unresponsive",
    }
}

// D-PRL-01 (SRD PRL-01), D-PXY-05 (SRD PXY-08): the role's state, observable.
/// Prometheus collector reading a [`RelayRole`] at scrape time.
pub struct RelayMetrics {
    role: RelayRole,
    events: IntCounterVec,
    replicas: IntGaugeVec,
}

impl std::fmt::Debug for RelayMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelayMetrics").finish_non_exhaustive()
    }
}

impl RelayMetrics {
    /// A collector for `role`; every series exists, at zero, from the start.
    pub fn new(role: RelayRole) -> prometheus::Result<Self> {
        let events = IntCounterVec::new(
            Opts::new(
                format!(
                    "{}_{}",
                    name_prefix::FRONTEND,
                    frontend_service::L2_RELAY_EVENTS_TOTAL
                ),
                "L2 relay-role control-stream events since start",
            ),
            &[labels::L2_EVENT],
        )?;
        let replicas = IntGaugeVec::new(
            Opts::new(
                format!(
                    "{}_{}",
                    name_prefix::FRONTEND,
                    frontend_service::L2_STARGATE_REPLICAS
                ),
                "Stargate replicas by what they make of this L2 pool proxy replica",
            ),
            &[labels::L2_MEMBER_STATE],
        )?;
        for event in RELAY_EVENTS {
            events.with_label_values(&[event]);
        }
        for state in MEMBER_STATES {
            replicas.with_label_values(&[state]);
        }
        Ok(Self {
            role,
            events,
            replicas,
        })
    }

    /// Registers a collector for `role` into `registry`.
    pub fn register(registry: &Registry, role: RelayRole) -> prometheus::Result<()> {
        registry.register(Box::new(Self::new(role)?))
    }

    fn refresh(&self) {
        let counts = event_counts(&self.role.stats());
        for (event, count) in RELAY_EVENTS.into_iter().zip(counts) {
            let counter = self.events.with_label_values(&[event]);
            let current = counter.get();
            if count > current {
                counter.inc_by(count - current);
            }
        }
        let status = self.role.status();
        for state in MEMBER_STATES {
            let count = status
                .values()
                .filter(|member| state_label(member) == state)
                .count();
            self.replicas
                .with_label_values(&[state])
                .set(i64::try_from(count).unwrap_or(i64::MAX));
        }
    }
}

impl Collector for RelayMetrics {
    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.events.desc();
        descs.extend(self.replicas.desc());
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        self.refresh();
        let mut families = self.events.collect();
        families.extend(self.replicas.collect());
        families
    }
}
