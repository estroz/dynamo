// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay role's counters and membership, the tunnels and the replica-list follower as
//! Prometheus metrics (SDD 4.6, observability of SDD 3.6, D-PRL-01..03; SDD 3.7, D-DSC-03,
//! D-DSC-04, D-DSC-05; SDD 3.5, D-PXY-05).
//!
//! Registered into the HTTP service's registry when the L2 tunnels start, so a frontend without
//! L2 exposes none of them (D-PXY-13); the discovery series only with a discovery seed. Labels
//! are bounded: `event` takes the eleven `RelayStats` fields, the `state` of
//! `l2_stargate_replicas` the four `MemberState` kinds, the `state` of `l2_tunnels` the ten
//! tunnel states, `status` the six `DiscoveryStatus` kinds; no series carries a Stargate ID, a
//! region or a model.
//!
//! | Metric | Type | Labels | Meaning |
//! |---|---|---|---|
//! | `dynamo_frontend_l2_relay_events_total` | counter | `event` | Relay-role events since start (`RelayRole::stats`) |
//! | `dynamo_frontend_l2_stargate_replicas` | gauge | `state` | Stargate replicas by what they make of this replica (`RelayRole::status`) |
//! | `dynamo_frontend_l2_tunnels` | gauge | `state` | Tunnels by state (`TunnelSet::status`; with `--l2-seed`, the one tunnel's status) |
//! | `dynamo_frontend_l2_discovery_status` | gauge | `status` | 1 for where the follower stands (`Discovery::status`), 0 for the rest |
//! | `dynamo_frontend_l2_discovery_listed_replicas` | gauge | none | Replicas in the followed list (`Discovery::list`) |
//!
//! All are read at scrape time; nothing is updated on the request path.

use dynamo_metrics::prometheus_names::{frontend_service, labels, name_prefix};
use dynamo_pool_link::client::ReplicaStatus;
use dynamo_pool_link::control::{MemberState, RelayRole, RelayStats};
use dynamo_pool_link::discovery::{DiscoveryStatus, TunnelState};
use prometheus::core::{Collector, Desc};
use prometheus::proto::MetricFamily;
use prometheus::{IntCounterVec, IntGauge, IntGaugeVec, Opts, Registry};

use super::start::L2Links;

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

/// The `state` label values of the tunnels: the `ReplicaStatus` kinds of a running tunnel, then
/// the other `TunnelState` kinds, then `other` for a state a later pool-link adds
/// (`TunnelState` is non-exhaustive), so the label set stays bounded.
pub const TUNNEL_STATES: [&str; 10] = [
    "idle",
    "connecting",
    "connected",
    "retrying",
    "stopped",
    "stopping",
    "gone_away",
    "not_dialed",
    "restarting",
    "other",
];

/// The `status` label values, one per `DiscoveryStatus` kind.
pub const DISCOVERY_STATUSES: [&str; 6] = [
    "idle",
    "connecting",
    "live",
    "unavailable",
    "refused",
    "stopped",
];

fn event_counts(stats: &RelayStats) -> [u64; RELAY_EVENTS.len()] {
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

fn tunnel_label(state: &TunnelState) -> &'static str {
    match state {
        TunnelState::Running(ReplicaStatus::Idle) => "idle",
        TunnelState::Running(ReplicaStatus::Connecting { .. }) => "connecting",
        TunnelState::Running(ReplicaStatus::Connected(_)) => "connected",
        TunnelState::Running(ReplicaStatus::Retrying { .. }) => "retrying",
        TunnelState::Running(ReplicaStatus::Stopped) => "stopped",
        TunnelState::Stopping => "stopping",
        TunnelState::GoneAway => "gone_away",
        TunnelState::NotDialed { .. } => "not_dialed",
        TunnelState::Restarting { .. } => "restarting",
        _ => "other",
    }
}

fn discovery_label(status: &DiscoveryStatus) -> &'static str {
    match status {
        DiscoveryStatus::Idle => "idle",
        DiscoveryStatus::Connecting { .. } => "connecting",
        DiscoveryStatus::Live { .. } => "live",
        DiscoveryStatus::Unavailable { .. } => "unavailable",
        DiscoveryStatus::Refused { .. } => "refused",
        DiscoveryStatus::Stopped => "stopped",
    }
}

fn metric_name(name: &str) -> String {
    format!("{}_{}", name_prefix::FRONTEND, name)
}

fn gauge_count(count: usize) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// The follower's series, present only with a discovery seed.
struct DiscoveryMetrics {
    status: IntGaugeVec,
    listed: IntGauge,
}

/// Every series of the collector, each at zero.
struct Families {
    events: IntCounterVec,
    replicas: IntGaugeVec,
    tunnels: IntGaugeVec,
    discovery: Option<DiscoveryMetrics>,
}

impl Families {
    /// Every family, with every series at zero; the discovery ones only `with_discovery`.
    fn new(with_discovery: bool) -> prometheus::Result<Self> {
        let events = IntCounterVec::new(
            Opts::new(
                metric_name(frontend_service::L2_RELAY_EVENTS_TOTAL),
                "L2 relay-role control-stream events since start",
            ),
            &[labels::L2_EVENT],
        )?;
        let replicas = IntGaugeVec::new(
            Opts::new(
                metric_name(frontend_service::L2_STARGATE_REPLICAS),
                "Stargate replicas by what they make of this L2 pool proxy replica",
            ),
            &[labels::L2_MEMBER_STATE],
        )?;
        let tunnels = IntGaugeVec::new(
            Opts::new(
                metric_name(frontend_service::L2_TUNNELS),
                "L2 tunnels to Stargate replicas by state",
            ),
            &[labels::L2_TUNNEL_STATE],
        )?;
        for event in RELAY_EVENTS {
            events.with_label_values(&[event]);
        }
        for state in MEMBER_STATES {
            replicas.with_label_values(&[state]);
        }
        for state in TUNNEL_STATES {
            tunnels.with_label_values(&[state]);
        }
        let discovery = if with_discovery {
            let status = IntGaugeVec::new(
                Opts::new(
                    metric_name(frontend_service::L2_DISCOVERY_STATUS),
                    "Where the L2 replica-list follower stands: 1 for the current status",
                ),
                &[labels::L2_DISCOVERY_STATUS],
            )?;
            for value in DISCOVERY_STATUSES {
                status.with_label_values(&[value]);
            }
            let listed = IntGauge::new(
                metric_name(frontend_service::L2_DISCOVERY_LISTED_REPLICAS),
                "Stargate replicas in the followed L2 replica list",
            )?;
            Some(DiscoveryMetrics { status, listed })
        } else {
            None
        };
        Ok(Self {
            events,
            replicas,
            tunnels,
            discovery,
        })
    }

    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.events.desc();
        descs.extend(self.replicas.desc());
        descs.extend(self.tunnels.desc());
        if let Some(discovery) = &self.discovery {
            descs.extend(discovery.status.desc());
            descs.extend(discovery.listed.desc());
        }
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let mut families = self.events.collect();
        families.extend(self.replicas.collect());
        families.extend(self.tunnels.collect());
        if let Some(discovery) = &self.discovery {
            families.extend(discovery.status.collect());
            families.extend(discovery.listed.collect());
        }
        families
    }

    /// Sets the event counters to `counts` (they start at zero: no earlier scrape is added).
    fn set_events(&self, counts: [u64; RELAY_EVENTS.len()]) {
        for (event, count) in RELAY_EVENTS.into_iter().zip(counts) {
            self.events.with_label_values(&[event]).inc_by(count);
        }
    }
}

// D-PRL-01 (SRD PRL-01), D-PXY-05 (SRD PXY-08), D-DSC-03 (SRD PRL-05), D-DSC-04 (SRD DSC-09):
// the role's, the tunnels' and the follower's state, observable.
/// Prometheus collector reading a [`RelayRole`] and the [`L2Links`] at scrape time.
///
/// Every scrape builds its families afresh from the role's counters and status, so the collector
/// keeps no state of its own: concurrent scrapes cannot add an increment twice, and a counter
/// always equals the role's.
pub struct RelayMetrics {
    role: RelayRole,
    links: L2Links,
    /// The families' descriptions, for registration.
    template: Families,
}

impl std::fmt::Debug for RelayMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelayMetrics").finish_non_exhaustive()
    }
}

impl RelayMetrics {
    /// A collector for `role` and `links`; every series exists, at zero, from the start (the
    /// discovery series only when `links` follows a replica list).
    pub fn new(role: RelayRole, links: L2Links) -> prometheus::Result<Self> {
        let template = Families::new(links.discovery().is_some())?;
        Ok(Self {
            role,
            links,
            template,
        })
    }

    /// Registers a collector for `role` and `links` into `registry`.
    pub fn register(
        registry: &Registry,
        role: RelayRole,
        links: L2Links,
    ) -> prometheus::Result<()> {
        registry.register(Box::new(Self::new(role, links)?))
    }

    /// This scrape's families.
    fn scrape(&self) -> prometheus::Result<Families> {
        let families = Families::new(self.template.discovery.is_some())?;
        families.set_events(event_counts(&self.role.stats()));
        let status = self.role.status();
        for state in MEMBER_STATES {
            let count = status
                .values()
                .filter(|member| state_label(member) == state)
                .count();
            families
                .replicas
                .with_label_values(&[state])
                .set(gauge_count(count));
        }
        let tunnels = self.links.tunnels();
        for state in TUNNEL_STATES {
            let count = tunnels
                .values()
                .filter(|tunnel| tunnel_label(tunnel) == state)
                .count();
            families
                .tunnels
                .with_label_values(&[state])
                .set(gauge_count(count));
        }
        if let (Some(metrics), Some(discovery)) = (&families.discovery, self.links.discovery()) {
            let current = discovery_label(&discovery.status());
            for value in DISCOVERY_STATUSES {
                metrics
                    .status
                    .with_label_values(&[value])
                    .set(i64::from(value == current));
            }
            metrics.listed.set(gauge_count(discovery.list().len()));
        }
        Ok(families)
    }
}

impl Collector for RelayMetrics {
    fn desc(&self) -> Vec<&Desc> {
        self.template.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        match self.scrape() {
            Ok(families) => families.collect(),
            Err(error) => {
                tracing::warn!(%error, "L2 relay metrics not collected");
                Vec::new()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    // Every state the pool-link of this build names has its own label, within the bounded set.
    #[test]
    fn tunnel_states_map_into_the_bounded_label_set() {
        let states = [
            (TunnelState::Running(ReplicaStatus::Idle), "idle"),
            (
                TunnelState::Running(ReplicaStatus::Connecting { attempt: 1 }),
                "connecting",
            ),
            (
                TunnelState::Running(ReplicaStatus::Retrying {
                    attempt: 1,
                    retry_in: Duration::from_secs(1),
                    error: "refused".to_owned(),
                }),
                "retrying",
            ),
            (TunnelState::Running(ReplicaStatus::Stopped), "stopped"),
            (TunnelState::Stopping, "stopping"),
            (TunnelState::GoneAway, "gone_away"),
            (
                TunnelState::NotDialed {
                    reason: "draining".to_owned(),
                },
                "not_dialed",
            ),
            (
                TunnelState::Restarting {
                    restart_in: Duration::from_secs(1),
                    reason: "panicked".to_owned(),
                },
                "restarting",
            ),
        ];
        for (state, label) in states {
            assert_eq!(tunnel_label(&state), label);
            assert!(TUNNEL_STATES.contains(&label));
        }
    }
}
