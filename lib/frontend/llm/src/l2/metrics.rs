// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay role's counters and membership, the tunnels and the replica-list follower as
//! Prometheus metrics (SDD 4.6, observability of SDD 3.6, D-PRL-01..03; SDD 3.7, D-DSC-03,
//! D-DSC-04, D-DSC-05; SDD 3.5, D-PXY-05).
//!
//! Registered into the HTTP service's registry when the L2 tunnels start, so a frontend without
//! L2 exposes none of them (D-PXY-13); the discovery series only with a discovery seed. Labels
//! are bounded: `event` takes the twelve `RelayStats` fields, the `state` of
//! `l2_stargate_replicas` the four `MemberState` kinds and its `refusal` pool-link's seven
//! refusal codes (with `state="not_member"` only; empty otherwise), the `state` of `l2_tunnels`
//! the ten tunnel states, `status` the six `DiscoveryStatus` kinds; no series carries a Stargate
//! ID, a region or a model.
//!
//! SDD 5, D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): an operator reads `l2_stargate_replicas` into the
//! status conditions of the pool's owner resource, and a refused announcement into its reason:
//! the series are `{state="joining",refusal=""}`, `{state="member",refusal=""}`,
//! `{state="unresponsive",refusal=""}` and `{state="not_member",refusal="<code>"}` for each code
//! of pool-link's `control::REFUSAL_CODES` (`pool_withdrawn`, `not_authorized`,
//! `routing_key_conflict`, `stale_incarnation`, `registration_conflict`, `invalid_announcement`,
//! `other`): ten series, all present from the start at zero. An empty label is the same as no
//! label to Prometheus, so a query by `state` alone is unchanged; `sum by (state)` counts every
//! not-member replica whatever its refusal. Compatibility: before the `refusal` label each state
//! had one series, so a consumer that reads a state's count from one sample must now sum the
//! samples of that state (the Dynamo operator's `ParseMembership` keeps the last sample of a
//! state, and needs that change). A Stargate replica that refuses the tunnel handshake counts as
//! `not_member` with its refusal code from the refused attempt on (for example `not_authorized`
//! for `authentication failed`, a pool token it does not accept; a NACK can also read
//! `stale_incarnation`, `routing_key_conflict`, `registration_conflict`, `invalid_announcement`
//! or `other`). With a discovery seed, the seed counts as one `not_member` with
//! `not_authorized` while it refuses the pool's token and no replica is listed (pool-link's
//! `discovery::SEED_STATUS_KEY`): this is then the only series that says why. Once a replica is
//! listed the seed counts no more, so coverage counts Stargate replicas only. A transient failure
//! (dial, TLS, timeout, a seed outage) counts nowhere.
//!
//! SDD 3.6, D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): the withdrawal, so an
//! operator sees when every replica has seen a deletion, and which replicas withdrew because a
//! Stargate replica refused them: `l2_withdrawn{cause}` is 1 for the current cause, `deleted` (the
//! replica read the declaration's deletion and sent `withdraw`), `refused` (a Stargate replica
//! refused the announcement with `pool withdrawn`; the role withdrew on its own) or `undeclared`
//! (no declaration file yet), and 0 for the others; all three are 0 while the pool is not
//! withdrawn. `l2_withdrawn_generation` is the withdrawn generation (a creation time in Unix
//! milliseconds, exact in a float64), 0 while not withdrawn; withdrawn without a generation is
//! `l2_withdrawn{cause=...} == 1` with `l2_withdrawn_generation == 0`.
//!
//! | Metric | Type | Labels | Meaning |
//! |---|---|---|---|
//! | `dynamo_frontend_l2_relay_events_total` | counter | `event` | Relay-role events since start (`RelayRole::stats`) |
//! | `dynamo_frontend_l2_stargate_replicas` | gauge | `state`, `refusal` | Stargate replicas by what they make of this replica (`RelayRole::status`), and why not a member (`MemberState::refusal_code`) |
//! | `dynamo_frontend_l2_withdrawn` | gauge | `cause` | 1 for why the pool is withdrawn on this replica (`RelayRole::withdrawal`), 0 for the other causes; all 0 while not withdrawn |
//! | `dynamo_frontend_l2_withdrawn_generation` | gauge | none | The generation the pool is withdrawn at; 0 while not withdrawn, or withdrawn without a generation |
//! | `dynamo_frontend_l2_tunnels` | gauge | `state` | Tunnels by state (`TunnelSet::status`; with `--l2-seed`, the one tunnel's status) |
//! | `dynamo_frontend_l2_discovery_status` | gauge | `status` | 1 for where the follower stands (`Discovery::status`), 0 for the rest |
//! | `dynamo_frontend_l2_discovery_listed_replicas` | gauge | none | Replicas in the followed list (`Discovery::list`) |
//!
//! All are read at scrape time; nothing is updated on the request path.

use dynamo_metrics::prometheus_names::{frontend_service, labels, name_prefix};
use dynamo_pool_link::client::ReplicaStatus;
use dynamo_pool_link::control::{
    MemberState, REFUSAL_CODES, RelayRole, RelayStats, Withdrawal, WithdrawalCause,
};
use dynamo_pool_link::discovery::{DiscoveryStatus, TunnelState};
use prometheus::core::{Collector, Desc};
use prometheus::proto::MetricFamily;
use prometheus::{IntCounterVec, IntGauge, IntGaugeVec, Opts, Registry};

use super::start::L2Links;

/// The `event` label values, one per `RelayStats` field, in its order. `drain` counts Stargate's
/// `drain` frames (`RelayStats::drains_received`, D-SG-23).
pub const RELAY_EVENTS: [&str; 12] = [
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
    "drain",
];

/// The `state` label values, one per `MemberState` kind.
pub const MEMBER_STATES: [&str; 4] = ["joining", "member", "not_member", "unresponsive"];

/// The `cause` label values, one per `WithdrawalCause`.
pub const WITHDRAWAL_CAUSES: [&str; 3] = ["deleted", "refused", "undeclared"];

fn cause_label(cause: WithdrawalCause) -> &'static str {
    match cause {
        WithdrawalCause::Deleted => "deleted",
        WithdrawalCause::Refused => "refused",
        WithdrawalCause::Undeclared => "undeclared",
    }
}

/// The `l2_withdrawn_generation` value: the withdrawn generation, 0 when there is none.
fn withdrawn_generation(withdrawal: Option<&Withdrawal>) -> i64 {
    withdrawal
        .and_then(|withdrawal| withdrawal.generation)
        .map_or(0, |generation| {
            i64::try_from(generation).unwrap_or(i64::MAX)
        })
}

/// The `state` value whose series carry a `refusal` code; every other state's is empty.
const NOT_MEMBER: &str = "not_member";

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the bounded (state, refusal) pairs, every one exported.
/// Every `(state, refusal)` pair of `l2_stargate_replicas`: each state but `not_member` with an
/// empty refusal, and `not_member` with each of pool-link's [`REFUSAL_CODES`].
fn member_series() -> impl Iterator<Item = (&'static str, &'static str)> {
    MEMBER_STATES
        .into_iter()
        .filter(|state| *state != NOT_MEMBER)
        .map(|state| (state, ""))
        .chain(REFUSAL_CODES.iter().map(|code| (NOT_MEMBER, *code)))
}

/// The `(state, refusal)` pair of one Stargate replica's view of this replica.
fn member_labels(state: &MemberState) -> (&'static str, &'static str) {
    (state_label(state), state.refusal_code().unwrap_or(""))
}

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
        stats.drains_received,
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
    withdrawn: IntGaugeVec,
    withdrawn_generation: IntGauge,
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
                "Stargate replicas by what they make of this L2 pool proxy replica, and why not a \
                 member",
            ),
            &[labels::L2_MEMBER_STATE, labels::L2_REFUSAL],
        )?;
        let withdrawn = IntGaugeVec::new(
            Opts::new(
                metric_name(frontend_service::L2_WITHDRAWN),
                "Why the L2 pool is withdrawn on this pool proxy replica: 1 for the current cause, \
                 0 for the others; all 0 while it is not withdrawn",
            ),
            &[labels::L2_WITHDRAWAL_CAUSE],
        )?;
        let withdrawn_generation = IntGauge::new(
            metric_name(frontend_service::L2_WITHDRAWN_GENERATION),
            "The declaration generation the L2 pool is withdrawn at on this pool proxy replica; 0 \
             while it is not withdrawn, or withdrawn without a generation",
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
        for (state, refusal) in member_series() {
            replicas.with_label_values(&[state, refusal]);
        }
        for state in TUNNEL_STATES {
            tunnels.with_label_values(&[state]);
        }
        for cause in WITHDRAWAL_CAUSES {
            withdrawn.with_label_values(&[cause]);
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
            withdrawn,
            withdrawn_generation,
            tunnels,
            discovery,
        })
    }

    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.events.desc();
        descs.extend(self.replicas.desc());
        descs.extend(self.withdrawn.desc());
        descs.extend(self.withdrawn_generation.desc());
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
        families.extend(self.withdrawn.collect());
        families.extend(self.withdrawn_generation.collect());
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
        for (state, refusal) in member_series() {
            let count = status
                .values()
                .filter(|member| member_labels(member) == (state, refusal))
                .count();
            families
                .replicas
                .with_label_values(&[state, refusal])
                .set(gauge_count(count));
        }
        // D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): the withdrawal.
        let withdrawal = self.role.withdrawal();
        let cause = withdrawal.map(|withdrawal| cause_label(withdrawal.cause));
        for value in WITHDRAWAL_CAUSES {
            families
                .withdrawn
                .with_label_values(&[value])
                .set(i64::from(cause == Some(value)));
        }
        families
            .withdrawn_generation
            .set(withdrawn_generation(withdrawal.as_ref()));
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

    // D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): every member state maps into the ten exported
    // (state, refusal) pairs; a refusal is only ever on `not_member`.
    #[test]
    fn member_states_map_into_the_bounded_series() {
        let series: Vec<_> = member_series().collect();
        assert_eq!(series.len(), 10);
        for (state, labels) in [
            (MemberState::Joining, ("joining", "")),
            (MemberState::Member, ("member", "")),
            (MemberState::Unresponsive, ("unresponsive", "")),
            (
                MemberState::NotMember {
                    reason: "pool withdrawn at generation 7".to_owned(),
                },
                ("not_member", "pool_withdrawn"),
            ),
            (
                MemberState::NotMember {
                    reason: "identity lacks the publish right".to_owned(),
                },
                ("not_member", "not_authorized"),
            ),
            (
                MemberState::NotMember {
                    reason: "Stargate is going away".to_owned(),
                },
                ("not_member", "other"),
            ),
        ] {
            assert_eq!(member_labels(&state), labels);
            assert!(series.contains(&labels), "{labels:?}");
        }
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-DEP-12 (SRD MDL-16, OBS-11): every cause has its label;
    // the generation is 0 without one, and saturates past `i64::MAX`.
    #[test]
    fn withdrawals_map_into_the_bounded_series() {
        for (cause, label) in [
            (WithdrawalCause::Deleted, "deleted"),
            (WithdrawalCause::Refused, "refused"),
            (WithdrawalCause::Undeclared, "undeclared"),
        ] {
            assert_eq!(cause_label(cause), label);
            assert!(WITHDRAWAL_CAUSES.contains(&label));
        }
        let at = |generation| Withdrawal {
            cause: WithdrawalCause::Deleted,
            generation,
        };
        assert_eq!(withdrawn_generation(None), 0);
        assert_eq!(withdrawn_generation(Some(&at(None))), 0);
        assert_eq!(
            withdrawn_generation(Some(&at(Some(1_796_083_200_000)))),
            1_796_083_200_000
        );
        assert_eq!(withdrawn_generation(Some(&at(Some(u64::MAX)))), i64::MAX);
    }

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
