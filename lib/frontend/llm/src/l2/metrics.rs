// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The tunnels, the replica-list follower, the accounting feed and the tunnel handler's refusals
//! as Prometheus metrics (SDD 4.6, D-OBS-04; SDD 3.5, D-PXY-01, D-PXY-03, D-PXY-05, D-PXY-15;
//! SDD 3.2, D-SG-03; SDD 3.7, D-DSC-03, D-DSC-04; SDD 5, D-DEP-12). SRD OBS-04, OBS-11, MDL-16,
//! PXY-04, PXY-07, ING-09.
//!
//! Registered into the HTTP service's registry when the L2 tunnels start, so a frontend without
//! L2 exposes none of them (D-PXY-13); the discovery series only with a discovery seed, the feed
//! series only with a feed. Labels are bounded: the `state` of `l2_stargate_replicas` takes four
//! values and its `refusal` pool-link's seven refusal codes (with `state="not_member"` only;
//! empty otherwise), the `state` of `l2_tunnels` the ten tunnel states, `status` the six
//! `DiscoveryStatus` kinds, the feed's `event` five values, the refusals' `reason` pool-link's
//! ten retry reasons and their `status` the few statuses the frontend refuses with (six series
//! in practice); no series carries a Stargate ID, a region, a relay replica or a model.
//!
//! Since the separate relay (SDD 0.68, D-PRL-09, D-DEP-12) membership, refusals of the pool's
//! announcement and withdrawal are the pool relay's (`l2_relay_*`, pool-link `relay::metrics`,
//! exported by the relay's pods), and the frontend's `dynamo_frontend_l2_relay_events_total`,
//! `dynamo_frontend_l2_withdrawn` and `dynamo_frontend_l2_withdrawn_generation` are gone.
//! `l2_stargate_replicas` stays with its series and labels, and now reports serving
//! connectivity only (D-DEP-12): what each Stargate replica made of this replica's tunnel.
//!
//! | Metric | Type | Labels | Meaning |
//! |---|---|---|---|
//! | `dynamo_frontend_l2_stargate_replicas` | gauge | `state`, `refusal` | Stargate replicas by this replica's tunnel to them: `member` (connected: Stargate accepted the handshake), `joining` (dialing or handshaking), `not_member` with the refusal code when Stargate refused the handshake (for example `not_authorized` for a pool token it does not accept), `unresponsive` (always 0 now, kept for the label set). With a discovery seed that refuses the pool's token while no replica is listed, the seed counts as one `not_member`. A transient failure (dial, TLS, timeout, a seed outage) counts nowhere |
//! | `dynamo_frontend_l2_tunnels` | gauge | `state` | Tunnels by state (`TunnelSet::status`; with `--l2-seed`, the one tunnel's status) |
//! | `dynamo_frontend_l2_discovery_status` | gauge | `status` | 1 for where the follower stands (`Discovery::status`), 0 for the rest |
//! | `dynamo_frontend_l2_discovery_listed_replicas` | gauge | none | Replicas in the followed list (`Discovery::list`) |
//! | `dynamo_frontend_l2_feed_connections` | gauge | none | Pool relay connections to the feed port open now |
//! | `dynamo_frontend_l2_feed_events_total` | counter | `event` | Feed events since start (`FeedServer::stats`): `accepted` and `refused` relay connections, `report` (whole accounting sent), `heartbeat` (time-only reports), `token_expiry` (connections ended when the relay's token expired) |
//! | `dynamo_frontend_l2_refusals_total` | counter | `reason`, `status` | Refusals the tunnel handler sent to Stargate since start ([`TunnelRefusals`]): `draining` 503, `upstream_unavailable` 503 and 504 (a worker side timeout), `model_generation_unavailable` 503 (a declared model missing on this replica), `upstream_overloaded` at the overload status, `queue_deadline` 429 (the frontend's own queue deadline) and 504 (Stargate's deadline passed, D-SG-03), `upstream_model_unregistered` 404 |
//!
//! All are read at scrape time. Only the refusal counts are written on the request path, by the
//! tunnel handler when it refuses; a served request writes nothing here.

use dynamo_metrics::prometheus_names::{frontend_service, labels, name_prefix};
use dynamo_pool_link::client::ReplicaStatus;
use dynamo_pool_link::control::{REFUSAL_CODES, REFUSAL_OTHER, refusal_code};
use dynamo_pool_link::discovery::{DiscoveryStatus, TunnelState};
use dynamo_pool_link::feed::{FeedServer, FeedServerStats};
use prometheus::core::{Collector, Desc};
use prometheus::proto::MetricFamily;
use prometheus::{IntCounterVec, IntGauge, IntGaugeVec, Opts, Registry};

use super::start::L2Links;
use crate::http::service::l2_tunnel::TunnelRefusals;

/// The `state` label values of `l2_stargate_replicas`.
pub const MEMBER_STATES: [&str; 4] = ["joining", "member", "not_member", "unresponsive"];

/// The `state` value whose series carry a `refusal` code; every other state's is empty.
const NOT_MEMBER: &str = "not_member";

/// How pool-link words a refused tunnel handshake (`TunnelError::Rejected`) in a retrying
/// tunnel's status; the rest is Stargate's reason.
const HANDSHAKE_REJECTED: &str = "Stargate rejected the tunnel handshake: ";

/// The `event` label values of `l2_feed_events_total`, one per counted `FeedServerStats` field.
pub const FEED_EVENTS: [&str; 5] = ["accepted", "refused", "report", "heartbeat", "token_expiry"];

fn feed_event_counts(stats: &FeedServerStats) -> [u64; FEED_EVENTS.len()] {
    [
        stats.accepted,
        stats.refused,
        stats.reports,
        stats.heartbeats,
        stats.token_expiries,
    ]
}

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

// D-DEP-12 (SRD MDL-16, OBS-11), D-PXY-01 (SRD PXY-01): serving connectivity, from the tunnel.
/// The `(state, refusal)` pair one tunnel counts under, if any.
fn tunnel_member_labels(state: &TunnelState) -> Option<(&'static str, &'static str)> {
    match state {
        TunnelState::Running(ReplicaStatus::Connected(_)) => Some(("member", "")),
        TunnelState::Running(ReplicaStatus::Idle | ReplicaStatus::Connecting { .. }) => {
            Some(("joining", ""))
        }
        TunnelState::Running(ReplicaStatus::Retrying { error, .. }) => error
            .strip_prefix(HANDSHAKE_REJECTED)
            .map(|reason| (NOT_MEMBER, refusal_code(reason))),
        _ => None,
    }
}

// D-DEP-12 (SRD MDL-16, OBS-11), D-SEC-05 (SRD PSA-09): the seed's refusal of the pool's
// credentials, as a refusal code.
/// The refusal code of a seed that refuses the pool: any `Refused`, and an `Unavailable` whose
/// reason is a credential refusal (the seed's `UNAUTHENTICATED`, read as `not_authorized`); `None`
/// for a transient failure.
fn seed_refusal(status: &DiscoveryStatus) -> Option<&'static str> {
    match status {
        DiscoveryStatus::Refused { reason, .. } => Some(refusal_code(reason)),
        DiscoveryStatus::Unavailable { reason, .. } => {
            Some(refusal_code(reason)).filter(|code| *code != REFUSAL_OTHER)
        }
        _ => None,
    }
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

/// The feed's series, present only with a feed.
struct FeedMetrics {
    connections: IntGauge,
    events: IntCounterVec,
}

/// Every series of the collector, each at zero.
struct Families {
    replicas: IntGaugeVec,
    tunnels: IntGaugeVec,
    refusals: IntCounterVec,
    discovery: Option<DiscoveryMetrics>,
    feed: Option<FeedMetrics>,
}

impl Families {
    /// Every family, with every series at zero; the discovery ones only `with_discovery`, the
    /// feed ones only `with_feed`.
    fn new(with_discovery: bool, with_feed: bool) -> prometheus::Result<Self> {
        let replicas = IntGaugeVec::new(
            Opts::new(
                metric_name(frontend_service::L2_STARGATE_REPLICAS),
                "Stargate replicas by this L2 pool proxy replica's tunnel to them, and why the \
                 handshake was refused",
            ),
            &[labels::L2_MEMBER_STATE, labels::L2_REFUSAL],
        )?;
        let tunnels = IntGaugeVec::new(
            Opts::new(
                metric_name(frontend_service::L2_TUNNELS),
                "L2 tunnels to Stargate replicas by state",
            ),
            &[labels::L2_TUNNEL_STATE],
        )?;
        for (state, refusal) in member_series() {
            replicas.with_label_values(&[state, refusal]);
        }
        for state in TUNNEL_STATES {
            tunnels.with_label_values(&[state]);
        }
        // D-PXY-03 (SRD PXY-04), D-SG-03 (SRD ING-09): the handler's refusals; its series are
        // the counts' own (seeded at zero by the handler), added at scrape time.
        let refusals = IntCounterVec::new(
            Opts::new(
                metric_name(frontend_service::L2_REFUSALS_TOTAL),
                "Refusals this L2 pool proxy replica sent to Stargate over its tunnels, by retry \
                 reason and HTTP status",
            ),
            &[labels::L2_RETRY_REASON, labels::L2_REFUSAL_STATUS],
        )?;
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
        let feed = if with_feed {
            let connections = IntGauge::new(
                metric_name(frontend_service::L2_FEED_CONNECTIONS),
                "Pool relay connections to this L2 pool proxy's accounting feed open now",
            )?;
            let events = IntCounterVec::new(
                Opts::new(
                    metric_name(frontend_service::L2_FEED_EVENTS_TOTAL),
                    "L2 accounting feed events since start",
                ),
                &[labels::L2_EVENT],
            )?;
            for event in FEED_EVENTS {
                events.with_label_values(&[event]);
            }
            Some(FeedMetrics {
                connections,
                events,
            })
        } else {
            None
        };
        Ok(Self {
            replicas,
            tunnels,
            refusals,
            discovery,
            feed,
        })
    }

    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.replicas.desc();
        descs.extend(self.tunnels.desc());
        descs.extend(self.refusals.desc());
        if let Some(discovery) = &self.discovery {
            descs.extend(discovery.status.desc());
            descs.extend(discovery.listed.desc());
        }
        if let Some(feed) = &self.feed {
            descs.extend(feed.connections.desc());
            descs.extend(feed.events.desc());
        }
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let mut families = self.replicas.collect();
        families.extend(self.tunnels.collect());
        families.extend(self.refusals.collect());
        if let Some(discovery) = &self.discovery {
            families.extend(discovery.status.collect());
            families.extend(discovery.listed.collect());
        }
        if let Some(feed) = &self.feed {
            families.extend(feed.connections.collect());
            families.extend(feed.events.collect());
        }
        families
    }
}

// D-PXY-01 (SRD PXY-01), D-PXY-05 (SRD PXY-08), D-DSC-03 (SRD PRL-05), D-DSC-04 (SRD DSC-09),
// D-PXY-15 (SRD PXY-07), D-PXY-03 (SRD PXY-04, OVL-03): the tunnels', the follower's, the feed's
// and the tunnel handler's state, observable.
/// Prometheus collector reading the [`L2Links`], the feed and the tunnel handler's
/// [`TunnelRefusals`] at scrape time.
///
/// Every scrape builds its families afresh, so the collector keeps no state of its own:
/// concurrent scrapes cannot add an increment twice, and a counter always equals its source's.
pub struct L2Metrics {
    links: L2Links,
    feed: Option<FeedServer>,
    refusals: TunnelRefusals,
    /// The families' descriptions, for registration.
    template: Families,
}

impl std::fmt::Debug for L2Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Metrics").finish_non_exhaustive()
    }
}

impl L2Metrics {
    /// A collector for `links`, `feed` and the tunnel handler's `refusals`
    /// (`FrontendTunnelHandler::refusals`); every series exists, at zero, from the start (the
    /// discovery series only when `links` follows a replica list, the feed series only with a
    /// feed, the refusal series those the handler seeded).
    pub fn new(
        links: L2Links,
        feed: Option<FeedServer>,
        refusals: TunnelRefusals,
    ) -> prometheus::Result<Self> {
        let template = Families::new(links.discovery().is_some(), feed.is_some())?;
        Ok(Self {
            links,
            feed,
            refusals,
            template,
        })
    }

    /// Registers a collector for `links`, `feed` and `refusals` into `registry`.
    pub fn register(
        registry: &Registry,
        links: L2Links,
        feed: Option<FeedServer>,
        refusals: TunnelRefusals,
    ) -> prometheus::Result<()> {
        registry.register(Box::new(Self::new(links, feed, refusals)?))
    }

    /// This scrape's families.
    fn scrape(&self) -> prometheus::Result<Families> {
        let families = Families::new(self.template.discovery.is_some(), self.feed.is_some())?;
        let tunnels = self.links.tunnels();
        let mut members: Vec<(&str, &str)> =
            tunnels.values().filter_map(tunnel_member_labels).collect();
        // D-DEP-12 (SRD MDL-16, OBS-11): a seed that refuses the pool while no replica is listed
        // is the only series that says why.
        if let Some(discovery) = self.links.discovery()
            && tunnels.is_empty()
            && let Some(code) = seed_refusal(&discovery.status())
        {
            members.push((NOT_MEMBER, code));
        }
        for (state, refusal) in member_series() {
            let count = members
                .iter()
                .filter(|labels| **labels == (state, refusal))
                .count();
            families
                .replicas
                .with_label_values(&[state, refusal])
                .set(gauge_count(count));
        }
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
        for (reason, status, count) in self.refusals.counts() {
            families
                .refusals
                .with_label_values(&[reason, &status.to_string()])
                .inc_by(count);
        }
        if let (Some(metrics), Some(feed)) = (&families.feed, &self.feed) {
            let stats = feed.stats();
            metrics
                .connections
                .set(i64::try_from(stats.open_connections).unwrap_or(i64::MAX));
            for (event, count) in FEED_EVENTS.into_iter().zip(feed_event_counts(&stats)) {
                metrics.events.with_label_values(&[event]).inc_by(count);
            }
        }
        Ok(families)
    }
}

impl Collector for L2Metrics {
    fn desc(&self) -> Vec<&Desc> {
        self.template.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        match self.scrape() {
            Ok(families) => families.collect(),
            Err(error) => {
                tracing::warn!(%error, "L2 metrics not collected");
                Vec::new()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    // D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): every tunnel state maps into the ten exported
    // (state, refusal) pairs; a refusal is only ever on `not_member`, from a refused handshake.
    #[test]
    fn tunnel_states_map_into_the_bounded_member_series() {
        let series: Vec<_> = member_series().collect();
        assert_eq!(series.len(), 10);
        let retrying = |error: &str| {
            TunnelState::Running(ReplicaStatus::Retrying {
                attempt: 1,
                retry_in: Duration::from_secs(1),
                error: error.to_owned(),
            })
        };
        for (state, labels) in [
            (
                TunnelState::Running(ReplicaStatus::Idle),
                Some(("joining", "")),
            ),
            (
                TunnelState::Running(ReplicaStatus::Connecting { attempt: 2 }),
                Some(("joining", "")),
            ),
            (
                retrying("Stargate rejected the tunnel handshake: authentication failed"),
                Some(("not_member", "not_authorized")),
            ),
            (
                retrying("Stargate rejected the tunnel handshake: something else"),
                Some(("not_member", "other")),
            ),
            (retrying("connecting to x timed out after 8000 ms"), None),
            (TunnelState::Stopping, None),
        ] {
            assert_eq!(tunnel_member_labels(&state), labels, "{state:?}");
            if let Some(labels) = labels {
                assert!(series.contains(&labels), "{labels:?}");
            }
        }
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

    // D-DEP-12 (SRD MDL-16, OBS-11): a seed's credential refusal counts, a transient failure
    // does not.
    #[test]
    fn seed_refusals_are_told_from_outages() {
        let unavailable = |reason: &str| DiscoveryStatus::Unavailable {
            attempt: 1,
            retry_in: Duration::from_secs(1),
            reason: reason.to_owned(),
        };
        assert_eq!(
            seed_refusal(&unavailable("the pool token was not accepted: expired")),
            Some("not_authorized")
        );
        assert_eq!(seed_refusal(&unavailable("connection refused")), None);
        assert_eq!(
            seed_refusal(&DiscoveryStatus::Refused {
                attempt: 1,
                retry_in: Duration::from_secs(1),
                reason: "unimplemented".to_owned(),
            }),
            Some("other")
        );
        assert_eq!(seed_refusal(&DiscoveryStatus::Live { version: 2 }), None);
    }

    // D-PXY-15 (SRD PXY-07): one feed event per counter, in order.
    #[test]
    fn feed_events_follow_the_server_counters() {
        let stats = FeedServerStats {
            accepted: 1,
            refused: 2,
            reports: 3,
            heartbeats: 4,
            token_expiries: 5,
            open_connections: 6,
        };
        assert_eq!(feed_event_counts(&stats), [1, 2, 3, 4, 5]);
    }
}
