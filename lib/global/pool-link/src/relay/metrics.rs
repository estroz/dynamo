// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay's metric names and label values, so the Dynamo relay and the Pylon relay export the
//! same series and the operators read one set (SDD 5, D-DEP-12; SDD 3.7, D-DSC-05; SDD 4.6;
//! SRD MDL-16, MDL-02, OBS-11, DSC-05).
//!
//! pool-link registers nothing (it has no metrics dependency, D-PXY-13); each relay binary
//! registers these names in its own registry and reads the values from the [`crate::relay::Relay`]
//! and the tunnel set at scrape time. Labels are bounded: no series carries a Stargate ID, a
//! region, a proxy replica or a model.
//!
//! | Metric | Type | Labels | Value |
//! |---|---|---|---|
//! | [`STARGATE_REPLICAS`] | gauge | `state` ([`MEMBER_STATES`]), `refusal` (`crate::control::REFUSAL_CODES` with `not_member`, else empty) | Stargate replicas by what they make of this relay replica (`Relay::status`, `MemberState::refusal_code`); every series present from the start at zero |
//! | [`EVENTS_TOTAL`] | counter | `event` ([`RELAY_EVENTS`]) | `Relay::stats`, one series per field |
//! | [`DROPPED_ENTRIES_TOTAL`] | counter | none | `RelayStats::dropped_entries`: pool state entries dropped because they did not fit a control frame (logged at `error`; should stay 0) |
//! | [`WITHDRAWN`] | gauge | `cause` (`deleted`, `refused`, `undeclared`) | 1 for the current cause (`Relay::withdrawal`, `WithdrawalCause::label`), 0 for the others; all 0 while not withdrawn |
//! | [`WITHDRAWN_GENERATION`] | gauge | none | The withdrawn generation, 0 while not withdrawn or withdrawn without one |
//! | [`READY`] | gauge | none | 1 once the relay is ready (`Relay::has_joined` and a declaration read), else 0 |
//! | [`PROXIES`] | gauge | `state` ([`PROXY_STATES`]) | The feed's coverage (`Relay::proxy_coverage`): `expected` (roster size, 0 while unknown), `connected`, `fresh` |
//! | [`ROSTER_KNOWN`] | gauge | none | 1 once the roster is known |
//! | [`TUNNELS`] | gauge | `state` | Tunnels by state (`crate::discovery::TunnelSet::status`), as the proxies exported them |
//! | [`DISCOVERY_STATUS`] | gauge | `status` | 1 for where the replica-list follower stands, 0 for the rest |
//! | [`DISCOVERY_LISTED_REPLICAS`] | gauge | none | Replicas in the followed list |
//!
//! Compatibility: the series of [`STARGATE_REPLICAS`], [`EVENTS_TOTAL`], [`WITHDRAWN`],
//! [`WITHDRAWN_GENERATION`], [`TUNNELS`] and the discovery ones mean what the Dynamo frontend's
//! `dynamo_frontend_l2_*` series meant while the frontend ran the relay role; an operator that
//! read those from the frontend reads these from the relay's pods (D-DEP-12). The events changed
//! with the wire: `pool_state`, `full_state` and `joined` replace `state_update`.

/// Stargate replicas by membership state and refusal code.
pub const STARGATE_REPLICAS: &str = "l2_relay_stargate_replicas";
/// Relay events since start.
pub const EVENTS_TOTAL: &str = "l2_relay_events_total";
/// Pool state entries dropped because they did not fit a control frame.
pub const DROPPED_ENTRIES_TOTAL: &str = "l2_relay_dropped_entries_total";
/// Why the pool is withdrawn on this relay replica.
pub const WITHDRAWN: &str = "l2_relay_withdrawn";
/// The generation the pool is withdrawn at.
pub const WITHDRAWN_GENERATION: &str = "l2_relay_withdrawn_generation";
/// Whether the relay replica is ready (D-PRL-09).
pub const READY: &str = "l2_relay_ready";
/// The feed's coverage of the roster.
pub const PROXIES: &str = "l2_relay_proxies";
/// Whether the roster is known.
pub const ROSTER_KNOWN: &str = "l2_relay_roster_known";
/// Tunnels to Stargate replicas by state.
pub const TUNNELS: &str = "l2_relay_tunnels";
/// Where the replica-list follower stands.
pub const DISCOVERY_STATUS: &str = "l2_relay_discovery_status";
/// Replicas in the followed list.
pub const DISCOVERY_LISTED_REPLICAS: &str = "l2_relay_discovery_listed_replicas";

/// The `state` values of [`STARGATE_REPLICAS`], one per `MemberState` kind.
pub const MEMBER_STATES: [&str; 4] = ["joining", "member", "not_member", "unresponsive"];

/// The `state` values of [`PROXIES`].
pub const PROXY_STATES: [&str; 3] = ["expected", "connected", "fresh"];

/// The `event` values of [`EVENTS_TOTAL`], one per `RelayStats` field, in its order.
pub const RELAY_EVENTS: [&str; 15] = [
    "session",
    "hello",
    "pool_state",
    "heartbeat",
    "full_state",
    "joined",
    "token_refresh",
    "withdraw",
    "rejection",
    "reannouncement",
    "hello_retry",
    "unresponsive",
    "go_away",
    "drain",
    "feed_report",
];

/// The `state` label of a [`crate::relay::MemberState`].
pub fn member_state_label(state: &crate::relay::MemberState) -> &'static str {
    use crate::relay::MemberState;
    match state {
        MemberState::Joining => MEMBER_STATES[0],
        MemberState::Member => MEMBER_STATES[1],
        MemberState::NotMember { .. } => MEMBER_STATES[2],
        MemberState::Unresponsive => MEMBER_STATES[3],
    }
}

/// The values of [`EVENTS_TOTAL`], in the order of [`RELAY_EVENTS`].
pub fn relay_event_values(stats: &crate::relay::RelayStats) -> [u64; 15] {
    [
        stats.sessions,
        stats.hellos,
        stats.pool_states,
        stats.heartbeats,
        stats.full_states,
        stats.joined,
        stats.token_refreshes,
        stats.withdraws,
        stats.rejections,
        stats.reannouncements,
        stats.hello_retries,
        stats.unresponsive,
        stats.go_aways,
        stats.drains_received,
        stats.feed_reports,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relay::{MemberState, RelayStats};

    // D-DEP-12 (SRD MDL-16, OBS-11): one label per state and per event, in a fixed order; the
    // names are the contract the operators read.
    #[test]
    fn labels_are_bounded_and_ordered() {
        assert_eq!(member_state_label(&MemberState::Joining), "joining");
        assert_eq!(member_state_label(&MemberState::Member), "member");
        assert_eq!(
            member_state_label(&MemberState::NotMember {
                reason: String::new()
            }),
            "not_member"
        );
        assert_eq!(
            member_state_label(&MemberState::Unresponsive),
            "unresponsive"
        );
        let stats = RelayStats {
            sessions: 1,
            feed_reports: 15,
            ..RelayStats::default()
        };
        let values = relay_event_values(&stats);
        assert_eq!(values[0], 1);
        assert_eq!(values[14], 15);
        assert_eq!(STARGATE_REPLICAS, "l2_relay_stargate_replicas");
    }
}
