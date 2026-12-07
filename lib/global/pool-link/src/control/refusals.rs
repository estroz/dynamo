// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded codes for why a Stargate replica does not count this replica a member, for status
//! reporting (SDD 5, D-DEP-12; SDD 3.6, D-PRL-01, D-PRL-02).
//!
//! Stargate refuses an announcement with a free-text reason, which the relay keeps in
//! `MemberState::NotMember { reason }`. An operator reports a refused declaration on its owner's
//! resource (D-DEP-12) by reading the pool proxies' membership metrics, so each proxy exports the
//! reason as one of a few stable codes ([`REFUSAL_CODES`]) instead of the text, which keeps the
//! label bounded.
//!
//! Implements SDD 5, D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): the refusal as a bounded code label.
//! The codes come from the reasons Stargate sends on the control stream (nvcf l2-sdd-poc
//! 132fc11af, `src/libraries/rust/stargate/crates/stargate/src/`: `tunnel/reverse/control.rs`
//! `on_hello`, `join` and `on_state_update`; `routing_state/pool_view.rs` `AdmitRefusal`;
//! `routing_state/registration.rs`, which `join` reaches through the control-stream
//! registration), from pool-link's own `names::UnknownBackendKind` (Stargate parses the backend
//! kind with pool-link's `BackendKind`), and from the relay's own reasons (`control/session.rs`).
//! Refusals without a control stream map the same way: the tunnel handshake's NACK (nvcf
//! l2-sdd-poc 73a983941, `tunnel/reverse/handshake.rs`: `authentication failed` for a pool token
//! Stargate does not accept, and the reasons below; `crate::client::ControlStreamHook::refused`)
//! and the replica-list seed's credential refusals (`UNAUTHENTICATED`, `PERMISSION_DENIED`;
//! `crate::discovery`). They are matched by prefix, as the relay already sorts permanent from
//! transient refusals; every permanent refusal has a code of its own (tested), so `other` never
//! hides a configuration error the relay knows:
//!
//! | Code | The reason starts with | What to fix |
//! |---|---|---|
//! | `pool_withdrawn` | `pool withdrawn` (Stargate: `at generation N`, `without a generation after this replica started`; the relay: its own answered `withdraw`) | nothing: the declaration was deleted (D-PRL-02); a recreated one, at a higher generation, rejoins |
//! | `not_authorized` | `identity lacks the publish right`; handshake: `authentication failed` (the pool token is not accepted, for example a namespace the issuer registry does not bind), `unauthorized inference_server_id` (v1 path); seed: `the pool token was not accepted`, `the pool identity may not read the replica list` | the pool identity, its token or its rights (D-SEC-05) |
//! | `routing_key_conflict` | `routing key is not the one declared for this pool` (permanent), `pool is a member under another routing key` (transient, a rollout that changes the key); handshake: `routing key mismatch` (v1 path) | the declared routing key, or wait for the rollout (D-SEC-07) |
//! | `stale_incarnation` | `stale incarnation` (announcement or handshake) | nothing: a newer process of this replica is known (D-SG-08) |
//! | `registration_conflict` | `pool already registers over the`; handshake: `pool registers over the registration stream` (transient: the pool also uses the legacy registration stream) | the migration off the registration stream (D-SG-30) |
//! | `invalid_announcement` | `poolHello replica_id and incarnation must match the handshake`, `unknown backend kind`; handshake: `protocol violation: v2 handshake` (no replica ID, incarnation 0), `empty inference_server_id` | the proxy build, or the declared backend kind |
//! | `other` | anything else: a transient refusal (`membership ended while joining`, `inference_server_id ... is already registered`; handshake: `duplicate connection`), `not a member`, the stream's end (`Stargate is going away`, `Stargate ended the control stream`, a read or write failure), or the relay's `no pool declaration` (a stream opened before the role's first declaration) | nothing, or see the proxy's log |
//!
//! The registration stream's refusals (`routing_state/mod.rs`: `pool withdrawn at generation N`,
//! `pool withdrawn without a generation`, `pool already registers over the control stream`)
//! never reach a control stream, but share these prefixes and map the same way.
//!
//! Design note (D-DEP-12): the SDD names no code set; this one is derived from Stargate's
//! messages, not from its types, because the relay sees only the text. Stargate never refuses a
//! state update for an unknown model (it ignores entries for models the replica did not
//! announce), so there is no such code. A message Stargate adds later falls into `other` until
//! this table learns it, so the set never grows unbounded; a code added here is a new label value
//! for every consumer, so add one only with the metrics documentation.

/// A reason that starts with `pool withdrawn`: the pool's declaration was deleted, by this replica
/// or a sibling (D-PRL-02).
pub const REFUSAL_POOL_WITHDRAWN: &str = "pool_withdrawn";
/// The refusal of an identity without the publish right (D-SEC-05).
pub const REFUSAL_NOT_AUTHORIZED: &str = "not_authorized";
/// A routing key that is not the declared one, or another one already in use (D-SEC-07).
pub const REFUSAL_ROUTING_KEY_CONFLICT: &str = "routing_key_conflict";
/// An older incarnation of this replica than Stargate has seen (D-SG-08).
pub const REFUSAL_STALE_INCARNATION: &str = "stale_incarnation";
/// The pool also registers over the legacy registration stream (D-SG-30).
pub const REFUSAL_REGISTRATION_CONFLICT: &str = "registration_conflict";
/// An announcement Stargate cannot accept as sent: its replica ID or incarnation is not the
/// handshake's, or its backend kind is unknown.
pub const REFUSAL_INVALID_ANNOUNCEMENT: &str = "invalid_announcement";
/// Any other reason: a transient refusal, or the control stream's end.
pub const REFUSAL_OTHER: &str = "other";

/// The start of the reason a replica-list seed's `UNAUTHENTICATED` gets (`crate::discovery`):
/// read as [`REFUSAL_NOT_AUTHORIZED`].
pub(crate) const SEED_TOKEN_NOT_ACCEPTED: &str = "the pool token was not accepted";
/// The start of the reason a replica-list seed's `PERMISSION_DENIED` gets: read as
/// [`REFUSAL_NOT_AUTHORIZED`].
pub(crate) const SEED_IDENTITY_MAY_NOT_READ: &str =
    "the pool identity may not read the replica list";

/// Every code [`refusal_code`] returns, for a bounded label set; [`REFUSAL_OTHER`] last.
pub const REFUSAL_CODES: &[&str] = &[
    REFUSAL_POOL_WITHDRAWN,
    REFUSAL_NOT_AUTHORIZED,
    REFUSAL_ROUTING_KEY_CONFLICT,
    REFUSAL_STALE_INCARNATION,
    REFUSAL_REGISTRATION_CONFLICT,
    REFUSAL_INVALID_ANNOUNCEMENT,
    REFUSAL_OTHER,
];

/// Prefixes of the reasons, with their codes; the first match wins.
const PREFIXES: [(&str, &str); 16] = [
    ("pool withdrawn", REFUSAL_POOL_WITHDRAWN),
    ("identity lacks the publish right", REFUSAL_NOT_AUTHORIZED),
    // The tunnel handshake's NACK (nvcf `tunnel/reverse/handshake.rs`).
    ("authentication failed", REFUSAL_NOT_AUTHORIZED),
    ("unauthorized inference_server_id", REFUSAL_NOT_AUTHORIZED),
    ("routing key mismatch", REFUSAL_ROUTING_KEY_CONFLICT),
    (
        "pool registers over the registration stream",
        REFUSAL_REGISTRATION_CONFLICT,
    ),
    (
        "protocol violation: v2 handshake",
        REFUSAL_INVALID_ANNOUNCEMENT,
    ),
    ("empty inference_server_id", REFUSAL_INVALID_ANNOUNCEMENT),
    // The replica-list seed (`crate::discovery`).
    (SEED_TOKEN_NOT_ACCEPTED, REFUSAL_NOT_AUTHORIZED),
    (SEED_IDENTITY_MAY_NOT_READ, REFUSAL_NOT_AUTHORIZED),
    (
        "routing key is not the one declared for this pool",
        REFUSAL_ROUTING_KEY_CONFLICT,
    ),
    (
        "pool is a member under another routing key",
        REFUSAL_ROUTING_KEY_CONFLICT,
    ),
    ("stale incarnation", REFUSAL_STALE_INCARNATION),
    (
        "pool already registers over the",
        REFUSAL_REGISTRATION_CONFLICT,
    ),
    (
        "poolHello replica_id and incarnation must match the handshake",
        REFUSAL_INVALID_ANNOUNCEMENT,
    ),
    ("unknown backend kind", REFUSAL_INVALID_ANNOUNCEMENT),
];

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): Stargate's reason as a bounded code.
/// The code of a `MemberState::NotMember` reason: one of [`REFUSAL_CODES`], [`REFUSAL_OTHER`]
/// for any reason the table does not know. Matches by prefix, so the variable part of a reason
/// (a generation, an incarnation, a backend kind) does not matter.
pub fn refusal_code(reason: &str) -> &'static str {
    PREFIXES
        .iter()
        .find(|(prefix, _)| reason.starts_with(prefix))
        .map_or(REFUSAL_OTHER, |(_, code)| code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::NO_DECLARATION;
    use crate::control::session::{PERMANENT_HELLO_REFUSALS, POOL_WITHDRAWN};
    use crate::names::BackendKind;

    // D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): every reason Stargate sends on the control stream
    // (nvcf l2-sdd-poc 132fc11af), and the relay's own, maps to its code; the set stays bounded.
    #[test]
    fn stargate_reasons_map_to_bounded_codes() {
        // Stargate parses the backend kind with pool-link's `BackendKind`: its error is the text.
        let unknown_kind = "vllm-x".parse::<BackendKind>().unwrap_err().to_string();
        // Stargate NACKs a v2 handshake that fails pool-link's own check with its message.
        let handshake_violation = crate::wire::HandshakeRequest {
            protocol_version: crate::wire::PROTOCOL_VERSION,
            ..Default::default()
        }
        .validate()
        .unwrap_err()
        .to_string();
        for (reason, code) in [
            // routing_state/pool_view.rs AdmitRefusal (through control.rs `join`)
            (
                "pool withdrawn at generation 1796083200000",
                "pool_withdrawn",
            ),
            (
                "pool withdrawn without a generation after this replica started",
                "pool_withdrawn",
            ),
            (
                "stale incarnation: this replica was seen with incarnation 7",
                "stale_incarnation",
            ),
            (
                "pool already registers over the registration stream",
                "registration_conflict",
            ),
            (
                "pool is a member under another routing key",
                "routing_key_conflict",
            ),
            // tunnel/reverse/control.rs on_hello, join and on_state_update
            (
                "poolHello replica_id and incarnation must match the handshake",
                "invalid_announcement",
            ),
            ("identity lacks the publish right", "not_authorized"),
            (
                "routing key is not the one declared for this pool",
                "routing_key_conflict",
            ),
            (unknown_kind.as_str(), "invalid_announcement"),
            (
                "membership ended while joining; send poolHello again",
                "other",
            ),
            ("not a member: send poolHello first", "other"),
            // routing_state/registration.rs, reached by `join`'s control-stream registration
            (
                "inference_server_id 'pool-a' is already registered",
                "other",
            ),
            (
                "cluster_id is in use by another authenticated principal",
                "other",
            ),
            // routing_state/mod.rs, the registration stream's refusals: same prefixes
            ("pool withdrawn without a generation", "pool_withdrawn"),
            (
                "pool already registers over the control stream",
                "registration_conflict",
            ),
            // tunnel/reverse/handshake.rs at 73a983941: the handshake's NACK
            ("authentication failed", "not_authorized"),
            ("unauthorized inference_server_id", "not_authorized"),
            ("routing key mismatch", "routing_key_conflict"),
            (
                "stale incarnation: this replica was seen with incarnation 9",
                "stale_incarnation",
            ),
            (
                "pool registers over the registration stream",
                "registration_conflict",
            ),
            (handshake_violation.as_str(), "invalid_announcement"),
            ("empty inference_server_id", "invalid_announcement"),
            ("duplicate connection", "other"),
            // The replica-list seed (discovery/follow.rs `Failure::from_status`).
            (
                "the pool token was not accepted (Unauthenticated: authentication failed)",
                "not_authorized",
            ),
            (
                "the pool identity may not read the replica list (PermissionDenied: no right)",
                "not_authorized",
            ),
            (
                "the seed is unavailable (Unavailable: no ready pod)",
                "other",
            ),
            // The relay's own reasons (control/session.rs).
            (POOL_WITHDRAWN, "pool_withdrawn"),
            (NO_DECLARATION, "other"),
            ("Stargate is going away", "other"),
            ("Stargate ended the control stream", "other"),
            (
                "reading a control frame: capnp serialization failed: Disconnected: connection lost",
                "other",
            ),
            ("writing a control frame timed out", "other"),
            ("", "other"),
        ] {
            assert_eq!(refusal_code(reason), code, "{reason:?}");
            assert!(REFUSAL_CODES.contains(&code));
        }
    }

    // D-DEP-12 (SRD MDL-15, OBS-11), D-PRL-01 (SRD PRL-01): a refusal the relay treats as
    // permanent (a configuration error, or the withdrawal) always has a code of its own.
    #[test]
    fn every_permanent_refusal_has_its_own_code() {
        for prefix in PERMANENT_HELLO_REFUSALS {
            assert_ne!(refusal_code(prefix), REFUSAL_OTHER, "{prefix:?}");
        }
    }

    // D-DEP-12 (SRD OBS-11): the label values are distinct and plain, and every code the table
    // gives is listed.
    #[test]
    fn refusal_codes_are_distinct_label_values() {
        let mut codes = REFUSAL_CODES.to_vec();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), REFUSAL_CODES.len());
        for code in REFUSAL_CODES {
            assert!(
                code.bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'_'),
                "{code}"
            );
        }
        for (_, code) in PREFIXES {
            assert!(REFUSAL_CODES.contains(&code), "{code}");
        }
        assert_eq!(REFUSAL_CODES.last(), Some(&REFUSAL_OTHER));
    }
}
