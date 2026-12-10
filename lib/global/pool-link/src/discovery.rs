// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool-side replica-list follower: watch the environment's Stargate replica list and keep
//! one tunnel to every listed replica (feature `discovery`).
//!
//! [`Discovery`] follows the list from the environment's one seed with WatchStargates v2;
//! [`TunnelSet`] keeps one [`crate::client::ReplicaTunnel`] per listed replica that is not
//! draining, all from one [`crate::client::TunnelClient`], so they share its token provider, its
//! control-stream hook (the relay's, [`crate::relay::Relay`]; a pool proxy has none) and its
//! [`crate::client::ConnectedStargates`].
//!
//! Implements:
//! - SDD 2.1, D-DEP-07 (SRD PXY-01, PSA-02, SVC-04, PXY-12): the `discovery` module, behind an
//!   optional feature with checked-in tonic/prost 0.14 stubs, so default builds pull in no gRPC
//!   and no build needs protoc.
//! - SDD 3.7, D-DSC-02 (SRD DSC-02): one seed per environment ([`DiscoveryConfig::seed`]),
//!   never per pool; adding a Stargate replica or region changes no pool configuration.
//! - SDD 3.7, D-DSC-03 (SRD PRL-05, RES-07): a listed replica is dialed as soon as the list
//!   shows it (well within 10 s), `WARMING` ones included, at its `ingress_address` with SNI
//!   `sni_name`; a removed or `DRAINING` one has its tunnel drained; unreachable replicas and
//!   the seed itself are retried with jittered backoff (1 s to 30 s). A tunnel whose task
//!   panics, or ends while its replica is still wanted, is restarted after its own jittered
//!   backoff (1 s to 30 s, reset after a tunnel ran for 60 s), never in a tight loop.
//! - SDD 3.7, D-DSC-04 (SRD DSC-09, RES-03), client side: the reader rule (a region with a
//!   live source is replaced by its listed entries; a region whose sources are all pending or
//!   stale keeps its previous entries and adds the listed ones); an error, the end of the
//!   stream or silence for three heartbeats (15 s) only makes the list unavailable: the last
//!   list and every tunnel stay, and nothing expires.
//! - SDD 3.7, D-DSC-05 (SRD DSC-05, OBS-11): every tunnel registers its Stargate in the shared
//!   `ConnectedStargates`, so each control stream reports every replica the proxy reaches.
//! - SDD 3.7, D-DSC-06 (SRD DSC-13, SVC-04): the request carries version 2; a version-0 answer
//!   (a v1 server) falls back to v1 behaviour (every replica serving, `watch_stargate_urls`
//!   followed); the stubs are wire-identical to Stargate's `stargate.proto`, checked against
//!   the v2 frame nvcf froze.
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): the pool's token as `authorization: Bearer`, read
//!   again for every connection; on `UNAUTHENTICATED` the next connection presents the fresh
//!   one.
//! - SDD 3.3, D-SG-21 (SRD RES-08, DSC-03, SVC-03): after `goAway` a tunnel is not redialed by
//!   itself; the list decides ([`TunnelState::GoneAway`]).
//! - SDD 5, D-DEP-12 (SRD MDL-16, OBS-11): a listed replica that refuses its tunnel handshake
//!   shows in the relay's status as `NotMember` with its reason (for example
//!   `authentication failed`, refusal code `not_authorized`), and so does a seed that refuses the
//!   pool's credential while no replica is listed ([`TunnelSet::run`], [`SEED_STATUS_KEY`]), not
//!   only in the log.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): building a [`Discovery`] or a [`TunnelSet`]
//!   starts nothing; their tasks run only inside their `run`.
//!
//! The error codes, as the contract asks ("What a Reader Must Do", 5): `UNAUTHENTICATED`
//! reconnects with a fresh token; `PERMISSION_DENIED` is reported as a misconfiguration
//! ([`DiscoveryStatus::Refused`], logged at `warn`), and so are `INVALID_ARGUMENT` and
//! `UNIMPLEMENTED`; `RESOURCE_EXHAUSTED`, `UNAVAILABLE` and every other failure back off. All
//! of them keep the list.
//!
//! # Contract followed
//!
//! nvcf `src/libraries/rust/stargate/docs/replica-discovery.md` ("What a Reader Must Do",
//! items 1 to 7), `crates/proto/proto/stargate.proto` (the WatchStargates messages, copied in
//! `schema/watch_stargates.proto`) and `crates/proto/src/watch_stargates_contract.rs` (the
//! frozen v2 frame, whose bytes the tests decode).
//!
//! # Source in nvcf
//!
//! The follower loop is Stargate's own outbound watch (`control_plane/replica_follower.rs`):
//! the 5 s open bound, three silent heartbeats, the backoff reset after a heartbeat, the token
//! read per connection, the 4 MiB list bound. Following `watch_stargate_urls` behind a v1
//! server is Pylon's (`pylon-lib/src/registration/discovery.rs`). New: the reader rule on the
//! pool side, and dialing listed replicas directly instead of registering with them.
//!
//! # What an embedder supplies
//!
//! ```text
//! let client = TunnelClient::new(config, handler)?
//!     .with_connected_stargates(connected.clone())
//!     .with_control_hook(role.hook());
//! let mut discovery = DiscoveryConfig::new("https://stargate.l2.example:443");
//! discovery.token = client.config().token.clone();
//! discovery.trust = SeedTrust::from_pem(&ca_bundle)?;
//! let discovery = Discovery::new(discovery)?;
//! let tunnels = TunnelSet::new(client, discovery.subscribe());
//! tokio::join!(discovery.run(shutdown.clone()), tunnels.run(shutdown.clone()));
//! ```
//!
//! Readiness (D-PRL-09): a relay is unready until an entry of `Relay::status` first becomes
//! `Member` ([`crate::relay::Relay::has_joined`]), then ready whatever happens (a sticky gate), so
//! an outage of the list or of Stargate never makes the relay NotReady. A pool proxy (no control
//! stream) gates on its tunnels instead.
//!
//! TLS provider: the seed's channel uses the process's default rustls provider when one is
//! installed, else ring (tonic's `tls-ring`, as this crate's QUIC client). In Pylon, whose tonic
//! is built with `tls-aws-lc`, enabling `discovery` adds `tls-ring` to the same tonic by feature
//! unification, and tonic then uses ring for any of Pylon's gRPC channels that connects before a
//! default is installed. Pylon should install aws-lc-rs as the process default at startup, before
//! `Discovery::run` or any other gRPC channel connects.
//!
//! # Design notes
//!
//! - Design note (D-DSC-04): a region the seed stops mentioning keeps its replicas until the
//!   proxy restarts; its tunnels retry with backoff, at most every 30 s per replica. This is the
//!   SDD's decision, written in SDD 3.7, D-DSC-04 ("A region the list stops mentioning entirely
//!   keeps its last entries at the proxy until restart"): decommissioning a region is rare, and
//!   expiring it safely needs an explicit signal from Stargate, since pods behind one router can
//!   carry different region sets during a rollout.
//! - Design note (D-DSC-04): a source state the reader does not know (`UNSPECIFIED`) counts as
//!   not live: it never removes a replica. Neither does a live source whose region was listed
//!   with more than [`DiscoveryConfig::max_replicas`] entries (1024, Stargate's bound per
//!   source, applied per region): the entries over the bound are ignored, and the ones taken
//!   are added.
//! - Design note (D-DSC-01): replica IDs are unique across the environment, and the relay's
//!   status, `ConnectedStargates` and Stargate's coverage are keyed by ID alone. An ID listed for
//!   two regions (a misconfiguration Stargate keeps and warns about) stays in the list under both
//!   keys, but [`TunnelSet`] dials only one of them, the one it already serves or else the first
//!   by region, and reports the other as [`TunnelState::NotDialed`], so the ID-keyed maps never
//!   mix two replicas.
//! - Design note (D-DSC-06): a v1 list names no ingress address or SNI name. A v1 replica is
//!   named by its advertised host and dialed at [`DiscoveryConfig::v1_ingress_address`] (the
//!   regional stargate-k8s-router routes by SNI); without one it is listed but not dialed.
//!   Released Stargates also accept no handshake v2, so the fallback keeps a pool reachable
//!   during a rollout, not fully served. Once the seed answered v2, v1 answers are ignored
//!   (bare v1 IDs would duplicate region-qualified ones), as Stargate does for its sources.
//! - Design note (D-SG-21): a `DRAINING` replica's tunnel is drained by the pool at once
//!   rather than waiting for `goAway`; Stargate sends no new request on a tunnel it is leaving
//!   anyway. After `goAway` the replica is dialed again only when the list shows it draining
//!   and then serving, or removed and re-added, or after a hold (30 s) during which the list
//!   kept showing it serving (the list reaches the pool through the seed, later than `goAway`).
//! - Design note (D-SEC-02): an `http` seed is allowed for development; sending the token over
//!   it is logged once at `warn`. Production configuration checks should reject it.

mod follow;
mod list;
mod tunnels;

#[cfg(test)]
mod tests;

/// The WatchStargates messages and client, generated from `schema/watch_stargates.proto` and
/// checked in (D-DSC-06). In tests, the server stub too.
#[allow(dead_code, missing_docs, clippy::all, clippy::pedantic)]
pub(crate) mod pb {
    include!("discovery/pb/stargate.rs");
    #[cfg(test)]
    include!("discovery/pb/stargate_server.rs");
}

pub use follow::{
    DEFAULT_HEARTBEAT, DEFAULT_IDLE_TIMEOUT, DEFAULT_MAX_MESSAGE_BYTES, DEFAULT_MAX_REPLICAS,
    DEFAULT_OPEN_TIMEOUT, Discovery, DiscoveryConfig, DiscoveryStatus, MAX_V1_SOURCES,
    ReplicaListWatch, SeedTrust,
};
pub use list::{
    Replica, ReplicaKey, ReplicaList, ReplicaState, SourceState, WATCH_STARGATES_VERSION,
};
pub use tunnels::{DEFAULT_GO_AWAY_HOLD, SEED_STATUS_KEY, TunnelSet, TunnelState};

/// Why a [`Discovery`] could not be built.
#[derive(Debug, thiserror::Error)]
pub enum DiscoveryError {
    /// The configuration breaks a rule of [`DiscoveryConfig::validate`].
    #[error("invalid discovery configuration: {0}")]
    Config(String),
}
