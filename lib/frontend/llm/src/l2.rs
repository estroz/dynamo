// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend as an L2 pool proxy (built with the `l2` feature).
//!
//! In an L2 deployment Stargate, the L2 router, sends requests to pools over QUIC tunnels that the
//! pools open (SRD PXY-01). In a Dynamo pool the frontend is the pool proxy: it follows the
//! environment's Stargate replica list with pool-link's discovery follower and dials every listed
//! replica with pool-link's tunnel client, serves each tunnel request through its own HTTP
//! router, refuses with pool-link's refusal format, and serves its accounting on a feed port that
//! the pool's relay replicas read (D-PXY-15).
//!
//! Since the separate relay (SDD 0.68, D-PRL-09, decided 2026-12-09) the frontend runs no relay
//! role: the tunnels carry requests only (protocol version 4: no control stream), and the pool's
//! announcement, lease, state publication, membership and withdrawal are the pool relay's
//! (`lib/global/l2-relay`, the `dynamo-l2-relay` binary, on pool-link's `relay` core). The
//! frontend keeps admission, accounting, drain handling and the serving tunnel (Appendix G).
//!
//! | Module | SDD items | Purpose |
//! |---|---|---|
//! | [`config`] | 3.5 D-PXY-13, D-PXY-15; 3.6 D-PRL-01, D-PRL-02; 2.1 D-DEP-01; 3.7 D-DSC-02; 4.7 D-SEC-02, D-SEC-03 | `--l2-*` settings (explicit, or `DYN_L2_*`), the pool declaration file, and the production configuration check (`--l2-production-config-check`) |
//! | [`crate::http::service::l2_tunnel`] | 3.5 D-PXY-02, D-PXY-03, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12; 3.1 D-API-10; 3.2 D-SG-03, D-SG-05; 4.6 D-OBS-04 | The tunnel handler: the frontend's router as a tower service, header policy, refusals and their counts, Stargate's deadline (a retryable `queue_deadline` refusal, as Pylon's) and cancellation |
//! | [`load`] | 3.6 D-PRL-01, D-PRL-05, D-PRL-08; 3.5 D-PXY-04, D-PXY-05 | The feed's load source: one `PoolShare` per declared model from `frontend_load` |
//! | [`feed`] | 3.5 D-PXY-15; 4.7 D-SEC-05, D-SEC-10 | The TokenReview check of the pool relay's feed token |
//! | [`start`] | 3.5 D-PXY-01, D-PXY-05, D-PXY-06, D-PXY-13, D-PXY-15; 3.7 D-DSC-02, D-DSC-03 | The replica-list follower, the tunnels and the feed: start, the first-tunnel readiness gate, load triggers, declaration watch, draining report and drain |
//! | [`metrics`] | 4.6 D-OBS-04; 3.5 D-PXY-03, D-PXY-15; 3.7 D-DSC-03, D-DSC-04; 5 D-DEP-12 | The tunnels, the follower, the feed and the tunnel handler's refusals as Prometheus metrics |
//!
//! SRD requirements: PXY-01 to PXY-05, PXY-07 to PXY-09, PXY-12, PXY-14, PRL-01, PRL-02,
//! PRL-05, PRL-07, PRL-09, PRL-10, DSC-02, DSC-09, BKD-01 to BKD-03, BKD-08, PRC-03, ING-09,
//! ING-10, PSA-10.
//!
//! # Inert outside L2 (SDD 3.5, D-PXY-13; SRD PXY-12, PRC-03)
//!
//! - Without the `l2` feature none of this is compiled and `dynamo-pool-link` is not linked.
//! - With it, nothing starts unless `--l2-pool-config` with `--l2-discovery-seed` or `--l2-seed`
//!   (`DYN_L2_POOL_CONFIG`, `DYN_L2_DISCOVERY_SEED`, `DYN_L2_SEED`) is set:
//!   [`L2Settings::resolve_off_runtime`] returns `None` without
//!   reading a file or spawning a task, and the HTTP entrypoint then binds and serves exactly as
//!   without the feature: no connection, task, socket or graceful-task guard. The tests
//!   `tests/l2_inert.rs` (both builds, against a golden file) and `tests/l2_entrypoint.rs` check
//!   it.
//! - The Python wheel turns the feature on by default (`lib/bindings/python`, feature `l2`), so
//!   one image serves both uses; `--no-default-features --features custom-policy,jemalloc`
//!   builds a wheel without it.
//! - The refusal mapping and the header policy apply only to requests that arrive over the
//!   tunnel; direct HTTP clients keep today's status codes and headers.
//! - The load source reads the existing accounting without advancing the frame sequence. A
//!   frontend configured for L2 does not publish the 1 s `frontend_load` event (D-PXY-15: its
//!   feed is the pool's one load path); every other frontend publishes it unchanged.
//! - Outside this feature the code changes only by additive pieces: `HttpService::router` and
//!   `HttpService::bind_listener`, `State::add_readiness_condition` (none is added without L2),
//!   the `publish_frontend_load` builder switch (on by default), `Metrics::frontend_load_snapshot`,
//!   the model watcher's `initial_sync` signal, the L2 metric and label names, and, in the HTTP
//!   entrypoint, a `()` placeholder where `l2` builds pass the L2 settings and an unused
//!   model-update notifier.
//!
//! # Single replica
//!
//! D-PXY-01 has the proxy dial every Stargate replica in the discovered set, which
//! `--l2-discovery-seed` does. `--l2-seed` dials one replica without the list; it stays for tests
//! and single-replica setups, and the two are mutually exclusive.

pub mod config;
pub mod feed;
pub mod load;
pub mod metrics;
pub mod start;

pub use crate::http::service::l2_tunnel::{DeclaredModels, FrontendTunnelHandler, TunnelRefusals};
pub use config::{
    L2Config, L2ConfigError, L2FeedConfig, L2Settings, L2Target, ProductionConfigCheck,
};
pub use feed::TokenReviewValidator;
pub use load::{FrontendLoadSource, LoadSource};
pub use start::{
    DEFAULT_INITIAL_SYNC_HOLD, L2Feed, L2Links, L2StartOptions, L2Tunnel, TUNNEL_CONDITION, start,
    start_discovery, start_tunnel,
};
