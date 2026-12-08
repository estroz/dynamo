// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend as an L2 pool proxy (built with the `l2` feature).
//!
//! In an L2 deployment Stargate, the L2 router, sends requests to pools over QUIC tunnels that the
//! pools open (SRD PXY-01). In a Dynamo pool the frontend is the pool proxy: it follows the
//! environment's Stargate replica list with pool-link's discovery follower and dials every listed
//! replica with pool-link's tunnel client, serves each tunnel request through its own HTTP
//! router, refuses with pool-link's refusal format, and runs pool-link's relay role on each
//! tunnel's control stream: it announces the pool declaration and publishes its load from its
//! own accounting.
//!
//! | Module | SDD items | Purpose |
//! |---|---|---|
//! | [`config`] | 3.5 D-PXY-13; 3.6 D-PRL-01, D-PRL-02; 2.1 D-DEP-01; 3.7 D-DSC-02; 4.7 D-SEC-02, D-SEC-03 | `--l2-*` settings (explicit, or `DYN_L2_*`) and the pool declaration file |
//! | [`crate::http::service::l2_tunnel`] | 3.5 D-PXY-02, D-PXY-03, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12; 3.1 D-API-10 | The tunnel handler: the frontend's router as a tower service, header policy, refusals |
//! | [`load`] | 3.6 D-PRL-01, D-PRL-05, D-PRL-08; 3.5 D-PXY-04, D-PXY-05 | The relay load source: one `PoolShare` per declared model from `frontend_load` |
//! | [`start`] | 3.5 D-PXY-01, D-PXY-05, D-PXY-06, D-PXY-13; 3.6 D-PRL-01..03; 3.7 D-DSC-03, D-DSC-05; 3.4 D-SG-23 | The replica-list follower, the tunnels and their relay role: start, the first-membership readiness gate, load triggers, declaration watch, draining report and drain, and the pool's drain from Stargate |
//! | [`metrics`] | 4.6; 3.6 D-PRL-01..03; 3.7 D-DSC-03, D-DSC-04 | The relay role's counters and membership, the tunnels and the follower as Prometheus metrics |
//!
//! SRD requirements: PXY-01 to PXY-05, PXY-07 to PXY-09, PXY-12, PXY-14, PRL-01 to PRL-03,
//! PRL-05, PRL-07, PRL-09, DSC-02, DSC-05, DSC-09, DSC-11, BKD-01 to BKD-03, BKD-08, PRC-03, and
//! MDL-07 (the pool's drain from Stargate, reported in the state the role publishes).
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
//! - The relay load source reads the existing accounting without advancing the frame sequence;
//!   the `frontend_load` publisher and the Pool Relay are untouched.
//! - Outside this feature the code changes only by additive pieces: `HttpService::router` and
//!   `HttpService::bind_listener`, `State::add_readiness_condition` (none is added without L2),
//!   `Metrics::frontend_load_snapshot`, the model watcher's `initial_sync` signal, two metric
//!   names, and, in the HTTP entrypoint, a `()` placeholder where `l2` builds pass the L2
//!   settings and an unused model-update notifier.
//!
//! # Single replica
//!
//! D-PXY-01 has the proxy dial every Stargate replica in the discovered set, which
//! `--l2-discovery-seed` does. `--l2-seed` dials one replica without the list; it stays for tests
//! and single-replica setups, and the two are mutually exclusive.

pub mod config;
pub mod load;
pub mod metrics;
pub mod start;

pub use crate::http::service::l2_tunnel::{DeclaredModels, FrontendTunnelHandler};
pub use config::{L2Config, L2ConfigError, L2Settings, L2Target};
pub use load::{FrontendLoadSource, LoadSource};
pub use start::{
    DEFAULT_INITIAL_SYNC_HOLD, L2Links, L2StartOptions, L2Tunnel, MEMBERSHIP_CONDITION, start,
    start_discovery, start_tunnel,
};
