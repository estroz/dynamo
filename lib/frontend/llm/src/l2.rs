// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend as an L2 pool proxy (built with the `l2` feature).
//!
//! In an L2 deployment Stargate, the L2 router, sends requests to pools over QUIC tunnels that the
//! pools open (SRD PXY-01). In a Dynamo pool the frontend is the pool proxy: it dials Stargate with
//! pool-link's tunnel client, serves each tunnel request through its own HTTP router, refuses
//! with pool-link's refusal format, and reports its load from its own accounting.
//!
//! | Module | SDD items | Purpose |
//! |---|---|---|
//! | [`config`] | 3.5 D-PXY-13; 3.6 D-PRL-01, D-PRL-06; 4.7 D-SEC-02, D-SEC-03 | `--l2-*` settings (explicit, or `DYN_L2_*`) and the pool declaration file |
//! | [`crate::http::service::l2_tunnel`] | 3.5 D-PXY-02, D-PXY-03, D-PXY-06, D-PXY-07, D-PXY-08, D-PXY-12; 3.1 D-API-10 | The tunnel handler: the frontend's router as a tower service, header policy, refusals |
//! | [`load`] | 3.6 D-PRL-05, D-PRL-08; 3.5 D-PXY-04, D-PXY-05 | The relay load source: `PoolShare` per model from `frontend_load` |
//! | [`start`] | 3.5 D-PXY-01, D-PXY-06, D-PXY-13 | Starting the tunnel from the settings, draining it on shutdown, the relay role seam |
//!
//! SRD requirements: PXY-01 to PXY-05, PXY-07 to PXY-09, PXY-12, PXY-14, PRL-07, PRL-09, BKD-01 to
//! BKD-03, BKD-08, PRC-03.
//!
//! # Inert outside L2 (SDD 3.5, D-PXY-13; SRD PXY-12, PRC-03)
//!
//! - Without the `l2` feature none of this is compiled and `dynamo-pool-link` is not linked.
//! - With it, nothing starts unless `--l2-seed` / `--l2-pool-config` (`DYN_L2_SEED`,
//!   `DYN_L2_POOL_CONFIG`) are set: [`start::start_if_configured`] returns `None` and has opened no
//!   connection, spawned no task, bound no socket and taken no graceful-task guard. The test
//!   `tests/l2_inert.rs` checks it.
//! - The Python wheel turns the feature on by default (`lib/bindings/python`, feature `l2`), so
//!   one image serves both uses; `--no-default-features --features custom-policy,jemalloc`
//!   builds a wheel without it.
//! - The refusal mapping and the header policy apply only to requests that arrive over the
//!   tunnel; direct HTTP clients keep today's status codes and headers.
//! - The relay load source reads the existing accounting; the `frontend_load` publisher and the
//!   Pool Relay are untouched.
//! - Outside this feature the code changes only by the additive `HttpService::router` accessor
//!   and, in the HTTP entrypoint, a `()` placeholder where `l2` builds pass the L2 settings.
//!
//! # Deviations from the SDD in this slice
//!
//! - D-PXY-01 has the proxy dial every Stargate replica in the discovered set. This slice dials
//!   one seed replica; following the discovered set (D-DSC-03) is a later slice.
//! - The relay role (D-PRL-01..03) is not wired: pool-link's `control` module is on a branch that
//!   is not merged. [`start`] marks the seam and [`load`] implements its load source against a
//!   local trait of the same shape.

pub mod config;
pub mod load;
pub mod start;

pub use crate::http::service::l2_tunnel::FrontendTunnelHandler;
pub use config::{L2Config, L2ConfigError, L2Settings, PoolConfig};
pub use load::{FrontendLoadSource, LoadSource};
pub use start::{L2StartOptions, L2Tunnel, start_if_configured, start_tunnel};
