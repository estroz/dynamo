// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay role: how a pool proxy replica announces its pool and publishes its state to every
//! Stargate replica it is connected to, over each tunnel's control stream.
//!
//! There are no separate relay replicas: the role runs inside every pool proxy replica (Pylon and
//! the Dynamo frontend), and each replica reports only its own share (D-PRL-04). [`RelayRole`] is
//! the tunnel client's [`crate::client::ControlStreamHook`]: on every connection that negotiated
//! protocol version 2 it opens the control stream and runs it until the connection ends.
//!
//! Implements:
//! - SDD 3.6, D-PRL-01 (SRD PRL-01, DSC-04, MDL-09): `poolHello` with the declaration
//!   ([`PoolDeclaration`]: backend kind, features, routing key, models, desired state with
//!   deadline, weight), the handshake's replica ID and incarnation, and a fresh revision; sent
//!   first on each stream and again whenever an announced field changes.
//! - SDD 3.6, D-PRL-02 (SRD PRL-02, DSC-07): the stream is the lease renewal; `withdraw` only
//!   when the declaration is deleted ([`RelayRole::withdraw`]); a replica's own shutdown reports
//!   its models as draining and finishes the stream after the in-flight work
//!   ([`RelayRole::report_replica_draining`]), never `withdraw` or a draining desired state. A
//!   restarted process presents a new incarnation (the client's handshake).
//! - SDD 3.6, D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): a full `stateUpdate` after each
//!   `poolHello`, then change-driven updates at most once per coalescing window (10 ms) with only
//!   the models that changed, and an update at least every `heartbeatMs` (an empty one renews
//!   freshness). Each stream has its own state and timers, so a slow Stargate replica never
//!   delays the others (PRL-06).
//! - SDD 3.6, D-PRL-04 (SRD PRL-04): each replica reports only its own share.
//! - SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09): the load comes from the proxy's [`LoadSource`].
//! - SDD 3.6, D-PRL-06 (SRD DSC-11): the desired state comes from the declaration
//!   ([`RelayRole::set_declaration`] on change); a draining declaration always carries its
//!   deadline ([`PoolDeclaration::draining`]).
//! - SDD 3.6, D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): state is [`crate::state::PoolShare`],
//!   mapped field for field onto the wire; unknown stays unknown.
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): `tokenRefresh` with the rotated token, scheduled from
//!   the presented token's expiry by [`crate::auth::refresh_time`] (80 percent of the remaining
//!   lifetime, at least 30 s before expiry), on each stream.
//! - SDD 3.7, D-DSC-05 (SRD DSC-05, OBS-11): `connectedStargates` from the tunnel client's
//!   [`crate::client::ConnectedStargates`]; a change is announced on every stream.
//! - SDD 3.8, D-API-05 (SRD PRL-01, PRL-03, DSC-04, DSC-07, DSC-11, DSC-12): the frames, every
//!   `ack` read and matched to its frame (Stargate answers in order). After a
//!   `not a member` rejection the stream announces again with the full state; other rejections
//!   are counted ([`RelayStats`]) and logged, the first few per stream at `warn`.
//! - SDD 3.3, D-SG-21 (SRD RES-08, DSC-03, SVC-03): on `goAway` the tunnel drains (the client's
//!   drain: new streams refused, in-flight ones finish) and the stream sends nothing more.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): building a role starts nothing; each stream runs in
//!   the task the client starts for it, and no other task is spawned. No `dynamo` feature is
//!   needed, so Pylon links it (PXY-12).
//!
//! # Contract followed
//!
//! The Stargate side is nvcf `src/libraries/rust/stargate/docs/pool-control-stream.md` ("What a
//! Pool Proxy Must Send") and `crates/stargate/src/tunnel/reverse/control.rs`. Items 3 to 9 of
//! that list map onto this module: hello, then full state; heartbeats and change-driven updates;
//! every ack read, re-announce after `not a member`; hello on any change; `tokenRefresh` before
//! expiry; the replica shutdown sequence; `withdraw` only for a deleted declaration.
//! Items 1, 2 and 11 are the tunnel client's (dial, handshake v2, incarnation per process), and
//! item 10 (dial the other replicas after `goAway`) is discovery's (D-DSC-03, a later slice).
//!
//! # Source in nvcf
//!
//! New: nvcf has no pool-side control stream. Its predecessor is Pylon's registration stream
//! (`pylon-lib/src/registration/router_stream.rs`), whose stats publication this keeps: changes
//! at most once per `--stats-update-coalesce-ms` (10 ms) from the last update, the first change
//! after a quiet period at once, and an update at least every heartbeat. Changed: only models
//! whose state changed are sent (Pylon resent every model), and a heartbeat with no change is an
//! empty update.
//!
//! # What an embedder supplies
//!
//! - A [`LoadSource`]: Pylon from its stats collector and queue admission, the Dynamo frontend
//!   from its `FrontendLoadFrame` through `crate::state`'s `RateBaseline` (behind the `dynamo`
//!   feature). Call [`RelayRole::load_changed`] when counters move.
//! - A [`PoolDeclaration`] from the pool's declaration file, and [`RelayRole::set_declaration`]
//!   when the file changes.
//! - The same `TokenProvider` the tunnel client uses, and the same `ConnectedStargates`.
//! - Lifecycle calls: on SIGTERM, `report_replica_draining(timeout)` and then cancel the tunnel
//!   client's shutdown token; when the declaration is deleted, `withdraw(reason, timeout)` and
//!   then shut the tunnels down.
//!
//! # Design notes
//!
//! - Design note (D-SG-08): every state-changing frame and every heartbeat takes a fresh revision
//!   from one counter per process, so revisions increase within the incarnation across all
//!   streams, not only per stream as Stargate compares them. A heartbeat could repeat the
//!   revision, but a fresh one is applied even when the previous frame was not.
//! - Design note (D-PRL-03): a change is a change of value (status, admission, stats);
//!   observation times alone are not, since every heartbeat refreshes them.
//! - Design note (D-PRL-02): after [`RelayRole::withdraw`] the process announces nothing, also on
//!   new connections; Stargate then closes those after its hello timeout. The embedder is
//!   expected to shut its tunnels down.
//! - Design note (D-SEC-03): `tokenRefresh` is sent only when the provider returns a token that
//!   expires later than the one the stream presented; a token without a known expiry is never
//!   refreshed in band (projected service-account tokens always carry `exp`).
//! - Design note (D-API-05): a stream that Stargate ends, or that fails, drains its tunnel so the
//!   replica reconnects with a new control stream; a tunnel without one receives no requests.

mod declaration;
mod role;
mod session;

#[cfg(test)]
mod tests;

pub use declaration::{DEFAULT_POOL_DRAIN, PoolDeclaration};
pub use role::{
    LoadSource, RelayRole, RelayRoleBuilder, RelayStats, RelayTiming, RolePhase, SystemClock,
    WallClock,
};

/// Why the relay role refused its inputs.
#[derive(Debug, thiserror::Error)]
pub enum RelayError {
    /// The pool declaration breaks a rule of [`PoolDeclaration::validate`].
    #[error("invalid pool declaration: {0}")]
    InvalidDeclaration(String),
    /// A [`RelayTiming`] value is zero.
    #[error("invalid relay timing: {0}")]
    InvalidTiming(String),
}
