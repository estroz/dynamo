// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay role: how a pool proxy replica announces its pool and publishes its state to every
//! Stargate replica it is connected to, over each tunnel's control stream.
//!
//! There are no separate relay replicas: the role runs inside every pool proxy replica (Pylon and
//! the Dynamo frontend), and each replica reports only its own share (D-PRL-04). [`RelayRole`] is
//! the tunnel client's [`crate::client::ControlStreamHook`]: on every connection that negotiated
//! protocol version 2 or later it opens the control stream and runs it until the connection ends.
//!
//! Implements:
//! - SDD 3.6, D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): `poolHello` with the declaration
//!   ([`PoolDeclaration`]: backend kind, features, routing key, models, weight, generation), the
//!   handshake's replica ID and incarnation, and a fresh revision; sent first on each stream and
//!   again whenever an announced field changes. No desired state is announced (D-PRL-06 retired,
//!   SDD 0.62): the deprecated `desiredState` and `drainDeadlineUnixMs` stay unset.
//! - SDD 3.6, D-PRL-02 (SRD PRL-02, DSC-07): the stream is the lease renewal; `withdraw` only
//!   when the declaration is deleted ([`RelayRole::withdraw`]); a replica's own shutdown reports
//!   its models as draining and finishes the stream after the in-flight work
//!   ([`RelayRole::report_replica_draining`]), never `withdraw`. A
//!   restarted process presents a new incarnation (the client's handshake). Withdrawal is fenced
//!   by declaration generation: the declaration's `generation` (an opaque rising number set by
//!   the automation, D-DEP-03; see [`PoolDeclaration::generation`]) is sent in every `poolHello`
//!   and in `withdraw`, so Stargate can refuse a sibling replica's late announcement of a
//!   withdrawn declaration; a declaration with a higher generation ends the withdrawal
//!   ([`RelayRole::set_declaration`]; any generation is higher than none, as in Stargate's fence)
//!   and every stream announces the pool again, followed by the full state, without a restart.
//!   Without generations on either side, a withdrawal lasts until the process restarts. A hello
//!   that raises the declaration generation on a stream is always followed by the full state:
//!   Stargate may have dropped the replica with the old generation and admitted it again as a
//!   new member. A replica whose announcement a Stargate replica refuses with `pool withdrawn` (a
//!   sibling replica withdrew the pool first, and that Stargate replica holds the tombstone)
//!   withdraws at the tombstone's generation, named in the refusal: that stream sends nothing,
//!   and every other stream sends `withdraw` at that generation, so Stargate replicas without the
//!   tombstone (restarted or new ones) get it too.
//! - SDD 3.6, D-PRL-03 (SRD PRL-03, PRL-06, PRL-10): a full `stateUpdate` after each
//!   `poolHello`, then change-driven updates at most once per coalescing window (10 ms) with only
//!   the models that changed, and an update at least every `heartbeatMs` (an empty one renews
//!   freshness). Updates are paced on Stargate's acks: at most [`MAX_UNANSWERED_FRAMES`] (4)
//!   frames wait for an ack per stream; while they do, later changes merge into one pending
//!   update carrying the latest value per model, and no extra heartbeat is sent. Each stream
//!   has its own state, timers and window, so a slow Stargate replica never delays the others
//!   (PRL-06). A Stargate that answers nothing for `max(3 x heartbeatMs,`
//!   [`RelayTiming::unresponsive_after`]`)` (15 s) while frames wait counts as unresponsive: the
//!   stream ends and its tunnel drains, and the replica redials with its jittered backoff.
//! - SDD 3.6, D-PRL-04 (SRD PRL-04): each replica reports only its own share.
//! - SDD 3.6, D-PRL-05 (SRD PRL-07, PRL-09): the load comes from the proxy's [`LoadSource`].
//! - SDD 3.6, D-PRL-08 (SRD PRL-03, PRL-07, SEL-04, BKD-04): state is [`crate::state::PoolShare`],
//!   mapped field for field onto the wire; unknown stays unknown.
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): `tokenRefresh` with the rotated token, scheduled from
//!   the presented token's expiry by [`crate::auth::refresh_time`] (80 percent of the remaining
//!   lifetime, at least 30 s before expiry), on each stream. The new expiry counts only once
//!   Stargate accepted the refresh. A refused one is offered again every
//!   [`RelayTiming::token_retry`] (5 s) until the presented token expires, unless Stargate
//!   revoked the credential (it then ends the tunnel); one left unanswered ends the stream at
//!   the liveness bound. The reason is logged, never the token.
//! - SDD 5, D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): Stargate's refusal reasons as a bounded code
//!   ([`refusal_code`], [`MemberState::refusal_code`], [`REFUSAL_CODES`]), for the membership
//!   metric label an operator reads into its status conditions; and the withdrawal's cause and
//!   generation ([`RelayRole::withdrawal`]), so an operator sees when every replica has seen a
//!   deletion and which withdrew on a refusal.
//! - SDD 3.7, D-DSC-05 (SRD DSC-05, OBS-11): `connectedStargates` from the tunnel client's
//!   [`crate::client::ConnectedStargates`]; a change is announced on every stream.
//! - SDD 3.8, D-API-05 (SRD PRL-01, PRL-03, DSC-04, DSC-07, DSC-11, DSC-12): the frames, every
//!   `ack` read and matched to its frame (Stargate answers in order). After a
//!   `not a member` rejection the stream announces again with the full state. A refused
//!   `poolHello` is retried on the stream with a jittered backoff from
//!   [`RelayTiming::hello_retry_initial`] (1 s) to [`RelayTiming::hello_retry_max`] (30 s) when
//!   the reason is transient (`send poolHello again`, a registration-stream migration, another
//!   routing key still held by other replicas); a permanent one (identity, routing key not the
//!   declared one, declaration, stale incarnation) is a configuration error: the stream stops
//!   announcing until the declaration changes and keeps the tunnel up so in-flight requests
//!   finish. [`RelayRole::status`] gives each Stargate replica's [`MemberState`] (`Joining`,
//!   `Member`, `NotMember { reason }`, `Unresponsive`), so the embedder can keep the replica
//!   unready while no Stargate counts it a member. Other rejections are counted
//!   ([`RelayStats`]) and logged, the first few per stream at `warn`.
//! - SDD 3.3, D-SG-21 (SRD RES-08, DSC-03, SVC-03): on `goAway` the tunnel drains (the client's
//!   drain: new streams refused, in-flight ones finish), the stream sends nothing more, and the
//!   connection's `go_away` signal tells a replica tunnel that follows the list not to redial.
//! - SDD 3.4, D-SG-23 (SRD MDL-07, DSC-11, UC-3) and SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): the
//!   pool's drain comes top-down, in Stargate's `drain` frame (protocol version 3), when a
//!   stream opens and whenever the pool's drain changes. Each stream keeps the latest one of its
//!   Stargate replica, and reports every announced model that is active as `draining` to that
//!   replica while it says the pool drains (the replica's own drain still reports every model
//!   draining). [`RelayRole::pool_drain`] merges the live streams' drains, draining if any says
//!   so, with the earliest deadline ([`PoolDrain`], [`RelayRole::pool_drain_watch`]); a stream's
//!   drain goes when the stream ends. The start, a change and the end of the pool drain are
//!   logged at `info` with the drain entries' names and the deadline, and `drain` frames are
//!   counted ([`RelayStats::drains_received`]). A `drain` takes no slot of the ack window and is
//!   not answered. The pool declaration carries no desired state any more, and `poolHello`
//!   announces none (D-PRL-06 retired, SDD 0.62).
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
//! item 10 (dial the other replicas after `goAway`) is discovery's (D-DSC-03,
//! `crate::discovery::TunnelSet`, feature `discovery`).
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
//! - A [`PoolDeclaration`] from the pool's declaration file ([`read_declaration`], the one
//!   bounded reader and parser of the file format both proxies read), and
//!   [`RelayRole::set_declaration`] when the file changes. When the file does not exist yet,
//!   [`RelayRole::builder_undeclared`]: the role starts withdrawn ([`NO_DECLARATION`]) and the
//!   first valid declaration joins; dial no tunnels until the role leaves `Withdrawn`.
//! - The same `TokenProvider` the tunnel client uses, and the same `ConnectedStargates`.
//! - Lifecycle calls: on SIGTERM, `report_replica_draining(timeout)` and then cancel the tunnel
//!   client's shutdown token; when the declaration is deleted, `withdraw(reason, timeout)` and
//!   then shut the tunnels down, but keep reading the declaration file: when it comes back with
//!   a higher generation, `set_declaration` returns the role to `Serving` (to `ReplicaDraining`
//!   if the replica reported draining; [`RelayRole::phase_watch`],
//!   [`RelayRole::withdrawn_generation`]), and the embedder dials its tunnels again. An embedder
//!   that decides before applying a file asks [`RelayRole::would_rejoin`] rather than copying
//!   the generation rule. The role also withdraws on its own, when a Stargate replica refuses
//!   its announcement with `pool withdrawn`: watch [`RelayRole::phase_watch`] and handle that
//!   [`RolePhase::Withdrawn`] as a deletion, except that the wait for Stargate's answers is
//!   [`RelayRole::await_withdrawn`] (it sends nothing; `withdraw` would send a real pool-wide
//!   `withdraw` if the role had rejoined meanwhile). On [`WithdrawnWait::NotWithdrawn`] keep the
//!   tunnels; otherwise shut them down, and keep reading the declaration file. The result
//!   describes the role when it was computed: an embedder whose `set_declaration` can run on
//!   another task (a separate declaration watcher) checks that [`RelayRole::phase`] is still
//!   [`RolePhase::Withdrawn`] right before it shuts the tunnels down, and keeps them otherwise.
//! - For status (D-DEP-12): [`RelayRole::status`] with [`MemberState::refusal_code`] for the
//!   membership metric, and [`RelayRole::withdrawal`] for the withdrawal's cause and generation.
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
//!   new connections, until a declaration with a higher generation arrives; Stargate then closes
//!   those connections after its hello timeout (one lease after a withdraw). The embedder is
//!   expected to shut its tunnels down, and to dial them again on a rejoin. A rejoin within the
//!   lease on still-open streams announces on them at once. A declaration whose generation is
//!   not higher (any generation is higher than none), or that has none, is stored and announced
//!   only after a restart: Stargate would refuse it (its tombstone for the withdrawn generation,
//!   or the incarnation fence).
//! - Design note (D-PRL-02): a `pool withdrawn` refusal withdraws the whole role, not only the
//!   stream that got it: a sibling replica that has not read the deletion yet stops announcing
//!   and dialing at once, instead of being closed and redialing every lease. Tombstones live in
//!   each Stargate replica's memory, so the role sends `withdraw` at the tombstone's generation on
//!   its other streams, which covers restarted and new Stargate replicas; the refusing stream
//!   sends nothing. The generation is the one Stargate's refusal names (`pool withdrawn at
//!   generation N`), else the refused announcement's (`pool withdrawn without a generation after
//!   this replica started`). A refusal of an announcement older than the declaration (recreated
//!   meanwhile, beyond the tombstone's generation) is superseded: the new generation is
//!   announced, in full.
//! - Design note (D-SEC-03): `tokenRefresh` is sent only when the provider returns a token that
//!   expires later than the one the stream presented; a token without a known expiry is never
//!   refreshed in band (projected service-account tokens always carry `exp`).
//! - Design note (D-API-05): a stream that Stargate ends, that fails, or whose Stargate stops
//!   answering drains its tunnel so the replica reconnects with a new control stream; a tunnel
//!   without one receives no requests. A refused hello does not: reconnecting cannot fix a
//!   permanent refusal and would only repeat the handshake, so the stream stays, retrying
//!   transient refusals itself. Stargate may still close it after its hello timeout; the
//!   replica then redials with its backoff, which a connection that lived less than
//!   `reset_after` does not reset.
//! - Design note (D-PRL-03): the window (4) leaves room for the hello, the full state after it
//!   and a `tokenRefresh` without waiting, and bounds what a slow Stargate works through to
//!   frames that each carry current state. Hello, `withdraw` and `tokenRefresh` take window
//!   slots like updates, ahead of them when several are due.
//! - Design note (D-PRL-01): when a member's re-announcement (a declaration change) is refused,
//!   Stargate keeps the announcement it accepted: the stream keeps publishing for those models
//!   and the status stays `Member`; the refusal is logged at `warn` and counted.
//! - Design note (D-DSC-03): a tunnel drained by `goAway` does not reset the reconnect backoff,
//!   so the replica does not redial the departing Stargate replica at once.
//! - Design note (D-PXY-06, D-SG-23): a pool drain does not refuse anything at the proxy. D-PXY-06
//!   says the proxy "accepts no new conversations", but a proxy cannot tell a new conversation
//!   from a continuing turn (the conversation key is Stargate's), and Stargate enforces the
//!   drain itself: it places no new conversations on a draining pool and sends its continuing
//!   turns until the deadline. So admission is unchanged, and whatever reaches the replica is
//!   served, direct clients included.
//! - Design note (D-PXY-06, D-SG-23): each stream reports its models as draining only while its
//!   own Stargate replica says the pool drains, not while any replica does (the merged
//!   [`RelayRole::pool_drain`]). Stargate offers a replica that reports `draining` only while its
//!   own drain set drains the pool (nvcf `tunnel/reverse/control/share.rs`, `routable_stats`), so
//!   a merged report would make every other Stargate replica stop routing to the pool at once,
//!   continuing turns included: a break-glass drain, written in one region, would become an
//!   immediate removal in every region, and a Stargate of protocol version 2, which never hears
//!   of the drain, would drop the pool. Per stream, the status each Stargate replica reads agrees
//!   with its own drain. For the same reason only an active model becomes `draining`: Stargate
//!   routes continuing turns to a draining model during a pool drain, and an inactive one is not
//!   served here.

mod declaration;
mod refusals;
mod role;
mod session;

#[cfg(test)]
pub(crate) mod tests;

pub use declaration::{
    ANNOUNCEMENT_STARGATE_ID_BYTES, DeclarationFileError, MAX_DECLARATION_FILE_BYTES,
    ParsedDeclaration, PoolDeclaration, ReadDeclaration, read_declaration,
};
pub use refusals::{
    REFUSAL_CODES, REFUSAL_INVALID_ANNOUNCEMENT, REFUSAL_NOT_AUTHORIZED, REFUSAL_OTHER,
    REFUSAL_POOL_WITHDRAWN, REFUSAL_REGISTRATION_CONFLICT, REFUSAL_ROUTING_KEY_CONFLICT,
    REFUSAL_STALE_INCARNATION, refusal_code,
};
#[cfg(feature = "discovery")]
pub(crate) use refusals::{SEED_IDENTITY_MAY_NOT_READ, SEED_TOKEN_NOT_ACCEPTED};
pub use role::{
    LoadSource, MemberState, NO_DECLARATION, PoolDrain, PoolDrainWatch, RelayRole,
    RelayRoleBuilder, RelayStats, RelayStatusWatch, RelayTiming, RolePhase, RolePhaseWatch,
    SystemClock, WallClock, Withdrawal, WithdrawalCause, WithdrawnWait,
};
pub use session::MAX_UNANSWERED_FRAMES;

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
