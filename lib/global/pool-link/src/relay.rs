// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool relay's core: the separate service, one Deployment per pool with at least two
//! replicas, active-active, that announces the pool to every Stargate replica, holds its lease,
//! reads every pool proxy replica's accounting feed, combines it with the pool-wide state, and
//! publishes the pool keyed by proxy replica (SDD 3.6, decided 2026-12-09, Appendix G).
//!
//! Only the separate relay is built: the relay role that ran inside every pool proxy (the
//! `control` module's `RelayRole`, protocol versions 2 and 3) is removed. Pool proxies keep
//! admission, accounting, drain handling and the serving tunnel; their tunnels carry requests
//! only, and their readiness, accounting and drain reach Stargate through their feed to the relay
//! (`crate::feed`) and the relay's control streams. One binary per backend kind assembles this
//! core: the Dynamo relay in dynamo, the Pylon relay in nvcf. This module depends on neither the
//! Dynamo runtime nor a Kubernetes client: the platform's inputs are traits
//! ([`ProxyRoster`], [`PoolStateSource`]). See `docs/relay.md` for how a binary is assembled.
//!
//! Implements:
//! - SDD 3.6, D-PRL-09 (SRD PRL-01, PRL-03, PRL-04, PRL-07, PRL-10, PSA-10): the relay core in
//!   pool-link: declaration reading (`crate::control::read_declaration`), announcement and lease
//!   on a control stream to every Stargate replica ([`Relay`], the tunnel client's
//!   [`crate::client::ControlStreamHook`], over `crate::discovery::TunnelSet`), the feed client
//!   ([`crate::feed::FeedClient`] into [`Relay::feed_sink`]), combining (complete or absent, per
//!   role; [`PoolView`]) and delta publication with revisions (`poolState`). Readiness:
//!   [`Relay::has_joined`]. The readiness mapping, model names and discovery scope are the Dynamo
//!   relay's ([`PoolStateSource`] documents the rules it must follow).
//! - SDD 3.6, D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): `poolHello` with the declaration (backend
//!   kind, features, routing key, models, weight, generation), the handshake's replica ID and
//!   incarnation (the relay replica's), and a fresh revision; sent first on each stream and again
//!   whenever an announced field changes.
//! - SDD 3.6, D-PRL-02 (SRD PRL-02, DSC-07): the stream is the lease renewal (with the proxies'
//!   serving tunnels, on Stargate's side); `withdraw` only when the declaration is deleted
//!   ([`Relay::withdraw`]), fenced by the declaration generation; a `pool withdrawn` refusal
//!   withdraws the relay at the tombstone's generation and sends `withdraw` on its other streams;
//!   a higher generation rejoins ([`Relay::set_declaration`]). A relay replica's own shutdown
//!   finishes its streams and sends nothing pool-wide.
//! - SDD 3.6, D-PRL-03 (SRD PRL-03, PRL-06, PRL-10), Q-12: change-driven publication coalesced to
//!   10 ms, a heartbeat every `heartbeatMs` that also refreshes the times of unchanged entries,
//!   ack-paced with at most [`MAX_UNANSWERED_FRAMES`] frames waiting; on a `poolHello` ack with
//!   `joined` the full state at once; and the full state every [`RelayTiming::full_refresh`]
//!   (30 s).
//! - SDD 3.6, D-PRL-04 (SRD PRL-04): every relay replica reports the whole pool keyed by proxy
//!   replica; each proxy replica's entry is whole, with the time its proxy sampled it, so
//!   Stargate keeps the newest fresh one across relay replicas without mixing fields.
//! - SDD 3.5, D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the roster ([`ProxyRoster`]) decides which
//!   proxy replicas are read and expected; a proxy in the roster without a fresh feed makes the
//!   totals absent, one that leaves it is dropped.
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): `tokenRefresh` of the relay's Stargate token before
//!   it expires.
//! - SDD 3.4, D-SG-23 (SRD MDL-07, DSC-11, UC-3): Stargate's `drain` arrives on the relay's
//!   streams; each stream reports the pool's active models as draining to its own Stargate
//!   replica, at the pool level only ([`Relay::pool_drain`] merges them for logs and metrics).
//!   Every proxy replica's entry keeps the proxy's own status, so Stargate reads a proxy's
//!   draining as its own shutdown (that replica takes nothing) and the pool-wide draining as the
//!   answer to its drain (continuing turns until the deadline). Stargate enforces; proxies need
//!   no drain frame.
//! - SDD 3.3, D-SG-21 (SRD RES-08, DSC-03, SVC-03): on `goAway` the relay's tunnel drains and is
//!   not redialed by a tunnel set that follows the list.
//! - SDD 5, D-DEP-12 (SRD MDL-16, MDL-02, OBS-11) and SDD 3.7, D-DSC-05 (SRD DSC-05, OBS-11):
//!   membership, refusal codes, withdrawal and coverage for the metrics the operators read, moved
//!   from the proxies ([`Relay::status`], [`MemberState::refusal_code`], [`Relay::withdrawal`],
//!   [`Relay::proxy_coverage`]; names in [`metrics`]); `connectedStargates` in every hello.
//! - SDD 3.5, D-PXY-13 (SRD PXY-12, PRC-03): building a relay starts nothing.
//!
//! # Contract followed
//!
//! The Stargate side is nvcf `src/libraries/rust/stargate/docs/pool-control-stream.md` and
//! `crates/stargate/src/tunnel/reverse/control.rs`; version 4 changes for Stargate are in the
//! `wire::control` docs: a relay identity (the `publish` right and a `publishes_for` mapping)
//! sends `poolState`, a proxy identity (`serve`) opens no control stream.
//!
//! # Design notes
//!
//! - Design note (D-SG-08): every state-changing frame and every heartbeat takes a fresh revision
//!   from one counter per process, so revisions increase within the incarnation across all
//!   streams.
//! - Design note (D-PRL-03, D-PRL-09): a relay heartbeat refreshes nothing by itself (unlike the
//!   proxies' `stateUpdate`): each entry carries the time its source observed it, and the
//!   heartbeat re-sends the entries whose times advanced (time-only for proxy replicas). A relay
//!   that still runs must not keep a proxy's or an engine's values fresh after they stopped
//!   reporting.
//! - Design note (D-PRL-03): the heartbeat publication goes out every heartbeat whatever changes
//!   went out meanwhile, so an idle proxy replica's entry stays fresh while another one changes
//!   constantly.
//! - Design note (D-PRL-02, D-PRL-04): a relay replica's shutdown reports no model as draining:
//!   the pool is not draining, and since Stargate keeps the newest relay report per proxy
//!   replica, a draining report from the replica that leaves could win over its siblings' reports.
//!   Its streams just finish; the lease and the other relay replicas keep the pool.
//! - Design note (D-PRL-01): when a member's re-announcement (a declaration change) is refused,
//!   Stargate keeps the announcement it accepted: the stream keeps publishing for those models.
//! - Design note (D-API-05): a stream that Stargate ends, that fails, or whose Stargate stops
//!   answering drains its tunnel so the relay reconnects with a new control stream. A refused
//!   hello does not: the stream retries transient refusals itself.
//! - Design note (D-PRL-09, D-SG-17): a full state larger than one frame goes out in consecutive
//!   frames (each a valid delta, the roster in the first), split by entry count and then by
//!   encoded size, which may exceed the ack window by the extra frames. One proxy replica's entry
//!   is never split; an entry that does not fit a frame on its own is dropped, logged at `error`
//!   and counted (`RelayStats::dropped_entries`), so no input makes the stream fail and the
//!   tunnel redial in a loop. Combined values stay within the wire's limits too (label unions,
//!   the roster, roles; see the `combine` docs).
//! - Design note (D-PRL-09, D-SG-07): values without an observation time never enter a total or
//!   a role's stats: they cannot be aged, and a periodic full refresh would otherwise make them
//!   look fresh at Stargate.

mod combine;
pub mod metrics;
mod role;
pub(crate) mod session;
mod sources;

#[cfg(test)]
pub(crate) mod tests;

use http::StatusCode;

pub use combine::{PoolView, ProxyCoverage, ProxyView};
pub use role::{
    MemberState, NO_DECLARATION, PoolDrain, PoolDrainWatch, Relay, RelayBuilder, RelayPhase,
    RelayPhaseWatch, RelayStats, RelayStatusWatch, RelayTiming, SystemClock, WallClock, Withdrawal,
    WithdrawalCause, WithdrawnWait,
};
pub use session::MAX_UNANSWERED_FRAMES;
pub use sources::{
    EngineState, InMemoryPoolState, InMemoryRoster, ModelReadiness, ModelSnapshot, PoolSnapshot,
    PoolStateSource, ProxyRoster,
};

use crate::client::{HandlerError, TunnelHandler, TunnelRequest, TunnelResponse};
use crate::refusal::{Refusal, RetryReason};

// D-PRL-09 (SRD PRL-01, PSA-10): a relay's tunnels carry its control stream only.
/// The relay's tunnel handler: a relay serves no requests (its identity has only the `publish`
/// right, so Stargate routes none to it). Should a request stream arrive anyway, it is refused
/// before any response byte with a retryable 503 (`upstream_unavailable`), so Stargate retries it
/// on a pool proxy.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRequests;

impl TunnelHandler for NoRequests {
    async fn handle(
        &self,
        request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let refusal = Refusal::new(
            StatusCode::SERVICE_UNAVAILABLE,
            RetryReason::UpstreamUnavailable,
        )
        .response(request.head.request_id(), None);
        response.send_head(refusal.status, refusal.headers).await?;
        response.send_body(refusal.body.into()).await?;
        Ok(())
    }
}
