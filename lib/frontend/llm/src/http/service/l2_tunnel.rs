// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo frontend's L2 tunnel handler: serves a request that Stargate sent over a pool-link
//! tunnel by calling the frontend's own axum router in process.
//!
//! Only requests that arrive over the tunnel go through this module. Direct HTTP clients of the
//! frontend never reach it, so their status codes (529, 429, 503) and header handling, including
//! `x-dynamo-request-priority`, are unchanged (SDD 3.5, D-PXY-13).
//!
//! Implements:
//! - SDD 3.5, D-PXY-02 (SRD PXY-02, PXY-03, BKD-01, BKD-02, BKD-03): [`FrontendTunnelHandler`] is
//!   pool-link's `TunnelHandler` for the Dynamo backend kind. The tunnel request becomes an
//!   `http::Request` whose body streams from the tunnel, and goes through
//!   [`HttpService::router`] as a tower service: every handler step runs (parsing, nvext policy,
//!   metrics, SSE shaping, disconnect monitoring) and there is no loopback hop. The response
//!   streams back frame by frame.
//! - SDD 3.5, D-PXY-12 (SRD PXY-05, PXY-06, ING-11): pool-link's required-header check
//!   ([`headers::validate_required_headers`]: `x-request-id`, `x-model`, `x-input-tokens`, and a
//!   well-formed `x-priority`), answered with a non-retryable 400 `invalid_request` as Pylon does.
//! - SDD 3.5, D-PXY-07 and D-PXY-12 (SRD PXY-05, PXY-06, ING-11): pool-link's header policy, before
//!   the router: hop-by-hop, `x-stargate-*` and inbound engine priority headers are removed
//!   ([`headers::engine_request_headers`]), and `x-priority` becomes `x-dynamo-request-priority`
//!   plus `x-dynamo-request-strict-priority: 0` ([`headers::apply_dynamo_priority_headers`]).
//!   After it, the response relay filter ([`headers::relay_response_headers`]) and the
//!   served-by headers ([`headers::insert_served_by_headers`], SDD 3.1, D-API-09, SRD ING-13).
//! - SDD 3.5, D-PXY-08 (SRD PXY-14): `x-dynamo-session-id` is set from the conversation key when
//!   the caller sent no session key of its own ([`headers::engine_session_id`]), so Dynamo's
//!   session affinity keeps a conversation on the replica holding its prefix (D-SG-32).
//! - SDD 3.1, D-API-10 and SDD 3.5, D-PXY-03 (SRD ING-06, ING-07, PXY-04, OVL-03, BKD-08): a
//!   non-success response is mapped at the tunnel boundary with
//!   [`refusal::refusal_from_dynamo_frontend`]. The overload status is the one the frontend
//!   answers with ([`dynamo_error::http::overload_status_code`]). Every transient refusal about
//!   this replica's state carries `x-stargate-retry-after-ms` ([`DEFAULT_REFUSAL_RETRY_AFTER_MS`]
//!   when the frontend sent no `Retry-After`); the deadline refusal (D-SG-03, below) carries
//!   none. A 404 for a model this replica has not registered is:
//!   - a transient 503 `model_generation_unavailable` refusal when the pool declares the model
//!     ([`FrontendTunnelHandler::with_declared_models`]): the model is missing on this replica
//!     only (it has not discovered it yet, or its workers failed), and the pool's other replicas
//!     may serve it;
//!   - the `upstream_model_unregistered` refusal with scope `evict` only when the pool does not
//!     declare it either: then no replica of the pool serves it.
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-09): a draining frontend answers every new tunnel request
//!   with pool-link's `draining` refusal before the router; the tunnel client does the same for
//!   streams that arrive after its own shutdown started.
//! - SDD 3.2, D-SG-05 (SRD ING-10; also BKD-02, stop work on cancellation): when Stargate stops
//!   or resets the stream, the router future or the response body is dropped, which cancels the
//!   request exactly as an HTTP client disconnect does (`dynamo_http_server::disconnect`). The
//!   same happens when one response write waits longer than the write-idle timeout
//!   (`DYN_HTTP_WRITE_IDLE_TIMEOUT_SECS`, default 120 s, the HTTP listener's bound on a stalled
//!   client): a Stargate that stops reading without stopping the stream cannot hold the request,
//!   its engine context and its KV cache.
//! - SDD 3.2, D-SG-03 (SRD ING-09, OVL-04): Stargate's first-byte deadline,
//!   `x-stargate-deadline-ms` (absolute Unix milliseconds), read before pool-link's header policy
//!   strips it (`StargateDeadline`). A deadline already passed on arrival is answered before the
//!   router is called; otherwise the router future is dropped at the deadline if the frontend
//!   has not produced its response head by then, which cancels the engine request. Both answers
//!   are pool-link's retryable 504 refusal with reason `queue_deadline`
//!   (`RetryReason::QueueDeadline`, scope `transient`), as Pylon's `send_deadline_response`
//!   (nvcf `pylon-lib/src/quic_http_tunnel/core.rs`), so Stargate can try another pool within
//!   its own deadline; both are logged at `warn` and counted ([`TunnelRefusals`]). A malformed
//!   value is a non-retryable 400 `invalid_request`. Without the header nothing changes
//!   (released Stargates).
//! - SDD 3.5, D-PXY-03 (SRD PXY-04, OVL-03), SDD 4.6, D-OBS-04 (SRD OBS-04): every refusal the
//!   handler sends (draining, the declared-model 503, a mapped frontend response, the deadline
//!   refusal) is counted by reason and status ([`TunnelRefusals`]), exported as
//!   `dynamo_frontend_l2_refusals_total` (`crate::l2::metrics`), the counterpart of Pylon's
//!   `retryable_responses_total{reason, status}`. The tunnel client's own `draining` refusals
//!   for streams that arrive after its shutdown started never reach the handler and are not
//!   counted.
//!
//! # Compatibility kept
//!
//! - Refusal headers, their values and the response relay filter are pool-link's, so a Dynamo
//!   pool refuses as Pylon does in front of the same graph (BKD-08), and today's Stargate parses
//!   the headers unchanged. Today's Stargate retries only 429 and 503
//!   (`ProxyRetryConfig.retryable_status_codes`, nvcf `http_proxy/retry.rs`), so a 529
//!   `upstream_overloaded` refusal and a 404 `evict` refusal reach its client as they are; the L2
//!   Stargate must act on the refusal signal whatever the status.
//! - The request reaches the router as HTTP/1.1 with the caller's path and query, exactly as a
//!   direct client's would; nothing else in the request is rewritten.
//!
//! # Design notes
//!
//! - Design note (D-API-10, D-PXY-03): a mapped refusal keeps the frontend's own status and error
//!   body and adds the refusal signal headers ([`Refusal::insert_signal_headers`]), the way Pylon
//!   relays a retryable engine response. It carries no `x-stargate-error-code`: the frontend's
//!   body is an engine answer, not an L2-generated error (D-API-03). The refusals generated here
//!   (`draining`, the declared-model 503 and the 400 `invalid_request`) use pool-link's complete
//!   responses.
//! - Design note (D-API-10): the SDD makes the model manager's "not registered" the positive
//!   signal for scope `evict`, but that signal is one replica's while `evict` acts on the whole
//!   pool. A replica that has not finished discovery would evict a model its siblings serve. With
//!   a pool declaration the frontend therefore evicts only for a model that is neither declared
//!   nor registered; the L2 start also holds the tunnel until the first discovery sync settles
//!   (`crate::l2::start`).
//! - Design note (D-PXY-03): the frontend sets no `Retry-After` on 529, 429 or 503, so the
//!   retry-after of a mapped transient refusal is [`DEFAULT_REFUSAL_RETRY_AFTER_MS`], the value
//!   pool-link's `draining` refusal uses.
//! - Design note (D-SG-03, D-PXY-03): the deadline refusal carries no
//!   `x-stargate-retry-after-ms`, as Pylon's, although D-PXY-03 gives every refusal one. A
//!   retry-after asks Stargate to hold back from this pool, but the deadline is the request's
//!   own, not a fact about the pool: when the clocks agree, Stargate's deadline has passed too
//!   and it retries nothing, and a pool held back for it would lose requests that have time to
//!   spare. Retryable, because when this host's clock runs ahead of Stargate's, a request still
//!   inside Stargate's deadline can be served by another pool; the `warn` log says whether the
//!   deadline had passed on arrival, which points at such a skew. The engine request is
//!   cancelled before any response byte, so a retry cannot duplicate an answer.
//! - Design note (D-SG-03): the deadline bounds the wait for the response head only, as Pylon's
//!   (`EngineDeadline` in nvcf `pylon-lib`, the same contract): it is the caller's first-byte
//!   deadline. The frontend's streaming handlers commit their head after peeking the first
//!   backend event (`DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS`), so an engine that queues before its
//!   first token is bounded too, up to that peek. The deadline is wall-clock time from Stargate's
//!   host: a clock ahead of Stargate's cancels early by the skew, which NTP keeps to
//!   milliseconds; Stargate enforces the same deadline on its own clock.
//! - Design note (D-PXY-03, refusals verification): the refusals are the frontend's 503, 529,
//!   429 and 504 (a worker side timeout; connecting and waiting for a worker cannot be told
//!   apart at the tunnel, nor from a deadline error, and all end before any response byte; a
//!   response timeout can leave the first attempt running on its worker, which costs engine work
//!   only, and the retries are bounded by Stargate's attempt bound, one sibling hop per pool, its
//!   deadline and its replica penalty, but can amplify load up to about 3x when every replica is
//!   slow until the fleet retry budget exists), and the 404 rules above; the
//!   frontend's 500 is not a refusal and stays final. A 404 for a registered model, which a
//!   frontend without `DYN_ENABLE_ANTHROPIC_API` answers to `/v1/messages`, is not a refusal
//!   either (no `format_not_served` exists, D-PXY-14). A declared model missing on this replica
//!   only is `model_generation_unavailable`, which Stargate retries on a sibling replica of the
//!   pool first, as it does for `draining`; `upstream_unavailable` (no worker, 504) is retried
//!   the same way now. See `docs/l2-verify/refusals.md` in the nvcf Stargate tree.
//! - Not here: Pylon's first-output and between-chunk timeouts (D-PXY-10).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, StatusCode, Uri, Version};
use bytes::Bytes;
use dynamo_pool_link::client::{
    DRAINING_RETRY_AFTER_MS, HandlerError, RequestBody, RequestHead, StreamError, TunnelHandler,
    TunnelRequest, TunnelResponse, draining_refusal,
};
use dynamo_pool_link::headers::{self, DEFAULT_PRIORITY_CEILING, ServedBy};
use dynamo_pool_link::refusal::{
    self, DynamoOverloadStatus, ErrorCode, ErrorResponse, HEADER_STARGATE_RETRYABLE, Refusal,
    RefusalScope, RetryReason, l2_error_response,
};
use http_body_util::BodyExt as _;
use parking_lot::Mutex;
use tower::ServiceExt as _;

use super::service_v2::{HttpService, State};

// D-API-10 (SRD PXY-04, BKD-08), D-PRL-01 (SRD PRL-01): the pool's current declaration, shared
// by the tunnel handler (eviction rule) and the relay load source (one share per name).
/// The model names the pool currently declares. Cheap to clone; clones share the names, so the
/// L2 start replaces them for every holder when the declaration file changes.
#[derive(Clone, Debug, Default)]
pub struct DeclaredModels(Arc<parking_lot::RwLock<Vec<String>>>);

impl DeclaredModels {
    /// Declared `names`, in declaration order.
    pub fn new<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let declared = Self::default();
        declared.replace(names);
        declared
    }

    /// Replaces the names (a changed declaration).
    pub fn replace<I, S>(&self, names: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        *self.0.write() = names.into_iter().map(Into::into).collect();
    }

    /// Whether `model` is declared.
    pub fn contains(&self, model: &str) -> bool {
        self.0.read().iter().any(|name| name == model)
    }

    /// The names, in declaration order.
    pub fn names(&self) -> Vec<String> {
        self.0.read().clone()
    }
}

// D-PXY-03 (SRD PXY-04, OVL-03): every transient refusal says when to come back.
/// `x-stargate-retry-after-ms` of a mapped transient refusal when the frontend sent no
/// `Retry-After` (1 s, pool-link's `DRAINING_RETRY_AFTER_MS`): short, because the refusal is
/// about this replica, and the pool's other replicas keep serving.
pub const DEFAULT_REFUSAL_RETRY_AFTER_MS: u64 = DRAINING_RETRY_AFTER_MS;

// D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04), D-SG-03 (SRD ING-09): the refusals a
// pool proxy replica sends, counted as Pylon counts its retryable responses.
/// The refusals a [`FrontendTunnelHandler`] sent to Stargate, by retry reason (pool-link's
/// [`RetryReason`] wire value) and HTTP status. Cheap to clone; clones share the counts, so the
/// L2 metrics read what the handler records (`crate::l2::metrics`).
///
/// The series a handler can produce exist from its construction, at zero ([`Self::seeded`]),
/// each with its own atomic counter, so recording one takes no lock even in an overload storm,
/// when refusals are most frequent. A pair that was not seeded (a reason pool-link adds later)
/// is counted under a lock and appears on its first use, so the label set stays bounded by
/// pool-link's reasons and the statuses the frontend maps (at most a few series). Successful
/// requests never touch the counts.
#[derive(Clone, Debug, Default)]
pub struct TunnelRefusals(Arc<RefusalCounts>);

/// The counts behind [`TunnelRefusals`].
#[derive(Debug, Default)]
struct RefusalCounts {
    /// The seeded pairs, fixed at construction; at most six, so a linear search finds one.
    seeded: Vec<((&'static str, u16), AtomicU64)>,
    /// Pairs that were not seeded.
    other: Mutex<BTreeMap<(&'static str, u16), u64>>,
}

impl TunnelRefusals {
    /// Counts with every (reason, status) pair a handler mapping `overload_status` can send, at
    /// zero: `draining` 503, `upstream_unavailable` 503 and 504 (an engine side timeout),
    /// `model_generation_unavailable` 503 (a declared model missing here), `upstream_overloaded`
    /// at the overload
    /// status, `queue_deadline` 429 (the frontend's own queue deadline, unless 429 is the
    /// overload status) and 504 (Stargate's deadline, D-SG-03), and
    /// `upstream_model_unregistered` 404.
    pub fn seeded(overload_status: StatusCode) -> Self {
        let mut pairs = vec![
            (RetryReason::Draining, StatusCode::SERVICE_UNAVAILABLE),
            (
                RetryReason::UpstreamUnavailable,
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                RetryReason::UpstreamUnavailable,
                StatusCode::GATEWAY_TIMEOUT,
            ),
            (
                RetryReason::ModelGenerationUnavailable,
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (RetryReason::UpstreamOverloaded, overload_status),
            (RetryReason::QueueDeadline, StatusCode::GATEWAY_TIMEOUT),
            (
                RetryReason::UpstreamModelUnregistered,
                StatusCode::NOT_FOUND,
            ),
        ];
        if overload_status != StatusCode::TOO_MANY_REQUESTS {
            pairs.push((RetryReason::QueueDeadline, StatusCode::TOO_MANY_REQUESTS));
        }
        let mut seeded: Vec<((&'static str, u16), AtomicU64)> = Vec::with_capacity(pairs.len());
        for (reason, status) in pairs {
            let key = (reason.as_str(), status.as_u16());
            if seeded.iter().all(|(seen, _)| *seen != key) {
                seeded.push((key, AtomicU64::new(0)));
            }
        }
        Self(Arc::new(RefusalCounts {
            seeded,
            other: Mutex::default(),
        }))
    }

    /// Counts one refusal sent.
    pub fn record(&self, refusal: &Refusal) {
        let key = (refusal.reason.as_str(), refusal.status.as_u16());
        match self.0.seeded.iter().find(|(seeded, _)| *seeded == key) {
            Some((_, count)) => {
                count.fetch_add(1, Ordering::Relaxed);
            }
            None => *self.0.other.lock().entry(key).or_insert(0) += 1,
        }
    }

    /// Every (reason, status, count), ordered by reason, then status.
    pub fn counts(&self) -> Vec<(&'static str, u16, u64)> {
        let mut counts: Vec<_> = self
            .0
            .seeded
            .iter()
            .map(|((reason, status), count)| (*reason, *status, count.load(Ordering::Relaxed)))
            .chain(
                self.0
                    .other
                    .lock()
                    .iter()
                    .map(|(&(reason, status), &count)| (reason, status, count)),
            )
            .collect();
        counts.sort_unstable_by_key(|&(reason, status, _)| (reason, status));
        counts
    }

    /// Refusals sent with `reason` and `status`; 0 for a pair never sent.
    pub fn count(&self, reason: RetryReason, status: StatusCode) -> u64 {
        let key = (reason.as_str(), status.as_u16());
        match self.0.seeded.iter().find(|(seeded, _)| *seeded == key) {
            Some((_, count)) => count.load(Ordering::Relaxed),
            None => self.0.other.lock().get(&key).copied().unwrap_or(0),
        }
    }
}

// D-PXY-02 (SRD PXY-02, PXY-03, BKD-01, BKD-02, BKD-03): the Dynamo adapter of pool-link's
// handler trait.
/// Serves tunnel requests through the frontend's own router, in process.
///
/// Built from the [`HttpService`] it serves for ([`Self::new`]); cheap to share (the tunnel
/// client wraps it in an `Arc` and calls it once per request stream, concurrently). Building one
/// starts nothing (D-PXY-13).
pub struct FrontendTunnelHandler {
    /// [`HttpService::router`] with its state applied once, as the HTTP listener does.
    router: axum::Router,
    state: Arc<State>,
    overload_status: DynamoOverloadStatus,
    priority_ceiling: u32,
    /// The pool's declared model names (see [`Self::with_declared_models`]).
    declared: DeclaredModels,
    /// Longest wait for one response write (see [`Self::with_write_idle_timeout`]).
    write_idle_timeout: Duration,
    /// Every refusal sent, counted (see [`Self::refusals`]).
    refusals: TunnelRefusals,
}

impl std::fmt::Debug for FrontendTunnelHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrontendTunnelHandler")
            .field("overload_status", &self.overload_status)
            .field("priority_ceiling", &self.priority_ceiling)
            .field("declared", &self.declared)
            .field("write_idle_timeout", &self.write_idle_timeout)
            .finish_non_exhaustive()
    }
}

/// What the handler does with a frontend response that is a refusal.
enum Mapped {
    /// Relay the frontend's response with these refusal signal headers.
    Signal(Refusal),
    /// Answer with this refusal's own response instead ([`Refusal::response`]).
    Replace(Refusal),
}

impl FrontendTunnelHandler {
    /// A handler for `service`, mapping the overload status the frontend answers with
    /// (`DYN_HTTP_OVERLOAD_STATUS_CODE`, default 529), with no declared models and the HTTP
    /// listener's write-idle timeout.
    pub fn new(service: &HttpService) -> Self {
        Self::with_overload_status(service, dynamo_error::http::overload_status_code())
    }

    /// A handler for `service` that treats `overload_status` as "all workers busy". pool-link
    /// accepts only 429, 503 or 529 there (`DynamoOverloadStatus`); any other value would make
    /// every request with that status retryable, so it is replaced by 529 with a warning, and
    /// responses with that status then pass through unmapped.
    pub fn with_overload_status(service: &HttpService, overload_status: StatusCode) -> Self {
        let overload_status =
            DynamoOverloadStatus::try_from(overload_status).unwrap_or_else(|error| {
                tracing::warn!(
                    %error,
                    "L2 tunnel: the frontend's overload status cannot be a refusal; \
                     mapping 529 instead"
                );
                DynamoOverloadStatus::default_status()
            });
        Self {
            router: service.router().with_state(()),
            state: service.state_clone(),
            overload_status,
            priority_ceiling: DEFAULT_PRIORITY_CEILING,
            declared: DeclaredModels::default(),
            write_idle_timeout: dynamo_http_server::server::write_idle_timeout(),
            refusals: TunnelRefusals::seeded(overload_status.status()),
        }
    }

    // D-API-10 (SRD PXY-04, BKD-08): only an undeclared, unregistered model evicts.
    /// The pool's declared model names (its declaration's `models`, kept current by the L2
    /// start). A 404 for a declared model this replica has not registered is a transient
    /// refusal, never an eviction.
    pub fn with_declared_models(mut self, declared: DeclaredModels) -> Self {
        self.declared = declared;
        self
    }

    // BKD-02: a stalled reader cannot hold a request.
    /// The longest one response write (head or body chunk) may wait for Stargate to take it;
    /// past it the stream is reset and the request cancelled. Default: the HTTP listener's
    /// write-idle timeout (`DYN_HTTP_WRITE_IDLE_TIMEOUT_SECS`, 120 s).
    pub fn with_write_idle_timeout(mut self, timeout: Duration) -> Self {
        self.write_idle_timeout = timeout;
        self
    }

    /// The overload status this handler maps to `upstream_overloaded`.
    pub fn overload_status(&self) -> StatusCode {
        self.overload_status.status()
    }

    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): the counts the L2 metrics export.
    /// The refusals this handler has sent, shared: take it before the tunnel client takes the
    /// handler, and every later refusal shows in it.
    pub fn refusals(&self) -> TunnelRefusals {
        self.refusals.clone()
    }

    // D-API-10 (SRD PXY-04, BKD-08), D-PXY-03 (SRD PXY-04, OVL-03): the frontend's 529 / 429 /
    // 503 / unregistered-model 404 become refusals at the tunnel boundary only.
    /// The refusal for a frontend response, if its status is one (module docs). The model
    /// manager is read only for a 404, and an absent `x-model` gives no signal, so such a 404
    /// passes through.
    fn refusal_for(
        &self,
        status: StatusCode,
        response_headers: &HeaderMap,
        model: Option<&str>,
    ) -> Option<Mapped> {
        if status.is_success() {
            return None;
        }
        let now = SystemTime::now();
        if status == StatusCode::NOT_FOUND {
            let model = model?;
            if self.state.manager().has_registered_model(model) {
                return None;
            }
            if self.declared.contains(model) {
                // D-API-10 (SRD PXY-04): declared by the pool, missing on this replica only.
                // D-SG-04 (SRD ING-08, SEL-08): `model_generation_unavailable`, the reason
                // Pylon sends for a model this replica does not serve yet, which Stargate
                // retries on a sibling replica of the pool first; `upstream_unavailable` would
                // be read as the pool's.
                let refusal = Refusal::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    RetryReason::ModelGenerationUnavailable,
                )
                .with_retry_after_ms(Some(DEFAULT_REFUSAL_RETRY_AFTER_MS));
                return Some(Mapped::Replace(refusal));
            }
            return refusal::refusal_from_dynamo_frontend(
                status,
                response_headers,
                self.overload_status,
                false,
                now,
            )
            .map(Mapped::Signal);
        }
        // D-PXY-03 (SRD PXY-04, OVL-03): the frontend's 504 is a worker side timeout (connecting
        // to a worker, or no response from it) before any response byte, since Stargate's own
        // deadline is answered by the handler (`StargateDeadline`). The tunnel sees only the
        // status, which the two timeouts share, so both are the transient `upstream_unavailable`
        // refusal: Stargate tries a sibling replica, then another pool. A 500 stays final.
        if status == StatusCode::GATEWAY_TIMEOUT {
            let refusal = Refusal::new(status, RetryReason::UpstreamUnavailable)
                .with_retry_after_ms(Some(DEFAULT_REFUSAL_RETRY_AFTER_MS));
            return Some(Mapped::Signal(refusal));
        }
        let mut refusal = refusal::refusal_from_dynamo_frontend(
            status,
            response_headers,
            self.overload_status,
            true,
            now,
        )?;
        // D-PXY-03 (SRD PXY-04): a transient refusal always carries a retry-after.
        if refusal.scope == RefusalScope::Transient && refusal.retry_after_ms.is_none() {
            refusal = refusal.with_retry_after_ms(Some(DEFAULT_REFUSAL_RETRY_AFTER_MS));
        }
        Some(Mapped::Signal(refusal))
    }

    /// Waits at most the write-idle timeout for one response write.
    async fn bounded<T>(
        &self,
        write: impl Future<Output = Result<T, StreamError>>,
    ) -> Result<T, HandlerError> {
        match tokio::time::timeout(self.write_idle_timeout, write).await {
            Ok(written) => Ok(written?),
            Err(_) => Err(format!(
                "Stargate took no response bytes for {:?}; resetting the stream",
                self.write_idle_timeout
            )
            .into()),
        }
    }

    /// Sends `refusal`'s complete response ([`Refusal::response`]) and counts it.
    async fn send_refusal(
        &self,
        response: &mut TunnelResponse,
        refusal: Refusal,
        request_id: Option<&str>,
        model: Option<&str>,
    ) -> Result<(), HandlerError> {
        self.refusals.record(&refusal);
        self.send_complete(response, refusal.response(request_id, model))
            .await
    }

    // D-SG-03 (SRD ING-09, OVL-04): Stargate's deadline passed before a response head, answered
    // as Pylon's `send_deadline_response` answers it.
    /// Answers a request whose Stargate deadline passed, on arrival (`on_arrival`) or before the
    /// frontend's response head, with the retryable 504 `queue_deadline` refusal
    /// ([`StargateDeadline::refusal`]), logged at `warn` and counted. The caller has already
    /// dropped the request (the router future, or the body on arrival), so nothing reached, or
    /// still runs on, an engine.
    async fn send_deadline_refusal(
        &self,
        response: &mut TunnelResponse,
        deadline: StargateDeadline,
        on_arrival: bool,
        request_id: Option<&str>,
        model: Option<&str>,
    ) -> Result<(), HandlerError> {
        tracing::warn!(
            request_id = request_id.unwrap_or_default(),
            model = model.unwrap_or_default(),
            deadline_unix_ms = deadline.unix_ms,
            on_arrival,
            "L2 tunnel: no response head before Stargate's deadline; request refused as \
             retryable queue_deadline. A deadline already passed on arrival suggests this host's \
             clock runs ahead of Stargate's"
        );
        self.send_refusal(response, StargateDeadline::refusal(), request_id, model)
            .await
    }

    /// Sends a complete response generated here (a refusal or an L2 error).
    async fn send_complete(
        &self,
        response: &mut TunnelResponse,
        answer: ErrorResponse,
    ) -> Result<(), HandlerError> {
        self.bounded(response.send_head(answer.status, answer.headers))
            .await?;
        self.bounded(response.send_body(Bytes::from(answer.body)))
            .await?;
        response.finish()?;
        Ok(())
    }

    // D-PXY-02 (SRD PXY-03, BKD-02): stream the frontend's response; stop the work when Stargate
    // stops reading.
    /// Sends every data frame of `body` as one tunnel body frame, then finishes the response.
    /// Returns an error, so the stream is reset, when Stargate stopped the stream or stalled a
    /// write past the write-idle timeout (the body is then dropped, which cancels the request),
    /// or when the body failed mid-stream.
    async fn stream_response_body(
        &self,
        mut body: Body,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let stopped = response.stopped();
        tokio::pin!(stopped);
        loop {
            let frame = tokio::select! {
                biased;
                () = &mut stopped => return Err(cancelled()),
                frame = body.frame() => frame,
            };
            let Some(frame) = frame else {
                break;
            };
            // Trailers are not relayed: the tunnel framing carries none (pool-link `client`).
            if let Ok(chunk) = frame?.into_data()
                && !chunk.is_empty()
            {
                self.bounded(response.send_body(chunk)).await?;
            }
        }
        response.finish()?;
        Ok(())
    }
}

impl TunnelHandler for FrontendTunnelHandler {
    async fn handle(
        &self,
        request: TunnelRequest,
        response: &mut TunnelResponse,
    ) -> Result<(), HandlerError> {
        let TunnelRequest { head, body } = request;
        let request_id = head.request_id().map(str::to_owned);
        let model = request_model(&head.headers).map(str::to_owned);

        // D-PXY-06 (SRD PXY-09, MDL-09): a draining replica refuses before any work, so Stargate
        // retries elsewhere instead of reading the readiness gate's 503 as "no worker".
        if !self.state.is_ready() {
            drop(body);
            return self
                .send_refusal(
                    response,
                    draining_refusal(),
                    request_id.as_deref(),
                    model.as_deref(),
                )
                .await;
        }

        // D-PXY-12 (SRD ING-11, PXY-06): the required and typed headers, as Pylon checks them.
        let rank = match headers::validate_required_headers(&head.headers) {
            Ok(required) => required.priority,
            Err(error) => {
                drop(body);
                let answer =
                    invalid_request(request_id.as_deref(), model.as_deref(), &error.to_string());
                return self.send_complete(response, answer).await;
            }
        };

        // D-SG-03 (SRD ING-09): Stargate's deadline, read before the header policy strips it; a
        // deadline already past never reaches the router and is a retryable `queue_deadline`
        // refusal; a malformed one is the caller's error, not retried.
        let deadline = match StargateDeadline::from_headers(&head.headers, SystemTime::now()) {
            Ok(deadline) => deadline,
            Err(error) => {
                drop(body);
                let answer =
                    invalid_request(request_id.as_deref(), model.as_deref(), &error.to_string());
                return self.send_complete(response, answer).await;
            }
        };
        if let Some(deadline) = deadline
            && deadline.has_passed()
        {
            drop(body);
            return self
                .send_deadline_refusal(
                    response,
                    deadline,
                    true,
                    request_id.as_deref(),
                    model.as_deref(),
                )
                .await;
        }

        let engine_request =
            match engine_request(&head, tunnel_body(body), rank, self.priority_ceiling) {
                Ok(engine_request) => engine_request,
                Err(error) => {
                    let message = format!("invalid tunnel request: {error}");
                    let answer = invalid_request(request_id.as_deref(), model.as_deref(), &message);
                    return self.send_complete(response, answer).await;
                }
            };

        // D-SG-05 (SRD ING-10): Stargate cancelled before the head; dropping the router future
        // cancels the request as an HTTP disconnect does (BKD-02). D-SG-03 (SRD ING-09): so does
        // Stargate's deadline, answered with the retryable 504 `queue_deadline` refusal.
        let routed = tokio::select! {
            biased;
            () = response.stopped() => return Err(cancelled()),
            () = StargateDeadline::reached(deadline) => {
                let deadline = deadline.expect("reached only with a deadline");
                return self
                    .send_deadline_refusal(
                        response,
                        deadline,
                        false,
                        request_id.as_deref(),
                        model.as_deref(),
                    )
                    .await;
            }
            routed = self.router.clone().oneshot(engine_request) => routed,
        };
        let routed = match routed {
            Ok(routed) => routed,
            Err(infallible) => match infallible {},
        };
        let (parts, frontend_body) = routed.into_parts();

        // D-PXY-12 (SRD PXY-05, PXY-06): relay filter, then served-by (D-API-09, SRD ING-13).
        let mut relayed = headers::relay_response_headers(&parts.headers);
        headers::insert_served_by_headers(
            &mut relayed,
            &ServedBy {
                request_id: request_id.as_deref(),
                ..ServedBy::default()
            },
        );
        match self.refusal_for(parts.status, &parts.headers, model.as_deref()) {
            Some(Mapped::Signal(refusal)) => {
                tracing::debug!(
                    request_id = request_id.as_deref().unwrap_or_default(),
                    status = parts.status.as_u16(),
                    reason = %refusal.reason,
                    scope = %refusal.scope,
                    "L2 tunnel: frontend response mapped to a refusal"
                );
                refusal.insert_signal_headers(&mut relayed);
                self.refusals.record(&refusal);
            }
            Some(Mapped::Replace(refusal)) => {
                tracing::debug!(
                    request_id = request_id.as_deref().unwrap_or_default(),
                    model = model.as_deref().unwrap_or_default(),
                    "L2 tunnel: declared model not registered on this replica; refusing"
                );
                drop(frontend_body);
                return self
                    .send_refusal(response, refusal, request_id.as_deref(), model.as_deref())
                    .await;
            }
            None => {}
        }
        self.bounded(response.send_head(parts.status, relayed))
            .await?;
        self.stream_response_body(frontend_body, response).await
    }
}

fn cancelled() -> HandlerError {
    "request cancelled by Stargate".into()
}

// D-SG-03 (SRD ING-09, OVL-04): Stargate's first-byte deadline, on the runtime's clock.
/// `x-stargate-deadline-ms` (absolute Unix milliseconds, Stargate's wall clock), placed on the
/// runtime's monotonic clock when the request arrived. Compatibility kept: the contract and the
/// answer are Pylon's (`EngineDeadline` and `send_deadline_response`, nvcf
/// `pylon-lib/src/quic_http_tunnel/core.rs`), so both pool kinds refuse alike and Stargate's
/// retry rule for a pool deadline refusal (`queue_deadline`, nvcf `http_proxy/retry.rs`) applies
/// to both.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StargateDeadline {
    /// The deadline, Unix milliseconds, as Stargate sent it.
    unix_ms: u64,
    /// The same instant on the runtime's clock.
    at: tokio::time::Instant,
}

impl StargateDeadline {
    /// The deadline in `inbound`, if any, placed on the runtime clock against the wall clock
    /// `now`. A malformed header is an error (pool-link `headers::parse_deadline_ms`).
    pub(crate) fn from_headers(
        inbound: &HeaderMap,
        now: SystemTime,
    ) -> Result<Option<Self>, headers::RequiredHeaderError> {
        let Some(unix_ms) = headers::parse_deadline_ms(inbound)? else {
            return Ok(None);
        };
        let now_ms = now.duration_since(UNIX_EPOCH).map_or(0, |since| {
            u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
        });
        let remaining = Duration::from_millis(unix_ms.saturating_sub(now_ms));
        Ok(Some(Self {
            unix_ms,
            at: tokio::time::Instant::now() + remaining,
        }))
    }

    /// Whether the deadline has passed.
    pub(crate) fn has_passed(&self) -> bool {
        tokio::time::Instant::now() >= self.at
    }

    /// Completes at `deadline`; never without one.
    async fn reached(deadline: Option<Self>) {
        match deadline {
            Some(deadline) => tokio::time::sleep_until(deadline.at).await,
            None => std::future::pending().await,
        }
    }

    // D-SG-03 (SRD ING-09, OVL-04): retryable, so another pool can serve within Stargate's own
    // deadline; no retry-after, since the deadline is the request's, not the pool's (module
    // docs).
    /// The refusal at the deadline: 504, reason `queue_deadline`, retryable, scope `transient`,
    /// no retry-after; exactly Pylon's (`Refusal::new(504, QueueDeadline)`). Its response
    /// ([`Refusal::response`]) carries `x-stargate-error-code: queue_deadline` and pool-link's
    /// OpenAI error body with origin `l2`.
    pub(crate) fn refusal() -> Refusal {
        Refusal::new(StatusCode::GATEWAY_TIMEOUT, RetryReason::QueueDeadline)
    }
}

// D-PXY-12 (SRD ING-11, PXY-06), D-API-03 (SRD ING-06): a malformed tunnel request is the
// caller's error, not the pool's, so it is not retried on another pool.
/// The 400 `invalid_request` answer, marked not retryable (`x-stargate-retryable: false`).
fn invalid_request(request_id: Option<&str>, model: Option<&str>, message: &str) -> ErrorResponse {
    let mut answer = l2_error_response(
        ErrorCode::InvalidRequest,
        request_id,
        model,
        Some(message),
        None,
    );
    answer.headers.insert(
        HeaderName::from_static(HEADER_STARGATE_RETRYABLE),
        HeaderValue::from_static("false"),
    );
    answer
}

/// The request's model as Stargate named it (`x-model`), trimmed; `None` when absent or empty.
fn request_model(inbound: &HeaderMap) -> Option<&str> {
    inbound
        .get(headers::HEADER_MODEL)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|model| !model.is_empty())
}

// D-PXY-07 (SRD PXY-05), D-PXY-12 (SRD PXY-05, PXY-06, ING-11), D-PXY-08 (SRD PXY-14): the
// request the router sees.
/// The `http::Request` the frontend's router serves for a tunnel request: the request line from
/// the head, pool-link's engine headers (internal, hop-by-hop and inbound priority headers
/// removed; route rules applied), both Dynamo priority headers derived from `rank` (the
/// validated `x-priority`) with `priority_ceiling`, and `x-dynamo-session-id` from the
/// conversation key when the caller sent no session key. Fails when the path is not a valid
/// request target.
pub(crate) fn engine_request(
    head: &RequestHead,
    body: Body,
    rank: Option<u32>,
    priority_ceiling: u32,
) -> Result<Request<Body>, HandlerError> {
    let uri: Uri = head.path_and_query.parse()?;
    let mut engine_headers = headers::engine_request_headers(&head.path_and_query, &head.headers);
    headers::apply_dynamo_priority_headers(rank, priority_ceiling, &mut engine_headers);
    if let Some(session) = headers::engine_session_id(&head.headers) {
        engine_headers.insert(
            HeaderName::from_static(headers::HEADER_DYNAMO_SESSION_ID),
            session,
        );
    }
    let mut request = Request::builder()
        .method(head.method.clone())
        .uri(uri)
        .version(Version::HTTP_11)
        .body(body)?;
    *request.headers_mut() = engine_headers;
    Ok(request)
}

// D-PXY-02 (SRD PXY-02, BKD-02): the tunnel's request body, streamed into the router.
/// The tunnel request body as an HTTP body. Chunks are read as the handler pulls them; an error
/// ends the body with that error. Dropping the body unread hands the stream back to the tunnel
/// client, which discards the rest of Stargate's upload.
fn tunnel_body(body: RequestBody) -> Body {
    Body::from_stream(futures::stream::unfold(Some(body), |state| async move {
        let mut body = state?;
        match body.next_chunk().await {
            Ok(Some(chunk)) => Some((Ok(chunk), Some(body))),
            Ok(None) => None,
            Err(error) => Some((Err(error), None)),
        }
    }))
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderValue, Method};

    use super::*;

    fn head(path: &str, entries: &[(&str, &str)]) -> RequestHead {
        let mut headers = HeaderMap::new();
        for (name, value) in entries {
            headers.append(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        RequestHead {
            method: Method::POST,
            path_and_query: path.to_owned(),
            headers,
        }
    }

    /// `x-priority` as the handler passes it after validation (tests only).
    fn rank(head: &RequestHead) -> Option<u32> {
        head.headers
            .get("x-priority")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse().ok())
    }

    fn engine_headers(head: &RequestHead) -> HeaderMap {
        engine_request(head, Body::empty(), rank(head), DEFAULT_PRIORITY_CEILING)
            .unwrap()
            .headers()
            .clone()
    }

    // D-PXY-07, D-PXY-12 (SRD PXY-05, PXY-06): internal headers never reach the router, the
    // priority is derived, and the caller's other headers pass through.
    #[test]
    fn engine_request_applies_the_header_policy() {
        let head = head(
            "/v1/chat/completions?x=1",
            &[
                ("x-request-id", "req-1"),
                ("x-model", "model-a"),
                ("x-input-tokens", "12"),
                ("x-priority", "100"),
                (
                    "x-stargate-conversation-key",
                    "ck1:00112233445566778899aabb",
                ),
                ("x-stargate-deadline-ms", "1"),
                ("x-dynamo-request-priority", "9999"),
                ("connection", "x-hop"),
                ("x-hop", "1"),
                ("host", "stargate"),
                ("content-type", "application/json"),
            ],
        );
        let request =
            engine_request(&head, Body::empty(), rank(&head), DEFAULT_PRIORITY_CEILING).unwrap();
        assert_eq!(request.method(), Method::POST);
        assert_eq!(request.uri(), "/v1/chat/completions?x=1");
        assert_eq!(request.version(), Version::HTTP_11);
        let headers = request.headers();
        assert!(
            headers
                .keys()
                .all(|name| !headers::is_internal_header(name))
        );
        assert!(!headers.contains_key("connection"));
        assert!(!headers.contains_key("x-hop"));
        assert!(!headers.contains_key("host"));
        assert_eq!(headers["x-dynamo-request-priority"], "3500");
        assert_eq!(headers["x-dynamo-request-strict-priority"], "0");
        assert_eq!(headers["x-request-id"], "req-1");
        assert_eq!(headers["x-model"], "model-a");
        assert_eq!(headers["content-type"], "application/json");
    }

    // D-PXY-08 (SRD PXY-14): the conversation key becomes the session id only without a caller
    // session key.
    #[test]
    fn session_id_comes_from_the_conversation_key_unless_the_caller_sent_one() {
        let key = "ck1:00112233445566778899aabb";
        let from_key = engine_headers(&head(
            "/v1/chat/completions",
            &[("x-stargate-conversation-key", key)],
        ));
        assert_eq!(from_key["x-dynamo-session-id"], key);

        let caller = engine_headers(&head(
            "/v1/chat/completions",
            &[
                ("x-stargate-conversation-key", key),
                ("x-dynamo-session-id", "caller-session"),
            ],
        ));
        assert_eq!(caller["x-dynamo-session-id"], "caller-session");

        let agent = engine_headers(&head(
            "/v1/chat/completions",
            &[
                ("x-stargate-conversation-key", key),
                ("x-session-id", "opencode-session"),
            ],
        ));
        assert!(!agent.contains_key("x-dynamo-session-id"));
        assert_eq!(agent["x-session-id"], "opencode-session");

        let neither = engine_headers(&head("/v1/chat/completions", &[]));
        assert!(!neither.contains_key("x-dynamo-session-id"));
    }

    // D-PXY-12 (SRD PXY-05): without x-priority both priority headers are still written, as
    // Pylon does.
    #[test]
    fn missing_priority_is_the_lowest() {
        let headers = engine_headers(&head("/v1/completions", &[]));
        assert_eq!(headers["x-dynamo-request-priority"], "0");
        assert_eq!(headers["x-dynamo-request-strict-priority"], "0");
    }

    // D-PXY-12 (SRD ING-11, PXY-06): a missing required header or a malformed x-priority is a
    // non-retryable 400 invalid_request.
    #[test]
    fn invalid_request_is_not_retryable() {
        let answer = invalid_request(Some("req-1"), None, "missing required x-model header");
        assert_eq!(answer.status, StatusCode::BAD_REQUEST);
        assert_eq!(answer.headers["x-stargate-retryable"], "false");
        assert_eq!(answer.headers["x-stargate-error-code"], "invalid_request");
        let signal = refusal::RefusalSignal::parse(answer.status, &answer.headers);
        assert!(!signal.retryable);
    }

    #[test]
    fn invalid_path_is_an_error() {
        let head = head("not a path", &[]);
        assert!(engine_request(&head, Body::empty(), None, DEFAULT_PRIORITY_CEILING).is_err());
    }

    #[test]
    fn model_is_trimmed_and_blank_is_absent() {
        assert_eq!(
            request_model(&head("/", &[("x-model", " m ")]).headers),
            Some("m")
        );
        assert_eq!(request_model(&head("/", &[("x-model", " ")]).headers), None);
        assert_eq!(request_model(&head("/", &[]).headers), None);
    }

    // D-SG-03 (SRD ING-09): the deadline is placed against the wall clock; a past one has passed,
    // a malformed one is an error, an absent one is none.
    #[tokio::test]
    async fn stargate_deadlines_parse_against_the_wall_clock() {
        let now = UNIX_EPOCH + Duration::from_millis(1_000_000);
        let parse = |value: Option<&str>| {
            let mut headers = HeaderMap::new();
            if let Some(value) = value {
                headers.insert(
                    "x-stargate-deadline-ms",
                    HeaderValue::from_str(value).unwrap(),
                );
            }
            StargateDeadline::from_headers(&headers, now)
        };
        assert!(parse(None).unwrap().is_none());
        assert!(parse(Some("999999")).unwrap().unwrap().has_passed());
        let later = parse(Some("1060000")).unwrap().unwrap();
        assert!(!later.has_passed());
        assert!(later.at > tokio::time::Instant::now() + Duration::from_secs(59));
        assert!(parse(Some("soon")).is_err());
    }

    // D-SG-03 (SRD ING-09, OVL-04): the deadline refusal is Pylon's: a retryable 504
    // `queue_deadline`, scope transient, without a retry-after, which Stargate reads as a pool
    // deadline refusal and fails over on within its own deadline.
    #[test]
    fn the_deadline_refusal_is_a_retryable_queue_deadline() {
        let refusal = StargateDeadline::refusal();
        assert_eq!(
            refusal,
            Refusal::new(StatusCode::GATEWAY_TIMEOUT, RetryReason::QueueDeadline)
        );
        let answer = refusal.response(Some("req-1"), Some("model-a"));
        assert_eq!(answer.status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(answer.headers["x-stargate-retryable"], "true");
        assert_eq!(answer.headers["x-stargate-retry-reason"], "queue_deadline");
        assert_eq!(answer.headers["x-stargate-refusal-scope"], "transient");
        assert_eq!(answer.headers["x-stargate-error-code"], "queue_deadline");
        assert_eq!(answer.headers["x-request-id"], "req-1");
        assert!(!answer.headers.contains_key("x-stargate-retry-after-ms"));
        let signal = refusal::RefusalSignal::parse(answer.status, &answer.headers);
        assert!(signal.retryable);
        assert_eq!(signal.known_reason(), Some(RetryReason::QueueDeadline));
        assert_eq!(signal.retry_after_ms, None);
        let body: serde_json::Value = serde_json::from_slice(&answer.body).unwrap();
        assert_eq!(body["error"]["code"], "queue_deadline");
    }

    // D-PXY-03 (SRD PXY-04, OVL-03), D-OBS-04 (SRD OBS-04): every series a handler can produce
    // exists at zero; a recorded refusal counts under its reason and status.
    #[test]
    fn refusals_are_seeded_and_counted_by_reason_and_status() {
        let refusals = TunnelRefusals::seeded(StatusCode::from_u16(529).unwrap());
        assert_eq!(
            refusals.counts(),
            [
                ("draining", 503, 0),
                ("model_generation_unavailable", 503, 0),
                ("queue_deadline", 429, 0),
                ("queue_deadline", 504, 0),
                ("upstream_model_unregistered", 404, 0),
                ("upstream_overloaded", 529, 0),
                ("upstream_unavailable", 503, 0),
                ("upstream_unavailable", 504, 0),
            ]
        );
        let shared = refusals.clone();
        shared.record(&StargateDeadline::refusal());
        shared.record(&StargateDeadline::refusal());
        shared.record(&draining_refusal());
        assert_eq!(
            refusals.count(RetryReason::QueueDeadline, StatusCode::GATEWAY_TIMEOUT),
            2
        );
        assert_eq!(
            refusals.count(RetryReason::QueueDeadline, StatusCode::TOO_MANY_REQUESTS),
            0
        );
        assert_eq!(
            refusals.count(RetryReason::Draining, StatusCode::SERVICE_UNAVAILABLE),
            1
        );

        // With 429 as the overload status, a 429 is overload, never the frontend's queue
        // deadline; Stargate's deadline is still 504.
        let refusals = TunnelRefusals::seeded(StatusCode::TOO_MANY_REQUESTS);
        let pairs: Vec<_> = refusals
            .counts()
            .into_iter()
            .map(|(reason, status, _)| (reason, status))
            .collect();
        assert!(pairs.contains(&("upstream_overloaded", 429)));
        assert!(pairs.contains(&("queue_deadline", 504)));
        assert!(!pairs.contains(&("queue_deadline", 429)));

        // A pair that was not seeded (a reason pool-link adds later) is counted on first use.
        let unseeded = Refusal::new(
            StatusCode::SERVICE_UNAVAILABLE,
            RetryReason::ModelGenerationUnavailable,
        );
        assert_eq!(
            refusals.count(unseeded.reason, StatusCode::SERVICE_UNAVAILABLE),
            0
        );
        refusals.record(&unseeded);
        refusals.record(&unseeded);
        assert_eq!(
            refusals.count(unseeded.reason, StatusCode::SERVICE_UNAVAILABLE),
            2
        );
        let counts = refusals.counts();
        assert!(counts.contains(&("model_generation_unavailable", 503, 2)));
        assert!(counts.is_sorted_by_key(|&(reason, status, _)| (reason, status)));
    }
}
