// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One refusal format: the error-code catalog, the refusal headers and the OpenAI error body.
//!
//! Stargate decides which error applies; Pylon and the Dynamo frontend build their refusals with
//! this module, so both backend kinds refuse identically (SRD BKD-08) without parity tests having
//! to keep two copies in step.
//!
//! Implements:
//! - SDD 3.1, D-API-03 (SRD ING-06, ING-07): the error catalog [`ErrorCode`], with stable strings,
//!   HTTP statuses, the old nvcf codes kept as aliases ([`ErrorCode::canonical`]), and every
//!   L2-generated error as an OpenAI error object with `x-stargate-error-code`, `x-request-id` and
//!   an origin ([`OpenAiError`], [`l2_error_response`]).
//! - SDD 3.1, D-API-10 (SRD ING-06, ING-07, PXY-04, BKD-08): pool proxy refusal headers
//!   (`x-stargate-retryable`, `x-stargate-retry-reason`, `x-stargate-retry-after-ms`, and the new
//!   `x-stargate-refusal-scope`), their builder ([`Refusal`]) and parser ([`RefusalSignal`]), and
//!   the mapping of the Dynamo frontend's 529 / 429 / 503 / 404 to refusals
//!   ([`refusal_from_dynamo_frontend`], [`DynamoOverloadStatus`]).
//! - SDD 3.5, D-PXY-03 (SRD PXY-04, OVL-03): a refusal carries a reason, a scope and a retry-after
//!   and is sent before any response byte.
//!
//! # Compatibility kept
//!
//! - Error code strings are the ones Stargate emits today (nvcf `http_proxy.rs`
//!   `bare_status_error_code`, `http_proxy/routing.rs` `ERROR_*`), kept as [`ErrorCode`] aliases
//!   for one compatibility window. [`ErrorCode::for_bare_status`] reproduces
//!   `bare_status_error_code` exactly.
//! - Retry reasons are the `RETRY_REASON_*` strings of nvcf `tunnel_contract.rs`, plus
//!   `queue_deadline` (D-API-10) and `draining` (D-PXY-06). Both are new wire values. Stargate
//!   records any reason string as given. It retries `queue_estimate_mismatch` and `draining`,
//!   which concern one replica, on a sibling replica of the same pool first and on another pool
//!   only when none is left; every other `x-stargate-retryable: true` refusal it retries on
//!   another pool, excluding the refusing one (nvcf `http_proxy/retry.rs`
//!   `decide_upstream_response_retry`, `http_proxy/run.rs`). Released Stargates retried
//!   `draining` like any other reason, on another pool.
//! - Header names and retry reasons are re-exported from [`crate::wire::tunnel_contract`] (nvcf
//!   `tunnel_contract.rs`). `x-stargate-retryable` is written `true`/`false`. [`RefusalSignal`]
//!   reads each header exactly as Stargate does today: `x-stargate-retryable`,
//!   `x-stargate-retry-after-ms` and `x-stargate-refusal-scope` with `retry.rs` `header_str`
//!   semantics (a header that appears more than once counts as absent, values are not trimmed,
//!   `true` matches case-insensitively); `x-stargate-retry-reason` like `retry_reason_from_headers`
//!   (single value, trimmed, empty or absent means `retryable_upstream_response`); and
//!   `x-stargate-error-code` like `attempt.rs` `pylon_error_code` (the first value).
//!   `x-stargate-retry-after-ms` is a decimal `u64`. Non-retryable signals
//!   ([`Refusal::non_retryable`]) carry `x-stargate-retryable: false` and a reason, as Pylon's
//!   `local_connect_failure_headers(false)` does. A pool-generated refusal carries its reason as
//!   `x-stargate-error-code`, as Pylon's `problem_response_headers(RETRY_REASON_...)` does, so
//!   Stargate's `pylon_error_code` keeps working.
//! - Retry-After parsing reproduces Pylon's `retry_after_millis` (delta seconds or HTTP-date).
//! - [`classify_engine_error`] reproduces Pylon's `backend_error_retry_reason`.
//! - The error body keeps Stargate's current OpenAI-object shape (`message`, `type`, `param: ""`,
//!   `code`), adding `origin` and, when known, `request_id` and `model`.
//!
//! # Compatibility changed (required by D-API-03)
//!
//! - `no_ready_backends` and `no_eligible_candidates` bodies change from
//!   `{"error": "<text>", "code": ...}` to the OpenAI error object, because D-API-03 requires every
//!   L2-generated error to be one. Gateways that parse the old string `error` field must move to
//!   `error.code` (or the `x-stargate-error-code` header, which is unchanged).
//! - Pylon-generated errors change from `application/problem+json` (RFC 7807 body) to
//!   `application/json` with the OpenAI error object, for the same reason.
//! - Stargate answers `no_ready_backends` with a fixed `Retry-After: 5`; with this builder the
//!   caller passes it ([`NO_HEALTHY_POOL_RETRY_AFTER_MS`]).
//!
//! # Eviction (D-API-10)
//!
//! `evict` means "this pool cannot serve this model now". A proxy writes it only for
//! `upstream_model_unregistered` ([`RetryReason::default_scope`]) and only on a positive signal
//! that the model is not served: the Dynamo frontend's tunnel handler asks its model manager
//! ([`refusal_from_dynamo_frontend`]'s `model_registered`); any other 404 passes through. An
//! eviction ends at the pool's next state update for that model or after [`EVICTION_TTL`]
//! (30 s), whichever comes first, so a misclassified refusal cannot take a model offline for
//! long. Stargate enforces the bound; the constant lives here only so both sides share it. The
//! reader never infers `evict`: a refusal without the scope header, such as every Pylon released
//! today, is `transient` ([`RefusalSignal::effective_scope`]).
//!
//! Design note (D-API-03): pool-generated refusal codes (the retry reasons) are not in the
//! caller-facing catalog. Once Stargate implements D-SG-16, callers never see them: when every
//! pool refused, Stargate answers with `capacity_exhausted`. Until then, Stargate's
//! `pylon_error_code` relays the last pool's `x-stargate-error-code` (a retry reason) to the
//! caller, as it does today. Only a pool-generated `invalid_request` reaches callers by design,
//! and it is in the catalog.

use std::fmt;
use std::str::FromStr;
use std::time::SystemTime;

use http::header::{CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};

use crate::headers::{HEADER_REQUEST_ID, HEADER_STARGATE_ERROR_CODE};
/// Re-exported from the tunnel contract: whether the attempt may be retried on another pool
/// (`true`/`false`), the [`RetryReason`] string, the retry-after in decimal milliseconds, and
/// Pylon's legacy upstream-retryable hint.
pub use crate::wire::tunnel_contract::{
    HEADER_STARGATE_RETRY_AFTER_MS, HEADER_STARGATE_RETRY_REASON, HEADER_STARGATE_RETRYABLE,
    HEADER_STARGATE_UPSTREAM_RETRYABLE,
};
use crate::wire::tunnel_contract::{
    RETRY_REASON_CHAT_USAGE_REWRITE_SATURATED, RETRY_REASON_LOCAL_CONNECT_FAILURE,
    RETRY_REASON_MODEL_GENERATION_UNAVAILABLE, RETRY_REASON_QUEUE_ESTIMATE_MISMATCH,
    RETRY_REASON_UPSTREAM_ADMISSION_REJECTED, RETRY_REASON_UPSTREAM_MODEL_UNREGISTERED,
    RETRY_REASON_UPSTREAM_OVERLOADED, RETRY_REASON_UPSTREAM_UNAVAILABLE,
};

/// Refusal scope, `transient` or `evict` (new in L2, D-API-10).
pub const HEADER_STARGATE_REFUSAL_SCOPE: &str = "x-stargate-refusal-scope";

// D-API-10 (SRD PXY-04): an eviction is bounded in time.
/// Longest time an `evict` refusal keeps a model off a pool; a newer state update for that model
/// ends it sooner (D-API-10, Proposed 30 s). Enforced by Stargate.
pub const EVICTION_TTL: std::time::Duration = std::time::Duration::from_secs(30);

// D-PXY-06 (SRD PXY-09, MDL-08): the reason a draining pool proxy replica refuses new requests.
/// `draining`: the pool proxy replica is draining and refuses new requests on its tunnels before
/// any response byte, so Stargate retries them elsewhere (D-SG-04). New in L2
/// ([`RetryReason::Draining`]).
///
/// Stargate retries it on a sibling replica of the same pool first, which keeps the pool's
/// cache, and on another pool only when the pool has no untried replica left (nvcf
/// `http_proxy/retry.rs` `retries_same_pool_first`). It is not counted as a capacity rejection.
///
/// Design note (D-PXY-06, D-SG-04): `queue_estimate_mismatch` is retried the same way, but it is
/// not used instead, because Stargate counts it as a capacity rejection. A released Stargate
/// retries `draining` on another pool, skipping the draining replica's whole pool.
pub const RETRY_REASON_DRAINING: &str = "draining";

/// The reason Stargate records for a retryable response without a reason
/// (nvcf `retry.rs` `retry_reason_from_headers`).
pub const RETRY_REASON_RETRYABLE_UPSTREAM_RESPONSE: &str = "retryable_upstream_response";
/// The retry-after Stargate sends today with `no_ready_backends` (nvcf `routing.rs`, 5 s); pass
/// it to [`l2_error_response`] for `no_healthy_pool` to keep that behaviour.
pub const NO_HEALTHY_POOL_RETRY_AFTER_MS: u64 = 5_000;

/// HTTP 529, the overload status (not IANA-registered).
pub const STATUS_OVERLOADED: u16 = 529;

fn status_529() -> StatusCode {
    StatusCode::from_u16(STATUS_OVERLOADED).expect("529 is a valid HTTP status code")
}

/// Error for a string that is not a known [`ErrorCode`] or [`RetryReason`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown {kind} {value:?}")]
pub struct UnknownName {
    /// What was being parsed.
    pub kind: &'static str,
    /// The rejected value.
    pub value: String,
}

/// The L2 error catalog (D-API-03, SRD ING-06). Strings are stable wire values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    /// HTTP 529: every eligible pool refused, or the expected wait exceeds the wait budget.
    /// Carries `Retry-After` and the model (SRD ING-07).
    CapacityExhausted,
    /// HTTP 503: no eligible pool is ready.
    NoHealthyPool,
    /// HTTP 503: Stargate's own limits (SRD OVL-06).
    StargateOverloaded,
    /// HTTP 404: the model is unknown in the caller's routing scope.
    ModelNotRoutable,
    /// HTTP 400: `previous_response_id`, `conversation` or a stored read without a pool that
    /// declares `stateful_responses` (D-SG-06, SRD ING-12).
    StatefulRequestUnsupported,
    /// HTTP 400: malformed request (Stargate and Pylon today).
    InvalidRequest,
    /// HTTP 413: request body over the limit.
    RequestTooLarge,
    /// HTTP 502: no connection to the pool.
    UpstreamUnreachable,
    /// HTTP 504: no response head before the deadline.
    UpstreamTimeout,
    /// HTTP 500: anything else.
    InternalError,
    /// Alias of [`Self::NoHealthyPool`] (nvcf `routing.rs`), 503.
    NoReadyBackends,
    /// Alias of [`Self::NoHealthyPool`] (nvcf `bare_status_error_code`), 503.
    NoAvailableBackend,
    /// Alias of [`Self::ModelNotRoutable`] (nvcf `routing.rs`), 404.
    NoEligibleCandidates,
    /// Alias of [`Self::CapacityExhausted`] (nvcf `routing.rs`); today sent as 503 and mapped to
    /// 529 by the gateway.
    OverloadedError,
}

impl ErrorCode {
    /// Every code: the current catalog first, then the aliases.
    pub const ALL: [Self; 14] = [
        Self::CapacityExhausted,
        Self::NoHealthyPool,
        Self::StargateOverloaded,
        Self::ModelNotRoutable,
        Self::StatefulRequestUnsupported,
        Self::InvalidRequest,
        Self::RequestTooLarge,
        Self::UpstreamUnreachable,
        Self::UpstreamTimeout,
        Self::InternalError,
        Self::NoReadyBackends,
        Self::NoAvailableBackend,
        Self::NoEligibleCandidates,
        Self::OverloadedError,
    ];

    /// The stable wire string, sent as `x-stargate-error-code` and as the body's `code`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CapacityExhausted => "capacity_exhausted",
            Self::NoHealthyPool => "no_healthy_pool",
            Self::StargateOverloaded => "stargate_overloaded",
            Self::ModelNotRoutable => "model_not_routable",
            Self::StatefulRequestUnsupported => "stateful_request_unsupported",
            Self::InvalidRequest => "invalid_request",
            Self::RequestTooLarge => "request_too_large",
            Self::UpstreamUnreachable => "upstream_unreachable",
            Self::UpstreamTimeout => "upstream_timeout",
            Self::InternalError => "internal_error",
            Self::NoReadyBackends => "no_ready_backends",
            Self::NoAvailableBackend => "no_available_backend",
            Self::NoEligibleCandidates => "no_eligible_candidates",
            Self::OverloadedError => "overloaded_error",
        }
    }

    /// The HTTP status this code is sent with.
    pub fn status(self) -> StatusCode {
        match self {
            Self::CapacityExhausted => status_529(),
            Self::NoHealthyPool
            | Self::StargateOverloaded
            | Self::NoReadyBackends
            | Self::NoAvailableBackend
            | Self::OverloadedError => StatusCode::SERVICE_UNAVAILABLE,
            Self::ModelNotRoutable | Self::NoEligibleCandidates => StatusCode::NOT_FOUND,
            Self::StatefulRequestUnsupported | Self::InvalidRequest => StatusCode::BAD_REQUEST,
            Self::RequestTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::UpstreamUnreachable => StatusCode::BAD_GATEWAY,
            Self::UpstreamTimeout => StatusCode::GATEWAY_TIMEOUT,
            Self::InternalError => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    // D-API-03 (SRD ING-06): old nvcf codes stay accepted as aliases of the new ones.
    /// The current code an alias stands for; current codes map to themselves.
    pub const fn canonical(self) -> Self {
        match self {
            Self::NoReadyBackends | Self::NoAvailableBackend => Self::NoHealthyPool,
            Self::NoEligibleCandidates => Self::ModelNotRoutable,
            Self::OverloadedError => Self::CapacityExhausted,
            other => other,
        }
    }

    /// Whether this is a compatibility alias rather than a current catalog entry.
    pub fn is_alias(self) -> bool {
        self.canonical() != self
    }

    /// The OpenAI `type` field. Overload codes keep Stargate's current `overloaded_error`;
    /// the rest follow the status ([`error_type_for_status`]).
    pub fn error_type(self) -> &'static str {
        match self {
            Self::CapacityExhausted | Self::StargateOverloaded | Self::OverloadedError => {
                "overloaded_error"
            }
            other => error_type_for_status(other.status()),
        }
    }

    /// A human-readable default message for the body.
    pub const fn default_message(self) -> &'static str {
        match self.canonical() {
            Self::CapacityExhausted => "Inference capacity is temporarily unavailable.",
            Self::NoHealthyPool => "No healthy pool is ready to serve this model.",
            Self::StargateOverloaded => "The router is overloaded.",
            Self::ModelNotRoutable => "The model is not available in this routing scope.",
            Self::StatefulRequestUnsupported => {
                "Stateful requests are not supported for this model."
            }
            Self::InvalidRequest => "The request is invalid.",
            Self::RequestTooLarge => "The request is too large.",
            Self::UpstreamUnreachable => "The serving pool could not be reached.",
            Self::UpstreamTimeout => "The serving pool did not respond in time.",
            _ => "Internal error.",
        }
    }

    /// The code Stargate answers a bare status with today (nvcf `bare_status_error_code`),
    /// unchanged for compatibility: 503 still yields the alias `no_available_backend`.
    pub fn for_bare_status(status: StatusCode) -> Self {
        match status {
            StatusCode::BAD_REQUEST => Self::InvalidRequest,
            StatusCode::PAYLOAD_TOO_LARGE => Self::RequestTooLarge,
            StatusCode::BAD_GATEWAY => Self::UpstreamUnreachable,
            StatusCode::SERVICE_UNAVAILABLE => Self::NoAvailableBackend,
            StatusCode::GATEWAY_TIMEOUT => Self::UpstreamTimeout,
            _ => Self::InternalError,
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ErrorCode {
    type Err = UnknownName;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|code| code.as_str() == value)
            .ok_or_else(|| UnknownName {
                kind: "error code",
                value: value.to_owned(),
            })
    }
}

/// The OpenAI error `type` for a status: 400 and 413 `invalid_request_error`, 404
/// `not_found_error`, 429 and 529 `overloaded_error`, anything else `server_error`.
pub fn error_type_for_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 413 => "invalid_request_error",
        404 => "not_found_error",
        429 | STATUS_OVERLOADED => "overloaded_error",
        _ => "server_error",
    }
}

/// Why a pool proxy refused (or marked retryable) an attempt. Strings are stable wire values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetryReason {
    /// The proxy could not connect to its engine (Pylon).
    LocalConnectFailure,
    /// The model's generation is not serving yet (Pylon).
    ModelGenerationUnavailable,
    /// Local queue estimate far above Stargate's expectation (Pylon queue admission).
    QueueEstimateMismatch,
    /// The proxy's admission refused the request.
    UpstreamAdmissionRejected,
    /// Pylon's chat usage rewrite capacity is exhausted.
    ChatUsageRewriteSaturated,
    /// The engine answered overloaded (529); Dynamo: all workers busy.
    UpstreamOverloaded,
    /// The engine answered unavailable (503 or another listed status); Dynamo: no worker.
    UpstreamUnavailable,
    /// Dynamo answered an empty 404: the model left its registry.
    UpstreamModelUnregistered,
    /// Dynamo's queue deadline passed before the request started (429). New in L2.
    QueueDeadline,
    /// The pool proxy replica is draining (SIGTERM or a pool drain, D-PXY-06) and takes no new
    /// requests; sent with 503, scope `transient` and a short retry-after, before any response
    /// byte, so Stargate retries the request on a sibling replica of the same pool, or on another
    /// pool when none is left ([`RETRY_REASON_DRAINING`]). The tunnel client answers every stream
    /// Stargate opens during a drain this way. New in L2.
    Draining,
}

impl RetryReason {
    /// Every reason.
    pub const ALL: [Self; 10] = [
        Self::LocalConnectFailure,
        Self::ModelGenerationUnavailable,
        Self::QueueEstimateMismatch,
        Self::UpstreamAdmissionRejected,
        Self::ChatUsageRewriteSaturated,
        Self::UpstreamOverloaded,
        Self::UpstreamUnavailable,
        Self::UpstreamModelUnregistered,
        Self::QueueDeadline,
        Self::Draining,
    ];

    /// The stable wire string: the tunnel contract's `RETRY_REASON_*`, plus `queue_deadline` and
    /// [`RETRY_REASON_DRAINING`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalConnectFailure => RETRY_REASON_LOCAL_CONNECT_FAILURE,
            Self::ModelGenerationUnavailable => RETRY_REASON_MODEL_GENERATION_UNAVAILABLE,
            Self::QueueEstimateMismatch => RETRY_REASON_QUEUE_ESTIMATE_MISMATCH,
            Self::UpstreamAdmissionRejected => RETRY_REASON_UPSTREAM_ADMISSION_REJECTED,
            Self::ChatUsageRewriteSaturated => RETRY_REASON_CHAT_USAGE_REWRITE_SATURATED,
            Self::UpstreamOverloaded => RETRY_REASON_UPSTREAM_OVERLOADED,
            Self::UpstreamUnavailable => RETRY_REASON_UPSTREAM_UNAVAILABLE,
            Self::UpstreamModelUnregistered => RETRY_REASON_UPSTREAM_MODEL_UNREGISTERED,
            Self::QueueDeadline => "queue_deadline",
            Self::Draining => RETRY_REASON_DRAINING,
        }
    }

    // D-API-10 (SRD PXY-04): evict only when the pool cannot serve the model until its state
    // changes; everything else is transient.
    /// The scope a proxy writes for a refusal with this reason unless it says otherwise. Only the
    /// writer uses this; a reader never infers a scope ([`RefusalSignal::effective_scope`]).
    pub const fn default_scope(self) -> RefusalScope {
        match self {
            Self::UpstreamModelUnregistered => RefusalScope::Evict,
            _ => RefusalScope::Transient,
        }
    }
}

impl fmt::Display for RetryReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RetryReason {
    type Err = UnknownName;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|reason| reason.as_str() == value)
            .ok_or_else(|| UnknownName {
                kind: "retry reason",
                value: value.to_owned(),
            })
    }
}

/// How Stargate should treat the refusing pool (`x-stargate-refusal-scope`, D-API-10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RefusalScope {
    /// Try another pool now; this pool stays a candidate for later requests.
    #[default]
    Transient,
    /// Stop sending this model to this pool until its published state changes.
    Evict,
}

impl RefusalScope {
    /// The stable wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transient => "transient",
            Self::Evict => "evict",
        }
    }
}

impl fmt::Display for RefusalScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RefusalScope {
    type Err = UnknownName;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "transient" => Ok(Self::Transient),
            "evict" => Ok(Self::Evict),
            other => Err(UnknownName {
                kind: "refusal scope",
                value: other.to_owned(),
            }),
        }
    }
}

/// Who produced an error (SRD ING-06).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ErrorOrigin {
    /// Stargate or a pool proxy.
    L2,
    /// The engine (model server).
    Engine,
}

/// An OpenAI error object, extended with the L2 fields of D-API-03.
///
/// Serializes as `{"error": {"message", "type", "param": "", "code", "origin",
/// "request_id"?, "model"?}}`. `param` is always the empty string, as in Stargate's current
/// `overloaded_error` body; `request_id` and `model` are omitted when unknown. OpenAI clients
/// ignore the extra fields.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OpenAiError<'a> {
    /// Human-readable message. Never contains caller credentials (SRD SEC-L2-07).
    pub message: &'a str,
    /// OpenAI error type, for example `overloaded_error`.
    #[serde(rename = "type")]
    pub error_type: &'a str,
    /// Always `""`, as Stargate sends today; kept for clients that read it.
    pub param: &'a str,
    /// Stable code: an [`ErrorCode`] or, for pool refusals, a [`RetryReason`].
    pub code: &'a str,
    /// `l2` or `engine`.
    pub origin: ErrorOrigin,
    /// The request ID, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<&'a str>,
    /// The model the error applies to (required for `capacity_exhausted`, SRD ING-07).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<&'a str>,
}

impl OpenAiError<'_> {
    // D-API-03 (SRD ING-06): every L2-generated error is an OpenAI error object.
    /// The JSON body bytes.
    pub fn to_body(&self) -> Vec<u8> {
        #[derive(serde::Serialize)]
        struct Envelope<'b, 'a> {
            error: &'b OpenAiError<'a>,
        }
        serde_json::to_vec(&Envelope { error: self })
            .expect("serializing borrowed strings into a Vec cannot fail")
    }
}

/// A complete error response: status, headers and body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorResponse {
    /// The HTTP status.
    pub status: StatusCode,
    /// `content-type`, `x-stargate-error-code`, `x-request-id` when known, `Retry-After` when
    /// given, plus refusal headers for refusals.
    pub headers: HeaderMap,
    /// The OpenAI error body.
    pub body: Vec<u8>,
}

// D-API-03 (SRD ING-06, ING-07): the L2 error response, with code header, request ID and origin.
/// Build an L2-generated error response for `code`.
///
/// `message` defaults to [`ErrorCode::default_message`]. `retry_after_ms` becomes `Retry-After`
/// in whole seconds, rounded up (SRD ING-07 requires it on `capacity_exhausted`). Invalid header
/// values (a request ID with control characters) are left out rather than failing the response.
pub fn l2_error_response(
    code: ErrorCode,
    request_id: Option<&str>,
    model: Option<&str>,
    message: Option<&str>,
    retry_after_ms: Option<u64>,
) -> ErrorResponse {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        HeaderName::from_static(HEADER_STARGATE_ERROR_CODE),
        HeaderValue::from_static(code.as_str()),
    );
    if let Some(value) = request_id.and_then(|id| HeaderValue::from_str(id).ok()) {
        headers.insert(HeaderName::from_static(HEADER_REQUEST_ID), value);
    }
    if let Some(retry_after_ms) = retry_after_ms {
        headers.insert(
            RETRY_AFTER,
            HeaderValue::from(retry_after_ms.div_ceil(1000)),
        );
    }
    let body = OpenAiError {
        message: message.unwrap_or(code.default_message()),
        error_type: code.error_type(),
        param: "",
        code: code.as_str(),
        origin: ErrorOrigin::L2,
        request_id,
        model,
    }
    .to_body();
    ErrorResponse {
        status: code.status(),
        headers,
        body,
    }
}

// D-API-03 (SRD ING-07): capacity_exhausted always carries Retry-After and the model.
/// The `capacity_exhausted` (529) response: every eligible pool refused, or the expected wait
/// exceeds the wait budget. Unlike [`l2_error_response`], the retry-after and the model are
/// required, as SRD ING-07 requires them on this error.
pub fn capacity_exhausted(request_id: &str, model: &str, retry_after_ms: u64) -> ErrorResponse {
    l2_error_response(
        ErrorCode::CapacityExhausted,
        Some(request_id),
        Some(model),
        None,
        Some(retry_after_ms),
    )
}

// D-PXY-03 (SRD PXY-04, OVL-03): a refusal carries a reason, a scope and a retry-after.
/// A pool proxy refusal (D-PXY-03, D-API-10): sent before any response byte.
///
/// Usually retryable (try another pool); [`Self::non_retryable`] builds the `false` variant Pylon
/// also sends, for example for a local connect failure when such failures are configured not
/// retryable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The HTTP status of the refusal response (for example 529, 429 or 503).
    pub status: StatusCode,
    /// Whether Stargate may retry the attempt on another pool.
    pub retryable: bool,
    /// Why the proxy refused.
    pub reason: RetryReason,
    /// How Stargate should treat this pool.
    pub scope: RefusalScope,
    /// How long the pool asks Stargate to wait before sending it this model again, if known.
    pub retry_after_ms: Option<u64>,
}

impl Refusal {
    /// A retryable refusal with the reason's default scope and no retry-after.
    pub const fn new(status: StatusCode, reason: RetryReason) -> Self {
        Self {
            status,
            retryable: true,
            reason,
            scope: reason.default_scope(),
            retry_after_ms: None,
        }
    }

    /// A non-retryable failure signal: `x-stargate-retryable: false` with a reason, no scope.
    pub const fn non_retryable(status: StatusCode, reason: RetryReason) -> Self {
        Self {
            status,
            retryable: false,
            reason,
            scope: RefusalScope::Transient,
            retry_after_ms: None,
        }
    }

    /// Set the retry-after in milliseconds.
    pub const fn with_retry_after_ms(mut self, retry_after_ms: Option<u64>) -> Self {
        self.retry_after_ms = retry_after_ms;
        self
    }

    /// Set the scope.
    pub const fn with_scope(mut self, scope: RefusalScope) -> Self {
        self.scope = scope;
        self
    }

    // D-API-10 (SRD PXY-04): the refusal headers, written once for every backend kind.
    /// Write the refusal signal, replacing existing values: `x-stargate-retryable` and the
    /// reason; for a retryable refusal also the scope and, when known,
    /// `x-stargate-retry-after-ms`. A non-retryable signal removes both.
    ///
    /// Use this alone when relaying an engine's own error response marked retryable (the body is
    /// the engine's, so it gets no error code, as in Pylon); use [`Self::response`] when the
    /// proxy generates the response.
    pub fn insert_signal_headers(&self, headers: &mut HeaderMap) {
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_RETRYABLE),
            HeaderValue::from_static(if self.retryable { "true" } else { "false" }),
        );
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_RETRY_REASON),
            HeaderValue::from_static(self.reason.as_str()),
        );
        if !self.retryable {
            headers.remove(HEADER_STARGATE_REFUSAL_SCOPE);
            headers.remove(HEADER_STARGATE_RETRY_AFTER_MS);
            return;
        }
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_REFUSAL_SCOPE),
            HeaderValue::from_static(self.scope.as_str()),
        );
        match self.retry_after_ms {
            Some(retry_after_ms) => {
                headers.insert(
                    HeaderName::from_static(HEADER_STARGATE_RETRY_AFTER_MS),
                    HeaderValue::from(retry_after_ms),
                );
            }
            None => {
                headers.remove(HEADER_STARGATE_RETRY_AFTER_MS);
            }
        }
    }

    /// The complete refusal response the proxy sends: signal headers, `x-stargate-error-code`
    /// set to the reason (Pylon convention), `x-request-id` when known, and an OpenAI error body
    /// with origin `l2`.
    pub fn response(&self, request_id: Option<&str>, model: Option<&str>) -> ErrorResponse {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_ERROR_CODE),
            HeaderValue::from_static(self.reason.as_str()),
        );
        if let Some(value) = request_id.and_then(|id| HeaderValue::from_str(id).ok()) {
            headers.insert(HeaderName::from_static(HEADER_REQUEST_ID), value);
        }
        self.insert_signal_headers(&mut headers);
        let message = format!("The pool refused the request: {}.", self.reason);
        let body = OpenAiError {
            message: &message,
            error_type: error_type_for_status(self.status),
            param: "",
            code: self.reason.as_str(),
            origin: ErrorOrigin::L2,
            request_id,
            model,
        }
        .to_body();
        ErrorResponse {
            status: self.status,
            headers,
            body,
        }
    }
}

/// The refusal signal as Stargate reads it from a pool proxy's response head.
///
/// Unknown reasons and codes are kept as strings so a newer proxy's values reach logs and metrics
/// (SRD SVC-04); [`Self::known_reason`] and [`Self::known_error_code`] parse them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefusalSignal {
    /// `x-stargate-retryable` is `true` (any case) and the status is not a success.
    pub retryable: bool,
    /// `x-stargate-retry-reason`, if present once and visible ASCII, trimmed; `None` when absent
    /// or empty after trimming ([`Self::retry_reason`] then gives Stargate's default).
    pub reason: Option<String>,
    /// `x-stargate-retry-after-ms`, if present once and a decimal `u64`.
    pub retry_after_ms: Option<u64>,
    /// `x-stargate-refusal-scope`, if present once and known; `None` from proxies that predate it.
    pub scope: Option<RefusalScope>,
    /// `x-stargate-error-code`: its first value, if visible ASCII (as `pylon_error_code` reads
    /// it), untrimmed.
    pub error_code: Option<String>,
}

/// A header's value as Stargate's `retry.rs` `header_str` reads it: `None` when absent, repeated,
/// or not visible ASCII; never trimmed.
fn single_header_value<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?.to_str().ok()?;
    values.next().is_none().then_some(value)
}

impl RefusalSignal {
    // D-API-10 (SRD PXY-04, BKD-08): one parser for refusals from both backend kinds.
    /// Read the refusal signal from a response head exactly as Stargate reads it today (module
    /// docs): `header_str` semantics for the retryable flag, retry-after and scope, a trimmed
    /// single reason, the first error code. `x-stargate-retryable` matches `true`
    /// case-insensitively and is ignored on success statuses.
    pub fn parse(status: StatusCode, headers: &HeaderMap) -> Self {
        let text = |name: &str| single_header_value(headers, name);
        Self {
            retryable: !status.is_success()
                && text(HEADER_STARGATE_RETRYABLE)
                    .is_some_and(|value| value.eq_ignore_ascii_case("true")),
            reason: text(HEADER_STARGATE_RETRY_REASON)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
            retry_after_ms: text(HEADER_STARGATE_RETRY_AFTER_MS)
                .and_then(|value| value.parse().ok()),
            scope: text(HEADER_STARGATE_REFUSAL_SCOPE).and_then(|value| value.parse().ok()),
            error_code: headers
                .get(HEADER_STARGATE_ERROR_CODE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
        }
    }

    // D-API-10 (SRD PXY-04): only an explicit header evicts; no header means transient.
    /// The scope to act on: the header's, else `transient`. The reason's default scope is never
    /// inferred, so a released Pylon (no scope header) is never evicted.
    pub fn effective_scope(&self) -> RefusalScope {
        self.scope.unwrap_or_default()
    }

    /// The reason Stargate records: the header's, else `retryable_upstream_response`.
    pub fn retry_reason(&self) -> &str {
        self.reason
            .as_deref()
            .unwrap_or(RETRY_REASON_RETRYABLE_UPSTREAM_RESPONSE)
    }

    /// The reason, if this build knows it.
    pub fn known_reason(&self) -> Option<RetryReason> {
        self.reason.as_deref().and_then(|value| value.parse().ok())
    }

    /// The error code, if it is in the catalog.
    pub fn known_error_code(&self) -> Option<ErrorCode> {
        self.error_code
            .as_deref()
            .and_then(|value| value.parse().ok())
    }
}

/// Pylon's default list of engine statuses it marks retryable: 529 and 503.
pub fn default_retryable_engine_statuses() -> [StatusCode; 2] {
    [status_529(), StatusCode::SERVICE_UNAVAILABLE]
}

/// Classify an engine's error response head (Pylon `backend_error_retry_reason`).
///
/// A listed 529 is `upstream_overloaded`; with the Dynamo dialect, a 404 with `content-length: 0`
/// is `upstream_model_unregistered` (Dynamo answers that once the model left its registry; a 404
/// with a body is the engine's own answer); any other listed status is `upstream_unavailable`;
/// everything else is not retryable.
pub fn classify_engine_error(
    status: StatusCode,
    response_headers: &HeaderMap,
    retryable_statuses: &[StatusCode],
    dynamo_dialect: bool,
) -> Option<RetryReason> {
    let listed = retryable_statuses.contains(&status);
    match status.as_u16() {
        STATUS_OVERLOADED if listed => Some(RetryReason::UpstreamOverloaded),
        404 if dynamo_dialect
            && response_headers
                .get(CONTENT_LENGTH)
                .is_some_and(|value| value.as_bytes() == b"0") =>
        {
            Some(RetryReason::UpstreamModelUnregistered)
        }
        _ if listed => Some(RetryReason::UpstreamUnavailable),
        _ => None,
    }
}

/// `Retry-After` in milliseconds: delta seconds, or an HTTP-date relative to `now` (a past date
/// gives 0). Same rules as Pylon's `retry_after_millis`; `now` is a parameter so this stays pure.
pub fn retry_after_millis(response_headers: &HeaderMap, now: SystemTime) -> Option<u64> {
    let value = response_headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return seconds.checked_mul(1000);
    }
    let retry_at = httpdate::parse_http_date(value).ok()?;
    let delay = retry_at.duration_since(now).unwrap_or_default();
    u64::try_from(delay.as_millis()).ok()
}

/// The Dynamo frontend's configured overload status (`DYN_HTTP_OVERLOAD_STATUS_CODE`, default
/// 529), restricted to the statuses that can only mean "busy" at the tunnel: 429, 503 or 529.
///
/// The frontend accepts any status there, including 400; mapping such a status to a retryable
/// refusal would retry every malformed request on other pools, so other values are rejected and
/// the tunnel handler must fall back to the default (and warn) when it gets an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamoOverloadStatus(StatusCode);

impl DynamoOverloadStatus {
    /// The frontend's default, 529.
    pub fn default_status() -> Self {
        Self(status_529())
    }

    /// The status.
    pub const fn status(self) -> StatusCode {
        self.0
    }
}

impl Default for DynamoOverloadStatus {
    fn default() -> Self {
        Self::default_status()
    }
}

impl TryFrom<StatusCode> for DynamoOverloadStatus {
    type Error = UnknownName;

    fn try_from(status: StatusCode) -> Result<Self, Self::Error> {
        match status.as_u16() {
            429 | 503 | STATUS_OVERLOADED => Ok(Self(status)),
            other => Err(UnknownName {
                kind: "Dynamo overload status (expected 429, 503 or 529)",
                value: other.to_string(),
            }),
        }
    }
}

// D-API-10 (SRD BKD-08, PXY-04): Dynamo frontend 529 / 429 / 503 / 404 become refusals at the
// tunnel, so a Dynamo pool refuses exactly as Pylon in front of the same graph.
/// Map a Dynamo frontend response status to a refusal, at the tunnel boundary only.
///
/// - The overload status (529 unless `DYN_HTTP_OVERLOAD_STATUS_CODE` changed it; all workers
///   busy) becomes `upstream_overloaded`. It is checked first, as the frontend does, so an
///   operator who sets it to 503 or 429 gets overload.
/// - 429 (queue deadline passed) becomes `queue_deadline`. The frontend also answers 429 for
///   rate limiting; either way the pool cannot take the request now, so it is retried elsewhere.
/// - 503 (no routable worker) becomes `upstream_unavailable`.
/// - 404 becomes `upstream_model_unregistered` with scope `evict` only when `model_registered`
///   is `false`: the tunnel handler asks its model manager whether the request's model is still
///   served after it got the 404, and only that positive signal evicts (as Pylon evicts only on
///   Dynamo's empty 404, [`classify_engine_error`]). A 404 for a registered model is the
///   request's own answer (a backend 404, an unknown adapter, a worker's `NotFound`): it returns
///   `None` and passes through to the caller, never retried, so one bad request cannot evict a
///   model from every pool it would be retried on. `model_registered` is read only for 404.
///
/// Every other status returns `None` and the response passes through unchanged. The status is
/// kept; `Retry-After`, if the frontend set one, becomes the retry-after. Direct HTTP clients of
/// the frontend never go through this function (D-PXY-13).
pub fn refusal_from_dynamo_frontend(
    status: StatusCode,
    response_headers: &HeaderMap,
    overload_status: DynamoOverloadStatus,
    model_registered: bool,
    now: SystemTime,
) -> Option<Refusal> {
    let reason = if status == overload_status.status() {
        RetryReason::UpstreamOverloaded
    } else {
        match status {
            StatusCode::TOO_MANY_REQUESTS => RetryReason::QueueDeadline,
            StatusCode::SERVICE_UNAVAILABLE => RetryReason::UpstreamUnavailable,
            StatusCode::NOT_FOUND if !model_registered => RetryReason::UpstreamModelUnregistered,
            _ => return None,
        }
    };
    Some(
        Refusal::new(status, reason).with_retry_after_ms(retry_after_millis(response_headers, now)),
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn body_json(response: &ErrorResponse) -> serde_json::Value {
        serde_json::from_slice(&response.body).unwrap()
    }

    // D-API-03 (SRD ING-06): the catalog's strings and statuses are stable.
    #[test]
    fn error_catalog_strings_and_statuses_are_stable() {
        let expected = [
            ("capacity_exhausted", 529),
            ("no_healthy_pool", 503),
            ("stargate_overloaded", 503),
            ("model_not_routable", 404),
            ("stateful_request_unsupported", 400),
            ("invalid_request", 400),
            ("request_too_large", 413),
            ("upstream_unreachable", 502),
            ("upstream_timeout", 504),
            ("internal_error", 500),
            ("no_ready_backends", 503),
            ("no_available_backend", 503),
            ("no_eligible_candidates", 404),
            ("overloaded_error", 503),
        ];
        for (code, (name, status)) in ErrorCode::ALL.into_iter().zip(expected) {
            assert_eq!(code.as_str(), name);
            assert_eq!(code.status().as_u16(), status, "{name}");
            assert_eq!(name.parse::<ErrorCode>(), Ok(code));
        }
        assert!("no_such_code".parse::<ErrorCode>().is_err());
    }

    // D-API-03 (SRD ING-06): old codes are aliases of the new ones.
    #[test]
    fn aliases_map_to_current_codes() {
        assert_eq!(
            ErrorCode::NoReadyBackends.canonical(),
            ErrorCode::NoHealthyPool
        );
        assert_eq!(
            ErrorCode::NoAvailableBackend.canonical(),
            ErrorCode::NoHealthyPool
        );
        assert_eq!(
            ErrorCode::NoEligibleCandidates.canonical(),
            ErrorCode::ModelNotRoutable
        );
        assert_eq!(
            ErrorCode::OverloadedError.canonical(),
            ErrorCode::CapacityExhausted
        );
        let aliases: Vec<_> = ErrorCode::ALL
            .into_iter()
            .filter(|c| c.is_alias())
            .collect();
        assert_eq!(aliases.len(), 4);
        for code in ErrorCode::ALL {
            assert!(!code.canonical().is_alias());
        }
    }

    // Mirrors nvcf http_proxy.rs bare_status_error_code.
    #[test]
    fn bare_status_codes_match_stargate() {
        for (status, code) in [
            (400, "invalid_request"),
            (413, "request_too_large"),
            (502, "upstream_unreachable"),
            (503, "no_available_backend"),
            (504, "upstream_timeout"),
            (500, "internal_error"),
            (418, "internal_error"),
        ] {
            assert_eq!(
                ErrorCode::for_bare_status(StatusCode::from_u16(status).unwrap()).as_str(),
                code
            );
        }
    }

    // D-API-10 (SRD PXY-04): retry reasons keep the tunnel_contract.rs strings, add queue_deadline;
    // D-PXY-06 (SRD PXY-09, MDL-08): and draining.
    #[test]
    fn retry_reason_strings_match_tunnel_contract() {
        let expected = [
            "local_connect_failure",
            "model_generation_unavailable",
            "queue_estimate_mismatch",
            "upstream_admission_rejected",
            "chat_usage_rewrite_saturated",
            "upstream_overloaded",
            "upstream_unavailable",
            "upstream_model_unregistered",
            "queue_deadline",
            "draining",
        ];
        assert_eq!(RetryReason::ALL.len(), expected.len());
        for (reason, name) in RetryReason::ALL.into_iter().zip(expected) {
            assert_eq!(reason.as_str(), name);
            assert_eq!(name.parse::<RetryReason>(), Ok(reason));
        }
        assert_eq!(
            RetryReason::UpstreamModelUnregistered.default_scope(),
            RefusalScope::Evict
        );
        assert_eq!(
            RetryReason::QueueDeadline.default_scope(),
            RefusalScope::Transient
        );
        assert_eq!(
            RetryReason::Draining.default_scope(),
            RefusalScope::Transient
        );
    }

    // D-API-03 (SRD ING-06, ING-07): OpenAI error body with code header, request ID, origin.
    #[test]
    fn capacity_exhausted_response_carries_retry_after_model_and_origin() {
        let response = capacity_exhausted("req-1", "llama-3", 1500);
        assert_eq!(response.status.as_u16(), 529);
        assert_eq!(
            response.headers[HEADER_STARGATE_ERROR_CODE],
            "capacity_exhausted"
        );
        assert_eq!(response.headers[HEADER_REQUEST_ID], "req-1");
        assert_eq!(response.headers[RETRY_AFTER], "2");
        assert_eq!(response.headers[CONTENT_TYPE], "application/json");
        assert_eq!(
            body_json(&response),
            serde_json::json!({"error": {
                "message": "Inference capacity is temporarily unavailable.",
                "type": "overloaded_error",
                "param": "",
                "code": "capacity_exhausted",
                "origin": "l2",
                "request_id": "req-1",
                "model": "llama-3",
            }})
        );

        let response = l2_error_response(
            ErrorCode::ModelNotRoutable,
            Some("bad\nid"),
            None,
            Some("no such model"),
            None,
        );
        assert_eq!(response.status, StatusCode::NOT_FOUND);
        assert!(!response.headers.contains_key(HEADER_REQUEST_ID));
        assert!(!response.headers.contains_key(RETRY_AFTER));
        let body = body_json(&response);
        assert_eq!(body["error"]["type"], "not_found_error");
        assert_eq!(body["error"]["message"], "no such model");
        assert!(body["error"].get("model").is_none());

        // no_healthy_pool keeps Stargate's 5 s Retry-After when the caller passes it.
        let response = l2_error_response(
            ErrorCode::NoHealthyPool,
            None,
            None,
            None,
            Some(NO_HEALTHY_POOL_RETRY_AFTER_MS),
        );
        assert_eq!(response.headers[RETRY_AFTER], "5");
    }

    // D-API-10 (SRD PXY-04): the non-retryable variant Pylon sends, with no scope or retry-after.
    #[test]
    fn non_retryable_signal_matches_pylon() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HEADER_STARGATE_REFUSAL_SCOPE,
            HeaderValue::from_static("evict"),
        );
        headers.insert(
            HEADER_STARGATE_RETRY_AFTER_MS,
            HeaderValue::from_static("9"),
        );
        Refusal::non_retryable(
            StatusCode::SERVICE_UNAVAILABLE,
            RetryReason::LocalConnectFailure,
        )
        .insert_signal_headers(&mut headers);
        assert_eq!(headers[HEADER_STARGATE_RETRYABLE], "false");
        assert_eq!(
            headers[HEADER_STARGATE_RETRY_REASON],
            "local_connect_failure"
        );
        assert!(!headers.contains_key(HEADER_STARGATE_REFUSAL_SCOPE));
        assert!(!headers.contains_key(HEADER_STARGATE_RETRY_AFTER_MS));
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert!(!signal.retryable);
        assert_eq!(
            signal.known_reason(),
            Some(RetryReason::LocalConnectFailure)
        );
    }

    // D-API-10 (SRD PXY-04): refusal headers round-trip through the parser.
    #[test]
    fn refusal_headers_round_trip() {
        let refusal = Refusal::new(status_529(), RetryReason::UpstreamOverloaded)
            .with_retry_after_ms(Some(250));
        let response = refusal.response(Some("req-9"), Some("m"));
        assert_eq!(response.status.as_u16(), 529);
        assert_eq!(response.headers[HEADER_STARGATE_RETRYABLE], "true");
        assert_eq!(
            response.headers[HEADER_STARGATE_RETRY_REASON],
            "upstream_overloaded"
        );
        assert_eq!(response.headers[HEADER_STARGATE_RETRY_AFTER_MS], "250");
        assert_eq!(response.headers[HEADER_STARGATE_REFUSAL_SCOPE], "transient");
        assert_eq!(
            response.headers[HEADER_STARGATE_ERROR_CODE],
            "upstream_overloaded"
        );
        let body = body_json(&response);
        assert_eq!(body["error"]["code"], "upstream_overloaded");
        assert_eq!(body["error"]["origin"], "l2");
        assert_eq!(body["error"]["type"], "overloaded_error");

        let signal = RefusalSignal::parse(response.status, &response.headers);
        assert!(signal.retryable);
        assert_eq!(signal.known_reason(), Some(RetryReason::UpstreamOverloaded));
        assert_eq!(signal.retry_after_ms, Some(250));
        assert_eq!(signal.effective_scope(), RefusalScope::Transient);
        assert_eq!(signal.error_code.as_deref(), Some("upstream_overloaded"));
        assert_eq!(signal.known_error_code(), None);

        let evict = Refusal::new(
            StatusCode::NOT_FOUND,
            RetryReason::UpstreamModelUnregistered,
        );
        let mut headers = HeaderMap::new();
        headers.insert(
            HEADER_STARGATE_RETRY_AFTER_MS,
            HeaderValue::from_static("9"),
        );
        evict.insert_signal_headers(&mut headers);
        assert!(!headers.contains_key(HEADER_STARGATE_RETRY_AFTER_MS));
        assert!(!headers.contains_key(HEADER_STARGATE_ERROR_CODE));
        let signal = RefusalSignal::parse(StatusCode::NOT_FOUND, &headers);
        assert_eq!(signal.scope, Some(RefusalScope::Evict));
    }

    // D-API-10 (SRD PXY-04): a released Pylon (no scope header) is never evicted.
    #[test]
    fn legacy_pylon_signal_parses_as_transient() {
        let mut headers = HeaderMap::new();
        headers.insert(HEADER_STARGATE_RETRYABLE, HeaderValue::from_static("TRUE"));
        headers.insert(
            HEADER_STARGATE_RETRY_REASON,
            HeaderValue::from_static("upstream_model_unregistered"),
        );
        headers.insert(
            HEADER_STARGATE_RETRY_AFTER_MS,
            HeaderValue::from_static("x"),
        );
        let signal = RefusalSignal::parse(StatusCode::NOT_FOUND, &headers);
        assert!(signal.retryable);
        assert_eq!(signal.scope, None);
        assert_eq!(signal.retry_after_ms, None);
        assert_eq!(signal.effective_scope(), RefusalScope::Transient);

        headers.insert(
            HEADER_STARGATE_RETRY_REASON,
            HeaderValue::from_static("future_reason"),
        );
        headers.insert(
            HEADER_STARGATE_REFUSAL_SCOPE,
            HeaderValue::from_static("odd"),
        );
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert_eq!(signal.reason.as_deref(), Some("future_reason"));
        assert_eq!(signal.effective_scope(), RefusalScope::Transient);

        // A success status is never a refusal, whatever the headers say.
        assert!(!RefusalSignal::parse(StatusCode::OK, &headers).retryable);
    }

    // Mirrors Stargate retry.rs header_str: repeated headers count as absent, no trimming.
    // D-API-10 (SRD PXY-04): one parser with Stargate's exact semantics.
    #[test]
    fn signal_parsing_matches_stargate_header_str() {
        let mut headers = HeaderMap::new();
        headers.append(HEADER_STARGATE_RETRYABLE, HeaderValue::from_static("true"));
        headers.append(HEADER_STARGATE_RETRYABLE, HeaderValue::from_static("false"));
        headers.insert(
            HEADER_STARGATE_RETRY_AFTER_MS,
            HeaderValue::from_static(" 250"),
        );
        headers.insert(
            HEADER_STARGATE_REFUSAL_SCOPE,
            HeaderValue::from_static("evict "),
        );
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert!(!signal.retryable);
        assert_eq!(signal.retry_after_ms, None);
        assert_eq!(signal.scope, None);
        assert_eq!(signal.effective_scope(), RefusalScope::Transient);

        // Reason: single value, trimmed, empty means retryable_upstream_response (retry.rs).
        let mut headers = HeaderMap::new();
        headers.insert(
            HEADER_STARGATE_RETRY_REASON,
            HeaderValue::from_static(" upstream_overloaded "),
        );
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert_eq!(signal.known_reason(), Some(RetryReason::UpstreamOverloaded));
        headers.insert(HEADER_STARGATE_RETRY_REASON, HeaderValue::from_static("  "));
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert_eq!(signal.reason, None);
        assert_eq!(signal.retry_reason(), "retryable_upstream_response");
        headers.append(HEADER_STARGATE_RETRY_REASON, HeaderValue::from_static("x"));
        let signal = RefusalSignal::parse(StatusCode::SERVICE_UNAVAILABLE, &headers);
        assert_eq!(signal.retry_reason(), "retryable_upstream_response");

        // Error code: the first value, as attempt.rs pylon_error_code reads it.
        let mut headers = HeaderMap::new();
        headers.append(
            HEADER_STARGATE_ERROR_CODE,
            HeaderValue::from_static("invalid_request"),
        );
        headers.append(
            HEADER_STARGATE_ERROR_CODE,
            HeaderValue::from_static("other"),
        );
        let signal = RefusalSignal::parse(StatusCode::BAD_REQUEST, &headers);
        assert_eq!(signal.known_error_code(), Some(ErrorCode::InvalidRequest));
    }

    // D-API-10 (SRD BKD-08): Dynamo frontend statuses become refusals with the SDD's reasons.
    #[test]
    fn dynamo_frontend_statuses_map_to_refusals() {
        // (model_registered = false here, so the 404 case is a positive model-not-found signal.)
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let overload = DynamoOverloadStatus::default();
        assert_eq!(overload.status().as_u16(), 529);
        let mut headers = HeaderMap::new();
        for (status, reason, scope) in [
            (
                529,
                RetryReason::UpstreamOverloaded,
                RefusalScope::Transient,
            ),
            (429, RetryReason::QueueDeadline, RefusalScope::Transient),
            (
                503,
                RetryReason::UpstreamUnavailable,
                RefusalScope::Transient,
            ),
            (
                404,
                RetryReason::UpstreamModelUnregistered,
                RefusalScope::Evict,
            ),
        ] {
            let status = StatusCode::from_u16(status).unwrap();
            let refusal =
                refusal_from_dynamo_frontend(status, &headers, overload, false, now).unwrap();
            assert_eq!(refusal.status, status);
            assert!(refusal.retryable);
            assert_eq!(refusal.reason, reason);
            assert_eq!(refusal.scope, scope);
            assert_eq!(refusal.retry_after_ms, None);
        }
        for status in [200, 400, 500, 504] {
            let status = StatusCode::from_u16(status).unwrap();
            assert_eq!(
                refusal_from_dynamo_frontend(status, &headers, overload, false, now),
                None
            );
        }
        // An operator-configured overload status of 503 means overload, not unavailable.
        let busy_503 = DynamoOverloadStatus::try_from(StatusCode::SERVICE_UNAVAILABLE).unwrap();
        let refusal = refusal_from_dynamo_frontend(
            StatusCode::SERVICE_UNAVAILABLE,
            &headers,
            busy_503,
            true,
            now,
        )
        .unwrap();
        assert_eq!(refusal.reason, RetryReason::UpstreamOverloaded);
        assert_eq!(
            refusal_from_dynamo_frontend(status_529(), &headers, busy_503, true, now),
            None
        );

        headers.insert(RETRY_AFTER, HeaderValue::from_static("3"));
        let refusal =
            refusal_from_dynamo_frontend(status_529(), &headers, overload, true, now).unwrap();
        assert_eq!(refusal.retry_after_ms, Some(3000));
    }

    // D-API-10 (SRD PXY-04, BKD-08): a 404 for a model that is still registered is the request's
    // own answer: it passes through and is never retried, so it cannot evict the model.
    #[test]
    fn dynamo_frontend_404_for_registered_model_passes_through() {
        let now = SystemTime::UNIX_EPOCH;
        let overload = DynamoOverloadStatus::default();
        let headers = HeaderMap::new();
        assert_eq!(
            refusal_from_dynamo_frontend(StatusCode::NOT_FOUND, &headers, overload, true, now),
            None
        );
        let refusal =
            refusal_from_dynamo_frontend(StatusCode::NOT_FOUND, &headers, overload, false, now)
                .unwrap();
        assert_eq!(refusal.scope, RefusalScope::Evict);
        // model_registered matters only for 404.
        assert!(
            refusal_from_dynamo_frontend(
                StatusCode::SERVICE_UNAVAILABLE,
                &headers,
                overload,
                true,
                now
            )
            .is_some()
        );
        assert_eq!(EVICTION_TTL, std::time::Duration::from_secs(30));
    }

    // D-API-10 (SRD BKD-08): only 429, 503 or 529 can be configured as the overload status.
    #[test]
    fn dynamo_overload_status_is_restricted() {
        for status in [429, 503, 529] {
            let status = StatusCode::from_u16(status).unwrap();
            assert_eq!(
                DynamoOverloadStatus::try_from(status).unwrap().status(),
                status
            );
        }
        for status in [400, 404, 500, 507] {
            assert!(DynamoOverloadStatus::try_from(StatusCode::from_u16(status).unwrap()).is_err());
        }
    }

    // Mirrors Pylon backend_error_retry_reason behaviour.
    #[test]
    fn engine_error_classification_matches_pylon() {
        let listed = default_retryable_engine_statuses();
        let empty = HeaderMap::new();
        let mut zero_length = HeaderMap::new();
        zero_length.insert(CONTENT_LENGTH, HeaderValue::from_static("0"));
        let classify = |status: u16, headers: &HeaderMap, dynamo: bool| {
            classify_engine_error(
                StatusCode::from_u16(status).unwrap(),
                headers,
                &listed,
                dynamo,
            )
        };
        assert_eq!(
            classify(529, &empty, true),
            Some(RetryReason::UpstreamOverloaded)
        );
        assert_eq!(
            classify(503, &empty, true),
            Some(RetryReason::UpstreamUnavailable)
        );
        assert_eq!(
            classify(404, &zero_length, true),
            Some(RetryReason::UpstreamModelUnregistered)
        );
        assert_eq!(classify(404, &zero_length, false), None);
        assert_eq!(classify(404, &empty, true), None);
        assert_eq!(classify(429, &empty, true), None);
        assert_eq!(
            classify_engine_error(StatusCode::TOO_MANY_REQUESTS, &empty, &[], true),
            None
        );
    }

    #[test]
    fn retry_after_accepts_seconds_and_http_dates() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(784_111_717);
        let mut headers = HeaderMap::new();
        assert_eq!(retry_after_millis(&headers, now), None);
        headers.insert(RETRY_AFTER, HeaderValue::from_static(" 12 "));
        assert_eq!(retry_after_millis(&headers, now), Some(12_000));
        // Sun, 06 Nov 1994 08:49:37 GMT is 784111777 seconds after the epoch.
        headers.insert(
            RETRY_AFTER,
            HeaderValue::from_static("Sun, 06 Nov 1994 08:49:37 GMT"),
        );
        assert_eq!(retry_after_millis(&headers, now), Some(60_000));
        let later = now + Duration::from_secs(120);
        assert_eq!(retry_after_millis(&headers, later), Some(0));
        headers.insert(RETRY_AFTER, HeaderValue::from_static("soon"));
        assert_eq!(retry_after_millis(&headers, now), None);
    }
}
