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
//!   the mapping of the Dynamo frontend's 529 / 429 / 503 to refusals
//!   ([`refusal_from_dynamo_frontend`]).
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
//!   `queue_deadline` (D-API-10).
//! - Header names and values are those of `tunnel_contract.rs`: `x-stargate-retryable` is written
//!   `true`/`false` and read case-insensitively (Stargate `retry.rs`); `x-stargate-retry-after-ms`
//!   is a decimal `u64`. A pool-generated refusal carries its reason as `x-stargate-error-code`,
//!   as Pylon's `problem_response_headers(RETRY_REASON_...)` does, so Stargate's
//!   `pylon_error_code` keeps working.
//! - Retry-After parsing reproduces Pylon's `retry_after_millis` (delta seconds or HTTP-date).
//! - [`classify_engine_error`] reproduces Pylon's `backend_error_retry_reason`.
//!
//! Design note (D-API-10): the SDD defines the `transient` / `evict` scopes but not which reasons
//! get which. Here `evict` means "this pool cannot serve this model until its published state
//! changes", so only `upstream_model_unregistered` defaults to it ([`RetryReason::default_scope`]);
//! every other reason is `transient`. A refusal without the scope header (every Pylon released
//! today) is read as `transient`.
//!
//! Design note (D-API-03): pool-generated refusal codes (the retry reasons) are not in the
//! caller-facing catalog. Callers never see them: when every pool refused, Stargate answers with
//! `capacity_exhausted` (D-SG-16). Only a pool-generated `invalid_request` reaches callers, and it
//! is in the catalog.

use std::fmt;
use std::str::FromStr;
use std::time::SystemTime;

use http::header::{CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};

use crate::headers::{HEADER_REQUEST_ID, HEADER_STARGATE_ERROR_CODE};

/// Whether the attempt may be retried on another pool: `true` or `false`.
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_RETRYABLE: &str = "x-stargate-retryable";
/// Why the attempt was refused; a [`RetryReason`] string.
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_RETRY_REASON: &str = "x-stargate-retry-reason";
/// How long the refusing pool asks to be left alone, decimal milliseconds.
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_RETRY_AFTER_MS: &str = "x-stargate-retry-after-ms";
/// Refusal scope, `transient` or `evict` (new in L2, D-API-10).
pub const HEADER_STARGATE_REFUSAL_SCOPE: &str = "x-stargate-refusal-scope";
/// Legacy Pylon hint that an upstream response was retryable (nvcf `tunnel_contract.rs`).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_UPSTREAM_RETRYABLE: &str = "x-stargate-upstream-retryable";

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
}

impl RetryReason {
    /// Every reason.
    pub const ALL: [Self; 9] = [
        Self::LocalConnectFailure,
        Self::ModelGenerationUnavailable,
        Self::QueueEstimateMismatch,
        Self::UpstreamAdmissionRejected,
        Self::ChatUsageRewriteSaturated,
        Self::UpstreamOverloaded,
        Self::UpstreamUnavailable,
        Self::UpstreamModelUnregistered,
        Self::QueueDeadline,
    ];

    /// The stable wire string (nvcf `tunnel_contract.rs` `RETRY_REASON_*`).
    // TODO(merge): use the wire::tunnel_contract RETRY_REASON_* constants here (identical strings).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalConnectFailure => "local_connect_failure",
            Self::ModelGenerationUnavailable => "model_generation_unavailable",
            Self::QueueEstimateMismatch => "queue_estimate_mismatch",
            Self::UpstreamAdmissionRejected => "upstream_admission_rejected",
            Self::ChatUsageRewriteSaturated => "chat_usage_rewrite_saturated",
            Self::UpstreamOverloaded => "upstream_overloaded",
            Self::UpstreamUnavailable => "upstream_unavailable",
            Self::UpstreamModelUnregistered => "upstream_model_unregistered",
            Self::QueueDeadline => "queue_deadline",
        }
    }

    // D-API-10 (SRD PXY-04): evict only when the pool cannot serve the model until its state
    // changes; everything else is transient.
    /// The scope a refusal with this reason gets unless the proxy says otherwise.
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
/// Serializes as `{"error": {"message", "type", "param": null, "code", "origin",
/// "request_id"?, "model"?}}`. `param` is always `null`; `request_id` and `model` are omitted when
/// unknown. OpenAI clients ignore the extra fields.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OpenAiError<'a> {
    /// Human-readable message. Never contains caller credentials (SRD SEC-L2-07).
    pub message: &'a str,
    /// OpenAI error type, for example `overloaded_error`.
    #[serde(rename = "type")]
    pub error_type: &'a str,
    /// Always `null`; kept for clients that read it.
    pub param: Option<&'a str>,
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
        param: None,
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

/// A pool proxy refusal (D-PXY-03, D-API-10): sent before any response byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The HTTP status of the refusal response (for example 529, 429 or 503).
    pub status: StatusCode,
    /// Why the proxy refused.
    pub reason: RetryReason,
    /// How Stargate should treat this pool.
    pub scope: RefusalScope,
    /// How long the pool asks Stargate to wait before sending it this model again, if known.
    pub retry_after_ms: Option<u64>,
}

impl Refusal {
    /// A refusal with the reason's default scope and no retry-after.
    pub const fn new(status: StatusCode, reason: RetryReason) -> Self {
        Self {
            status,
            reason,
            scope: reason.default_scope(),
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
    /// Write the refusal signal: `x-stargate-retryable: true`, the reason, the scope and, when
    /// known, `x-stargate-retry-after-ms`. Replaces existing values.
    ///
    /// Use this alone when relaying an engine's own error response marked retryable (the body is
    /// the engine's, so it gets no error code, as in Pylon); use [`Self::response`] when the
    /// proxy generates the response.
    pub fn insert_signal_headers(&self, headers: &mut HeaderMap) {
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_RETRYABLE),
            HeaderValue::from_static("true"),
        );
        headers.insert(
            HeaderName::from_static(HEADER_STARGATE_RETRY_REASON),
            HeaderValue::from_static(self.reason.as_str()),
        );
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
            param: None,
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
    /// `x-stargate-retry-reason`, if present and ASCII.
    pub reason: Option<String>,
    /// `x-stargate-retry-after-ms`, if present and a decimal `u64`.
    pub retry_after_ms: Option<u64>,
    /// `x-stargate-refusal-scope`, if present and known; `None` from proxies that predate it.
    pub scope: Option<RefusalScope>,
    /// `x-stargate-error-code`, if present and ASCII.
    pub error_code: Option<String>,
}

impl RefusalSignal {
    // D-API-10 (SRD PXY-04, BKD-08): one parser for refusals from both backend kinds.
    /// Read the refusal signal from a response head (Stargate `retry.rs` semantics for
    /// `x-stargate-retryable`: case-insensitive `true`, ignored on success statuses).
    pub fn parse(status: StatusCode, headers: &HeaderMap) -> Self {
        let text = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        Self {
            retryable: !status.is_success()
                && text(HEADER_STARGATE_RETRYABLE)
                    .is_some_and(|value| value.eq_ignore_ascii_case("true")),
            reason: text(HEADER_STARGATE_RETRY_REASON).map(str::to_owned),
            retry_after_ms: text(HEADER_STARGATE_RETRY_AFTER_MS)
                .and_then(|value| value.parse().ok()),
            scope: text(HEADER_STARGATE_REFUSAL_SCOPE).and_then(|value| value.parse().ok()),
            error_code: text(HEADER_STARGATE_ERROR_CODE).map(str::to_owned),
        }
    }

    /// The scope to act on: the header's, else the reason's default, else `transient`.
    pub fn effective_scope(&self) -> RefusalScope {
        self.scope
            .or_else(|| self.known_reason().map(RetryReason::default_scope))
            .unwrap_or_default()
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

/// Default overload status of the Dynamo frontend (`DYN_HTTP_OVERLOAD_STATUS_CODE` unset).
pub const DYNAMO_DEFAULT_OVERLOAD_STATUS: u16 = STATUS_OVERLOADED;

// D-API-10 (SRD BKD-08, PXY-04): Dynamo frontend 529 / 429 / 503 become refusals at the tunnel.
/// Map a Dynamo frontend response status to a refusal, at the tunnel boundary only.
///
/// - `overload_status` (529 unless `DYN_HTTP_OVERLOAD_STATUS_CODE` changed it; all workers busy)
///   becomes `upstream_overloaded`. It is checked first, as the frontend does, so an operator who
///   sets it to 503 gets overload, not unavailable.
/// - 429 (queue deadline passed) becomes `queue_deadline`.
/// - 503 (no routable worker) becomes `upstream_unavailable`.
///
/// Every other status returns `None` and the response passes through unchanged. The status is
/// kept; the scope is `transient`; `Retry-After`, if the frontend set one, becomes the
/// retry-after. Direct HTTP clients of the frontend never go through this function (D-PXY-13).
pub fn refusal_from_dynamo_frontend(
    status: StatusCode,
    response_headers: &HeaderMap,
    overload_status: StatusCode,
    now: SystemTime,
) -> Option<Refusal> {
    let reason = if status == overload_status {
        RetryReason::UpstreamOverloaded
    } else {
        match status {
            StatusCode::TOO_MANY_REQUESTS => RetryReason::QueueDeadline,
            StatusCode::SERVICE_UNAVAILABLE => RetryReason::UpstreamUnavailable,
            _ => return None,
        }
    };
    Some(
        Refusal::new(status, reason)
            .with_scope(RefusalScope::Transient)
            .with_retry_after_ms(retry_after_millis(response_headers, now)),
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

    // D-API-10: retry reasons keep the tunnel_contract.rs strings and add queue_deadline.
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
        ];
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
    }

    // D-API-03 (SRD ING-06, ING-07): OpenAI error body with code header, request ID, origin.
    #[test]
    fn capacity_exhausted_response_carries_retry_after_model_and_origin() {
        let response = l2_error_response(
            ErrorCode::CapacityExhausted,
            Some("req-1"),
            Some("llama-3"),
            None,
            Some(1500),
        );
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
                "param": null,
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

    // D-API-10 (SRD SVC-04): signals from released Pylons (no scope header) still parse.
    #[test]
    fn legacy_pylon_signal_parses_with_default_scope() {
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
        assert_eq!(signal.effective_scope(), RefusalScope::Evict);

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

    // D-API-10 (SRD BKD-08): Dynamo frontend statuses become refusals with the SDD's reasons.
    #[test]
    fn dynamo_frontend_statuses_map_to_refusals() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let overload = status_529();
        let mut headers = HeaderMap::new();
        for (status, reason) in [
            (529, RetryReason::UpstreamOverloaded),
            (429, RetryReason::QueueDeadline),
            (503, RetryReason::UpstreamUnavailable),
        ] {
            let status = StatusCode::from_u16(status).unwrap();
            let refusal = refusal_from_dynamo_frontend(status, &headers, overload, now).unwrap();
            assert_eq!(refusal.status, status);
            assert_eq!(refusal.reason, reason);
            assert_eq!(refusal.scope, RefusalScope::Transient);
            assert_eq!(refusal.retry_after_ms, None);
        }
        for status in [200, 400, 404, 500, 504] {
            let status = StatusCode::from_u16(status).unwrap();
            assert_eq!(
                refusal_from_dynamo_frontend(status, &headers, overload, now),
                None
            );
        }
        // An operator-configured overload status of 503 means overload, not unavailable.
        let refusal = refusal_from_dynamo_frontend(
            StatusCode::SERVICE_UNAVAILABLE,
            &headers,
            StatusCode::SERVICE_UNAVAILABLE,
            now,
        )
        .unwrap();
        assert_eq!(refusal.reason, RetryReason::UpstreamOverloaded);
        assert_eq!(
            refusal_from_dynamo_frontend(overload, &headers, StatusCode::SERVICE_UNAVAILABLE, now),
            None
        );

        headers.insert(RETRY_AFTER, HeaderValue::from_static("3"));
        let refusal = refusal_from_dynamo_frontend(overload, &headers, overload, now).unwrap();
        assert_eq!(refusal.retry_after_ms, Some(3000));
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
