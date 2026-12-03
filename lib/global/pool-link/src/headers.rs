// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Header policy: the one set of header rules Stargate and both pool proxies apply.
//!
//! Everything here is a pure function over [`http::HeaderMap`] / [`http::HeaderName`]. Pylon calls
//! it from its tunnel handler, the Dynamo frontend calls it in its tunnel handler before the request
//! reaches the axum router, and Stargate uses the same predicate on entry and exit, so the rules
//! cannot drift between backend kinds.
//!
//! Implements:
//! - SDD 3.5, D-PXY-12 (SRD PXY-05, PXY-06, ING-11): internal-header predicate
//!   ([`is_internal_header`]), required-header check ([`validate_required_headers`]), the headers
//!   removed before the engine ([`engine_request_headers`]), the priority mapping
//!   ([`dynamo_request_priority`], [`apply_dynamo_priority_headers`]) and the served-by response
//!   headers ([`insert_served_by_headers`]).
//! - SDD 3.5, D-PXY-07 (SRD PXY-05): what the pool proxy strips, maps and adds.
//! - SDD 3.1, D-API-02 (SRD ING-11, SEC-L2-07): trusted header names, entry stripping
//!   ([`accept_on_entry`]) and the names Stargate adds for the pool proxy
//!   ([`HEADER_STARGATE_CONVERSATION_KEY`], [`HEADER_STARGATE_DEADLINE_MS`]).
//! - SDD 3.5, D-PXY-08 (SRD PXY-14): the replica affinity key ([`engine_session_id`]).
//!
//! # Compatibility kept
//!
//! PXY-06 requires Pylon parity. The request filter reproduces, rule for rule, Pylon's
//! `quic_http_tunnel/core.rs` `should_forward_header` and `send_upstream_request` (nvcf, commit
//! 88e4755b7): hop-by-hop headers and the names listed in `Connection` are dropped, every
//! `x-stargate-*` header is dropped (`tunnel_contract.rs` `is_internal_control_header`), inbound
//! `x-dynamo-request-priority` / `x-dynamo-request-strict-priority` are dropped so the proxy is
//! their only writer, `host`, `x-method` and `x-path` are dropped, `/v1/messages` forwards only an
//! allowlist, and `/v1/decisions` and `/v1/systemone` drop caller credentials. The response filter
//! reproduces `should_forward_response_header`. The priority mapping reproduces Pylon's
//! `backend.rs` `request_priority` and `apply_priority_headers`, including the clamp of ceilings
//! above `i32::MAX` and the constant strict-priority value `0`. Header names are the ones in nvcf
//! `tunnel_contract.rs`; the tests mirror Pylon's tests of the same rules.
//!
//! Design note (SEC-L2-07): Pylon strips caller credentials only on `/v1/decisions` and
//! `/v1/systemone`; on the OpenAI routes it forwards them, and the SDD (D-API-02) relies on the
//! gateway having stripped them already. This module keeps Pylon's behaviour (PXY-06) and exposes
//! [`CALLER_CREDENTIAL_HEADERS`] so a stricter policy is one call away if the L2 owner asks for it.
//!
//! Design note (D-API-02): the SDD says every `x-stargate-*` header is removed on entry "unless
//! listed" and lists only `x-stargate-last-pool-id`. Stargate's existing gateway contract also
//! accepts `x-stargate-last-cluster-id` (renamed, still accepted) and `x-stargate-max-wait-ms`
//! (`ProxyRetryConfig::request_retry_budget_ms_header`); [`accept_on_entry`] keeps both so current
//! callers keep working (SRD ING-18).
//!
//! Design note (D-API-09, D-PXY-07): the SDD names the served-by headers (`x-l2-region`,
//! `x-l2-pool`) but not which layer fills which. The pool proxy does not know its region and may
//! not know the pool ID Stargate derives from its token (D-PRL-01), so [`ServedBy`] takes each
//! value as optional: the pool proxy writes what it knows, and Stargate overwrites both from its
//! pool view on exit. Neither name starts with `x-stargate-`, so exit stripping keeps them.

use std::collections::HashSet;

use http::header::{AUTHORIZATION, CONNECTION, CONTENT_LENGTH, COOKIE, PROXY_AUTHORIZATION};
use http::{HeaderMap, HeaderName, HeaderValue};

/// Request ID (required, D-API-02).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_REQUEST_ID: &str = "x-request-id";
/// Model (required, D-API-02).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_MODEL: &str = "x-model";
/// Input-token estimate, decimal `u64` (required, D-API-02).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_INPUT_TOKENS: &str = "x-input-tokens";
/// Routing key (optional).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_ROUTING_KEY: &str = "x-routing-key";
/// Routing scope, for example `ec` (new in L2).
pub const HEADER_ROUTING_SCOPE: &str = "x-routing-scope";
/// Opaque caller account, the salt of the conversation key (new in L2, D-SG-11).
pub const HEADER_CALLER_ACCOUNT: &str = "x-caller-account";
/// Priority rank, decimal `u32`, lower is more urgent (optional).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_PRIORITY: &str = "x-priority";
/// Wait budget in milliseconds (optional).
pub const HEADER_MAX_WAIT_MS: &str = "x-max-wait-ms";
/// Time allowed to the first byte, in milliseconds (new in L2, D-SG-03).
pub const HEADER_REQUEST_TIMEOUT_MS: &str = "x-request-timeout-ms";
/// Session key that Dynamo's router reads; passed through unchanged.
pub const HEADER_DYNAMO_SESSION_ID: &str = "x-dynamo-session-id";
/// Alternative session key header; passed through unchanged.
pub const HEADER_SESSION_ID: &str = "x-session-id";

/// Prefix of every L2-internal header.
pub const INTERNAL_HEADER_PREFIX: &str = "x-stargate-";
/// Last-pool hint from the gateway (D-API-02; renames `x-stargate-last-cluster-id`).
pub const HEADER_STARGATE_LAST_POOL_ID: &str = "x-stargate-last-pool-id";
/// Legacy last-cluster hint, still accepted on entry (nvcf `tunnel_contract.rs`).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_LAST_CLUSTER_ID: &str = "x-stargate-last-cluster-id";
/// Legacy retry budget header of Stargate's gateway contract, still accepted on entry.
pub const HEADER_STARGATE_MAX_WAIT_MS: &str = "x-stargate-max-wait-ms";
/// Conversation key Stargate passes to the pool proxy: `ck1:<16 hex>` (D-SG-31, D-API-02).
pub const HEADER_STARGATE_CONVERSATION_KEY: &str = "x-stargate-conversation-key";
/// Absolute deadline for the attempt, Unix milliseconds; the proxy cancels at it (D-SG-03).
pub const HEADER_STARGATE_DEADLINE_MS: &str = "x-stargate-deadline-ms";
/// Stargate's expected queue time hint to Pylon (nvcf `tunnel_contract.rs`).
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_EXPECTED_QUEUE_MS: &str = "x-stargate-expected-queue-ms";
/// Error code on every L2-generated error (D-API-03). Internal by prefix, but deliberately
/// visible to callers: see [`is_caller_visible_internal_header`].
// TODO(merge): re-export from wire::tunnel_contract
pub const HEADER_STARGATE_ERROR_CODE: &str = "x-stargate-error-code";

/// Engine priority header the proxy derives for Dynamo engines (Pylon `backend.rs`).
pub const HEADER_DYNAMO_REQUEST_PRIORITY: &str = "x-dynamo-request-priority";
/// Engine strict-priority header; always `0` (Pylon `backend.rs`).
pub const HEADER_DYNAMO_REQUEST_STRICT_PRIORITY: &str = "x-dynamo-request-strict-priority";
/// Default priority band ceiling (Pylon `DEFAULT_PRIORITY_CEILING`).
pub const DEFAULT_PRIORITY_CEILING: u32 = 3600;

/// Served-by: the serving region (D-API-09, SRD ING-13).
pub const HEADER_L2_REGION: &str = "x-l2-region";
/// Served-by: the opaque pool ID, also usable as the gateway's last-pool hint (D-API-09).
pub const HEADER_L2_POOL: &str = "x-l2-pool";

/// The three headers every inference request must carry (D-API-02).
// TODO(merge): re-export from wire::tunnel_contract
pub const REQUIRED_REQUEST_HEADERS: [&str; 3] =
    [HEADER_REQUEST_ID, HEADER_MODEL, HEADER_INPUT_TOKENS];

/// Caller credentials removed on routes that strip them (Pylon `CALLER_CREDENTIAL_HEADERS`).
pub const CALLER_CREDENTIAL_HEADERS: [HeaderName; 4] = [
    AUTHORIZATION,
    HeaderName::from_static("x-api-key"),
    PROXY_AUTHORIZATION,
    COOKIE,
];

// D-PXY-12 (SRD PXY-05, ING-11): one internal-header predicate for Stargate and both proxies.
// TODO(merge): delegate to wire::tunnel_contract::is_internal_control_header (same semantics).
/// Whether `name` is L2-internal control metadata (`x-stargate-*`).
///
/// Same semantics as nvcf `tunnel_contract.rs` `is_internal_control_header`: `HeaderName` is
/// already lowercase, so this is an allocation-free prefix test and case-insensitive on the wire.
/// Internal headers are consumed at a proxy boundary and never reach an engine or a caller.
pub fn is_internal_header(name: &HeaderName) -> bool {
    name.as_str().starts_with(INTERNAL_HEADER_PREFIX)
}

/// Whether an internal header must survive Stargate's exit stripping because callers read it.
///
/// Today only [`HEADER_STARGATE_ERROR_CODE`] (D-API-03); Stargate restores it after its own filter
/// (nvcf `http_proxy/attempt.rs`).
pub fn is_caller_visible_internal_header(name: &HeaderName) -> bool {
    name.as_str() == HEADER_STARGATE_ERROR_CODE
}

// D-API-02 (SRD ING-11): x-stargate-* headers are removed on entry unless listed.
/// Whether Stargate keeps an inbound header from its authenticated upstream.
///
/// Non-internal headers are kept; internal ones only if they are the gateway's hints
/// ([`HEADER_STARGATE_LAST_POOL_ID`], and for current callers [`HEADER_STARGATE_LAST_CLUSTER_ID`]
/// and [`HEADER_STARGATE_MAX_WAIT_MS`]). Hop-by-hop handling is left to the HTTP server.
pub fn accept_on_entry(name: &HeaderName) -> bool {
    !is_internal_header(name)
        || matches!(
            name.as_str(),
            HEADER_STARGATE_LAST_POOL_ID
                | HEADER_STARGATE_LAST_CLUSTER_ID
                | HEADER_STARGATE_MAX_WAIT_MS
        )
}

/// Hop-by-hop headers (nvcf `stargate-protocol` `common.rs` `is_hop_by_hop_header`).
// TODO(merge): re-export from wire if the wire workstream moved nvcf `common.rs` too.
pub fn is_hop_by_hop_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "proxy-connection"
            | "keep-alive"
            | "transfer-encoding"
            | "te"
            | "trailer"
            | "upgrade"
    )
}

// TODO(merge): re-export from wire if the wire workstream moved nvcf `common.rs` too.
/// The header names listed in every `Connection` header value; they are hop-by-hop too.
///
/// Same parsing as nvcf `common.rs` `connection_header_names`: comma-split across all lines,
/// trimmed, invalid names skipped.
pub fn connection_header_names(headers: &HeaderMap) -> HashSet<HeaderName> {
    headers
        .get_all(CONNECTION)
        .iter()
        .flat_map(|value| value.as_bytes().split(|byte| *byte == b','))
        .filter_map(|name| HeaderName::from_bytes(name.trim_ascii()).ok())
        .collect()
}

/// Whether the inbound engine priority headers apply; the proxy is their only writer.
fn is_engine_priority_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        HEADER_DYNAMO_REQUEST_PRIORITY | HEADER_DYNAMO_REQUEST_STRICT_PRIORITY
    )
}

// D-PXY-12 (SRD PXY-05, PXY-06): the per-name request filter, identical to Pylon's.
/// Whether a tunnel request header may be forwarded to the engine, before route rules.
///
/// Drops hop-by-hop and internal headers, inbound engine priority headers, `host`, and the
/// tunnel pseudo headers `x-method` and `x-path` (Pylon `should_forward_header`). Names listed in
/// `Connection` are dropped separately by [`engine_request_headers`].
pub fn should_forward_request_header(name: &HeaderName) -> bool {
    !is_hop_by_hop_header(name)
        && !is_internal_header(name)
        && !is_engine_priority_header(name)
        && !matches!(name.as_str(), "host" | "x-method" | "x-path")
}

/// Whether an engine response header may be relayed back over the tunnel.
///
/// Drops hop-by-hop and internal headers (so an engine cannot spoof refusal metadata) and
/// `content-length`, which the tunnel framing replaces (Pylon `should_forward_response_header`).
pub fn should_forward_response_header(name: &HeaderName) -> bool {
    !is_hop_by_hop_header(name) && !is_internal_header(name) && name != CONTENT_LENGTH
}

/// Route-specific header rules (Pylon `send_upstream_request`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteHeaderRule {
    /// Forward every header the per-name filter allows.
    Default,
    /// `/v1/messages`: forward only protocol and trace headers ([`is_messages_backend_header`]).
    MessagesAllowlist,
    /// `/v1/decisions`, `/v1/systemone`: also drop [`CALLER_CREDENTIAL_HEADERS`].
    StripCallerCredentials,
}

impl RouteHeaderRule {
    /// The rule for a request path; the query string, if any, is ignored.
    pub fn for_path(path_and_query: &str) -> Self {
        match path_and_query.split('?').next() {
            Some("/v1/messages") => Self::MessagesAllowlist,
            Some("/v1/decisions" | "/v1/systemone") => Self::StripCallerCredentials,
            _ => Self::Default,
        }
    }
}

/// The `/v1/messages` allowlist (Pylon `is_messages_backend_header`).
pub fn is_messages_backend_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "content-type"
            | "content-length"
            | "accept"
            | "accept-encoding"
            | "anthropic-version"
            | "anthropic-beta"
            | "user-agent"
            | "traceparent"
            | "tracestate"
            | "baggage"
            | "x-request-id"
    )
}

// D-PXY-07 (SRD PXY-05, PXY-06): everything removed before the engine, matching Pylon.
/// The headers to send to the engine for a tunnel request, before priority derivation.
///
/// Applies [`should_forward_request_header`], drops names listed in `Connection`, then the
/// [`RouteHeaderRule`] for `path_and_query`. Multi-valued headers keep all values in order.
/// The caller then adds derived headers ([`apply_dynamo_priority_headers`],
/// [`engine_session_id`]) and trace context, as Pylon does.
pub fn engine_request_headers(path_and_query: &str, inbound: &HeaderMap) -> HeaderMap {
    let connection_headers = connection_header_names(inbound);
    let rule = RouteHeaderRule::for_path(path_and_query);
    let mut out = HeaderMap::with_capacity(inbound.len());
    for (name, value) in inbound {
        let keep = should_forward_request_header(name)
            && !connection_headers.contains(name)
            && match rule {
                RouteHeaderRule::Default => true,
                RouteHeaderRule::MessagesAllowlist => is_messages_backend_header(name),
                RouteHeaderRule::StripCallerCredentials => {
                    !CALLER_CREDENTIAL_HEADERS.contains(name)
                }
            };
        if keep {
            out.append(name, value.clone());
        }
    }
    out
}

// D-PXY-12 (SRD PXY-05): priority mapping ceiling - min(rank, ceiling), from Pylon backend.rs.
/// Map the platform rank (lower is more urgent, `None` = unconfigured) to Dynamo's engine
/// priority (higher wins, read as seconds of queue head start): `ceiling - min(rank, ceiling)`.
///
/// Absent ranks map to `0`, the lowest value. Ceilings above `i32::MAX` are clamped so the result
/// is a valid `i32`. A ceiling of `0` maps every rank to `0`.
pub fn dynamo_request_priority(rank: Option<u32>, ceiling: u32) -> i32 {
    let ceiling = ceiling.min(i32::MAX as u32);
    let rank = rank.unwrap_or(ceiling).min(ceiling);
    // Both are at most i32::MAX after the clamp, so the difference fits.
    (ceiling - rank) as i32
}

/// Write both Dynamo priority headers, replacing any value, and return the derived priority.
///
/// Always emits `x-dynamo-request-priority` (from [`dynamo_request_priority`]) and
/// `x-dynamo-request-strict-priority: 0`, also when the rank is absent, exactly as Pylon does.
/// Call it only for engines with Dynamo's priority dialect and not for health probes; for other
/// engines the inbound engine headers are still stripped by [`engine_request_headers`].
pub fn apply_dynamo_priority_headers(
    rank: Option<u32>,
    ceiling: u32,
    engine_headers: &mut HeaderMap,
) -> i32 {
    let priority = dynamo_request_priority(rank, ceiling);
    engine_headers.insert(
        HeaderName::from_static(HEADER_DYNAMO_REQUEST_PRIORITY),
        HeaderValue::from(priority),
    );
    engine_headers.insert(
        HeaderName::from_static(HEADER_DYNAMO_REQUEST_STRICT_PRIORITY),
        HeaderValue::from_static("0"),
    );
    priority
}

// D-PXY-08 (SRD PXY-14): replica affinity key = caller session key, else the conversation key.
/// The `x-dynamo-session-id` value the engine should see, if the proxy must set one.
///
/// Returns `None` when the inbound request already carries `x-dynamo-session-id` (the caller's
/// session key wins and is forwarded unchanged) or carries no conversation key. Otherwise returns
/// the inbound `x-stargate-conversation-key` value (`ck1:<hex>`, opaque to Dynamo), which the
/// caller inserts as `x-dynamo-session-id` after [`engine_request_headers`] removed the internal
/// header.
pub fn engine_session_id(inbound: &HeaderMap) -> Option<HeaderValue> {
    if inbound.contains_key(HEADER_DYNAMO_SESSION_ID) {
        return None;
    }
    inbound
        .get(HEADER_STARGATE_CONVERSATION_KEY)
        .filter(|value| !value.is_empty())
        .cloned()
}

/// Which required header failed and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequiredHeaderErrorKind {
    /// Absent, empty, or not visible ASCII.
    Missing,
    /// Present but not a valid value (for example a non-numeric token count).
    Invalid,
}

/// A required or typed tunnel header is missing or malformed (Pylon `MissingRequiredHeaderError`).
/// Its message matches Pylon's (`missing required <name> header`, `invalid <name> header`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequiredHeaderError {
    /// The header's canonical name.
    pub header_name: &'static str,
    /// What was wrong with it.
    pub kind: RequiredHeaderErrorKind,
}

impl std::fmt::Display for RequiredHeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            RequiredHeaderErrorKind::Missing => {
                write!(f, "missing required {} header", self.header_name)
            }
            RequiredHeaderErrorKind::Invalid => write!(f, "invalid {} header", self.header_name),
        }
    }
}

impl std::error::Error for RequiredHeaderError {}

/// The validated routing headers of a tunnel request, borrowed from the header map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequiredHeaders<'a> {
    /// `x-request-id`, trimmed, non-empty.
    pub request_id: &'a str,
    /// `x-model`, trimmed, non-empty.
    pub model: &'a str,
    /// `x-input-tokens`.
    pub input_tokens: u64,
    /// `x-routing-key`, trimmed; `None` if absent, empty or not ASCII.
    pub routing_key: Option<&'a str>,
    /// `x-priority`; `None` if absent. A malformed value is an error, not `None`.
    pub priority: Option<u32>,
}

// D-PXY-12 (SRD ING-11, PXY-06): required-header check with Pylon's exact semantics.
/// Validate the required tunnel headers (Pylon `validate_required_tunnel_headers`).
///
/// String headers are trimmed; an empty or non-ASCII value counts as missing. Numeric headers
/// (`x-input-tokens`, `x-priority`) are trimmed and parsed as decimal; an empty, non-ASCII or
/// unparsable value is [`RequiredHeaderErrorKind::Invalid`]. Checks run in Pylon's order:
/// request ID, model, input tokens, priority.
pub fn validate_required_headers(
    headers: &HeaderMap,
) -> Result<RequiredHeaders<'_>, RequiredHeaderError> {
    let missing = |header_name| RequiredHeaderError {
        header_name,
        kind: RequiredHeaderErrorKind::Missing,
    };
    let request_id =
        trimmed_header(headers, HEADER_REQUEST_ID).ok_or(missing(HEADER_REQUEST_ID))?;
    let routing_key = trimmed_header(headers, HEADER_ROUTING_KEY);
    let model = trimmed_header(headers, HEADER_MODEL).ok_or(missing(HEADER_MODEL))?;
    let input_tokens =
        parse_numeric_header(headers, HEADER_INPUT_TOKENS)?.ok_or(missing(HEADER_INPUT_TOKENS))?;
    let priority = parse_numeric_header(headers, HEADER_PRIORITY)?;
    Ok(RequiredHeaders {
        request_id,
        model,
        input_tokens,
        routing_key,
        priority,
    })
}

/// Parse `x-stargate-deadline-ms` (absolute Unix milliseconds, D-SG-03).
///
/// `Ok(None)` when absent; an error with [`RequiredHeaderErrorKind::Invalid`] when malformed.
pub fn parse_deadline_ms(headers: &HeaderMap) -> Result<Option<u64>, RequiredHeaderError> {
    parse_numeric_header(headers, HEADER_STARGATE_DEADLINE_MS)
}

fn trimmed_header<'a>(headers: &'a HeaderMap, name: &'static str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn parse_numeric_header<T: std::str::FromStr>(
    headers: &HeaderMap,
    name: &'static str,
) -> Result<Option<T>, RequiredHeaderError> {
    let invalid = RequiredHeaderError {
        header_name: name,
        kind: RequiredHeaderErrorKind::Invalid,
    };
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let value = value.to_str().map_err(|_| invalid)?.trim();
    if value.is_empty() {
        return Err(invalid);
    }
    value.parse().map(Some).map_err(|_| invalid)
}

/// Served-by values for a response (D-API-09). `None` leaves a header untouched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServedBy<'a> {
    /// Echoed as `x-request-id`.
    pub request_id: Option<&'a str>,
    /// Written as `x-l2-region`.
    pub region: Option<&'a str>,
    /// Written as `x-l2-pool`; opaque, never a cluster or host name (SRD ING-13).
    pub pool: Option<&'a str>,
}

// D-PXY-12 (SRD PXY-05, ING-13): the served-by response headers.
/// Insert the served-by headers, replacing existing values. Values that are not valid header
/// values are skipped (they are IDs we generate, so this only guards against misconfiguration).
pub fn insert_served_by_headers(response_headers: &mut HeaderMap, served_by: &ServedBy<'_>) {
    for (name, value) in [
        (HEADER_REQUEST_ID, served_by.request_id),
        (HEADER_L2_REGION, served_by.region),
        (HEADER_L2_POOL, served_by.pool),
    ] {
        if let Some(value) = value.and_then(|value| HeaderValue::from_str(value).ok()) {
            response_headers.insert(HeaderName::from_static(name), value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(raw: &str) -> HeaderName {
        HeaderName::from_bytes(raw.as_bytes()).unwrap()
    }

    fn tunnel_headers(request_id: &str, input_tokens: u64) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(HEADER_REQUEST_ID, request_id.parse().unwrap());
        headers.insert(HEADER_ROUTING_KEY, "rk-1".parse().unwrap());
        headers.insert(HEADER_MODEL, "model-a".parse().unwrap());
        headers.insert(
            HEADER_INPUT_TOKENS,
            input_tokens.to_string().parse().unwrap(),
        );
        headers
    }

    // D-PXY-12 (SRD ING-11): mirrors tunnel_contract.rs required header names.
    #[test]
    fn required_tunnel_headers_are_canonical_lowercase_http_names() {
        assert_eq!(
            REQUIRED_REQUEST_HEADERS,
            ["x-request-id", "x-model", "x-input-tokens"]
        );
        assert_eq!(HEADER_ROUTING_KEY, "x-routing-key");
        assert_eq!(HEADER_PRIORITY, "x-priority");
        assert_eq!(
            HEADER_STARGATE_CONVERSATION_KEY,
            "x-stargate-conversation-key"
        );
        assert_eq!(HEADER_STARGATE_DEADLINE_MS, "x-stargate-deadline-ms");
    }

    // D-PXY-12 (SRD PXY-05): same predicate as is_internal_control_header, case-insensitive.
    #[test]
    fn internal_header_predicate_matches_prefix_case_insensitively() {
        for raw in [
            "x-stargate-retryable",
            "X-Stargate-Conversation-Key",
            "X-STARGATE-DEADLINE-MS",
            "x-stargate-",
        ] {
            assert!(is_internal_header(&name(raw)), "{raw}");
        }
        for raw in ["x-stargate", "x-request-id", "stargate-x", "x-l2-pool"] {
            assert!(!is_internal_header(&name(raw)), "{raw}");
        }
        assert!(is_caller_visible_internal_header(&name(
            "X-Stargate-Error-Code"
        )));
        assert!(!is_caller_visible_internal_header(&name(
            "x-stargate-retryable"
        )));
    }

    // D-API-02 (SRD ING-11): internal headers are dropped on entry unless listed.
    #[test]
    fn entry_filter_keeps_only_listed_internal_headers() {
        for raw in [
            "x-stargate-last-pool-id",
            "x-stargate-last-cluster-id",
            "x-stargate-max-wait-ms",
            "x-request-id",
            "authorization",
        ] {
            assert!(accept_on_entry(&name(raw)), "{raw}");
        }
        for raw in [
            "x-stargate-conversation-key",
            "x-stargate-retryable",
            "x-stargate-deadline-ms",
            "x-stargate-error-code",
        ] {
            assert!(!accept_on_entry(&name(raw)), "{raw}");
        }
    }

    // Mirrors Pylon tests.rs pylon_request_header_filter_strips_tunnel_headers_case_insensitively.
    // D-PXY-12 (SRD PXY-06): request filter parity with Pylon.
    #[test]
    fn request_header_filter_strips_tunnel_headers_case_insensitively() {
        for raw in [
            "Connection",
            "Proxy-Connection",
            "Keep-Alive",
            "Transfer-Encoding",
            "TE",
            "Trailer",
            "Upgrade",
            "Host",
            "X-Method",
            "X-Path",
            "X-Stargate-Expected-Queue-Ms",
            "X-Dynamo-Request-Priority",
            "X-Dynamo-Request-Strict-Priority",
            "x-stargate-upstream-retryable",
            "x-stargate-retryable",
            "x-stargate-retry-reason",
            "x-stargate-retry-after-ms",
            "x-stargate-conversation-key",
        ] {
            assert!(!should_forward_request_header(&name(raw)), "{raw}");
        }
        for raw in [
            "X-Request-Id",
            "TypeSafe-Danger-Zone-Images",
            "X-Vendor-Test",
            "x-dynamo-session-id",
            "authorization",
        ] {
            assert!(
                should_forward_request_header(&name(raw)),
                "{raw} must reach the backend"
            );
        }
    }

    // Mirrors Pylon tests.rs pylon_response_header_filter_strips_internal_headers_case_insensitively.
    #[test]
    fn response_header_filter_strips_internal_headers_case_insensitively() {
        for raw in ["Connection", "X-Stargate-Retryable", "Content-Length"] {
            assert!(!should_forward_response_header(&name(raw)), "{raw}");
        }
        assert!(should_forward_response_header(&name("X-Kv-Cache-Hit")));
    }

    // Mirrors nvcf common.rs connection_header_names_include_all_lines_and_normalize_case.
    #[test]
    fn connection_header_names_include_all_lines_and_normalize_case() {
        let mut headers = HeaderMap::new();
        for value in ["", " X-Hop-One, keep-alive", "x-HOP-two\t, , bad name"] {
            headers.append(CONNECTION, HeaderValue::from_static(value));
        }
        assert_eq!(
            connection_header_names(&headers),
            ["x-hop-one", "keep-alive", "x-hop-two"]
                .into_iter()
                .map(HeaderName::from_static)
                .collect()
        );
    }

    // Mirrors Pylon core.rs decision_routes_strip_caller_credentials_before_the_backend.
    // D-PXY-07 (SRD PXY-06, SEC-L2-07): route rules match Pylon.
    #[test]
    fn engine_headers_apply_route_rules_like_pylon() {
        let mut inbound = HeaderMap::new();
        for credential in &CALLER_CREDENTIAL_HEADERS {
            inbound.insert(
                credential.clone(),
                HeaderValue::from_static("caller-secret"),
            );
        }
        inbound.insert(
            "typesafe-danger-zone-images",
            HeaderValue::from_static("true"),
        );
        inbound.insert("x-vendor-test", HeaderValue::from_static("v"));
        inbound.insert("x-request-id", HeaderValue::from_static("req-1"));
        inbound.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        inbound.insert(
            "x-stargate-conversation-key",
            HeaderValue::from_static("ck1:0"),
        );
        inbound.insert(CONNECTION, HeaderValue::from_static("x-vendor-hop"));
        inbound.insert("x-vendor-hop", HeaderValue::from_static("1"));
        inbound.append("x-multi", HeaderValue::from_static("a"));
        inbound.append("x-multi", HeaderValue::from_static("b"));

        for path in [
            "/v1/decisions",
            "/v1/systemone",
            "/v1/decisions?mock_error=429",
            "/v1/chat/completions",
        ] {
            let out = engine_request_headers(path, &inbound);
            let decision_route = !path.starts_with("/v1/chat/");
            for credential in &CALLER_CREDENTIAL_HEADERS {
                assert_eq!(
                    out.contains_key(credential),
                    !decision_route,
                    "{path}: {credential}"
                );
            }
            assert_eq!(out["typesafe-danger-zone-images"], "true", "{path}");
            assert_eq!(out["x-vendor-test"], "v", "{path}");
            assert!(!out.contains_key("x-stargate-conversation-key"));
            assert!(!out.contains_key(CONNECTION));
            assert!(!out.contains_key("x-vendor-hop"));
            let multi: Vec<_> = out.get_all("x-multi").iter().collect();
            assert_eq!(multi, ["a", "b"]);
        }

        let messages = engine_request_headers("/v1/messages?beta=true", &inbound);
        let mut names: Vec<_> = messages.keys().map(HeaderName::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["anthropic-version", "x-request-id"]);
    }

    // Mirrors Pylon tests.rs pylon_dynamo_request_priority_inverts_within_bounded_ceiling.
    // D-PXY-12 (SRD PXY-05): ceiling - min(rank, ceiling), default ceiling 3600.
    #[test]
    fn dynamo_request_priority_inverts_within_bounded_ceiling() {
        let ceiling = DEFAULT_PRIORITY_CEILING;
        assert_eq!(ceiling, 3600);
        assert_eq!(dynamo_request_priority(Some(0), ceiling), ceiling as i32);
        assert_eq!(
            dynamo_request_priority(Some(7), ceiling),
            (ceiling - 7) as i32
        );
        assert_eq!(dynamo_request_priority(None, ceiling), 0);
        assert_eq!(dynamo_request_priority(Some(ceiling), ceiling), 0);
        assert_eq!(dynamo_request_priority(Some(u32::MAX), ceiling), 0);
        assert_eq!(dynamo_request_priority(Some(0), u32::MAX), i32::MAX);
        assert_eq!(dynamo_request_priority(None, u32::MAX), 0);
        assert_eq!(dynamo_request_priority(Some(0), 0), 0);
        assert_eq!(dynamo_request_priority(None, 0), 0);
    }

    // Mirrors Pylon tests.rs pylon_dynamo_priority_headers_are_always_emitted, plus the
    // quic_tunnel_derives_dynamo_priority_from_x_priority spoofing case.
    #[test]
    fn dynamo_priority_headers_are_always_emitted_and_replace_spoofed_values() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HEADER_DYNAMO_REQUEST_PRIORITY,
            HeaderValue::from_static("42"),
        );
        headers.insert(
            HEADER_DYNAMO_REQUEST_STRICT_PRIORITY,
            HeaderValue::from_static("1"),
        );
        let emitted =
            apply_dynamo_priority_headers(Some(7), DEFAULT_PRIORITY_CEILING, &mut headers);
        assert_eq!(emitted, (DEFAULT_PRIORITY_CEILING - 7) as i32);
        assert_eq!(headers[HEADER_DYNAMO_REQUEST_PRIORITY], "3593");
        assert_eq!(headers[HEADER_DYNAMO_REQUEST_STRICT_PRIORITY], "0");

        let mut headers = HeaderMap::new();
        assert_eq!(
            apply_dynamo_priority_headers(None, DEFAULT_PRIORITY_CEILING, &mut headers),
            0
        );
        assert_eq!(headers[HEADER_DYNAMO_REQUEST_PRIORITY], "0");
        assert_eq!(headers[HEADER_DYNAMO_REQUEST_STRICT_PRIORITY], "0");
    }

    // Mirrors Pylon request_observer.rs validate_required_tunnel_headers_* tests.
    #[test]
    fn validate_required_headers_accepts_required_values() {
        let mut headers = tunnel_headers("req-1", 42);
        headers.insert(HEADER_PRIORITY, " 7 ".parse().unwrap());
        let required = validate_required_headers(&headers).unwrap();
        assert_eq!(
            required,
            RequiredHeaders {
                request_id: "req-1",
                model: "model-a",
                input_tokens: 42,
                routing_key: Some("rk-1"),
                priority: Some(7),
            }
        );
        assert_eq!(
            validate_required_headers(&tunnel_headers("req-1", 42))
                .unwrap()
                .priority,
            None
        );
    }

    #[test]
    fn validate_required_headers_rejects_malformed_numbers() {
        let mut headers = tunnel_headers("req-1", 42);
        headers.insert(HEADER_PRIORITY, "not-a-priority".parse().unwrap());
        let error = validate_required_headers(&headers).unwrap_err();
        assert_eq!(error.header_name, HEADER_PRIORITY);
        assert_eq!(error.kind, RequiredHeaderErrorKind::Invalid);
        assert_eq!(error.to_string(), "invalid x-priority header");

        for value in [
            HeaderValue::from_static("not-a-token-count"),
            HeaderValue::from_static(""),
            HeaderValue::from_static(" "),
            HeaderValue::from_bytes(&[0xff]).unwrap(),
        ] {
            let mut headers = tunnel_headers("req-1", 42);
            headers.insert(HEADER_INPUT_TOKENS, value);
            let error = validate_required_headers(&headers).unwrap_err();
            assert_eq!(error.header_name, HEADER_INPUT_TOKENS);
            assert_eq!(error.kind, RequiredHeaderErrorKind::Invalid);
        }
    }

    #[test]
    fn validate_required_headers_rejects_missing_required_values() {
        for missing in REQUIRED_REQUEST_HEADERS {
            let mut headers = tunnel_headers("req-1", 42);
            headers.remove(missing);
            let error = validate_required_headers(&headers).unwrap_err();
            assert_eq!(error.header_name, missing);
            assert_eq!(error.kind, RequiredHeaderErrorKind::Missing);
            assert_eq!(
                error.to_string(),
                format!("missing required {missing} header")
            );
        }
        let mut headers = tunnel_headers("req-1", 42);
        headers.insert(HEADER_MODEL, "  ".parse().unwrap());
        assert_eq!(
            validate_required_headers(&headers).unwrap_err().kind,
            RequiredHeaderErrorKind::Missing
        );
    }

    #[test]
    fn deadline_header_parses_absolute_unix_ms() {
        let mut headers = HeaderMap::new();
        assert_eq!(parse_deadline_ms(&headers), Ok(None));
        headers.insert(
            HEADER_STARGATE_DEADLINE_MS,
            "1767225600000".parse().unwrap(),
        );
        assert_eq!(parse_deadline_ms(&headers), Ok(Some(1_767_225_600_000)));
        headers.insert(HEADER_STARGATE_DEADLINE_MS, "-1".parse().unwrap());
        assert!(parse_deadline_ms(&headers).is_err());
    }

    // D-PXY-08 (SRD PXY-14): caller session key wins, else the conversation key.
    #[test]
    fn engine_session_id_prefers_caller_session_key() {
        let mut inbound = HeaderMap::new();
        assert_eq!(engine_session_id(&inbound), None);
        inbound.insert(
            HEADER_STARGATE_CONVERSATION_KEY,
            HeaderValue::from_static("ck1:00112233aabbccdd"),
        );
        assert_eq!(engine_session_id(&inbound).unwrap(), "ck1:00112233aabbccdd");
        inbound.insert(
            HEADER_DYNAMO_SESSION_ID,
            HeaderValue::from_static("session-1"),
        );
        assert_eq!(engine_session_id(&inbound), None);
    }

    // D-PXY-12 (SRD PXY-05, ING-13): served-by headers replace, and None leaves untouched.
    #[test]
    fn served_by_headers_insert_known_values() {
        let mut headers = HeaderMap::new();
        headers.insert(HEADER_L2_REGION, HeaderValue::from_static("stale"));
        insert_served_by_headers(
            &mut headers,
            &ServedBy {
                request_id: Some("req-1"),
                region: None,
                pool: Some("pool-7f3a"),
            },
        );
        assert_eq!(headers[HEADER_REQUEST_ID], "req-1");
        assert_eq!(headers[HEADER_L2_REGION], "stale");
        assert_eq!(headers[HEADER_L2_POOL], "pool-7f3a");
        insert_served_by_headers(
            &mut headers,
            &ServedBy {
                region: Some("us-east"),
                pool: Some("bad\nvalue"),
                ..ServedBy::default()
            },
        );
        assert_eq!(headers[HEADER_L2_REGION], "us-east");
        assert_eq!(headers[HEADER_L2_POOL], "pool-7f3a");
    }
}
