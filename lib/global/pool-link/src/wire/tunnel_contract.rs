// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Header names, retry reasons and paths of the released tunnel contract (SDD 3.8, D-API-04;
//! SRD PXY-01, SVC-04).
//!
//! Moved unchanged from nvcf `stargate-protocol/src/tunnel_contract.rs`. The string values are
//! wire contract: `released_contract_fixtures` checks that every released value stays defined.
//! The header policy built on them (D-PXY-12) and the refusal catalog (D-API-10) live in the
//! `headers` and `refusal` modules.

pub const HEADER_REQUEST_ID: &str = "x-request-id";
pub const HEADER_MODEL: &str = "x-model";
pub const HEADER_ROUTING_KEY: &str = "x-routing-key";
pub const HEADER_INPUT_TOKENS: &str = "x-input-tokens";
pub const HEADER_PRIORITY: &str = "x-priority";

pub const HEADER_STARGATE_EXPECTED_QUEUE_MS: &str = "x-stargate-expected-queue-ms";
pub const HEADER_STARGATE_UPSTREAM_RETRYABLE: &str = "x-stargate-upstream-retryable";
pub const HEADER_STARGATE_RETRYABLE: &str = "x-stargate-retryable";
pub const HEADER_STARGATE_RETRY_REASON: &str = "x-stargate-retry-reason";
pub const HEADER_STARGATE_RETRY_AFTER_MS: &str = "x-stargate-retry-after-ms";
/// Gateway hint naming the cluster that served the session's last request.
pub const HEADER_STARGATE_LAST_CLUSTER_ID: &str = "x-stargate-last-cluster-id";

/// Set on every error response that Stargate or Pylon generates, so callers
/// can tell it from a model server error. Pylon strips it from backend
/// responses; Stargate restores Pylon's value after its own header filter.
pub const HEADER_STARGATE_ERROR_CODE: &str = "x-stargate-error-code";

pub const RETRY_REASON_LOCAL_CONNECT_FAILURE: &str = "local_connect_failure";
pub const RETRY_REASON_MODEL_GENERATION_UNAVAILABLE: &str = "model_generation_unavailable";
pub const RETRY_REASON_QUEUE_ESTIMATE_MISMATCH: &str = "queue_estimate_mismatch";
pub const RETRY_REASON_UPSTREAM_ADMISSION_REJECTED: &str = "upstream_admission_rejected";
pub const RETRY_REASON_CHAT_USAGE_REWRITE_SATURATED: &str = "chat_usage_rewrite_saturated";
// Model server errors that Pylon marks retryable from the response head,
// before any output.
pub const RETRY_REASON_UPSTREAM_OVERLOADED: &str = "upstream_overloaded";
pub const RETRY_REASON_UPSTREAM_UNAVAILABLE: &str = "upstream_unavailable";
pub const RETRY_REASON_UPSTREAM_MODEL_UNREGISTERED: &str = "upstream_model_unregistered";

pub const HEADER_INFERENCE_SERVER_ID: &str = "x-inference-server-id";
pub const HEADER_REVERSE_AUTH_TOKEN: &str = "x-stargate-auth-token";

pub const WEBTRANSPORT_TUNNEL_PATH: &str = "/_stargate/webtransport";

pub const REQUIRED_REQUEST_HEADERS: [&str; 3] =
    [HEADER_REQUEST_ID, HEADER_MODEL, HEADER_INPUT_TOKENS];

/// Stargate control metadata is consumed at a proxy boundary, never forwarded
/// unchanged to an inference application or customer.
pub fn is_internal_control_header(name: &http::header::HeaderName) -> bool {
    name.as_str().starts_with("x-stargate-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_tunnel_headers_are_canonical_lowercase_http_names() {
        assert_eq!(
            REQUIRED_REQUEST_HEADERS,
            ["x-request-id", "x-model", "x-input-tokens"]
        );
        assert_eq!(HEADER_ROUTING_KEY, "x-routing-key");
        assert_eq!(HEADER_PRIORITY, "x-priority");
    }

    #[test]
    fn retry_and_reverse_tunnel_contract_names_are_owned_here() {
        assert_eq!(
            HEADER_STARGATE_EXPECTED_QUEUE_MS,
            "x-stargate-expected-queue-ms"
        );
        assert_eq!(
            HEADER_STARGATE_UPSTREAM_RETRYABLE,
            "x-stargate-upstream-retryable"
        );
        assert_eq!(HEADER_STARGATE_RETRYABLE, "x-stargate-retryable");
        assert_eq!(HEADER_STARGATE_RETRY_REASON, "x-stargate-retry-reason");
        assert_eq!(HEADER_STARGATE_RETRY_AFTER_MS, "x-stargate-retry-after-ms");
        assert_eq!(
            HEADER_STARGATE_LAST_CLUSTER_ID,
            "x-stargate-last-cluster-id"
        );
        assert_eq!(HEADER_INFERENCE_SERVER_ID, "x-inference-server-id");
        assert_eq!(HEADER_REVERSE_AUTH_TOKEN, "x-stargate-auth-token");
        assert_eq!(WEBTRANSPORT_TUNNEL_PATH, "/_stargate/webtransport");
    }
}
