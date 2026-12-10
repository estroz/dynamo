// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Who may read a proxy's feed: the relay's token check (SDD 3.5, D-PXY-15; SDD 4.7, D-SEC-05;
//! SRD PXY-07, PSA-10).
//!
//! The relay presents its projected service-account token (audience
//! [`crate::feed::FEED_TOKEN_AUDIENCE`]) in its first frame. The proxy asks a
//! [`FeedTokenValidator`] who the token belongs to and accepts the connection only when the answer
//! is the configured relay service account ([`crate::feed::FeedServerConfig::relay_account`], set
//! by the operator from the pool's relay Deployment).
//!
//! pool-link depends on no Kubernetes client (D-DEP-01, decided 2026-12-09), so the TokenReview
//! call itself is the binary's: [`token_review`] builds the request body and reads the response,
//! the binary POSTs it to `/apis/authentication.k8s.io/v1/tokenreviews` with its own client and
//! implements [`FeedTokenValidator`] around the two. [`StaticTokenValidator`] maps fixed tokens to
//! identities, for tests and local development.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;

use crate::feed::FEED_TOKEN_AUDIENCE;

/// The prefix of a service account's username in Kubernetes authentication.
const SERVICE_ACCOUNT_PREFIX: &str = "system:serviceaccount:";

// D-SEC-05 (SRD PSA-08, PSA-10): an identity is a namespace and a service account.
/// A Kubernetes service account: the identity a feed token authenticates.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ServiceAccountName {
    /// The namespace.
    pub namespace: String,
    /// The service account's name.
    pub name: String,
}

impl ServiceAccountName {
    /// The service account `name` in `namespace`.
    pub fn new(namespace: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            name: name.into(),
        }
    }

    /// Its username in Kubernetes authentication: `system:serviceaccount:<namespace>:<name>`.
    pub fn username(&self) -> String {
        format!("{SERVICE_ACCOUNT_PREFIX}{}:{}", self.namespace, self.name)
    }

    /// The service account a username names, or `None` when it is not a service account's
    /// (`system:serviceaccount:<namespace>:<name>`, both parts non-empty, no further colon).
    pub fn from_username(username: &str) -> Option<Self> {
        let rest = username.strip_prefix(SERVICE_ACCOUNT_PREFIX)?;
        let (namespace, name) = rest.split_once(':')?;
        (!namespace.is_empty() && !name.is_empty() && !name.contains(':'))
            .then(|| Self::new(namespace, name))
    }
}

impl fmt::Display for ServiceAccountName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.name)
    }
}

impl FromStr for ServiceAccountName {
    type Err = String;

    /// Parses `<namespace>/<name>` (the operator's environment value) or a full
    /// `system:serviceaccount:<namespace>:<name>` username.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        if let Some(account) = Self::from_username(value) {
            return Ok(account);
        }
        match value.split_once('/') {
            Some((namespace, name))
                if !namespace.is_empty() && !name.is_empty() && !name.contains('/') =>
            {
                Ok(Self::new(namespace, name))
            }
            _ => Err(format!(
                "{value:?} is not a service account: expected <namespace>/<name> or \
                 system:serviceaccount:<namespace>:<name>"
            )),
        }
    }
}

/// Why a token was not accepted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FeedAuthError {
    /// The token is not valid for the feed: unauthenticated, wrong audience, not a service
    /// account. The relay must present another token.
    #[error("feed token not accepted: {0}")]
    Rejected(String),
    /// The validator could not decide (the TokenReview API unreachable, for example). The relay
    /// retries with backoff.
    #[error("feed token could not be checked: {0}")]
    Unavailable(String),
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the proxy learns who the relay is from its token.
/// Checks a relay's feed token and returns the service account it authenticates.
///
/// The production implementation calls the Kubernetes TokenReview API with audience
/// [`FEED_TOKEN_AUDIENCE`] ([`token_review`]); the binary supplies it. The server compares the
/// result with its configured relay account; the validator need not. Implementations must never
/// log the token (D-SEC-10).
pub trait FeedTokenValidator: Send + Sync + 'static {
    /// The service account `token` authenticates for audience [`FEED_TOKEN_AUDIENCE`].
    fn validate<'a>(
        &'a self,
        token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ServiceAccountName, FeedAuthError>> + Send + 'a>>;
}

/// A validator with fixed tokens, for tests and local development: each token authenticates the
/// service account it is mapped to; any other is rejected. Its `Debug` output names the accounts,
/// never the tokens.
#[derive(Clone, Default)]
pub struct StaticTokenValidator {
    tokens: BTreeMap<String, ServiceAccountName>,
}

impl fmt::Debug for StaticTokenValidator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticTokenValidator")
            .field("accounts", &self.tokens.values().collect::<Vec<_>>())
            .finish()
    }
}

impl StaticTokenValidator {
    /// A validator that knows no token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `token`, which authenticates `account`.
    pub fn with_token(mut self, token: impl Into<String>, account: ServiceAccountName) -> Self {
        self.tokens.insert(token.into(), account);
        self
    }
}

impl FeedTokenValidator for StaticTokenValidator {
    fn validate<'a>(
        &'a self,
        token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ServiceAccountName, FeedAuthError>> + Send + 'a>> {
        let result = self
            .tokens
            .get(token)
            .cloned()
            .ok_or_else(|| FeedAuthError::Rejected("unknown token".to_owned()));
        Box::pin(std::future::ready(result))
    }
}

/// The Kubernetes TokenReview exchange the proxy binaries make for [`FeedTokenValidator`]
/// (`authentication.k8s.io/v1`), without a Kubernetes client: [`token_review::request`] is the
/// body to POST to [`token_review::PATH`], [`token_review::identity`] reads the response.
///
/// The proxy's service account needs RBAC `create` on `tokenreviews` (the
/// `system:auth-delegator` ClusterRole grants it).
pub mod token_review {
    use serde_json::{Value, json};

    use super::{FEED_TOKEN_AUDIENCE, FeedAuthError, ServiceAccountName};

    /// Where the TokenReview is POSTed on the Kubernetes API server.
    pub const PATH: &str = "/apis/authentication.k8s.io/v1/tokenreviews";

    // D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the review asks for the feed's audience only.
    /// The TokenReview to create for `token`, with audience [`FEED_TOKEN_AUDIENCE`]. Contains the
    /// token: never log it.
    pub fn request(token: &str) -> Value {
        json!({
            "apiVersion": "authentication.k8s.io/v1",
            "kind": "TokenReview",
            "spec": {
                "token": token,
                "audiences": [FEED_TOKEN_AUDIENCE],
            },
        })
    }

    // D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): authenticated, for the feed's audience, a
    // service account.
    /// The service account a TokenReview response authenticates: `status.authenticated` is
    /// true, `status.audiences` includes [`FEED_TOKEN_AUDIENCE`] (the API server echoes the
    /// audiences the token is valid for; an empty or missing list is refused), and
    /// `status.user.username` is a service account's. Anything else is
    /// [`FeedAuthError::Rejected`], with `status.error` when the API server gave one.
    pub fn identity(response: &Value) -> Result<ServiceAccountName, FeedAuthError> {
        let status = response
            .get("status")
            .ok_or_else(|| FeedAuthError::Rejected("TokenReview without a status".to_owned()))?;
        if status.get("authenticated").and_then(Value::as_bool) != Some(true) {
            let reason = status
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("not authenticated");
            return Err(FeedAuthError::Rejected(reason.to_owned()));
        }
        let audiences = status
            .get("audiences")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        if !audiences
            .iter()
            .any(|audience| audience.as_str() == Some(FEED_TOKEN_AUDIENCE))
        {
            return Err(FeedAuthError::Rejected(format!(
                "the token is not for audience {FEED_TOKEN_AUDIENCE}"
            )));
        }
        let username = status
            .pointer("/user/username")
            .and_then(Value::as_str)
            .ok_or_else(|| FeedAuthError::Rejected("TokenReview without a username".to_owned()))?;
        ServiceAccountName::from_username(username).ok_or_else(|| {
            FeedAuthError::Rejected(format!("{username:?} is not a service account"))
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    // D-SEC-05 (SRD PSA-08): service account names, as the operator writes them and as
    // Kubernetes authenticates them.
    #[test]
    fn service_account_names_parse_both_forms() {
        let account = ServiceAccountName::new("team-a", "pool-a-relay");
        assert_eq!(
            account.username(),
            "system:serviceaccount:team-a:pool-a-relay"
        );
        assert_eq!(account.to_string(), "team-a/pool-a-relay");
        for text in [
            "team-a/pool-a-relay",
            " team-a/pool-a-relay ",
            "system:serviceaccount:team-a:pool-a-relay",
        ] {
            assert_eq!(
                text.parse::<ServiceAccountName>().unwrap(),
                account,
                "{text}"
            );
        }
        for bad in [
            "",
            "team-a",
            "/pool",
            "team-a/",
            "a/b/c",
            "system:serviceaccount:team-a",
            "system:serviceaccount::x",
            "system:serviceaccount:a:b:c",
            "system:node:worker-1",
        ] {
            assert!(bad.parse::<ServiceAccountName>().is_err(), "{bad:?}");
        }
    }

    // D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the TokenReview exchange: the request names
    // the feed's audience; only an authenticated service account for that audience passes.
    #[test]
    fn token_review_accepts_only_an_authenticated_service_account_for_the_feed() {
        let request = token_review::request("relay-token");
        assert_eq!(request["kind"], "TokenReview");
        assert_eq!(request["spec"]["audiences"], json!([FEED_TOKEN_AUDIENCE]));
        assert_eq!(request["spec"]["token"], "relay-token");

        let review = |status: serde_json::Value| json!({ "status": status });
        assert_eq!(
            token_review::identity(&review(json!({
                "authenticated": true,
                "audiences": ["l2-feed"],
                "user": {"username": "system:serviceaccount:team-a:pool-a-relay"},
            }))),
            Ok(ServiceAccountName::new("team-a", "pool-a-relay"))
        );
        for (status, expected) in [
            (
                json!({"authenticated": false, "error": "token expired"}),
                "token expired",
            ),
            (json!({}), "not authenticated"),
            (
                json!({
                    "authenticated": true,
                    "audiences": ["stargate"],
                    "user": {"username": "system:serviceaccount:team-a:pool-a-relay"},
                }),
                "audience",
            ),
            (
                json!({
                    "authenticated": true,
                    "user": {"username": "system:serviceaccount:team-a:pool-a-relay"},
                }),
                "audience",
            ),
            (
                json!({
                    "authenticated": true,
                    "audiences": ["l2-feed"],
                    "user": {"username": "alice"},
                }),
                "not a service account",
            ),
            (
                json!({"authenticated": true, "audiences": ["l2-feed"]}),
                "without a username",
            ),
        ] {
            match token_review::identity(&review(status.clone())) {
                Err(FeedAuthError::Rejected(reason)) => {
                    assert!(reason.contains(expected), "{status}: {reason}")
                }
                other => panic!("{status}: expected a rejection, got {other:?}"),
            }
        }
        assert!(matches!(
            token_review::identity(&json!({"kind": "TokenReview"})),
            Err(FeedAuthError::Rejected(_))
        ));
    }

    // D-SEC-10 (SRD SEC-L2-06): the test validator never shows its tokens.
    #[tokio::test]
    async fn the_static_validator_maps_tokens_and_hides_them() {
        let relay = ServiceAccountName::new("team-a", "relay");
        let validator = StaticTokenValidator::new().with_token("secret-token", relay.clone());
        assert_eq!(validator.validate("secret-token").await, Ok(relay));
        assert!(matches!(
            validator.validate("other").await,
            Err(FeedAuthError::Rejected(_))
        ));
        assert!(!format!("{validator:?}").contains("secret-token"));
    }
}
