// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Who may read the frontend's accounting feed: the Kubernetes TokenReview check of the pool
//! relay's token (SDD 3.5, D-PXY-15; SDD 4.7, D-SEC-05, D-SEC-10; SRD PXY-07, PSA-10, SEC-L2-06).
//!
//! The pool relay dials the frontend's feed port (`super::start`) and presents its projected
//! service-account token (audience `l2-feed`) in its first frame. pool-link's feed server asks a
//! `feed::FeedTokenValidator` who the token belongs to and accepts the connection only when the
//! answer is the configured relay account (`--l2-feed-relay-account`). pool-link has no
//! Kubernetes client (D-DEP-01), so the validator is the frontend's: [`TokenReviewValidator`]
//! POSTs pool-link's TokenReview body (`feed::token_review::request`) to the API server with a
//! `kube` client built from the pod's in-cluster configuration (the frontend's own service
//! account token and CA), and reads the answer with `feed::token_review::identity`.
//!
//! - The frontend's service account needs `create` on `tokenreviews.authentication.k8s.io`
//!   (cluster scope; the `system:auth-delegator` ClusterRole grants it). Without it every relay
//!   connection is refused as "could not be checked" and the relay retries with backoff.
//! - The client is built on the first relay connection, not at start (D-PXY-13: nothing is
//!   opened before it is used); a failure to build it is retried on the next connection.
//! - D-SEC-10: the token is never logged, and neither is a successful answer (a TokenReview
//!   response echoes the token in `spec.token`): a 2xx answer is read as text and parsed here,
//!   never through kube's typed path, which logs a body it fails to parse. An error answer
//!   (4xx, 5xx) is reported by its status code only: kube itself may log an error body that is
//!   not a Kubernetes `Status` at `warn`, but the API server answers a TokenReview error with a
//!   `Status`, which echoes no token.
//!
//! Design note (D-PXY-15): every relay connection costs one TokenReview, and a relay reconnects
//! only when its token expires or the connection breaks, so a pool of `N` frontends with `R`
//! relay replicas makes about `N * R` reviews per token lifetime (one hour by default): no cache
//! is needed.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use dynamo_pool_link::feed::{FeedAuthError, FeedTokenValidator, ServiceAccountName, token_review};
use tokio::sync::OnceCell;

/// Longest one TokenReview may take (5 s); the relay's connection is refused as "could not be
/// checked" past it, and the relay retries.
pub const TOKEN_REVIEW_TIMEOUT: Duration = Duration::from_secs(5);

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the relay's identity, from the API server.
/// A [`FeedTokenValidator`] that asks the Kubernetes API server (TokenReview, audience
/// `l2-feed`) who a relay's token belongs to. Cheap to share; the client is built once, on first
/// use.
pub struct TokenReviewValidator {
    client: OnceCell<kube::Client>,
    timeout: Duration,
}

impl fmt::Debug for TokenReviewValidator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenReviewValidator")
            .field("client", &self.client.initialized())
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl Default for TokenReviewValidator {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenReviewValidator {
    /// A validator that builds its client from the pod's in-cluster configuration (or the
    /// kubeconfig outside a cluster, `kube::Client::try_default`) on first use.
    pub fn new() -> Self {
        Self {
            client: OnceCell::new(),
            timeout: TOKEN_REVIEW_TIMEOUT,
        }
    }

    /// A validator that uses `client` (tests, or a client the binary already has).
    pub fn with_client(client: kube::Client) -> Self {
        Self {
            client: OnceCell::new_with(Some(client)),
            timeout: TOKEN_REVIEW_TIMEOUT,
        }
    }

    /// The same validator with `timeout` as the bound on one review.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    async fn client(&self) -> Result<kube::Client, FeedAuthError> {
        self.client
            .get_or_try_init(|| async {
                kube::Client::try_default().await.map_err(|error| {
                    FeedAuthError::Unavailable(format!(
                        "no Kubernetes client for the TokenReview API: {error}"
                    ))
                })
            })
            .await
            .cloned()
    }

    // D-SEC-10 (SRD SEC-L2-06): neither the token nor the API server's answer is logged.
    async fn review(&self, token: &str) -> Result<ServiceAccountName, FeedAuthError> {
        let client = self.client().await?;
        let body = serde_json::to_vec(&token_review::request(token)).map_err(|error| {
            FeedAuthError::Unavailable(format!("TokenReview request not encoded: {error}"))
        })?;
        let request = axum::http::Request::post(token_review::PATH)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .header(axum::http::header::ACCEPT, "application/json")
            .body(body)
            .map_err(|error| {
                FeedAuthError::Unavailable(format!("TokenReview request not built: {error}"))
            })?;
        let text = match tokio::time::timeout(self.timeout, client.request_text(request)).await {
            Ok(Ok(text)) => text,
            Ok(Err(error)) => {
                // D-SEC-10 (SRD SEC-L2-06): an API error is reported by its code, never its body.
                let reason = match &error {
                    kube::Error::Api(response) => format!(
                        "the TokenReview API answered {} {}",
                        response.code, response.reason
                    ),
                    // A transport error carries no response body.
                    other => format!("the TokenReview API could not be reached: {other}"),
                };
                if matches!(&error, kube::Error::Api(response) if response.code == 401 || response.code == 403)
                {
                    tracing::warn!(
                        %reason,
                        "the L2 feed cannot check relay tokens: the frontend's service account \
                         needs create on tokenreviews (the system:auth-delegator ClusterRole)"
                    );
                }
                return Err(FeedAuthError::Unavailable(reason));
            }
            Err(_) => {
                return Err(FeedAuthError::Unavailable(format!(
                    "the TokenReview API did not answer within {:?}",
                    self.timeout
                )));
            }
        };
        let response: serde_json::Value = serde_json::from_str(&text).map_err(|_| {
            FeedAuthError::Unavailable("the TokenReview answer is not JSON".to_owned())
        })?;
        token_review::identity(&response)
    }
}

impl FeedTokenValidator for TokenReviewValidator {
    fn validate<'a>(
        &'a self,
        token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ServiceAccountName, FeedAuthError>> + Send + 'a>> {
        Box::pin(self.review(token))
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    use super::*;

    /// A stand-in API server that answers every request with `answer` and records the bodies.
    fn fake_api_server(
        answer: serde_json::Value,
        status: u16,
    ) -> (kube::Client, Arc<Mutex<Vec<serde_json::Value>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = seen.clone();
        let service = tower::service_fn(move |request: axum::http::Request<kube::client::Body>| {
            let recorded = recorded.clone();
            let answer = answer.clone();
            async move {
                use http_body_util::BodyExt as _;
                assert_eq!(request.uri().path(), token_review::PATH);
                assert_eq!(request.method(), axum::http::Method::POST);
                let body = request.into_body().collect().await.unwrap().to_bytes();
                recorded
                    .lock()
                    .unwrap()
                    .push(serde_json::from_slice(&body).unwrap());
                let response = axum::http::Response::builder()
                    .status(status)
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(kube::client::Body::from(answer.to_string().into_bytes()))
                    .unwrap();
                Ok::<_, Infallible>(response)
            }
        });
        (kube::Client::new(service, "default"), seen)
    }

    // D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): the review asks for the feed's audience, and an
    // authenticated relay service account is the answer.
    #[tokio::test]
    async fn an_authenticated_service_account_is_the_identity() {
        let (client, seen) = fake_api_server(
            serde_json::json!({
                "kind": "TokenReview",
                "spec": {"token": "relay-token"},
                "status": {
                    "authenticated": true,
                    "audiences": ["l2-feed"],
                    "user": {"username": "system:serviceaccount:team-a:pool-a-l2-relay"},
                },
            }),
            201,
        );
        let validator = TokenReviewValidator::with_client(client);
        assert_eq!(
            validator.validate("relay-token").await,
            Ok(ServiceAccountName::new("team-a", "pool-a-l2-relay"))
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen[0]["spec"]["token"], "relay-token");
        assert_eq!(seen[0]["spec"]["audiences"], serde_json::json!(["l2-feed"]));
    }

    // D-PXY-15 (SRD PXY-07): an unauthenticated token is rejected; an API server that refuses the
    // review (missing RBAC) leaves the token unchecked, which the relay retries.
    #[tokio::test]
    async fn rejections_and_failures_are_told_apart() {
        let (client, _) = fake_api_server(
            serde_json::json!({"status": {"authenticated": false, "error": "token expired"}}),
            201,
        );
        let validator = TokenReviewValidator::with_client(client);
        assert_eq!(
            validator.validate("old-token").await,
            Err(FeedAuthError::Rejected("token expired".to_owned()))
        );

        let (client, _) = fake_api_server(
            serde_json::json!({
                "kind": "Status",
                "apiVersion": "v1",
                "status": "Failure",
                "message": "tokenreviews.authentication.k8s.io is forbidden",
                "reason": "Forbidden",
                "code": 403,
            }),
            403,
        );
        let validator = TokenReviewValidator::with_client(client);
        let result = validator.validate("relay-token").await;
        assert!(
            matches!(&result, Err(FeedAuthError::Unavailable(reason)) if !reason.contains("relay-token")),
            "{result:?}"
        );
    }
}
