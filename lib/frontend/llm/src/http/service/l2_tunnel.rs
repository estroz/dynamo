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
//!   answers with ([`dynamo_error::http::overload_status_code`]), and a 404 evicts only when the
//!   model manager says the request's `x-model` is not registered.
//! - SDD 3.5, D-PXY-06 (SRD PXY-09, MDL-08): a draining frontend answers every new tunnel request
//!   with pool-link's `draining` refusal before the router; the tunnel client does the same for
//!   streams that arrive after its own shutdown started.
//! - SRD BKD-02 (stop work on cancellation): when Stargate stops or resets the stream, the router
//!   future or the response body is dropped, which cancels the request exactly as an HTTP client
//!   disconnect does (`dynamo_http_server::disconnect`).
//!
//! # Compatibility kept
//!
//! - Refusal headers, their values and the response relay filter are pool-link's, so a Dynamo
//!   pool refuses as Pylon does in front of the same graph (BKD-08), and today's Stargate parses
//!   the result unchanged.
//! - The request reaches the router as HTTP/1.1 with the caller's path and query, exactly as a
//!   direct client's would; nothing else in the request is rewritten.
//!
//! # Design notes
//!
//! - Design note (D-API-10, D-PXY-03): a mapped refusal keeps the frontend's own status and error
//!   body and adds the refusal signal headers ([`Refusal::insert_signal_headers`]), the way Pylon
//!   relays a retryable engine response. It carries no `x-stargate-error-code`: the frontend's
//!   body is an engine answer, not an L2-generated error (D-API-03). The draining refusal and the
//!   invalid-path answer are generated here and use pool-link's complete responses.
//! - Design note (D-API-10): `x-stargate-refusal-scope: evict` acts on the whole pool, while the
//!   model-manager signal is this replica's. A replica that has not discovered a model yet (just
//!   started) evicts the model from its pool until the pool's next state update for it or
//!   [`dynamo_pool_link::refusal::EVICTION_TTL`]. With the relay role publishing every heartbeat
//!   that is at most about a second; Stargate should prefer another replica's tunnel instead.
//! - Not here: the required-header check and Pylon's timeouts (D-PXY-10), and cancelling at
//!   `x-stargate-deadline-ms` (D-SG-03). A malformed `x-priority` is read as absent (lowest
//!   priority) instead of Pylon's 400.

use std::sync::Arc;
use std::time::SystemTime;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, Request, StatusCode, Uri, Version};
use bytes::Bytes;
use dynamo_pool_link::client::{
    HandlerError, RequestBody, RequestHead, TunnelHandler, TunnelRequest, TunnelResponse,
    draining_refusal,
};
use dynamo_pool_link::headers::{self, DEFAULT_PRIORITY_CEILING, ServedBy};
use dynamo_pool_link::refusal::{
    self, DynamoOverloadStatus, ErrorCode, ErrorResponse, Refusal, l2_error_response,
};
use http_body_util::BodyExt as _;
use tower::ServiceExt as _;

use super::service_v2::{HttpService, State};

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
}

impl std::fmt::Debug for FrontendTunnelHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrontendTunnelHandler")
            .field("overload_status", &self.overload_status)
            .field("priority_ceiling", &self.priority_ceiling)
            .finish_non_exhaustive()
    }
}

impl FrontendTunnelHandler {
    /// A handler for `service`, mapping the overload status the frontend answers with
    /// (`DYN_HTTP_OVERLOAD_STATUS_CODE`, default 529).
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
        }
    }

    /// The overload status this handler maps to `upstream_overloaded`.
    pub fn overload_status(&self) -> StatusCode {
        self.overload_status.status()
    }

    // D-API-10 (SRD PXY-04, BKD-08), D-PXY-03 (SRD PXY-04, OVL-03): the frontend's 529 / 429 /
    // 503 / unregistered-model 404 become refusals at the tunnel boundary only.
    /// The refusal for a frontend response, if its status is one. `model_registered` is read from
    /// the model manager, and only for a 404: an absent `x-model` gives no positive signal, so
    /// such a 404 passes through.
    fn refusal_for(
        &self,
        status: StatusCode,
        response_headers: &HeaderMap,
        model: Option<&str>,
    ) -> Option<Refusal> {
        if status.is_success() {
            return None;
        }
        let model_registered = status != StatusCode::NOT_FOUND
            || model.is_none_or(|model| self.state.manager().has_registered_model(model));
        refusal::refusal_from_dynamo_frontend(
            status,
            response_headers,
            self.overload_status,
            model_registered,
            SystemTime::now(),
        )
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

        // D-PXY-06 (SRD PXY-09, MDL-08): a draining replica refuses before any work, so Stargate
        // retries elsewhere instead of reading the readiness gate's 503 as "no worker".
        if !self.state.is_ready() {
            drop(body);
            let refusal = draining_refusal().response(request_id.as_deref(), model.as_deref());
            return send_complete(response, refusal).await;
        }

        let engine_request = match engine_request(&head, tunnel_body(body), self.priority_ceiling) {
            Ok(engine_request) => engine_request,
            Err(error) => {
                let message = format!("invalid tunnel request: {error}");
                let answer = l2_error_response(
                    ErrorCode::InvalidRequest,
                    request_id.as_deref(),
                    model.as_deref(),
                    Some(&message),
                    None,
                );
                return send_complete(response, answer).await;
            }
        };

        // BKD-02: Stargate cancelled before the head; dropping the router future cancels the
        // request as an HTTP disconnect does.
        let routed = tokio::select! {
            biased;
            () = response.stopped() => return Err(cancelled()),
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
        if let Some(refusal) = self.refusal_for(parts.status, &parts.headers, model.as_deref()) {
            tracing::debug!(
                request_id = request_id.as_deref().unwrap_or_default(),
                status = parts.status.as_u16(),
                reason = %refusal.reason,
                scope = %refusal.scope,
                "L2 tunnel: frontend response mapped to a refusal"
            );
            refusal.insert_signal_headers(&mut relayed);
        }
        response.send_head(parts.status, relayed).await?;
        stream_response_body(frontend_body, response).await
    }
}

fn cancelled() -> HandlerError {
    "request cancelled by Stargate".into()
}

/// The request's model as Stargate named it (`x-model`), trimmed; `None` when absent or empty.
fn request_model(inbound: &HeaderMap) -> Option<&str> {
    inbound
        .get(headers::HEADER_MODEL)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|model| !model.is_empty())
}

/// `x-priority` as a rank; absent or malformed is `None` (lowest priority).
fn request_rank(inbound: &HeaderMap) -> Option<u32> {
    inbound
        .get(headers::HEADER_PRIORITY)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse().ok())
}

// D-PXY-07 (SRD PXY-05), D-PXY-12 (SRD PXY-05, PXY-06, ING-11), D-PXY-08 (SRD PXY-14): the
// request the router sees.
/// The `http::Request` the frontend's router serves for a tunnel request: the request line from
/// the head, pool-link's engine headers (internal, hop-by-hop and inbound priority headers
/// removed; route rules applied), both Dynamo priority headers derived from `x-priority` with
/// `priority_ceiling`, and `x-dynamo-session-id` from the conversation key when the caller sent
/// no session key. Fails when the path is not a valid request target.
pub(crate) fn engine_request(
    head: &RequestHead,
    body: Body,
    priority_ceiling: u32,
) -> Result<Request<Body>, HandlerError> {
    let uri: Uri = head.path_and_query.parse()?;
    let mut engine_headers = headers::engine_request_headers(&head.path_and_query, &head.headers);
    headers::apply_dynamo_priority_headers(
        request_rank(&head.headers),
        priority_ceiling,
        &mut engine_headers,
    );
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

// D-PXY-02 (SRD PXY-03, BKD-02): stream the frontend's response; stop the work when Stargate
// stops reading.
/// Sends every data frame of `body` as one tunnel body frame, then finishes the response.
/// Returns an error, so the stream is reset, when Stargate stopped the stream (the body is then
/// dropped, which cancels the request) or the body failed mid-stream.
async fn stream_response_body(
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
            response.send_body(chunk).await?;
        }
    }
    response.finish()?;
    Ok(())
}

/// Sends a complete response generated here (a refusal or an L2 error).
async fn send_complete(
    response: &mut TunnelResponse,
    answer: ErrorResponse,
) -> Result<(), HandlerError> {
    response.send_head(answer.status, answer.headers).await?;
    response.send_body(Bytes::from(answer.body)).await?;
    response.finish()?;
    Ok(())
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

    fn engine_headers(head: &RequestHead) -> HeaderMap {
        engine_request(head, Body::empty(), DEFAULT_PRIORITY_CEILING)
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
        let request = engine_request(&head, Body::empty(), DEFAULT_PRIORITY_CEILING).unwrap();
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
    // Pylon does; a malformed rank reads as absent.
    #[test]
    fn missing_or_malformed_priority_is_the_lowest() {
        for entries in [&[][..], &[("x-priority", "soon")][..]] {
            let headers = engine_headers(&head("/v1/completions", entries));
            assert_eq!(headers["x-dynamo-request-priority"], "0");
            assert_eq!(headers["x-dynamo-request-strict-priority"], "0");
        }
    }

    #[test]
    fn invalid_path_is_an_error() {
        let head = head("not a path", &[]);
        assert!(engine_request(&head, Body::empty(), DEFAULT_PRIORITY_CEILING).is_err());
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
}
