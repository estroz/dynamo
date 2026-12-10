// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend the L2 tests run (SDD 3.5, D-PXY-02, D-PXY-13; D-TST-02): Dynamo's own
//! `HttpService` with in-process engines. The echo engine (wrapped to record what reached it),
//! engines that fail as the router does (overload, queue deadline, no worker, not found), one that
//! never answers, and an extension route that answers with the headers it received. Shared by
//! `l2_tunnel.rs` (requests over the tunnel) and `l2_inert.rs` (direct HTTP requests).

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Error;
use axum::http::{HeaderMap, Method};
use dynamo_discovery::engines::{StreamingEngine, make_echo_engine};
use dynamo_frontend_protocols::Annotated;
use dynamo_frontend_protocols::nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId};
use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_llm::http::service::FrontendRouteSet;
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_runtime::error::{DynamoError, ErrorReason, ErrorType as DynamoErrorType};
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContext, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn,
    async_trait,
};
use tokio::sync::Notify;

/// Bound on every test step.
pub const WAIT: Duration = Duration::from_secs(10);

/// Extension route answering with [`LARGE_BODY_BYTES`] of body, to stall a reader.
pub const LARGE_ROUTE: &str = "/l2-test/large";
/// Size of the [`LARGE_ROUTE`] response: far more than QUIC's receive windows hold.
pub const LARGE_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const ECHO_MODEL: &str = "echo-model";
pub const SILENT_MODEL: &str = "silent-model";
pub const OVERLOADED_MODEL: &str = "overloaded-model";
pub const DEADLINE_MODEL: &str = "deadline-model";
pub const UNAVAILABLE_MODEL: &str = "unavailable-model";
pub const NOT_FOUND_MODEL: &str = "not-found-model";
/// Fails as the router does when no worker can be reached (`CannotConnect`): 503.
pub const CANNOT_CONNECT_MODEL: &str = "cannot-connect-model";
/// Fails as the router does when a worker's connection was lost (`Disconnected`): 503.
pub const DISCONNECTED_MODEL: &str = "disconnected-model";
/// Fails as the router does when the addressed worker does not serve it (`WorkerUnavailable`):
/// 503.
pub const WORKER_UNAVAILABLE_MODEL: &str = "worker-unavailable-model";
/// Fails as the router does when connecting to a worker timed out (`ConnectionTimeout`): 504.
pub const CONNECT_TIMEOUT_MODEL: &str = "connect-timeout-model";
/// Fails with an internal error: 500.
pub const INTERNAL_MODEL: &str = "internal-model";

pub async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, future)
        .await
        .expect("test step timed out")
}

/// A GET on the frontend's router, in process: its status and body.
pub async fn get(frontend: &Frontend, path: &str) -> (u16, String) {
    use tower::ServiceExt as _;
    let request = axum::http::Request::builder()
        .uri(path)
        .body(axum::body::Body::empty())
        .unwrap();
    let response = frontend
        .service
        .router()
        .with_state(())
        .oneshot(request)
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

// ---------------------------------------------------------------------------------------------
// Engines

/// What one request looked like when it reached the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seen {
    /// The session affinity the frontend derived from the headers.
    pub session: Option<String>,
    /// `nvext.agent_hints.priority`, from `x-dynamo-request-priority`.
    pub priority: Option<i32>,
}

/// Flags set when a request's engine context is killed (a client disconnect).
#[derive(Default)]
pub struct Kills {
    pub killed: AtomicBool,
    pub notify: Notify,
}

impl Kills {
    pub fn watch(self: &Arc<Self>, context: Arc<dyn AsyncEngineContext>) {
        let kills = self.clone();
        tokio::spawn(async move {
            context.killed().await;
            kills.killed.store(true, Ordering::Release);
            kills.notify.notify_waiters();
        });
    }

    pub async fn wait(&self) {
        within(async {
            loop {
                let notified = self.notify.notified();
                if self.killed.load(Ordering::Acquire) {
                    return;
                }
                notified.await;
            }
        })
        .await;
    }
}

pub type ChatOut = ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>;

/// The echo engine (streams the prompt back one character every 10 ms), recording what reached
/// it and whether its context was killed.
pub struct RecordingEcho {
    pub echo: Arc<dyn StreamingEngine>,
    pub seen: Mutex<Vec<Seen>>,
    pub kills: Arc<Kills>,
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateChatCompletionRequest>, ChatOut, Error> for RecordingEcho {
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ChatOut, Error> {
        let session = request
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .ok()
            .map(|session| session.as_str().to_owned());
        let priority = request
            .nvext
            .as_ref()
            .and_then(|nvext| nvext.agent_hints.as_ref())
            .and_then(|hints| hints.priority);
        self.seen.lock().unwrap().push(Seen { session, priority });
        self.kills.watch(request.context());
        self.echo.handle_chat(request).await
    }
}

/// Never yields; records the kill a disconnect delivers.
pub struct Silent {
    pub started: Notify,
    pub kills: Arc<Kills>,
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateChatCompletionRequest>, ChatOut, Error> for Silent {
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ChatOut, Error> {
        let (_request, context) = request.transfer(());
        let context = context.context();
        self.kills.watch(context.clone());
        self.started.notify_one();
        let stream = futures::stream::pending::<Annotated<NvCreateChatCompletionStreamResponse>>();
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

/// Fails every request before any output, as the router does when it rejects one.
pub struct Failing(pub DynamoError);

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateChatCompletionRequest>, ChatOut, Error> for Failing {
    async fn generate(
        &self,
        _request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ChatOut, Error> {
        Err(self.0.clone().into())
    }
}

pub fn failure(error_type: DynamoErrorType, reason: Option<&str>) -> DynamoError {
    let mut builder = DynamoError::builder()
        .error_type(error_type)
        .message("test failure");
    if let Some(reason) = reason {
        builder = builder.reason(ErrorReason::new(reason).unwrap());
    }
    builder.build()
}

// ---------------------------------------------------------------------------------------------
// The frontend

pub struct Frontend {
    pub service: HttpService,
    pub echo: Arc<RecordingEcho>,
    pub silent: Arc<Silent>,
}

/// Dynamo's HTTP service with the test engines and one extension route that answers with the
/// headers it received (and two headers the tunnel must not relay back). The Anthropic Messages
/// endpoint is off, as in a frontend without `DYN_ENABLE_ANTHROPIC_API`.
pub fn frontend() -> Frontend {
    frontend_with_anthropic(false)
}

/// Like [`frontend`], with the Anthropic Messages endpoint on or off.
pub fn frontend_with_anthropic(anthropic: bool) -> Frontend {
    let service = HttpService::builder()
        .host("127.0.0.1")
        .enable_chat_endpoints(true)
        .enable_anthropic_endpoints(anthropic)
        .add_frontend_route_extension(|_context| {
            Ok(FrontendRouteSet::builder()
                .route(
                    Method::POST,
                    "/l2-test/headers",
                    |headers: HeaderMap| async move {
                        let seen: BTreeMap<String, String> = headers
                            .iter()
                            .map(|(name, value)| {
                                (
                                    name.to_string(),
                                    value.to_str().unwrap_or_default().to_owned(),
                                )
                            })
                            .collect();
                        (
                            [
                                ("x-stargate-retryable", "true"),
                                ("connection", "close"),
                                ("x-extension", "1"),
                            ],
                            axum::Json(seen),
                        )
                    },
                )?
                .route(Method::POST, LARGE_ROUTE, || async {
                    vec![b'x'; LARGE_BODY_BYTES]
                })?
                .build())
        })
        .build()
        .unwrap();
    let echo = Arc::new(RecordingEcho {
        echo: make_echo_engine(),
        seen: Mutex::default(),
        kills: Arc::default(),
    });
    let silent = Arc::new(Silent {
        started: Notify::new(),
        kills: Arc::default(),
    });
    let manager = service.model_manager();
    manager
        .add_chat_completions_model(ECHO_MODEL, "echo", echo.clone())
        .unwrap();
    manager
        .add_chat_completions_model(SILENT_MODEL, "silent", silent.clone())
        .unwrap();
    for (model, error) in [
        (
            OVERLOADED_MODEL,
            failure(DynamoErrorType::ResourceExhausted, None),
        ),
        (
            DEADLINE_MODEL,
            failure(
                DynamoErrorType::DeadlineExceeded,
                Some("router.queue_deadline_exceeded"),
            ),
        ),
        (
            UNAVAILABLE_MODEL,
            failure(DynamoErrorType::Unavailable, None),
        ),
        (NOT_FOUND_MODEL, failure(DynamoErrorType::NotFound, None)),
        (
            CANNOT_CONNECT_MODEL,
            failure(DynamoErrorType::CannotConnect, None),
        ),
        (
            DISCONNECTED_MODEL,
            failure(DynamoErrorType::Disconnected, None),
        ),
        (
            WORKER_UNAVAILABLE_MODEL,
            failure(DynamoErrorType::WorkerUnavailable, None),
        ),
        (
            CONNECT_TIMEOUT_MODEL,
            failure(DynamoErrorType::ConnectionTimeout, None),
        ),
        (INTERNAL_MODEL, failure(DynamoErrorType::Internal, None)),
    ] {
        manager
            .add_chat_completions_model(model, model, Arc::new(Failing(error)))
            .unwrap();
    }
    service
        .enable_model_endpoint(EndpointType::Chat, true)
        .unwrap();
    if anthropic {
        service
            .enable_model_endpoint(EndpointType::AnthropicMessages, true)
            .unwrap();
    }
    Frontend {
        service,
        echo,
        silent,
    }
}
