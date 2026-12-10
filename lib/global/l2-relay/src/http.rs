// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay's HTTP port: `/metrics` (Prometheus text, the `l2_relay_*` series and the process's
//! own registry), `/health` (readiness: 200 once ready, else 503) and `/live` (200 while the
//! process runs) (SDD 3.6, D-PRL-09; SDD 5, D-DEP-10, D-DEP-12; SRD PRL-01, MDL-16, OBS-11).
//!
//! The Dynamo operator points the relay Deployment's readiness probe at `/health` (D-DEP-10:
//! "a readiness probe on the relay's readiness"), its liveness probe at `/live`, and scrapes
//! `/metrics` for the `L2Routable` and `L2Coverage` conditions (D-DEP-12).

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::get;
use prometheus::{Encoder, Registry, TextEncoder};
use tokio_util::sync::CancellationToken;

/// What the HTTP port reads.
#[derive(Clone)]
pub struct HttpState {
    /// The registry `/metrics` serves.
    pub registry: Registry,
    /// The readiness `/health` reports.
    pub ready: Arc<dyn Fn() -> bool + Send + Sync>,
}

/// The router of the relay's HTTP port.
pub fn router(state: HttpState) -> Router {
    Router::new()
        .route("/metrics", get(metrics))
        .route("/health", get(health))
        .route("/live", get(|| async { (StatusCode::OK, "live") }))
        .with_state(state)
}

async fn metrics(State(state): State<HttpState>) -> impl IntoResponse {
    let mut body = Vec::new();
    match TextEncoder::new().encode(&state.registry.gather(), &mut body) {
        Ok(()) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, prometheus::TEXT_FORMAT)],
            body,
        )
            .into_response(),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

// D-PRL-09 (SRD PRL-01): ready once the declaration is read and a Stargate replica counts the
// relay a member.
async fn health(State(state): State<HttpState>) -> impl IntoResponse {
    if (state.ready)() {
        (StatusCode::OK, r#"{"status":"ready"}"#)
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"status":"not_ready","waiting_for":"l2_membership"}"#,
        )
    }
}

/// Binds `addr` and serves [`router`] until `shutdown`.
pub async fn serve(
    addr: SocketAddr,
    state: HttpState,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, "L2 relay HTTP port listening (/metrics, /health, /live)");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async move { shutdown.cancelled().await })
        .await?;
    Ok(())
}
