// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo pool state from a real runtime's discovery (SDD 3.6, D-PRL-09; SRD PRL-01, PRL-03,
//! PRL-07): a worker's model card and instance in a process-local runtime, watched by
//! `dynamo-pool-relay`'s serving state, become the relay's pool-wide state
//! (`state::DynamoPoolState`): the declared model, matched by an alias, is unknown (absent) until
//! the instance watch lists, ready with a live instance with its card's engine values, and
//! inactive once the instance is gone; a declared model missing from discovery is inactive; a
//! worker in another namespace is not watched.
//!
//! ```text
//! cargo test -p dynamo-l2-relay --test state
//! ```

use std::sync::Arc;
use std::time::Duration;

use dynamo_l2_relay::state::DynamoPoolState;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_pool_link::relay::{ModelReadiness, PoolSnapshot, PoolStateSource};
use dynamo_pool_relay::serving_state::{ServingStateConfig, ServingStateWatch};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::component::TransportType;
use dynamo_runtime::discovery::DiscoverySpec;
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use tokio::sync::watch;

async fn wait_for(
    source: &DynamoPoolState,
    what: &str,
    check: impl Fn(&PoolSnapshot) -> bool,
) -> PoolSnapshot {
    let mut snapshots = source.subscribe();
    tokio::time::timeout(Duration::from_secs(10), snapshots.wait_for(|s| check(s)))
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}: {:?}", source.get()))
        .unwrap()
        .clone()
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07): discovery to the relay's pool-wide state.
#[tokio::test]
async fn discovery_becomes_the_pool_state() {
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let component = drt
        .namespace("graph-ns")
        .unwrap()
        .component("l2-relay")
        .unwrap();
    let discovery = drt.discovery();
    let mut card = ModelDeploymentCard::with_name_only("Qwen/Qwen3-0.6B");
    card.source_path = Some("test/qwen".into());
    card.kv_cache_block_size = 16;
    card.worker_type = Some(WorkerType::Aggregated);
    card.aliases = vec!["qwen-small".to_owned()];
    card.runtime_config = ModelRuntimeConfig {
        total_kv_blocks: Some(1_000),
        max_num_seqs: Some(32),
        data_parallel_size: 1,
        ..ModelRuntimeConfig::default()
    };
    for namespace in ["graph-ns", "other-graph"] {
        discovery
            .register(DiscoverySpec::Model {
                namespace: namespace.into(),
                component: "backend".into(),
                endpoint: "generate".into(),
                card_json: serde_json::to_value(&card).unwrap(),
                model_suffix: None,
            })
            .await
            .unwrap();
    }
    let serving = ServingStateWatch::start(
        component,
        ServingStateConfig {
            namespaces: vec!["graph-ns".into()],
        },
    )
    .await
    .unwrap();
    let (_declared, declared_rx) = watch::channel(vec![
        "Qwen/Qwen3-0.6B".to_owned(),
        "qwen-small".to_owned(),
        "not-served".to_owned(),
    ]);
    let source: Arc<DynamoPoolState> =
        DynamoPoolState::start(serving.subscribe(), declared_rx, Duration::from_millis(100));

    let snapshot = wait_for(&source, "the declared models", |snapshot| {
        snapshot.models.len() == 3
            && snapshot.models["Qwen/Qwen3-0.6B"].engine.is_some()
            && snapshot.models["qwen-small"].engine.is_some()
    })
    .await;
    assert_eq!(
        snapshot.models["Qwen/Qwen3-0.6B"].readiness, None,
        "unknown before a listing"
    );
    assert_eq!(
        snapshot.models["not-served"].readiness,
        Some(ModelReadiness::NotReady)
    );
    let engine = snapshot.models["Qwen/Qwen3-0.6B"].engine.clone().unwrap();
    assert_eq!(
        engine.kv_cache_capacity_tokens,
        Some(16_000),
        "one namespace watched"
    );
    assert_eq!(engine.max_engine_concurrency, Some(32));

    let instance = discovery
        .register(DiscoverySpec::Endpoint {
            namespace: "graph-ns".into(),
            component: "backend".into(),
            endpoint: "generate".into(),
            transport: TransportType::Tcp("127.0.0.1:0".to_string()),
            device_type: None,
            request_plane_codec: None,
        })
        .await
        .unwrap();
    wait_for(&source, "ready, by its name and its alias", |snapshot| {
        snapshot.models["Qwen/Qwen3-0.6B"].readiness == Some(ModelReadiness::Ready)
            && snapshot.models["qwen-small"].readiness == Some(ModelReadiness::Ready)
    })
    .await;
    discovery.unregister(instance).await.unwrap();
    wait_for(&source, "inactive", |snapshot| {
        snapshot.models["Qwen/Qwen3-0.6B"].readiness == Some(ModelReadiness::NotReady)
    })
    .await;
    serving.shutdown().await;
}
