// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The proxy roster: the frontend Service's EndpointSlices, as pool-link's `relay::ProxyRoster`
//! (SDD 3.5, D-PXY-15; SDD 3.6, D-PRL-09; SRD PXY-07, PRL-07).
//!
//! Each relay replica watches the EndpointSlices of the pool's frontend Service (label
//! `kubernetes.io/service-name`) and dials every frontend pod's feed port: the relay dials the
//! proxies, so proxies need no discovery of the relay (decided 2026-12-09). One
//! `feed::ProxyEndpoint` per endpoint ([`roster_from_slices`]):
//!
//! - `replica_id` is the endpoint's `targetRef.uid`, the pod UID the frontend sends in its tunnel
//!   handshake (its `--l2-replica-id` defaults to `POD_UID`), so Stargate can join the relay's
//!   per-proxy state with its tunnels;
//! - `dial_addr` is the endpoint's first address with the feed port (`[addr]:port` for IPv6);
//! - `server_name` is the name on the frontends' feed certificate (the Service's DNS name).
//!
//! An endpoint whose `conditions.serving` is false is not expected (it is gone or not started);
//! a terminating endpoint that still serves stays in the roster, so its draining reaches
//! Stargate through its feed. An endpoint without a pod `targetRef` or an address is skipped.
//! A pod listed in several slices (dual-stack Services have one slice per address family) is one
//! proxy replica: its IPv4 address wins, else the first address seen.
//!
//! The roster is `None` until the first complete listing (`InitDone`), so the relay never sends
//! a roster it does not know; a watch that fails is retried by `kube`'s watcher with backoff, and
//! the last roster stays meanwhile (an API-server outage changes nothing).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use dynamo_pool_link::feed::ProxyEndpoint;
use dynamo_pool_link::relay::ProxyRoster;
use futures::StreamExt;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::Api;
use kube::runtime::watcher;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// The label EndpointSlices carry with their Service's name.
pub const SERVICE_NAME_LABEL: &str = "kubernetes.io/service-name";

// D-PXY-15 (SRD PXY-07, PRL-07): the expected roster, from the frontend Service's endpoints.
/// The proxy replicas `slices` list, one per pod, sorted by replica ID; see the module docs for
/// the rules.
pub fn roster_from_slices<'a>(
    slices: impl IntoIterator<Item = &'a EndpointSlice>,
    feed_port: u16,
    server_name: &str,
) -> Vec<ProxyEndpoint> {
    // Per pod UID: (is IPv4, the address).
    let mut pods: BTreeMap<String, (bool, String)> = BTreeMap::new();
    for slice in slices {
        let ipv4 = slice.address_type == "IPv4";
        for endpoint in &slice.endpoints {
            if endpoint
                .conditions
                .as_ref()
                .and_then(|conditions| conditions.serving)
                == Some(false)
            {
                continue;
            }
            let Some(uid) = endpoint
                .target_ref
                .as_ref()
                .filter(|target| target.kind.as_deref().is_none_or(|kind| kind == "Pod"))
                .and_then(|target| target.uid.clone())
                .filter(|uid| !uid.is_empty())
            else {
                continue;
            };
            let Some(address) = endpoint.addresses.first().filter(|a| !a.is_empty()) else {
                continue;
            };
            let better = match pods.get(&uid) {
                None => true,
                Some((known_ipv4, _)) => ipv4 && !known_ipv4,
            };
            if better {
                pods.insert(uid, (ipv4, address.clone()));
            }
        }
    }
    pods.into_iter()
        .map(|(uid, (_, address))| {
            let dial_addr = if address.contains(':') {
                format!("[{address}]:{feed_port}")
            } else {
                format!("{address}:{feed_port}")
            };
            ProxyEndpoint::new(uid, dial_addr, server_name)
        })
        .collect()
}

// D-PXY-15 (SRD PXY-07, PRL-07), D-PRL-09 (SRD PRL-07): the roster the relay's feed follows.
/// A [`ProxyRoster`] fed by a watch of the frontend Service's EndpointSlices. Dropping it stops
/// the watch.
pub struct EndpointSliceRoster {
    sender: watch::Sender<Option<Vec<ProxyEndpoint>>>,
    cancel: CancellationToken,
    task: JoinHandle<()>,
}

impl Drop for EndpointSliceRoster {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.task.abort();
    }
}

impl EndpointSliceRoster {
    /// Watches the EndpointSlices of `service` in `namespace` with `client` (RBAC: `get`, `list`
    /// and `watch` on `endpointslices.discovery.k8s.io` in that namespace). Must be called inside
    /// a Tokio runtime.
    pub fn start(
        client: kube::Client,
        namespace: &str,
        service: &str,
        feed_port: u16,
        server_name: impl Into<String>,
    ) -> Arc<Self> {
        let api: Api<EndpointSlice> = Api::namespaced(client, namespace);
        let config = watcher::Config::default().labels(&format!("{SERVICE_NAME_LABEL}={service}"));
        let (sender, _) = watch::channel(None);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(follow(
            api,
            config,
            sender.clone(),
            feed_port,
            server_name.into(),
            service.to_owned(),
            cancel.clone(),
        ));
        Arc::new(Self {
            sender,
            cancel,
            task,
        })
    }

    /// The roster now.
    pub fn get(&self) -> Option<Vec<ProxyEndpoint>> {
        self.sender.borrow().clone()
    }
}

impl ProxyRoster for EndpointSliceRoster {
    fn subscribe(&self) -> watch::Receiver<Option<Vec<ProxyEndpoint>>> {
        self.sender.subscribe()
    }
}

async fn follow(
    api: Api<EndpointSlice>,
    config: watcher::Config,
    sender: watch::Sender<Option<Vec<ProxyEndpoint>>>,
    feed_port: u16,
    server_name: String,
    service: String,
    cancel: CancellationToken,
) {
    let mut slices: HashMap<String, EndpointSlice> = HashMap::new();
    // A relist's slices, applied at `InitDone`.
    let mut relisting: Option<HashMap<String, EndpointSlice>> = None;
    let mut stream = watcher(api, config).boxed();
    let mut failing = false;
    loop {
        let event = tokio::select! {
            () = cancel.cancelled() => return,
            event = stream.next() => event,
        };
        let Some(event) = event else { return };
        let event = match event {
            Ok(event) => {
                if failing {
                    tracing::info!(%service, "EndpointSlice watch recovered");
                    failing = false;
                }
                event
            }
            Err(error) => {
                if !failing {
                    tracing::warn!(%service, %error, "EndpointSlice watch failed; the last proxy roster stays");
                    failing = true;
                }
                // The watcher retries on its next poll; pace it.
                tokio::select! {
                    () = cancel.cancelled() => return,
                    () = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
                }
                continue;
            }
        };
        let changed = match event {
            watcher::Event::Init => {
                relisting = Some(HashMap::new());
                false
            }
            watcher::Event::InitApply(slice) => {
                if let Some(relist) = relisting.as_mut() {
                    relist.insert(slice_key(&slice), slice);
                }
                false
            }
            watcher::Event::InitDone => {
                slices = relisting.take().unwrap_or_default();
                true
            }
            watcher::Event::Apply(slice) => {
                slices.insert(slice_key(&slice), slice);
                true
            }
            watcher::Event::Delete(slice) => {
                slices.remove(&slice_key(&slice));
                true
            }
        };
        // Before the first complete listing the roster stays unknown.
        if changed && relisting.is_none() {
            let roster = roster_from_slices(slices.values(), feed_port, &server_name);
            sender.send_if_modified(|current| {
                if current.as_ref() == Some(&roster) {
                    return false;
                }
                tracing::info!(%service, proxies = roster.len(), "proxy roster changed");
                *current = Some(roster);
                true
            });
        }
    }
}

fn slice_key(slice: &EndpointSlice) -> String {
    slice.metadata.name.clone().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use k8s_openapi::api::core::v1::ObjectReference;
    use k8s_openapi::api::discovery::v1::{Endpoint, EndpointConditions};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

    use super::*;

    const SERVER_NAME: &str = "pool-a-frontend.team-a.svc";

    fn endpoint(uid: Option<&str>, address: &str, serving: Option<bool>) -> Endpoint {
        Endpoint {
            addresses: vec![address.to_owned()],
            conditions: Some(EndpointConditions {
                ready: serving,
                serving,
                terminating: None,
            }),
            target_ref: uid.map(|uid| ObjectReference {
                kind: Some("Pod".to_owned()),
                uid: Some(uid.to_owned()),
                ..ObjectReference::default()
            }),
            ..Endpoint::default()
        }
    }

    fn slice(name: &str, address_type: &str, endpoints: Vec<Endpoint>) -> EndpointSlice {
        EndpointSlice {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..ObjectMeta::default()
            },
            address_type: address_type.to_owned(),
            endpoints,
            ports: None,
        }
    }

    // D-PXY-15 (SRD PXY-07, PRL-07): one proxy replica per serving pod: its UID, its address with
    // the feed port, the Service's name for the certificate.
    #[test]
    fn serving_pods_become_proxy_replicas() {
        let slices = [slice(
            "frontend-abc",
            "IPv4",
            vec![
                endpoint(Some("uid-2"), "10.0.0.2", Some(true)),
                endpoint(Some("uid-1"), "10.0.0.1", None),
                // Not serving: not expected.
                endpoint(Some("uid-3"), "10.0.0.3", Some(false)),
                // No pod behind it: skipped.
                endpoint(None, "10.0.0.4", Some(true)),
            ],
        )];
        assert_eq!(
            roster_from_slices(&slices, 4434, SERVER_NAME),
            [
                ProxyEndpoint::new("uid-1", "10.0.0.1:4434", SERVER_NAME),
                ProxyEndpoint::new("uid-2", "10.0.0.2:4434", SERVER_NAME),
            ]
        );
    }

    // D-PXY-15 (SRD PXY-07): a terminating pod that still serves stays, so its draining report
    // reaches Stargate; a dual-stack pod is one replica, IPv4 first; IPv6 is bracketed.
    #[test]
    fn terminating_and_dual_stack_pods() {
        let mut terminating = endpoint(Some("uid-1"), "10.0.0.1", Some(true));
        terminating.conditions.as_mut().unwrap().terminating = Some(true);
        terminating.conditions.as_mut().unwrap().ready = Some(false);
        let slices = [
            slice(
                "frontend-v6",
                "IPv6",
                vec![
                    endpoint(Some("uid-1"), "fd00::1", Some(true)),
                    endpoint(Some("uid-2"), "fd00::2", Some(true)),
                ],
            ),
            slice("frontend-v4", "IPv4", vec![terminating]),
        ];
        assert_eq!(
            roster_from_slices(&slices, 4434, SERVER_NAME),
            [
                ProxyEndpoint::new("uid-1", "10.0.0.1:4434", SERVER_NAME),
                ProxyEndpoint::new("uid-2", "[fd00::2]:4434", SERVER_NAME),
            ]
        );
    }

    #[test]
    fn no_slices_no_proxies() {
        assert!(roster_from_slices(&[], 4434, SERVER_NAME).is_empty());
    }
}
