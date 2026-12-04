// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The set of Stargate replicas this pool proxy replica is connected to (SDD 3.7, D-DSC-05; SRD
//! DSC-05, OBS-11).
//!
//! Every [`crate::client::TunnelConnection`] that serves a session with a Stargate ID adds the ID
//! for as long as it serves; the relay role (`crate::control`) reads the set and announces it in
//! `poolHello.connectedStargates` on every control stream, re-announcing when it changes. Stargate
//! IDs (`<region>/<pod>`, D-DSC-01) are opaque strings here.
//!
//! New in pool-link; nvcf has no equivalent (released Stargates take no coverage report).

use std::collections::BTreeMap;
use std::sync::Arc;

use tokio::sync::watch;

// D-DSC-05 (SRD DSC-05, OBS-11): one shared view of the tunnels this replica holds.
/// Shared, cheaply cloned set of connected Stargate IDs.
///
/// A multiset: two connections to the same Stargate replica (for example a reconnect that
/// overlaps the old connection's drain) keep the ID until both have ended. Constructing one
/// starts nothing (D-PXY-13).
#[derive(Clone, Debug)]
pub struct ConnectedStargates {
    counts: Arc<watch::Sender<BTreeMap<String, usize>>>,
}

impl Default for ConnectedStargates {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectedStargates {
    /// An empty registry.
    pub fn new() -> Self {
        Self {
            counts: Arc::new(watch::Sender::new(BTreeMap::new())),
        }
    }

    /// Records one more connection to `stargate_id`; the returned guard removes it when dropped.
    pub fn connect(&self, stargate_id: impl Into<String>) -> ConnectedGuard {
        let stargate_id = stargate_id.into();
        self.counts.send_if_modified(|counts| {
            let count = counts.entry(stargate_id.clone()).or_default();
            *count += 1;
            *count == 1
        });
        ConnectedGuard {
            registry: self.clone(),
            stargate_id,
        }
    }

    fn disconnect(&self, stargate_id: &str) {
        self.counts.send_if_modified(|counts| {
            let Some(count) = counts.get_mut(stargate_id) else {
                return false;
            };
            *count -= 1;
            if *count == 0 {
                counts.remove(stargate_id);
                return true;
            }
            false
        });
    }

    /// The connected Stargate IDs, sorted, each once.
    pub fn ids(&self) -> Vec<String> {
        self.counts.borrow().keys().cloned().collect()
    }

    /// A receiver that is notified whenever the set of IDs changes (not when only the number of
    /// connections to an ID changes).
    pub fn subscribe(&self) -> ConnectedStargatesWatch {
        ConnectedStargatesWatch {
            receiver: self.counts.subscribe(),
        }
    }
}

/// Notifications of changes to a [`ConnectedStargates`] set.
#[derive(Debug)]
pub struct ConnectedStargatesWatch {
    receiver: watch::Receiver<BTreeMap<String, usize>>,
}

impl ConnectedStargatesWatch {
    /// Waits until the set changed since the last call (or since subscribing), then returns the
    /// current IDs. Never completes if the registry is gone.
    pub async fn changed(&mut self) -> Vec<String> {
        if self.receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        self.receiver.borrow_and_update().keys().cloned().collect()
    }

    /// The current IDs, marking them seen.
    pub fn current(&mut self) -> Vec<String> {
        self.receiver.borrow_and_update().keys().cloned().collect()
    }
}

/// Keeps one connection's Stargate ID in a [`ConnectedStargates`] set until dropped.
#[derive(Debug)]
pub struct ConnectedGuard {
    registry: ConnectedStargates,
    stargate_id: String,
}

impl Drop for ConnectedGuard {
    fn drop(&mut self) {
        self.registry.disconnect(&self.stargate_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // D-DSC-05 (SRD DSC-05, OBS-11): the set follows connections, counting overlaps.
    #[tokio::test]
    async fn ids_follow_connections_and_overlaps() {
        let registry = ConnectedStargates::new();
        let mut watch = registry.subscribe();
        assert!(watch.current().is_empty());

        let first = registry.connect("us-east/stargate-0");
        assert_eq!(watch.changed().await, ["us-east/stargate-0"]);
        let overlap = registry.connect("us-east/stargate-0");
        let other = registry.connect("eu-west/stargate-1");
        assert_eq!(
            watch.changed().await,
            ["eu-west/stargate-1", "us-east/stargate-0"]
        );

        drop(first);
        assert_eq!(
            registry.ids(),
            ["eu-west/stargate-1", "us-east/stargate-0"],
            "the overlapping connection keeps the ID"
        );
        drop(overlap);
        assert_eq!(watch.changed().await, ["eu-west/stargate-1"]);
        drop(other);
        assert!(watch.changed().await.is_empty());
    }
}
