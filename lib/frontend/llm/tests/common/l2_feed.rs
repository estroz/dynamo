// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pool relay replica reading the frontend's accounting feed, for the L2 tests (SDD 3.5,
//! D-PXY-15, D-PXY-06; SRD PXY-07, PRL-07, PRL-10): pool-link's own feed client
//! (`feed::FeedClient`, what the relay binary runs) with a sink that records every report, and
//! the feed port the frontend starts with (`L2Feed`, a test certificate for the frontend
//! Service's name and pool-link's `StaticTokenValidator` in place of the TokenReview API).
//! Shared by `l2_tunnel.rs` and `l2_entrypoint.rs`.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dynamo_llm::l2::L2Feed;
use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::{BackoffConfig, TlsTrust};
use dynamo_pool_link::feed::{
    FeedClient, FeedClientConfig, FeedServerConfig, FeedServerTls, FeedSink, FeedState,
    ProxyEndpoint, ProxyReport, ServiceAccountName, StaticTokenValidator,
};
use dynamo_pool_link::state::{ModelState, ModelStatus};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::l2_frontend::WAIT;
use super::l2_stargate::REPLICA_ID;

/// The frontend Service's DNS name: the feed certificate's name and the relay's server name.
pub const FEED_SERVER_NAME: &str = "pool-a-frontend.team-a.svc";
/// The relay's feed token in the tests.
pub const RELAY_TOKEN: &str = "relay-token";

/// The pool relay's service account.
pub fn relay_account() -> ServiceAccountName {
    ServiceAccountName::new("team-a", "pool-a-l2-relay")
}

/// The feed port's certificate and the relay's trust in it.
pub struct FeedCert {
    pub tls: FeedServerTls,
    pub trust: TlsTrust,
    pub cert_pem: String,
    pub key_pem: String,
}

/// A self-signed certificate for [`FEED_SERVER_NAME`].
pub fn feed_cert() -> FeedCert {
    let certified = rcgen::generate_simple_self_signed(vec![FEED_SERVER_NAME.to_owned()]).unwrap();
    let cert_pem = certified.cert.pem();
    let key_pem = certified.key_pair.serialize_pem();
    FeedCert {
        tls: FeedServerTls::from_pem(cert_pem.as_bytes(), key_pem.as_bytes()).unwrap(),
        trust: TlsTrust::from_pem(cert_pem.as_bytes()).unwrap(),
        cert_pem,
        key_pem,
    }
}

/// The feed the frontend starts with: a free loopback port, [`RELAY_TOKEN`] authenticating
/// [`relay_account`]. The start replaces the replica ID and incarnation with the tunnel's.
pub fn test_feed(cert: &FeedCert) -> L2Feed {
    L2Feed {
        config: FeedServerConfig::new(
            "127.0.0.1:0".parse().unwrap(),
            cert.tls.clone(),
            relay_account(),
            "replaced-by-the-start",
            1,
        ),
        validator: Arc::new(StaticTokenValidator::new().with_token(RELAY_TOKEN, relay_account())),
    }
}

/// What the sink received.
#[derive(Default)]
struct Received {
    reports: Vec<ProxyReport>,
    states: Vec<FeedState>,
}

struct RecordingSink {
    received: Arc<Mutex<Received>>,
    count: watch::Sender<usize>,
}

impl FeedSink for RecordingSink {
    fn roster(&self, _replicas: Option<BTreeSet<String>>) {}

    fn report(&self, replica_id: &str, report: ProxyReport) {
        assert_eq!(replica_id, REPLICA_ID);
        self.received.lock().unwrap().reports.push(report);
        self.count.send_modify(|count| *count += 1);
    }

    fn feed_state(&self, _replica_id: &str, state: &FeedState) {
        self.received.lock().unwrap().states.push(state.clone());
        self.count.send_modify(|count| *count += 1);
    }
}

/// One relay replica reading the frontend's feed at `addr`, as the relay binary does.
pub struct TestRelay {
    received: Arc<Mutex<Received>>,
    count: watch::Receiver<usize>,
    shutdown: CancellationToken,
    _roster: watch::Sender<Option<Vec<ProxyEndpoint>>>,
}

impl Drop for TestRelay {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

impl TestRelay {
    /// Dials the feed at `addr` with [`RELAY_TOKEN`], trusting `cert`.
    pub fn start(addr: SocketAddr, cert: &FeedCert) -> Self {
        Self::start_with_token(addr, cert, RELAY_TOKEN)
    }

    /// Dials the feed at `addr` with `token`.
    pub fn start_with_token(addr: SocketAddr, cert: &FeedCert, token: &str) -> Self {
        let mut config = FeedClientConfig::new(
            "relay-pod-uid",
            TokenProvider::Static(token.to_owned()),
            cert.trust.clone(),
        );
        config.backoff = BackoffConfig {
            initial: Duration::from_millis(20),
            max: Duration::from_millis(80),
            reset_after: Duration::from_secs(60),
        };
        let client = FeedClient::new(config).unwrap();
        let (roster, roster_rx) = watch::channel(Some(vec![ProxyEndpoint::new(
            REPLICA_ID,
            addr.to_string(),
            FEED_SERVER_NAME,
        )]));
        let received = Arc::new(Mutex::new(Received::default()));
        let (count_tx, count) = watch::channel(0);
        let sink = Arc::new(RecordingSink {
            received: received.clone(),
            count: count_tx,
        });
        let shutdown = CancellationToken::new();
        let run = shutdown.clone();
        tokio::spawn(async move { client.run(roster_rx, sink, run).await });
        Self {
            received,
            count,
            shutdown,
            _roster: roster,
        }
    }

    /// Every report received so far.
    pub fn reports(&self) -> Vec<ProxyReport> {
        self.received.lock().unwrap().reports.clone()
    }

    /// The feed's states so far.
    pub fn states(&self) -> Vec<FeedState> {
        self.received.lock().unwrap().states.clone()
    }

    /// The accounting of every whole report, in order.
    pub fn whole(&self) -> Vec<Vec<ModelState>> {
        self.reports()
            .into_iter()
            .filter_map(|report| report.models)
            .collect()
    }

    /// The last whole report's state of `model`.
    pub fn last(&self, model: &str) -> Option<ModelState> {
        self.whole()
            .last()
            .and_then(|models| models.iter().find(|state| state.model == model).cloned())
    }

    /// The status `model` was last reported with.
    pub fn last_status(&self, model: &str) -> Option<ModelStatus> {
        self.last(model).and_then(|state| state.status)
    }

    /// Waits until `check` holds for the relay; panics after [`WAIT`].
    pub async fn wait_for(&self, what: &str, check: impl Fn(&Self) -> bool) {
        let mut count = self.count.clone();
        let waited = tokio::time::timeout(WAIT, async {
            loop {
                if check(self) {
                    return;
                }
                if count.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        })
        .await;
        assert!(
            waited.is_ok(),
            "timed out waiting for {what}: states {:?}, reports {:?}",
            self.states(),
            self.reports()
        );
    }
}
