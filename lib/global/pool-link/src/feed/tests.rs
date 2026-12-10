// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests of the accounting feed: a proxy's [`FeedServer`] on a loopback port with a
//! test certificate, read by the relay's [`FeedClient`] through a channel sink, with the test
//! validator ([`StaticTokenValidator`]) in place of the TokenReview API.

use std::collections::{BTreeMap, BTreeSet};
use std::future::IntoFuture as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::auth::TokenProvider;
use crate::client::{BackoffConfig, TlsTrust};
use crate::state::{Admission, ModelStats, ModelStatus, PoolShare};

const SERVER_NAME: &str = "pool-a-proxy.team-a.svc";
const PROXY_ID: &str = "proxy-uid-1";
const RELAY_TOKEN: &str = "relay-token";
const WAIT: Duration = Duration::from_secs(10);

async fn within<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, future)
        .await
        .expect("test step timed out")
}

fn relay_account() -> ServiceAccountName {
    ServiceAccountName::new("team-a", "pool-a-relay")
}

/// A self-signed certificate for [`SERVER_NAME`], its key, and a trust that accepts it.
fn certificate() -> (FeedServerTls, TlsTrust) {
    let certified = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_owned()]).unwrap();
    let tls = FeedServerTls::from_pem(
        certified.cert.pem().as_bytes(),
        certified.key_pair.serialize_pem().as_bytes(),
    )
    .unwrap();
    let trust = TlsTrust::from_pem(certified.cert.pem().as_bytes()).unwrap();
    (tls, trust)
}

/// Accounting the test sets directly.
#[derive(Default)]
struct TestLoad {
    shares: Mutex<BTreeMap<String, PoolShare>>,
}

impl TestLoad {
    fn set(&self, model: &str, queue: u64, running: u64) {
        self.shares.lock().unwrap().insert(
            model.to_owned(),
            PoolShare {
                model: model.to_owned(),
                status: Some(ModelStatus::Active),
                admission: Some(Admission::Open),
                state_observed_at_unix_ms: None,
                stats: ModelStats {
                    queue_size: Some(queue),
                    queued_input_size: Some(queue * 100),
                    num_running_queries: Some(running),
                    ..ModelStats::default()
                },
                stats_observed_at_unix_ms: None,
            },
        );
    }
}

impl LoadSource for TestLoad {
    fn shares(&self) -> Vec<PoolShare> {
        self.shares.lock().unwrap().values().cloned().collect()
    }
}

#[derive(Debug)]
enum Event {
    Roster(Option<BTreeSet<String>>),
    Report(String, ProxyReport),
    State(String, FeedState),
}

/// A sink that forwards everything to a channel.
struct ChannelSink(mpsc::UnboundedSender<Event>);

impl FeedSink for ChannelSink {
    fn roster(&self, replicas: Option<BTreeSet<String>>) {
        let _ = self.0.send(Event::Roster(replicas));
    }

    fn report(&self, replica_id: &str, report: ProxyReport) {
        let _ = self.0.send(Event::Report(replica_id.to_owned(), report));
    }

    fn feed_state(&self, replica_id: &str, state: &FeedState) {
        let _ = self
            .0
            .send(Event::State(replica_id.to_owned(), state.clone()));
    }
}

struct Proxy {
    server: FeedServer,
    load: Arc<TestLoad>,
    addr: std::net::SocketAddr,
    shutdown: CancellationToken,
    serving: tokio::task::JoinHandle<()>,
}

fn proxy_with(
    tls: FeedServerTls,
    validator: StaticTokenValidator,
    configure: impl FnOnce(&mut FeedServerConfig),
) -> Proxy {
    let load = Arc::new(TestLoad::default());
    load.set("model-a", 2, 5);
    let mut config = FeedServerConfig::new(
        "127.0.0.1:0".parse().unwrap(),
        tls,
        relay_account(),
        PROXY_ID,
        (1_765_000_000_000 << 16) | 7,
    );
    config.heartbeat = Duration::from_millis(200);
    config.coalesce = Duration::from_millis(20);
    configure(&mut config);
    let server = FeedServer::new(config, Arc::new(validator), load.clone()).unwrap();
    let bound = server.bind().unwrap();
    let addr = bound.local_addr();
    let shutdown = CancellationToken::new();
    let serving = tokio::spawn(bound.serve(shutdown.clone()));
    Proxy {
        server,
        load,
        addr,
        shutdown,
        serving,
    }
}

fn validator() -> StaticTokenValidator {
    StaticTokenValidator::new()
        .with_token(RELAY_TOKEN, relay_account())
        .with_token("other-token", ServiceAccountName::new("team-a", "pool-a"))
}

fn client(trust: TlsTrust, token: &str) -> FeedClient {
    let mut config = FeedClientConfig::new(
        "relay-uid-1",
        TokenProvider::Static(token.to_owned()),
        trust,
    );
    config.backoff = BackoffConfig {
        initial: Duration::from_millis(20),
        max: Duration::from_millis(80),
        reset_after: Duration::from_secs(60),
    };
    FeedClient::new(config).unwrap()
}

struct Reader {
    events: mpsc::UnboundedReceiver<Event>,
    roster: watch::Sender<Option<Vec<ProxyEndpoint>>>,
    shutdown: CancellationToken,
    running: tokio::task::JoinHandle<()>,
}

fn read(client: FeedClient, endpoints: Option<Vec<ProxyEndpoint>>) -> Reader {
    let (events_tx, events) = mpsc::unbounded_channel();
    let (roster, roster_rx) = watch::channel(endpoints);
    let shutdown = CancellationToken::new();
    let sink: Arc<dyn FeedSink> = Arc::new(ChannelSink(events_tx));
    let token = shutdown.clone();
    let running = tokio::spawn(async move { client.run(roster_rx, sink, token).await });
    Reader {
        events,
        roster,
        shutdown,
        running,
    }
}

impl Reader {
    async fn next(&mut self) -> Event {
        within(self.events.recv()).await.expect("the client runs")
    }

    /// The next report, skipping roster and state events.
    async fn report(&mut self) -> ProxyReport {
        loop {
            if let Event::Report(replica_id, report) = self.next().await {
                assert_eq!(replica_id, PROXY_ID);
                return report;
            }
        }
    }

    /// The next whole report, skipping time-only ones.
    async fn whole_report(&mut self) -> Vec<crate::state::ModelState> {
        loop {
            if let Some(models) = self.report().await.models {
                return models;
            }
        }
    }

    /// The next state of the proxy's feed that is not `Connecting`.
    async fn state(&mut self) -> FeedState {
        loop {
            if let Event::State(_, state) = self.next().await
                && state != FeedState::Connecting
            {
                return state;
            }
        }
    }
}

fn endpoint(proxy: &Proxy) -> ProxyEndpoint {
    ProxyEndpoint::new(PROXY_ID, proxy.addr.to_string(), SERVER_NAME)
}

fn queue(models: &[crate::state::ModelState]) -> Option<u64> {
    models[0].stats.as_ref().and_then(|stats| stats.queue_size)
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-SEC-02 (SRD SEC-L2-02): the feed round trip over QUIC
// and TLS with the test validator: the relay's roster reaches the sink, the proxy's whole
// accounting comes first, a change follows within the coalescing window, and an unchanged
// accounting comes as a time-only report at the heartbeat.
#[tokio::test]
async fn reports_flow_whole_then_changes_then_heartbeats() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |_| {});
    let mut reader = read(client(trust, RELAY_TOKEN), Some(vec![endpoint(&proxy)]));

    match reader.next().await {
        Event::Roster(Some(replicas)) => {
            assert_eq!(replicas, BTreeSet::from([PROXY_ID.to_owned()]))
        }
        other => panic!("expected the roster first, got {other:?}"),
    }
    assert_eq!(reader.state().await, FeedState::Connected);
    let first = reader.report().await;
    assert_eq!(first.incarnation, Some((1_765_000_000_000 << 16) | 7));
    assert_eq!(first.sequence, 1);
    let models = first.models.expect("the first report is whole");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].model, "model-a");
    assert_eq!(queue(&models), Some(2));
    let observed = first.observed_at_unix_ms.unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    assert!(now.abs_diff(observed) < 5_000);

    // A change, signalled: a whole report soon, well before the heartbeat.
    proxy.load.set("model-a", 9, 5);
    let changed_at = tokio::time::Instant::now();
    proxy.server.load_changed();
    let models = reader.whole_report().await;
    assert_eq!(queue(&models), Some(9));
    assert!(changed_at.elapsed() < Duration::from_millis(190));

    // Nothing changes: time-only reports at the heartbeat.
    let heartbeat = reader.report().await;
    assert_eq!(heartbeat.models, None);
    assert!(heartbeat.sequence > 2);
    let stats = proxy.server.stats();
    assert_eq!((stats.accepted, stats.open_connections), (1, 1));
    assert!(stats.reports >= 2 && stats.heartbeats >= 1, "{stats:?}");

    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
    within(proxy.serving).await.unwrap();
}

// D-PXY-06 (SRD PXY-09, MDL-09): a draining replica reports every model draining over the feed.
#[tokio::test]
async fn a_draining_replica_reports_every_model_draining() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |_| {});
    proxy.load.set("model-b", 0, 0);
    let mut reader = read(client(trust, RELAY_TOKEN), Some(vec![endpoint(&proxy)]));
    let models = reader.whole_report().await;
    assert!(
        models
            .iter()
            .all(|model| model.status == Some(ModelStatus::Active))
    );
    proxy.server.set_draining(true);
    assert!(proxy.server.is_draining());
    let models = reader.whole_report().await;
    assert_eq!(models.len(), 2);
    assert!(
        models
            .iter()
            .all(|model| model.status == Some(ModelStatus::Draining))
    );
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

// D-PXY-15 (SRD PXY-07), D-SEC-05 (SRD PSA-10): only the configured relay account reads the feed:
// an unknown token and another identity's token are refused with a reason, never with the token,
// and the relay keeps retrying with backoff.
#[tokio::test]
async fn only_the_pools_relay_may_read_the_feed() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |_| {});
    for (token, expected) in [
        ("unknown-token", "feed token not accepted"),
        ("other-token", "team-a/pool-a is not this pool's relay"),
    ] {
        let mut reader = read(client(trust.clone(), token), Some(vec![endpoint(&proxy)]));
        match reader.state().await {
            FeedState::Refused { reason } => {
                assert!(reason.contains(expected), "{reason}");
                assert!(
                    !reason.contains(token),
                    "the reason never carries the token"
                );
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        // It retries.
        assert!(matches!(reader.state().await, FeedState::Refused { .. }));
        reader.shutdown.cancel();
        within(reader.running).await.unwrap();
    }
    let stats = proxy.server.stats();
    assert_eq!(stats.accepted, 0);
    assert!(stats.refused >= 4, "{stats:?}");
    proxy.shutdown.cancel();
}

// D-PRL-09 (SRD PRL-04), D-PXY-15 (SRD PXY-07): a proxy that answers as another replica than the
// roster names is not read; a proxy that leaves the roster is no longer dialed, and an unknown
// roster stays unknown.
#[tokio::test]
async fn the_roster_decides_who_is_read() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |_| {});
    let mut reader = read(client(trust, RELAY_TOKEN), None);
    match reader.next().await {
        Event::Roster(None) => {}
        other => panic!("expected an unknown roster, got {other:?}"),
    }

    // Listed under another replica ID: the identity check fails.
    let wrong = ProxyEndpoint::new("proxy-uid-9", proxy.addr.to_string(), SERVER_NAME);
    reader.roster.send_replace(Some(vec![wrong]));
    loop {
        match reader.next().await {
            Event::State(replica_id, FeedState::Failed { error }) => {
                assert_eq!(replica_id, "proxy-uid-9");
                assert!(error.contains("answered as replica"), "{error}");
                break;
            }
            Event::Report(..) => panic!("a mismatched proxy is not read"),
            _ => {}
        }
    }

    // Listed correctly: read. Then removed: the roster says so and the feed ends.
    reader.roster.send_replace(Some(vec![endpoint(&proxy)]));
    reader.whole_report().await;
    reader.roster.send_replace(Some(Vec::new()));
    loop {
        if let Event::Roster(Some(replicas)) = reader.next().await
            && replicas.is_empty()
        {
            break;
        }
    }
    let open = || proxy.server.stats().open_connections;
    let started = tokio::time::Instant::now();
    while open() != 0 {
        assert!(started.elapsed() < WAIT, "the proxy's connection ended");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

/// An unsigned JWT that expires at `exp` (the feed reads `exp` only).
fn jwt(exp: SystemTime) -> String {
    let encode = |value: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(value);
    let exp = exp.duration_since(UNIX_EPOCH).unwrap().as_secs();
    format!(
        "{}.{}.signature",
        encode(r#"{"alg":"none"}"#),
        encode(&format!(r#"{{"exp":{exp}}}"#))
    )
}

// D-PXY-15 (SRD PXY-07), D-SEC-03 (SRD PSA-06): a connection lasts only as long as the relay's
// token. The proxy closes it at the token's expiry and the relay redials at once with the token
// its file holds by then, so reports keep flowing; a token already expired is refused, so a relay
// whose token was not rotated backs off rather than redialing in a loop.
#[tokio::test]
async fn the_feed_ends_with_the_token_and_the_relay_redials() {
    let (tls, trust) = certificate();
    let short = jwt(SystemTime::now() + Duration::from_secs(2));
    let long = jwt(SystemTime::now() + Duration::from_secs(3_600));
    let validator = StaticTokenValidator::new()
        .with_token(short.clone(), relay_account())
        .with_token(long.clone(), relay_account());
    let proxy = proxy_with(tls, validator, |_| {});
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("token");
    std::fs::write(&path, &short).unwrap();
    let mut config = client(trust.clone(), RELAY_TOKEN).config().clone();
    config.token = TokenProvider::File(path.clone());
    let mut reader = read(
        FeedClient::new(config).unwrap(),
        Some(vec![endpoint(&proxy)]),
    );
    assert_eq!(reader.state().await, FeedState::Connected);
    // The kubelet rotates the file before the old token expires.
    std::fs::write(&path, &long).unwrap();
    assert_eq!(reader.state().await, FeedState::Connected);
    assert_eq!(proxy.server.stats().token_expiries, 1);
    reader.whole_report().await;
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();

    proxy.shutdown.cancel();

    // A token that has expired already is refused at the open.
    let (tls, trust) = certificate();
    let expired = jwt(SystemTime::now() - Duration::from_secs(60));
    let proxy = proxy_with(
        tls,
        StaticTokenValidator::new().with_token(expired.clone(), relay_account()),
        |_| {},
    );
    let mut reader = read(client(trust, &expired), Some(vec![endpoint(&proxy)]));
    match reader.state().await {
        FeedState::Refused { reason } => assert!(reason.contains("expired"), "{reason}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): the relay verifies the proxy's certificate: a proxy whose
// certificate the relay does not trust is never read.
#[tokio::test]
async fn an_untrusted_proxy_certificate_is_not_read() {
    let (tls, _) = certificate();
    let (_, other_trust) = certificate();
    let proxy = proxy_with(tls, validator(), |_| {});
    let mut reader = read(
        client(other_trust, RELAY_TOKEN),
        Some(vec![endpoint(&proxy)]),
    );
    match reader.state().await {
        FeedState::Failed { error } => assert!(error.contains("QUIC connection failed"), "{error}"),
        other => panic!("expected a failure, got {other:?}"),
    }
    assert_eq!(proxy.server.stats().accepted, 0);
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

// D-PXY-13 (SRD PXY-12, PRC-03): building the server and the client opens nothing, and invalid
// configurations fail at build time.
#[test]
fn building_validates_and_opens_nothing() {
    let (tls, trust) = certificate();
    let config = |configure: fn(&mut FeedServerConfig)| {
        let mut config = FeedServerConfig::new(
            "127.0.0.1:0".parse().unwrap(),
            tls.clone(),
            relay_account(),
            PROXY_ID,
            1,
        );
        configure(&mut config);
        FeedServer::new(config, Arc::new(validator()), Arc::new(TestLoad::default()))
    };
    assert!(config(|_| {}).is_ok());
    assert!(config(|config| config.replica_id.clear()).is_err());
    assert!(config(|config| config.incarnation = 0).is_err());
    assert!(config(|config| config.coalesce = config.heartbeat).is_err());
    assert!(config(|config| config.max_connections = 0).is_err());
    assert!(FeedServerTls::from_pem(b"", b"").is_err());

    let mut client_config =
        FeedClientConfig::new("", TokenProvider::Static(RELAY_TOKEN.to_owned()), trust);
    assert!(FeedClient::new(client_config.clone()).is_err());
    client_config.relay_replica_id = "relay-uid-1".to_owned();
    assert!(FeedClient::new(client_config).is_ok());
}

// D-PXY-06 (SRD PXY-09, MDL-09), D-PXY-15 (SRD PXY-07, PRL-10): the proxy learns that its draining
// report left: `await_reported` returns once every relay connection wrote a report that reflects
// the drain, and at once without connections.
#[tokio::test]
async fn await_reported_resolves_once_the_report_left() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |config| {
        config.coalesce = Duration::from_millis(100);
        config.heartbeat = Duration::from_secs(30);
    });
    assert!(
        proxy.server.await_reported(Duration::from_millis(10)).await,
        "no relay connection: nothing to wait for"
    );
    let mut reader = read(client(trust, RELAY_TOKEN), Some(vec![endpoint(&proxy)]));
    reader.whole_report().await;

    proxy.server.set_draining(true);
    let started = tokio::time::Instant::now();
    assert!(proxy.server.await_reported(Duration::from_secs(5)).await);
    let models = reader.whole_report().await;
    assert!(
        models
            .iter()
            .all(|model| model.status == Some(ModelStatus::Draining)),
        "the report it waited for is the draining one"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
    // Nothing changed since: it returns at once.
    assert!(proxy.server.await_reported(Duration::from_millis(50)).await);

    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

/// A QUIC connection to the feed port that completes the TLS handshake and sends nothing.
async fn silent_peer(
    addr: std::net::SocketAddr,
    trust: &TlsTrust,
) -> (quinn::Endpoint, quinn::Connection) {
    let quic = crate::client::build_quic_client_config_with_alpn(
        trust,
        &crate::client::QuicTransportSettings::default(),
        vec![FEED_ALPN.to_vec()],
    )
    .unwrap();
    let endpoint = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    let connection = within(
        endpoint
            .connect_with(quic, addr, SERVER_NAME)
            .unwrap()
            .into_future(),
    )
    .await
    .unwrap();
    (endpoint, connection)
}

// D-SG-17 (SRD SEC-L2-08), D-PXY-15 (SRD PXY-07): peers that cannot authenticate hold only pending
// slots, never the relay's: with one relay slot, silent peers do not lock the relay out, and a
// second authenticated relay is refused with a reason. A silent peer is dropped at the open
// timeout.
#[tokio::test]
async fn unauthenticated_peers_cannot_lock_out_the_relay() {
    let (tls, trust) = certificate();
    let proxy = proxy_with(tls, validator(), |config| {
        config.max_connections = 1;
        config.max_pending_opens = 4;
        config.open_timeout = Duration::from_millis(500);
    });
    let mut silent = Vec::new();
    for _ in 0..3 {
        silent.push(silent_peer(proxy.addr, &trust).await);
    }
    let mut reader = read(
        client(trust.clone(), RELAY_TOKEN),
        Some(vec![endpoint(&proxy)]),
    );
    assert_eq!(reader.state().await, FeedState::Connected);
    reader.whole_report().await;

    // A second relay replica (same account) finds the one relay slot taken.
    let mut second = read(client(trust, RELAY_TOKEN), Some(vec![endpoint(&proxy)]));
    match second.state().await {
        FeedState::Refused { reason } => {
            assert!(reason.contains("too many relay connections"), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // The silent peers were dropped at the open timeout.
    for (_, connection) in &silent {
        within(connection.closed()).await;
    }
    second.shutdown.cancel();
    within(second.running).await.unwrap();
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): the feed token never goes to an unverified peer by default:
// insecure trust is refused unless the development flag is set.
#[test]
fn insecure_trust_needs_the_development_flag() {
    let mut config = FeedClientConfig::new(
        "relay-uid-1",
        TokenProvider::Static(RELAY_TOKEN.to_owned()),
        TlsTrust::InsecureSkipVerify,
    );
    match FeedClient::new(config.clone()) {
        Err(FeedError::Config(message)) => assert!(message.contains("allow_insecure_trust")),
        other => panic!("expected a configuration error, got {other:?}"),
    }
    config.allow_insecure_trust = true;
    assert!(FeedClient::new(config).is_ok());
}

// D-PXY-15 (SRD PXY-07): a validated token whose `exp` is too far away to represent is read as no
// expiry, never a panic in the connection's task.
#[tokio::test]
async fn a_far_token_expiry_is_no_expiry() {
    let (tls, trust) = certificate();
    let far = jwt(UNIX_EPOCH + Duration::from_secs(1_000_000_000_000_000));
    let proxy = proxy_with(
        tls,
        StaticTokenValidator::new().with_token(far.clone(), relay_account()),
        |_| {},
    );
    let mut reader = read(client(trust, &far), Some(vec![endpoint(&proxy)]));
    assert_eq!(reader.state().await, FeedState::Connected);
    reader.whole_report().await;
    assert_eq!(reader.report().await.models, None, "a heartbeat follows");
    reader.shutdown.cancel();
    within(reader.running).await.unwrap();
    proxy.shutdown.cancel();
}
