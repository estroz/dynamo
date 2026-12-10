// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The WatchStargates v2 follower: watch the environment seed, keep the list through outages
//! (SDD 3.7, D-DSC-02, D-DSC-03, D-DSC-04, D-DSC-06; SDD 4.7, D-SEC-03).
//!
//! Ported from nvcf `crates/stargate/src/control_plane/replica_follower.rs` (`follow`,
//! `WatchClient::open`), the same loop Stargate runs on other regions' seeds: a 5 s bound on
//! opening a stream (connection, token, response headers); silence for three heartbeats means
//! unavailable; jittered backoff from 1 s to 30 s, reset only once a stream stayed up for a
//! heartbeat; a bearer token re-read on every connection; a 4 MiB bound on one list. Pylon's
//! follower (`pylon-lib/src/registration/discovery.rs`) is where the v1 fallback comes from:
//! follow `watch_stargate_urls` too. Changed from Pylon: an outage keeps the source's last set
//! instead of dropping it (D-DSC-04).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rustls::pki_types::CertificateDer;
use rustls::pki_types::pem::PemObject;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tonic::Code;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, ClientTlsConfig, Endpoint};
use tracing::{debug, info, warn};

use crate::auth::TokenProvider;
use crate::client::{Backoff, BackoffConfig};
use crate::control::{SEED_IDENTITY_MAY_NOT_READ, SEED_TOKEN_NOT_ACCEPTED};
use crate::discovery::DiscoveryError;
use crate::discovery::list::{Replica, ReplicaList, V2Applied, WATCH_STARGATES_VERSION};
use crate::discovery::pb::stargate_control_plane_client::StargateControlPlaneClient;
use crate::discovery::pb::{WatchStargatesRequest, WatchStargatesResponse, WatchStargatesScope};

/// Default heartbeat of Stargate's lists (`--watch-heartbeat-ms`, 5 s).
pub const DEFAULT_HEARTBEAT: Duration = Duration::from_secs(5);
/// Default bound on a silent stream: three heartbeats.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
/// Default bound on opening a stream: connection, token and response headers.
pub const DEFAULT_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
/// Default bound on one encoded list, enforced before decoding.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
/// Default bound on the replicas taken per region from one list (Stargate's per-source bound).
pub const DEFAULT_MAX_REPLICAS: usize = 1024;
/// Most URLs followed behind a v1 server, the seed included.
pub const MAX_V1_SOURCES: usize = 32;
/// Longest server message kept in a reason (the rest is cut).
const MAX_REASON_CHARS: usize = 256;

// D-SEC-02 (SRD SEC-L2-02, PSA-01): how the seed's certificate is verified.
/// Trust for an `https` seed. An `http` seed uses no TLS (development, or inside the cluster
/// network): the token then travels in plaintext, which is logged once as a warning.
#[derive(Clone, Default)]
pub enum SeedTrust {
    /// The platform's trusted roots, as Stargate's own outbound watches use by default.
    #[default]
    Platform,
    /// Only these trust anchors, for example the L2 private CA bundle (D-SEC-02).
    Roots(Vec<CertificateDer<'static>>),
}

impl fmt::Debug for SeedTrust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Platform => f.write_str("Platform"),
            Self::Roots(roots) => write!(f, "Roots({} certificates)", roots.len()),
        }
    }
}

impl SeedTrust {
    /// Trust anchors from a PEM bundle (every `CERTIFICATE` section). Fails when the bundle holds
    /// no certificate or a section does not parse.
    pub fn from_pem(pem: &[u8]) -> Result<Self, DiscoveryError> {
        let roots = CertificateDer::pem_slice_iter(pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                DiscoveryError::Config(format!("failed to parse the seed's trust bundle: {error}"))
            })?;
        if roots.is_empty() {
            return Err(DiscoveryError::Config(
                "the seed's trust bundle contains no certificates".to_owned(),
            ));
        }
        Ok(Self::Roots(roots))
    }

    fn tls_config(&self) -> ClientTlsConfig {
        match self {
            Self::Platform => ClientTlsConfig::new().with_native_roots(),
            Self::Roots(roots) => ClientTlsConfig::new().ca_certificates(
                roots
                    .iter()
                    .map(|der| Certificate::from_pem(pem_certificate(der.as_ref()))),
            ),
        }
    }
}

/// One DER certificate as PEM (tonic takes trust anchors as PEM).
fn pem_certificate(der: &[u8]) -> Vec<u8> {
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(der);
    let mut pem = String::from("-----BEGIN CERTIFICATE-----\n");
    for line in encoded.as_bytes().chunks(64) {
        pem.push_str(std::str::from_utf8(line).expect("base64 is ASCII"));
        pem.push('\n');
    }
    pem.push_str("-----END CERTIFICATE-----\n");
    pem.into_bytes()
}

// D-DSC-02 (SRD DSC-02): one seed per L2 environment, from the pool's environment configuration.
/// How a pool proxy follows the replica list.
#[derive(Debug, Clone)]
pub struct DiscoveryConfig {
    /// The environment's seed: `https://host[:port]` (or `http://` for development) of the
    /// regional Stargate gRPC ingresses (stargate-k8s-router, or a region's Stargate Service).
    /// One per environment, never per pool (D-DSC-02).
    pub seed: String,
    /// The pool's token, presented as `authorization: Bearer` and read again for every
    /// connection, so a rotated projected token is used (D-SEC-03). The same provider as the
    /// tunnel client's. `None` only against a Stargate that serves the list without a token.
    pub token: Option<TokenProvider>,
    /// How an `https` seed's certificate is verified.
    pub trust: SeedTrust,
    /// Stargate's list heartbeat (`--watch-heartbeat-ms`). A stream that stayed up this long
    /// resets the backoff. Default 5 s.
    pub heartbeat: Duration,
    /// Silence after which the seed counts as unavailable: three heartbeats. Default 15 s.
    pub idle_timeout: Duration,
    /// Bound on opening a stream: connection, token and response headers. Default 5 s.
    pub open_timeout: Duration,
    /// Reconnect backoff: jittered, from `initial` (1 s) doubling to `max` (30 s). Its
    /// `reset_after` is not used: the schedule resets once a stream stayed up for
    /// [`Self::heartbeat`].
    pub backoff: BackoffConfig,
    /// Largest encoded list accepted, checked before decoding. Default 4 MiB.
    pub max_message_bytes: usize,
    /// Most replicas taken per region from one list, Stargate's bound per source (1024). A
    /// region listed with more is truncated: the entries over the bound are ignored and the
    /// region removes none of its previous entries, live source or not (D-DSC-04). For a v1
    /// source, the bound applies to its whole answer.
    pub max_replicas: usize,
    /// The QUIC ingress (`host:port`, normally the regional stargate-k8s-router) to dial for
    /// replicas listed by a v1 server, which lists no ingress address; the replica's advertised
    /// host is presented as SNI. `None`: such replicas are listed but not dialed.
    pub v1_ingress_address: Option<String>,
}

impl DiscoveryConfig {
    /// A follower of `seed` with the defaults above and no token.
    pub fn new(seed: impl Into<String>) -> Self {
        Self {
            seed: seed.into(),
            token: None,
            trust: SeedTrust::Platform,
            heartbeat: DEFAULT_HEARTBEAT,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            open_timeout: DEFAULT_OPEN_TIMEOUT,
            backoff: BackoffConfig::default(),
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            max_replicas: DEFAULT_MAX_REPLICAS,
            v1_ingress_address: None,
        }
    }

    /// Checks the seed URL (`http` or `https` with a host), that every bound is non-zero, and
    /// that the backoff's `initial` does not exceed its `max`.
    pub fn validate(&self) -> Result<(), DiscoveryError> {
        seed_url(&self.seed)?;
        let zero = [
            ("heartbeat", self.heartbeat.is_zero()),
            ("idle_timeout", self.idle_timeout.is_zero()),
            ("open_timeout", self.open_timeout.is_zero()),
            ("backoff.initial", self.backoff.initial.is_zero()),
            ("max_message_bytes", self.max_message_bytes == 0),
            ("max_replicas", self.max_replicas == 0),
        ];
        if let Some((name, _)) = zero.iter().find(|(_, zero)| *zero) {
            return Err(DiscoveryError::Config(format!("{name} must be non-zero")));
        }
        if self.backoff.initial > self.backoff.max {
            return Err(DiscoveryError::Config(
                "backoff.initial must not exceed backoff.max".to_owned(),
            ));
        }
        if let Some(ingress) = &self.v1_ingress_address {
            crate::client::ReplicaTarget::from_dial_addr(ingress.clone())
                .validate()
                .map_err(|error| DiscoveryError::Config(format!("v1_ingress_address: {error}")))?;
        }
        Ok(())
    }
}

// D-SEC-02 (SRD SEC-L2-02): the scheme decides TLS, so it is compared in one case everywhere.
/// `url` trimmed, with its scheme in lower case, when it is `http://` or `https://` (any case)
/// with a host. The connection uses TLS exactly when the returned URL starts with `https://`,
/// so an `HTTPS://` seed is dialed with TLS, not refused at connect time.
fn seed_url(url: &str) -> Result<String, DiscoveryError> {
    let url = url.trim();
    let parsed: http::Uri = url
        .parse()
        .map_err(|_| DiscoveryError::Config(format!("seed {url:?} is not a URL")))?;
    let scheme = match parsed.scheme_str() {
        Some(scheme) if scheme.eq_ignore_ascii_case("http") => "http",
        Some(scheme) if scheme.eq_ignore_ascii_case("https") => "https",
        _ => "",
    };
    if scheme.is_empty() || parsed.host().is_none_or(str::is_empty) {
        return Err(DiscoveryError::Config(format!(
            "seed {url:?} must be http:// or https:// with a host"
        )));
    }
    // The URL starts with its scheme (ASCII), so the rest follows at the same offset.
    Ok(format!("{scheme}{}", &url[scheme.len()..]))
}

/// Where the follower stands, published on [`Discovery::status_watch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryStatus {
    /// [`Discovery::run`] has not started.
    Idle,
    /// Opening a stream to the seed; `attempt` counts consecutive attempts, from 1.
    Connecting { attempt: u32 },
    /// The stream is up and its last answer was applied. `version` is 2 from a v2 server and 0
    /// from a v1 server.
    Live { version: u32 },
    /// The seed cannot be read: an error, the end of the stream, or silence. The last list and
    /// every tunnel stay (D-DSC-04); the next attempt starts after `retry_in`. `attempt` counts
    /// consecutive failures, this one included; a stream that stayed up for a heartbeat starts
    /// the count over.
    Unavailable {
        attempt: u32,
        retry_in: Duration,
        reason: String,
    },
    /// Stargate refused this pool: `PERMISSION_DENIED` (the identity holds no right in the
    /// issuer registry), `INVALID_ARGUMENT` or `UNIMPLEMENTED` (the seed does not serve this
    /// request). A configuration error; the last list stays, and it is retried with backoff in
    /// case the configuration is fixed.
    Refused {
        attempt: u32,
        retry_in: Duration,
        reason: String,
    },
    /// [`Discovery::run`] returned.
    Stopped,
}

/// Notifications of changes to the [`ReplicaList`].
#[derive(Debug, Clone)]
pub struct ReplicaListWatch {
    receiver: watch::Receiver<ReplicaList>,
    /// The follower's status, for a [`crate::discovery::TunnelSet`] that reports the seed's
    /// credential refusals.
    status: watch::Receiver<DiscoveryStatus>,
}

impl ReplicaListWatch {
    /// The current list.
    pub fn current(&self) -> ReplicaList {
        self.receiver.borrow().clone()
    }

    /// Waits until the list changed since the last call (or since subscribing), then returns
    /// it. `None` once the [`Discovery`] it came from is dropped.
    pub async fn changed(&mut self) -> Option<ReplicaList> {
        self.receiver.changed().await.ok()?;
        Some(self.receiver.borrow_and_update().clone())
    }

    pub(crate) fn mark_changed(&mut self) {
        self.receiver.mark_changed();
    }

    pub(crate) fn borrow_and_update(&mut self) -> ReplicaList {
        self.receiver.borrow_and_update().clone()
    }

    /// The follower's status, from the [`Discovery`] this watch came from.
    pub(crate) fn status(&self) -> watch::Receiver<DiscoveryStatus> {
        self.status.clone()
    }
}

struct Inner {
    config: DiscoveryConfig,
    seed: String,
    list: watch::Sender<ReplicaList>,
    status: watch::Sender<DiscoveryStatus>,
    warned_plaintext: AtomicBool,
}

// D-DSC-03 (SRD PRL-05, RES-07), D-DSC-04 (SRD DSC-09, RES-03): the pool-side follower.
/// Follows the environment's replica list from its seed.
///
/// Build it with [`Self::new`], hand [`Self::subscribe`] to a
/// [`crate::discovery::TunnelSet`], and call [`Self::run`]. Building it starts nothing
/// (D-PXY-13). Cheap to clone; clones share the list and the status.
#[derive(Clone)]
pub struct Discovery {
    inner: Arc<Inner>,
}

impl fmt::Debug for Discovery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Discovery")
            .field("seed", &self.inner.seed)
            .field("status", &*self.inner.status.borrow())
            .field("replicas", &self.inner.list.borrow().len())
            .finish_non_exhaustive()
    }
}

/// What a source follower reports to [`Discovery::run`].
#[derive(Debug)]
enum SourceEvent {
    Connecting {
        attempt: u32,
    },
    List(WatchStargatesResponse),
    Unavailable {
        attempt: u32,
        retry_in: Duration,
        reason: String,
        refused: bool,
    },
}

/// Why a stream ended or could not open.
struct Failure {
    reason: String,
    /// A configuration error rather than an outage.
    refused: bool,
}

impl Failure {
    fn outage(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            refused: false,
        }
    }

    // D-DSC-04 (SRD DSC-09, RES-03): the contract's error codes ("What a Reader Must Do", 5).
    /// UNAUTHENTICATED: the next connection reads the token again. PERMISSION_DENIED: the
    /// identity is not allowed to read the list. INVALID_ARGUMENT and UNIMPLEMENTED: the seed
    /// does not take this request. RESOURCE_EXHAUSTED, UNAVAILABLE and the rest: back off.
    fn from_status(status: &tonic::Status) -> Self {
        let message: String = status.message().chars().take(MAX_REASON_CHARS).collect();
        let (refused, what) = match status.code() {
            Code::Unauthenticated => (false, SEED_TOKEN_NOT_ACCEPTED),
            Code::PermissionDenied => (true, SEED_IDENTITY_MAY_NOT_READ),
            Code::InvalidArgument => (true, "the seed refused the WatchStargates v2 request"),
            Code::Unimplemented => (true, "the seed does not serve WatchStargates"),
            Code::ResourceExhausted => (false, "the seed is at its stream limit"),
            Code::Unavailable => (false, "the seed is unavailable"),
            _ => (false, "the stream failed"),
        };
        Self {
            reason: format!("{what} ({:?}: {message})", status.code()),
            refused,
        }
    }
}

impl Discovery {
    /// A follower of `config.seed`. Fails when the configuration is invalid
    /// ([`DiscoveryConfig::validate`]). Opens nothing until [`Self::run`].
    pub fn new(config: DiscoveryConfig) -> Result<Self, DiscoveryError> {
        config.validate()?;
        let seed = seed_url(&config.seed)?;
        Ok(Self {
            inner: Arc::new(Inner {
                config,
                seed,
                list: watch::Sender::new(ReplicaList::default()),
                status: watch::Sender::new(DiscoveryStatus::Idle),
                warned_plaintext: AtomicBool::new(false),
            }),
        })
    }

    /// The current list.
    pub fn list(&self) -> ReplicaList {
        self.inner.list.borrow().clone()
    }

    /// Notifications of list changes, for a [`crate::discovery::TunnelSet`].
    pub fn subscribe(&self) -> ReplicaListWatch {
        ReplicaListWatch {
            receiver: self.inner.list.subscribe(),
            status: self.inner.status.subscribe(),
        }
    }

    /// Where the follower stands.
    pub fn status(&self) -> DiscoveryStatus {
        self.inner.status.borrow().clone()
    }

    /// Notifications of status changes.
    pub fn status_watch(&self) -> watch::Receiver<DiscoveryStatus> {
        self.inner.status.subscribe()
    }

    // D-DSC-03 (SRD PRL-05, RES-07), D-DSC-04 (SRD DSC-09, RES-03), D-DSC-06 (SRD DSC-13):
    // follow the seed with a v2 request; fall back to v1 behaviour behind a v1 server.
    /// Follows the seed until `shutdown` is cancelled.
    ///
    /// Sends `WatchStargates { version: 2, scope: ENVIRONMENT }` and applies every answer by
    /// the reader rule ([`ReplicaList`]). An error, the end of the stream, or silence for
    /// [`DiscoveryConfig::idle_timeout`] makes the seed unavailable: the list stays as it is
    /// (nothing expires, D-DSC-04) and the stream is opened again after a jittered backoff.
    ///
    /// A server that answers version 0 is a v1 server: its replicas are taken as serving, and
    /// the `watch_stargate_urls` it hands out are followed too (with v1 requests, up to
    /// [`MAX_V1_SOURCES`] sources), each source's last set kept through its outages. Once the
    /// seed answered v2, a later v1 answer changes nothing: v2 IDs are region-qualified and v1
    /// IDs bare, so mixing them would dial a replica twice (Stargate's rule for its own sources).
    pub async fn run(&self, shutdown: CancellationToken) {
        let (events, mut received) = mpsc::channel::<(String, SourceEvent)>(64);
        let mut followers = JoinSet::new();
        let seed = self.inner.seed.clone();
        let v2_request = WatchStargatesRequest {
            version: WATCH_STARGATES_VERSION,
            scope: WatchStargatesScope::Environment as i32,
        };
        let start = |followers: &mut JoinSet<()>, url, request, stop| {
            let source = follow(self.inner.clone(), url, request, events.clone(), stop);
            followers.spawn(source);
        };
        start(
            &mut followers,
            seed.clone(),
            v2_request,
            shutdown.child_token(),
        );
        let mut v1 = V1Sources::default();
        let mut notes = Notes::default();
        loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                Some((source, event)) = received.recv() => {
                    let started = self.on_event(&source, event, &mut v1, &mut notes);
                    for (url, stop) in started {
                        start(&mut followers, url, WatchStargatesRequest::default(), stop);
                    }
                }
                Some(_) = followers.join_next(), if !followers.is_empty() => {}
            }
        }
        v1.stop_all();
        followers.shutdown().await;
        self.inner.status.send_replace(DiscoveryStatus::Stopped);
    }

    /// Applies one source's event; returns the v1 followers to start.
    fn on_event(
        &self,
        source: &str,
        event: SourceEvent,
        v1: &mut V1Sources,
        notes: &mut Notes,
    ) -> Vec<(String, CancellationToken)> {
        let seed = &self.inner.seed;
        if source == seed {
            self.on_seed_event(event, v1, notes);
        } else if let SourceEvent::List(response) = event
            && v1.followers.contains_key(source)
        {
            // A source a v1 server handed out (D-DSC-06): its list replaces its set.
            let set = self.v1_set(&response, v1.lists.get(source));
            v1.lists.insert(source.to_owned(), set);
            v1.urls.insert(
                source.to_owned(),
                normalized_urls(&response.watch_stargate_urls),
            );
        }
        let started = v1.reconcile(seed);
        if v1.active {
            self.inner.list.send_if_modified(|list| {
                let before = list.clone();
                list.set_v1(v1.lists.values());
                *list != before
            });
        }
        started
    }

    /// A v1 source's set from its answer: at most `max_replicas` entries. An answer over the
    /// bound removes nothing from the source's `previous` set (D-DSC-04).
    fn v1_set(
        &self,
        response: &WatchStargatesResponse,
        previous: Option<&Vec<Replica>>,
    ) -> Vec<Replica> {
        let ingress = self.inner.config.v1_ingress_address.as_deref();
        let max = self.inner.config.max_replicas;
        let mut set: Vec<Replica> = response
            .stargates
            .iter()
            .filter_map(|info| Replica::from_v1(info.clone(), ingress))
            .collect();
        if set.len() > max {
            set.truncate(max);
            for kept in previous.into_iter().flatten() {
                if !set.iter().any(|replica| replica.key == kept.key) {
                    set.push(kept.clone());
                }
            }
        }
        set
    }

    /// Logs what an answer left out, once per change.
    fn note_applied(&self, applied: &V2Applied, notes: &mut Notes) {
        if applied.without_id > 0 && !std::mem::replace(&mut notes.without_id, true) {
            warn!(
                seed = %self.inner.seed,
                entries = applied.without_id,
                "replica list entries without an ID are ignored"
            );
        }
        if applied.truncated != notes.truncated {
            if !applied.truncated.is_empty() {
                warn!(
                    seed = %self.inner.seed,
                    regions = ?applied.truncated,
                    max_replicas = self.inner.config.max_replicas,
                    "regions list more replicas than the bound; their entries over it are \
                     ignored and none of their replicas is removed"
                );
            }
            notes.truncated = applied.truncated.clone();
        }
    }

    fn on_seed_event(&self, event: SourceEvent, v1: &mut V1Sources, notes: &mut Notes) {
        let status = match event {
            SourceEvent::Connecting { attempt } => DiscoveryStatus::Connecting { attempt },
            SourceEvent::Unavailable {
                attempt,
                retry_in,
                reason,
                refused,
            } => {
                if refused {
                    DiscoveryStatus::Refused {
                        attempt,
                        retry_in,
                        reason,
                    }
                } else {
                    DiscoveryStatus::Unavailable {
                        attempt,
                        retry_in,
                        reason,
                    }
                }
            }
            SourceEvent::List(response) if response.version >= WATCH_STARGATES_VERSION => {
                if v1.active {
                    info!(
                        seed = %self.inner.seed,
                        "the seed answers WatchStargates v2; leaving the v1 fallback"
                    );
                    v1.leave();
                }
                let max = self.inner.config.max_replicas;
                let mut applied = None;
                self.inner.list.send_if_modified(|list| {
                    let before = list.clone();
                    applied = Some(list.apply_v2(response, max));
                    *list != before
                });
                if let Some(applied) = applied {
                    self.note_applied(&applied, notes);
                }
                DiscoveryStatus::Live {
                    version: WATCH_STARGATES_VERSION,
                }
            }
            SourceEvent::List(response) => {
                if self.inner.list.borrow().version() == Some(WATCH_STARGATES_VERSION) {
                    if !std::mem::replace(&mut notes.v1_after_v2, true) {
                        warn!(
                            seed = %self.inner.seed,
                            "the seed answered WatchStargates v1 after v2; keeping the v2 list"
                        );
                    }
                } else {
                    if !v1.active {
                        warn!(
                            seed = %self.inner.seed,
                            "the seed is a WatchStargates v1 server; following its v1 list"
                        );
                    }
                    v1.active = true;
                    let set = self.v1_set(&response, v1.lists.get(&self.inner.seed));
                    v1.lists.insert(self.inner.seed.clone(), set);
                    v1.urls.insert(
                        self.inner.seed.clone(),
                        normalized_urls(&response.watch_stargate_urls),
                    );
                }
                DiscoveryStatus::Live { version: 0 }
            }
        };
        // Every list repeats `Live`: notify watchers of changes only.
        self.inner.status.send_if_modified(|current| {
            let changed = *current != status;
            *current = status;
            changed
        });
    }
}

fn normalized_urls(urls: &[String]) -> BTreeSet<String> {
    urls.iter()
        .filter_map(|url| match seed_url(url) {
            Ok(url) => Some(url),
            Err(error) => {
                warn!(%error, "ignoring a WatchStargates URL a v1 server handed out");
                None
            }
        })
        .collect()
}

/// What [`Discovery::run`] has logged once already.
#[derive(Default)]
struct Notes {
    /// The seed answered v1 after v2.
    v1_after_v2: bool,
    /// An answer listed entries without an ID.
    without_id: bool,
    /// The regions the last v2 answer listed over the bound.
    truncated: BTreeSet<String>,
}

/// The sources followed behind a v1 seed (D-DSC-06): the seed and, recursively, the URLs the
/// sources hand out.
#[derive(Default)]
struct V1Sources {
    /// The seed answered version 0 (and never version 2).
    active: bool,
    /// Each source's last set, kept through its outages.
    lists: BTreeMap<String, Vec<Replica>>,
    /// Each source's last `watch_stargate_urls`.
    urls: BTreeMap<String, BTreeSet<String>>,
    /// Followers of the URLs, by URL.
    followers: BTreeMap<String, CancellationToken>,
}

impl V1Sources {
    /// Starts following URLs newly reachable from the seed and stops those no longer reachable
    /// (their sets go: a live source stopped listing them). Returns the followers to start.
    fn reconcile(&mut self, seed: &str) -> Vec<(String, CancellationToken)> {
        if !self.active {
            return Vec::new();
        }
        let mut wanted = BTreeSet::new();
        let mut pending = vec![seed.to_owned()];
        while let Some(source) = pending.pop() {
            for url in self.urls.get(&source).into_iter().flatten() {
                if url != seed && wanted.len() + 1 < MAX_V1_SOURCES && wanted.insert(url.clone()) {
                    pending.push(url.clone());
                }
            }
        }
        self.followers.retain(|url, stop| {
            let keep = wanted.contains(url);
            if !keep {
                stop.cancel();
            }
            keep
        });
        self.lists
            .retain(|source, _| source == seed || wanted.contains(source));
        self.urls
            .retain(|source, _| source == seed || wanted.contains(source));
        let mut started = Vec::new();
        for url in wanted {
            if !self.followers.contains_key(&url) {
                let stop = CancellationToken::new();
                self.followers.insert(url.clone(), stop.clone());
                started.push((url, stop));
            }
        }
        started
    }

    fn stop_all(&mut self) {
        for stop in self.followers.values() {
            stop.cancel();
        }
        self.followers.clear();
    }

    fn leave(&mut self) {
        self.stop_all();
        *self = Self::default();
    }
}

// D-DSC-03 (SRD RES-07), D-DSC-04 (SRD DSC-09, RES-03): one source, followed until `stop`.
/// Follows `url`: opens the stream, forwards every list, and after any failure reports the
/// source unavailable and retries after a jittered backoff, reset only once a stream stayed up
/// for a heartbeat (so a source that answers once and closes is not redialed every second).
async fn follow(
    inner: Arc<Inner>,
    url: String,
    request: WatchStargatesRequest,
    events: mpsc::Sender<(String, SourceEvent)>,
    stop: CancellationToken,
) {
    let config = &inner.config;
    let mut backoff = Backoff::new(config.backoff.clone());
    let mut reachable: Option<bool> = None;
    let send = |event| {
        let events = events.clone();
        let url = url.clone();
        async move { events.send((url, event)).await.is_ok() }
    };
    loop {
        let attempt = backoff.failures() + 1;
        if !send(SourceEvent::Connecting { attempt }).await {
            return;
        }
        let failure = tokio::select! {
            () = stop.cancelled() => return,
            failure = async {
                let mut stream = match tokio::time::timeout(
                    config.open_timeout,
                    open(&inner, &url, request),
                )
                .await
                {
                    Ok(Ok(stream)) => stream,
                    Ok(Err(failure)) => return Some(failure),
                    Err(_) => return Some(Failure::outage("no answer within the open timeout")),
                };
                // Up from here: connecting, the token and the response headers do not count.
                let opened_at = Instant::now();
                loop {
                    match tokio::time::timeout(config.idle_timeout, stream.message()).await {
                        Ok(Ok(Some(list))) => {
                            if opened_at.elapsed() >= config.heartbeat {
                                backoff.reset();
                            }
                            if reachable != Some(true) {
                                info!(
                                    source = %url,
                                    version = list.version,
                                    "WatchStargates source is reachable"
                                );
                                reachable = Some(true);
                            }
                            if !send(SourceEvent::List(list)).await {
                                return None;
                            }
                        }
                        Ok(Ok(None)) => return Some(Failure::outage("the stream ended")),
                        Ok(Err(status)) => return Some(Failure::from_status(&status)),
                        Err(_) => {
                            return Some(Failure::outage("no list within the idle timeout"));
                        }
                    }
                }
            } => failure,
        };
        let Some(failure) = failure else {
            return;
        };
        // Consecutive failures, this one included: a stream that lasted a heartbeat started the
        // count over.
        let attempt = backoff.failures() + 1;
        let retry_in = backoff.next_delay();
        if failure.refused {
            warn!(
                source = %url,
                reason = %failure.reason,
                retry_in_ms = retry_in.as_millis() as u64,
                "Stargate refuses this pool's WatchStargates request; check the issuer registry \
                 and the seed; keeping the last replica list"
            );
        } else if reachable != Some(false) {
            warn!(
                source = %url,
                reason = %failure.reason,
                retry_in_ms = retry_in.as_millis() as u64,
                "WatchStargates source is unavailable; keeping the last replica list"
            );
        } else {
            debug!(
                source = %url,
                reason = %failure.reason,
                "WatchStargates source still unavailable"
            );
        }
        reachable = Some(false);
        let event = SourceEvent::Unavailable {
            attempt,
            retry_in,
            reason: failure.reason,
            refused: failure.refused,
        };
        if !send(event).await {
            return;
        }
        tokio::select! {
            () = stop.cancelled() => return,
            () = tokio::time::sleep(retry_in) => {}
        }
    }
}

// D-SEC-03 (SRD PSA-02, PSA-06): the pool token, read again for every connection.
/// Opens one WatchStargates stream: connect, read the token, send the request, wait for the
/// response headers.
async fn open(
    inner: &Inner,
    url: &str,
    request: WatchStargatesRequest,
) -> Result<tonic::Streaming<WatchStargatesResponse>, Failure> {
    let config = &inner.config;
    let mut endpoint = Endpoint::from_shared(url.to_owned())
        .map_err(|error| Failure::outage(format!("invalid URL: {error}")))?
        .connect_timeout(config.open_timeout);
    if url.starts_with("https://") {
        endpoint = endpoint
            .tls_config(config.trust.tls_config())
            .map_err(|error| Failure::outage(format!("TLS configuration: {error}")))?;
    }
    let channel = endpoint
        .connect()
        .await
        .map_err(|error| Failure::outage(format!("connecting: {}", error_chain(&error))))?;
    let mut request = tonic::Request::new(request);
    if let Some(provider) = &config.token {
        // D-SEC-10 (SRD SEC-L2-06, OBS-06): errors name the token file, never the token.
        let token = provider
            .token()
            .await
            .map_err(|error| Failure::outage(format!("reading the pool token: {error}")))?;
        let value = MetadataValue::try_from(format!("Bearer {}", token.expose()))
            .map_err(|_| Failure::outage("the pool token is not a valid header value"))?;
        request.metadata_mut().insert("authorization", value);
        if url.starts_with("http://") && !inner.warned_plaintext.swap(true, Ordering::Relaxed) {
            warn!(
                source = %url,
                "sending the pool token to a WatchStargates source over plaintext http; use \
                 https outside development (D-SEC-02)"
            );
        }
    }
    let response = StargateControlPlaneClient::new(channel)
        .max_decoding_message_size(config.max_message_bytes)
        .watch_stargates(request)
        .await
        .map_err(|status| Failure::from_status(&status))?;
    Ok(response.into_inner())
}

fn error_chain(error: &dyn std::error::Error) -> String {
    let mut chain = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        chain.push_str(": ");
        chain.push_str(&cause.to_string());
        source = cause.source();
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    // D-DSC-04 (SRD DSC-09, RES-03): the contract's error codes ("What a Reader Must Do", 5):
    // which are a misconfiguration and which an outage.
    #[test]
    fn status_codes_are_refusals_or_outages() {
        for (code, refused) in [
            (Code::PermissionDenied, true),
            (Code::InvalidArgument, true),
            (Code::Unimplemented, true),
            (Code::Unauthenticated, false),
            (Code::ResourceExhausted, false),
            (Code::Unavailable, false),
            (Code::Internal, false),
            (Code::DeadlineExceeded, false),
        ] {
            let failure = Failure::from_status(&tonic::Status::new(code, "message"));
            assert_eq!(failure.refused, refused, "{code:?}");
            assert!(failure.reason.contains(&format!("{code:?}: message")));
        }
        let long = "x".repeat(1_000);
        let failure = Failure::from_status(&tonic::Status::unavailable(long));
        assert!(failure.reason.len() < MAX_REASON_CHARS + 100);
    }

    // D-SEC-02 (SRD SEC-L2-02): the scheme is normalized, so `HTTPS://` gets TLS.
    #[test]
    fn seed_urls_have_a_lower_case_scheme() {
        assert_eq!(
            seed_url(" HTTPS://Stargate.l2.example:443/x ").unwrap(),
            "https://Stargate.l2.example:443/x"
        );
        assert_eq!(
            seed_url("Http://127.0.0.1:50051").unwrap(),
            "http://127.0.0.1:50051"
        );
        assert_eq!(
            seed_url("https://stargate.l2.example").unwrap(),
            "https://stargate.l2.example"
        );
        for refused in ["grpc://stargate", "stargate:443", "https://", "ftp://host"] {
            assert!(seed_url(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn pem_of_a_der_certificate_round_trips() {
        let der = vec![0x30, 0x82, 0x01, 0x0a, 0xff, 0x00];
        let pem = pem_certificate(&der);
        let parsed: Vec<_> = CertificateDer::pem_slice_iter(&pem)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(parsed, [CertificateDer::from(der)]);
    }
}
