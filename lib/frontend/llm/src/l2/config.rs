// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! L2 configuration of the Dynamo frontend: the `--l2-*` settings, the pool declaration file and
//! the production configuration check (SDD 3.5, D-PXY-13, D-PXY-15; SDD 3.6, D-PRL-01, D-PRL-02;
//! SDD 2.1, D-DEP-01; SDD 3.7, D-DSC-02; SDD 4.7, D-SEC-02, D-SEC-03). SRD PXY-07, PXY-12,
//! PRC-03, PRL-01, PRL-02, DSC-02, SEC-L2-02, PSA-01, PSA-02.
//!
//! The Python launcher (`components/src/dynamo/frontend/frontend_args.py`) parses the flags, with
//! the variables below as their defaults, and passes the result explicitly through the Python
//! binding (`run_input(..., l2=L2Args(...))`, which calls `HttpFrontend::l2_settings`), as the
//! frontend's configuration boundary requires (`components/src/dynamo/frontend/AGENTS.md`: no
//! round trip through `os.environ`). Those settings win, also when they leave L2 off. A Rust
//! entrypoint started without them reads the variables ([`L2Settings::from_env`]).
//!
//! | Flag | Variable | Meaning |
//! |---|---|---|
//! | `--l2-discovery-seed` | `DYN_L2_DISCOVERY_SEED` | `https://host[:port]` of the L2 environment's replica list (WatchStargates); one per environment. The frontend dials every listed Stargate replica |
//! | `--l2-seed` | `DYN_L2_SEED` | `host:port` of one Stargate replica (or its regional ingress) to dial, without the replica list: tests and single-replica setups |
//! | `--l2-pool-config` | `DYN_L2_POOL_CONFIG` | Path of the pool declaration file (JSON, below) |
//! | `--l2-token-file` | `DYN_L2_TOKEN_FILE` | Projected service-account token (audience `stargate`), re-read on every handshake |
//! | `--l2-replica-id` | `DYN_L2_REPLICA_ID` | This replica's ID; default `POD_UID`, else `HOSTNAME`, else `/etc/hostname`. Must be unique per frontend process: two processes with one ID displace each other at Stargate (the newer incarnation wins), so set `POD_UID` from the downward API (`metadata.uid`) and never rely on `HOSTNAME` where two frontends share a hostname. With the accounting feed (`--l2-feed-*`) the hostname fallbacks are refused: the pool relay keys its roster on the pod UID (the EndpointSlice's `targetRef.uid`), so the replica ID must be `POD_UID` or set explicitly to it |
//! | `--l2-tls-ca-path` | `DYN_L2_TLS_CA_PATH` | PEM bundle of the L2 private CA that signs Stargate's certificates: the tunnels' and the discovery seed's |
//! | `--l2-tls-server-name` | `DYN_L2_TLS_SERVER_NAME` | With `--l2-seed` only: TLS SNI and certificate name of that replica; default its host (`stargate` for an IP or `localhost`). Listed replicas are dialed with the SNI the list names |
//! | `--l2-tls-insecure` | `DYN_L2_TLS_INSECURE` | Skip the tunnels' certificate verification; local development only |
//! | `--l2-input-tps-capacity` | `DYN_L2_INPUT_TPS_CAPACITY` | This replica's prefill capacity in input tokens per second, published as `max_input_tps` (see below); unset: unknown |
//! | `--l2-feed-listen` | `DYN_L2_FEED_LISTEN` | Where the accounting feed listens (QUIC, UDP): a port (`4434`, bound on `0.0.0.0`) or a socket address (`[::]:4434`). The pool relay's replicas dial it (D-PXY-15) |
//! | `--l2-feed-cert-path` | `DYN_L2_FEED_CERT_PATH` | PEM certificate chain of the feed port, leaf first, for the frontend Service's DNS name (`<service>.<namespace>.svc`), which the relay verifies |
//! | `--l2-feed-key-path` | `DYN_L2_FEED_KEY_PATH` | PEM private key of that certificate |
//! | `--l2-feed-relay-account` | `DYN_L2_FEED_RELAY_ACCOUNT` | The only identity allowed to read the feed: the pool relay's service account, `<namespace>/<name>` |
//! | `--l2-production-config-check` | `DYN_L2_PRODUCTION_CONFIG_CHECK` | Refuse to start with a development-only setting (below). `1`, `true`, `on`, `yes` turn it on; `0`, `false`, `off`, `no` or blank leave it off (the default); any other value is a startup error when L2 is requested. The flag has no negation |
//!
//! D-PXY-13 (SRD PXY-12, PRC-03): L2 is requested only when a seed (either kind) or the pool
//! config is set (a blank value counts as unset). With none, [`L2Settings::resolve`] returns
//! `None` and the frontend starts nothing; the other settings are then ignored with a warning.
//! When L2 is requested, the pool config and exactly one of `--l2-discovery-seed` and
//! `--l2-seed` are required, and the trust must be explicit: exactly one of a CA bundle or the
//! insecure mode. The launcher checks the same rules on the flags.
//!
//! D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07, BKD-08): Stargate weighs a pool for new
//! conversations by its declared capacity, else its reported `max_input_tps`, else
//! `last_mean_input_tps`, and gives a pool without any the median of the others' weights. The
//! frontend publishes `max_input_tps` only from `--l2-input-tps-capacity` (a measured peak of
//! arriving prompts is demand, not capacity, and would over-weight the pool), and, as Pylon's
//! `--initial-input-tps` does, also starts `last_mean_input_tps` at it until a rate is measured.
//! Unset, the pool gets the median weight until its first measured mean, then that live mean. The
//! value must be positive and finite.
//!
//! D-PXY-05 (SRD PXY-08): `/health`, the readiness probe, reports not ready until the replica's
//! first tunnel to a Stargate replica is connected (unless the declaration file does not exist
//! at start: then the frontend dials nothing and is ready for direct clients, see below). A
//! replica that starts while Stargate is unreachable (a rollout during an outage) therefore stays
//! not ready, and out of its Service's endpoints for direct clients too, until Stargate is back;
//! a rollout pauses instead of replacing serving pods. Membership is the pool relay's since the
//! separate relay (D-PRL-09): a pool proxy no longer sees it, so its gate is its own tunnel.
//!
//! D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the accounting feed. The pool relay (its own
//! Deployment, D-PRL-09) dials every frontend replica's feed port and reads this replica's
//! accounting per model; the frontend publishes nothing to Stargate itself. The four
//! `--l2-feed-*` settings go together: all or none. Without them the frontend serves its tunnels
//! but no relay can read it, so Stargate sees no load for this replica and the pool totals stay
//! absent (logged at `warn`). The relay authenticates with its projected service-account token
//! (audience `l2-feed`), which the frontend checks with the Kubernetes TokenReview API using its
//! own service account (RBAC: `create` on `tokenreviews`, the `system:auth-delegator`
//! ClusterRole), and accepts only `--l2-feed-relay-account`. The certificate is read at start; a
//! rotated certificate takes a restart.
//!
//! D-DSC-02 (SRD DSC-02), D-SEC-02 (SRD SEC-L2-02): the discovery seed is the environment's, never
//! the pool's: adding a Stargate replica or region changes no pool setting. An `https` seed is
//! verified against the configured CA bundle when one is given (the tunnels' bundle, through
//! pool-link's `SeedTrust::from_pem`), else against the platform's roots, as Pylon does. The
//! insecure mode is the tunnels' only and never reaches the seed: with it, an `https` seed is
//! verified against the platform's roots (logged), and an `http` seed (development only) is read
//! without TLS.
//!
//! # Production configuration check (D-SEC-02)
//!
//! D-SEC-02 (SRD SEC-L2-02, PSA-01): with `--l2-production-config-check`
//! (`DYN_L2_PRODUCTION_CONFIG_CHECK`) a frontend that requests L2 refuses to start when its
//! settings allow a link that is not TLS-verified and authenticated at both ends, or a replica
//! ID the pool relay and Stargate cannot rely on, and names every violation at once
//! ([`L2Settings::production_config_violations`], [`L2ConfigError::Production`]), as Stargate's
//! `--production-config-check` does. The check runs before any file is read. Violations:
//!
//! - an `http` discovery seed (`--l2-discovery-seed http://...`): the pool token and the replica
//!   list cross the network without TLS;
//! - `--l2-tls-insecure`: Stargate's certificates are not verified (pool-link
//!   `TlsTrust::InsecureSkipVerify`), so the pool token goes to any peer at the dialed address;
//! - no pool token (`--l2-token-file`): the tunnels and the seed are unauthenticated (PSA-01);
//! - a replica ID that is not this pod's UID: no `POD_UID` and no `--l2-replica-id` (the hostname
//!   fallback), an explicit ID that differs from `POD_UID`, or an ID that is not a UUID (the
//!   form of a Kubernetes pod UID: 36 characters, hyphenated, not nil). The pool relay keys its
//!   roster on the pod UID (D-PXY-15), and Stargate tells replicas apart by the ID, so in
//!   production the ID is the pod UID with or without the feed; the hostname fallback is for
//!   development only.
//!
//! The setting fails closed ([`ProductionConfigCheck`]): a value of
//! `DYN_L2_PRODUCTION_CONFIG_CHECK` that is neither truthy nor falsy is a startup error, so a
//! typo cannot turn the check off. The flag has no negation: the Python launcher turns the check
//! on when the flag is given or the variable is truthy, and neither can cancel the other, as with
//! Stargate's and the relay's `--production-config-check`. Without L2 requested the setting is
//! ignored like every other auxiliary setting, a malformed value included (D-PXY-13).
//!
//! Design note (D-SEC-02): the feed has no insecure mode on the frontend's side: it always
//! serves its certificate and checks the relay's token with TokenReview, so the check has no
//! feed trust to refuse here; the relay's `--feed-insecure` is refused by the relay's own check
//! (`dynamo-l2-relay --production-config-check`). The check does not require the feed: without
//! it the pool's load is unknown to Stargate, which is a degraded pool, not an insecure link.
//! The check is the frontend's only: the Python launcher passes the flag through and does not
//! repeat it, so the one list of violations stays in Rust.
//!
//! # Pool declaration file
//!
//! JSON, one object, unknown fields refused; read by pool-link
//! (`dynamo_pool_link::control::read_declaration`, the one bounded reader and parser both pool
//! proxies and the pool relays use, D-DEP-01), with this proxy's kind, `dynamo`, and at most
//! 256 KiB. Every replica of the pool and every replica of its relay mount the same file (a field
//! on the DGD, D-DEP-10):
//!
//! ```json
//! {
//!   "backend_kind": "dynamo",
//!   "features": ["kv_aware_selection"],
//!   "routing_key": "team-a",
//!   "models": [{"name": "Qwen/Qwen3-0.6B", "metadata": {"tier": "standard"}}],
//!   "weight": 100,
//!   "generation": 1796083200000
//! }
//! ```
//!
//! Since the separate relay (SDD 0.68, D-PRL-09) the pool relay announces the declaration and
//! withdraws it; the frontend announces nothing. It reads the file for the models it serves: its
//! feed reports exactly the declared names, an alias under the model it resolves to
//! (`super::load`), and its tunnel handler refuses a declared model it has not registered as
//! transient, never as an eviction (`crate::http::service::l2_tunnel`). pool-link's module docs
//! (`control::declaration`) state the rules; a file that exists but is not a valid declaration
//! fails startup. The running tunnel watches the file (`super::start`).
//!
//! A file that does not exist at start, in a directory that does (for example a ConfigMap volume
//! whose key the operator has not written yet, or removed), does not fail startup: the frontend
//! dials no Stargate replica until a valid declaration appears, and serves direct HTTP clients
//! meanwhile (`/health` is ready for them). A missing directory (a mistyped `--l2-pool-config`,
//! or a volume that was never mounted) still fails startup, as does a file that exists but cannot
//! be read or is not a valid declaration.
//!
//! Design note (D-PRL-02, D-PXY-05): the SDD does not say what a proxy does when its declaration
//! is missing at start. A missing file is what every replica sees after a deletion (D-DEP-13
//! removes the key), so it is handled as a deletion that came before the start: the pool is not
//! in L2, and the frontend keeps serving direct clients. Only a missing file counts: the
//! directory it is in must exist (a ConfigMap volume's mount point exists without the key), so a
//! mistyped path or a volume that was never mounted still fails startup instead of leaving a
//! replica ready and undeclared for ever. This needs the volume to mount the whole ConfigMap (no
//! `items` naming the key, or `optional`): with `items` naming a removed key, the kubelet does not
//! start the pod.
//!
//! Deleting a pool (D-PRL-02, SRD PRL-02): the pool relay reads the deletion and sends
//! `withdraw`. A frontend whose declaration file disappears (missing on two polls in a row, about
//! 10 s) closes its tunnels after draining them and keeps serving direct clients; when a valid
//! declaration appears again it dials again, whatever its generation (Stargate fences a withdrawn
//! pool by the relay's announcements, not by the proxies' tunnels). When the file is mounted from
//! a ConfigMap, delete the declaration by removing its key (the kubelet then removes the file);
//! deleting the whole ConfigMap usually leaves the mounted file in place.
//!
//! The declaration has no desired state (SDD 0.62: D-PRL-06 retired). Drains are managed top-down:
//! Stargate holds them from the L2 control plane and sends the pool's drain on the relay's control
//! streams (D-SG-23), so the frontend sees no pool drain and keeps serving what reaches it. Files
//! rendered earlier carry `"desired_state": "active"`; pool-link accepts and ignores
//! `desired_state`, `drain_started_unix_ms` and `drain_deadline_unix_ms` with any value.
//!
//! Design note (D-PRL-01, D-DEP-01): the SDD leaves the file format open; JSON is used because both
//! proxies already link `serde_json` and a Helm value renders to it with `toJson`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::{ReplicaTarget, TlsTrust, TunnelClientConfig, TunnelError};
use dynamo_pool_link::control::{DeclarationFileError, PoolDeclaration, read_declaration};
use dynamo_pool_link::discovery::{DiscoveryConfig, DiscoveryError, SeedTrust};
use dynamo_pool_link::feed::{FeedError, FeedServerTls, ServiceAccountName};
use dynamo_pool_link::names::BackendKind;

/// `--l2-discovery-seed`: URL of the L2 environment's replica list.
pub const DYN_L2_DISCOVERY_SEED: &str = "DYN_L2_DISCOVERY_SEED";
/// `--l2-seed`: `host:port` of the one Stargate replica to dial.
pub const DYN_L2_SEED: &str = "DYN_L2_SEED";
/// `--l2-pool-config`: path of the pool declaration file.
pub const DYN_L2_POOL_CONFIG: &str = "DYN_L2_POOL_CONFIG";
/// `--l2-token-file`: path of the projected pool token.
pub const DYN_L2_TOKEN_FILE: &str = "DYN_L2_TOKEN_FILE";
/// `--l2-replica-id`: this pool proxy replica's ID.
pub const DYN_L2_REPLICA_ID: &str = "DYN_L2_REPLICA_ID";
/// `--l2-tls-ca-path`: PEM bundle of the L2 private CA.
pub const DYN_L2_TLS_CA_PATH: &str = "DYN_L2_TLS_CA_PATH";
/// `--l2-tls-server-name`: TLS server name of the seed.
pub const DYN_L2_TLS_SERVER_NAME: &str = "DYN_L2_TLS_SERVER_NAME";
/// `--l2-tls-insecure`: skip certificate verification (development only).
pub const DYN_L2_TLS_INSECURE: &str = "DYN_L2_TLS_INSECURE";
/// `--l2-input-tps-capacity`: this replica's prefill capacity, input tokens per second.
pub const DYN_L2_INPUT_TPS_CAPACITY: &str = "DYN_L2_INPUT_TPS_CAPACITY";
/// `--l2-feed-listen`: where the accounting feed listens (a port or a socket address).
pub const DYN_L2_FEED_LISTEN: &str = "DYN_L2_FEED_LISTEN";
/// `--l2-feed-cert-path`: PEM certificate chain of the feed port.
pub const DYN_L2_FEED_CERT_PATH: &str = "DYN_L2_FEED_CERT_PATH";
/// `--l2-feed-key-path`: PEM private key of the feed port's certificate.
pub const DYN_L2_FEED_KEY_PATH: &str = "DYN_L2_FEED_KEY_PATH";
/// `--l2-feed-relay-account`: the pool relay's service account, `<namespace>/<name>`.
pub const DYN_L2_FEED_RELAY_ACCOUNT: &str = "DYN_L2_FEED_RELAY_ACCOUNT";
/// `--l2-production-config-check`: refuse development-only settings at start (D-SEC-02).
pub const DYN_L2_PRODUCTION_CONFIG_CHECK: &str = "DYN_L2_PRODUCTION_CONFIG_CHECK";

/// Every L2 variable, in the order of the module table.
pub const L2_ENV_VARS: [&str; 14] = [
    DYN_L2_DISCOVERY_SEED,
    DYN_L2_SEED,
    DYN_L2_POOL_CONFIG,
    DYN_L2_TOKEN_FILE,
    DYN_L2_REPLICA_ID,
    DYN_L2_TLS_CA_PATH,
    DYN_L2_TLS_SERVER_NAME,
    DYN_L2_TLS_INSECURE,
    DYN_L2_INPUT_TPS_CAPACITY,
    DYN_L2_FEED_LISTEN,
    DYN_L2_FEED_CERT_PATH,
    DYN_L2_FEED_KEY_PATH,
    DYN_L2_FEED_RELAY_ACCOUNT,
    DYN_L2_PRODUCTION_CONFIG_CHECK,
];

/// The address the feed binds when `--l2-feed-listen` is a bare port.
const DEFAULT_FEED_HOST: std::net::Ipv4Addr = std::net::Ipv4Addr::UNSPECIFIED;

/// Kubernetes pod UID, if the pod spec exposes it through the downward API.
const POD_UID: &str = "POD_UID";
/// Hostname as Kubernetes sets it in every container (the pod name).
const HOSTNAME: &str = "HOSTNAME";

/// Why the L2 configuration was refused. The frontend fails to start with it.
#[derive(Debug, thiserror::Error)]
pub enum L2ConfigError {
    /// A setting is missing, contradicts another, or is malformed.
    #[error("invalid L2 configuration: {0}")]
    Invalid(String),
    /// A file named by a setting could not be read.
    #[error("cannot read {what} {path}: {source}")]
    Read {
        /// Which file.
        what: &'static str,
        /// Its path.
        path: PathBuf,
        /// The I/O error.
        source: std::io::Error,
    },
    /// The pool declaration file cannot be read or is not a valid declaration.
    #[error(transparent)]
    Declaration(#[from] DeclarationFileError),
    /// The feed's certificate or key was refused.
    #[error("invalid L2 feed setting: {0}")]
    Feed(#[from] FeedError),
    /// The seed, server name or trust bundle was refused by the tunnel client.
    #[error("invalid L2 tunnel setting: {0}")]
    Tunnel(#[from] TunnelError),
    /// `--l2-production-config-check` found development-only settings: every violation, each a
    /// sentence naming the flag and its variable (D-SEC-02).
    #[error(
        "L2 production configuration check failed (--l2-production-config-check, \
         DYN_L2_PRODUCTION_CONFIG_CHECK):\n- {}",
        .0.join("\n- ")
    )]
    Production(Vec<String>),
    /// The discovery seed or its trust bundle was refused by the replica-list follower.
    #[error("invalid L2 discovery setting: {0}")]
    Discovery(#[from] DiscoveryError),
}

// D-SEC-02 (SRD SEC-L2-02, PSA-01): the production check's setting, failing closed.
/// `--l2-production-config-check` (`DYN_L2_PRODUCTION_CONFIG_CHECK`) as given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ProductionConfigCheck {
    /// Not set, blank or falsy (`0`, `false`, `off`, `no`): no check.
    #[default]
    Off,
    /// Truthy (`1`, `true`, `on`, `yes`) or the flag given: development-only settings fail
    /// startup ([`L2Settings::production_config_violations`]).
    On,
    /// Any other value of the variable, as given. [`L2Settings::resolve`] refuses it when L2 is
    /// requested, so a typo never leaves a production replica unchecked.
    Malformed(String),
}

impl ProductionConfigCheck {
    /// The setting a variable's value gives: absent, blank or falsy is off, truthy is on,
    /// anything else is kept as malformed.
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value {
            None => Self::Off,
            Some(value) if dynamo_runtime::config::is_truthy(value) => Self::On,
            Some(value) if dynamo_runtime::config::is_falsey(value) => Self::Off,
            Some(value) => Self::Malformed(value.to_owned()),
        }
    }
}

impl From<bool> for ProductionConfigCheck {
    /// The flag as the Python launcher parsed it: `true` is on.
    fn from(on: bool) -> Self {
        if on { Self::On } else { Self::Off }
    }
}

// D-PXY-13 (SRD PXY-12, PRC-03): the raw settings; nothing is read or started from them unless
// L2 is requested.
/// The `DYN_L2_*` settings as given, before any file is read. Blank values are `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct L2Settings {
    /// `DYN_L2_DISCOVERY_SEED`.
    pub discovery_seed: Option<String>,
    /// `DYN_L2_SEED`.
    pub seed: Option<String>,
    /// `DYN_L2_POOL_CONFIG`.
    pub pool_config: Option<PathBuf>,
    /// `DYN_L2_TOKEN_FILE`.
    pub token_file: Option<PathBuf>,
    /// `DYN_L2_REPLICA_ID`.
    pub replica_id: Option<String>,
    /// `DYN_L2_TLS_CA_PATH`.
    pub tls_ca_path: Option<PathBuf>,
    /// `DYN_L2_TLS_SERVER_NAME`.
    pub tls_server_name: Option<String>,
    /// `DYN_L2_TLS_INSECURE`, truthy (`1`, `true`, `on`, `yes`).
    pub tls_insecure: bool,
    /// `DYN_L2_INPUT_TPS_CAPACITY`, input tokens per second. A variable that is not a number
    /// reads as NaN, which [`Self::resolve`] refuses.
    pub input_tps_capacity: Option<f64>,
    /// `DYN_L2_FEED_LISTEN`: a port or a socket address.
    pub feed_listen: Option<String>,
    /// `DYN_L2_FEED_CERT_PATH`.
    pub feed_cert_path: Option<PathBuf>,
    /// `DYN_L2_FEED_KEY_PATH`.
    pub feed_key_path: Option<PathBuf>,
    /// `DYN_L2_FEED_RELAY_ACCOUNT`: `<namespace>/<name>`.
    pub feed_relay_account: Option<String>,
    /// `DYN_L2_PRODUCTION_CONFIG_CHECK`: refuse development-only settings
    /// ([`Self::production_config_violations`]); a malformed value is refused at resolve.
    pub production_config_check: ProductionConfigCheck,
}

impl L2Settings {
    /// The settings in this process's environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// The settings read through `lookup` (a variable name to its value).
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            discovery_seed: lookup(DYN_L2_DISCOVERY_SEED),
            seed: lookup(DYN_L2_SEED),
            pool_config: lookup(DYN_L2_POOL_CONFIG).map(PathBuf::from),
            token_file: lookup(DYN_L2_TOKEN_FILE).map(PathBuf::from),
            replica_id: lookup(DYN_L2_REPLICA_ID),
            tls_ca_path: lookup(DYN_L2_TLS_CA_PATH).map(PathBuf::from),
            tls_server_name: lookup(DYN_L2_TLS_SERVER_NAME),
            tls_insecure: lookup(DYN_L2_TLS_INSECURE)
                .is_some_and(|value| dynamo_runtime::config::is_truthy(&value)),
            input_tps_capacity: lookup(DYN_L2_INPUT_TPS_CAPACITY)
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
                .map(|value| value.parse().unwrap_or(f64::NAN)),
            feed_listen: lookup(DYN_L2_FEED_LISTEN),
            feed_cert_path: lookup(DYN_L2_FEED_CERT_PATH).map(PathBuf::from),
            feed_key_path: lookup(DYN_L2_FEED_KEY_PATH).map(PathBuf::from),
            feed_relay_account: lookup(DYN_L2_FEED_RELAY_ACCOUNT),
            production_config_check: ProductionConfigCheck::from_env_value(
                lookup(DYN_L2_PRODUCTION_CONFIG_CHECK).as_deref(),
            ),
        }
        .normalized()
    }

    /// These settings with surrounding whitespace trimmed and blank values turned into `None`,
    /// as every source of settings (environment or explicit) is read.
    pub fn normalized(self) -> Self {
        fn text(value: Option<String>) -> Option<String> {
            value
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        }
        // A path that is not UTF-8 is kept as given: trimming it would need a lossy conversion.
        fn path(value: Option<PathBuf>) -> Option<PathBuf> {
            let path = value?;
            match path.to_str() {
                Some(text) => {
                    let text = text.trim();
                    (!text.is_empty()).then(|| PathBuf::from(text))
                }
                None => Some(path),
            }
        }
        Self {
            discovery_seed: text(self.discovery_seed),
            seed: text(self.seed),
            pool_config: path(self.pool_config),
            token_file: path(self.token_file),
            replica_id: text(self.replica_id),
            tls_ca_path: path(self.tls_ca_path),
            tls_server_name: text(self.tls_server_name),
            tls_insecure: self.tls_insecure,
            input_tps_capacity: self.input_tps_capacity,
            feed_listen: text(self.feed_listen),
            feed_cert_path: path(self.feed_cert_path),
            feed_key_path: path(self.feed_key_path),
            feed_relay_account: text(self.feed_relay_account),
            production_config_check: self.production_config_check,
        }
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): only a seed and the pool config turn L2 on.
    /// Whether L2 is requested: a seed (discovery or single replica) or the pool config is set.
    pub fn is_requested(&self) -> bool {
        self.discovery_seed.is_some() || self.seed.is_some() || self.pool_config.is_some()
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): file reads happen off the async runtime, and only when L2
    // is requested.
    /// [`Self::resolve`] with the process environment, run on a blocking thread when L2 is
    /// requested (it reads the pool declaration, the CA bundle and maybe `/etc/hostname`). When L2
    /// is not requested it returns `None` at once and starts nothing.
    pub async fn resolve_off_runtime(self) -> Result<Option<L2Config>, L2ConfigError> {
        if !self.is_requested() {
            return self.resolve(|name| std::env::var(name).ok());
        }
        tokio::task::spawn_blocking(move || self.resolve(|name| std::env::var(name).ok()))
            .await
            .map_err(|error| {
                L2ConfigError::Invalid(format!("L2 configuration task failed: {error}"))
            })?
    }

    /// Whether any setting is present at all.
    fn any_set(&self) -> bool {
        *self != Self::default()
    }

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): what a production pool proxy must not run with.
    /// Every way these settings fall short of production, one sentence each naming the flag
    /// and its variable (module docs): an `http` discovery seed, `--l2-tls-insecure`, no pool
    /// token, and a replica ID that is not this pod's UID. Empty when there is none. Reads only
    /// the settings and, through `lookup`, `POD_UID`; no file. Independent of
    /// [`Self::production_config_check`]: [`Self::resolve`] calls it only when that is on.
    pub fn production_config_violations(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Vec<String> {
        let mut violations = Vec::new();
        if let Some(seed) = &self.discovery_seed
            && is_plain_http(seed)
        {
            violations.push(format!(
                "--l2-discovery-seed ({DYN_L2_DISCOVERY_SEED}) {seed:?} is plain http: the pool \
                 token and the replica list cross the network without TLS; use an https seed"
            ));
        }
        if self.tls_insecure {
            violations.push(format!(
                "--l2-tls-insecure ({DYN_L2_TLS_INSECURE}) skips the verification of Stargate's \
                 certificates, so the pool token goes to any peer at the dialed address; use \
                 --l2-tls-ca-path ({DYN_L2_TLS_CA_PATH})"
            ));
        }
        if self.token_file.is_none() {
            violations.push(format!(
                "no pool token (--l2-token-file, {DYN_L2_TOKEN_FILE}): the tunnels and the \
                 discovery seed would be unauthenticated"
            ));
        }
        if let Some(violation) = replica_id_violation(self.replica_id.as_deref(), &lookup) {
            violations.push(violation);
        }
        violations
    }

    /// Checks the settings and reads the files they name: the pool declaration and the CA
    /// bundle. `None` when L2 is not requested (D-PXY-13); auxiliary settings given without it
    /// are logged and ignored. `lookup` is the environment, read only for the replica ID
    /// fallbacks (`POD_UID`, `HOSTNAME`).
    pub fn resolve(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<L2Config>, L2ConfigError> {
        if !self.is_requested() {
            if self.any_set() {
                tracing::warn!(
                    "L2 settings are ignored without {DYN_L2_POOL_CONFIG} and \
                     {DYN_L2_DISCOVERY_SEED} or {DYN_L2_SEED} (--l2-pool-config, \
                     --l2-discovery-seed, --l2-seed)"
                );
            }
            return Ok(None);
        }
        // D-SEC-02 (SRD SEC-L2-02, PSA-01): a production replica never starts with a
        // development-only setting; every violation is named at once. The setting fails closed.
        match &self.production_config_check {
            ProductionConfigCheck::Off => {}
            ProductionConfigCheck::On => {
                let violations = self.production_config_violations(&lookup);
                if !violations.is_empty() {
                    return Err(L2ConfigError::Production(violations));
                }
            }
            ProductionConfigCheck::Malformed(value) => {
                return Err(L2ConfigError::Invalid(format!(
                    "--l2-production-config-check ({DYN_L2_PRODUCTION_CONFIG_CHECK}) is \
                     {value:?}: expected one of 1/0, true/false, on/off, yes/no"
                )));
            }
        }
        let invalid = |message: String| Err(L2ConfigError::Invalid(message));
        let Some(pool_path) = &self.pool_config else {
            return invalid(format!(
                "L2 needs --l2-pool-config ({DYN_L2_POOL_CONFIG}) with --l2-discovery-seed \
                 ({DYN_L2_DISCOVERY_SEED}) or --l2-seed ({DYN_L2_SEED})"
            ));
        };
        // D-DSC-02 (SRD DSC-02), D-PXY-01 (SRD PXY-01): the environment's list, or one replica.
        let seed = match (&self.discovery_seed, &self.seed) {
            (Some(discovery), None) => {
                if self.tls_server_name.is_some() {
                    return invalid(format!(
                        "--l2-tls-server-name ({DYN_L2_TLS_SERVER_NAME}) applies to --l2-seed \
                         only: each replica of the list is dialed with the SNI the list names"
                    ));
                }
                Seed::Discovery(discovery)
            }
            (None, Some(seed)) => {
                let target = match &self.tls_server_name {
                    Some(server_name) => ReplicaTarget::new(seed.clone(), server_name.clone()),
                    None => ReplicaTarget::from_dial_addr(seed.clone()),
                };
                target.validate()?;
                Seed::Replica(target)
            }
            (Some(_), Some(_)) => {
                return invalid(format!(
                    "--l2-discovery-seed ({DYN_L2_DISCOVERY_SEED}) and --l2-seed ({DYN_L2_SEED}) \
                     are mutually exclusive"
                ));
            }
            (None, None) => {
                return invalid(format!(
                    "--l2-pool-config needs --l2-discovery-seed ({DYN_L2_DISCOVERY_SEED}) or \
                     --l2-seed ({DYN_L2_SEED})"
                ));
            }
        };

        // D-SEC-02 (SRD SEC-L2-02, PSA-01): the tunnels' trust is explicit. D-DSC-02 (SRD
        // DSC-02): the seed is verified against the CA bundle when one is given, else against the
        // platform's roots, as Pylon does.
        let (tls, seed_trust) = match (&self.tls_ca_path, self.tls_insecure) {
            (Some(path), false) => {
                let pem = std::fs::read(path).map_err(|source| L2ConfigError::Read {
                    what: "L2 CA bundle",
                    path: path.clone(),
                    source,
                })?;
                let seed_trust = match &seed {
                    Seed::Discovery(_) => SeedTrust::from_pem(&pem)?,
                    Seed::Replica(_) => SeedTrust::Platform,
                };
                (TlsTrust::from_pem(&pem)?, seed_trust)
            }
            (None, true) => {
                tracing::warn!(
                    "{DYN_L2_TLS_INSECURE} is set: Stargate's certificate is not verified; \
                     use it for local development only"
                );
                if let Seed::Discovery(url) = &seed
                    && url.starts_with("https://")
                {
                    tracing::warn!(
                        "{DYN_L2_TLS_INSECURE} does not apply to the discovery seed: its \
                         certificate is verified against the platform's roots"
                    );
                }
                (TlsTrust::InsecureSkipVerify, SeedTrust::Platform)
            }
            (Some(_), true) => {
                return invalid(format!(
                    "--l2-tls-ca-path ({DYN_L2_TLS_CA_PATH}) and --l2-tls-insecure \
                     ({DYN_L2_TLS_INSECURE}) are mutually exclusive"
                ));
            }
            (None, false) => {
                return invalid(format!(
                    "L2 needs --l2-tls-ca-path ({DYN_L2_TLS_CA_PATH}), or --l2-tls-insecure \
                     ({DYN_L2_TLS_INSECURE}) for local development"
                ));
            }
        };

        // D-SEC-03 (SRD PSA-02, PSA-06): the projected token, read on every handshake.
        let token = self.token_file.clone().map(TokenProvider::File);
        // D-SEC-02 (SRD SEC-L2-02), D-SEC-10 (SRD SEC-L2-06): an unverified peer receives the
        // token. `--l2-production-config-check` refuses this; without it, it is loud.
        if token.is_some() && self.tls_insecure {
            tracing::warn!(
                "SECURITY: {DYN_L2_TLS_INSECURE} is set together with {DYN_L2_TOKEN_FILE}: the \
                 pool token is presented to a Stargate whose certificate is NOT verified, so \
                 anyone who can intercept the connection can replay it against Stargate until it \
                 expires. Never run this outside local development."
            );
        }
        if token.is_none() {
            tracing::warn!(
                "no L2 pool token ({DYN_L2_TOKEN_FILE}); only a Stargate that accepts \
                 unauthenticated pools will take this tunnel"
            );
        }

        let feed = self.resolve_feed()?;
        let (replica_id, from_hostname) = match &self.replica_id {
            Some(replica_id) => (replica_id.clone(), false),
            None => default_replica_id(&lookup).ok_or_else(|| {
                L2ConfigError::Invalid(format!(
                    "no replica ID: set --l2-replica-id ({DYN_L2_REPLICA_ID}), {POD_UID} or \
                     {HOSTNAME}"
                ))
            })?,
        };
        // D-PXY-15 (SRD PXY-07, PRL-07): the relay's roster keys on the pod UID, and the feed
        // client refuses a proxy whose replica ID is another one.
        if from_hostname {
            if feed.is_some() {
                return invalid(format!(
                    "the L2 accounting feed needs the pod UID as this replica's ID: set \
                     {POD_UID} from the downward API (metadata.uid), or --l2-replica-id \
                     ({DYN_L2_REPLICA_ID}) to it; the pool relay keys its roster on the \
                     EndpointSlice's targetRef.uid, so a frontend known by its hostname is never \
                     read"
                ));
            }
            tracing::warn!(
                %replica_id,
                "the L2 replica ID falls back to the hostname ({POD_UID} is not set): use it for \
                 development only"
            );
        }

        let target = match seed {
            Seed::Replica(target) => L2Target::Replica(target),
            // D-DSC-02 (SRD DSC-02), D-SEC-03 (SRD PSA-02): one seed per environment, read with the
            // pool's token (the tunnels' provider) and the tunnels' CA.
            Seed::Discovery(url) => {
                let mut discovery = DiscoveryConfig::new(url.clone());
                discovery.token = token.clone();
                discovery.trust = seed_trust;
                discovery.validate()?;
                if url.starts_with("http://") {
                    tracing::warn!(
                        "the L2 discovery seed {url} is plain http: use it for local development \
                         only"
                    );
                }
                L2Target::Discovery(discovery)
            }
        };

        // D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07): a capacity is configured, never measured.
        if let Some(capacity) = self.input_tps_capacity
            && !(capacity > 0.0 && capacity.is_finite())
        {
            return invalid(format!(
                "--l2-input-tps-capacity ({DYN_L2_INPUT_TPS_CAPACITY}) must be a positive, finite \
                 number of input tokens per second"
            ));
        }

        // D-PRL-01 (SRD PRL-01, DSC-04), D-DEP-01 (SRD PRC-03): pool-link's bounded reader, with
        // the `poolHello` size check (the relay announces this same file).
        // D-PRL-02 (SRD PRL-02, DSC-07): a file that does not exist yet, in a directory that
        // does (a ConfigMap volume without the key), starts the frontend without one, dialing
        // nothing; a missing directory (a mistyped path, a volume that was never mounted), and any
        // other read or parse error, fails startup.
        let pool = match read_declaration(pool_path, BackendKind::Dynamo, &replica_id) {
            Ok(read) => {
                if !read.unknown_features.is_empty() {
                    tracing::warn!(
                        unknown = ?read.unknown_features,
                        "L2 pool declaration names features this build does not know; the pool \
                         relay does not announce them"
                    );
                }
                Some(read.declaration)
            }
            Err(error) if error.is_not_found() && is_directory(declaration_dir(pool_path)) => {
                let dir = declaration_dir(pool_path);
                tracing::warn!(
                    path = %pool_path.display(),
                    dir = %dir.display(),
                    "the L2 pool declaration {} does not exist yet, but its directory {} does; \
                     the frontend dials no Stargate replica until a valid declaration appears \
                     at {}, and serves direct HTTP clients meanwhile",
                    pool_path.display(),
                    dir.display(),
                    pool_path.display(),
                );
                None
            }
            Err(error) => return Err(error.into()),
        };
        Ok(Some(L2Config {
            target,
            pool,
            pool_path: pool_path.clone(),
            replica_id,
            token,
            tls,
            input_tps_capacity: self.input_tps_capacity,
            feed,
        }))
    }

    // D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-SEC-02 (SRD SEC-L2-02): the feed port, all four
    // settings or none.
    /// The feed settings, checked and with the certificate read; `None` when none is set (the
    /// frontend then has no feed, logged at `warn`). Fails when only some are set, when the
    /// address, the account, the certificate or the key does not parse, or a file cannot be read.
    fn resolve_feed(&self) -> Result<Option<L2FeedConfig>, L2ConfigError> {
        let invalid = |message: String| Err(L2ConfigError::Invalid(message));
        match (
            &self.feed_listen,
            &self.feed_cert_path,
            &self.feed_key_path,
            &self.feed_relay_account,
        ) {
            (None, None, None, None) => {
                tracing::warn!(
                    "no L2 accounting feed ({DYN_L2_FEED_LISTEN}, {DYN_L2_FEED_CERT_PATH}, \
                     {DYN_L2_FEED_KEY_PATH}, {DYN_L2_FEED_RELAY_ACCOUNT}): the pool relay cannot \
                     read this replica, so Stargate sees no load for it and the pool totals stay \
                     absent"
                );
                Ok(None)
            }
            (Some(listen), Some(cert_path), Some(key_path), Some(account)) => {
                let Some(listen_addr) = parse_feed_listen(listen) else {
                    return invalid(format!(
                        "--l2-feed-listen ({DYN_L2_FEED_LISTEN}) must be a port or a socket \
                         address, not {listen:?}"
                    ));
                };
                let relay_account = account.parse::<ServiceAccountName>().map_err(|error| {
                    L2ConfigError::Invalid(format!(
                        "--l2-feed-relay-account ({DYN_L2_FEED_RELAY_ACCOUNT}): {error}"
                    ))
                })?;
                let read = |what: &'static str, path: &PathBuf| {
                    std::fs::read(path).map_err(|source| L2ConfigError::Read {
                        what,
                        path: path.clone(),
                        source,
                    })
                };
                let cert = read("L2 feed certificate", cert_path)?;
                let key = read("L2 feed key", key_path)?;
                let tls = FeedServerTls::from_pem(&cert, &key)?;
                Ok(Some(L2FeedConfig {
                    listen_addr,
                    tls,
                    relay_account,
                }))
            }
            _ => invalid(format!(
                "the L2 accounting feed needs all of --l2-feed-listen ({DYN_L2_FEED_LISTEN}), \
                 --l2-feed-cert-path ({DYN_L2_FEED_CERT_PATH}), --l2-feed-key-path \
                 ({DYN_L2_FEED_KEY_PATH}) and --l2-feed-relay-account \
                 ({DYN_L2_FEED_RELAY_ACCOUNT}), or none"
            )),
        }
    }
}

/// `--l2-feed-listen`: a bare port binds [`DEFAULT_FEED_HOST`]; anything else must be a socket
/// address. Port 0 picks a free port (tests).
fn parse_feed_listen(value: &str) -> Option<SocketAddr> {
    if let Ok(port) = value.parse::<u16>() {
        return Some(SocketAddr::from((DEFAULT_FEED_HOST, port)));
    }
    value.parse().ok()
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the feed port's settings, checked.
/// The accounting feed's settings, checked and with the certificate read. The replica ID and
/// incarnation the feed reports under are the tunnel client's ([`L2Config::client_config`]).
#[derive(Debug, Clone)]
pub struct L2FeedConfig {
    /// Where the feed listens.
    pub listen_addr: SocketAddr,
    /// The feed port's certificate and key.
    pub tls: FeedServerTls,
    /// The pool relay's service account: the only identity allowed to read the feed.
    pub relay_account: ServiceAccountName,
}

/// The directory the declaration file is in: a ConfigMap volume's mount point exists even when
/// the declaration's key is absent.
fn declaration_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

fn is_directory(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_dir())
}

/// Whether a discovery seed URL is plain `http` (any case of the scheme).
fn is_plain_http(seed: &str) -> bool {
    seed.get(..7)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http://"))
}

// D-SEC-02 (SRD PSA-01), D-PXY-15 (SRD PXY-07, PRL-07): in production the replica ID is this
// pod's UID.
/// Why the replica ID would not be this pod's UID, if it would not: no `POD_UID` and no
/// explicit ID (the hostname fallback), an explicit ID other than `POD_UID`, or an ID that is
/// not a UUID. Blank values count as unset, as [`default_replica_id`] reads them.
fn replica_id_violation(
    explicit: Option<&str>,
    lookup: &impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let pod_uid = lookup(POD_UID)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let explicit = explicit.map(str::trim).filter(|value| !value.is_empty());
    match (explicit, pod_uid.as_deref()) {
        (None, None) => Some(format!(
            "no pod UID: neither {POD_UID} nor --l2-replica-id ({DYN_L2_REPLICA_ID}) is set, so \
             the replica ID falls back to the hostname; set {POD_UID} from the downward API \
             (metadata.uid)"
        )),
        (Some(id), Some(pod_uid)) if id != pod_uid => Some(format!(
            "--l2-replica-id ({DYN_L2_REPLICA_ID}) {id:?} is not this pod's UID ({POD_UID} \
             {pod_uid:?}): the pool relay keys its roster on the pod UID"
        )),
        (Some(id), _) | (None, Some(id)) => (!is_pod_uid(id)).then(|| {
            format!(
                "the replica ID {id:?} is not a pod UID (a UUID): set {POD_UID} or \
                 --l2-replica-id ({DYN_L2_REPLICA_ID}) from the downward API (metadata.uid)"
            )
        }),
    }
}

/// Whether `id` has the form of a Kubernetes pod UID: a hyphenated UUID (36 characters), not
/// nil. The braced, `urn:uuid:` and 32-digit forms `Uuid::try_parse` also takes are refused.
fn is_pod_uid(id: &str) -> bool {
    id.len() == 36 && uuid::Uuid::try_parse(id).is_ok_and(|uid| !uid.is_nil())
}

/// Which seed the settings name, before the trust is read.
enum Seed<'a> {
    Discovery(&'a String),
    Replica(ReplicaTarget),
}

/// `POD_UID`, else `HOSTNAME`, else `/etc/hostname`; blank values are skipped. The flag is
/// whether the ID came from a hostname.
fn default_replica_id(lookup: &impl Fn(&str) -> Option<String>) -> Option<(String, bool)> {
    let nonblank = |value: String| {
        let value = value.trim().to_owned();
        (!value.is_empty()).then_some(value)
    };
    if let Some(pod_uid) = lookup(POD_UID).and_then(nonblank) {
        return Some((pod_uid, false));
    }
    lookup(HOSTNAME)
        .and_then(nonblank)
        .or_else(|| {
            std::fs::read_to_string("/etc/hostname")
                .ok()
                .and_then(nonblank)
        })
        .map(|hostname| (hostname, true))
}

// D-DSC-02 (SRD DSC-02), D-PXY-01 (SRD PXY-01): where the tunnels go.
/// Which Stargate replicas the frontend dials.
#[derive(Debug, Clone)]
pub enum L2Target {
    /// `--l2-discovery-seed`: every replica the environment's list names, followed with
    /// pool-link's `Discovery` and `TunnelSet` (D-DSC-03). The configuration carries the pool's
    /// token and the seed's trust.
    Discovery(DiscoveryConfig),
    /// `--l2-seed`: this one replica, without the list (tests and single-replica setups).
    Replica(ReplicaTarget),
}

/// The L2 configuration, checked and with its files read. Building it starts nothing.
#[derive(Debug, Clone)]
pub struct L2Config {
    /// The Stargate replicas to dial.
    pub target: L2Target,
    /// The pool declaration, validated; `None` when the file did not exist (the frontend then
    /// dials nothing until a valid declaration appears in [`Self::pool_path`]).
    pub pool: Option<PoolDeclaration>,
    /// The declaration file, watched for changes and deletion while the tunnel runs.
    pub pool_path: PathBuf,
    /// This replica's ID, sent in the handshake.
    pub replica_id: String,
    /// The pool token, if configured.
    pub token: Option<TokenProvider>,
    /// How Stargate's certificate is verified.
    pub tls: TlsTrust,
    /// This replica's prefill capacity, input tokens per second (positive and finite).
    pub input_tps_capacity: Option<f64>,
    /// The accounting feed, if configured (D-PXY-15).
    pub feed: Option<L2FeedConfig>,
}

impl L2Config {
    // D-PXY-01 (SRD PXY-01, RES-07), D-PXY-06 (SRD PXY-09): pool-link's client defaults, with
    // the frontend's drain budget.
    /// The tunnel client configuration: pool-link's defaults (keep-alive, stream limits,
    /// 1 s to 30 s jittered backoff), this replica's identity, token and trust, and
    /// `drain_timeout` as the bound on in-flight tunnel requests at shutdown.
    pub fn client_config(&self, drain_timeout: Duration) -> TunnelClientConfig {
        let mut config = TunnelClientConfig::new(self.replica_id.clone(), self.tls.clone());
        config.token = self.token.clone();
        config.drain_timeout = drain_timeout;
        config
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;

    fn lookup(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        move |name| vars.get(name).cloned()
    }

    fn pool_file(contents: &str) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), contents).unwrap();
        file
    }

    const POOL: &str = r#"{"models": [{"name": "model-a"}]}"#;

    // D-PXY-13 (SRD PXY-12, PRC-03): nothing set, nothing requested, nothing read.
    #[test]
    fn no_settings_request_nothing() {
        let settings = L2Settings::from_lookup(lookup(&[]));
        assert_eq!(settings, L2Settings::default());
        assert!(!settings.is_requested());
        assert!(settings.resolve(lookup(&[])).unwrap().is_none());

        // Blank values count as unset.
        let blank =
            L2Settings::from_lookup(lookup(&[(DYN_L2_SEED, " "), (DYN_L2_POOL_CONFIG, "")]));
        assert!(!blank.is_requested());
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): auxiliary settings alone do not turn L2 on.
    #[test]
    fn auxiliary_settings_alone_are_ignored() {
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_TOKEN_FILE, "/var/run/secrets/stargate/token"),
            (DYN_L2_TLS_INSECURE, "true"),
        ]));
        assert!(!settings.is_requested());
        assert!(settings.resolve(lookup(&[])).unwrap().is_none());
    }

    #[test]
    fn a_seed_and_the_pool_config_go_together() {
        for (vars, expected) in [
            (
                &[(DYN_L2_SEED, "stargate:4433")][..],
                "L2 needs --l2-pool-config",
            ),
            (
                &[(DYN_L2_DISCOVERY_SEED, "https://stargate.l2.test")][..],
                "L2 needs --l2-pool-config",
            ),
            (
                &[(DYN_L2_POOL_CONFIG, "/etc/l2/pool.json")][..],
                "--l2-pool-config needs --l2-discovery-seed",
            ),
        ] {
            let settings = L2Settings::from_lookup(lookup(vars));
            assert!(settings.is_requested());
            let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    // D-DSC-02 (SRD DSC-02): the environment's list or one replica, never both.
    #[test]
    fn discovery_and_replica_seeds_are_mutually_exclusive() {
        let pool = pool_file(POOL);
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_DISCOVERY_SEED, "https://stargate.l2.test"),
            (DYN_L2_SEED, "stargate.l2.test:4433"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
        assert!(error.contains("mutually exclusive"), "{error}");

        // The list names each replica's SNI; a configured one would be ignored, so it is refused.
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_DISCOVERY_SEED, "https://stargate.l2.test"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_TLS_SERVER_NAME, "stargate-0.l2.test"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
        assert!(error.contains("applies to --l2-seed only"), "{error}");
    }

    // D-DSC-02 (SRD DSC-02), D-SEC-02 (SRD SEC-L2-02), D-SEC-03 (SRD PSA-02): the seed is read
    // with the tunnels' token and verified against the tunnels' CA.
    #[test]
    fn discovery_seed_shares_the_tunnels_ca_and_token() {
        let pool = pool_file(POOL);
        let certified = rcgen::generate_simple_self_signed(vec!["stargate".to_owned()]).unwrap();
        let ca = pool_file(&certified.cert.pem());
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_DISCOVERY_SEED, " https://stargate.l2.test:443 "),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TOKEN_FILE, "/var/run/secrets/stargate/token"),
            (DYN_L2_TLS_CA_PATH, ca.path().to_str().unwrap()),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let config = settings.resolve(lookup(&[])).unwrap().unwrap();
        let L2Target::Discovery(discovery) = &config.target else {
            panic!("expected the discovery target: {:?}", config.target);
        };
        assert_eq!(discovery.seed, "https://stargate.l2.test:443");
        assert!(matches!(&discovery.token, Some(TokenProvider::File(path))
            if path == std::path::Path::new("/var/run/secrets/stargate/token")));
        assert!(matches!(&discovery.trust, SeedTrust::Roots(roots) if roots.len() == 1));
        assert!(matches!(config.tls, TlsTrust::Roots(ref roots) if roots.len() == 1));

        // The insecure mode is the tunnels' only: the seed falls back to the platform's roots.
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_DISCOVERY_SEED, "http://127.0.0.1:50051"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let config = settings.resolve(lookup(&[])).unwrap().unwrap();
        let L2Target::Discovery(discovery) = &config.target else {
            panic!("expected the discovery target: {:?}", config.target);
        };
        assert!(matches!(discovery.trust, SeedTrust::Platform));
        assert!(discovery.token.is_none());
        assert!(matches!(config.tls, TlsTrust::InsecureSkipVerify));
    }

    #[test]
    fn malformed_discovery_seed_is_refused() {
        let pool = pool_file(POOL);
        for seed in [
            "stargate.l2.test:443",
            "grpc://stargate.l2.test",
            "https://",
        ] {
            let settings = L2Settings::from_lookup(lookup(&[
                (DYN_L2_DISCOVERY_SEED, seed),
                (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_REPLICA_ID, "pod-1"),
            ]));
            assert!(
                matches!(
                    settings.resolve(lookup(&[])),
                    Err(L2ConfigError::Discovery(_))
                ),
                "{seed}"
            );
        }
    }

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): exactly one trust source.
    #[test]
    fn trust_must_be_explicit() {
        let pool = pool_file(POOL);
        let base = [
            (DYN_L2_SEED, "stargate.l2.test:4433"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ];
        let error = L2Settings::from_lookup(lookup(&base))
            .resolve(lookup(&[]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("--l2-tls-ca-path"), "{error}");

        let mut both = base.to_vec();
        both.extend([(DYN_L2_TLS_CA_PATH, "/ca.pem"), (DYN_L2_TLS_INSECURE, "1")]);
        let error = L2Settings::from_lookup(lookup(&both))
            .resolve(lookup(&[]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("mutually exclusive"), "{error}");
    }

    #[test]
    fn resolves_a_complete_configuration() {
        let pool = pool_file(POOL);
        let certified = rcgen::generate_simple_self_signed(vec!["stargate".to_owned()]).unwrap();
        let ca = pool_file(&certified.cert.pem());
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, " stargate.us-east.l2.test:4433 "),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TOKEN_FILE, "/var/run/secrets/stargate/token"),
            (DYN_L2_TLS_CA_PATH, ca.path().to_str().unwrap()),
            (DYN_L2_TLS_SERVER_NAME, "stargate-0.us-east.l2.test"),
        ]));
        let config = settings
            .resolve(lookup(&[(POD_UID, "uid-1"), (HOSTNAME, "pod-name")]))
            .unwrap()
            .unwrap();
        let L2Target::Replica(target) = &config.target else {
            panic!("expected the replica target: {:?}", config.target);
        };
        assert_eq!(target.dial_addr, "stargate.us-east.l2.test:4433");
        assert_eq!(target.server_name, "stargate-0.us-east.l2.test");
        assert_eq!(config.replica_id, "uid-1");
        assert!(matches!(config.token, Some(TokenProvider::File(_))));
        assert!(matches!(config.tls, TlsTrust::Roots(ref roots) if roots.len() == 1));
        let pool = config.pool.as_ref().unwrap();
        assert_eq!(pool.models[0].name, "model-a");
        assert_eq!(pool.backend_kind, BackendKind::Dynamo);
        let client = config.client_config(Duration::from_secs(7));
        assert_eq!(client.replica_id, "uid-1");
        assert_eq!(client.drain_timeout, Duration::from_secs(7));
        client.validate().unwrap();
    }

    #[test]
    fn replica_id_falls_back_to_pod_uid_then_hostname() {
        let pool = pool_file(POOL);
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, "127.0.0.1:4433"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "yes"),
        ]));
        let resolve = |vars: &[(&str, &str)]| settings.resolve(lookup(vars)).unwrap().unwrap();
        assert_eq!(resolve(&[(HOSTNAME, "pod-name")]).replica_id, "pod-name");
        let config = resolve(&[(POD_UID, "uid-1"), (HOSTNAME, "pod-name")]);
        assert_eq!(config.replica_id, "uid-1");
        // An IP seed dials with the fallback server name, as Pylon's configuration does.
        assert!(matches!(&config.target, L2Target::Replica(target)
            if target.server_name == "stargate"));
        assert!(matches!(config.tls, TlsTrust::InsecureSkipVerify));
    }

    #[test]
    fn malformed_seed_is_refused() {
        let pool = pool_file(POOL);
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, "stargate-without-port"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        assert!(matches!(
            settings.resolve(lookup(&[])),
            Err(L2ConfigError::Tunnel(_))
        ));
    }

    // D-PRL-01 (SRD PRL-01), D-API-05 (SRD PRL-01): a declaration that cannot be announced with
    // this replica's ID fails at startup, naming the file.
    #[test]
    fn oversize_declaration_fails_startup() {
        // Under the 256 KiB file cap, but its poolHello with room for the connected Stargate IDs
        // is not.
        let models: Vec<_> = (0..1024)
            .map(|index| json!({"name": format!("model-{index:04}-{}", "n".repeat(190))}))
            .collect();
        let file = pool_file(&json!({ "models": models }).to_string());
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, "127.0.0.1:4433"),
            (DYN_L2_POOL_CONFIG, file.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
        assert!(error.contains(file.path().to_str().unwrap()), "{error}");
        assert!(error.contains("does not fit one poolHello"), "{error}");
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-PRL-01 (SRD PRL-01, DSC-04): a declaration file that does
    // not exist yet, in a directory that does, resolves without a declaration (the frontend dials
    // nothing until one appears); its path is kept.
    #[test]
    fn a_missing_declaration_resolves_without_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pool.json");
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, "127.0.0.1:4433"),
            (DYN_L2_POOL_CONFIG, path.to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let config = settings.resolve(lookup(&[])).unwrap().unwrap();
        assert!(config.pool.is_none());
        assert_eq!(config.pool_path, path);
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): the directory checked is the file's parent, the current
    // directory for a bare file name.
    #[test]
    fn the_declaration_directory_is_the_files_parent() {
        assert_eq!(
            declaration_dir(Path::new("/etc/l2/pool.json")),
            Path::new("/etc/l2")
        );
        assert_eq!(declaration_dir(Path::new("pool.json")), Path::new("."));
        assert!(is_directory(Path::new(".")));
        let file = pool_file(POOL);
        assert!(!is_directory(file.path()), "a file is not a directory");
    }

    // D-PRL-02 (SRD PRL-02, DSC-07): a missing declaration whose directory is missing too (a
    // mistyped path, a volume never mounted) fails startup, naming the path.
    #[test]
    fn a_missing_declaration_directory_fails_startup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("l2-typo").join("pool.json");
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_SEED, "127.0.0.1:4433"),
            (DYN_L2_POOL_CONFIG, path.to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ]));
        let error = settings.resolve(lookup(&[])).unwrap_err();
        assert!(
            matches!(&error, L2ConfigError::Declaration(error) if error.is_not_found()),
            "{error}"
        );
        let message = error.to_string();
        assert!(message.contains(path.to_str().unwrap()), "{message}");
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-DEP-01 (SRD PRC-03): the file is read by pool-link's parser
    // with this proxy's kind.
    #[test]
    fn declaration_errors_fail_startup() {
        for (contents, expected) in [
            ("{", "invalid L2 pool declaration"),
            (
                r#"{"backend_kind": "openai_http", "models": [{"name": "a"}]}"#,
                "expected dynamo",
            ),
        ] {
            let file = pool_file(contents);
            let settings = L2Settings::from_lookup(lookup(&[
                (DYN_L2_SEED, "127.0.0.1:4433"),
                (DYN_L2_POOL_CONFIG, file.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_REPLICA_ID, "pod-1"),
            ]));
            let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    // D-SG-12 (SRD SEL-06), D-PRL-08 (SRD PRL-07): the configured capacity, positive and finite.
    #[test]
    fn input_tps_capacity_is_positive_and_finite() {
        let pool = pool_file(POOL);
        let resolve = |capacity: Option<&str>| {
            let mut vars = vec![
                (DYN_L2_SEED, "127.0.0.1:4433"),
                (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_REPLICA_ID, "pod-1"),
            ];
            if let Some(capacity) = capacity {
                vars.push((DYN_L2_INPUT_TPS_CAPACITY, capacity));
            }
            L2Settings::from_lookup(lookup(&vars)).resolve(lookup(&[]))
        };
        assert_eq!(resolve(None).unwrap().unwrap().input_tps_capacity, None);
        assert_eq!(
            resolve(Some(" ")).unwrap().unwrap().input_tps_capacity,
            None
        );
        assert_eq!(
            resolve(Some("12500.5"))
                .unwrap()
                .unwrap()
                .input_tps_capacity,
            Some(12_500.5)
        );
        for invalid in ["0", "-1", "NaN", "inf", "fast"] {
            let error = resolve(Some(invalid)).unwrap_err().to_string();
            assert!(
                error.contains("--l2-input-tps-capacity"),
                "{invalid}: {error}"
            );
        }
    }

    // Non-UTF-8 paths survive normalization unchanged (no lossy round trip).
    #[cfg(unix)]
    #[test]
    fn non_utf8_paths_are_kept() {
        use std::os::unix::ffi::OsStrExt as _;
        let raw = PathBuf::from(std::ffi::OsStr::from_bytes(b"/etc/l2/\xffpool.json"));
        let settings = L2Settings {
            pool_config: Some(raw.clone()),
            token_file: Some(PathBuf::from("  /token  ")),
            tls_ca_path: Some(PathBuf::from("   ")),
            ..L2Settings::default()
        }
        .normalized();
        assert_eq!(settings.pool_config, Some(raw));
        assert_eq!(settings.token_file, Some(PathBuf::from("/token")));
        assert_eq!(settings.tls_ca_path, None);
    }

    /// A certificate and key for the feed, as PEM files.
    fn feed_files() -> (tempfile::NamedTempFile, tempfile::NamedTempFile) {
        let certified =
            rcgen::generate_simple_self_signed(vec!["pool-a-frontend.team-a.svc".to_owned()])
                .unwrap();
        (
            pool_file(&certified.cert.pem()),
            pool_file(&certified.key_pair.serialize_pem()),
        )
    }

    // D-PXY-15 (SRD PXY-07, PRL-07), D-SEC-02 (SRD SEC-L2-02): the feed's four settings resolve
    // together, with the certificate read and the relay account parsed; a bare port binds every
    // IPv4 address.
    #[test]
    fn the_feed_resolves_with_its_four_settings() {
        let pool = pool_file(POOL);
        let (cert, key) = feed_files();
        let resolve = |listen: &str| {
            L2Settings::from_lookup(lookup(&[
                (DYN_L2_SEED, "127.0.0.1:4433"),
                (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_REPLICA_ID, "pod-1"),
                (DYN_L2_FEED_LISTEN, listen),
                (DYN_L2_FEED_CERT_PATH, cert.path().to_str().unwrap()),
                (DYN_L2_FEED_KEY_PATH, key.path().to_str().unwrap()),
                (DYN_L2_FEED_RELAY_ACCOUNT, "team-a/pool-a-relay"),
            ]))
            .resolve(lookup(&[]))
        };
        let feed = resolve("4434").unwrap().unwrap().feed.unwrap();
        assert_eq!(feed.listen_addr, "0.0.0.0:4434".parse().unwrap());
        assert_eq!(
            feed.relay_account,
            ServiceAccountName::new("team-a", "pool-a-relay")
        );
        assert_eq!(feed.tls.cert_chain.len(), 1);
        let feed = resolve("[::]:4434").unwrap().unwrap().feed.unwrap();
        assert_eq!(feed.listen_addr, "[::]:4434".parse().unwrap());
        let error = resolve("feed-port").unwrap_err().to_string();
        assert!(error.contains("--l2-feed-listen"), "{error}");
    }

    // D-PXY-15 (SRD PXY-07): no feed setting is a frontend without a feed; some of them is a
    // configuration error; a bad account or certificate fails startup.
    #[test]
    fn the_feed_settings_go_together() {
        let pool = pool_file(POOL);
        let (cert, key) = feed_files();
        let base = [
            (DYN_L2_SEED, "127.0.0.1:4433"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_REPLICA_ID, "pod-1"),
        ];
        let resolve = |extra: &[(&str, &str)]| {
            let mut vars = base.to_vec();
            vars.extend_from_slice(extra);
            L2Settings::from_lookup(lookup(&vars)).resolve(lookup(&[]))
        };
        assert!(resolve(&[]).unwrap().unwrap().feed.is_none());
        let error = resolve(&[(DYN_L2_FEED_LISTEN, "4434")])
            .unwrap_err()
            .to_string();
        assert!(error.contains("or none"), "{error}");
        let full = [
            (DYN_L2_FEED_LISTEN, "4434"),
            (DYN_L2_FEED_CERT_PATH, cert.path().to_str().unwrap()),
            (DYN_L2_FEED_KEY_PATH, key.path().to_str().unwrap()),
        ];
        let mut bad_account = full.to_vec();
        bad_account.push((DYN_L2_FEED_RELAY_ACCOUNT, "pool-a-relay"));
        let error = resolve(&bad_account).unwrap_err().to_string();
        assert!(error.contains("--l2-feed-relay-account"), "{error}");
        let mut bad_key = full.to_vec();
        bad_key[2] = (DYN_L2_FEED_KEY_PATH, cert.path().to_str().unwrap());
        bad_key.push((DYN_L2_FEED_RELAY_ACCOUNT, "team-a/pool-a-relay"));
        assert!(matches!(resolve(&bad_key), Err(L2ConfigError::Feed(_))));
    }

    /// A Kubernetes pod UID, as the downward API gives it.
    const POD_UID_VALUE: &str = "6f1c0b4e-2d7a-4c1e-9b8f-3a5d2e7c9f01";

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): the production check names every violation at once, before
    // any file is read (the declaration's directory here does not even exist).
    #[test]
    fn the_production_check_lists_every_violation() {
        let settings = L2Settings::from_lookup(lookup(&[
            (DYN_L2_DISCOVERY_SEED, "HTTP://stargate.l2.test:50051"),
            (DYN_L2_POOL_CONFIG, "/nonexistent-l2-dir/pool.json"),
            (DYN_L2_TLS_INSECURE, "1"),
            (DYN_L2_PRODUCTION_CONFIG_CHECK, "true"),
        ]));
        assert_eq!(settings.production_config_check, ProductionConfigCheck::On);
        let error = settings
            .resolve(lookup(&[(HOSTNAME, "frontend-0")]))
            .unwrap_err();
        let L2ConfigError::Production(violations) = &error else {
            panic!("expected the production check to fail: {error}");
        };
        assert_eq!(violations.len(), 4, "{violations:#?}");
        let message = error.to_string();
        for expected in [
            "L2 production configuration check failed",
            DYN_L2_PRODUCTION_CONFIG_CHECK,
            "--l2-discovery-seed (DYN_L2_DISCOVERY_SEED) \"HTTP://stargate.l2.test:50051\" is \
             plain http",
            "--l2-tls-insecure (DYN_L2_TLS_INSECURE)",
            "no pool token (--l2-token-file, DYN_L2_TOKEN_FILE)",
            "no pod UID",
        ] {
            assert!(message.contains(expected), "{expected}: {message}");
        }
        assert_eq!(message.matches("\n- ").count(), 4, "{message}");

        // Without the check the same settings pass it (and fail on the missing directory).
        let mut unchecked = settings.clone();
        unchecked.production_config_check = ProductionConfigCheck::Off;
        assert!(matches!(
            unchecked.resolve(lookup(&[(HOSTNAME, "frontend-0")])),
            Err(L2ConfigError::Declaration(_))
        ));
    }

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): a production configuration (an https seed verified with
    // the CA, a pool token, the pod UID as the replica ID, the feed) passes the check.
    #[test]
    fn a_production_configuration_passes_the_check() {
        let pool = pool_file(POOL);
        let certified = rcgen::generate_simple_self_signed(vec!["stargate".to_owned()]).unwrap();
        let ca = pool_file(&certified.cert.pem());
        let (cert, key) = feed_files();
        let vars = [
            (DYN_L2_DISCOVERY_SEED, "https://stargate.l2.test:443"),
            (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
            (DYN_L2_TOKEN_FILE, "/var/run/secrets/stargate/token"),
            (DYN_L2_TLS_CA_PATH, ca.path().to_str().unwrap()),
            (DYN_L2_FEED_LISTEN, "4434"),
            (DYN_L2_FEED_CERT_PATH, cert.path().to_str().unwrap()),
            (DYN_L2_FEED_KEY_PATH, key.path().to_str().unwrap()),
            (DYN_L2_FEED_RELAY_ACCOUNT, "team-a/pool-a-relay"),
            (DYN_L2_PRODUCTION_CONFIG_CHECK, "1"),
        ];
        let settings = L2Settings::from_lookup(lookup(&vars));
        let env = [(POD_UID, POD_UID_VALUE), (HOSTNAME, "frontend-0")];
        assert!(
            settings
                .production_config_violations(lookup(&env))
                .is_empty()
        );
        let config = settings.resolve(lookup(&env)).unwrap().unwrap();
        assert_eq!(config.replica_id, POD_UID_VALUE);
        assert!(config.feed.is_some());

        // The operator's way: the ID bound straight from metadata.uid, POD_UID set or not.
        let mut explicit = vars.to_vec();
        explicit.push((DYN_L2_REPLICA_ID, POD_UID_VALUE));
        let settings = L2Settings::from_lookup(lookup(&explicit));
        assert!(
            settings
                .production_config_violations(lookup(&env))
                .is_empty()
        );
        assert!(
            settings
                .production_config_violations(lookup(&[]))
                .is_empty()
        );
        settings.resolve(lookup(&[])).unwrap().unwrap();
    }

    // D-SEC-02 (SRD PSA-01), D-PXY-15 (SRD PXY-07, PRL-07): in production the replica ID is this
    // pod's UID: never the hostname fallback, never another value than POD_UID, always a UUID.
    #[test]
    fn the_production_check_needs_the_pod_uid_as_replica_id() {
        let violation = |explicit: Option<&str>, env: &[(&str, &str)]| {
            replica_id_violation(explicit, &lookup(env))
        };
        assert_eq!(violation(None, &[(POD_UID, POD_UID_VALUE)]), None);
        assert_eq!(violation(Some(POD_UID_VALUE), &[]), None);
        assert_eq!(
            violation(Some(POD_UID_VALUE), &[(POD_UID, POD_UID_VALUE)]),
            None
        );
        // Blank values are unset, as the replica ID fallbacks read them.
        let hostname_only = violation(Some(" "), &[(POD_UID, ""), (HOSTNAME, "frontend-0")]);
        assert!(hostname_only.unwrap().contains("no pod UID"));
        let other = violation(
            Some("7a2d9c3e-0b1f-4e6a-8c5d-1f2e3a4b5c6d"),
            &[(POD_UID, POD_UID_VALUE)],
        )
        .unwrap();
        assert!(other.contains("is not this pod's UID"), "{other}");
        for not_a_uid in [
            violation(Some("frontend-0"), &[]),
            violation(None, &[(POD_UID, "frontend-0")]),
            // Forms a UUID parser takes but a pod UID never has.
            violation(Some("00000000-0000-0000-0000-000000000000"), &[]),
            violation(Some("6f1c0b4e2d7a4c1e9b8f3a5d2e7c9f01"), &[]),
            violation(Some("{6f1c0b4e-2d7a-4c1e-9b8f-3a5d2e7c9f01}"), &[]),
            violation(Some("urn:uuid:6f1c0b4e-2d7a-4c1e-9b8f-3a5d2e7c9f01"), &[]),
        ] {
            assert!(not_a_uid.unwrap().contains("is not a pod UID"));
        }
    }

    // D-SEC-02 (SRD SEC-L2-02), D-PXY-13 (SRD PXY-12, PRC-03): only an http discovery seed is
    // refused (any case), and the flag alone requests nothing.
    #[test]
    fn the_production_check_flag_alone_requests_nothing() {
        assert!(is_plain_http("http://127.0.0.1:50051"));
        assert!(is_plain_http("Http://stargate"));
        assert!(!is_plain_http("https://stargate.l2.test"));
        assert!(!is_plain_http("http"));
        let settings = L2Settings::from_lookup(lookup(&[(DYN_L2_PRODUCTION_CONFIG_CHECK, "on")]));
        assert_eq!(settings.production_config_check, ProductionConfigCheck::On);
        assert!(!settings.is_requested());
        assert!(settings.resolve(lookup(&[])).unwrap().is_none());
        for off in ["0", " ", "No"] {
            let settings =
                L2Settings::from_lookup(lookup(&[(DYN_L2_PRODUCTION_CONFIG_CHECK, off)]));
            assert_eq!(
                settings.production_config_check,
                ProductionConfigCheck::Off,
                "{off:?}"
            );
        }
        assert_eq!(ProductionConfigCheck::from(true), ProductionConfigCheck::On);
        assert_eq!(
            ProductionConfigCheck::from(false),
            ProductionConfigCheck::Off
        );
    }

    // D-SEC-02 (SRD SEC-L2-02, PSA-01): the setting fails closed: a value that is neither truthy
    // nor falsy is a startup error with L2 requested, even for a configuration that would pass
    // the check; without L2 it is ignored like every L2 setting (D-PXY-13).
    #[test]
    fn a_malformed_production_check_value_fails_startup() {
        let pool = pool_file(POOL);
        for typo in ["enabled", "ture", "2"] {
            let settings = L2Settings::from_lookup(lookup(&[
                (DYN_L2_SEED, "127.0.0.1:4433"),
                (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_REPLICA_ID, "pod-1"),
                (DYN_L2_PRODUCTION_CONFIG_CHECK, typo),
            ]));
            assert_eq!(
                settings.production_config_check,
                ProductionConfigCheck::Malformed(typo.to_owned())
            );
            let error = settings.resolve(lookup(&[])).unwrap_err();
            assert!(matches!(error, L2ConfigError::Invalid(_)), "{error}");
            let message = error.to_string();
            assert!(
                message.contains(DYN_L2_PRODUCTION_CONFIG_CHECK)
                    && message.contains(&format!("{typo:?}")),
                "{message}"
            );
        }
        let unrequested =
            L2Settings::from_lookup(lookup(&[(DYN_L2_PRODUCTION_CONFIG_CHECK, "enabled")]));
        assert!(unrequested.resolve(lookup(&[])).unwrap().is_none());
    }

    // D-PXY-15 (SRD PXY-07, PRL-07): with the feed, the replica ID must be the pod UID (or set
    // explicitly): the relay's roster keys on it, so the hostname fallback is refused.
    #[test]
    fn the_feed_needs_the_pod_uid() {
        let pool = pool_file(POOL);
        let (cert, key) = feed_files();
        let resolve = |env: &[(&str, &str)], explicit: Option<&str>| {
            let mut vars = vec![
                (DYN_L2_SEED, "127.0.0.1:4433"),
                (DYN_L2_POOL_CONFIG, pool.path().to_str().unwrap()),
                (DYN_L2_TLS_INSECURE, "1"),
                (DYN_L2_FEED_LISTEN, "4434"),
                (DYN_L2_FEED_CERT_PATH, cert.path().to_str().unwrap()),
                (DYN_L2_FEED_KEY_PATH, key.path().to_str().unwrap()),
                (DYN_L2_FEED_RELAY_ACCOUNT, "team-a/pool-a-relay"),
            ];
            if let Some(explicit) = explicit {
                vars.push((DYN_L2_REPLICA_ID, explicit));
            }
            L2Settings::from_lookup(lookup(&vars)).resolve(lookup(env))
        };
        let error = resolve(&[(HOSTNAME, "frontend-0")], None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(POD_UID), "{error}");
        let config = resolve(&[(POD_UID, "uid-1"), (HOSTNAME, "frontend-0")], None)
            .unwrap()
            .unwrap();
        assert_eq!(config.replica_id, "uid-1");
        let config = resolve(&[(HOSTNAME, "frontend-0")], Some("uid-2"))
            .unwrap()
            .unwrap();
        assert_eq!(config.replica_id, "uid-2");
    }
}
