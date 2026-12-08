// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! L2 configuration of the Dynamo frontend: the `--l2-*` settings and the pool declaration file
//! (SDD 3.5, D-PXY-13; SDD 3.6, D-PRL-01, D-PRL-02; SDD 2.1, D-DEP-01; SDD 3.7, D-DSC-02; SDD 4.7,
//! D-SEC-02, D-SEC-03).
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
//! | `--l2-replica-id` | `DYN_L2_REPLICA_ID` | This replica's ID; default `POD_UID`, else `HOSTNAME`, else `/etc/hostname`. Must be unique per frontend process: two processes with one ID displace each other at Stargate (the newer incarnation wins), so set `POD_UID` from the downward API (`metadata.uid`) and never rely on `HOSTNAME` where two frontends share a hostname |
//! | `--l2-tls-ca-path` | `DYN_L2_TLS_CA_PATH` | PEM bundle of the L2 private CA that signs Stargate's certificates: the tunnels' and the discovery seed's |
//! | `--l2-tls-server-name` | `DYN_L2_TLS_SERVER_NAME` | With `--l2-seed` only: TLS SNI and certificate name of that replica; default its host (`stargate` for an IP or `localhost`). Listed replicas are dialed with the SNI the list names |
//! | `--l2-tls-insecure` | `DYN_L2_TLS_INSECURE` | Skip the tunnels' certificate verification; local development only |
//! | `--l2-input-tps-capacity` | `DYN_L2_INPUT_TPS_CAPACITY` | This replica's prefill capacity in input tokens per second, published as `max_input_tps` (see below); unset: unknown |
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
//! D-PXY-05 (SRD PXY-08): `/health`, the readiness probe, reports not ready until the replica first
//! becomes a member of a Stargate replica (unless the declaration file does not exist at start:
//! then the frontend is withdrawn and ready for direct clients, see below). A replica that starts
//! while Stargate is unreachable (a rollout during an outage) therefore stays not ready, and out
//! of its Service's endpoints for direct clients too, until Stargate is back; a rollout pauses
//! instead of replacing serving pods.
//!
//! D-DSC-02 (SRD DSC-02), D-SEC-02 (SRD SEC-L2-02): the discovery seed is the environment's, never
//! the pool's: adding a Stargate replica or region changes no pool setting. An `https` seed is
//! verified against the configured CA bundle when one is given (the tunnels' bundle, through
//! pool-link's `SeedTrust::from_pem`), else against the platform's roots, as Pylon does. The
//! insecure mode is the tunnels' only and never reaches the seed: with it, an `https` seed is
//! verified against the platform's roots (logged), and an `http` seed (development only) is read
//! without TLS.
//!
//! # Pool declaration file
//!
//! JSON, one object, unknown fields refused; read by pool-link
//! (`dynamo_pool_link::control::read_declaration`, the one bounded reader and parser both pool
//! proxies use, D-DEP-01), with this proxy's kind, `dynamo`, and at most 256 KiB. Every replica of the pool mounts the
//! same file (the L2 pool chart's values or a field on the DGD's frontend, D-PRL-01), so every
//! replica announces the same declaration:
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
//! `generation` is stamped by the automation that delivers the file, never written by the pool's
//! owner: an opaque number that rises whenever the declaration is created or replaced (on
//! Kubernetes, the owning resource's creation time in Unix milliseconds).
//!
//! pool-link's module docs (`control::declaration`) state the rules; the reader also checks that
//! the declaration fits one `poolHello` with this replica's ID, so a bad file fails startup. The
//! running tunnel watches the file and announces changes (`super::start`).
//!
//! A file that does not exist at start, in a directory that does (D-PRL-02, D-PRL-01; for
//! example a ConfigMap volume whose key the operator has not written yet, or removed), does not
//! fail startup: the frontend starts withdrawn. It announces nothing and dials no Stargate replica, `/health` is ready for direct
//! clients (as after a withdraw, D-PXY-05), and the first valid declaration that appears joins,
//! with or without a `generation`. A missing directory (a mistyped `--l2-pool-config`, or a
//! volume that was never mounted) still fails startup, as does a file that exists but cannot be
//! read or is not a valid declaration. The frontend reports itself withdrawn meanwhile
//! (`dynamo_frontend_l2_withdrawn{cause="undeclared"}`, `super::metrics`).
//!
//! Design note (D-PRL-02, D-PXY-05): the SDD does not say what a proxy does when its declaration
//! is missing at start. A missing file is what every replica sees after a deletion (D-DEP-13
//! removes the key), so it is handled as a deletion that came before the start: there is no
//! declaration to announce and nothing to withdraw, the frontend keeps serving direct clients,
//! and a pod restarted during a removal neither crash-loops nor announces a deleted pool. A
//! frontend that never announced withdrew nothing, so any valid declaration joins, without
//! waiting for a higher generation. Only a missing file counts: the directory it is in must
//! exist (a ConfigMap volume's mount point exists without the key), so a mistyped path or a
//! volume that was never mounted still fails startup instead of leaving a replica ready and
//! undeclared for ever. This needs the volume to mount the whole ConfigMap (no `items` naming
//! the key, or `optional`): with `items` naming a removed key, the kubelet does not start the pod.
//!
//! Withdrawing a pool (D-PRL-02, SRD PRL-02): a declaration file that disappears (missing on two
//! polls in a row, about 10 s) is a deleted declaration, and every replica sends `withdraw`, which
//! removes the pool from Stargate at once. When the file is mounted from a ConfigMap, delete the
//! declaration by removing its key from the ConfigMap (the kubelet then removes the file from every
//! replica's mount). Deleting the whole ConfigMap usually leaves the mounted file in place: nothing
//! is withdrawn, and the pool leaves Stargate only when its proxies stop, through the lease. A
//! replica's own shutdown never withdraws the pool.
//!
//! Rejoining (D-PRL-02): `withdraw` carries the declaration's `generation`, and Stargate refuses
//! older generations of a withdrawn pool. The frontend keeps reading the file after a withdraw:
//! when it comes back with a higher `generation` (strictly higher; after withdrawing a
//! declaration without one, any generation), the declaration was recreated: the pool is
//! announced again in full and the tunnels are dialed again, without a restart, and `/health`
//! stays ready throughout (the first-join gate applies only to a new process). With the same, a
//! lower or no `generation`, the pool stays withdrawn (logged once per change of the file) until
//! a higher generation arrives or the process restarts. A replica also withdraws when Stargate
//! refuses its announcement with `pool withdrawn` (a sibling replica read the deletion first);
//! it then closes its tunnels and follows the same rule.
//!
//! The declaration has no desired state (SDD 0.62: D-PRL-06 retired). Drains are managed top-down:
//! Stargate holds them from the L2 control plane and sends the pool's drain on each control
//! stream (D-SG-23); the frontend reports its models draining to that Stargate replica and keeps
//! serving what reaches it (`super::start`). Files rendered earlier carry
//! `"desired_state": "active"`; pool-link accepts and ignores `desired_state`,
//! `drain_started_unix_ms` and `drain_deadline_unix_ms` with any value, so they keep loading, and
//! a `draining` value there drains nothing.
//!
//! Design note (D-PRL-01, D-DEP-01): the SDD leaves the file format open; JSON is used because both
//! proxies already link `serde_json` and a Helm value renders to it with `toJson`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::{ReplicaTarget, TlsTrust, TunnelClientConfig, TunnelError};
use dynamo_pool_link::control::{DeclarationFileError, PoolDeclaration, read_declaration};
use dynamo_pool_link::discovery::{DiscoveryConfig, DiscoveryError, SeedTrust};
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

/// Every L2 variable, in the order of the module table.
pub const L2_ENV_VARS: [&str; 9] = [
    DYN_L2_DISCOVERY_SEED,
    DYN_L2_SEED,
    DYN_L2_POOL_CONFIG,
    DYN_L2_TOKEN_FILE,
    DYN_L2_REPLICA_ID,
    DYN_L2_TLS_CA_PATH,
    DYN_L2_TLS_SERVER_NAME,
    DYN_L2_TLS_INSECURE,
    DYN_L2_INPUT_TPS_CAPACITY,
];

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
    /// The seed, server name or trust bundle was refused by the tunnel client.
    #[error("invalid L2 tunnel setting: {0}")]
    Tunnel(#[from] TunnelError),
    /// The discovery seed or its trust bundle was refused by the replica-list follower.
    #[error("invalid L2 discovery setting: {0}")]
    Discovery(#[from] DiscoveryError),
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
        // token. The frontend has no production-mode flag to refuse this under, so it is loud.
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

        let replica_id = match &self.replica_id {
            Some(replica_id) => replica_id.clone(),
            None => default_replica_id(&lookup).ok_or_else(|| {
                L2ConfigError::Invalid(format!(
                    "no replica ID: set --l2-replica-id ({DYN_L2_REPLICA_ID}), {POD_UID} or \
                     {HOSTNAME}"
                ))
            })?,
        };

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
        // the `poolHello` size check.
        // D-PRL-02 (SRD PRL-02, DSC-07): a file that does not exist yet, in a directory that
        // does (a ConfigMap volume without the key), starts the frontend withdrawn; a missing
        // directory (a mistyped path, a volume that was never mounted), and any other read or
        // parse error, fails startup.
        let pool = match read_declaration(pool_path, BackendKind::Dynamo, &replica_id) {
            Ok(read) => {
                if !read.unknown_features.is_empty() {
                    tracing::warn!(
                        unknown = ?read.unknown_features,
                        "L2 pool declaration names features this build does not know; they are \
                         not announced"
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
                     the frontend starts withdrawn: it announces nothing and dials no Stargate \
                     replica until a valid declaration appears at {}, and serves direct HTTP \
                     clients meanwhile",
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
        }))
    }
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

/// Which seed the settings name, before the trust is read.
enum Seed<'a> {
    Discovery(&'a String),
    Replica(ReplicaTarget),
}

/// `POD_UID`, else `HOSTNAME`, else `/etc/hostname`; blank values are skipped.
fn default_replica_id(lookup: &impl Fn(&str) -> Option<String>) -> Option<String> {
    let nonblank = |value: String| {
        let value = value.trim().to_owned();
        (!value.is_empty()).then_some(value)
    };
    lookup(POD_UID)
        .and_then(nonblank)
        .or_else(|| lookup(HOSTNAME).and_then(nonblank))
        .or_else(|| {
            std::fs::read_to_string("/etc/hostname")
                .ok()
                .and_then(nonblank)
        })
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
    /// starts withdrawn, and joins when a valid declaration appears in [`Self::pool_path`]).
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
    // not exist yet, in a directory that does, resolves without a declaration (the frontend starts
    // withdrawn); its path is kept.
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
}
