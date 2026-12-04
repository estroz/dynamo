// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! L2 configuration of the Dynamo frontend: the `--l2-*` settings and the pool declaration file
//! (SDD 3.5, D-PXY-13; SDD 3.6, D-PRL-01, D-PRL-06; SDD 4.7, D-SEC-02, D-SEC-03).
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
//! | `--l2-seed` | `DYN_L2_SEED` | `host:port` of the Stargate replica (or its regional ingress) to dial |
//! | `--l2-pool-config` | `DYN_L2_POOL_CONFIG` | Path of the pool declaration file (JSON, below) |
//! | `--l2-token-file` | `DYN_L2_TOKEN_FILE` | Projected service-account token (audience `stargate`), re-read on every handshake |
//! | `--l2-replica-id` | `DYN_L2_REPLICA_ID` | This replica's ID; default `POD_UID`, else `HOSTNAME`, else `/etc/hostname`. Must be unique per frontend process: two processes with one ID displace each other at Stargate (the newer incarnation wins), so set `POD_UID` from the downward API (`metadata.uid`) and never rely on `HOSTNAME` where two frontends share a hostname |
//! | `--l2-tls-ca-path` | `DYN_L2_TLS_CA_PATH` | PEM bundle of the L2 private CA that signs Stargate's certificate |
//! | `--l2-tls-server-name` | `DYN_L2_TLS_SERVER_NAME` | TLS SNI and certificate name of the seed; default the seed's host (`stargate` for an IP or `localhost`) |
//! | `--l2-tls-insecure` | `DYN_L2_TLS_INSECURE` | Skip certificate verification; local development only |
//!
//! D-PXY-13 (SRD PXY-12, PRC-03): L2 is requested only when the seed or the pool config is set (a
//! blank value counts as unset). With neither, [`L2Settings::resolve`] returns `None` and the
//! frontend starts nothing; the other settings are then ignored with a warning. When L2 is
//! requested, both are required, and the trust must be explicit: exactly one of a CA bundle or
//! the insecure mode. The launcher checks the same rules on the flags.
//!
//! # Pool declaration file
//!
//! JSON, one object, unknown fields refused; read by pool-link
//! (`dynamo_pool_link::control::read_declaration`, the one bounded reader and parser both pool
//! proxies use, D-DEP-01), with this proxy's kind, `dynamo`, and at most 256 KiB. Every replica of the pool mounts the
//! same file (the L2 pool chart's values or a field on the DGD's frontend, D-PRL-06), so every
//! replica announces the same declaration:
//!
//! ```json
//! {
//!   "backend_kind": "dynamo",
//!   "features": ["kv_aware_selection"],
//!   "routing_key": "team-a",
//!   "models": [{"name": "Qwen/Qwen3-0.6B", "metadata": {"tier": "standard"}}],
//!   "desired_state": "active",
//!   "weight": 100
//! }
//! ```
//!
//! pool-link's module docs (`control::declaration`) state the rules; the reader also checks that
//! the declaration fits one `poolHello` with this replica's ID, so a bad file fails startup. The running tunnel
//! watches the file and announces changes (`super::start`).
//!
//! Design note (D-PRL-06): the SDD leaves the file format open; JSON is used because both proxies
//! already link `serde_json` and a Helm value renders to it with `toJson`.

use std::path::PathBuf;
use std::time::Duration;

use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::{ReplicaTarget, TlsTrust, TunnelClientConfig, TunnelError};
use dynamo_pool_link::control::{DeclarationFileError, PoolDeclaration, read_declaration};
use dynamo_pool_link::names::BackendKind;

/// `--l2-seed`: `host:port` of the Stargate replica to dial.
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

/// Every L2 variable, in the order of the module table.
pub const L2_ENV_VARS: [&str; 7] = [
    DYN_L2_SEED,
    DYN_L2_POOL_CONFIG,
    DYN_L2_TOKEN_FILE,
    DYN_L2_REPLICA_ID,
    DYN_L2_TLS_CA_PATH,
    DYN_L2_TLS_SERVER_NAME,
    DYN_L2_TLS_INSECURE,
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
}

// D-PXY-13 (SRD PXY-12, PRC-03): the raw settings; nothing is read or started from them unless
// L2 is requested.
/// The `DYN_L2_*` settings as given, before any file is read. Blank values are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct L2Settings {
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
}

impl L2Settings {
    /// The settings in this process's environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// The settings read through `lookup` (a variable name to its value).
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            seed: lookup(DYN_L2_SEED),
            pool_config: lookup(DYN_L2_POOL_CONFIG).map(PathBuf::from),
            token_file: lookup(DYN_L2_TOKEN_FILE).map(PathBuf::from),
            replica_id: lookup(DYN_L2_REPLICA_ID),
            tls_ca_path: lookup(DYN_L2_TLS_CA_PATH).map(PathBuf::from),
            tls_server_name: lookup(DYN_L2_TLS_SERVER_NAME),
            tls_insecure: lookup(DYN_L2_TLS_INSECURE)
                .is_some_and(|value| dynamo_runtime::config::is_truthy(&value)),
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
            seed: text(self.seed),
            pool_config: path(self.pool_config),
            token_file: path(self.token_file),
            replica_id: text(self.replica_id),
            tls_ca_path: path(self.tls_ca_path),
            tls_server_name: text(self.tls_server_name),
            tls_insecure: self.tls_insecure,
        }
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): only the seed and the pool config turn L2 on.
    /// Whether L2 is requested: the seed or the pool config is set.
    pub fn is_requested(&self) -> bool {
        self.seed.is_some() || self.pool_config.is_some()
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
                    "L2 settings are ignored without {DYN_L2_SEED} and {DYN_L2_POOL_CONFIG} \
                     (--l2-seed, --l2-pool-config)"
                );
            }
            return Ok(None);
        }
        let invalid = |message: String| Err(L2ConfigError::Invalid(message));
        let (Some(seed), Some(pool_path)) = (&self.seed, &self.pool_config) else {
            return invalid(format!(
                "--l2-seed ({DYN_L2_SEED}) and --l2-pool-config ({DYN_L2_POOL_CONFIG}) must be \
                 set together"
            ));
        };

        // D-PXY-01 (SRD PXY-01): one Stargate replica for this slice; following the discovered
        // set is D-DSC-03.
        let target = match &self.tls_server_name {
            Some(server_name) => ReplicaTarget::new(seed.clone(), server_name.clone()),
            None => ReplicaTarget::from_dial_addr(seed.clone()),
        };
        target.validate()?;

        // D-SEC-02 (SRD SEC-L2-02, PSA-01): the trust is explicit.
        let tls = match (&self.tls_ca_path, self.tls_insecure) {
            (Some(path), false) => {
                let pem = std::fs::read(path).map_err(|source| L2ConfigError::Read {
                    what: "L2 CA bundle",
                    path: path.clone(),
                    source,
                })?;
                TlsTrust::from_pem(&pem)?
            }
            (None, true) => {
                tracing::warn!(
                    "{DYN_L2_TLS_INSECURE} is set: Stargate's certificate is not verified; \
                     use it for local development only"
                );
                TlsTrust::InsecureSkipVerify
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

        // D-PRL-06 (SRD DSC-11): pool-link's bounded reader, with the `poolHello` size check.
        let read = read_declaration(pool_path, BackendKind::Dynamo, &replica_id)?;
        if !read.unknown_features.is_empty() {
            tracing::warn!(
                unknown = ?read.unknown_features,
                "L2 pool declaration names features this build does not know; they are not \
                 announced"
            );
        }
        let pool = read.declaration;
        Ok(Some(L2Config {
            target,
            pool,
            pool_path: pool_path.clone(),
            replica_id,
            token,
            tls,
        }))
    }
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

/// The L2 configuration, checked and with its files read. Building it starts nothing.
#[derive(Debug, Clone)]
pub struct L2Config {
    /// The Stargate replica to dial (the seed).
    pub target: ReplicaTarget,
    /// The pool declaration, validated.
    pub pool: PoolDeclaration,
    /// The declaration file, watched for changes and deletion while the tunnel runs.
    pub pool_path: PathBuf,
    /// This replica's ID, sent in the handshake.
    pub replica_id: String,
    /// The pool token, if configured.
    pub token: Option<TokenProvider>,
    /// How Stargate's certificate is verified.
    pub tls: TlsTrust,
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
    fn seed_and_pool_config_go_together() {
        for vars in [
            &[(DYN_L2_SEED, "stargate:4433")][..],
            &[(DYN_L2_POOL_CONFIG, "/etc/l2/pool.json")][..],
        ] {
            let settings = L2Settings::from_lookup(lookup(vars));
            assert!(settings.is_requested());
            let error = settings.resolve(lookup(&[])).unwrap_err().to_string();
            assert!(error.contains("must be set together"), "{error}");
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
        assert_eq!(config.target.dial_addr, "stargate.us-east.l2.test:4433");
        assert_eq!(config.target.server_name, "stargate-0.us-east.l2.test");
        assert_eq!(config.replica_id, "uid-1");
        assert!(matches!(config.token, Some(TokenProvider::File(_))));
        assert!(matches!(config.tls, TlsTrust::Roots(ref roots) if roots.len() == 1));
        assert_eq!(config.pool.models[0].name, "model-a");
        assert_eq!(config.pool.backend_kind, BackendKind::Dynamo);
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
        assert_eq!(config.target.server_name, "stargate");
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

    // D-PRL-06 (SRD DSC-11): the file is read by pool-link's parser with this proxy's kind.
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
