// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay binary's settings: flags with environment fallbacks, checked before anything starts
//! (SDD 3.6, D-PRL-09; SDD 5, D-DEP-10; SDD 3.7, D-DSC-02; SDD 4.7, D-SEC-02, D-SEC-03). SRD
//! PRL-01, PSA-08, PSA-10, DSC-02, SEC-L2-02.
//!
//! The Dynamo operator renders every value (D-DEP-10); the crate docs list them with the ports,
//! mounts and RBAC. [`RelayArgs::resolve`] checks the rules and reads the CA bundles:
//!
//! - exactly one Stargate target: the environment's replica list (`--seed`, as the frontend's
//!   `--l2-discovery-seed`), or one replica (`--stargate`, tests and single-replica setups);
//! - explicit trust on both sides: the L2 CA (`--stargate-ca`) or, for local development,
//!   `--stargate-insecure`; the proxies' CA (`--feed-ca`) or `--feed-insecure`;
//! - the graph's Dynamo namespaces (`--dynamo-namespace`, at least one), never the shared global
//!   namespace `dynamo`: a graph in it cannot be told from other graphs (D-PRL-09, as main's
//!   Pool Relay operator refuses it);
//! - pod-mode Kubernetes discovery (`DYN_DISCOVERY_BACKEND=kubernetes`, `DYN_KUBE_DISCOVERY_MODE`
//!   unset or `pod`), the mode whose instance IDs the frontend and the workers share (D-PRL-09).
//!
//! Design note (D-PRL-09): the SDD says the graph's namespaces come "from the declaration". The
//! declaration file is the format both pool kinds share (pool-link `control::declaration`, with
//! unknown keys refused, and the operators' conformance copies), and a Dynamo namespace is no
//! announced field, so the operator passes them to the relay as a setting instead
//! (`L2_RELAY_DYNAMO_NAMESPACES`), computed as main's Pool Relay operator computes its sources.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::Parser;
use dynamo_pool_link::auth::TokenProvider;
use dynamo_pool_link::client::{ReplicaTarget, TlsTrust};
use dynamo_pool_link::discovery::{DiscoveryConfig, SeedTrust};
use dynamo_pool_link::relay::RelayTiming;

/// The Dynamo namespace components share when `globalDynamoNamespace` is set (the operator's
/// `GlobalDynamoNamespace`): refused, since it cannot isolate one graph.
pub const GLOBAL_DYNAMO_NAMESPACE: &str = "dynamo";

/// The variable the runtime reads its discovery backend from.
pub const DYN_DISCOVERY_BACKEND: &str = "DYN_DISCOVERY_BACKEND";
/// The variable the runtime reads its Kubernetes discovery mode from.
pub const DYN_KUBE_DISCOVERY_MODE: &str = "DYN_KUBE_DISCOVERY_MODE";

/// Why the settings were refused. The relay does not start with them.
#[derive(Debug, thiserror::Error)]
pub enum RelayConfigError {
    /// A setting is missing, contradicts another, or is malformed.
    #[error("invalid L2 relay configuration: {0}")]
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
    /// pool-link refused a value (a target, a trust bundle, the seed).
    #[error("invalid L2 relay setting: {0}")]
    PoolLink(String),
}

fn invalid<T>(message: impl Into<String>) -> Result<T, RelayConfigError> {
    Err(RelayConfigError::Invalid(message.into()))
}

// D-DEP-10 (SRD MDL-01, PSA-08): what the operator renders for each relay replica.
/// The relay's command line; every flag falls back to the variable named after it.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "dynamo-l2-relay",
    about = "The Dynamo pool relay of L2: announces the pool to every Stargate replica and \
             publishes its state"
)]
pub struct RelayArgs {
    /// The pool declaration file (JSON; the frontends mount the same one), watched for changes.
    #[arg(long, env = "L2_RELAY_DECLARATION")]
    pub declaration: PathBuf,
    /// `https://host[:port]` of the L2 environment's replica list (WatchStargates): every listed
    /// Stargate replica is dialed. Excludes --stargate.
    #[arg(long, env = "L2_RELAY_SEED")]
    pub seed: Option<String>,
    /// `host:port` of one Stargate replica to dial without the list (tests, single-replica
    /// setups). Excludes --seed.
    #[arg(long, env = "L2_RELAY_STARGATE")]
    pub stargate: Option<String>,
    /// With --stargate: the replica's TLS server name; default its host.
    #[arg(long, env = "L2_RELAY_STARGATE_SERVER_NAME")]
    pub stargate_server_name: Option<String>,
    /// PEM bundle of the L2 private CA that signs Stargate's (and the seed's) certificates.
    #[arg(long, env = "L2_RELAY_STARGATE_CA")]
    pub stargate_ca: Option<PathBuf>,
    /// Do not verify Stargate's certificates (local development only); excludes --stargate-ca.
    #[arg(long, env = "L2_RELAY_STARGATE_INSECURE", value_parser = clap::builder::BoolishValueParser::new())]
    pub stargate_insecure: bool,
    /// The relay's projected service-account token, audience `stargate` (the publish right),
    /// re-read on every handshake and token refresh.
    #[arg(long, env = "L2_RELAY_STARGATE_TOKEN")]
    pub stargate_token: Option<PathBuf>,
    /// The relay's projected service-account token, audience `l2-feed`, presented to the
    /// frontends' feed ports; re-read on every connection.
    #[arg(long, env = "L2_RELAY_FEED_TOKEN")]
    pub feed_token: PathBuf,
    /// PEM bundle that signs the frontends' feed certificates.
    #[arg(long, env = "L2_RELAY_FEED_CA")]
    pub feed_ca: Option<PathBuf>,
    /// Do not verify the frontends' feed certificates (local development only: the feed token
    /// then goes to any peer at the dial address); excludes --feed-ca.
    #[arg(long, env = "L2_RELAY_FEED_INSECURE", value_parser = clap::builder::BoolishValueParser::new())]
    pub feed_insecure: bool,
    /// The frontend Service whose EndpointSlices are the proxy roster.
    #[arg(long, env = "L2_RELAY_PROXY_SERVICE")]
    pub proxy_service: String,
    /// The frontend Service's Kubernetes namespace; default `POD_NAMESPACE`.
    #[arg(long, env = "L2_RELAY_PROXY_NAMESPACE")]
    pub proxy_namespace: Option<String>,
    /// The name the frontends' feed certificates carry; default
    /// `<proxy service>.<proxy namespace>.svc`.
    #[arg(long, env = "L2_RELAY_PROXY_SERVER_NAME")]
    pub proxy_server_name: Option<String>,
    /// The frontends' feed port (their `--l2-feed-listen` port).
    #[arg(long, env = "L2_RELAY_FEED_PORT")]
    pub feed_port: u16,
    /// The graph's Dynamo namespaces (repeat the flag, or comma-separate the variable).
    #[arg(
        long = "dynamo-namespace",
        env = "L2_RELAY_DYNAMO_NAMESPACES",
        value_delimiter = ','
    )]
    pub dynamo_namespaces: Vec<String>,
    /// This relay replica's ID; default `POD_UID`.
    #[arg(long, env = "L2_RELAY_REPLICA_ID")]
    pub replica_id: Option<String>,
    /// Address of the HTTP port serving `/metrics`, `/health` (readiness) and `/live`.
    #[arg(long, env = "L2_RELAY_HTTP_HOST", default_value = "0.0.0.0")]
    pub http_host: String,
    /// The HTTP port.
    #[arg(long, env = "L2_RELAY_HTTP_PORT", default_value_t = 8080)]
    pub http_port: u16,
    /// Every control stream sends the full state at least this often, seconds (Q-12).
    #[arg(long, env = "L2_RELAY_FULL_REFRESH_SECS", default_value_t = 30)]
    pub full_refresh_secs: u64,
    /// A proxy's feed report counts for the pool totals within this window, seconds.
    #[arg(long, env = "L2_RELAY_SOURCE_FRESHNESS_SECS", default_value_t = 5)]
    pub source_freshness_secs: u64,
    /// How often the declaration file is read, milliseconds.
    #[arg(long, env = "L2_RELAY_DECLARATION_POLL_MS", default_value_t = 5_000)]
    pub declaration_poll_ms: u64,
}

/// Where the relay's control streams go.
#[derive(Debug, Clone)]
pub enum StargateTarget {
    /// Every replica the environment's list names.
    Discovery(DiscoveryConfig),
    /// One replica.
    Replica(ReplicaTarget),
}

/// The relay's settings, checked and with their files read. Building it starts nothing.
#[derive(Debug, Clone)]
pub struct RelayConfig {
    /// The pool declaration file.
    pub declaration: PathBuf,
    /// The Stargate replicas to hold control streams with.
    pub target: StargateTarget,
    /// How Stargate's certificates are verified.
    pub stargate_trust: TlsTrust,
    /// The Stargate token (audience `stargate`).
    pub stargate_token: Option<TokenProvider>,
    /// The feed token (audience `l2-feed`).
    pub feed_token: TokenProvider,
    /// How the frontends' feed certificates are verified.
    pub feed_trust: TlsTrust,
    /// Whether `feed_trust` may skip verification (development only).
    pub feed_insecure: bool,
    /// The frontend Service and its namespace.
    pub proxy_service: String,
    /// The frontend Service's namespace.
    pub proxy_namespace: String,
    /// The name the feed certificates carry.
    pub proxy_server_name: String,
    /// The frontends' feed port.
    pub feed_port: u16,
    /// The graph's Dynamo namespaces, sorted.
    pub dynamo_namespaces: Vec<String>,
    /// This relay replica's ID.
    pub replica_id: String,
    /// The HTTP address.
    pub http_addr: String,
    /// The relay's timing.
    pub timing: RelayTiming,
    /// How often the declaration file is read.
    pub declaration_poll: Duration,
}

impl RelayArgs {
    // D-DEP-10 (SRD MDL-01, PSA-08), D-PRL-09 (SRD PRL-01): the settings, checked.
    /// Checks the settings and reads the CA bundles. `lookup` is the environment, read for the
    /// defaults (`POD_UID`, `POD_NAMESPACE`) and the discovery mode.
    pub fn resolve(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<RelayConfig, RelayConfigError> {
        check_discovery(&lookup)?;
        let dynamo_namespaces = check_namespaces(&self.dynamo_namespaces)?;
        let nonblank = |value: Option<String>| {
            value
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        let Some(replica_id) =
            nonblank(self.replica_id.clone()).or_else(|| nonblank(lookup("POD_UID")))
        else {
            return invalid("no replica ID: set --replica-id (L2_RELAY_REPLICA_ID) or POD_UID");
        };
        let Some(proxy_namespace) =
            nonblank(self.proxy_namespace.clone()).or_else(|| nonblank(lookup("POD_NAMESPACE")))
        else {
            return invalid(
                "no proxy namespace: set --proxy-namespace (L2_RELAY_PROXY_NAMESPACE) or \
                 POD_NAMESPACE",
            );
        };
        let proxy_service = self.proxy_service.trim().to_owned();
        if proxy_service.is_empty() {
            return invalid("--proxy-service (L2_RELAY_PROXY_SERVICE) must not be empty");
        }
        if self.feed_port == 0 {
            return invalid("--feed-port (L2_RELAY_FEED_PORT) must not be 0");
        }
        let proxy_server_name = nonblank(self.proxy_server_name.clone())
            .unwrap_or_else(|| format!("{proxy_service}.{proxy_namespace}.svc"));

        // D-SEC-02 (SRD SEC-L2-02, PSA-01): the trust is explicit on both sides.
        let stargate_pem = match (&self.stargate_ca, self.stargate_insecure) {
            (Some(path), false) => Some(read(path, "L2 CA bundle")?),
            (None, true) => {
                tracing::warn!(
                    "--stargate-insecure: Stargate's certificate is not verified; use it for \
                     local development only"
                );
                None
            }
            (Some(_), true) => {
                return invalid("--stargate-ca and --stargate-insecure are mutually exclusive");
            }
            (None, false) => {
                return invalid(
                    "the relay needs --stargate-ca (L2_RELAY_STARGATE_CA), or \
                     --stargate-insecure for local development",
                );
            }
        };
        let stargate_trust = match &stargate_pem {
            Some(pem) => TlsTrust::from_pem(pem).map_err(pool_link)?,
            None => TlsTrust::InsecureSkipVerify,
        };
        let feed_trust = match (&self.feed_ca, self.feed_insecure) {
            (Some(path), false) => {
                TlsTrust::from_pem(&read(path, "feed CA bundle")?).map_err(pool_link)?
            }
            (None, true) => {
                tracing::warn!(
                    "--feed-insecure: the frontends' feed certificates are not verified and the \
                     feed token goes to any peer at a roster address; use it for local \
                     development only"
                );
                TlsTrust::InsecureSkipVerify
            }
            (Some(_), true) => {
                return invalid("--feed-ca and --feed-insecure are mutually exclusive");
            }
            (None, false) => {
                return invalid(
                    "the relay needs --feed-ca (L2_RELAY_FEED_CA), or --feed-insecure for local \
                     development",
                );
            }
        };

        // D-SEC-03 (SRD PSA-02, PSA-06): projected tokens, re-read on every use.
        let stargate_token = self.stargate_token.clone().map(TokenProvider::File);
        if stargate_token.is_none() {
            tracing::warn!(
                "no Stargate token (--stargate-token): only a Stargate that accepts \
                 unauthenticated relays will take this relay's announcement"
            );
        }

        // D-DSC-02 (SRD DSC-02), D-PXY-01 (SRD PXY-01): the environment's list, or one replica.
        let target = match (nonblank(self.seed.clone()), nonblank(self.stargate.clone())) {
            (Some(seed), None) => {
                if self.stargate_server_name.is_some() {
                    return invalid("--stargate-server-name applies to --stargate only");
                }
                let mut discovery = DiscoveryConfig::new(seed);
                discovery.token = stargate_token.clone();
                discovery.trust = match &stargate_pem {
                    Some(pem) => SeedTrust::from_pem(pem).map_err(pool_link)?,
                    None => SeedTrust::Platform,
                };
                discovery.validate().map_err(pool_link)?;
                StargateTarget::Discovery(discovery)
            }
            (None, Some(stargate)) => {
                let target = match nonblank(self.stargate_server_name.clone()) {
                    Some(server_name) => ReplicaTarget::new(stargate, server_name),
                    None => ReplicaTarget::from_dial_addr(stargate),
                };
                target.validate().map_err(pool_link)?;
                StargateTarget::Replica(target)
            }
            (Some(_), Some(_)) => {
                return invalid("--seed and --stargate are mutually exclusive");
            }
            (None, None) => {
                return invalid("the relay needs --seed (L2_RELAY_SEED) or --stargate");
            }
        };

        let timing = RelayTiming {
            full_refresh: Duration::from_secs(self.full_refresh_secs),
            source_freshness: Duration::from_secs(self.source_freshness_secs),
            ..RelayTiming::default()
        };
        if self.full_refresh_secs == 0 || self.source_freshness_secs == 0 {
            return invalid("--full-refresh-secs and --source-freshness-secs must not be 0");
        }
        if self.declaration_poll_ms == 0 {
            return invalid("--declaration-poll-ms must not be 0");
        }
        Ok(RelayConfig {
            declaration: self.declaration.clone(),
            target,
            stargate_trust,
            stargate_token,
            feed_token: TokenProvider::File(self.feed_token.clone()),
            feed_trust,
            feed_insecure: self.feed_insecure,
            proxy_service,
            proxy_namespace,
            proxy_server_name,
            feed_port: self.feed_port,
            dynamo_namespaces,
            replica_id,
            http_addr: format!("{}:{}", self.http_host, self.http_port),
            timing,
            declaration_poll: Duration::from_millis(self.declaration_poll_ms),
        })
    }
}

fn pool_link(error: impl std::fmt::Display) -> RelayConfigError {
    RelayConfigError::PoolLink(error.to_string())
}

fn read(path: &Path, what: &'static str) -> Result<Vec<u8>, RelayConfigError> {
    std::fs::read(path).map_err(|source| RelayConfigError::Read {
        what,
        path: path.to_owned(),
        source,
    })
}

// D-PRL-09 (SRD PRL-01, PRL-03): the relay reads instance IDs the frontend and the workers share.
/// Refuses every discovery but pod-mode Kubernetes discovery: `DYN_DISCOVERY_BACKEND` must be
/// `kubernetes`, and `DYN_KUBE_DISCOVERY_MODE` unset or `pod` (container mode registers each
/// container on its own, and main's Pool Relay operator refuses it as well).
pub fn check_discovery(lookup: &impl Fn(&str) -> Option<String>) -> Result<(), RelayConfigError> {
    let backend = lookup(DYN_DISCOVERY_BACKEND).map(|value| value.trim().to_owned());
    if backend.as_deref() != Some("kubernetes") {
        return invalid(format!(
            "the Dynamo L2 relay requires Kubernetes discovery in pod mode: \
             {DYN_DISCOVERY_BACKEND} is {backend:?}, expected \"kubernetes\""
        ));
    }
    match lookup(DYN_KUBE_DISCOVERY_MODE).map(|value| value.trim().to_owned()) {
        None => Ok(()),
        Some(mode) if mode.is_empty() || mode == "pod" => Ok(()),
        Some(mode) => invalid(format!(
            "the Dynamo L2 relay requires Kubernetes discovery in pod mode: \
             {DYN_KUBE_DISCOVERY_MODE} is {mode:?}, expected \"pod\""
        )),
    }
}

// D-PRL-09 (SRD PRL-01): only the graph's own namespaces; never the shared global one.
/// The graph's Dynamo namespaces, trimmed and sorted: at least one, no blank or duplicate one,
/// and never [`GLOBAL_DYNAMO_NAMESPACE`] (a graph with `globalDynamoNamespace` shares it with
/// every other such graph, so its relay could not tell its own workers from theirs).
pub fn check_namespaces(namespaces: &[String]) -> Result<Vec<String>, RelayConfigError> {
    let mut checked: Vec<String> = namespaces
        .iter()
        .map(|namespace| namespace.trim().to_owned())
        .collect();
    if checked.is_empty() {
        return invalid(
            "the relay needs the graph's Dynamo namespaces (--dynamo-namespace, \
             L2_RELAY_DYNAMO_NAMESPACES)",
        );
    }
    if checked.iter().any(String::is_empty) {
        return invalid("a Dynamo namespace must not be blank");
    }
    if checked
        .iter()
        .any(|namespace| namespace == GLOBAL_DYNAMO_NAMESPACE)
    {
        return invalid(format!(
            "the Dynamo namespace {GLOBAL_DYNAMO_NAMESPACE:?} is the shared global namespace \
             (globalDynamoNamespace): the relay cannot isolate one graph in it"
        ));
    }
    checked.sort();
    let before = checked.len();
    checked.dedup();
    if checked.len() != before {
        return invalid("duplicate Dynamo namespace");
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn lookup(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        move |name| vars.get(name).cloned()
    }

    const KUBE: [(&str, &str); 3] = [
        (DYN_DISCOVERY_BACKEND, "kubernetes"),
        ("POD_UID", "relay-uid-1"),
        ("POD_NAMESPACE", "team-a"),
    ];

    fn args(extra: &[&str]) -> RelayArgs {
        let mut argv = vec![
            "dynamo-l2-relay",
            "--declaration",
            "/etc/l2/pool.json",
            "--stargate",
            "127.0.0.1:4433",
            "--stargate-insecure",
            "--feed-token",
            "/var/run/secrets/l2-feed/token",
            "--feed-insecure",
            "--proxy-service",
            "pool-a-frontend",
            "--feed-port",
            "4434",
            "--dynamo-namespace",
            "team-a-pool-a",
        ];
        argv.extend_from_slice(extra);
        RelayArgs::try_parse_from(argv).unwrap()
    }

    #[test]
    fn a_complete_configuration_resolves() {
        let config = args(&[]).resolve(lookup(&KUBE)).unwrap();
        assert_eq!(config.replica_id, "relay-uid-1");
        assert_eq!(config.proxy_namespace, "team-a");
        assert_eq!(config.proxy_server_name, "pool-a-frontend.team-a.svc");
        assert_eq!(config.dynamo_namespaces, ["team-a-pool-a"]);
        assert!(matches!(config.target, StargateTarget::Replica(_)));
        assert!(matches!(
            config.stargate_trust,
            TlsTrust::InsecureSkipVerify
        ));
        assert_eq!(config.http_addr, "0.0.0.0:8080");
        assert_eq!(config.timing.full_refresh, Duration::from_secs(30));
    }

    // D-PRL-09 (SRD PRL-01, PRL-03): pod-mode Kubernetes discovery only.
    #[test]
    fn only_pod_mode_kubernetes_discovery_is_accepted() {
        assert!(check_discovery(&lookup(&[(DYN_DISCOVERY_BACKEND, "kubernetes")])).is_ok());
        assert!(
            check_discovery(&lookup(&[
                (DYN_DISCOVERY_BACKEND, "kubernetes"),
                (DYN_KUBE_DISCOVERY_MODE, "pod"),
            ]))
            .is_ok()
        );
        for refused in [
            vec![],
            vec![(DYN_DISCOVERY_BACKEND, "etcd")],
            vec![(DYN_DISCOVERY_BACKEND, "file")],
            vec![
                (DYN_DISCOVERY_BACKEND, "kubernetes"),
                (DYN_KUBE_DISCOVERY_MODE, "container"),
            ],
        ] {
            let error = check_discovery(&lookup(&refused)).unwrap_err().to_string();
            assert!(error.contains("pod mode"), "{refused:?}: {error}");
        }
        let error = args(&[])
            .resolve(lookup(&[("POD_UID", "x"), ("POD_NAMESPACE", "y")]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("Kubernetes discovery"), "{error}");
    }

    // D-PRL-09 (SRD PRL-01): the graph's namespaces only, never the global one.
    #[test]
    fn namespaces_are_scoped_and_the_global_one_is_refused() {
        assert_eq!(
            check_namespaces(&[" b ".into(), "a".into()]).unwrap(),
            ["a", "b"]
        );
        for refused in [
            vec![],
            vec![" ".to_owned()],
            vec!["dynamo".to_owned()],
            vec!["a".to_owned(), "dynamo".to_owned()],
            vec!["a".to_owned(), "a".to_owned()],
        ] {
            assert!(check_namespaces(&refused).is_err(), "{refused:?}");
        }
        let error = args(&["--dynamo-namespace", "dynamo"])
            .resolve(lookup(&KUBE))
            .unwrap_err()
            .to_string();
        assert!(error.contains("globalDynamoNamespace"), "{error}");
        // Comma-separated, as the operator's variable carries them.
        let parsed = RelayArgs::try_parse_from([
            "dynamo-l2-relay",
            "--declaration",
            "/p",
            "--feed-token",
            "/t",
            "--proxy-service",
            "s",
            "--feed-port",
            "1",
            "--dynamo-namespace",
            "ns-a,ns-b",
        ])
        .unwrap();
        assert_eq!(parsed.dynamo_namespaces, ["ns-a", "ns-b"]);
    }

    // D-SEC-02 (SRD SEC-L2-02): explicit trust on both sides; one Stargate target.
    #[test]
    fn trust_and_target_rules() {
        let base = |extra: &[&str]| {
            let mut argv = vec![
                "dynamo-l2-relay",
                "--declaration",
                "/p",
                "--feed-token",
                "/t",
                "--proxy-service",
                "s",
                "--feed-port",
                "4434",
                "--dynamo-namespace",
                "ns",
            ];
            argv.extend_from_slice(extra);
            RelayArgs::try_parse_from(argv)
                .unwrap()
                .resolve(lookup(&KUBE))
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };
        assert!(base(&["--stargate", "h:1", "--feed-insecure"]).contains("--stargate-ca"));
        assert!(base(&["--stargate", "h:1", "--stargate-insecure"]).contains("--feed-ca"));
        assert!(
            base(&[
                "--stargate",
                "h:1",
                "--seed",
                "https://s",
                "--stargate-insecure",
                "--feed-insecure"
            ])
            .contains("mutually exclusive")
        );
        assert!(
            base(&["--stargate-insecure", "--feed-insecure"]).contains("--seed (L2_RELAY_SEED)")
        );
    }

    // D-DSC-02 (SRD DSC-02): the seed is read with the Stargate token.
    #[test]
    fn the_seed_carries_the_stargate_token() {
        let config = RelayArgs::try_parse_from([
            "dynamo-l2-relay",
            "--declaration",
            "/p",
            "--seed",
            "https://stargate.l2.example",
            "--stargate-insecure",
            "--stargate-token",
            "/var/run/secrets/stargate/token",
            "--feed-token",
            "/t",
            "--feed-insecure",
            "--proxy-service",
            "s",
            "--feed-port",
            "4434",
            "--dynamo-namespace",
            "ns",
        ])
        .unwrap()
        .resolve(lookup(&KUBE))
        .unwrap();
        let StargateTarget::Discovery(discovery) = config.target else {
            panic!("expected the discovery target");
        };
        assert!(matches!(discovery.token, Some(TokenProvider::File(_))));
    }
}
