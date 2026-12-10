// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! D-PXY-13 (SRD PXY-12, PRC-03) at the crate level: the policy modules are inert.
//!
//! The Dynamo frontend also runs with no L2 at all, so linking pool-link must change nothing there
//! (SDD 3.5, D-PXY-13). The modules `names`, `headers`, `refusal`, `state` and `conversation_key`
//! are pure functions and types: none of them may spawn a task or thread, open a socket or a file,
//! start a process, sleep, or read the environment or the clock. This test enforces that on their
//! source, so a later edit that adds I/O fails CI instead of silently changing the frontend.
//! (`refusal::retry_after_millis` takes the current time as a parameter for this reason.)
//!
//! `lib.rs` is scanned too, so the crate root cannot start anything on load. The transport modules
//! (`wire`, `client`, `auth`, `control`, `relay`, `feed`, `discovery`) do I/O by design and start
//! only when the caller asks (D-PXY-13's flag gating, tested in the frontend, D-TST-02). The policy
//! modules use `wire`'s plain data types and frame codec only.
//!
//! For `client`, `auth`, `control`, `relay`, `feed` and `discovery` this file checks the "only
//! when the caller asks" half: building a `TunnelClient`, a `ReplicaTunnel`, a `TokenProvider`, a
//! `Relay`, a `FeedServer`, a `FeedClient`, a `Discovery` or a `TunnelSet` works with no async
//! runtime at all (so it cannot spawn a task or bind a socket), and their source starts tasks only
//! at the three sites inside `TunnelConnection::serve`, the two inside `Discovery::run` and
//! `TunnelSet::run`, the one inside `BoundFeedServer::serve` and the one inside `FeedClient::run`,
//! and holds no process-wide lazy state.
//!
//! This is a source lint, not a proof: it catches the usual forms (`tokio::spawn`, `std::fs`,
//! `.await`, `SystemTime::now`, grouped `std::{..}` imports, lazily initialized statics), after
//! removing line and block comments. The `dynamo` feature's dependency (`dynamo-metrics`) brings
//! Prometheus statics into the build; they stay inert unless the conversion is called, and the
//! conversion only reads the frame it is given.

const POLICY_MODULES: [(&str, &str); 6] = [
    ("lib", include_str!("../src/lib.rs")),
    ("names", include_str!("../src/names.rs")),
    ("headers", include_str!("../src/headers.rs")),
    ("refusal", include_str!("../src/refusal.rs")),
    ("state", include_str!("../src/state.rs")),
    (
        "conversation_key",
        include_str!("../src/conversation_key.rs"),
    ),
];

/// Tokens that would mean a task, a thread, I/O, a process, sleeping or ambient state.
const FORBIDDEN: [&str; 30] = [
    "tokio",
    "spawn",
    "std::thread",
    "std::net",
    "std::fs",
    "std::io",
    "std::process",
    "std::env",
    // A grouped import (`use std::{env, fs}`) could hide any of the above.
    "std::{",
    "env!(",
    "option_env!(",
    "File::",
    "TcpStream",
    "UdpSocket",
    "quinn",
    "reqwest",
    "hyper",
    "capnp",
    "async ",
    ".await",
    "sleep(",
    "SystemTime::now",
    "Instant::now",
    "static mut",
    "lazy_static",
    "LazyLock",
    "OnceLock",
    "OnceCell",
    "thread_local",
    "extern crate",
];

/// The only allowed matches: the micro-benchmarks in `conversation_key` time themselves, and a
/// `state` test takes a monotonic reference point.
const ALLOWED: [(&str, &str); 3] = [
    ("conversation_key", "use std::time::Instant;"),
    ("conversation_key", "let start = Instant::now();"),
    // The RateBaseline test needs a monotonic reference; RateBaseline itself takes `now`.
    ("state", "let start = Instant::now();"),
];

/// Replace every `/* ... */` block comment (nested ones included) by spaces, keeping newlines so
/// line numbers stay right. String literals are not special-cased: a `/*` inside a string would
/// blank code after it, so the policy modules must not contain one (checked below).
fn strip_block_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let (mut depth, mut i) = (0usize, 0usize);
    while i < bytes.len() {
        if bytes[i..].starts_with(b"/*") {
            depth += 1;
            out.push_str("  ");
            i += 2;
        } else if depth > 0 && bytes[i..].starts_with(b"*/") {
            depth -= 1;
            out.push_str("  ");
            i += 2;
        } else {
            let ch = source[i..]
                .chars()
                .next()
                .expect("index is on a char boundary");
            out.push(if depth > 0 && ch != '\n' { ' ' } else { ch });
            i += ch.len_utf8();
        }
    }
    out
}

#[test]
fn block_comments_are_stripped_and_rare_in_policy_modules() {
    assert_eq!(
        strip_block_comments("a /* tokio::spawn /* x */ y */ b\nc"),
        "a                              b\nc"
    );
    for (module, source) in POLICY_MODULES {
        assert!(
            !source.contains("/*"),
            "src/{module}.rs: avoid block comments"
        );
    }
}

fn is_ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether `token` occurs in `code` not glued to a longer identifier (so `.await` does not match
/// `gauges.awaiting`, and `spawn` does not match `respawned`).
fn contains_token(code: &str, token: &str) -> bool {
    let bytes = code.as_bytes();
    let (first, last) = (token.as_bytes()[0], token.as_bytes()[token.len() - 1]);
    code.match_indices(token).any(|(start, _)| {
        let end = start + token.len();
        let clean_start = !is_ident(first) || start == 0 || !is_ident(bytes[start - 1]);
        let clean_end = !is_ident(last) || end == bytes.len() || !is_ident(bytes[end]);
        clean_start && clean_end
    })
}

#[test]
fn token_matching_respects_identifier_boundaries() {
    assert!(contains_token("x.await;", ".await"));
    assert!(!contains_token("gauges.awaiting_first_token", ".await"));
    assert!(contains_token("tokio::spawn(f)", "spawn"));
    assert!(!contains_token("respawned", "spawn"));
}

// D-PXY-13 (SRD PXY-12, PRC-03): the policy modules spawn nothing and do no I/O.
#[test]
fn policy_modules_spawn_no_tasks_and_do_no_io() {
    let mut violations = Vec::new();
    for (module, source) in POLICY_MODULES {
        for (number, line) in strip_block_comments(source).lines().enumerate() {
            let code = line.trim();
            if code.starts_with("//") {
                continue;
            }
            if ALLOWED
                .iter()
                .any(|(allowed_module, allowed)| *allowed_module == module && code == *allowed)
            {
                continue;
            }
            for token in FORBIDDEN {
                if contains_token(code, token) {
                    violations.push(format!(
                        "src/{module}.rs:{}: `{token}` in `{code}`",
                        number + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "policy modules must stay pure (D-PXY-13):\n{}",
        violations.join("\n")
    );
}

/// The tunnel client and token provider: they do I/O, but only from `connect`, `run`, `serve` and
/// `token`.
const TRANSPORT_MODULES: [(&str, &str); 26] = [
    ("auth", include_str!("../src/auth.rs")),
    ("client", include_str!("../src/client.rs")),
    ("client/config", include_str!("../src/client/config.rs")),
    ("client/connect", include_str!("../src/client/connect.rs")),
    ("client/error", include_str!("../src/client/error.rs")),
    ("client/handler", include_str!("../src/client/handler.rs")),
    ("client/registry", include_str!("../src/client/registry.rs")),
    ("client/replica", include_str!("../src/client/replica.rs")),
    ("client/serve", include_str!("../src/client/serve.rs")),
    ("control", include_str!("../src/control.rs")),
    (
        "control/declaration",
        include_str!("../src/control/declaration.rs"),
    ),
    // The relay spawns nothing: each control stream runs in the task the client starts.
    ("relay", include_str!("../src/relay.rs")),
    ("relay/combine", include_str!("../src/relay/combine.rs")),
    ("relay/metrics", include_str!("../src/relay/metrics.rs")),
    ("relay/role", include_str!("../src/relay/role.rs")),
    ("relay/session", include_str!("../src/relay/session.rs")),
    ("relay/sources", include_str!("../src/relay/sources.rs")),
    // The feed: tasks only inside `BoundFeedServer::serve` and `FeedClient::run`.
    ("feed", include_str!("../src/feed.rs")),
    ("feed/auth", include_str!("../src/feed/auth.rs")),
    ("feed/client", include_str!("../src/feed/client.rs")),
    ("feed/server", include_str!("../src/feed/server.rs")),
    // The replica-list follower (feature `discovery`) and its generated client stub.
    ("discovery", include_str!("../src/discovery.rs")),
    (
        "discovery/follow",
        include_str!("../src/discovery/follow.rs"),
    ),
    ("discovery/list", include_str!("../src/discovery/list.rs")),
    (
        "discovery/tunnels",
        include_str!("../src/discovery/tunnels.rs"),
    ),
    (
        "discovery/pb/stargate",
        include_str!("../src/discovery/pb/stargate.rs"),
    ),
];

/// Tokens that would start work at import or construction time, keep process-wide state, or
/// change the process's TLS defaults.
const TRANSPORT_FORBIDDEN: [&str; 9] = [
    "spawn",
    "std::thread",
    "static mut",
    "lazy_static",
    "LazyLock",
    "OnceLock",
    "OnceCell",
    "thread_local",
    "install_default",
];

/// The only places the transport modules start tasks: inside `TunnelConnection::serve`, one per
/// accepted request stream, one per stream refused during a drain, and one for the control-stream
/// hook; inside `Discovery::run`, one per followed source (the seed, and the URLs a v1 server
/// hands out); inside `TunnelSet::run`, one per listed replica's tunnel; inside
/// `BoundFeedServer::serve`, one per relay connection; inside `FeedClient::run`, one per proxy
/// replica in the roster.
const TRANSPORT_ALLOWED: [(&str, &str); 7] = [
    ("client/serve", "handlers.spawn(dispatch_stream("),
    (
        "client/serve",
        "refusals.spawn(refuse_stream(send, recv, streams.clone()));",
    ),
    (
        "client/serve",
        "Some(tokio::spawn(hook.run(ControlContext {",
    ),
    ("discovery/follow", "followers.spawn(source);"),
    (
        "discovery/tunnels",
        "let task = tunnels.set.spawn(tunnel.run(run_until));",
    ),
    ("feed/server", "connections.spawn(async move {"),
    ("feed/client", "tasks.spawn(follow_proxy("),
];

// D-PXY-13 (SRD PXY-12, PRC-03): the tunnel client starts tasks only while serving a connection,
// and the replica-list follower only while it runs.
#[test]
fn transport_modules_spawn_only_while_serving() {
    let mut violations = Vec::new();
    for (module, source) in TRANSPORT_MODULES {
        for (number, line) in strip_block_comments(source).lines().enumerate() {
            let code = line.trim();
            if code.starts_with("//") {
                continue;
            }
            if TRANSPORT_ALLOWED
                .iter()
                .any(|(allowed_module, allowed)| *allowed_module == module && code == *allowed)
            {
                continue;
            }
            for token in TRANSPORT_FORBIDDEN {
                if contains_token(code, token) {
                    violations.push(format!(
                        "src/{module}.rs:{}: `{token}` in `{code}`",
                        number + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "the transport modules may start tasks only while serving or running (D-PXY-13):\n{}",
        violations.join("\n")
    );
}

mod construction {
    use std::sync::Arc;

    use dynamo_pool_link::auth::TokenProvider;
    use dynamo_pool_link::client::{
        ConnectedStargates, HandlerError, ReplicaStatus, ReplicaTarget, TlsTrust, TunnelClient,
        TunnelClientConfig, TunnelHandler, TunnelRequest, TunnelResponse,
    };
    use dynamo_pool_link::control::PoolDeclaration;
    use dynamo_pool_link::feed::{
        FeedClient, FeedClientConfig, FeedServer, FeedServerConfig, FeedServerTls, LoadSource,
        ServiceAccountName, StaticTokenValidator,
    };
    use dynamo_pool_link::names::BackendKind;
    use dynamo_pool_link::relay::{InMemoryPoolState, NoRequests, Relay, RelayPhase};
    use dynamo_pool_link::state::PoolShare;

    struct NoLoad;

    impl LoadSource for NoLoad {
        fn shares(&self) -> Vec<PoolShare> {
            Vec::new()
        }
    }

    struct NoResponse;

    impl TunnelHandler for NoResponse {
        async fn handle(
            &self,
            _request: TunnelRequest,
            _response: &mut TunnelResponse,
        ) -> Result<(), HandlerError> {
            Ok(())
        }
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): building the client, a replica tunnel and a file token
    // provider opens nothing and starts nothing. No async runtime exists on this thread, so a
    // spawned task or a bound QUIC endpoint would panic or fail here.
    #[test]
    fn tunnel_client_construction_needs_no_runtime() {
        assert!(tokio::runtime::Handle::try_current().is_err());
        let mut config = TunnelClientConfig::new("pod-uid", TlsTrust::InsecureSkipVerify);
        config.token = Some(TokenProvider::File("/nonexistent/pool-token".into()));
        let client = TunnelClient::new(config, NoResponse).unwrap();
        let (replica, status) = client
            .replica(ReplicaTarget::from_dial_addr("127.0.0.1:9"))
            .unwrap();
        assert_eq!(*status.borrow(), ReplicaStatus::Idle);
        drop(replica);
        drop(client);
        assert_eq!(*status.borrow(), ReplicaStatus::Idle);
    }

    // D-PXY-13 (SRD PXY-12, PRC-03), D-PRL-09 (SRD PRL-01): building the relay and wiring it into
    // its tunnel client opens and starts nothing; its control streams run only inside a served
    // connection.
    #[test]
    fn relay_construction_needs_no_runtime() {
        assert!(tokio::runtime::Handle::try_current().is_err());
        let connected = ConnectedStargates::new();
        let relay = Relay::builder(
            PoolDeclaration::new(BackendKind::OpenAiHttp, ["model-a"]),
            Arc::new(InMemoryPoolState::new()),
            connected.clone(),
        )
        .token(TokenProvider::File("/nonexistent/relay-token".into()))
        .build()
        .unwrap();
        let config = TunnelClientConfig::new("relay-pod-uid", TlsTrust::InsecureSkipVerify);
        let client = TunnelClient::new(config, NoRequests)
            .unwrap()
            .with_connected_stargates(connected.clone())
            .with_control_hook(relay.hook());
        drop(client);
        assert_eq!(relay.phase(), RelayPhase::Serving);
        assert_eq!(relay.stats().sessions, 0);
        assert!(!relay.has_joined());
        assert!(connected.ids().is_empty());
    }

    // D-PXY-13 (SRD PXY-12, PRC-03), D-PXY-15 (SRD PXY-07): building the proxy's feed port and the
    // relay's feed client opens nothing: no socket is bound until `bind`, nothing is dialed
    // until `run`.
    #[test]
    fn feed_construction_needs_no_runtime() {
        assert!(tokio::runtime::Handle::try_current().is_err());
        let certified = rcgen::generate_simple_self_signed(vec!["proxy".to_owned()]).unwrap();
        let tls = FeedServerTls::from_pem(
            certified.cert.pem().as_bytes(),
            certified.key_pair.serialize_pem().as_bytes(),
        )
        .unwrap();
        let server = FeedServer::new(
            FeedServerConfig::new(
                "127.0.0.1:9".parse().unwrap(),
                tls,
                ServiceAccountName::new("team-a", "relay"),
                "proxy-uid",
                1,
            ),
            Arc::new(StaticTokenValidator::new()),
            Arc::new(NoLoad),
        )
        .unwrap();
        server.load_changed();
        server.set_draining(true);
        assert_eq!(server.stats().open_connections, 0);
        let mut config = FeedClientConfig::new(
            "relay-uid",
            TokenProvider::File("/nonexistent/feed-token".into()),
            TlsTrust::InsecureSkipVerify,
        );
        assert!(
            FeedClient::new(config.clone()).is_err(),
            "insecure trust is refused by default"
        );
        config.allow_insecure_trust = true;
        let client = FeedClient::new(config).unwrap();
        drop((server, client));
    }

    // D-PXY-13 (SRD PXY-12, PRC-03): building the replica-list follower and the tunnel set it
    // drives opens and starts nothing: no stream to the seed, no tunnel.
    #[cfg(feature = "discovery")]
    #[test]
    fn discovery_construction_needs_no_runtime() {
        use dynamo_pool_link::discovery::{Discovery, DiscoveryConfig, DiscoveryStatus, TunnelSet};

        assert!(tokio::runtime::Handle::try_current().is_err());
        let mut config = DiscoveryConfig::new("https://stargate.l2.example:443");
        config.token = Some(TokenProvider::File("/nonexistent/pool-token".into()));
        let discovery = Discovery::new(config).unwrap();
        let client = TunnelClient::new(
            TunnelClientConfig::new("pod-uid", TlsTrust::InsecureSkipVerify),
            NoResponse,
        )
        .unwrap();
        let tunnels = TunnelSet::new(client, discovery.subscribe());
        assert_eq!(discovery.status(), DiscoveryStatus::Idle);
        assert!(discovery.list().is_empty());
        assert!(tunnels.status().is_empty());
        drop(tunnels);
        drop(discovery);
    }
}
