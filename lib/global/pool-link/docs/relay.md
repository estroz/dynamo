<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The separate pool relay: what each component implements or calls

This page is for the engineers who build on pool-link's relay core: the Dynamo relay binary and
the Dynamo frontend (ai-dynamo/dynamo), the Pylon relay and Pylon (NVIDIA/nvcf), and Stargate's
control-stream acceptor (NVIDIA/nvcf). It summarizes the API; the rustdoc of each module is the
reference (`relay`, `feed`, `wire::control`, `wire::feed`, `client`).

Design source: the L2 SDD, section 3.6 (D-PRL-01 to D-PRL-04, D-PRL-09), section 3.5 (D-PXY-15),
D-PRL-03 (Q-12), D-SG-21, D-SG-23, D-API-05, D-SEC-02, D-SEC-05.

## What changed (tunnel protocol version 4)

| Before (versions 2 and 3) | Now (version 4) |
|---|---|
| Every pool proxy ran the relay role (`control::RelayRole`) on a control stream of each tunnel | Only relay replicas (one Deployment per pool, at least 2) open control streams; `control::RelayRole` is gone, its code is `relay::Relay` |
| Each proxy published its own share (`stateUpdate`); Stargate summed shares | Each relay replica publishes the whole pool keyed by proxy replica (`poolState`); Stargate keeps, per proxy replica, the newest fresh entry |
| The proxy learned `goAway` on its control stream | A proxy has no control stream: Stargate closes the tunnel with `StreamStopCode::GoAway` after draining it (`client::is_go_away_close`) |
| `drain` went to every proxy's control stream | `drain` goes to the relay's control streams; the relay reports the pool's active models as draining at the pool level only (proxy entries keep the proxy's own status) |
| | The `poolHello` ack carries `joined` (Q-12): the relay then sends its full state at once; it also sends it every 30 s |
| Negotiation accepted 1 to 3 | Accepts the legacy 1 (PSA-13 path, untouched) and 4; 2 and 3 are refused by both sides (`wire::negotiate_protocol_version`, `wire::is_supported_protocol_version`) |

The crate version stays the workspace version: the wire contract's identity is
`wire::PROTOCOL_VERSION` (now 4) plus the schema (`schema/pool_link.capnp`), as `Cargo.toml` says.

## Stargate (control-stream acceptor)

- Handshake: `negotiate_protocol_version(offered)` returns `None` for 2 and 3: NACK them.
  `MIN_SUPPORTED_PROTOCOL_VERSION` is 4; `RELAY_PROTOCOL_VERSION` is 4.
- Identities (RELAY.md): a relay identity has the `publish` right and a `publishes_for` mapping
  to the pool's proxy service account; a proxy identity has `serve`. Refuse a control stream on a
  `serve`-only tunnel; accept `poolHello` and `poolState` only from `publish` identities. The pool
  ID stays `<cluster>/<namespace>/<proxy service account>`.
- Lease: renewed by the relay's control connections and by the proxies' serving tunnels.
- `Ack.joined`: set it on the ack of an accepted `poolHello` that admitted a member Stargate held
  no state for. Building an `Ack` literal now needs the `joined` field (or `..Default::default()`).
- `ControlFrame::PoolState(PoolState)` (union member 7). Semantics, per relay replica (one
  member):
  - `revision`: as `stateUpdate`'s (shared with `poolHello`; apply only newer ones; a heartbeat,
    `PoolState::is_heartbeat`, may repeat the current one).
  - `roster: Option<Vec<String>>`: `Some` is the complete set of proxy replica IDs this relay
    expects; drop this relay's entries of every other proxy replica. `None`: unchanged, or not
    known yet (a relay never sends a roster it does not know). At most `MAX_POOL_PROXIES`; a
    larger roster is cut by the relay, which then sends no total proxy fields.
  - `proxies: Vec<ProxyState>`: each entry with `models: Some(..)` replaces what this relay said
    about that proxy replica, whole (a model not listed is unknown for it); `models: None` only
    advances `observed_at_unix_ms` (every value of the last whole entry is current as of it).
    Key: `replica_id` = the proxy's tunnel handshake replica ID; `incarnation` = its tunnel
    incarnation. Join with live tunnels: a proxy replica with no tunnel to this Stargate replica
    is never chosen. Across relay replicas keep, per proxy replica, the entry with the newest
    `observed_at_unix_ms` within freshness, whole (never mix fields).
  - Freshness of an idle proxy's values (rule): the group times inside an entry's `ModelState`s
    (`state_observed_at_unix_ms`, `stats_observed_at_unix_ms`) are those of the last whole
    report; the relay re-sends a whole entry only when a value changes, and otherwise only
    advances the entry's `observed_at_unix_ms`. So a value's age is measured from the later of
    its own group time and the entry's newest `observed_at_unix_ms`. Do not apply the
    `stateUpdate` order (group time first) to `poolState`: every idle proxy's values would age
    out after the freshness window. An entry without `observed_at_unix_ms` has no age: treat its
    values as stale.
  - Incarnation mismatch (rule): compare an entry's `incarnation` with the live tunnel's
    incarnation for the same replica ID. Equal: use the entry. Lower: the entry describes an
    earlier process of that replica; ignore it (the relay's next report from the new process
    replaces it). Higher: the tunnel belongs to an earlier process that is going away; do not
    route on that tunnel with this state (wait for the new process's tunnel). An entry without
    an incarnation matches by replica ID alone.
  - `models: Vec<PoolModelState>`: each replaces this relay's pool-level state of that model:
    `status` (readiness; `draining` for an active model while this Stargate replica drains the
    pool: the relay's answer to its `drain`, at the pool level only), `total`
    (complete or absent, field by field; `total_observed_at_unix_ms` is the oldest source time:
    age it out by that), `roles` (prefill, decode; take concurrency and KV capacity from
    `names::ROLE_DECODE`; the relay already put the decode role's engine values in `total`).
    The relay never sends a total or role stats without a time (sources without one are absent),
    so a periodic full refresh never refreshes old values; a total with time 0 (no writer sends
    one) is stale, never "use the receipt time". An empty roster gives no proxy fields.
  - Readiness combining (rule, D-PRL-09, D-SG-23): a proxy entry's model `status` is always the
    proxy's own (a proxy's `draining` is its own shutdown: route nothing to it); the relay
    answers this Stargate replica's `drain` at the pool level only. Inactive on either side
    blocks; a fresh pool-wide `draining` admits continuing turns while this replica drains the
    pool; an absent pool-wide value does not block a proxy that reports `active` (under a pool
    drain such a model follows the proxies' own status).
  - No implicit refresh: unlike `stateUpdate`, the update's own `observed_at_unix_ms` refreshes
    nothing. Each entry carries its own times.
  - Limits checked on read: `MAX_POOL_PROXIES` (roster), `MAX_PROXY_STATES_PER_FRAME`,
    `MAX_ROLES_PER_MODEL`, and `MAX_STATE_ENTRIES_PER_FRAME` across all lists of one frame.
- Shutdown (D-SG-21): send `goAway` on relay control streams as before; for every tunnel it
  leaves, stop opening streams, finish the in-flight ones, then close the connection with
  `StreamStopCode::GoAway` (the proxies read that code as their go-away signal,
  `client::is_go_away_close`). A version 4 Stargate must use that code on every serve-only
  tunnel it closes after draining: nvcf closes the endpoint with code 0 today
  (`tunnel/reverse.rs:360`; only a control session's end uses `GoAway`,
  `tunnel/reverse/control.rs:1355`), and with code 0 the proxies keep redialing a replica that is
  leaving.

## Pool proxies (Dynamo frontend, Pylon)

The proxy keeps admission, accounting, drain handling and the serving tunnel. Its tunnels carry
requests only.

1. Remove the relay role: no `control::RelayRole`, no `with_control_hook` on the proxy's tunnel
   client. Keep `TunnelClient`, `discovery::TunnelSet` (build its tunnels with
   `stop_after_go_away`, which now also stops on a GoAway close) and the handler.
2. Publish the accounting on the feed port (`feed::FeedServer`):

   ```rust
   use dynamo_pool_link::feed::{
       FeedServer, FeedServerConfig, FeedServerTls, FeedTokenValidator, LoadSource,
       ServiceAccountName,
   };

   let tls = FeedServerTls::from_pem(&cert_pem, &key_pem)?;       // cert for the proxy Service's DNS name
   let relay: ServiceAccountName = relay_account_env.parse()?;    // "<namespace>/<relay service account>"
   let config = FeedServerConfig::new(listen_addr, tls, relay, replica_id, incarnation);
   //           replica_id and incarnation: exactly what the tunnel client presents
   let server = FeedServer::new(config, validator /* Arc<dyn FeedTokenValidator> */, load /* Arc<dyn LoadSource> */)?;
   let bound = server.bind()?;                                    // binds the feed port
   tokio::spawn(bound.serve(shutdown.clone()));
   // on every accounting change:
   server.load_changed();
   // on SIGTERM, before draining the tunnels:
   server.set_draining(true);
   server.await_reported(Duration::from_secs(2)).await;      // written to every relay connection
   tokio::time::sleep(dynamo_pool_link::feed::RELAY_PUBLISH_GRACE).await; // relays publish it (1 s)
   // then drain the tunnels (they refuse new streams with a retryable refusal)
   ```

   - `feed::LoadSource` is the trait the embedded role read (`fn shares(&self) -> Vec<PoolShare>`),
     moved unchanged: one `PoolShare` per model with status (readiness), admission, and stats
     (`queue_size`, `queued_input_size`, `num_running_queries`, the phase counts, queue time by
     priority, token rates, `max_engine_concurrency` as the proxy sees it). The Dynamo frontend's
     `FrontendLoadFrame` conversion (`state`, feature `dynamo`) is unchanged.
   - Defaults: report coalescing 50 ms, heartbeat 1 s, at most 16 authenticated relay
     connections (`max_connections`), and at most 64 connections not authenticated yet
     (`max_pending_opens`), each for at most the 5 s open timeout (QUIC handshake, `open` and
     token check together), so peers that cannot authenticate never take a relay's slot.
   - `await_reported(timeout)` returns once every relay connection wrote a report reflecting the
     latest `load_changed`/`set_draining` (true at once without connections). After it, allow
     `RELAY_PUBLISH_GRACE` (1 s: the relay's coalescing, ack pacing and one heartbeat at most)
     for the relays to publish to Stargate. A shorter wait costs retries, never failures:
     admission at the proxy stays final.
3. Token validation (`feed::FeedTokenValidator`): implement it with the Kubernetes TokenReview
   API using the binary's own client: POST `feed::token_review::request(token)` to
   `feed::token_review::PATH` and read the answer with `feed::token_review::identity(&json)`.
   The proxy's service account needs `create` on `tokenreviews` (`system:auth-delegator`). The
   server compares the identity with the configured relay account itself. Tests and local runs:
   `feed::StaticTokenValidator`.
4. Readiness: without a control stream the proxy no longer sees membership. Gate readiness on
   its tunnels (`ReplicaStatus::Connected` for at least one listed replica), then keep it sticky
   as before.
5. Metrics: membership, refusal and withdrawal metrics move to the relay (below); a proxy keeps
   its tunnel and discovery metrics and may export `FeedServer::stats`.
6. Header policy: `x-stargate-deadline-ms` (D-SG-03) is already in the shared policy
   (`headers::HEADER_STARGATE_DEADLINE_MS`, `headers::parse_deadline_ms`); it is internal, so
   read it before `engine_request_headers` strips it, and callers cannot set it
   (`accept_on_entry` drops it).

## Relay binaries (Dynamo relay, Pylon relay)

### Traits to implement

- `relay::ProxyRoster` (`fn subscribe(&self) -> watch::Receiver<Option<Vec<ProxyEndpoint>>>`):
  watch the proxy Service's EndpointSlices; one `feed::ProxyEndpoint` per serving endpoint:
  `replica_id` = `targetRef.uid` (the pod UID the proxy sends in its tunnel handshake),
  `dial_addr` = `<pod IP>:<feed port>`, `server_name` = the name on the proxy's certificate (the
  Service's DNS name). `None` until the first list. `relay::InMemoryRoster` is a ready-made
  sender to push into.
- `relay::PoolStateSource` (`fn subscribe(&self) -> watch::Receiver<PoolSnapshot>`): per declared
  model a `ModelSnapshot`: `readiness` (`None` unknown = absent, `NotReady` = inactive,
  `Ready` = active; LoRA adapters each under their own name; a declared model missing from
  discovery is `NotReady`), `engine: Option<EngineState>` for aggregated pools, `roles` for
  disaggregated pools (`names::ROLE_PREFILL`, `names::ROLE_DECODE`). Engine state is complete or
  absent: `None` unless every engine rank the cards declare reported within freshness.
  `relay::InMemoryPoolState` is a ready-made sender (`set`, `update_model`).
  - Dynamo relay: readiness from dynamo main's `lib/model-card/src/readiness.rs` over discovery
    cards and instance watches of the graph's component namespaces only (pod-mode Kubernetes
    discovery; refuse `globalDynamoNamespace`); KV and concurrency from the `kv_metrics` and
    `scheduler_load` collectors. Not main's `PoolRelay` host, CKF actor or gRPC listener.
  - Pylon relay (first slice): readiness from its engine `/health` and `/v1/models` checks; the
    proxies' own readiness reaches Stargate in their entries anyway.

### Assembly

```rust
use dynamo_pool_link::client::{TunnelClient, TunnelClientConfig, TlsTrust, ConnectedStargates};
use dynamo_pool_link::control::read_declaration;
use dynamo_pool_link::discovery::{Discovery, DiscoveryConfig, TunnelSet};
use dynamo_pool_link::feed::{FeedClient, FeedClientConfig};
use dynamo_pool_link::relay::{NoRequests, Relay};

let declaration = read_declaration(&declaration_path, backend_kind, &relay_pod_uid)?.declaration; // or builder_undeclared
let connected = ConnectedStargates::new();
let relay = Relay::builder(declaration, pool_state.clone(), connected.clone())
    .token(stargate_token.clone())                 // projected token, audience `stargate`, publish right
    .build()?;

// Control streams to every Stargate replica.
let mut tunnel = TunnelClientConfig::new(relay_pod_uid, stargate_trust);
tunnel.token = Some(stargate_token);
let client = TunnelClient::new(tunnel, NoRequests)?
    .with_connected_stargates(connected)
    .with_control_hook(relay.hook());
let discovery = Discovery::new(DiscoveryConfig::new(seed))?;   // token and trust as the proxies'
let tunnels = TunnelSet::new(client, discovery.subscribe());

// The feed: dial every proxy in the roster.
let feed = FeedClient::new(FeedClientConfig::new(relay_pod_uid, feed_token /* audience l2-feed */, proxy_trust))?;
// `proxy_trust` must verify the proxies' certificates: `TlsTrust::InsecureSkipVerify` is refused
// unless `FeedClientConfig::allow_insecure_trust` is set (development only; warned once), since the
// feed token would go to any peer at the dial address.

tokio::join!(
    discovery.run(shutdown.clone()),
    tunnels.run(shutdown.clone()),
    relay.run_feed(&feed, roster.as_ref(), shutdown.clone()),
);
```

- Declaration changes: `relay.set_declaration(new)`; deletion: `relay.withdraw(reason, timeout)`
  then close the tunnels (keep watching the file: a higher generation rejoins, see
  `Relay::would_rejoin`, `Relay::phase_watch`). A `pool withdrawn` refusal shows as
  `RelayPhase::Withdrawn` with `WithdrawalCause::Refused`: wait with `Relay::await_withdrawn`,
  then close the tunnels as after a deletion. The flows are the embedded role's, unchanged.
- Shutdown of one relay replica (SIGTERM): cancel the shutdown token. The streams finish; nothing
  is reported draining and nothing is withdrawn (the other relay replicas keep the pool).
- Readiness: ready once `relay.has_joined()` (a member of at least one Stargate replica; sticky)
  and the relay has a declaration (`relay.withdrawal()` is not `Undeclared`).
- `Relay::view()` returns the combined pool for a debug endpoint; `Relay::proxy_coverage()` the
  feed's coverage.

### Configuration a relay needs

| Value | Purpose | Suggested name (binaries choose their CLI) |
|---|---|---|
| Declaration file path | `read_declaration` | `L2_RELAY_DECLARATION` |
| Replica-list seed URL and CA bundle | `DiscoveryConfig` | `L2_RELAY_SEED`, `L2_RELAY_SEED_CA` |
| Stargate token file (audience `stargate`) | handshake and `tokenRefresh` | `L2_RELAY_STARGATE_TOKEN` |
| Stargate CA bundle | `TlsTrust` of the tunnel client | `L2_RELAY_STARGATE_CA` |
| Feed token file (audience `l2-feed`) | `FeedClientConfig::token` | `L2_RELAY_FEED_TOKEN` |
| Proxy Service name and feed port | the roster's EndpointSlice watch | `L2_RELAY_PROXY_SERVICE`, `L2_RELAY_FEED_PORT` |
| Proxy certificate CA bundle | `FeedClientConfig::trust` | `L2_RELAY_FEED_CA` |
| Pod UID | replica ID (`relay_pod_uid`) | downward API |
| Timings | `RelayTiming` (`full_refresh` 30 s, `source_freshness` 5 s, coalescing 10 ms, ...) | optional flags |

And a proxy: the feed listen address, its certificate and key, the relay account
(`<namespace>/<service account>`, from the operator), e.g. `L2_FEED_LISTEN`, `L2_FEED_CERT`,
`L2_FEED_KEY`, `L2_FEED_RELAY_ACCOUNT`.

### Metrics (`relay::metrics`)

Both relay binaries register the same names, read at scrape time:

| Metric | Labels | Source |
|---|---|---|
| `l2_relay_stargate_replicas` | `state` (`MEMBER_STATES`), `refusal` (`control::REFUSAL_CODES` with `not_member`) | `Relay::status`, `MemberState::refusal_code`, `metrics::member_state_label` |
| `l2_relay_events_total` | `event` (`RELAY_EVENTS`) | `metrics::relay_event_values(&relay.stats())` |
| `l2_relay_dropped_entries_total` | none | `relay.stats().dropped_entries`: pool state entries over the control-frame cap, dropped and logged at `error` (should stay 0) |
| `l2_relay_withdrawn` | `cause` (`deleted`, `refused`, `undeclared`) | `Relay::withdrawal`, `WithdrawalCause::label` |
| `l2_relay_withdrawn_generation` | none | `Relay::withdrawal` |
| `l2_relay_ready` | none | readiness above |
| `l2_relay_proxies` | `state` (`expected`, `connected`, `fresh`) | `Relay::proxy_coverage` |
| `l2_relay_roster_known` | none | `Relay::proxy_coverage().expected.is_some()` |
| `l2_relay_tunnels` | `state` | `TunnelSet::status` |
| `l2_relay_discovery_status`, `l2_relay_discovery_listed_replicas` | `status` / none | `Discovery::status`, `Discovery::list` |

The operators read membership from these series on the relay's pods (D-DEP-12); they mean what
`dynamo_frontend_l2_stargate_replicas` and its siblings meant on the frontend.
