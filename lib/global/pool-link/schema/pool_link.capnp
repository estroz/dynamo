# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# L2 tunnel schema: request-stream frames, handshake v2, control-stream frames, and the
# accounting feed from a pool proxy to its pool relay.
# SDD 3.8, D-API-04 (tunnel wire protocol v2) and D-API-05 (control stream); SDD 3.6, D-PRL-09
# (the relay's pool state) and SDD 3.5, D-PXY-15 (the feed); SRD PXY-01, SVC-04, PRL-03, PXY-07.
#
# Compatibility: this file is the continuation of Stargate's `quic.capnp` (NVIDIA/nvcf,
# crates/protocol). It keeps that file's ID and every released struct, field name, ordinal and
# type, so frames written by released Stargate and Pylon versions decode unchanged and frames
# written here decode in released readers. `schema/released/` holds the released copy; the
# fixture tests in `src/wire/released_contract_fixtures.rs` enforce the rules below.
#
# Rules for changing this file (SVC-04, DSC-13; also in the `wire` module docs):
#  1. Never remove, rename, renumber or retype a field, an enumerant or a union member.
#  2. Add a field only with the next unused ordinal of its struct. Its zero/null value must mean
#     "the writer is older and did not send this", and every reader must keep its current behaviour
#     when it sees that value.
#  3. Never change a field's default value.
#  4. A new enumerant or union member alters what readers must do. Ship it only after every reader
#     in the fleet decodes it, and gate the writer on the peer's negotiated protocol version.
#  5. A change that alters the meaning of an existing field needs a new field, not a new meaning.
#  6. Bump PROTOCOL_VERSION (src/wire.rs) when writers start sending something a reader must
#     understand; readers accept the current and the two previous versions (SVC-04), except
#     where a version says otherwise: version 4 (the separate relay) refuses 2 and 3 and keeps
#     the legacy 1 (see "Versions" in src/wire.rs).

@0xcccc1d2d6dc1a2ac;

# ---------------------------------------------------------------------------------------------
# Request streams (unchanged since released v0.19.x).
# ---------------------------------------------------------------------------------------------

struct Message {
    union {
        headers  @0 :Map(Text, Text);
        # A request stream starts with one headers frame. Raw QUIC carries the HTTP request line
        # as pseudo headers: `x-method` and `x-path` (not `path`, as older comments said), plus
        # the tunnel headers named in `tunnel_contract` (x-request-id, x-model, x-input-tokens).
        # A response starts with one headers frame whose `x-status` entry is the HTTP status.

        body @1 :Body;
        # Request and response can send any number of body chunks after the headers.

        trailers @2 :Map(Text, Text);
        # Optional last frame of a stream. Released Pylons send `status_code` in response
        # trailers. Nothing may follow a trailers frame.
    }
}

struct Body {
    content @0 :Data;
    # Opaque body bytes, encoded per the stream's `content-type` header.
}

struct Map(Key, Value) {
  entries @0 :List(Entry);
  struct Entry {
    key @0 :Key;
    value @1 :Value;
  }
}

# ---------------------------------------------------------------------------------------------
# Handshake (D-API-04). Ordinals 0-1 are released v1; 2+ are v2 additions. A v1 peer leaves the
# v2 fields unset, so readers see protocolVersion 0 and treat the peer as legacy.
# ---------------------------------------------------------------------------------------------

struct Handshake {
    inferenceServerId @0 :Text;
    # Legacy registration join key. A v2 pool proxy sets it to its replica ID.
    authToken         @1 :Text;
    # Null (unset) when the client has no auth token configured.
    # Checked via has_auth_token() on the reader side.
    protocolVersion   @2 :UInt16;
    # Tunnel protocol version the client speaks. 0 (unset) or 1 means a legacy v1 peer.
    replicaId         @3 :Text;
    # Pool proxy replica identity (pod UID). Null for v1 peers.
    incarnation       @4 :UInt64;
    # (process start Unix ms << 16) | 16 random bits, never 0 (D-SG-08): a restarted replica
    # has a higher incarnation. 0 means not sent; v2 clients must send it.
}

struct HandshakeAck {
    accepted @0 :Bool;
    reason   @1 :Text;
    # Populated when accepted=false to describe why the handshake was rejected.
    protocolVersion @2 :UInt16;
    # Version Stargate selected for this tunnel. 0 (unset) or 1 means a legacy v1 Stargate,
    # which opens no control stream.
    stargateId      @3 :Text;
    # Stable ID of the accepting Stargate replica. Null for v1 Stargates.
    leaseMs         @4 :UInt32;
    # Membership lease after the last control stream closes (D-SG-08). 0 means not sent.
    heartbeatMs     @5 :UInt32;
    # Interval at which the proxy sends stateUpdate heartbeats (D-PRL-03). 0 means not sent.
}

# ---------------------------------------------------------------------------------------------
# Control stream (D-API-05). The first bidirectional stream the sender opens after an accepted
# v2 or later handshake. Each frame is one Cap'n Proto message, size-capped before decoding, and
# every list has an element limit checked before decoding (src/wire/control.rs).
#
# Senders: from protocol version 4 a pool relay replica (D-PRL-09); pool proxies open no
# control stream, and their tunnels carry requests only. In versions 2 and 3 every pool proxy
# replica ran the relay role and sent the frames marked "relay" below.
# ---------------------------------------------------------------------------------------------

struct ControlFrame {
    union {
        poolHello    @0 :PoolHello;     # relay -> Stargate
        stateUpdate  @1 :StateUpdate;   # proxy -> Stargate, versions 2 and 3 only (see below)
        withdraw     @2 :Withdraw;      # relay -> Stargate
        tokenRefresh @3 :TokenRefresh;  # relay -> Stargate
        ack          @4 :Ack;           # Stargate -> relay
        goAway       @5 :GoAway;        # Stargate -> relay
        drain        @6 :Drain;         # Stargate -> relay, protocol version 3 and later
        poolState    @7 :PoolState;     # relay -> Stargate, protocol version 4 and later
    }
    # Version 4 replaces stateUpdate (one proxy replica's own share) with poolState (the whole
    # pool keyed by proxy replica, from a relay); stateUpdate stays so older frames decode
    # (rule 1), and no version 4 writer sends it.
}

enum DesiredState {
    # Deprecated since protocol version 3 (SDD 0.62: D-SG-23, drains managed top-down; D-PRL-06
    # retired): only `PoolHello.desiredState` used it, which writers no longer set. Kept, with
    # every enumerant, so frames from older writers still decode (rule 1).
    unknown  @0;
    active   @1;
    draining @2;
}

struct PoolHello {
    # Announcement (D-PRL-01). Sent first on the control stream and again whenever any field
    # changes (DSC-14). Replaces everything earlier hellos from this replica said.
    replicaId           @0 :Text;
    incarnation         @1 :UInt64;
    # Same value as the handshake's; never 0. replicaId must be non-empty.
    revision            @2 :UInt64;
    # Monotonic within one incarnation, shared with stateUpdate.
    backendKind         @3 :Text;
    # A name from pool-link `names`.
    features            @4 :List(Text);
    # Feature names from pool-link `names` that every replica of the pool supports.
    routingKey          @5 :Text;
    # Null when the pool has no routing key.
    models              @6 :List(ModelAnnouncement);
    desiredState        @7 :DesiredState;
    drainDeadlineUnixMs @8 :UInt64;
    # Deprecated since protocol version 3 (D-SG-23: drains are managed top-down; D-PRL-06
    # retired). Writers leave both unset (`unknown`, 0) and readers ignore them: Stargate takes a
    # pool's drain from the L2 control plane and tells the proxy with `drain`. Older writers
    # announced the pool declaration's desired state and its drain deadline here (0: no
    # deadline). Kept so their frames still decode (rule 1).
    weight              @9 :UInt8;
    # 0 to 100 percent (D-SG-25). Meaningful only when bit 0 of `presence` is set.
    connectedStargates  @10 :List(Text);
    # Stargate replica IDs this proxy replica currently holds tunnels to (D-DSC-05).
    presence            @11 :UInt8;
    # Bit 0: `weight` is set. Without it the weight is unknown and Stargate uses 100.
    declarationGeneration @12 :UInt64;
    # Generation of the pool declaration this replica announces (D-PRL-02): set by the
    # automation, an opaque number rising whenever the declaration is created or replaced
    # (D-DEP-03; on Kubernetes the owning resource's creation time in Unix milliseconds).
    # Stargate refuses an announcement at or below the generation of a withdraw it holds a
    # tombstone for. 0 means the declaration carries no generation (an older writer, or none
    # stamped); Stargate then fences by incarnation.
}

struct ModelAnnouncement {
    name     @0 :Text;
    metadata @1 :Map(Text, Text);
    # Per-model attributes. The SDD does not yet name any; keys are free-form.
}

struct StateUpdate {
    # State publication (D-PRL-03). Each entry replaces that model's state as a whole; models
    # not listed keep their previous state. An update with no models is a heartbeat.
    revision @0 :UInt64;
    models   @1 :List(ModelState);
    observedAtUnixMs @2 :UInt64;
    # When the sender sampled this update. Freshness of a value uses its group's own observed
    # time when non-zero, else this, else the receipt time. Every update (an empty one too)
    # confirms that all values this replica incarnation reported earlier and did not list are
    # still current as of this time. 0 means not sent.
}

enum ModelStatus {
    unknown  @0;
    active   @1;
    inactive @2;
    draining @3;
}

enum Admission {
    unknown  @0;
    open     @1;
    newFull  @2;
    # Not accepting new conversations; continuing turns still admitted.
    hardFull @3;
    # Not accepting any request.
}

struct ModelState {
    model                  @0 :Text;
    status                 @1 :ModelStatus;
    admission              @2 :Admission;
    stateObservedAtUnixMs  @3 :UInt64;
    # When status and admission were observed. 0: use StateUpdate.observedAtUnixMs.
    stats                  @4 :ModelStats;
    # Null when no stats are known.
    statsObservedAtUnixMs  @5 :UInt64;
    # When the proxy collected the stats; governs their freshness. 0: use
    # StateUpdate.observedAtUnixMs. ModelStats.statsObservedAtUnixMs (@15) is the engine's own
    # time, informational only.
}

struct ModelStats {
    # Wire mirror of Stargate's protobuf `ModelStats` (stargate.proto): field ordinal N carries
    # protobuf field N with the same name, unit and meaning. Ordinal 0 is the presence mask.
    #
    # Absent means unknown, never zero (SRD SEL-04): field N is known only when bit N of
    # `presence` is set. Readers ignore the value of a field whose bit is clear. List fields
    # whose bit is clear are also left null by writers.
    presence                    @0 :UInt64;
    lastMeanInputTps            @1 :Float64;
    outputTps                   @2 :Float64;
    queueSize                   @3 :UInt64;
    queuedInputSize             @4 :UInt64;
    maxOutputTps                @5 :Float64;
    kvCacheCapacityTokens       @6 :UInt64;
    kvCacheUsedTokens           @7 :UInt64;
    kvCacheFreeTokens           @8 :UInt64;
    numRunningQueries           @9 :UInt64;
    maxEngineConcurrency        @10 :UInt64;
    totalQueryInputSize         @11 :UInt64;
    queueTimeEstimateMsByPriority @12 :List(PriorityQueueTime);
    inputProcessingQueries      @13 :UInt64;
    outputGenerationQueries     @14 :UInt64;
    statsObservedAtUnixMs       @15 :UInt64;
    statsCapabilities           @16 :List(Text);
    statsSources                @17 :List(Text);
    maxInputTps                 @18 :Float64;
}

struct PriorityQueueTime {
    priority      @0 :UInt32;
    queueTimeMs   @1 :UInt64;
}

struct Withdraw {
    # Ends this pool's membership at once (D-SG-08, D-PRL-02).
    reason @0 :Text;
    declarationGeneration @1 :UInt64;
    # Generation of the deleted declaration (D-PRL-02): Stargate tombstones (pool, generation)
    # and refuses announcements at or below it. 0 means none (an older writer, or a declaration
    # without a generation): Stargate then fences by incarnation.
}

struct TokenRefresh {
    # A new pool token, sent before the current one expires (D-SEC-03).
    token @0 :Text;
}

struct Ack {
    acceptedRevision @0 :UInt64;
    # Highest revision Stargate has applied from this replica's current incarnation.
    rejectedReason   @1 :Text;
    # Null when the frame was accepted; otherwise why it was rejected.
    joined           @2 :Bool;
    # Protocol version 4 (D-PRL-03, Q-12). On the ack of an accepted poolHello: true when
    # Stargate admitted a member it held no state for (a new member, or one it dropped and
    # admitted again at the same generation); the sender then sends its full state at once.
    # False on every other ack and from older writers; a reader that ignores it keeps its
    # behaviour (rule 2).
}

struct GoAway {
    # Stargate is shutting down (D-SG-21). Keep serving in-flight streams until the deadline.
    reason              @0 :Text;
    drainDeadlineUnixMs @1 :UInt64;
}

struct Drain {
    # The pool's drain as this Stargate replica enforces it (D-SG-23, D-PXY-06; D-API-05).
    # Stargate holds drains from the L2 control plane and sends this when the pool's control
    # stream opens and whenever the pool's drain changes (state or deadline). Only to proxies
    # that negotiated protocol version 3 or later (rule 4). Not acknowledged: the proxy sends no
    # `ack` for it, and an `ack` answers only proxy frames.
    draining       @0 :Bool;
    # False: the pool is not draining (a drain ended, or none applies).
    deadlineUnixMs @1 :UInt64;
    # When continuing turns stop reaching the pool, Unix milliseconds; at or before now means at
    # once. 0 when not draining (writers send 0; readers ignore a deadline when not draining).
    names          @2 :List(Text);
    # Names of the drain entries that select the pool, for logs; at most 64 (MAX_DRAIN_NAMES),
    # each at most 253 bytes (MAX_DRAIN_NAME_BYTES, the longest ConfigMap key).
}

# ---------------------------------------------------------------------------------------------
# Pool state from a pool relay (protocol version 4; SDD 3.6, D-PRL-09, D-PRL-04, D-PRL-03).
# Only a relay replica (an identity with the `publish` right) sends it, after its poolHello. The
# relay reports the whole pool keyed by proxy replica; Stargate joins it with its live tunnels
# and keeps, per proxy replica, the state of the newest fresh relay entry (never mixing fields).
# ---------------------------------------------------------------------------------------------

struct PoolState {
    # A delta: each listed proxy entry replaces what this relay replica said about that proxy
    # replica, as a whole; each listed model entry replaces this relay replica's pool-level state
    # of that model, as a whole; what is not listed keeps its last state. An update that lists
    # nothing (roster null, no entries) is a heartbeat. Entries carry their own observation
    # times; unlike StateUpdate, an update's time refreshes nothing.
    revision         @0 :UInt64;
    # Monotonic within the relay replica's incarnation, shared with poolHello.
    observedAtUnixMs @1 :UInt64;
    # When the relay sampled this update. Informational. 0 means not sent.
    roster           @2 :List(Text);
    # Null: unchanged (or not known yet). Otherwise the complete set of proxy replica IDs this
    # relay replica expects (the proxy Service's endpoints, at most MAX_POOL_PROXIES): Stargate
    # drops this relay's entries of every other proxy replica. Sent with every full state and
    # whenever the roster changes, once the relay knows it.
    proxies          @3 :List(ProxyState);
    models           @4 :List(PoolModelState);
}

struct ProxyState {
    # One proxy replica's accounting, as its feed reported it to this relay (D-PXY-15).
    replicaId        @0 :Text;
    # The proxy replica's ID, as it sends it in its tunnel handshake (pod UID).
    incarnation      @1 :UInt64;
    # The proxy replica's incarnation, from its feed. 0 means unknown.
    observedAtUnixMs @2 :UInt64;
    # When the proxy sampled its newest report this relay holds. Every value of the proxy
    # replica's last whole entry from this relay is current as of the latest such time (as
    # StateUpdate.observedAtUnixMs): a value's freshness is the later of its own group time in
    # ModelState and this. Stargate keeps, per proxy replica, the entry with the newest time
    # across the pool's relay replicas. 0 means unknown: such an entry's values have no age and
    # count as stale.
    models           @3 :List(ModelState);
    # Null: unchanged since this relay's last entry for the proxy replica; only
    # observedAtUnixMs advances (the proxy reported again, same values). Otherwise the proxy
    # replica's whole state: a model not listed is unknown for it.
}

struct PoolModelState {
    # One model's pool-level state (D-PRL-09).
    model                  @0 :Text;
    status                 @1 :ModelStatus;
    # Pool-level readiness from the relay's state source (unknown when not known, inactive when
    # not ready, active when ready), or draining while the receiving Stargate replica drains the
    # pool (D-SG-23).
    statusObservedAtUnixMs @2 :UInt64;
    # When the status was observed. 0 means unknown (use the receipt time).
    total                  @3 :ModelStats;
    # The pool total: summed proxy accounting (ModelStats fields as Stargate sums them), engine
    # KV capacity and use, and max concurrency (from the decode role in a disaggregated pool).
    # Complete or absent: a field is set only when every expected source reported it within its
    # freshness window; null when no field is complete.
    totalObservedAtUnixMs  @4 :UInt64;
    # The oldest observation time among the sources in `total`; governs its freshness. A writer
    # sends a total only with its time. 0 with a total set (no writer does) means stale: never
    # use the receipt time for it, or a periodic full refresh would make old values look fresh.
    roles                  @5 :List(RoleState);
    # Disaggregated pools: the engine state per role. Empty for aggregated pools.
}

struct RoleState {
    role             @0 :Text;
    # A role name from pool-link `names` (`prefill`, `decode`).
    stats            @1 :ModelStats;
    # The role's engine state: KV capacity and use, max concurrency. Null when absent.
    observedAtUnixMs @2 :UInt64;
    # When the relay's state source observed it. A writer sends stats only with their time; 0
    # with stats set (no writer does) means stale, never the receipt time.
}

# ---------------------------------------------------------------------------------------------
# Accounting feed (SDD 3.5, D-PXY-15): one QUIC connection over TLS from each pool relay replica
# to each pool proxy replica in its roster, one bidirectional stream, framed as the control
# stream (one Cap'n Proto message per frame, size-capped before decoding). The relay dials and
# sends `open` with its projected service-account token; the proxy answers `accept` and then
# sends `report`s, change-driven and coalesced, with a heartbeat. Versioned by `open` and
# `accept` (FEED_PROTOCOL_VERSION); the same change rules as the rest of this file apply.
# ---------------------------------------------------------------------------------------------

struct FeedFrame {
    union {
        open   @0 :FeedOpen;     # relay -> proxy, first and only relay frame
        accept @1 :FeedAccept;   # proxy -> relay, answers open
        report @2 :FeedReport;   # proxy -> relay, after an accepted open
    }
}

struct FeedOpen {
    version        @0 :UInt16;
    # The feed protocol version the relay speaks.
    token          @1 :Text;
    # The relay's projected service-account token, audience `l2-feed` (never logged).
    relayReplicaId @2 :Text;
    # The relay replica's ID (pod UID), for the proxy's logs.
}

struct FeedAccept {
    accepted    @0 :Bool;
    reason      @1 :Text;
    # Why the open was refused; null when accepted.
    version     @2 :UInt16;
    # The feed version selected: the lower of the two.
    replicaId   @3 :Text;
    # The proxy replica's ID, as in its tunnel handshake (pod UID).
    incarnation @4 :UInt64;
    # The proxy replica's incarnation, as in its tunnel handshake.
    heartbeatMs @5 :UInt32;
    # The proxy sends a report at least this often. 0 means not sent.
}

struct FeedReport {
    sequence         @0 :UInt64;
    # Rises with every report on the stream.
    observedAtUnixMs @1 :UInt64;
    # When the proxy sampled this report. Every value of the last whole report is current as of
    # this time.
    models           @2 :List(ModelState);
    # Null: unchanged since the previous report on this stream (a heartbeat). Otherwise the
    # proxy replica's whole accounting, one entry per model it serves: status (readiness and its
    # own drain), admission, and stats (in flight and queued by phase, queue time by priority,
    # token rates, max concurrency as the proxy sees it).
}
