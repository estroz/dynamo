// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The replica list a pool proxy follows, and the reader rule that updates it (SDD 3.7,
//! D-DSC-04 on the client side, D-DSC-06 for the v1 fallback).
//!
//! The rule is nvcf `docs/replica-discovery.md`, "Sources and the Reader Rule" and "What a
//! Reader Must Do": entries are keyed by (region, ID); for a region with a `LIVE` source the
//! listed entries replace the region's; for a region whose sources are all `PENDING` or `STALE`
//! the previous entries stay and the listed ones are added. A replica therefore leaves the list
//! only when a live source of its region stops listing it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::client::ReplicaTarget;
use crate::discovery::pb::{
    StargateInfo, StargateReplicaState, WatchStargatesResponse, WatchStargatesSourceState,
};

/// The list version a v2 server answers with (nvcf `stargate_proto::WATCH_STARGATES_VERSION`).
pub const WATCH_STARGATES_VERSION: u32 = 2;

// D-DSC-01 (SRD DSC-01, DSC-03, DSC-08), D-SG-21 (SRD RES-08, DSC-03): what a reader does with
// each replica state.
/// A listed replica's own state (nvcf `StargateReplicaState`, D-SG-20, D-SG-21).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReplicaState {
    /// Not reported: a v1 server, or a replica the answering server knows only from DNS. Treated
    /// as serving: dialed. Values this crate does not know read as this too.
    Unspecified,
    /// Accepting pools, without fresh pool state yet. Dialed: that is how it warms (SRD DSC-08,
    /// RES-06).
    Warming,
    /// Has fresh state from at least one pool. Dialed.
    Ready,
    /// Shutting down: no new tunnel is opened to it, and an open one is drained.
    Draining,
}

impl ReplicaState {
    fn from_wire(value: i32) -> Self {
        match StargateReplicaState::try_from(value) {
            Ok(StargateReplicaState::Warming) => Self::Warming,
            Ok(StargateReplicaState::Ready) => Self::Ready,
            Ok(StargateReplicaState::Draining) => Self::Draining,
            Ok(StargateReplicaState::Unspecified) | Err(_) => Self::Unspecified,
        }
    }

    /// Whether a pool proxy opens tunnels to a replica in this state: every state but
    /// [`Self::Draining`].
    pub fn accepts_tunnels(self) -> bool {
        self != Self::Draining
    }
}

/// The state of one source of a v2 list (nvcf `WatchStargatesSourceState`, D-DSC-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceState {
    /// Not reported. Not live: it never removes a replica.
    Unspecified,
    /// Readable: its entries are current. Only a live source removes a replica of its region.
    Live,
    /// Read before, unreadable now: its entries are the last set it returned.
    Stale,
    /// Never read yet: it has no entries.
    Pending,
}

impl SourceState {
    fn from_wire(value: i32) -> Self {
        match WatchStargatesSourceState::try_from(value) {
            Ok(WatchStargatesSourceState::Live) => Self::Live,
            Ok(WatchStargatesSourceState::Stale) => Self::Stale,
            Ok(WatchStargatesSourceState::Pending) => Self::Pending,
            Ok(WatchStargatesSourceState::Unspecified) | Err(_) => Self::Unspecified,
        }
    }
}

/// Where a replica sits in the list: its region and its ID. A v2 ID is already unique across
/// the environment (`<region>/<pod>`, D-DSC-01); the region is part of the key because an ID
/// listed for two regions (a misconfiguration) is kept in both, as Stargate keeps it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ReplicaKey {
    /// The replica's region; empty when the list does not know it (v1 lists, and v2 servers
    /// without `--region`).
    pub region: String,
    /// The replica's Stargate ID: the handshake ack's `stargateId` and the control stream's
    /// `connectedStargates` entry for it (D-DSC-05).
    pub id: String,
}

impl fmt::Display for ReplicaKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.region.is_empty() || self.id.starts_with(&format!("{}/", self.region)) {
            f.write_str(&self.id)
        } else {
            write!(f, "{} (region {})", self.id, self.region)
        }
    }
}

// D-DSC-01 (SRD DSC-01, DSC-03, DSC-08): one listed replica, with what a pool needs to dial it.
/// One Stargate replica of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replica {
    /// Region and ID.
    pub key: ReplicaKey,
    /// TLS server name (SNI) to present; the regional router routes QUIC by it. Empty when the
    /// list does not say (then the host of [`Self::ingress_address`] is used).
    pub sni_name: String,
    /// `host:port` to dial for QUIC, usually the regional router. Empty when the list does not
    /// say (a replica in direct mode without `--replica-ingress-address`, or a v1 list without
    /// [`crate::discovery::DiscoveryConfig::v1_ingress_address`]): such a replica is listed but
    /// not dialed.
    pub ingress_address: String,
    /// The replica's own state.
    pub state: ReplicaState,
    /// The replica's v1 gRPC address (`advertise_addr`), for logs.
    pub advertise_addr: String,
}

impl Replica {
    /// A v2 entry. `None` when it has no ID.
    pub(crate) fn from_v2(info: StargateInfo) -> Option<Self> {
        let id = info.stargate_id.trim().to_owned();
        if id.is_empty() {
            return None;
        }
        Some(Self {
            key: ReplicaKey {
                region: info.region.trim().to_owned(),
                id,
            },
            sni_name: info.sni_name.trim().to_owned(),
            ingress_address: info.ingress_address.trim().to_owned(),
            state: ReplicaState::from_wire(info.state),
            advertise_addr: info.advertise_addr.trim().to_owned(),
        })
    }

    // D-DSC-06 (SRD DSC-13, SVC-04): a v1 entry, treated as serving.
    /// A v1 entry (from a server that answered version 0). It carries no SNI name or ingress
    /// address: the SNI name is the host of its `advertise_addr` (its advertised name), and it is
    /// dialed at `v1_ingress` when one is configured. Its state is [`ReplicaState::Unspecified`].
    /// `None` when it has neither an ID nor an advertised address.
    pub(crate) fn from_v1(info: StargateInfo, v1_ingress: Option<&str>) -> Option<Self> {
        let advertise_addr = info.advertise_addr.trim().to_owned();
        let id = match info.stargate_id.trim() {
            "" => advertise_addr.clone(),
            id => id.to_owned(),
        };
        if id.is_empty() {
            return None;
        }
        let sni_name = match host_of(&advertise_addr) {
            "" => id.clone(),
            host => host.to_owned(),
        };
        Some(Self {
            key: ReplicaKey {
                region: String::new(),
                id,
            },
            sni_name,
            ingress_address: v1_ingress.unwrap_or_default().to_owned(),
            state: ReplicaState::Unspecified,
            advertise_addr,
        })
    }

    /// Where to dial the replica; `None` when the list gives no ingress address.
    pub fn target(&self) -> Option<ReplicaTarget> {
        if self.ingress_address.is_empty() {
            return None;
        }
        Some(if self.sni_name.is_empty() {
            ReplicaTarget::from_dial_addr(self.ingress_address.clone())
        } else {
            ReplicaTarget::new(self.ingress_address.clone(), self.sni_name.clone())
        })
    }
}

/// The host of `host:port`, `[v6]:port` or a bare host.
fn host_of(addr: &str) -> &str {
    if let Some(rest) = addr.strip_prefix('[') {
        return rest.split_once(']').map_or(rest, |(host, _)| host);
    }
    match addr.rsplit_once(':') {
        Some((host, port)) if !host.contains(':') && port.parse::<u16>().is_ok() => host,
        _ => addr,
    }
}

// D-DSC-04 (SRD DSC-09, RES-03): the list a pool keeps, through outages.
/// The Stargate replicas of the L2 environment, as the pool proxy currently knows them.
///
/// Updated only by answers from the seed (and, behind a v1 server, from the URLs it hands out);
/// never by an outage: a lost list keeps every entry (D-DSC-04).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplicaList {
    replicas: BTreeMap<ReplicaKey, Replica>,
    version: Option<u32>,
    sources: BTreeMap<String, SourceState>,
}

/// What [`ReplicaList::apply_v2`] left out of an answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct V2Applied {
    /// Entries without an ID.
    pub(crate) without_id: usize,
    /// Regions listed with more entries than the bound: the rest of their entries were not
    /// taken, and the region removed none of its previous entries.
    pub(crate) truncated: BTreeSet<String>,
}

impl ReplicaList {
    /// Every listed replica, by region then ID.
    pub fn replicas(&self) -> impl Iterator<Item = &Replica> {
        self.replicas.values()
    }

    /// The replica at `key`.
    pub fn get(&self, key: &ReplicaKey) -> Option<&Replica> {
        self.replicas.get(key)
    }

    /// The number of listed replicas.
    pub fn len(&self) -> usize {
        self.replicas.len()
    }

    /// Whether no replica is listed (also before the first answer).
    pub fn is_empty(&self) -> bool {
        self.replicas.is_empty()
    }

    /// The version of the answers the list follows: `Some(2)` for a v2 seed, `Some(0)` for a v1
    /// server (the fallback), `None` before the first answer.
    pub fn version(&self) -> Option<u32> {
        self.version
    }

    /// Per region, the best state among its sources in the last v2 answer (`Live` over `Stale`
    /// over `Pending` over `Unspecified`). Empty for v1 lists.
    pub fn sources(&self) -> &BTreeMap<String, SourceState> {
        &self.sources
    }

    // D-DSC-04 (SRD DSC-09, RES-03): the reader rule.
    /// Applies a v2 answer by the reader rule. At most `max_replicas` listed entries are taken per
    /// region, Stargate's bound per source; see [`V2Applied`] for what was left out.
    ///
    /// The answering replica's own region is covered by `local_source` (its region, else the
    /// answer's `region`); every other region by its `remote_sources` entries. A region with a
    /// live source is replaced by its listed entries; every other region, including one the
    /// answer does not mention at all, keeps its previous entries and gains the listed ones. A
    /// region listed with more than `max_replicas` entries counts as not live: its taken entries
    /// are added and none of its previous entries is removed, since the ones left out may still
    /// be listed. Entries kept from a v1 fallback are dropped first: a v2 list is complete for its
    /// scope and its IDs are region-qualified where v1 IDs are bare.
    pub(crate) fn apply_v2(
        &mut self,
        response: WatchStargatesResponse,
        max_replicas: usize,
    ) -> V2Applied {
        let mut sources: BTreeMap<String, SourceState> = BTreeMap::new();
        let mut note = |region: String, state: SourceState| {
            sources
                .entry(region)
                .and_modify(|best| *best = better(*best, state))
                .or_insert(state);
        };
        if let Some(local) = response.local_source {
            let region = match local.region.trim() {
                "" => response.region.trim().to_owned(),
                region => region.to_owned(),
            };
            note(region, SourceState::from_wire(local.state));
        }
        for remote in response.remote_sources {
            note(
                remote.region.trim().to_owned(),
                SourceState::from_wire(remote.state),
            );
        }
        let mut applied = V2Applied::default();
        let mut listed: BTreeMap<String, Vec<Replica>> = BTreeMap::new();
        for info in response.stargates {
            let Some(replica) = Replica::from_v2(info) else {
                applied.without_id += 1;
                continue;
            };
            let region = listed.entry(replica.key.region.clone()).or_default();
            if region.len() < max_replicas {
                region.push(replica);
            } else {
                applied.truncated.insert(replica.key.region.clone());
            }
        }
        // D-DSC-04 (SRD DSC-09): only a live source that was read in full removes a replica.
        let removes: BTreeSet<&String> = sources
            .iter()
            .filter(|(region, state)| {
                **state == SourceState::Live && !applied.truncated.contains(*region)
            })
            .map(|(region, _)| region)
            .collect();
        let previous = if self.version == Some(WATCH_STARGATES_VERSION) {
            std::mem::take(&mut self.replicas)
        } else {
            BTreeMap::new()
        };
        let mut next: BTreeMap<ReplicaKey, Replica> = previous
            .into_iter()
            .filter(|(key, _)| !removes.contains(&key.region))
            .collect();
        for replica in listed.into_values().flatten() {
            next.insert(replica.key.clone(), replica);
        }
        self.replicas = next;
        self.version = Some(WATCH_STARGATES_VERSION);
        self.sources = sources;
        applied
    }

    // D-DSC-06 (SRD DSC-13, SVC-04), D-DSC-04 (SRD DSC-09): v1 behaviour, without expiry.
    /// Sets the list from the last set of every v1 source (the seed and the URLs it hands out),
    /// as their union: each source's set is replaced by its own answers and kept through its
    /// outages. The first source listing an ID wins.
    pub(crate) fn set_v1<'a>(&mut self, sets: impl IntoIterator<Item = &'a Vec<Replica>>) {
        let mut replicas = BTreeMap::new();
        for set in sets {
            for replica in set {
                replicas
                    .entry(replica.key.clone())
                    .or_insert_with(|| replica.clone());
            }
        }
        self.replicas = replicas;
        self.version = Some(0);
        self.sources.clear();
    }
}

/// The more useful of two states of one region's sources: one live source makes the region
/// live.
fn better(a: SourceState, b: SourceState) -> SourceState {
    let rank = |state| match state {
        SourceState::Live => 3,
        SourceState::Stale => 2,
        SourceState::Pending => 1,
        SourceState::Unspecified => 0,
    };
    if rank(b) > rank(a) { b } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::pb::WatchStargatesSourceStatus;

    fn info(region: &str, pod: &str, state: StargateReplicaState) -> StargateInfo {
        StargateInfo {
            stargate_id: format!("{region}/{pod}"),
            advertise_addr: format!("{pod}.{region}.example:50071"),
            region: region.to_owned(),
            sni_name: format!("{pod}.{region}.example"),
            ingress_address: format!("quic.{region}.example:50072"),
            state: state as i32,
            ..StargateInfo::default()
        }
    }

    fn source(region: &str, state: WatchStargatesSourceState) -> WatchStargatesSourceStatus {
        WatchStargatesSourceStatus {
            region: region.to_owned(),
            since_unix_ms: 1,
            state: state as i32,
        }
    }

    fn answer(
        local: WatchStargatesSourceState,
        remote: &[(&str, WatchStargatesSourceState)],
        replicas: &[(&str, &str)],
    ) -> WatchStargatesResponse {
        WatchStargatesResponse {
            stargates: replicas
                .iter()
                .map(|(region, pod)| info(region, pod, StargateReplicaState::Ready))
                .collect(),
            version: WATCH_STARGATES_VERSION,
            region: "east".to_owned(),
            remote_sources: remote
                .iter()
                .map(|(region, state)| source(region, *state))
                .collect(),
            local_source: Some(source("east", local)),
            ..WatchStargatesResponse::default()
        }
    }

    fn ids(list: &ReplicaList) -> Vec<&str> {
        list.replicas()
            .map(|replica| replica.key.id.as_str())
            .collect()
    }

    use WatchStargatesSourceState::{Live, Pending, Stale};

    // D-DSC-04 (SRD DSC-09, RES-03): a live source replaces its region; a stale or pending one
    // only adds; a region the answer does not mention keeps its entries.
    #[test]
    fn the_reader_rule() {
        let mut list = ReplicaList::default();
        list.apply_v2(
            answer(
                Live,
                &[("west", Live), ("north", Live)],
                &[
                    ("east", "sg-0"),
                    ("east", "sg-1"),
                    ("west", "sg-0"),
                    ("north", "sg-0"),
                ],
            ),
            1024,
        );
        assert_eq!(
            ids(&list),
            ["east/sg-0", "east/sg-1", "north/sg-0", "west/sg-0"]
        );

        // West goes stale and lists nothing; north is pending with a new replica; east drops
        // sg-1 and adds sg-2.
        list.apply_v2(
            answer(
                Live,
                &[("west", Stale), ("north", Pending)],
                &[("east", "sg-0"), ("east", "sg-2"), ("north", "sg-1")],
            ),
            1024,
        );
        assert_eq!(
            ids(&list),
            [
                "east/sg-0",
                "east/sg-2",
                "north/sg-0",
                "north/sg-1",
                "west/sg-0"
            ]
        );
        assert_eq!(list.sources()["west"], SourceState::Stale);

        // East's own DNS is stale: east only adds. West is gone from the answer: kept.
        list.apply_v2(
            answer(Stale, &[("north", Live)], &[("north", "sg-1")]),
            1024,
        );
        assert_eq!(
            ids(&list),
            ["east/sg-0", "east/sg-2", "north/sg-1", "west/sg-0"]
        );
    }

    // D-DSC-04 (SRD DSC-09): two sources of one region: one live one is enough to remove.
    #[test]
    fn one_live_source_makes_its_region_authoritative() {
        let mut list = ReplicaList::default();
        list.apply_v2(
            answer(
                Live,
                &[("west", Live)],
                &[("west", "sg-0"), ("west", "sg-1")],
            ),
            1024,
        );
        list.apply_v2(
            answer(
                Live,
                &[("west", Stale), ("west", Live)],
                &[("west", "sg-1")],
            ),
            1024,
        );
        assert_eq!(ids(&list), ["west/sg-1"]);
    }

    // D-SG-21 (SRD RES-08, DSC-03): a replica's state follows its latest entry.
    #[test]
    fn listed_fields_replace_kept_ones() {
        let mut list = ReplicaList::default();
        list.apply_v2(answer(Live, &[("west", Live)], &[("west", "sg-0")]), 1024);
        let mut stale = answer(Live, &[("west", Stale)], &[]);
        stale
            .stargates
            .push(info("west", "sg-0", StargateReplicaState::Draining));
        list.apply_v2(stale, 1024);
        let key = ReplicaKey {
            region: "west".to_owned(),
            id: "west/sg-0".to_owned(),
        };
        assert_eq!(list.get(&key).unwrap().state, ReplicaState::Draining);
        assert!(!ReplicaState::Draining.accepts_tunnels());
        assert!(ReplicaState::Warming.accepts_tunnels());
    }

    #[test]
    fn entries_without_id_are_skipped() {
        let mut list = ReplicaList::default();
        let mut response = answer(Live, &[], &[("east", "sg-0")]);
        response.stargates.insert(0, StargateInfo::default());
        let applied = list.apply_v2(response, 1024);
        assert_eq!(applied.without_id, 1);
        assert_eq!(ids(&list), ["east/sg-0"]);
    }

    // D-DSC-04 (SRD DSC-09, RES-03), D-DSC-01 (SRD DSC-01): the bound is per region, as
    // Stargate's is per source; a region over it can add entries but removes none, even when
    // its source is live.
    #[test]
    fn the_bound_is_per_region_and_a_truncated_region_removes_nothing() {
        let mut list = ReplicaList::default();
        let both_live = [("west", Live)];
        list.apply_v2(
            answer(
                Live,
                &both_live,
                &[("east", "a"), ("east", "b"), ("west", "a"), ("west", "b")],
            ),
            2,
        );
        assert_eq!(ids(&list), ["east/a", "east/b", "west/a", "west/b"]);

        // West now lists three replicas (over the bound of two) and no longer lists `b`; east
        // drops `b` within the bound.
        let applied = list.apply_v2(
            answer(
                Live,
                &both_live,
                &[("east", "a"), ("west", "a"), ("west", "c"), ("west", "d")],
            ),
            2,
        );
        assert_eq!(applied.truncated, BTreeSet::from(["west".to_owned()]));
        assert_eq!(
            ids(&list),
            ["east/a", "west/a", "west/b", "west/c"],
            "west added `c`, removed nothing; `d` is over the bound"
        );

        // Back within the bound, west's live source removes again.
        let applied = list.apply_v2(answer(Live, &both_live, &[("east", "a"), ("west", "d")]), 2);
        assert!(applied.truncated.is_empty());
        assert_eq!(ids(&list), ["east/a", "west/d"]);
    }

    // D-DSC-06 (SRD DSC-13, SVC-04): a v1 entry is serving, named by its advertised host, and
    // dialed at the configured ingress.
    #[test]
    fn v1_entries() {
        let v1 = StargateInfo {
            stargate_id: "sg-0".to_owned(),
            advertise_addr: "sg-0.east.example:50071".to_owned(),
            ..StargateInfo::default()
        };
        let replica = Replica::from_v1(v1.clone(), Some("quic.east.example:443")).unwrap();
        assert_eq!(replica.key.id, "sg-0");
        assert_eq!(replica.state, ReplicaState::Unspecified);
        assert_eq!(
            replica.target(),
            Some(ReplicaTarget::new(
                "quic.east.example:443",
                "sg-0.east.example"
            ))
        );
        assert_eq!(Replica::from_v1(v1, None).unwrap().target(), None);
        assert_eq!(host_of("[::1]:5"), "::1");
        assert_eq!(host_of("host"), "host");

        // A v2 answer after v1 starts over: v1 IDs are bare.
        let mut list = ReplicaList::default();
        list.set_v1([&vec![replica]]);
        assert_eq!(list.version(), Some(0));
        list.apply_v2(answer(Stale, &[], &[("east", "sg-1")]), 1024);
        assert_eq!(ids(&list), ["east/sg-1"]);
    }
}
