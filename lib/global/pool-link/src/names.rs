// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend kinds and optimization feature names: the one list every L2 component reads.
//!
//! A pool announces its backend kind and the optimization features it supports (`poolHello`,
//! SDD 3.6, D-PRL-01). Stargate, Pylon and the Dynamo frontend all name those values from this
//! module, so a name can never mean one thing in Stargate and another in a pool proxy.
//!
//! Implements:
//! - SDD 3.6, D-PRL-07 (SRD DSC-12, BKD-05): backend kinds and feature names come from one list;
//!   Stargate refuses to route to a pool whose backend kind it does not know. Parsing an unknown
//!   kind is therefore an error ([`UnknownBackendKind`]).
//! - SDD 3.4, D-SG-24 (SRD BKD-05, BKD-09, PRC-02): each feature has exactly one owning layer,
//!   recorded next to its name ([`Feature::owning_layer`]). Features are off by default; a pool's
//!   declaration only makes a feature eligible, the model's configuration turns it on.
//!
//! - SDD 3.6, D-PRL-09 (SRD PRL-03, PRL-07): the serving roles of a disaggregated pool
//!   ([`ROLE_PREFILL`], [`ROLE_DECODE`], [`SERVING_ROLES`]) the relay reports engine state for;
//!   Stargate takes concurrency and KV capacity from [`ROLE_DECODE`]. A reader keeps a role name
//!   it does not know and ignores it, so a role added later (for example an encode role) needs no
//!   protocol version.
//!
//! Unknown feature names are not errors: a newer pool may declare a feature an older Stargate
//! does not know yet (SRD SVC-04, N-2 window). [`parse_declared_features`] keeps the known ones,
//! returns the unknown ones (the caller warns once per pool incarnation), so the pool is still
//! routed, just without that feature (SRD BKD-08: a missing feature input never fails a request).
//!
//! # Changing this list
//!
//! Adding, renaming or re-homing a backend kind or a feature changes the backend contract. Per
//! SRD PRC-02 such a change must name the feature's owning layer (SRD Appendix F), keep the
//! feature off by default, and be approved by the L2 owner. Names are wire values: never rename
//! one in place; add the new name and keep accepting the old one for the SVC-04 window.
//!
//! Design note: SRD Appendix F lists "Rendering once and token-ID transport" as owned by
//! "Stargate, or its upstream". The upstream (the LLM gateway) is not an L2 layer, so
//! [`Feature::RenderedRequests`] and [`Feature::TokenInput`] record [`OwningLayer::Stargate`].
//! Appendix F does not list `stateful_responses` (SDD D-SG-06); the state lives in the pool,
//! which serves it, and Stargate only stops refusing, so it records [`OwningLayer::PoolProxy`].

use std::fmt;
use std::str::FromStr;

/// The layer that performs a feature (SRD BKD-09). Only that layer may perform it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OwningLayer {
    /// The L2 router.
    Stargate,
    /// The pool proxy: Pylon or the Dynamo frontend's tunnel handler.
    PoolProxy,
    /// The in-pool (L3) router, for example Dynamo's KV router.
    L3,
}

impl OwningLayer {
    /// Stable wire and configuration name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stargate => "stargate",
            Self::PoolProxy => "pool_proxy",
            Self::L3 => "l3",
        }
    }
}

impl fmt::Display for OwningLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error for a backend kind name that is not in [`BackendKind::ALL`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown backend kind {0:?}; expected one of \"dynamo\", \"openai_http\"")]
pub struct UnknownBackendKind(pub String);

/// The kind of serving stack behind a pool proxy (SRD BKD-01, BKD-03).
///
/// D-PRL-07 (SRD DSC-12): Stargate does not route to a pool whose kind it cannot parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BackendKind {
    /// A Dynamo deployment; the pool proxy is the Dynamo frontend.
    Dynamo,
    /// Any engine with an OpenAI-compatible HTTP API; the pool proxy is Pylon.
    OpenAiHttp,
}

impl BackendKind {
    /// Every backend kind, in declaration order.
    pub const ALL: [Self; 2] = [Self::Dynamo, Self::OpenAiHttp];

    /// Stable wire and configuration name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dynamo => "dynamo",
            Self::OpenAiHttp => "openai_http",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackendKind {
    type Err = UnknownBackendKind;

    /// Exact, case-sensitive match on the wire name. Names are machine-written, so no
    /// normalization is applied: two replicas must never disagree on whether a name parses.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == value)
            .ok_or_else(|| UnknownBackendKind(value.to_owned()))
    }
}

impl serde::Serialize for BackendKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> serde::Deserialize<'de> for BackendKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        name.parse().map_err(serde::de::Error::custom)
    }
}

/// Error for a feature name that is not in [`Feature::ALL`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown optimization feature {0:?}")]
pub struct UnknownFeature(pub String);

/// An optimization feature a pool may declare (SRD BKD-05, Appendix F).
///
/// Every feature is off by default (SRD PRC-02): a declaration makes it eligible, and Stargate
/// applies it only when the model's configuration also turns it on (D-SG-24).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// KV-aware pool selection from the conversation key (D-SG-11, D-SG-12; SRD SEL-15).
    KvAwareSelection,
    /// The pool accepts token IDs instead of text (`nvext.token_data`; D-SG-29; SRD BKD-10).
    TokenInput,
    /// A broken stream may continue on another pool (D-SG-29; SRD SEL-14). P2.
    MidStreamMigration,
    /// The pool keeps Responses state, so `previous_response_id` and `conversation` requests
    /// pass through instead of being refused (D-SG-06; SRD ING-12).
    StatefulResponses,
    /// Requests are rendered once upstream and carry a rendering fingerprint (D-SG-29;
    /// SRD BKD-11, PXY-11). P2.
    RenderedRequests,
}

impl Feature {
    /// Every feature, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::KvAwareSelection,
        Self::TokenInput,
        Self::MidStreamMigration,
        Self::StatefulResponses,
        Self::RenderedRequests,
    ];

    /// Stable wire and configuration name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KvAwareSelection => "kv_aware_selection",
            Self::TokenInput => "token_input",
            Self::MidStreamMigration => "mid_stream_migration",
            Self::StatefulResponses => "stateful_responses",
            Self::RenderedRequests => "rendered_requests",
        }
    }

    // D-SG-24 (SRD BKD-09, PRC-02): the one owning layer of each feature, from SRD Appendix F.
    /// The only layer allowed to perform this feature (SRD BKD-09).
    pub const fn owning_layer(self) -> OwningLayer {
        match self {
            Self::KvAwareSelection => OwningLayer::Stargate,
            Self::TokenInput => OwningLayer::Stargate,
            Self::MidStreamMigration => OwningLayer::Stargate,
            Self::StatefulResponses => OwningLayer::PoolProxy,
            Self::RenderedRequests => OwningLayer::Stargate,
        }
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Feature {
    type Err = UnknownFeature;

    /// Exact, case-sensitive match on the wire name. Most callers want
    /// [`parse_declared_features`], which tolerates unknown names.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|feature| feature.as_str() == value)
            .ok_or_else(|| UnknownFeature(value.to_owned()))
    }
}

impl serde::Serialize for Feature {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// The features a pool declared, split into the ones this build knows and the ones it does not.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeclaredFeatures {
    /// Known features, deduplicated, in [`Feature::ALL`] order.
    pub known: Vec<Feature>,
    /// Names this build does not know, in declaration order, deduplicated. They are ignored.
    pub unknown: Vec<String>,
}

impl DeclaredFeatures {
    /// Whether the pool declared `feature`.
    pub fn contains(&self, feature: Feature) -> bool {
        self.known.contains(&feature)
    }
}

// D-PRL-07 (SRD DSC-12, BKD-05): unknown feature names are ignored, never fatal.
/// Parse a pool's declared feature names.
///
/// Unknown names are kept in [`DeclaredFeatures::unknown`] and logged at `debug`. The caller
/// warns about them once per pool incarnation (Stargate parses every re-announce, SRD DSC-14,
/// and a `warn` here would repeat on each hello). Unknown names never fail the declaration, so a
/// pool that is newer than this Stargate still serves traffic without the feature (SRD SVC-04,
/// BKD-08).
pub fn parse_declared_features<I, S>(names: I) -> DeclaredFeatures
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut declared = DeclaredFeatures::default();
    for name in names {
        let name = name.as_ref();
        match name.parse::<Feature>() {
            Ok(feature) => {
                if !declared.known.contains(&feature) {
                    declared.known.push(feature);
                }
            }
            Err(_) => {
                if !declared.unknown.iter().any(|seen| seen == name) {
                    declared.unknown.push(name.to_owned());
                }
            }
        }
    }
    declared.known.sort_unstable();
    if !declared.unknown.is_empty() {
        tracing::debug!(
            unknown_features = ?declared.unknown,
            "pool declared optimization features this build does not know; ignoring them"
        );
    }
    declared
}

// D-PRL-09 (SRD PRL-03, PRL-07): per-role state of disaggregated pools.
/// The prefill role of a disaggregated pool (Dynamo's prefill workers).
pub const ROLE_PREFILL: &str = "prefill";
/// The decode role of a disaggregated pool (Dynamo's decode workers). Stargate takes a
/// disaggregated pool's concurrency and KV capacity from this role (D-PRL-09).
pub const ROLE_DECODE: &str = "decode";
/// Every serving role name a relay reports, in a stable order.
pub const SERVING_ROLES: [&str; 2] = [ROLE_PREFILL, ROLE_DECODE];

#[cfg(test)]
mod tests {
    use super::*;

    // D-PRL-07 (SRD DSC-12): backend kind names round-trip and unknown kinds are errors.
    #[test]
    fn backend_kinds_round_trip_and_unknown_kinds_fail() {
        for kind in BackendKind::ALL {
            assert_eq!(kind.as_str().parse::<BackendKind>(), Ok(kind));
            assert_eq!(kind.to_string(), kind.as_str());
        }
        assert_eq!(BackendKind::Dynamo.as_str(), "dynamo");
        assert_eq!(BackendKind::OpenAiHttp.as_str(), "openai_http");
        for bad in ["", "Dynamo", "openai-http", "vllm", " dynamo"] {
            assert_eq!(
                bad.parse::<BackendKind>(),
                Err(UnknownBackendKind(bad.to_owned()))
            );
        }
    }

    #[test]
    fn backend_kind_serde_uses_wire_names() {
        let json = serde_json::to_string(&BackendKind::OpenAiHttp).unwrap();
        assert_eq!(json, "\"openai_http\"");
        let kind: BackendKind = serde_json::from_str("\"dynamo\"").unwrap();
        assert_eq!(kind, BackendKind::Dynamo);
        assert!(serde_json::from_str::<BackendKind>("\"sglang\"").is_err());
    }

    // D-SG-24 (SRD BKD-09, PRC-02): every feature has one owning layer; names are stable.
    #[test]
    fn features_have_stable_names_and_one_owning_layer() {
        let expected = [
            ("kv_aware_selection", OwningLayer::Stargate),
            ("token_input", OwningLayer::Stargate),
            ("mid_stream_migration", OwningLayer::Stargate),
            ("stateful_responses", OwningLayer::PoolProxy),
            ("rendered_requests", OwningLayer::Stargate),
        ];
        assert_eq!(Feature::ALL.len(), expected.len());
        for (feature, (name, layer)) in Feature::ALL.into_iter().zip(expected) {
            assert_eq!(feature.as_str(), name);
            assert_eq!(name.parse::<Feature>(), Ok(feature));
            assert_eq!(feature.owning_layer(), layer);
        }
        assert_eq!(OwningLayer::PoolProxy.to_string(), "pool_proxy");
        assert_eq!(OwningLayer::L3.as_str(), "l3");
    }

    // D-PRL-07 (SRD BKD-05): unknown feature names are ignorable, known ones dedupe.
    #[test]
    fn declared_features_ignore_unknown_names() {
        let declared = parse_declared_features([
            "stateful_responses",
            "future_feature",
            "kv_aware_selection",
            "stateful_responses",
            "future_feature",
        ]);
        assert_eq!(
            declared.known,
            vec![Feature::KvAwareSelection, Feature::StatefulResponses]
        );
        assert_eq!(declared.unknown, vec!["future_feature".to_owned()]);
        assert!(declared.contains(Feature::KvAwareSelection));
        assert!(!declared.contains(Feature::TokenInput));
        assert_eq!(
            parse_declared_features(Vec::<String>::new()),
            DeclaredFeatures::default()
        );
    }
}
