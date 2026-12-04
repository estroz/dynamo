// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool declaration: what every replica of a pool announces in `poolHello` (SDD 3.6,
//! D-PRL-01, D-PRL-06; SDD 3.4, D-SG-23).
//!
//! Every replica of a pool reads the same declaration (the L2 pool chart's values or a field on
//! the DGD's frontend, mounted as a file) and announces it on each control stream. The replica's
//! own identity (replica ID, incarnation) and the connected Stargate replicas are added per stream
//! by the relay role.

use std::collections::BTreeSet;
use std::time::Duration;

use crate::control::RelayError;
use crate::names::{BackendKind, Feature};
use crate::wire::control::{
    DesiredState, MAX_CONNECTED_STARGATES, MAX_METADATA_ENTRIES_PER_MODEL, MAX_MODELS_PER_FRAME,
    MAX_POOL_WEIGHT, ModelAnnouncement, PoolHello,
};

// D-SG-23 (SRD MDL-07, UC-3): the drain deadline when the declaration names none.
/// Drain length when a draining declaration gives no deadline: 5 minutes after the drain
/// started, the same default as Stargate's (`PoolControlConfig::DEFAULT_DRAIN_DEADLINE`).
pub const DEFAULT_POOL_DRAIN: Duration = Duration::from_secs(5 * 60);

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-09), D-PRL-06 (SRD DSC-11): the pool-level announcement.
/// The pool's declaration: every field of `poolHello` that is the same on all of the pool's
/// replicas.
///
/// [`Self::validate`] states the rules; [`crate::control::RelayRole`] refuses a declaration that
/// breaks them, so Stargate never sees a frame it would refuse for its shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolDeclaration {
    /// The pool's backend kind (D-PRL-07): `dynamo` for the Dynamo frontend, `openai_http` for
    /// Pylon.
    pub backend_kind: BackendKind,
    /// Optimization features every replica of the pool supports (D-SG-24). Each is sent once,
    /// in [`Feature::ALL`] order.
    pub features: Vec<Feature>,
    /// The routing key the pool's namespace declares (Stargate requires the one the handshake
    /// bound); `None` for an unscoped pool. Must not be empty.
    pub routing_key: Option<String>,
    /// Models the pool serves, with their metadata. Names must be unique and not empty.
    pub models: Vec<ModelAnnouncement>,
    /// The pool's desired state (D-PRL-06). Never a replica's own state: a replica that shuts
    /// down reports its models as draining instead ([`crate::control::RelayRole`]).
    pub desired_state: DesiredState,
    /// Drain deadline, Unix milliseconds. Required when `desired_state` is draining and absent
    /// otherwise: computed once from the declaration ([`Self::draining`]), so every replica, and
    /// every Stargate replica, gets the same deadline.
    pub drain_deadline_unix_ms: Option<u64>,
    /// Ramp weight in percent, 0 to 100 (D-SG-25); `None` is unknown (Stargate reads 100).
    pub weight: Option<u8>,
}

impl PoolDeclaration {
    /// An active pool of `backend_kind` serving `models`, with no features, no routing key and
    /// no weight.
    pub fn new<I, S>(backend_kind: BackendKind, models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            backend_kind,
            features: Vec::new(),
            routing_key: None,
            models: models
                .into_iter()
                .map(|name| ModelAnnouncement {
                    name: name.into(),
                    metadata: Vec::new(),
                })
                .collect(),
            desired_state: DesiredState::Active,
            drain_deadline_unix_ms: None,
            weight: None,
        }
    }

    // D-SG-23 (SRD MDL-07), D-PRL-06 (SRD DSC-11): one deadline for every replica.
    /// This declaration, draining: the deadline is `deadline_unix_ms` when the declaration names
    /// one, else the drain's start plus [`DEFAULT_POOL_DRAIN`]. Both inputs come from the
    /// declaration, so every replica computes the same deadline.
    pub fn draining(mut self, started_unix_ms: u64, deadline_unix_ms: Option<u64>) -> Self {
        let default = started_unix_ms.saturating_add(DEFAULT_POOL_DRAIN.as_millis() as u64);
        self.desired_state = DesiredState::Draining;
        self.drain_deadline_unix_ms = Some(deadline_unix_ms.unwrap_or(default));
        self
    }

    /// Checks the rules on the fields, plus the wire limits of `poolHello` (at most
    /// `MAX_MODELS_PER_FRAME` models and `MAX_METADATA_ENTRIES_PER_MODEL` metadata entries each).
    pub fn validate(&self) -> Result<(), RelayError> {
        let invalid = |message: String| Err(RelayError::InvalidDeclaration(message));
        if self.routing_key.as_deref() == Some("") {
            return invalid("routing_key must not be empty".to_owned());
        }
        if self.models.len() > MAX_MODELS_PER_FRAME {
            return invalid(format!(
                "{} models exceed the limit of {MAX_MODELS_PER_FRAME}",
                self.models.len()
            ));
        }
        let mut names = BTreeSet::new();
        for model in &self.models {
            if model.name.is_empty() {
                return invalid("model names must not be empty".to_owned());
            }
            if !names.insert(model.name.as_str()) {
                return invalid(format!("model {:?} is declared twice", model.name));
            }
            if model.metadata.len() > MAX_METADATA_ENTRIES_PER_MODEL {
                return invalid(format!(
                    "model {:?} has more than {MAX_METADATA_ENTRIES_PER_MODEL} metadata entries",
                    model.name
                ));
            }
        }
        match (self.desired_state, self.drain_deadline_unix_ms) {
            (DesiredState::Draining, None) => {
                return invalid("a draining declaration needs a drain deadline".to_owned());
            }
            (DesiredState::Active, Some(_)) => {
                return invalid("a drain deadline needs a draining declaration".to_owned());
            }
            _ => {}
        }
        if self.weight.is_some_and(|weight| weight > MAX_POOL_WEIGHT) {
            return invalid(format!("weight must be at most {MAX_POOL_WEIGHT}"));
        }
        Ok(())
    }

    /// Names of the declared models, sorted.
    pub(crate) fn model_names(&self) -> BTreeSet<String> {
        self.models.iter().map(|model| model.name.clone()).collect()
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-09), D-DSC-05 (SRD DSC-05, OBS-11): the frame.
    /// The `poolHello` for one control stream: this declaration plus the stream's replica ID and
    /// incarnation (the handshake's), `revision`, and the connected Stargate IDs (at most
    /// `MAX_CONNECTED_STARGATES`; more are left out).
    pub(crate) fn hello(
        &self,
        replica_id: &str,
        incarnation: u64,
        revision: u64,
        mut connected_stargates: Vec<String>,
    ) -> PoolHello {
        connected_stargates.truncate(MAX_CONNECTED_STARGATES);
        let features: BTreeSet<Feature> = self.features.iter().copied().collect();
        PoolHello {
            replica_id: replica_id.to_owned(),
            incarnation,
            revision,
            backend_kind: self.backend_kind.as_str().to_owned(),
            features: features
                .into_iter()
                .map(|feature| feature.as_str().to_owned())
                .collect(),
            routing_key: self.routing_key.clone(),
            models: self.models.clone(),
            desired_state: Some(self.desired_state),
            drain_deadline_unix_ms: self.drain_deadline_unix_ms,
            weight: self.weight,
            connected_stargates,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration() -> PoolDeclaration {
        PoolDeclaration::new(BackendKind::Dynamo, ["model-a", "model-b"])
    }

    // D-PRL-01 (SRD PRL-01, DSC-04): the hello carries the declaration and the stream's identity.
    #[test]
    fn hello_carries_declaration_identity_and_coverage() {
        let mut declaration = declaration();
        declaration.features = vec![Feature::StatefulResponses, Feature::KvAwareSelection];
        declaration.routing_key = Some("team-a".to_owned());
        declaration.weight = Some(40);
        let hello = declaration.hello("pod-1", 9, 3, vec!["us-east/sg-0".to_owned()]);
        assert_eq!(hello.replica_id, "pod-1");
        assert_eq!((hello.incarnation, hello.revision), (9, 3));
        assert_eq!(hello.backend_kind, "dynamo");
        assert_eq!(hello.features, ["kv_aware_selection", "stateful_responses"]);
        assert_eq!(hello.routing_key.as_deref(), Some("team-a"));
        assert_eq!(hello.models.len(), 2);
        assert_eq!(hello.desired_state, Some(DesiredState::Active));
        assert_eq!(hello.drain_deadline_unix_ms, None);
        assert_eq!(hello.weight, Some(40));
        assert_eq!(hello.connected_stargates, ["us-east/sg-0"]);

        let many = (0..300).map(|index| format!("r/{index}")).collect();
        assert_eq!(
            declaration
                .hello("pod-1", 9, 4, many)
                .connected_stargates
                .len(),
            MAX_CONNECTED_STARGATES
        );
    }

    // D-SG-23 (SRD MDL-07), D-PRL-06 (SRD DSC-11): the deadline is computed from the declaration.
    #[test]
    fn draining_declaration_always_has_a_deadline() {
        let draining = declaration().draining(1_000, None);
        assert_eq!(draining.desired_state, DesiredState::Draining);
        assert_eq!(draining.drain_deadline_unix_ms, Some(1_000 + 300_000));
        assert_eq!(
            declaration()
                .draining(1_000, Some(5_000))
                .drain_deadline_unix_ms,
            Some(5_000)
        );
        draining.validate().unwrap();
    }

    #[test]
    fn validate_rejects_each_broken_rule() {
        type Break = fn(&mut PoolDeclaration);
        let cases: [(&str, Break); 7] = [
            ("routing_key", |d| d.routing_key = Some(String::new())),
            ("must not be empty", |d| d.models[0].name.clear()),
            ("declared twice", |d| {
                d.models[1].name = "model-a".to_owned()
            }),
            ("needs a drain deadline", |d| {
                d.desired_state = DesiredState::Draining
            }),
            ("needs a draining declaration", |d| {
                d.drain_deadline_unix_ms = Some(1)
            }),
            ("weight", |d| d.weight = Some(101)),
            ("metadata", |d| {
                d.models[0].metadata = vec![(String::new(), String::new()); 65]
            }),
        ];
        for (expected, break_rule) in cases {
            let mut declaration = declaration();
            break_rule(&mut declaration);
            let error = declaration.validate().unwrap_err().to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
        declaration().validate().unwrap();
    }
}
