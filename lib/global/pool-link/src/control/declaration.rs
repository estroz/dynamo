// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool declaration: what every replica of a pool announces in `poolHello` (SDD 3.6,
//! D-PRL-01; D-PRL-02 for its generation; SDD 2.1, D-DEP-01 for the one reader both proxies use).
//! SRD PRL-01, DSC-04, MDL-10, PRL-02, DSC-07, PRC-03.
//!
//! Every relay replica of a pool reads the same declaration (the L2 pool chart's values or a field
//! on the DGD, mounted as a file) and announces it on each control stream; the proxies read it for
//! the models they serve. The relay replica's own identity (replica ID, incarnation) and the
//! connected Stargate replicas are added per stream by the relay (`crate::relay`).
//!
//! The declaration carries no desired state (SDD 0.62: D-PRL-06 retired). Drains are managed
//! top-down: Stargate holds them from the L2 control plane and tells the proxy with its `drain`
//! control frame (SDD 3.4, D-SG-23), and `poolHello` announces no desired state (its deprecated
//! `desiredState` and `drainDeadlineUnixMs` stay unset).
//!
//! # The declaration file (D-PRL-01, D-DEP-01)
//!
//! Both pool proxies read the same file format, so its reader and parser are here, once
//! ([`read_declaration`], [`PoolDeclaration::parse`], [`PoolDeclaration::check_announcement_size`]).
//! JSON, one object, unknown fields refused:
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
//! - `backend_kind`: optional; defaults to, and must be, the reading proxy's kind (`dynamo` for
//!   the Dynamo frontend, `openai_http` for Pylon).
//! - `features`: optional names from `crate::names`; unknown names are dropped and returned
//!   ([`ParsedDeclaration::unknown_features`]) so the proxy can warn, and a file written for a
//!   newer release still loads (SRD SVC-04).
//! - `routing_key`: optional, not empty.
//! - `models`: required, at least one; names unique and not blank; `metadata` an optional
//!   string map, announced sorted by key.
//! - `weight`: optional, 0 to 100 (D-SG-25).
//! - `generation`: optional, at least 1 (D-PRL-02, D-DEP-03). Set by the automation that
//!   delivers the declaration, never written by the pool's owner (SRD MDL-13: the declaration
//!   carries no L2 internals the owner must supply). An opaque number that rises whenever the
//!   declaration is created or replaced; only its order is compared, and any value up to
//!   `u64::MAX` is accepted. On Kubernetes the automation stamps the owning resource's creation
//!   time in Unix milliseconds (about 1.8e12), not its `metadata.generation`, which restarts at
//!   1 when the resource is recreated. Every replica sends it in `poolHello` and `withdraw`, so
//!   Stargate can refuse a sibling's late announcement of a withdrawn declaration, and a
//!   recreated declaration (a higher generation) rejoins without a restart
//!   ([`crate::relay::Relay::set_declaration`]).
//! - Deprecated, accepted and ignored: `desired_state`, `drain_started_unix_ms` and
//!   `drain_deadline_unix_ms`. Any JSON value is accepted for each (`null`, `"bogus"`, an object)
//!   and dropped, unchecked: files rendered before drains moved top-down (D-SG-23) carry
//!   `"desired_state": "active"`, and such a file must keep loading through an upgrade, whatever
//!   it says. A `draining` value drains nothing; drain a pool through the L2 control plane. Every
//!   other unknown key is still refused.
//!
//! A file is read with a bound of [`MAX_DECLARATION_FILE_BYTES`] (256 KiB, the control-frame cap:
//! a declaration must fit one `poolHello` anyway, and its JSON is no smaller than the frame's
//! encoding unless padded), must be UTF-8, and must fit one `poolHello` with the reader's replica
//! ID and [`MAX_CONNECTED_STARGATES`] connected Stargate IDs
//! ([`PoolDeclaration::check_announcement_size`]), so a declaration that cannot be announced
//! fails when it is read, not at the first announcement.
//!
//! Compatibility kept: this is the format the Dynamo frontend's `l2::config::PoolConfig` read
//! (ai-dynamo/dynamo `l2/frontend`) and Pylon's copy of it (nvcf `pylon-lib/src/l2/declaration.rs`),
//! field for field and rule for rule; those copies move here. Since the drain keys were
//! deprecated, every file those readers accepted still parses (their drain keys ignored), and so
//! do files with any value for those keys. The operators' Go conformance copies of this parser
//! follow the same rule.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::control::RelayError;
use crate::names::{BackendKind, Feature, parse_declared_features};
use crate::wire::control::{
    ControlFrame, MAX_CONNECTED_STARGATES, MAX_CONTROL_FRAME_BYTES, MAX_METADATA_ENTRIES_PER_MODEL,
    MAX_MODELS_PER_FRAME, MAX_POOL_WEIGHT, ModelAnnouncement, PoolHello, encode_control_frame,
};

/// Largest declaration file read: the control-frame cap (256 KiB, [`MAX_CONTROL_FRAME_BYTES`]).
/// A real declaration is a few KiB.
pub const MAX_DECLARATION_FILE_BYTES: u64 = MAX_CONTROL_FRAME_BYTES as u64;

/// Room reserved per connected Stargate ID (`<region>/<pod>`, D-DSC-01) when checking that a
/// declaration fits one `poolHello` (128 bytes, for [`MAX_CONNECTED_STARGATES`] of them).
pub const ANNOUNCEMENT_STARGATE_ID_BYTES: usize = 128;

/// Why a declaration file was refused. A proxy fails startup with it; a proxy watching the file
/// logs it and keeps the declaration it has.
#[derive(Debug, thiserror::Error)]
pub enum DeclarationFileError {
    /// The file could not be read.
    #[error("cannot read the L2 pool declaration {path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// The I/O error.
        source: std::io::Error,
    },
    /// The file is not a valid declaration.
    #[error("invalid L2 pool declaration {path}: {message}")]
    Invalid {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
}

impl DeclarationFileError {
    /// Whether the file does not exist (a deleted declaration, D-PRL-02).
    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::Read { source, .. } if source.kind() == std::io::ErrorKind::NotFound)
    }
}

/// A declaration parsed from the file format, with the feature names this build does not know
/// (dropped from [`PoolDeclaration::features`]; the proxy warns about them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDeclaration {
    /// The declaration, validated ([`PoolDeclaration::validate`]).
    pub declaration: PoolDeclaration,
    /// Declared feature names this build does not know, in declaration order.
    pub unknown_features: Vec<String>,
}

/// A declaration read from its file ([`read_declaration`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadDeclaration {
    /// The file's contents, as read (a watcher compares them to see a change).
    pub text: String,
    /// The declaration, validated and checked to fit one `poolHello`.
    pub declaration: PoolDeclaration,
    /// Declared feature names this build does not know; not announced.
    pub unknown_features: Vec<String>,
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10), D-DEP-01 (SRD PRC-03): one bounded, strict reader for
// both relay binaries and both pool proxies, at startup and for their file watchers.
/// Reads the declaration file at `path` for a relay (or proxy) of `backend_kind` whose replica ID
/// is `replica_id` (it announces the declaration under that ID): at most [`MAX_DECLARATION_FILE_BYTES`] (a file that grows past the cap is
/// refused without being read whole), strictly UTF-8, parsed ([`PoolDeclaration::parse`]) and
/// checked to fit one `poolHello` ([`PoolDeclaration::check_announcement_size`]). Errors name
/// the file. Blocking: call it off the async runtime.
pub fn read_declaration(
    path: &Path,
    backend_kind: BackendKind,
    replica_id: &str,
) -> Result<ReadDeclaration, DeclarationFileError> {
    use std::io::Read as _;
    let read_error = |source| DeclarationFileError::Read {
        path: path.to_path_buf(),
        source,
    };
    let invalid = |message: String| DeclarationFileError::Invalid {
        path: path.to_path_buf(),
        message,
    };
    let file = std::fs::File::open(path).map_err(read_error)?;
    let mut contents = Vec::new();
    file.take(MAX_DECLARATION_FILE_BYTES + 1)
        .read_to_end(&mut contents)
        .map_err(read_error)?;
    if contents.len() as u64 > MAX_DECLARATION_FILE_BYTES {
        return Err(invalid(format!(
            "larger than {MAX_DECLARATION_FILE_BYTES} bytes"
        )));
    }
    let text = String::from_utf8(contents).map_err(|_| invalid("not UTF-8".to_owned()))?;
    let parsed = PoolDeclaration::parse(&text, backend_kind).map_err(invalid)?;
    parsed
        .declaration
        .check_announcement_size(replica_id)
        .map_err(invalid)?;
    Ok(ReadDeclaration {
        text,
        declaration: parsed.declaration,
        unknown_features: parsed.unknown_features,
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclarationFile {
    #[serde(default)]
    backend_kind: Option<BackendKind>,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default)]
    routing_key: Option<String>,
    models: Vec<DeclarationFileModel>,
    // D-SG-23 (SRD MDL-07, DSC-11): deprecated keys, accepted with any value and dropped, so files
    // rendered before drains moved top-down keep loading. `IgnoredAny` reads and discards any
    // JSON value, `null` included; `deny_unknown_fields` still refuses every other key.
    #[serde(default, rename = "desired_state")]
    _desired_state: Option<IgnoredAny>,
    #[serde(default, rename = "drain_started_unix_ms")]
    _drain_started_unix_ms: Option<IgnoredAny>,
    #[serde(default, rename = "drain_deadline_unix_ms")]
    _drain_deadline_unix_ms: Option<IgnoredAny>,
    #[serde(default)]
    weight: Option<u8>,
    #[serde(default)]
    generation: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclarationFileModel {
    name: String,
    #[serde(default)]
    metadata: BTreeMap<String, String>,
}

// D-PRL-01 (SRD PRL-01, DSC-04, MDL-10): the pool-level announcement.
/// The pool's declaration: every field of `poolHello` that is the same on all of the pool's
/// replicas.
///
/// [`Self::validate`] states the rules; [`crate::relay::Relay`] refuses a declaration that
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
    /// Ramp weight in percent, 0 to 100 (D-SG-25); `None` is unknown (Stargate reads 100).
    pub weight: Option<u8>,
    /// Generation of the declaration, at least 1 (D-PRL-02): set by the automation that
    /// delivers it, never written by the pool's owner (SRD MDL-13). An opaque number that rises
    /// whenever the declaration is created or replaced (D-DEP-03), compared only by order; on
    /// Kubernetes, the owning resource's creation time in Unix milliseconds (not
    /// `metadata.generation`, which restarts at 1 on recreation). Sent in every `poolHello` and
    /// in `withdraw`. `None` when the declaration carries none: Stargate then fences by
    /// incarnation, and a withdrawal lasts until the process restarts or a declaration with a
    /// generation arrives.
    pub generation: Option<u64>,
}

impl PoolDeclaration {
    /// A pool of `backend_kind` serving `models`, with no features, no routing key, no weight and
    /// no generation.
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
            weight: None,
            generation: None,
        }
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
        if self.weight.is_some_and(|weight| weight > MAX_POOL_WEIGHT) {
            return invalid(format!("weight must be at most {MAX_POOL_WEIGHT}"));
        }
        // D-PRL-02 (SRD PRL-02, DSC-07): 0 is the wire's "no generation".
        if self.generation == Some(0) {
            return invalid("generation must be at least 1".to_owned());
        }
        Ok(())
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-10), D-DEP-01 (SRD PRC-03): one parser for both pool
    // proxies.
    /// Parses and validates a declaration in the file format (module docs) for a proxy of
    /// `backend_kind`: the file's kind defaults to it and must equal it. The deprecated drain keys
    /// are accepted with any value and ignored. Fails with a message naming the broken rule.
    pub fn parse(json: &str, backend_kind: BackendKind) -> Result<ParsedDeclaration, String> {
        let file: DeclarationFile =
            serde_json::from_str(json).map_err(|error| error.to_string())?;
        let declared_kind = file.backend_kind.unwrap_or(backend_kind);
        if declared_kind != backend_kind {
            return Err(format!(
                "backend_kind {declared_kind} is not served by this pool proxy; expected \
                 {backend_kind}"
            ));
        }
        if file.models.is_empty() {
            return Err("models must list at least one model".to_owned());
        }
        if file.models.iter().any(|model| model.name.trim().is_empty()) {
            return Err("model names must not be empty".to_owned());
        }
        let declared = parse_declared_features(&file.features);
        let declaration = Self {
            backend_kind: declared_kind,
            features: declared.known,
            routing_key: file.routing_key,
            models: file
                .models
                .into_iter()
                .map(|model| ModelAnnouncement {
                    name: model.name,
                    metadata: model.metadata.into_iter().collect(),
                })
                .collect(),
            weight: file.weight,
            generation: file.generation,
        };
        declaration.validate().map_err(|error| match error {
            RelayError::InvalidDeclaration(message) => message,
            other => other.to_string(),
        })?;
        Ok(ParsedDeclaration {
            declaration,
            unknown_features: declared.unknown,
        })
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-API-05 (SRD PRL-01): the declaration must fit one
    // `poolHello`, checked when it is read instead of at the first announcement.
    /// Checks that a `poolHello` carrying this declaration fits one control frame
    /// ([`MAX_CONTROL_FRAME_BYTES`], 256 KiB) with `replica_id`, the largest incarnation and
    /// revision, the declaration's generation, and [`MAX_CONNECTED_STARGATES`] connected
    /// Stargate IDs of [`ANNOUNCEMENT_STARGATE_ID_BYTES`] bytes each. Fails with the encoder's
    /// message otherwise.
    pub fn check_announcement_size(&self, replica_id: &str) -> Result<(), String> {
        let connected = vec!["s".repeat(ANNOUNCEMENT_STARGATE_ID_BYTES); MAX_CONNECTED_STARGATES];
        let hello = self.hello(replica_id, u64::MAX, u64::MAX, connected);
        encode_control_frame(&ControlFrame::PoolHello(hello))
            .map(|_| ())
            .map_err(|error| {
                format!(
                    "the declaration does not fit one poolHello control frame (limit \
                     {MAX_CONTROL_FRAME_BYTES} bytes, with room for {MAX_CONNECTED_STARGATES} \
                     connected Stargate IDs): {error}"
                )
            })
    }

    /// Names of the declared models, sorted.
    pub(crate) fn model_names(&self) -> BTreeSet<String> {
        self.models.iter().map(|model| model.name.clone()).collect()
    }

    // D-PRL-01 (SRD PRL-01, DSC-04, MDL-10), D-DSC-05 (SRD DSC-05, OBS-11): the frame.
    /// The `poolHello` for one control stream: this declaration plus the stream's replica ID and
    /// incarnation (the handshake's), `revision`, and the connected Stargate IDs (at most
    /// `MAX_CONNECTED_STARGATES`; more are left out). The deprecated desired state and drain
    /// deadline are left unset (D-SG-23): Stargate ignores them.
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
            // D-SG-23 (SRD MDL-07, DSC-11): drains come top-down; the deprecated fields stay unset.
            desired_state: None,
            drain_deadline_unix_ms: None,
            weight: self.weight,
            connected_stargates,
            declaration_generation: self.generation,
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
        declaration.generation = Some(7);
        let hello = declaration.hello("pod-1", 9, 3, vec!["us-east/sg-0".to_owned()]);
        assert_eq!(hello.replica_id, "pod-1");
        assert_eq!((hello.incarnation, hello.revision), (9, 3));
        assert_eq!(hello.backend_kind, "dynamo");
        assert_eq!(hello.features, ["kv_aware_selection", "stateful_responses"]);
        assert_eq!(hello.routing_key.as_deref(), Some("team-a"));
        assert_eq!(hello.models.len(), 2);
        // D-SG-23 (SRD MDL-07, DSC-11): no desired state is announced (deprecated fields unset).
        assert_eq!(hello.desired_state, None);
        assert_eq!(hello.drain_deadline_unix_ms, None);
        assert_eq!(hello.weight, Some(40));
        assert_eq!(hello.connected_stargates, ["us-east/sg-0"]);
        // D-PRL-02 (SRD PRL-02, DSC-07): the generation is announced.
        assert_eq!(hello.declaration_generation, Some(7));

        let many = (0..300).map(|index| format!("r/{index}")).collect();
        assert_eq!(
            declaration
                .hello("pod-1", 9, 4, many)
                .connected_stargates
                .len(),
            MAX_CONNECTED_STARGATES
        );
    }

    #[test]
    fn validate_rejects_each_broken_rule() {
        type Break = fn(&mut PoolDeclaration);
        let cases: [(&str, Break); 6] = [
            ("routing_key", |d| d.routing_key = Some(String::new())),
            ("must not be empty", |d| d.models[0].name.clear()),
            ("declared twice", |d| {
                d.models[1].name = "model-a".to_owned()
            }),
            ("weight", |d| d.weight = Some(101)),
            ("metadata", |d| {
                d.models[0].metadata = vec![(String::new(), String::new()); 65]
            }),
            ("generation must be at least 1", |d| d.generation = Some(0)),
        ];
        for (expected, break_rule) in cases {
            let mut declaration = declaration();
            break_rule(&mut declaration);
            let error = declaration.validate().unwrap_err().to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
        declaration().validate().unwrap();
    }

    const MINIMAL: &str = r#"{"models": [{"name": "model-a"}]}"#;

    fn file(contents: &str) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), contents).unwrap();
        file
    }

    // D-PRL-01 (SRD PRL-01, DSC-04), D-DEP-01 (SRD PRC-03): every field of the file format.
    #[test]
    fn declaration_file_parses_every_field() {
        let parsed = PoolDeclaration::parse(
            r#"{
                "backend_kind": "dynamo",
                "features": ["stateful_responses", "kv_aware_selection", "from_the_future"],
                "routing_key": "team-a",
                "models": [
                    {"name": "model-a", "metadata": {"z": "1", "a": "2"}},
                    {"name": "model-b"}
                ],
                "weight": 40,
                "generation": 1796083200000
            }"#,
            BackendKind::Dynamo,
        )
        .unwrap();
        let declaration = &parsed.declaration;
        assert_eq!(declaration.backend_kind, BackendKind::Dynamo);
        assert_eq!(
            declaration.features,
            [Feature::KvAwareSelection, Feature::StatefulResponses]
        );
        assert_eq!(parsed.unknown_features, ["from_the_future"]);
        assert_eq!(declaration.routing_key.as_deref(), Some("team-a"));
        assert_eq!(declaration.models.len(), 2);
        assert_eq!(
            declaration.models[0].metadata,
            [
                ("a".to_owned(), "2".to_owned()),
                ("z".to_owned(), "1".to_owned())
            ]
        );
        assert_eq!(declaration.weight, Some(40));
        // D-PRL-02 (SRD PRL-02, DSC-07): a creation time in Unix milliseconds, not capped low.
        assert_eq!(declaration.generation, Some(1_796_083_200_000));

        let minimal = PoolDeclaration::parse(MINIMAL, BackendKind::Dynamo).unwrap();
        assert_eq!(
            minimal.declaration.generation, None,
            "no generation stamped"
        );
        assert_eq!(minimal.declaration.backend_kind, BackendKind::Dynamo);
        assert!(minimal.declaration.features.is_empty());

        // The kind defaults to the reader's.
        let pylon = PoolDeclaration::parse(MINIMAL, BackendKind::OpenAiHttp).unwrap();
        assert_eq!(pylon.declaration.backend_kind, BackendKind::OpenAiHttp);
    }

    #[test]
    fn declaration_file_rejects_each_broken_rule() {
        for (json, expected) in [
            (r#"{"models": []}"#, "at least one model"),
            (r#"{"models": [{"name": ""}]}"#, "must not be empty"),
            (r#"{"models": [{"name": "  "}]}"#, "must not be empty"),
            (
                r#"{"models": [{"name": "a"}, {"name": "a"}]}"#,
                "declared twice",
            ),
            (
                r#"{"backend_kind": "openai_http", "models": [{"name": "a"}]}"#,
                "expected dynamo",
            ),
            (
                r#"{"backend_kind": "triton", "models": [{"name": "a"}]}"#,
                "unknown backend kind",
            ),
            (
                r#"{"routing_key": "", "models": [{"name": "a"}]}"#,
                "routing_key",
            ),
            (r#"{"weight": 101, "models": [{"name": "a"}]}"#, "weight"),
            (
                r#"{"generation": 0, "models": [{"name": "a"}]}"#,
                "generation must be at least 1",
            ),
            (
                r#"{"generation": -1, "models": [{"name": "a"}]}"#,
                "invalid value",
            ),
            (
                r#"{"models": [{"name": "a"}], "extra": 1}"#,
                "unknown field",
            ),
            (
                r#"{"models": [{"name": "a", "metadata": {"k": 1}}]}"#,
                "invalid type",
            ),
        ] {
            let error = PoolDeclaration::parse(json, BackendKind::Dynamo).unwrap_err();
            assert!(error.contains(expected), "{json}: {error}");
        }
    }

    // D-SG-23 (SRD MDL-07, DSC-11), D-DEP-01 (SRD PRC-03): the deprecated drain keys are accepted
    // with any value, `null` and wrong types included, and change nothing; files rendered before
    // drains moved top-down keep loading. Any other unknown key is still refused.
    #[test]
    fn deprecated_drain_keys_are_accepted_and_ignored() {
        let plain = PoolDeclaration::parse(MINIMAL, BackendKind::Dynamo)
            .unwrap()
            .declaration;
        for keys in [
            r#""desired_state": "active""#,
            r#""desired_state": "draining""#,
            r#""desired_state": "draining", "drain_started_unix_ms": 1000"#,
            r#""desired_state": "draining", "drain_deadline_unix_ms": 5"#,
            r#""drain_deadline_unix_ms": 5"#,
            r#""desired_state": "bogus""#,
            r#""desired_state": null, "drain_started_unix_ms": null, "drain_deadline_unix_ms": null"#,
            r#""desired_state": 7, "drain_started_unix_ms": "soon", "drain_deadline_unix_ms": -1"#,
            r#""desired_state": {"state": "draining"}, "drain_deadline_unix_ms": [1, 2]"#,
            r#""drain_started_unix_ms": 1.5, "drain_deadline_unix_ms": true"#,
        ] {
            let json = format!(r#"{{"models": [{{"name": "model-a"}}], {keys}}}"#);
            let parsed = PoolDeclaration::parse(&json, BackendKind::Dynamo)
                .unwrap_or_else(|error| panic!("{json}: {error}"));
            assert_eq!(parsed.declaration, plain, "{json}");
            let hello = parsed.declaration.hello("pod-1", 1, 1, Vec::new());
            assert_eq!(
                (hello.desired_state, hello.drain_deadline_unix_ms),
                (None, None),
                "{json}"
            );
        }
        let error = PoolDeclaration::parse(
            r#"{"models": [{"name": "a"}], "desired_states": "active"}"#,
            BackendKind::Dynamo,
        )
        .unwrap_err();
        assert!(error.contains("unknown field"), "{error}");
    }

    #[test]
    fn declaration_file_errors_name_the_path() {
        let read = |path: &Path| read_declaration(path, BackendKind::Dynamo, "pod-1");
        let missing = read(Path::new("/nonexistent/l2/pool.json")).unwrap_err();
        assert!(missing.is_not_found());
        let bad = file("{");
        let error = read(bad.path()).unwrap_err();
        assert!(!error.is_not_found());
        assert!(
            error.to_string().contains(bad.path().to_str().unwrap()),
            "{error}"
        );
        let good = file(MINIMAL);
        let read_back = read(good.path()).unwrap();
        assert_eq!(read_back.text, MINIMAL);
        assert_eq!(read_back.declaration.models[0].name, "model-a");

        // Bounded at the control-frame cap; a file one byte larger is refused.
        let large = file(&" ".repeat(MAX_DECLARATION_FILE_BYTES as usize + 1));
        let error = read(large.path()).unwrap_err();
        assert!(error.to_string().contains("larger than 262144"), "{error}");

        let binary = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(binary.path(), b"{\"models\": [{\"name\": \"\xff\"}]}").unwrap();
        let error = read(binary.path()).unwrap_err();
        assert!(error.to_string().contains("not UTF-8"), "{error}");
    }

    // D-PRL-01 (SRD PRL-01), D-API-05 (SRD PRL-01): a declaration that cannot be announced is
    // caught when it is read.
    #[test]
    fn oversize_declaration_fails_the_announcement_check() {
        let small = PoolDeclaration::parse(MINIMAL, BackendKind::Dynamo).unwrap();
        small
            .declaration
            .check_announcement_size("pod-uid-1")
            .unwrap();

        // 1024 models with 64 metadata entries each: under the file cap, over the frame cap.
        let metadata: serde_json::Map<String, serde_json::Value> = (0..64)
            .map(|index| (format!("k{index:02}"), "v".into()))
            .collect();
        let models: Vec<_> = (0..1024)
            .map(|index| serde_json::json!({"name": format!("m{index:04}"), "metadata": metadata}))
            .collect();
        let json = serde_json::json!({ "models": models }).to_string();
        let large = PoolDeclaration::parse(&json, BackendKind::Dynamo).unwrap();
        let error = large
            .declaration
            .check_announcement_size("pod-uid-1")
            .unwrap_err();
        assert!(error.contains("does not fit one poolHello"), "{error}");

        // The reader runs the same check, with the reader's replica ID: a file under the byte
        // cap whose announcement does not fit (256 Stargate IDs of 128 bytes take 32 KiB of
        // it) is refused.
        let models: Vec<_> = (0..1024)
            .map(|index| serde_json::json!({"name": format!("model-{index:04}-{}", "n".repeat(190))}))
            .collect();
        let json = serde_json::json!({ "models": models }).to_string();
        assert!(
            json.len() < MAX_DECLARATION_FILE_BYTES as usize,
            "{}",
            json.len()
        );
        let near_cap = file(&json);
        let error = read_declaration(near_cap.path(), BackendKind::Dynamo, "pod-1").unwrap_err();
        assert!(
            error.to_string().contains("does not fit one poolHello"),
            "{error}"
        );
    }

    // D-PRL-02 (SRD PRL-02, DSC-07), D-API-05 (SRD PRL-01): the size check announces the
    // generation too: the largest declaration that passes it, with the largest generation,
    // still fits one frame with every connected Stargate ID.
    #[test]
    fn the_announcement_check_counts_the_generation() {
        let declaration_of = |name_len: usize| {
            let mut declaration = PoolDeclaration::new(
                BackendKind::Dynamo,
                (0..1024).map(|index| format!("{index:04}{}", "n".repeat(name_len))),
            );
            declaration.generation = Some(u64::MAX);
            declaration
        };
        // The longest model names that pass.
        let (mut fits, mut too_long) = (0, 512);
        assert!(
            declaration_of(too_long)
                .check_announcement_size("pod-1")
                .is_err()
        );
        while too_long - fits > 1 {
            let middle = (fits + too_long) / 2;
            if declaration_of(middle)
                .check_announcement_size("pod-1")
                .is_ok()
            {
                fits = middle;
            } else {
                too_long = middle;
            }
        }
        let largest = declaration_of(fits);
        let connected = vec!["s".repeat(ANNOUNCEMENT_STARGATE_ID_BYTES); MAX_CONNECTED_STARGATES];
        let hello = largest.hello("pod-1", u64::MAX, u64::MAX, connected);
        assert_eq!(hello.declaration_generation, Some(u64::MAX));
        encode_control_frame(&ControlFrame::PoolHello(hello)).unwrap();
    }
}
