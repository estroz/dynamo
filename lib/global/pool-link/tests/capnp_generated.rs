// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The checked-in Cap'n Proto code is what `capnpc` generates from the schemas (SDD 3.8,
//! D-API-04, D-API-05; SDD 2.1, D-DEP-07).
//!
//! pool-link checks in the Rust that `capnpc` generates from `schema/pool_link.capnp` and
//! `schema/released/v0_19_2_quic.capnp` (`src/wire/generated/`), so building the crate, the
//! Dynamo frontend's `l2` feature and nvcf's Stargate needs no `capnp` binary. This file keeps the
//! checked-in code honest:
//!
//! - [`generated_code_is_current`] regenerates both files into a temporary directory and
//!   compares them with the checked-in ones. It needs the `capnp` compiler on `PATH`; without it,
//!   it prints why and passes, so only CI legs that install `capnp` catch drift.
//! - [`regenerate`] (ignored by default) writes the files in place. Run it through
//!   `scripts/regen-capnp.sh` after changing a schema or the `capnpc` version.
//!
//! The generator is `capnpc` at the version pinned in `[dev-dependencies]` (`=0.23.3`), so every
//! machine produces the same bytes; the generated code needs a `capnp` runtime of the same minor
//! version (`[dependencies]`). Each file gets the repository's SPDX header and a note naming its
//! schema, followed by `capnpc`'s output verbatim.

use std::path::{Path, PathBuf};
use std::process::Command;

/// One generated file: its schema, the schema directory (`src_prefix`), the module it is
/// included in, and the checked-in file name.
struct Generated {
    schema: &'static str,
    src_prefix: &'static str,
    parent_module: &'static [&'static str],
    file_name: &'static str,
}

/// Both schemas share one file ID, so each is compiled in its own invocation, as the build script
/// that preceded the checked-in code did.
const GENERATED: [Generated; 2] = [
    Generated {
        schema: "schema/pool_link.capnp",
        src_prefix: "schema",
        parent_module: &["wire"],
        file_name: "pool_link_capnp.rs",
    },
    Generated {
        schema: "schema/released/v0_19_2_quic.capnp",
        src_prefix: "schema/released",
        parent_module: &["wire", "released_contract_fixtures"],
        file_name: "v0_19_2_quic_capnp.rs",
    },
];

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn checked_in_dir() -> PathBuf {
    crate_dir().join("src/wire/generated")
}

/// The header every checked-in file starts with.
fn header(generated: &Generated) -> String {
    format!(
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
         // SPDX-License-Identifier: Apache-2.0\n\
         //\n\
         // @generated from `{schema}` by `capnpc` 0.23.3 (lib/global/pool-link/scripts/regen-capnp.sh).\n\
         // Do not edit; change the schema and regenerate. tests/capnp_generated.rs checks it is current.\n\
         \n",
        schema = generated.schema,
    )
}

/// Whether the `capnp` compiler can be run.
fn capnp_available() -> bool {
    Command::new("capnp")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}

/// The checked-in contents of every file, generated into `scratch`.
fn generate(scratch: &Path) -> Vec<(PathBuf, String)> {
    let crate_dir = crate_dir();
    GENERATED
        .iter()
        .map(|generated| {
            capnpc::CompilerCommand::new()
                .src_prefix(crate_dir.join(generated.src_prefix))
                .file(crate_dir.join(generated.schema))
                .default_parent_module(
                    generated
                        .parent_module
                        .iter()
                        .map(|module| (*module).to_owned())
                        .collect(),
                )
                .output_path(scratch)
                .run()
                .unwrap_or_else(|error| panic!("capnpc failed on {}: {error}", generated.schema));
            let output = std::fs::read_to_string(scratch.join(generated.file_name))
                .unwrap_or_else(|error| panic!("capnpc wrote no {}: {error}", generated.file_name));
            (
                checked_in_dir().join(generated.file_name),
                header(generated) + &output,
            )
        })
        .collect()
}

// D-API-04, D-API-05 (SRD PXY-01, SVC-04): the wire code is the schema's, byte for byte.
#[test]
fn generated_code_is_current() {
    if !capnp_available() {
        eprintln!(
            "skipping generated_code_is_current: the `capnp` compiler is not on PATH; install \
             Cap'n Proto to check src/wire/generated/ against the schemas"
        );
        return;
    }
    let scratch = tempfile::tempdir().unwrap();
    let mut stale = Vec::new();
    for (path, expected) in generate(scratch.path()) {
        let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
        if checked_in != expected {
            stale.push(path.display().to_string());
        }
    }
    assert!(
        stale.is_empty(),
        "generated Cap'n Proto code is stale; run lib/global/pool-link/scripts/regen-capnp.sh:\n{}",
        stale.join("\n")
    );
}

/// Writes the generated files in place. Run by `scripts/regen-capnp.sh`.
#[test]
#[ignore = "writes src/wire/generated/; run through scripts/regen-capnp.sh"]
fn regenerate() {
    assert!(
        capnp_available(),
        "the `capnp` compiler must be on PATH to regenerate"
    );
    let scratch = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(checked_in_dir()).unwrap();
    for (path, contents) in generate(scratch.path()) {
        std::fs::write(&path, contents).unwrap();
        eprintln!("wrote {}", path.display());
    }
}
