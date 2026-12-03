// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compiles the L2 tunnel schema (D-API-04, D-API-05).
//!
//! `schema/pool_link.capnp` becomes `crate::wire::pool_link_capnp`. The released v0.19.2 tunnel
//! schema in `schema/released/` is compiled separately, into
//! `crate::wire::released_contract_fixtures::v0_19_2_quic_capnp`, so the compatibility tests can
//! read frames with the exact reader code a released Stargate or Pylon runs. Both files share one
//! file ID, which is why they are compiled in two invocations.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=schema/pool_link.capnp");
    println!("cargo:rerun-if-changed=schema/released/v0_19_2_quic.capnp");
    capnpc::CompilerCommand::new()
        .src_prefix("schema")
        .file("schema/pool_link.capnp")
        .default_parent_module(vec!["wire".into()])
        .run()?;
    capnpc::CompilerCommand::new()
        .src_prefix("schema/released")
        .file("schema/released/v0_19_2_quic.capnp")
        .default_parent_module(vec!["wire".into(), "released_contract_fixtures".into()])
        .run()?;
    Ok(())
}
