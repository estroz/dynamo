// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compiles the L2 tunnel schema (D-API-04, D-API-05).

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=schema/pool_link.capnp");
    capnpc::CompilerCommand::new()
        .src_prefix("schema")
        .file("schema/pool_link.capnp")
        .run()?;
    Ok(())
}
