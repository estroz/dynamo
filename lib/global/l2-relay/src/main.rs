// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `dynamo-l2-relay` binary: the Dynamo pool relay of L2 (SDD 3.6, D-PRL-09). See the
//! `dynamo_l2_relay` crate docs for what it does and what the operator renders for it.

use clap::Parser;
use dynamo_l2_relay::config::RelayArgs;

fn main() -> anyhow::Result<()> {
    dynamo_runtime::logging::init();
    let args = RelayArgs::parse();
    // D-DEP-10 (SRD MDL-01, PSA-08): a bad configuration fails before anything starts.
    let config = args.resolve(|name| std::env::var(name).ok())?;
    let worker = dynamo_runtime::Worker::from_settings()?;
    worker.execute(move |runtime| dynamo_l2_relay::run_process(runtime, config))
}
