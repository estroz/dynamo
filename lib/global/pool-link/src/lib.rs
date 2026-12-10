// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # dynamo-pool-link
//!
//! The code that the L2 router (Stargate) and both L2 pool proxies (Pylon and the Dynamo frontend)
//! must run identically. It exists because pool proxies can only dial out (SRD PXY-01): every
//! request and every piece of pool state reaches Stargate over a QUIC tunnel that the pool opened.
//!
//! Design references use the IDs of the L2 SDD (`D-...`); requirement references use the IDs of
//! the L2 SRD (`ING-..`, `PXY-..`, and so on). The SDD keeps both in `traceability.json`, and its
//! `check-trace.py` verifies that every `D-...` cited in this crate is defined.
//!
//! | Module | SDD item | Purpose |
//! |---|---|---|
//! | [`wire`] | D-API-04, D-API-05, D-SG-23 | Cap'n Proto frames: request streams, handshake v2, control stream (protocol version 3: the `drain` frame) |
//! | [`client`] | D-PXY-01, D-PXY-02 | Tunnel client: dial, SNI, QUIC config, handshake v2, stream dispatch to a handler, reconnects |
//! | [`auth`] | D-SEC-03 | Pool token provider: projected token file, static token for tests |
//! | [`control`] | D-PRL-01..05, D-PRL-08, D-SEC-03, D-DSC-05, D-SG-23, D-PXY-06 | Relay role: announcement, state publication, token refresh, lifecycle, and the pool's drain from Stargate on the control stream |
//! | [`names`] | D-PRL-07, D-SG-24 | Backend kinds and optimization feature names, with owning layers |
//! | [`headers`] | D-PXY-12 | Header policy: internal headers, required headers, priority mapping |
//! | [`refusal`] | D-API-10 | Error codes, refusal headers and the OpenAI error body |
//! | [`state`] | D-PRL-08 | `PoolShare`, the one pool state type, and its conversions |
//! | [`conversation_key`] | D-SG-11, D-SG-31 | Conversation key spec `ck1`, reference implementation, golden vectors |
//! | `discovery` (feature `discovery`) | D-DSC-02..06, D-DEP-07 | WatchStargates v2 follower and one tunnel per listed Stargate replica |
//!
//! The relay role ([`control::RelayRole`]) plugs into the tunnel client as its control-stream
//! hook ([`client::ControlStreamHook`]).
//!
//! Placement rule (SDD C-01, D-DEP-01): code is here only when a component in this repository must
//! run the same logic as Stargate or Pylon and both copies must stay identical. Nothing in this
//! crate starts a task or opens a connection unless a caller asks it to (D-PXY-13).

pub mod auth;
pub mod client;
pub mod control;
pub mod conversation_key;
#[cfg(feature = "discovery")]
pub mod discovery;
pub mod feed;
pub mod headers;
pub mod names;
pub mod refusal;
pub mod state;
pub mod wire;
