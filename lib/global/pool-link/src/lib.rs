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
//! | [`wire`] | D-API-04, D-API-05 | Cap'n Proto frames: request streams, handshake v2, control stream |
//! | [`names`] | D-PRL-07, D-SG-24 | Backend kinds and optimization feature names, with owning layers |
//! | [`headers`] | D-PXY-12 | Header policy: internal headers, required headers, priority mapping |
//! | [`refusal`] | D-API-10 | Error codes, refusal headers and the OpenAI error body |
//! | [`state`] | D-PRL-08 | `PoolShare`, the one pool state type, and its conversions |
//! | [`conversation_key`] | D-SG-11, D-SG-31 | Conversation key spec `ck1`, reference implementation, golden vectors |
//!
//! The tunnel client (`client`, D-PXY-01), token provider (`auth`, D-SEC-03) and relay role
//! (`control`, D-PRL-01..03) land in later POC slices.
//!
//! Placement rule (SDD C-01, D-DEP-01): code is here only when a component in this repository must
//! run the same logic as Stargate or Pylon and both copies must stay identical. Nothing in this
//! crate starts a task or opens a connection unless a caller asks it to (D-PXY-13).

pub mod conversation_key;
pub mod headers;
pub mod names;
pub mod refusal;
pub mod state;
pub mod wire;
