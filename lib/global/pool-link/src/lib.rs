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
//! | [`wire`] | D-API-04, D-API-05, D-SG-23, D-PRL-09, D-PXY-15 | Cap'n Proto frames: request streams, handshake v2, control stream (protocol version 4: the relay's `poolState`, the `joined` ack), the accounting feed |
//! | [`client`] | D-PXY-01, D-PXY-02, D-SG-21 | Tunnel client: dial, SNI, QUIC config, handshake v2, stream dispatch to a handler, reconnects, go-away by connection close |
//! | [`auth`] | D-SEC-03 | Pool token provider: projected token file, static token for tests |
//! | [`control`] | D-PRL-01, D-PRL-02, D-DEP-12 | The pool declaration file and Stargate's refusal codes |
//! | [`relay`] | D-PRL-01..04, D-PRL-09, D-SEC-03, D-DSC-05, D-SG-23, D-DEP-12 | The separate pool relay's core: announcement and lease on a control stream to every Stargate replica, combining the proxies' feeds with the pool-wide state, delta publication |
//! | [`feed`] | D-PXY-15, D-PRL-05, D-PXY-06 | The accounting feed: the proxy's feed port, the relay's feed client, token validation |
//! | [`names`] | D-PRL-07, D-SG-24 | Backend kinds and optimization feature names, with owning layers |
//! | [`headers`] | D-PXY-12 | Header policy: internal headers, required headers, priority mapping |
//! | [`refusal`] | D-API-10 | Error codes, refusal headers and the OpenAI error body |
//! | [`state`] | D-PRL-08 | `PoolShare`, the one pool state type, and its conversions |
//! | [`conversation_key`] | D-SG-11, D-SG-31 | Conversation key spec `ck1`, reference implementation, golden vectors |
//! | `discovery` (feature `discovery`) | D-DSC-02..06, D-DEP-07 | WatchStargates v2 follower and one tunnel per listed Stargate replica |
//!
//! The relay ([`relay::Relay`]) plugs into the relay's tunnel client as its control-stream hook
//! ([`client::ControlStreamHook`]); a pool proxy's tunnel client has none (protocol version 4) and
//! publishes its accounting through its feed port ([`feed::FeedServer`]).
//!
//! How the follow-on components use the relay core and the feed (the traits a relay binary
//! implements, how a proxy publishes, the wire changes Stargate reads, configuration and metric
//! names) is in `docs/relay.md`.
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
pub mod relay;
pub mod state;
pub mod wire;
