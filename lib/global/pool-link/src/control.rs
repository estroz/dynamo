// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pool declaration and Stargate's refusal codes: what the pool relay announces, and how its
//! membership is reported (SDD 3.6, D-PRL-01, D-PRL-02; SDD 5, D-DEP-12; SDD 2.1, D-DEP-01).
//!
//! The relay role that ran inside every pool proxy replica (protocol versions 2 and 3) moved to
//! the separate pool relay, `crate::relay` (SDD 3.6, D-PRL-09, decided 2026-12-09): pool proxies
//! open no control stream from protocol version 4. What stays here is shared by the relay and the
//! proxies:
//!
//! - [`PoolDeclaration`], [`read_declaration`]: the pool declaration file, the one bounded reader
//!   and parser both relay binaries (and the proxies, for their served models) read
//!   (D-PRL-01, D-PRL-02 for its generation, D-DEP-01). See the `declaration` docs for the format.
//! - [`refusal_code`], [`REFUSAL_CODES`]: Stargate's refusal reasons as bounded codes for the
//!   membership metric (D-DEP-12), and the seed's refusals for `crate::discovery`.
//! - [`RelayError`]: why a declaration or the relay's timing was refused.
//!
//! Compatibility: the declaration file format, the refusal codes and their texts are unchanged
//! from the embedded role; the operators' conformance copies keep matching them.

mod declaration;
mod refusals;

pub use declaration::{
    ANNOUNCEMENT_STARGATE_ID_BYTES, DeclarationFileError, MAX_DECLARATION_FILE_BYTES,
    ParsedDeclaration, PoolDeclaration, ReadDeclaration, read_declaration,
};
pub use refusals::{
    REFUSAL_CODES, REFUSAL_INVALID_ANNOUNCEMENT, REFUSAL_NOT_AUTHORIZED, REFUSAL_OTHER,
    REFUSAL_POOL_WITHDRAWN, REFUSAL_REGISTRATION_CONFLICT, REFUSAL_ROUTING_KEY_CONFLICT,
    REFUSAL_STALE_INCARNATION, refusal_code,
};
#[cfg(feature = "discovery")]
pub(crate) use refusals::{SEED_IDENTITY_MAY_NOT_READ, SEED_TOKEN_NOT_ACCEPTED};

/// Why the relay refused its inputs.
#[derive(Debug, thiserror::Error)]
pub enum RelayError {
    /// The pool declaration breaks a rule of [`PoolDeclaration::validate`].
    #[error("invalid pool declaration: {0}")]
    InvalidDeclaration(String),
    /// A [`crate::relay::RelayTiming`] value is zero or out of order.
    #[error("invalid relay timing: {0}")]
    InvalidTiming(String),
}
