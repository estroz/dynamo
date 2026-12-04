// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversation key, specification version `ck1`, with its reference implementation.
//!
//! Every later turn of a conversation repeats its first turn as a prefix, and all of a
//! conversation's KV data lives on the pool that served that first turn. The conversation key is a
//! hash of the first turn, so Stargate can send every turn to the same pool without a store and
//! without a tokenizer. Placement is deterministic only while every Stargate replica computes the
//! same key, including during rolling upgrades and the N-2 window, so the key is a versioned
//! specification: **this documentation is the `ck1` specification**, the code below is its
//! reference implementation, and `tests/vectors/ck1.json` holds its golden vectors.
//!
//! Implements:
//! - SDD 3.4, D-SG-11 (SRD SEL-15, UC-1): what the key covers and when there is no key.
//! - SDD 3.4, D-SG-31 (SRD SEL-06, SEL-15, SVC-04): the versioned spec, header encoding
//!   `ck1:<hex>`, golden vectors.
//! - SDD 3.4, D-SG-12 (SRD SEL-15): the turn flag ([`Turn`]) that tells a first turn from a
//!   continuing one, from the same scan ([`scan`]). It is not part of the versioned key.
//! - SDD 4.3, D-PERF-01 (SRD PER-01): the on-demand scan that stops right after the first user
//!   message, for every endpoint.
//!
//! The key is not a security boundary: it is salted with the caller account so short first turns
//! of different callers do not collide, and only one account can collide with itself.
//!
//! # `ck1` specification
//!
//! ## Inputs
//!
//! - `endpoint`: chat completions (`/v1/chat/completions`), Responses (`/v1/responses`) or
//!   completions (`/v1/completions`). Other endpoints have no key.
//! - `caller_account`: the salt, the `x-caller-account` value as UTF-8 bytes (empty if absent).
//! - `model`: the `x-model` value as UTF-8 bytes. The body's own `model` field is not read.
//! - `body`: the request body bytes as received.
//!
//! ## Parse window and scan
//!
//! Only the first `PARSE_WINDOW_BYTES` = 262144 (256 KiB) bytes of the body are read. The window
//! is cut on bytes, before any decoding, so every implementation sees exactly the same input.
//!
//! The window is read as JSON from its first byte up to the **stop point** (below) and no further.
//! Everything read must be valid JSON (RFC 8259), including members and values the key does not
//! use: structure, UTF-8 inside strings, escape sequences (an unpaired surrogate escape such as
//! `\ud800` is invalid), numbers, and nesting at most 127 arrays or objects deep counting the
//! top-level object (`serde_json`'s recursion limit, which the reference implementation
//! inherits). A number is invalid if its value overflows a 64-bit float (it rounds to infinity,
//! for example `1e400`), even though RFC 8259 allows it; numbers are rounded to the nearest
//! 64-bit float, ties to even (exactly at the overflow boundary, `serde_json` builds with and
//! without its `float_roundtrip` feature may round differently; no vector pins that edge). A
//! violation before the stop point means no key ([`NoKey::InvalidJson`]).
//! Bytes after the stop point are never read, so they are not validated and cannot change the
//! key. JSON whitespace is space, tab, line feed and carriage return only.
//!
//! The stop point is right after the first user message (chat), the first user item or the
//! string `input` (Responses), or `prompt` (completions). If the window ends first, including
//! inside a string or in the middle of a UTF-8 sequence, there is no key
//! ([`NoKey::WindowExceeded`]). The turn flag (below) may read a little past the stop point; that
//! never changes the key.
//!
//! ## Duplicate members
//!
//! When an object has a member name the spec reads more than once, only the first occurrence
//! counts, whatever its value (even `null`); later occurrences are skipped (but still validated
//! if they come before the stop point). This holds for top-level members, message members and
//! part members alike.
//!
//! ## Byte layout
//!
//! `k1 = XXH3-64(B)`, seed 0, where `B` is the concatenation, in this order, of:
//!
//! ```text
//! B       = FIELD(caller_account) FIELD(model) ENTRY*
//! ENTRY   = FIELD(role) PART*
//! PART    = FIELD(text)                          ; a text part
//!         | 0x01 FIELD(kind) FIELD(reference)    ; a media part
//! FIELD(x) = the bytes of x, then one 0x00 byte
//! ```
//!
//! Strings are the JSON-decoded values as UTF-8 (escapes resolved, no normalization). Separators
//! are not escaped: a string containing U+0000 can make two different inputs encode alike. This
//! is accepted, because the key is salted and not a security boundary.
//!
//! The entries, by endpoint:
//!
//! - **Chat completions**: one entry per element of the top-level `messages` array, in order, up to
//!   and including the first message whose `role` is `user`. `role` is the message's `role`.
//! - **Responses**: if a top-level `instructions` member that is a non-empty string occurs before
//!   `input` in the body, first an entry with role `system` and one text part, the instructions.
//!   Then, if `input` is a string, one entry with role `user` and that string as its one text
//!   part. If `input` is an array, one entry per element, in order, up to and including the first
//!   element whose `role` is `user`; elements must be messages (no `type`, or `type` `message`).
//! - **Completions**: one entry with role `prompt` and one text part: the first 4096 bytes
//!   (`COMPLETIONS_PROMPT_BYTES`) of the UTF-8 prompt, cut on bytes. `prompt` must be a string or
//!   an array of exactly one string.
//!
//! `instructions` after `input` is not hashed: reading it would mean scanning past the first user
//! item, through the whole growing history, and a long history would push it out of the window
//! and change the key mid-conversation. The key therefore depends on the client's member order.
//! That is stable across the turns of one client, which serializes its requests the same way
//! every turn; for example openai-python writes `input` before `instructions`, so its
//! instructions are not part of the key.
//!
//! A message's parts come from its `content`: a string is one text part; `null` or a missing
//! `content` is no parts; an array gives one part per element, in order:
//!
//! | Part `type` | Encoded as | `kind` | `reference` |
//! |---|---|---|---|
//! | `text`, `input_text`, `output_text` | text part | | the `text` string |
//! | `refusal` | text part | | the `refusal` string |
//! | `image_url`, `input_image` | media part | `image` | see below, from `image_url`, else `file_id` |
//! | `input_audio` | media part | `audio` | see below, from `input_audio` |
//! | `file`, `input_file` | media part | `file` | see below, from `file`, else the part itself |
//! | `video_url` | media part | `video` | see below, from `video_url` |
//!
//! A media reference is the field itself when it is a string; when it is an object, the first of
//! its string members `url`, `file_id`, `file_url`, `file_data`, `data` that is present and
//! non-empty. "The part itself" means the same rule applied to the part object's own members.
//! The media bytes (for example a `data:` URL) are hashed as given, never fetched. Every other
//! member of a message or a part (`name`, `detail`, `format`, `cache_control`, ...) is ignored.
//!
//! Top-level members other than the ones named above are ignored: `tools`, `tool_choice`,
//! sampling parameters, `stream`, `model`, `metadata`, `store`, ... Tools are excluded because
//! they change across turns without changing the conversation, and a tools change invalidates
//! every pool's prefix anyway (D-SG-11). `previous_response_id` and `conversation` get no special
//! treatment: Stargate detects stateful requests separately, by scanning the top-level members
//! within the same 256 KiB window, before it places a request (D-SG-06).
//!
//! ## No key
//!
//! The request has no key ([`NoKey`]) when:
//!
//! - the endpoint is not one of the three above;
//! - the window does not start (after JSON whitespace) with `{` ([`NoKey::NotAnObject`]);
//! - an entry before the first user message is a tool call: a chat message with a non-empty
//!   `tool_calls` array or a non-null `function_call`, a message with role `tool` or `function`,
//!   or a Responses item whose `type` is not `message` ([`NoKey::ToolCallBeforeUser`]);
//! - the first user message has no media part and no non-empty text part, or the Responses string
//!   input or completions prompt is empty ([`NoKey::EmptyText`]);
//! - more than 256 entries (messages or input items) come before the first user message, or one
//!   message has more than 256 content parts ([`NoKey::TooManyEntries`];
//!   [`MAX_ENTRIES_BEFORE_USER`], [`MAX_PARTS_PER_MESSAGE`]). The caps bound the scan's cost and
//!   memory (D-PERF-01); `instructions` is not an entry;
//! - there is no user message (or no prompt) ([`NoKey::NoUserMessage`]);
//! - a `role`, `content`, part, `instructions` or `prompt` has a shape or part `type` not listed
//!   above ([`NoKey::UnsupportedContent`]). New shapes need a new spec version, never a silent
//!   change;
//! - the JSON is invalid before the stop point ([`NoKey::InvalidJson`]), or the window ends before
//!   it ([`NoKey::WindowExceeded`]).
//!
//! These requests use the session key if present, else plain load-based selection (D-SG-11).
//!
//! ## Header encoding
//!
//! `x-stargate-conversation-key: ck1:<16 lowercase hex digits, zero-padded>`, for example
//! `ck1:00a3f0c2d14e9b77` ([`ConversationKey`]). The prefix names the version, so a reader always
//! knows which spec produced the value. A new version (`ck2`) is enabled per model only after every
//! Stargate replica supports it (D-SG-31).
//!
//! # Turn flag (not part of the key)
//!
//! D-SG-12 places a new conversation and a continuing turn differently, so [`scan`] also returns
//! a [`Turn`]. It is decided by what follows the first user message (chat) or the first user
//! item (Responses array), in the same array, and is not part of the versioned key:
//!
//! 1. After the first user message, skip JSON whitespace. `]` (the list ends) gives `First`.
//! 2. `,`, then JSON whitespace, then the next element. That element is read member by member
//!    (members before the deciding one are skipped and validated) until:
//!    - its first `role` member is read: `assistant`, `tool` or `function` give `Continuing`;
//!      `user`, `system` or `developer` give `First` (a first turn may carry several user
//!      messages, for example a RAG prompt with documents and a question); any other string,
//!      or a non-string role, gives `Unknown`;
//!    - Responses only: its first `type` member is read and is a string other than `message`
//!      (a function call or output, reasoning, ...): `Continuing`. `type` `message` keeps
//!      reading for the role; a non-string `type` gives `Unknown`. In chat, `type` is skipped.
//!
//!    Reading stops at that member: the rest of the element is not read.
//! 3. Everything else gives `Unknown`: the element is not an object, the object ends without a
//!    deciding member, or the bytes are not valid JSON, including `,]` (trailing comma), `,}`,
//!    a window that ends after the `,` or inside the element, and any other byte after the
//!    first user message.
//!
//! A string Responses `input` gives `First`. Completions and requests without a key give
//! `Unknown`. A failure while reading for the turn never changes the key.
//!
//! Design note (D-SG-12): the SDD's first wording was "a continuing turn (an assistant message is
//! present)". Reading only the element after the first user message keeps the scan short, makes a
//! few-shot prompt (an assistant message before the first user message) a first turn, and the
//! role check keeps RAG prompts with several user messages first turns. Stateful Responses
//! requests never use the key or the turn (D-SG-06).
//!
//! # Implementation
//!
//! The scan uses `serde_json`'s `Deserializer` over the window with hand-written
//! `DeserializeSeed` visitors. Members and elements the key does not use are skipped with a
//! visitor that walks them through `deserialize_any`, so `serde_json` validates their strings
//! (UTF-8 and escapes) and numbers like any other value, without building a tree; `IgnoredAny`
//! is not used because it skips strings without validating UTF-8 or surrogate escapes. Strings
//! the key needs are borrowed from the body when they contain no escapes. The scan stops by
//! returning a sentinel error once the decision is made, so the rest of the body is never read.
//!
//! Why `serde_json` and not a hand-written scanner or `sonic-rs`: `serde_json` is already in both
//! workspaces, its string decoding and validation are the reference behaviour every other
//! implementation must match, and the cost that matters is bounded by stopping early, not by raw
//! skipping speed. A full parse into a tree is avoided because a 1 MB body (long tool lists,
//! long histories) would take about a millisecond (research D6, section 2). The unit test
//! `scan_stops_after_first_user_message_in_1mb_body` shows the early stop: the body after the
//! first user message is invalid JSON and the key is still computed.
//!
//! # Measured cost (D-PERF-01)
//!
//! Release build, one core, `bench_ck1` and `bench_ck1_worst_cases` on the development
//! workstation (December 2026); times are per scan:
//!
//! | Body | Size | Time |
//! |---|---|---|
//! | Chat, messages first, long history after | 592 KB | 0.5 us |
//! | Responses, token-dense function calls after the first user item | 1.0 MB | 0.4 us |
//! | Chat, 40 KB tool list before the messages | 592 KB | 39 us |
//! | Worst: 256 long system messages before the user message | 254 KB | 57 us |
//! | Worst: 255 KiB of numeric tools before the messages | 261 KB | 0.36 ms |
//! | Worst: one 255 KiB escaped string before the messages | 261 KB | 0.52 ms |
//! | Worst: 256-part messages filling the window (about 9,500 parts) | 250 KB | 0.67 ms |
//!
//! Typical requests are far under the 50 us target; the worst cases are bounded by the window and
//! the caps. Memory is proportional to the entries and parts kept (at most the window's worth of
//! strings, mostly borrowed) plus `serde_json`'s scratch buffer for the longest escaped string.
//!
//! Design note (D-PERF-01): the SDD quotes about 0.3 ms for the worst case. The per-message part
//! cap does not bound the total number of parts, so many small parts spread over up to 256
//! messages reach 0.67 ms here. A cap on the total parts before the stop point (for example
//! 1,024) would bound it near the tools case; it is left out until the SDD decides.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use xxhash_rust::xxh3::Xxh3;

/// The parse window in bytes: 256 KiB (D-SG-11, Proposed).
pub const PARSE_WINDOW_BYTES: usize = 256 * 1024;
/// How much of a completions prompt is hashed, in bytes: 4 KiB.
pub const COMPLETIONS_PROMPT_BYTES: usize = 4 * 1024;
/// Most entries (messages or input items) allowed before the first user message (D-SG-11).
pub const MAX_ENTRIES_BEFORE_USER: usize = 256;
/// Most content parts allowed in one message (D-SG-11).
pub const MAX_PARTS_PER_MESSAGE: usize = 256;

/// The OpenAI endpoints a conversation key can be computed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Endpoint {
    /// `/v1/chat/completions`.
    ChatCompletions,
    /// `/v1/responses`.
    Responses,
    /// `/v1/completions`.
    Completions,
}

impl Endpoint {
    /// The endpoint for a request path; the query string, if any, is ignored.
    pub fn from_path(path_and_query: &str) -> Option<Self> {
        match path_and_query.split('?').next()? {
            "/v1/chat/completions" => Some(Self::ChatCompletions),
            "/v1/responses" => Some(Self::Responses),
            "/v1/completions" => Some(Self::Completions),
            _ => None,
        }
    }
}

/// Why a request has no conversation key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NoKey {
    /// The body is not a JSON object.
    NotAnObject,
    /// The JSON is invalid before the stop point.
    InvalidJson,
    /// The parse window ended before the stop point.
    WindowExceeded,
    /// No user message (chat, Responses) or no prompt (completions).
    NoUserMessage,
    /// The first user message (or prompt) has no text and no media.
    EmptyText,
    /// A tool call or other non-message item before the first user message.
    ToolCallBeforeUser,
    /// More than [`MAX_ENTRIES_BEFORE_USER`] entries before the first user message, or more than
    /// [`MAX_PARTS_PER_MESSAGE`] parts in one message.
    TooManyEntries,
    /// A role, content, part, instructions or prompt shape that `ck1` does not cover.
    UnsupportedContent,
}

impl NoKey {
    /// Stable label, for metrics and the golden vectors.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotAnObject => "not_an_object",
            Self::InvalidJson => "invalid_json",
            Self::WindowExceeded => "window_exceeded",
            Self::NoUserMessage => "no_user_message",
            Self::EmptyText => "empty_text",
            Self::ToolCallBeforeUser => "tool_call_before_user",
            Self::TooManyEntries => "too_many_entries",
            Self::UnsupportedContent => "unsupported_content",
        }
    }
}

impl fmt::Display for NoKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether the request is a conversation's first turn (D-SG-12). Not part of the key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Turn {
    /// The list ends after the first user message, or the next element is another user, system
    /// or developer message: a new conversation.
    First,
    /// The next element is an assistant, tool or function message, or a Responses item that is
    /// not a message: a later turn.
    Continuing,
    /// Not known: completions, no key, or a next element whose role or type cannot be read.
    #[default]
    Unknown,
}

impl Turn {
    /// Stable label, for metrics and the golden vectors.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Continuing => "continuing",
            Self::Unknown => "unknown",
        }
    }
}

/// Conversation key spec versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyVersion {
    /// This module's spec.
    Ck1,
}

impl KeyVersion {
    /// The header prefix, without the colon.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ck1 => "ck1",
        }
    }
}

/// A conversation key: its spec version and 64-bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConversationKey {
    version: KeyVersion,
    value: u64,
}

impl ConversationKey {
    /// A `ck1` key with this value.
    pub const fn ck1(value: u64) -> Self {
        Self {
            version: KeyVersion::Ck1,
            value,
        }
    }

    /// The spec version.
    pub const fn version(self) -> KeyVersion {
        self.version
    }

    /// The 64-bit value, for rendezvous hashing.
    pub const fn value(self) -> u64 {
        self.value
    }

    /// The `x-stargate-conversation-key` header value, `ck1:<16 hex>`.
    pub fn to_header_value(self) -> http::HeaderValue {
        http::HeaderValue::from_str(&self.to_string())
            .expect("a version and 16 hex digits are a valid header value")
    }
}

impl fmt::Display for ConversationKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{:016x}", self.version.as_str(), self.value)
    }
}

/// Error parsing a conversation key header value.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseKeyError {
    /// A version this build does not implement (for example `ck2` during a rollout).
    #[error("unsupported conversation key version {0:?}")]
    UnsupportedVersion(String),
    /// Not `<version>:<16 hex digits>`.
    #[error("malformed conversation key")]
    Malformed,
}

impl FromStr for ConversationKey {
    type Err = ParseKeyError;

    /// Parse `ck1:<16 hex digits>`. Hex digits may be upper or lower case; anything else,
    /// including surrounding whitespace, is malformed.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (version, hex) = value.split_once(':').ok_or(ParseKeyError::Malformed)?;
        if version != KeyVersion::Ck1.as_str() {
            return Err(ParseKeyError::UnsupportedVersion(version.to_owned()));
        }
        if hex.len() != 16 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ParseKeyError::Malformed);
        }
        u64::from_str_radix(hex, 16)
            .map(Self::ck1)
            .map_err(|_| ParseKeyError::Malformed)
    }
}

/// Read `x-stargate-conversation-key` from a header map: `None` if absent.
pub fn from_headers(headers: &http::HeaderMap) -> Option<Result<ConversationKey, ParseKeyError>> {
    let value = headers.get(crate::headers::HEADER_STARGATE_CONVERSATION_KEY)?;
    Some(
        value
            .to_str()
            .map_err(|_| ParseKeyError::Malformed)
            .and_then(str::parse),
    )
}

/// The result of one scan: the `ck1` key (or why there is none) and the turn flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ck1Scan {
    /// The versioned key, as specified in the module docs.
    pub key: Result<ConversationKey, NoKey>,
    /// First or continuing turn, for D-SG-12; [`Turn::Unknown`] whenever `key` is an error.
    pub turn: Turn,
}

// D-SG-11, D-SG-31 (SRD SEL-06, SEL-15, SVC-04): the ck1 reference implementation.
/// Compute the `ck1` conversation key of a request, as specified in the module docs.
///
/// Pure and deterministic: the result depends only on the arguments. Same as [`scan`] without the
/// turn flag.
pub fn ck1(
    endpoint: Endpoint,
    body: &[u8],
    caller_account: &str,
    model: &str,
) -> Result<ConversationKey, NoKey> {
    scan(endpoint, body, caller_account, model).key
}

// D-PERF-01 (SRD PER-01): one scan that stops right after the first user message.
// D-SG-12 (SRD SEL-15): the turn flag, decided by the byte after the first user message.
/// Compute the `ck1` key and the [`Turn`] in one scan.
///
/// Reads at most [`PARSE_WINDOW_BYTES`] of `body` and stops right after the first user message
/// (plus one byte for the turn flag).
pub fn scan(endpoint: Endpoint, body: &[u8], caller_account: &str, model: &str) -> Ck1Scan {
    let window = &body[..body.len().min(PARSE_WINDOW_BYTES)];
    let unknown = |reason| Ck1Scan {
        key: Err(reason),
        turn: Turn::Unknown,
    };
    let first = window
        .iter()
        .find(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'));
    if first != Some(&b'{') {
        return unknown(NoKey::NotAnObject);
    }
    let state = ScanState::new(endpoint);
    let mut deserializer = serde_json::Deserializer::from_slice(window);
    let result = TopLevel { scan: &state }.deserialize(&mut deserializer);
    if let Some(reason) = state.outcome.get() {
        return unknown(reason);
    }
    // After the first user message the key stands, whatever the bytes that follow.
    if let Err(error) = result
        && !state.stopped.get()
        && !state.user_found.get()
    {
        return unknown(if error.is_eof() && body.len() > window.len() {
            NoKey::WindowExceeded
        } else {
            NoKey::InvalidJson
        });
    }
    if !state.user_found.get() {
        return unknown(NoKey::NoUserMessage);
    }
    Ck1Scan {
        key: Ok(ConversationKey::ck1(state.digest(caller_account, model))),
        turn: state.turn.get(),
    }
}

/// One part of a message.
enum Part<'de> {
    Text(Cow<'de, str>),
    Media(&'static str, Cow<'de, str>),
}

/// One message up to and including the first user message.
struct Entry<'de> {
    role: Cow<'de, str>,
    parts: Vec<Part<'de>>,
}

/// Scan state shared by the visitors. Interior mutability lets nested seeds record a decision
/// and abort the whole parse with a sentinel error.
struct ScanState<'de> {
    endpoint: Endpoint,
    outcome: Cell<Option<NoKey>>,
    stopped: Cell<bool>,
    user_found: Cell<bool>,
    turn: Cell<Turn>,
    instructions: RefCell<Option<Cow<'de, str>>>,
    entries: RefCell<Vec<Entry<'de>>>,
    prompt: RefCell<Option<Cow<'de, str>>>,
}

const STOP: &str = "ck1 scan stopped";

impl<'de> ScanState<'de> {
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            outcome: Cell::new(None),
            stopped: Cell::new(false),
            user_found: Cell::new(false),
            turn: Cell::new(Turn::Unknown),
            instructions: RefCell::new(None),
            entries: RefCell::new(Vec::new()),
            prompt: RefCell::new(None),
        }
    }

    /// Record "no key" (the first reason wins) and abort the parse.
    fn no_key<E: de::Error>(&self, reason: NoKey) -> E {
        if self.outcome.get().is_none() {
            self.outcome.set(Some(reason));
        }
        self.finish()
    }

    /// The decision is made; abort the parse without reading further.
    fn finish<E: de::Error>(&self) -> E {
        self.stopped.set(true);
        E::custom(STOP)
    }

    fn digest(&self, caller_account: &str, model: &str) -> u64 {
        fn field(hasher: &mut Xxh3, bytes: &[u8]) {
            hasher.update(bytes);
            hasher.update(&[0]);
        }
        let mut hasher = Xxh3::new();
        field(&mut hasher, caller_account.as_bytes());
        field(&mut hasher, model.as_bytes());
        if let Some(instructions) = self.instructions.borrow().as_deref()
            && !instructions.is_empty()
        {
            field(&mut hasher, b"system");
            field(&mut hasher, instructions.as_bytes());
        }
        if let Some(prompt) = self.prompt.borrow().as_deref() {
            let bytes = prompt.as_bytes();
            field(&mut hasher, b"prompt");
            field(
                &mut hasher,
                &bytes[..bytes.len().min(COMPLETIONS_PROMPT_BYTES)],
            );
        }
        for entry in self.entries.borrow().iter() {
            field(&mut hasher, entry.role.as_bytes());
            for part in &entry.parts {
                match part {
                    Part::Text(text) => field(&mut hasher, text.as_bytes()),
                    Part::Media(kind, reference) => {
                        hasher.update(&[1]);
                        field(&mut hasher, kind.as_bytes());
                        field(&mut hasher, reference.as_bytes());
                    }
                }
            }
        }
        hasher.digest()
    }
}

/// Skips any JSON value while letting `serde_json` validate it fully (strings, escapes, numbers,
/// nesting), without allocating for unescaped strings. See the module docs on `IgnoredAny`.
#[derive(Clone, Copy)]
struct Skip;

impl<'de> DeserializeSeed<'de> for Skip {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Skip {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key_seed(Skip)?.is_some() {
            map.next_value_seed(Skip)?;
        }
        Ok(())
    }
}

/// A string, borrowed from the input when it has no escapes.
struct CowStr;

impl<'de> Visitor<'de> for CowStr {
    type Value = Cow<'de, str>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Cow::Borrowed(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Cow::Owned(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Cow::Owned(value))
    }
}

impl<'de> DeserializeSeed<'de> for CowStr {
    type Value = Cow<'de, str>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

/// Any JSON value, reduced to what the spec needs from a scalar member.
enum Value<'de> {
    Str(Cow<'de, str>),
    Null,
    Other,
}

struct AnyValue;

impl<'de> Visitor<'de> for AnyValue {
    type Value = Value<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Value::Str(Cow::Borrowed(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Value::Str(Cow::Owned(value.to_owned())))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Value::Str(Cow::Owned(value)))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Value::Other)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Value::Other)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Value::Other)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Value::Other)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        Skip.visit_seq(seq)?;
        Ok(Value::Other)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        Skip.visit_map(map)?;
        Ok(Value::Other)
    }
}

impl<'de> DeserializeSeed<'de> for AnyValue {
    type Value = Value<'de>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

/// Per-object "first occurrence wins" bookkeeping for the member names a visitor reads.
struct Seen<const N: usize> {
    names: [&'static str; N],
    seen: [bool; N],
}

impl<const N: usize> Seen<N> {
    const fn new(names: [&'static str; N]) -> Self {
        Self {
            names,
            seen: [false; N],
        }
    }

    /// The index of `name` if the spec reads it and this is its first occurrence; later
    /// occurrences return `None` and are skipped by the caller.
    fn first(&mut self, name: &str) -> Option<usize> {
        let index = self.names.iter().position(|known| *known == name)?;
        (!std::mem::replace(&mut self.seen[index], true)).then_some(index)
    }
}

/// The top-level request object.
struct TopLevel<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'de> DeserializeSeed<'de> for TopLevel<'_, 'de> {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for TopLevel<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a request object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let scan = self.scan;
        let names = match scan.endpoint {
            Endpoint::ChatCompletions => ["messages", ""],
            Endpoint::Responses => ["input", "instructions"],
            Endpoint::Completions => ["prompt", ""],
        };
        let mut seen = Seen::new(names);
        while let Some(key) = map.next_key_seed(CowStr)? {
            let member = if key.is_empty() {
                None
            } else {
                seen.first(&key)
            };
            match (scan.endpoint, member) {
                (Endpoint::ChatCompletions, Some(0)) => {
                    map.next_value_seed(Items { scan })?;
                    // Items stops at the first user message, so reaching here means none.
                    return Err(scan.no_key(NoKey::NoUserMessage));
                }
                (Endpoint::Responses, Some(0)) => {
                    map.next_value_seed(ResponsesInput { scan })?;
                    // ResponsesInput stops at the first user item or string input.
                    return Err(scan.no_key(NoKey::NoUserMessage));
                }
                (Endpoint::Responses, Some(1)) => match map.next_value_seed(AnyValue)? {
                    Value::Str(text) => *scan.instructions.borrow_mut() = Some(text),
                    Value::Null => {}
                    Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                },
                (Endpoint::Completions, Some(0)) => {
                    map.next_value_seed(Prompt { scan })?;
                    return Err(scan.finish());
                }
                _ => map.next_value_seed(Skip)?,
            }
        }
        Ok(())
    }
}

/// Chat `messages` or Responses `input` array: entries up to the first user message, then the
/// turn probe.
struct Items<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'s, 'de> Items<'s, 'de> {
    fn unsupported<E: de::Error>(self) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

impl<'de> DeserializeSeed<'de> for Items<'_, 'de> {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Items<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let scan = self.scan;
        let mut before_user = 0usize;
        while let Some(entry) = seq.next_element_seed(Message { scan })? {
            let is_user = entry.role == "user";
            if !is_user {
                // D-SG-11 (SRD SEL-15): bounded scan cost (D-PERF-01).
                before_user += 1;
                if before_user > MAX_ENTRIES_BEFORE_USER {
                    return Err(scan.no_key(NoKey::TooManyEntries));
                }
            }
            scan.entries.borrow_mut().push(entry);
            if is_user {
                scan.user_found.set(true);
                // D-SG-12 (SRD SEL-15): the end of the array, or the role or type of the next
                // element, decides the turn. The probe stops as soon as it knows, so the scan
                // reads at most the start of one more element.
                if seq.next_element_seed(TurnProbe { scan })?.is_none() {
                    scan.turn.set(Turn::First);
                }
                return Err(scan.finish());
            }
        }
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<(), A::Error> {
        self.unsupported()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        self.unsupported()
    }
}

/// Called only when an element follows the first user message: reads the element's members up
/// to its `role` (or, for Responses, a non-message `type`), sets the turn and aborts. Members
/// before that are skipped (validated); nothing after it is read.
struct TurnProbe<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'s, 'de> TurnProbe<'s, 'de> {
    fn decide<T, E: de::Error>(self, turn: Turn) -> Result<T, E> {
        self.scan.turn.set(turn);
        Err(self.scan.finish())
    }

    fn unknown<T, E: de::Error>(self) -> Result<T, E> {
        self.decide(Turn::Unknown)
    }
}

/// The turn a next element with this `role` means.
fn turn_for_role(role: &str) -> Turn {
    match role {
        "assistant" | "tool" | "function" => Turn::Continuing,
        "user" | "system" | "developer" => Turn::First,
        _ => Turn::Unknown,
    }
}

impl<'de> DeserializeSeed<'de> for TurnProbe<'_, 'de> {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for TurnProbe<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the element after the first user message")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let responses = self.scan.endpoint == Endpoint::Responses;
        let mut seen = Seen::new(["role", "type"]);
        while let Some(key) = map.next_key_seed(CowStr)? {
            match seen.first(&key) {
                Some(0) => {
                    return match map.next_value_seed(AnyValue)? {
                        Value::Str(role) => self.decide(turn_for_role(&role)),
                        _ => self.unknown(),
                    };
                }
                Some(1) if responses => match map.next_value_seed(AnyValue)? {
                    Value::Str(kind) if kind == "message" => {}
                    Value::Str(_) => return self.decide(Turn::Continuing),
                    _ => return self.unknown(),
                },
                _ => map.next_value_seed(Skip)?,
            }
        }
        self.unknown()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<(), A::Error> {
        self.unknown()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        self.unknown()
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        self.unknown()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        self.unknown()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        self.unknown()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        self.unknown()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        self.unknown()
    }
}

/// Responses `input`: a string (one user message) or an array of items (see [`Items`]).
struct ResponsesInput<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'de> DeserializeSeed<'de> for ResponsesInput<'_, 'de> {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> ResponsesInput<'_, 'de> {
    fn string_input<E: de::Error>(self, text: Cow<'de, str>) -> Result<(), E> {
        if text.is_empty() {
            return Err(self.scan.no_key(NoKey::EmptyText));
        }
        self.scan.entries.borrow_mut().push(Entry {
            role: Cow::Borrowed("user"),
            parts: vec![Part::Text(text)],
        });
        self.scan.user_found.set(true);
        self.scan.turn.set(Turn::First);
        Err(self.scan.finish())
    }

    fn unsupported<E: de::Error>(self) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

impl<'de> Visitor<'de> for ResponsesInput<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string or an array of input items")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
        Items { scan: self.scan }.visit_seq(seq)
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<(), E> {
        self.string_input(Cow::Borrowed(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
        self.string_input(Cow::Owned(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<(), E> {
        self.string_input(Cow::Owned(value))
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<(), A::Error> {
        self.unsupported()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        self.unsupported()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        self.unsupported()
    }
}

/// One chat message or Responses input item.
struct Message<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'s, 'de> Message<'s, 'de> {
    fn unsupported<T, E: de::Error>(self) -> Result<T, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

impl<'de> DeserializeSeed<'de> for Message<'_, 'de> {
    type Value = Entry<'de>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Message<'_, 'de> {
    type Value = Entry<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a message object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let scan = self.scan;
        let mut seen = Seen::new(["role", "type", "content", "tool_calls", "function_call"]);
        let mut role = None;
        let mut item_type = None;
        let mut parts = None;
        let mut tool_call = false;
        while let Some(key) = map.next_key_seed(CowStr)? {
            match seen.first(&key) {
                Some(0) => match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => role = Some(value),
                    _ => return Err(scan.no_key(NoKey::UnsupportedContent)),
                },
                Some(1) => match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => item_type = Some(value),
                    Value::Null => {}
                    Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                },
                Some(2) => parts = Some(map.next_value_seed(Content { scan })?),
                Some(3) => tool_call |= map.next_value_seed(NonEmpty)?,
                Some(4) => tool_call |= !matches!(map.next_value_seed(AnyValue)?, Value::Null),
                _ => map.next_value_seed(Skip)?,
            }
        }
        if item_type.as_deref().is_some_and(|kind| kind != "message") {
            return Err(scan.no_key(NoKey::ToolCallBeforeUser));
        }
        let Some(role) = role else {
            return Err(scan.no_key(NoKey::UnsupportedContent));
        };
        if tool_call || role == "tool" || role == "function" {
            return Err(scan.no_key(NoKey::ToolCallBeforeUser));
        }
        let parts = parts.unwrap_or_default();
        if role == "user"
            && !parts.iter().any(|part| match part {
                Part::Text(text) => !text.is_empty(),
                Part::Media(..) => true,
            })
        {
            return Err(scan.no_key(NoKey::EmptyText));
        }
        Ok(Entry { role, parts })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.unsupported()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.unsupported()
    }
}

/// `tool_calls`: true unless `null` or an empty array.
struct NonEmpty;

impl<'de> DeserializeSeed<'de> for NonEmpty {
    type Value = bool;

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for NonEmpty {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tool calls")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let mut any = false;
        while seq.next_element_seed(Skip)?.is_some() {
            any = true;
        }
        Ok(any)
    }

    fn visit_unit<E: de::Error>(self) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_none<E: de::Error>(self) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<bool, A::Error> {
        Skip.visit_map(map)?;
        Ok(true)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<bool, E> {
        Ok(true)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<bool, E> {
        Ok(true)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<bool, E> {
        Ok(true)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<bool, E> {
        Ok(true)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<bool, E> {
        Ok(true)
    }
}

/// A message's `content`: string, null, or an array of parts.
struct Content<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'s, 'de> Content<'s, 'de> {
    fn unsupported<E: de::Error>(self) -> Result<Vec<Part<'de>>, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

impl<'de> DeserializeSeed<'de> for Content<'_, 'de> {
    type Value = Vec<Part<'de>>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Content<'_, 'de> {
    type Value = Vec<Part<'de>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("message content")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(vec![Part::Text(Cow::Borrowed(value))])
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(vec![Part::Text(Cow::Owned(value.to_owned()))])
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(vec![Part::Text(Cow::Owned(value))])
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut parts = Vec::new();
        while let Some(part) = seq.next_element_seed(ContentPart { scan: self.scan })? {
            parts.push(part);
            // D-SG-11 (SRD SEL-15): bounded scan cost (D-PERF-01).
            if parts.len() > MAX_PARTS_PER_MESSAGE {
                return Err(self.scan.no_key(NoKey::TooManyEntries));
            }
        }
        Ok(parts)
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.unsupported()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.unsupported()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.unsupported()
    }
}

/// Object members a media reference may come from, in order of preference.
const MEDIA_REF_MEMBERS: [&str; 5] = ["url", "file_id", "file_url", "file_data", "data"];
/// Index of `file_id` in [`MEDIA_REF_MEMBERS`].
const FILE_ID_MEMBER: usize = 1;

/// The preferred reference among the first occurrences of [`MEDIA_REF_MEMBERS`].
fn preferred_reference<'de>(
    found: &[Option<Cow<'de, str>>; MEDIA_REF_MEMBERS.len()],
) -> Option<Cow<'de, str>> {
    found
        .iter()
        .flatten()
        .find(|value| !value.is_empty())
        .cloned()
}

/// A media reference: a string, or the preferred string member of an object.
struct MediaRef;

impl<'de> DeserializeSeed<'de> for MediaRef {
    type Value = Option<Cow<'de, str>>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for MediaRef {
    type Value = Option<Cow<'de, str>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a media reference")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Some(Cow::Borrowed(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Some(Cow::Owned(value.to_owned())))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(Some(Cow::Owned(value)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen = Seen::new(MEDIA_REF_MEMBERS);
        let mut found: [Option<Cow<'de, str>>; MEDIA_REF_MEMBERS.len()] = Default::default();
        while let Some(key) = map.next_key_seed(CowStr)? {
            match seen.first(&key) {
                Some(index) => {
                    if let Value::Str(value) = map.next_value_seed(AnyValue)? {
                        found[index] = Some(value);
                    }
                }
                None => map.next_value_seed(Skip)?,
            }
        }
        Ok(preferred_reference(&found))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        Skip.visit_seq(seq)?;
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// One element of a content array.
struct ContentPart<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'de> DeserializeSeed<'de> for ContentPart<'_, 'de> {
    type Value = Part<'de>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

/// Part members read as plain strings, then the members holding a media reference.
const PART_TEXT_MEMBERS: [&str; 3] = ["type", "text", "refusal"];
const PART_MEDIA_MEMBERS: [&str; 4] = ["image_url", "input_audio", "file", "video_url"];

impl<'de> Visitor<'de> for ContentPart<'_, 'de> {
    type Value = Part<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a content part object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let scan = self.scan;
        let mut seen_text = Seen::new(PART_TEXT_MEMBERS);
        let mut seen_media = Seen::new(PART_MEDIA_MEMBERS);
        let mut seen_direct = Seen::new(MEDIA_REF_MEMBERS);
        let mut text: [Option<Cow<'de, str>>; PART_TEXT_MEMBERS.len()] = Default::default();
        let mut media: [Option<Cow<'de, str>>; PART_MEDIA_MEMBERS.len()] = Default::default();
        // Responses parts carry their reference as direct members.
        let mut direct: [Option<Cow<'de, str>>; MEDIA_REF_MEMBERS.len()] = Default::default();
        while let Some(key) = map.next_key_seed(CowStr)? {
            if let Some(index) = seen_text.first(&key) {
                match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => text[index] = Some(value),
                    Value::Null => {}
                    Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                }
            } else if let Some(index) = seen_media.first(&key) {
                media[index] = map.next_value_seed(MediaRef)?;
            } else if let Some(index) = seen_direct.first(&key) {
                if let Value::Str(value) = map.next_value_seed(AnyValue)? {
                    direct[index] = Some(value);
                }
            } else {
                map.next_value_seed(Skip)?;
            }
        }
        let [part_type, text, refusal] = text;
        let [image_url, input_audio, file, video_url] = media;
        let media = |kind: &'static str, reference: Option<Cow<'de, str>>| match reference {
            Some(reference) if !reference.is_empty() => Ok(Part::Media(kind, reference)),
            _ => Err(scan.no_key(NoKey::UnsupportedContent)),
        };
        match part_type.as_deref() {
            Some("text" | "input_text" | "output_text") => text
                .map(Part::Text)
                .ok_or_else(|| scan.no_key(NoKey::UnsupportedContent)),
            Some("refusal") => refusal
                .map(Part::Text)
                .ok_or_else(|| scan.no_key(NoKey::UnsupportedContent)),
            Some("image_url" | "input_image") => media(
                "image",
                image_url.or_else(|| direct[FILE_ID_MEMBER].clone()),
            ),
            Some("input_audio") => media("audio", input_audio),
            Some("file" | "input_file") => {
                media("file", file.or_else(|| preferred_reference(&direct)))
            }
            Some("video_url") => media("video", video_url),
            _ => Err(scan.no_key(NoKey::UnsupportedContent)),
        }
    }
}

/// Completions `prompt`: a string, or an array of exactly one string.
struct Prompt<'s, 'de> {
    scan: &'s ScanState<'de>,
}

impl<'de> DeserializeSeed<'de> for Prompt<'_, 'de> {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        match deserializer.deserialize_any(PromptShape)? {
            PromptValue::One(Value::Str(text)) if !text.is_empty() => {
                *self.scan.prompt.borrow_mut() = Some(text);
                self.scan.user_found.set(true);
                Ok(())
            }
            PromptValue::One(Value::Str(_)) => Err(self.scan.no_key(NoKey::EmptyText)),
            _ => Err(self.scan.no_key(NoKey::UnsupportedContent)),
        }
    }
}

enum PromptValue<'de> {
    One(Value<'de>),
    Unsupported,
}

struct PromptShape;

impl<'de> Visitor<'de> for PromptShape {
    type Value = PromptValue<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a prompt")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(PromptValue::One(Value::Str(Cow::Borrowed(value))))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(PromptValue::One(Value::Str(Cow::Owned(value.to_owned()))))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(PromptValue::One(Value::Str(Cow::Owned(value))))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let Some(first) = seq.next_element_seed(AnyValue)? else {
            return Ok(PromptValue::Unsupported);
        };
        if seq.next_element_seed(Skip)?.is_some() {
            // Consume the rest so the parser stays consistent; the caller then aborts.
            while seq.next_element_seed(Skip)?.is_some() {}
            return Ok(PromptValue::Unsupported);
        }
        Ok(PromptValue::One(first))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        Skip.visit_map(map)?;
        Ok(PromptValue::Unsupported)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(PromptValue::Unsupported)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(PromptValue::Unsupported)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(PromptValue::Unsupported)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(PromptValue::Unsupported)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(PromptValue::Unsupported)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use xxhash_rust::xxh3::xxh3_64;

    use super::*;

    const ACCOUNT: &str = "acct-1";
    const MODEL: &str = "llama-3";

    fn chat(body: &str) -> Result<ConversationKey, NoKey> {
        ck1(Endpoint::ChatCompletions, body.as_bytes(), ACCOUNT, MODEL)
    }

    fn responses(body: &str) -> Result<ConversationKey, NoKey> {
        ck1(Endpoint::Responses, body.as_bytes(), ACCOUNT, MODEL)
    }

    fn completions(body: &str) -> Result<ConversationKey, NoKey> {
        ck1(Endpoint::Completions, body.as_bytes(), ACCOUNT, MODEL)
    }

    fn expected(layout: &[u8]) -> ConversationKey {
        ConversationKey::ck1(xxh3_64(layout))
    }

    // D-SG-31 (SRD SVC-04): XXH3-64 with seed 0 is the reference XXH3 (xxHash test vector).
    #[test]
    fn xxh3_matches_reference_vector() {
        assert_eq!(xxh3_64(b""), 0x2D06_8005_38D3_94C2);
    }

    // D-SG-31 (SRD SEL-06): the byte layout in the module docs, built by hand.
    #[test]
    fn chat_layout_matches_spec() {
        let key = chat(
            r#"{"model":"x","messages":[{"role":"system","content":"Be brief."},
                {"role":"user","content":"Hello"}],"stream":true}"#,
        );
        assert_eq!(
            key,
            Ok(expected(
                b"acct-1\0llama-3\0system\0Be brief.\0user\0Hello\0"
            ))
        );
    }

    #[test]
    fn media_layout_matches_spec() {
        let key = chat(
            r#"{"messages":[{"role":"user","content":[
                {"type":"text","text":"What is this?"},
                {"type":"image_url","image_url":{"detail":"high","url":"https://x/cat.png"}}]}]}"#,
        );
        assert_eq!(
            key,
            Ok(expected(
                b"acct-1\0llama-3\0user\0What is this?\0\x01image\0https://x/cat.png\0"
            ))
        );
    }

    #[test]
    fn completions_layout_hashes_first_4_kib_of_prompt() {
        let long = "a".repeat(5000);
        let key = completions(&format!(r#"{{"max_tokens":5,"prompt":"{long}"}}"#));
        let mut layout = b"acct-1\0llama-3\0prompt\0".to_vec();
        layout.extend_from_slice(&long.as_bytes()[..COMPLETIONS_PROMPT_BYTES]);
        layout.push(0);
        assert_eq!(key, Ok(expected(&layout)));
        // Bytes after the first 4 KiB do not matter; a one-element array is the same prompt.
        let other = format!("{}{}", "a".repeat(4096), "b".repeat(10));
        assert_eq!(completions(&format!(r#"{{"prompt":["{other}"]}}"#)), key);
        assert_eq!(
            completions(r#"{"prompt":[1,2,3]}"#),
            Err(NoKey::UnsupportedContent)
        );
        assert_eq!(
            completions(r#"{"prompt":["a","b"]}"#),
            Err(NoKey::UnsupportedContent)
        );
        assert_eq!(completions(r#"{"prompt":""}"#), Err(NoKey::EmptyText));
        assert_eq!(completions(r#"{"model":"m"}"#), Err(NoKey::NoUserMessage));
    }

    // D-SG-11 (SRD SEL-15): every later turn repeats the first turn, so the key is stable.
    #[test]
    fn later_turns_and_excluded_fields_keep_the_key() {
        let first = chat(
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"}]}"#,
        )
        .unwrap();
        let later = chat(
            r#"{"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
                "temperature":0.2,"stream":false,"model":"other",
                "messages":[{"role":"system","content":"S","name":"sys"},
                {"content":[{"type":"text","text":"Q1","cache_control":{"type":"ephemeral"}}],"role":"user"},
                {"role":"assistant","content":"A1"},{"role":"user","content":"Q2"}]}"#,
        )
        .unwrap();
        assert_eq!(first, later);
        // Escaped and unescaped spellings of the same string hash alike.
        let escaped = chat(
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"}]}"#,
        )
        .unwrap();
        assert_eq!(first, escaped);
        // The salt and the model separate keys.
        let body = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let a = ck1(Endpoint::ChatCompletions, body, "a", MODEL).unwrap();
        let b = ck1(Endpoint::ChatCompletions, body, "b", MODEL).unwrap();
        let c = ck1(Endpoint::ChatCompletions, body, "a", "other").unwrap();
        assert_ne!(a, b);
        assert_ne!(a, c);
    }

    // D-SG-11 (SRD SEL-15): instructions before input encode as a system entry, so the
    // equivalent chat and Responses first turns share a key; instructions after input are not
    // read, because the scan stops at the first user item.
    #[test]
    fn responses_reads_instructions_only_before_input() {
        let chat_key = chat(
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"}]}"#,
        );
        assert_eq!(
            responses(r#"{"instructions":"Be brief.","input":"Hello","store":false}"#),
            chat_key
        );
        assert_eq!(
            responses(
                r#"{"instructions":"Be brief.","input":[{"type":"message","role":"user",
                    "content":[{"type":"input_text","text":"Hello"}]},
                    {"type":"function_call","name":"f","arguments":"{}","call_id":"c"}]}"#
            ),
            chat_key
        );
        let user_only = responses(r#"{"input":"Hello"}"#);
        assert_ne!(user_only, chat_key);
        assert_eq!(
            responses(r#"{"input":"Hello","instructions":"Be brief."}"#),
            user_only
        );
        // Instructions after an input longer than the window: the same key on every turn.
        let history = vec![r#"{"role":"assistant","content":"answer"}"#; 30_000].join(",");
        let long = format!(
            r#"{{"input":[{{"role":"user","content":"Hello"}},{history}],"instructions":"Be brief."}}"#
        );
        assert!(long.len() > PARSE_WINDOW_BYTES);
        assert_eq!(responses(&long), user_only);
    }

    // D-SG-11 (SRD SEL-15): previous_response_id and conversation get no special treatment.
    #[test]
    fn responses_stateful_members_are_ignored() {
        let plain = responses(r#"{"input":"And then?"}"#);
        assert!(plain.is_ok());
        for body in [
            r#"{"previous_response_id":"resp_1","input":"And then?"}"#,
            r#"{"input":"And then?","previous_response_id":"resp_1"}"#,
            r#"{"conversation":{"id":"conv_1"},"input":[{"role":"user","content":"And then?"}]}"#,
        ] {
            assert_eq!(responses(body), plain, "{body}");
        }
    }

    // D-SG-11 (SRD SEL-15): after the first user item, the rest of a Responses body cannot
    // change the key.
    #[test]
    fn responses_key_stands_when_body_turns_invalid_after_first_user_item() {
        let valid = responses(r#"{"input":[{"role":"user","content":"Hello"}],"store":true}"#);
        let broken = responses(r#"{"input":[{"role":"user","content":"Hello"},{"role":"#);
        assert!(valid.is_ok());
        assert_eq!(broken, valid);
    }

    #[test]
    fn no_key_cases() {
        let cases = [
            (
                r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"1"}]},
                    {"role":"user","content":"x"}]}"#,
                NoKey::ToolCallBeforeUser,
            ),
            (
                r#"{"messages":[{"role":"tool","content":"r","tool_call_id":"1"},{"role":"user","content":"x"}]}"#,
                NoKey::ToolCallBeforeUser,
            ),
            (
                r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":""}]}"#,
                NoKey::EmptyText,
            ),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"text","text":""}]}]}"#,
                NoKey::EmptyText,
            ),
            (
                r#"{"messages":[{"role":"system","content":"S"}]}"#,
                NoKey::NoUserMessage,
            ),
            (r#"{"model":"m"}"#, NoKey::NoUserMessage),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"mystery","x":1}]}]}"#,
                NoKey::UnsupportedContent,
            ),
            (
                r#"{"messages":[{"role":"user","content":{"text":"x"}}]}"#,
                NoKey::UnsupportedContent,
            ),
            (
                r#"{"messages":[{"content":"x"}]}"#,
                NoKey::UnsupportedContent,
            ),
            (r#"{"messages":"hello"}"#, NoKey::UnsupportedContent),
            (r#"[{"role":"user"}]"#, NoKey::NotAnObject),
            ("", NoKey::NotAnObject),
            (
                r#"{"messages":[{"role":"user","content":"x"#,
                NoKey::InvalidJson,
            ),
            (r#"{"messages":[{"role":user}]}"#, NoKey::InvalidJson),
        ];
        for (body, reason) in cases {
            assert_eq!(chat(body), Err(reason), "{body}");
        }
        assert_eq!(
            responses(
                r#"{"input":[{"type":"function_call_output","call_id":"c","output":"o"},{"role":"user","content":"x"}]}"#
            ),
            Err(NoKey::ToolCallBeforeUser)
        );
        assert_eq!(responses(r#"{"input":""}"#), Err(NoKey::EmptyText));
        assert_eq!(
            responses(r#"{"instructions":"S"}"#),
            Err(NoKey::NoUserMessage)
        );
        assert_eq!(
            responses(r#"{"instructions":["S"],"input":"x"}"#),
            Err(NoKey::UnsupportedContent)
        );
    }

    // D-SG-31 (SRD SVC-04): only the first occurrence of a member counts, whatever its value.
    #[test]
    fn first_occurrence_of_a_member_wins() {
        let plain =
            chat(r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"x"}]}"#);
        // tool_calls: the first occurrence (empty) says no tool call.
        assert_eq!(
            chat(
                r#"{"messages":[{"role":"system","tool_calls":[],"tool_calls":[1],"content":"S"},
                    {"role":"user","content":"x"}]}"#
            ),
            plain
        );
        // role and content: later duplicates are skipped.
        assert_eq!(
            chat(
                r#"{"messages":[{"role":"system","role":"user","content":"S","content":"T"},
                    {"role":"user","content":"x"}]}"#
            ),
            plain
        );
        // A null first occurrence still wins: the part has no type.
        assert_eq!(
            chat(
                r#"{"messages":[{"role":"user","content":[{"type":null,"type":"text","text":"x"}]}]}"#
            ),
            Err(NoKey::UnsupportedContent)
        );
        // A null first instructions means no instructions.
        assert_eq!(
            responses(r#"{"instructions":null,"instructions":"S","input":"x"}"#),
            responses(r#"{"input":"x"}"#)
        );
        // The first messages array decides; a later one is never reached.
        assert_eq!(
            chat(
                r#"{"messages":[{"role":"system","content":"S"}],"messages":[{"role":"user","content":"x"}]}"#
            ),
            Err(NoKey::NoUserMessage)
        );
    }

    // D-SG-31 (SRD SVC-04): everything before the stop point is fully validated JSON.
    #[test]
    fn skipped_values_before_the_stop_are_validated() {
        let user = r#""messages":[{"role":"user","content":"x"}]"#;
        let keyed = chat(&format!("{{{user}}}"));
        assert!(keyed.is_ok());
        let mut invalid_utf8 = br#"{"tools":""#.to_vec();
        invalid_utf8.push(0xff);
        invalid_utf8.extend_from_slice(format!(r#"",{user}}}"#).as_bytes());
        assert_eq!(
            ck1(Endpoint::ChatCompletions, &invalid_utf8, ACCOUNT, MODEL),
            Err(NoKey::InvalidJson)
        );
        assert_eq!(
            chat(&format!(r#"{{"tools":"\ud800",{user}}}"#)),
            Err(NoKey::InvalidJson)
        );
        assert_eq!(
            chat(&format!(r#"{{"tools":01,{user}}}"#)),
            Err(NoKey::InvalidJson)
        );
        // After the stop point nothing is read: invalid bytes there do not matter.
        let mut after = format!(r#"{{{user},"tools":""#).into_bytes();
        after.push(0xff);
        assert_eq!(
            ck1(Endpoint::ChatCompletions, &after, ACCOUNT, MODEL),
            keyed
        );
        // JSON whitespace is space, tab, LF and CR only.
        assert_eq!(chat(&format!(" \t\r\n{{{user}}}")), keyed);
        assert_eq!(chat(&format!("\x0c{{{user}}}")), Err(NoKey::NotAnObject));
    }

    // D-SG-11 (SRD SEL-15): at most 256 entries before the first user message and 256 parts in a
    // message (D-PERF-01 cost bound).
    #[test]
    fn entry_and_part_caps() {
        let with_systems = |count: usize| {
            let systems = vec![r#"{"role":"system","content":"s"}"#; count].join(",");
            format!(r#"{{"messages":[{systems},{{"role":"user","content":"x"}}]}}"#)
        };
        assert!(chat(&with_systems(MAX_ENTRIES_BEFORE_USER)).is_ok());
        assert_eq!(
            chat(&with_systems(MAX_ENTRIES_BEFORE_USER + 1)),
            Err(NoKey::TooManyEntries)
        );
        let with_parts = |count: usize| {
            let parts = vec![r#"{"type":"text","text":"p"}"#; count].join(",");
            format!(r#"{{"messages":[{{"role":"user","content":[{parts}]}}]}}"#)
        };
        assert!(chat(&with_parts(MAX_PARTS_PER_MESSAGE)).is_ok());
        assert_eq!(
            chat(&with_parts(MAX_PARTS_PER_MESSAGE + 1)),
            Err(NoKey::TooManyEntries)
        );
        // Responses input items count the same way; instructions are not an entry.
        let items =
            vec![r#"{"role":"developer","content":"d"}"#; MAX_ENTRIES_BEFORE_USER].join(",");
        assert!(
            responses(&format!(
                r#"{{"instructions":"i","input":[{items},{{"role":"user","content":"x"}}]}}"#
            ))
            .is_ok()
        );
    }

    // D-SG-31 (SRD SVC-04): a number that overflows a 64-bit float is invalid before the stop.
    #[test]
    fn overflowing_number_before_the_stop_is_invalid() {
        let user = r#""messages":[{"role":"user","content":"x"}]"#;
        assert_eq!(
            chat(&format!(r#"{{"top_p":1e400,{user}}}"#)),
            Err(NoKey::InvalidJson)
        );
        assert!(chat(&format!(r#"{{"top_p":1e300,{user}}}"#)).is_ok());
        assert!(chat(&format!(r#"{{{user},"top_p":1e400}}"#)).is_ok());
    }

    // D-SG-31 (SRD SVC-04): nesting is limited to 127 arrays or objects, top-level included.
    #[test]
    fn nesting_limit_is_127_levels() {
        let nested = |levels: usize| {
            format!(
                r#"{{"tools":{}{},"messages":[{{"role":"user","content":"x"}}]}}"#,
                "[".repeat(levels),
                "]".repeat(levels)
            )
        };
        // The top-level object is level 1, so 126 nested arrays reach the limit exactly.
        assert!(chat(&nested(126)).is_ok());
        assert_eq!(chat(&nested(127)), Err(NoKey::InvalidJson));
        assert_eq!(chat(&nested(100_000)), Err(NoKey::InvalidJson));
    }

    // D-SG-12 (SRD SEL-15): the turn flag from the element after the first user message.
    #[test]
    fn turn_flag_tells_first_from_continuing_turns() {
        let turn = |endpoint, body: &str| scan(endpoint, body.as_bytes(), ACCOUNT, MODEL).turn;
        let chat_turn = |body: &str| turn(Endpoint::ChatCompletions, body);
        assert_eq!(
            chat_turn(
                r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"x"}]}"#
            ),
            Turn::First
        );
        // The next element's role decides, and nothing after it is read.
        assert_eq!(
            chat_turn(
                r#"{"messages":[{"role":"user","content":"x"}, {"content":"y","role":"assistant","#
            ),
            Turn::Continuing
        );
        assert_eq!(
            chat_turn(r#"{"messages":[{"role":"user","content":"x"},{"role":"tool","#),
            Turn::Continuing
        );
        // Several user messages (a RAG prompt) or a system message next: still a first turn.
        assert_eq!(
            chat_turn(
                r#"{"messages":[{"role":"user","content":"docs"},{"role":"user","content":"q"}]}"#
            ),
            Turn::First
        );
        assert_eq!(
            chat_turn(r#"{"messages":[{"role":"user","content":"x"},{"role":"system","#),
            Turn::First
        );
        // Anything else is unknown, and the key stands.
        for tail in [
            ",]}",
            ",}",
            ",",
            ",1]",
            r#",{"role":7}]"#,
            r#",{"content":"y"}]"#,
            r#",{"role":"x"#,
        ] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}{tail}"#);
            let result = scan(Endpoint::ChatCompletions, body.as_bytes(), ACCOUNT, MODEL);
            assert_eq!(result.turn, Turn::Unknown, "{tail}");
            assert!(result.key.is_ok(), "{tail}");
        }
        // A few-shot prompt (assistant before the first user message) is a first turn.
        assert_eq!(
            chat_turn(
                r#"{"messages":[{"role":"assistant","content":"a"},{"role":"user","content":"x"} ]}"#
            ),
            Turn::First
        );
        assert_eq!(
            chat_turn(r#"{"messages":[{"role":"user","content":"x"} garbage"#),
            Turn::Unknown
        );
        assert_eq!(chat_turn(r#"{"messages":[]}"#), Turn::Unknown);
        let responses_turn = |body: &str| turn(Endpoint::Responses, body);
        assert_eq!(responses_turn(r#"{"input":"x"}"#), Turn::First);
        assert_eq!(
            responses_turn(r#"{"input":[{"role":"user","content":"x"}]}"#),
            Turn::First
        );
        assert_eq!(
            responses_turn(r#"{"input":[{"role":"user","content":"x"},{"type":"function_call"}]}"#),
            Turn::Continuing
        );
        assert_eq!(
            responses_turn(
                r#"{"input":[{"role":"user","content":"x"},{"type":"message","role":"assistant"}]}"#
            ),
            Turn::Continuing
        );
        assert_eq!(
            responses_turn(
                r#"{"input":[{"role":"user","content":"x"},{"type":"message","role":"user"}]}"#
            ),
            Turn::First
        );
        assert_eq!(
            turn(Endpoint::Completions, r#"{"prompt":"x"}"#),
            Turn::Unknown
        );
        // The turn never changes the key.
        let first = scan(
            Endpoint::ChatCompletions,
            br#"{"messages":[{"role":"user","content":"x"}]}"#,
            ACCOUNT,
            MODEL,
        );
        let later = scan(
            Endpoint::ChatCompletions,
            br#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}"#,
            ACCOUNT,
            MODEL,
        );
        assert_eq!(first.key, later.key);
        assert_eq!((first.turn, later.turn), (Turn::First, Turn::Continuing));
    }

    // D-SG-11, D-PERF-01 (SRD SEL-15, PER-01): the scan stops after the first user message; the
    // 1 MB tail is invalid JSON and is never read.
    #[test]
    fn scan_stops_after_first_user_message_in_1mb_body() {
        let head =
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"},"#;
        let mut body = head.as_bytes().to_vec();
        body.resize(1024 * 1024, b'!');
        let result = scan(Endpoint::ChatCompletions, &body, ACCOUNT, MODEL);
        assert_eq!(
            result.key,
            chat(
                r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"}]}"#
            )
        );
        // The byte after the comma is not JSON, so the turn is unknown.
        assert_eq!(result.turn, Turn::Unknown);
        // The same for Responses, which used to scan to the end of the window.
        let head = r#"{"input":[{"role":"user","content":"Q1"},"#;
        let mut body = head.as_bytes().to_vec();
        body.resize(1024 * 1024, b'!');
        assert_eq!(
            ck1(Endpoint::Responses, &body, ACCOUNT, MODEL),
            responses(r#"{"input":"Q1"}"#)
        );
    }

    // D-SG-11 (SRD SEL-15): the parse window is 256 KiB, cut on bytes.
    #[test]
    fn first_user_message_beyond_window_has_no_key() {
        let tools = format!(r#"{{"tools":"{}","#, "t".repeat(PARSE_WINDOW_BYTES));
        let body = format!(r#"{tools}"messages":[{{"role":"user","content":"Q"}}]}}"#);
        assert_eq!(chat(&body), Err(NoKey::WindowExceeded));
        // Just inside the window, the same messages give a key.
        let pad = PARSE_WINDOW_BYTES - 200;
        let body = format!(
            r#"{{"tools":"{}","messages":[{{"role":"user","content":"Q"}}]}}"#,
            "t".repeat(pad)
        );
        assert_eq!(
            chat(&body),
            chat(r#"{"messages":[{"role":"user","content":"Q"}]}"#)
        );
    }

    // D-SG-31 (SRD SVC-04): header encoding ck1:<16 hex>.
    #[test]
    fn header_encoding_round_trips() {
        let key = ConversationKey::ck1(0x00a3_f0c2_d14e_9b77);
        assert_eq!(key.to_string(), "ck1:00a3f0c2d14e9b77");
        assert_eq!(key.to_header_value(), "ck1:00a3f0c2d14e9b77");
        assert_eq!("ck1:00a3f0c2d14e9b77".parse(), Ok(key));
        assert_eq!("ck1:00A3F0C2D14E9B77".parse(), Ok(key));
        assert_eq!(key.version(), KeyVersion::Ck1);
        assert_eq!(key.value(), 0x00a3_f0c2_d14e_9b77);
        assert_eq!(
            "ck2:00a3f0c2d14e9b77".parse::<ConversationKey>(),
            Err(ParseKeyError::UnsupportedVersion("ck2".to_owned()))
        );
        for bad in [
            "",
            "ck1",
            "ck1:",
            "ck1:a3f0c2d14e9b77",
            "ck1:00a3f0c2d14e9b77ff",
            "ck1:00a3f0c2d14e9b7g",
            "ck1:+0a3f0c2d14e9b77",
        ] {
            assert_eq!(
                bad.parse::<ConversationKey>(),
                Err(ParseKeyError::Malformed),
                "{bad}"
            );
        }
        let mut headers = http::HeaderMap::new();
        assert_eq!(from_headers(&headers), None);
        headers.insert(
            crate::headers::HEADER_STARGATE_CONVERSATION_KEY,
            key.to_header_value(),
        );
        assert_eq!(from_headers(&headers), Some(Ok(key)));
    }

    #[test]
    fn endpoints_from_paths() {
        assert_eq!(
            Endpoint::from_path("/v1/chat/completions?x=1"),
            Some(Endpoint::ChatCompletions)
        );
        assert_eq!(
            Endpoint::from_path("/v1/responses"),
            Some(Endpoint::Responses)
        );
        assert_eq!(
            Endpoint::from_path("/v1/completions"),
            Some(Endpoint::Completions)
        );
        assert_eq!(Endpoint::from_path("/v1/embeddings"), None);
    }

    /// Micro-benchmark (D-PERF-01 target: under 50 us for typical requests). Run with
    /// `cargo test --release -p dynamo-pool-link --lib bench_ck1 -- --ignored --nocapture`.
    #[test]
    #[ignore = "micro-benchmark; run explicitly in release mode"]
    fn bench_ck1() {
        let tool = r#"{"type":"function","function":{"name":"lookup","description":"Look up a record by id and return its fields","parameters":{"type":"object","properties":{"id":{"type":"string"}}}}}"#;
        let tools = vec![tool; 200].join(",");
        let history = vec![r#"{"role":"assistant","content":"Some earlier answer text that is moderately long."},{"role":"user","content":"Another follow-up question."}"#; 4000].join(",");
        let chat_messages_first = format!(
            r#"{{"model":"m","messages":[{{"role":"system","content":"You are a helpful assistant."}},{{"role":"user","content":"Summarize the report."}},{history}],"tools":[{tools}],"stream":true}}"#
        );
        let chat_tools_first = format!(
            r#"{{"model":"m","tools":[{tools}],"messages":[{{"role":"system","content":"You are a helpful assistant."}},{{"role":"user","content":"Summarize the report."}},{history}],"stream":true}}"#
        );
        // A stateless agent loop: the growing input of function calls and outputs, token-dense
        // numbers, then instructions and tools, in openai-python's member order.
        let call = r#"{"type":"function_call","call_id":"call_0001","name":"lookup","arguments":"{\"ids\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"},{"type":"function_call_output","call_id":"call_0001","output":"[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0,1.125,1.25,1.375,1.5,1.625,1.75,1.875,2.0]"}"#;
        let calls = vec![call; 3500].join(",");
        let responses_token_dense = format!(
            r#"{{"input":[{{"role":"user","content":[{{"type":"input_text","text":"Reconcile the ledger."}}]}},{calls}],"instructions":"You are a careful accountant.","model":"m","stream":true,"tools":[{tools}]}}"#
        );
        for (name, endpoint, body) in [
            (
                "chat, messages first",
                Endpoint::ChatCompletions,
                &chat_messages_first,
            ),
            (
                "chat, tools first",
                Endpoint::ChatCompletions,
                &chat_tools_first,
            ),
            (
                "responses, token-dense",
                Endpoint::Responses,
                &responses_token_dense,
            ),
        ] {
            let iterations = 2000;
            let start = Instant::now();
            for _ in 0..iterations {
                std::hint::black_box(scan(
                    endpoint,
                    std::hint::black_box(body.as_bytes()),
                    ACCOUNT,
                    MODEL,
                ))
                .key
                .unwrap();
            }
            let per_call = start.elapsed() / iterations;
            println!(
                "ck1 {name}: body {} bytes, {per_call:?} per call",
                body.len()
            );
        }
    }

    /// Worst cases inside the window (D-PERF-01), with the entry and part caps. Run with
    /// `cargo test --release -p dynamo-pool-link --lib bench_ck1_worst_cases -- --ignored --nocapture`.
    #[test]
    #[ignore = "micro-benchmark; run explicitly in release mode"]
    fn bench_ck1_worst_cases() {
        let fill = |unit: &str, budget: usize| unit.repeat(budget / unit.len());
        let user = r#"{"role":"user","content":"Summarize."}"#;
        // 1. Token-dense tools filling the window before the messages.
        let numbers = fill("0.125,", 255 * 1024);
        let tools_first = format!(r#"{{"tools":[{}0],"messages":[{user}]}}"#, numbers);
        // 2. The maximum 256 system messages, each long, filling the window.
        let long_text = "x".repeat(250 * 1024 / 256 - 40);
        let systems =
            vec![format!(r#"{{"role":"system","content":"{long_text}"}}"#); 256].join(",");
        let many_entries = format!(r#"{{"messages":[{systems},{user}]}}"#);
        // 3. As many 256-part messages as fit in the window.
        let part = r#"{"type":"text","text":"p"}"#;
        let message = format!(
            r#"{{"role":"system","content":[{}]}}"#,
            vec![part; 256].join(",")
        );
        let count = 250 * 1024 / message.len();
        let many_parts = format!(
            r#"{{"messages":[{},{user}]}}"#,
            vec![message.as_str(); count].join(",")
        );
        // 4. One escaped string filling the window (serde_json's scratch buffer grows).
        let escaped = format!(
            r#"{{"tools":"{}","messages":[{user}]}}"#,
            fill("\\n", 255 * 1024)
        );
        for (name, body) in [
            ("255 KiB numeric tools first", &tools_first),
            ("256 long system messages", &many_entries),
            ("256-part messages filling the window", &many_parts),
            ("255 KiB escaped string first", &escaped),
        ] {
            assert!(body.len() <= PARSE_WINDOW_BYTES, "{name}: {}", body.len());
            let result = scan(Endpoint::ChatCompletions, body.as_bytes(), ACCOUNT, MODEL);
            assert!(result.key.is_ok(), "{name}: {:?}", result.key);
            let iterations = 200;
            let start = Instant::now();
            for _ in 0..iterations {
                std::hint::black_box(scan(
                    Endpoint::ChatCompletions,
                    std::hint::black_box(body.as_bytes()),
                    ACCOUNT,
                    MODEL,
                ));
            }
            let per_call = start.elapsed() / iterations;
            println!(
                "ck1 worst case, {name}: body {} bytes, {per_call:?} per call",
                body.len()
            );
        }
    }
}
