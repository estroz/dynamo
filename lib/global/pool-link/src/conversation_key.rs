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
//! - SDD 4.3, D-PERF-01: the on-demand scan that stops after the first user message.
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
//! ## Parse window
//!
//! Only the first `PARSE_WINDOW_BYTES` = 262144 (256 KiB) bytes of the body are read. The window
//! is cut on bytes, before any decoding, so every implementation sees exactly the same input.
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
//! - **Responses**: if the top-level `instructions` is a non-empty string, first an entry with
//!   role `system` and one text part, the instructions. Then, if `input` is a string, one entry
//!   with role `user` and that string as its one text part. If `input` is an array, one entry per
//!   element, in order, up to and including the first element whose `role` is `user`; elements
//!   must be messages (no `type`, or `type` `message`).
//! - **Completions**: one entry with role `prompt` and one text part: the first 4096 bytes
//!   (`COMPLETIONS_PROMPT_BYTES`) of the UTF-8 prompt, cut on bytes. `prompt` must be a string or
//!   an array of exactly one string.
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
//! non-empty. The media bytes (for example a `data:` URL) are hashed as given, never fetched.
//! Every other member of a message or a part (`name`, `detail`, `format`, `cache_control`, ...) is
//! ignored.
//!
//! Top-level members other than the ones named above are ignored, wherever they appear: `tools`,
//! `tool_choice`, sampling parameters, `stream`, `model`, `metadata`, ... Tools are excluded
//! because they change across turns without changing the conversation, and a tools change
//! invalidates every pool's prefix anyway (D-SG-11). When a member the spec reads appears more
//! than once, the first occurrence is used.
//!
//! ## No key
//!
//! The request has no key ([`NoKey`]) when:
//!
//! - the endpoint is not one of the three above;
//! - the window does not start (after JSON whitespace) with `{` ([`NoKey::NotAnObject`]);
//! - Responses: `previous_response_id` or `conversation` is present and not `null` in the
//!   scanned range ([`NoKey::StatefulRequest`]);
//! - an entry before the first user message is a tool call: a chat message with a non-empty
//!   `tool_calls` array or a non-null `function_call`, a message with role `tool` or `function`,
//!   or a Responses item whose `type` is not `message` ([`NoKey::ToolCallBeforeUser`]);
//! - the first user message has no media part and no non-empty text part, or the Responses string
//!   input or completions prompt is empty ([`NoKey::EmptyText`]);
//! - there is no user message (or no prompt) ([`NoKey::NoUserMessage`]);
//! - a `role`, `content`, part or `prompt` has a shape or part `type` not listed above
//!   ([`NoKey::UnsupportedContent`]). New shapes need a new spec version, never a silent change;
//! - the JSON is invalid before the scan stops ([`NoKey::InvalidJson`]), or the window ends before
//!   it stops ([`NoKey::WindowExceeded`]).
//!
//! These requests use the session key if present, else plain load-based selection (D-SG-11).
//!
//! ## Where the scan stops
//!
//! - Chat completions: right after the first user message. Bytes after it are not read, so
//!   invalid JSON there does not change the key.
//! - Completions: right after `prompt`.
//! - Responses: after the first user item the scan skips the rest of `input` and continues over the
//!   remaining top-level members, to find `instructions`, `previous_response_id` and
//!   `conversation` wherever the client put them, until the top-level object ends, the window
//!   ends, or the JSON turns invalid; any of these ends the scan with the key standing.
//!
//! ## Header encoding
//!
//! `x-stargate-conversation-key: ck1:<16 lowercase hex digits, zero-padded>`, for example
//! `ck1:00a3f0c2d14e9b77` ([`ConversationKey`]). The prefix names the version, so a reader always
//! knows which spec produced the value. A new version (`ck2`) is enabled per model only after every
//! Stargate replica supports it (D-SG-31).
//!
//! # Implementation
//!
//! The scan uses `serde_json`'s `Deserializer` over the window with hand-written
//! `DeserializeSeed` visitors: members and array elements that the spec does not read are
//! skipped with `IgnoredAny`, which validates them but allocates nothing; strings the key needs
//! are borrowed from the body when they contain no escapes. The scan stops by returning a
//! sentinel error once the decision is made, so the rest of the body is never read.
//!
//! Why `serde_json` and not a hand-written scanner or `sonic-rs`: `serde_json` is already in both
//! workspaces, its string decoding and UTF-8 validation are the reference behaviour every other
//! implementation must match, and the cost that matters is bounded by stopping early, not by raw
//! skipping speed. A full parse into a tree is avoided because a 1 MB body (long tool lists,
//! long histories) would take about a millisecond (research D6, section 2). The unit test
//! `scan_stops_after_first_user_message_in_1mb_body` shows the early stop: the body after the
//! first user message is invalid JSON and the key is still computed.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use xxhash_rust::xxh3::Xxh3;

/// The parse window in bytes: 256 KiB (D-SG-11, Proposed).
pub const PARSE_WINDOW_BYTES: usize = 256 * 1024;
/// How much of a completions prompt is hashed, in bytes: 4 KiB.
pub const COMPLETIONS_PROMPT_BYTES: usize = 4 * 1024;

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
    /// The JSON is invalid before the scan stopped.
    InvalidJson,
    /// The parse window ended before the scan stopped.
    WindowExceeded,
    /// No user message (chat, Responses) or no prompt (completions).
    NoUserMessage,
    /// The first user message (or prompt) has no text and no media.
    EmptyText,
    /// A tool call or other non-message item before the first user message.
    ToolCallBeforeUser,
    /// Responses `previous_response_id` or `conversation`.
    StatefulRequest,
    /// A role, content, part or prompt shape that `ck1` does not cover.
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
            Self::StatefulRequest => "stateful_request",
            Self::UnsupportedContent => "unsupported_content",
        }
    }
}

impl fmt::Display for NoKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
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

// D-SG-11, D-SG-31 (SRD SEL-06, SEL-15, SVC-04): the ck1 reference implementation.
/// Compute the `ck1` conversation key of a request, as specified in the module docs.
///
/// Pure and deterministic: the result depends only on the arguments. Reads at most
/// [`PARSE_WINDOW_BYTES`] of `body` and stops as early as the spec allows.
pub fn ck1(
    endpoint: Endpoint,
    body: &[u8],
    caller_account: &str,
    model: &str,
) -> Result<ConversationKey, NoKey> {
    let window = &body[..body.len().min(PARSE_WINDOW_BYTES)];
    if window.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(NoKey::NotAnObject);
    }
    let scan = Scan::new(endpoint);
    let mut deserializer = serde_json::Deserializer::from_slice(window);
    let result = TopLevel { scan: &scan }.deserialize(&mut deserializer);
    if let Some(reason) = scan.outcome.get() {
        return Err(reason);
    }
    if let Err(error) = result {
        let key_stands =
            scan.stopped.get() || (endpoint == Endpoint::Responses && scan.user_found.get());
        if !key_stands {
            return Err(if error.is_eof() && body.len() > window.len() {
                NoKey::WindowExceeded
            } else {
                NoKey::InvalidJson
            });
        }
    }
    if !scan.user_found.get() {
        return Err(NoKey::NoUserMessage);
    }
    Ok(ConversationKey::ck1(scan.digest(caller_account, model)))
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
struct Scan<'de> {
    endpoint: Endpoint,
    outcome: Cell<Option<NoKey>>,
    stopped: Cell<bool>,
    user_found: Cell<bool>,
    instructions: RefCell<Option<Cow<'de, str>>>,
    entries: RefCell<Vec<Entry<'de>>>,
    prompt: RefCell<Option<Cow<'de, str>>>,
}

const STOP: &str = "ck1 scan stopped";

impl<'de> Scan<'de> {
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            outcome: Cell::new(None),
            stopped: Cell::new(false),
            user_found: Cell::new(false),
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

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Value::Other)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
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

/// The top-level request object.
struct TopLevel<'s, 'de> {
    scan: &'s Scan<'de>,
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
        let mut seen_items = false;
        let mut seen_instructions = false;
        while let Some(key) = map.next_key_seed(CowStr)? {
            match (scan.endpoint, key.as_ref()) {
                (Endpoint::ChatCompletions, "messages") => {
                    map.next_value_seed(Items { scan })?;
                    // Items aborts at the first user message, so reaching here means none.
                    return Err(scan.no_key(NoKey::NoUserMessage));
                }
                (Endpoint::Responses, "input") if !seen_items => {
                    seen_items = true;
                    map.next_value_seed(ResponsesInput { scan })?;
                }
                (Endpoint::Responses, "instructions") if !seen_instructions => {
                    seen_instructions = true;
                    match map.next_value_seed(AnyValue)? {
                        Value::Str(text) => *scan.instructions.borrow_mut() = Some(text),
                        Value::Null => {}
                        Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                    }
                }
                (Endpoint::Responses, "previous_response_id" | "conversation") => {
                    if !matches!(map.next_value_seed(AnyValue)?, Value::Null) {
                        return Err(scan.no_key(NoKey::StatefulRequest));
                    }
                }
                (Endpoint::Completions, "prompt") => {
                    map.next_value_seed(Prompt { scan })?;
                    return Err(scan.finish());
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(())
    }
}

/// Chat `messages` or Responses `input` array: entries up to the first user message.
struct Items<'s, 'de> {
    scan: &'s Scan<'de>,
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
        while let Some(entry) = seq.next_element_seed(Message { scan })? {
            let is_user = entry.role == "user";
            scan.entries.borrow_mut().push(entry);
            if is_user {
                scan.user_found.set(true);
                if scan.endpoint != Endpoint::Responses {
                    return Err(scan.finish());
                }
                // Responses: skip the rest of `input`, keep scanning the top level.
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                return Ok(());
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
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

/// Responses `input`: a string (one user message) or an array of items (see [`Items`]).
struct ResponsesInput<'s, 'de> {
    scan: &'s Scan<'de>,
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
        Ok(())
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
    scan: &'s Scan<'de>,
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
        let mut role = None;
        let mut item_type = None;
        let mut parts = None;
        let mut tool_call = false;
        while let Some(key) = map.next_key_seed(CowStr)? {
            match key.as_ref() {
                "role" if role.is_none() => match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => role = Some(value),
                    _ => return Err(scan.no_key(NoKey::UnsupportedContent)),
                },
                "type" if item_type.is_none() => match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => item_type = Some(value),
                    Value::Null => {}
                    Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                },
                "content" if parts.is_none() => {
                    parts = Some(map.next_value_seed(Content { scan })?);
                }
                "tool_calls" => tool_call |= map.next_value_seed(NonEmpty)?,
                "function_call" => {
                    tool_call |= !matches!(map.next_value_seed(AnyValue)?, Value::Null);
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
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
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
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
        while seq.next_element::<IgnoredAny>()?.is_some() {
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

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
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
    scan: &'s Scan<'de>,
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
        }
        Ok(parts)
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(self.scan.no_key(NoKey::UnsupportedContent))
    }
}

/// A media reference: a string, or the preferred string member of an object.
struct MediaRef;

/// Object members a media reference may come from, in order of preference.
const MEDIA_REF_MEMBERS: [&str; 5] = ["url", "file_id", "file_url", "file_data", "data"];
/// Index of `file_id` in [`MEDIA_REF_MEMBERS`].
const FILE_ID_MEMBER: usize = 1;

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
        let mut found: [Option<Cow<'de, str>>; MEDIA_REF_MEMBERS.len()] = Default::default();
        while let Some(key) = map.next_key_seed(CowStr)? {
            match MEDIA_REF_MEMBERS.iter().position(|member| *member == key) {
                Some(index) if found[index].is_none() => {
                    if let Value::Str(value) = map.next_value_seed(AnyValue)? {
                        found[index] = Some(value);
                    }
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(found.into_iter().flatten().find(|value| !value.is_empty()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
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
    scan: &'s Scan<'de>,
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

impl<'de> Visitor<'de> for ContentPart<'_, 'de> {
    type Value = Part<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a content part object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let scan = self.scan;
        let mut part_type = None;
        let mut text = None;
        let mut refusal = None;
        let mut image_url = None;
        let mut input_audio = None;
        let mut file = None;
        let mut video_url = None;
        // Responses parts carry their reference as direct members.
        let mut direct: [Option<Cow<'de, str>>; MEDIA_REF_MEMBERS.len()] = Default::default();
        while let Some(key) = map.next_key_seed(CowStr)? {
            let key = key.as_ref();
            let slot = match key {
                "type" => &mut part_type,
                "text" => &mut text,
                "refusal" => &mut refusal,
                _ => {
                    let media = match key {
                        "image_url" => Some(&mut image_url),
                        "input_audio" => Some(&mut input_audio),
                        "file" => Some(&mut file),
                        "video_url" => Some(&mut video_url),
                        _ => None,
                    };
                    if let Some(media) = media.filter(|slot| slot.is_none()) {
                        *media = map.next_value_seed(MediaRef)?;
                    } else if let Some(index) = MEDIA_REF_MEMBERS
                        .iter()
                        .position(|member| *member == key)
                        .filter(|index| direct[*index].is_none())
                    {
                        if let Value::Str(value) = map.next_value_seed(AnyValue)? {
                            direct[index] = Some(value);
                        }
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                    continue;
                }
            };
            if slot.is_none() {
                match map.next_value_seed(AnyValue)? {
                    Value::Str(value) => *slot = Some(value),
                    Value::Null => {}
                    Value::Other => return Err(scan.no_key(NoKey::UnsupportedContent)),
                }
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        let direct_ref = || {
            direct
                .iter()
                .flatten()
                .find(|value| !value.is_empty())
                .cloned()
        };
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
            Some("file" | "input_file") => media("file", file.or_else(direct_ref)),
            Some("video_url") => media("video", video_url),
            _ => Err(scan.no_key(NoKey::UnsupportedContent)),
        }
    }
}

/// Completions `prompt`: a string, or an array of exactly one string.
struct Prompt<'s, 'de> {
    scan: &'s Scan<'de>,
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
        if seq.next_element::<IgnoredAny>()?.is_some() {
            // Consume the rest so the parser stays consistent; the caller then aborts.
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            return Ok(PromptValue::Unsupported);
        }
        Ok(PromptValue::One(first))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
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

    // D-SG-11: Responses instructions encode as a system entry, so equivalent first turns of
    // chat and Responses get the same key.
    #[test]
    fn responses_matches_equivalent_chat_and_reads_members_in_any_order() {
        let chat_key = chat(
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"}]}"#,
        );
        let string_input =
            responses(r#"{"input":"Hello","instructions":"Be brief.","store":false}"#);
        let array_input = responses(
            r#"{"instructions":"Be brief.","input":[{"type":"message","role":"user",
                "content":[{"type":"input_text","text":"Hello"}]},
                {"type":"function_call","name":"f","arguments":"{}","call_id":"c"}]}"#,
        );
        assert_eq!(string_input, chat_key);
        assert_eq!(array_input, chat_key);
        assert_eq!(
            responses(
                r#"{"input":"Hello","previous_response_id":null,"instructions":"Be brief."}"#
            ),
            chat_key
        );
    }

    #[test]
    fn responses_stateful_requests_have_no_key_wherever_the_member_is() {
        for body in [
            r#"{"previous_response_id":"resp_1","input":"Hello"}"#,
            r#"{"input":"Hello","previous_response_id":"resp_1"}"#,
            r#"{"input":[{"role":"user","content":"Hello"}],"conversation":{"id":"conv_1"}}"#,
        ] {
            assert_eq!(responses(body), Err(NoKey::StatefulRequest), "{body}");
        }
    }

    // D-SG-11: after the first user item, the rest of a Responses body cannot remove the key.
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
    }

    // D-SG-11, D-PERF-01: the scan stops after the first user message; the 1 MB tail is invalid
    // JSON and is never read.
    #[test]
    fn scan_stops_after_first_user_message_in_1mb_body() {
        let head =
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"},"#;
        let mut body = head.as_bytes().to_vec();
        body.resize(1024 * 1024, b'!');
        let key = ck1(Endpoint::ChatCompletions, &body, ACCOUNT, MODEL);
        assert_eq!(
            key,
            chat(
                r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q1"}]}"#
            )
        );
    }

    // D-SG-11: the parse window is 256 KiB, cut on bytes.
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
        let typical = format!(
            r#"{{"model":"m","messages":[{{"role":"system","content":"You are a helpful assistant."}},{{"role":"user","content":"Summarize the report."}},{history}],"tools":[{tools}],"stream":true}}"#
        );
        let tools_first = format!(
            r#"{{"model":"m","tools":[{tools}],"messages":[{{"role":"system","content":"You are a helpful assistant."}},{{"role":"user","content":"Summarize the report."}},{history}],"stream":true}}"#
        );
        for (name, body) in [("messages first", &typical), ("tools first", &tools_first)] {
            let iterations = 2000;
            let start = Instant::now();
            for _ in 0..iterations {
                std::hint::black_box(ck1(
                    Endpoint::ChatCompletions,
                    std::hint::black_box(body.as_bytes()),
                    ACCOUNT,
                    MODEL,
                ))
                .unwrap();
            }
            let per_call = start.elapsed() / iterations;
            println!(
                "ck1 {name}: body {} bytes, {per_call:?} per call",
                body.len()
            );
        }
    }
}
