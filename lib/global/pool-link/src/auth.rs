// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pool token provider: where a pool proxy gets the bearer token it presents to Stargate.
//!
//! Implements:
//! - SDD 4.7, D-SEC-03 (SRD PSA-02, PSA-06): the pool credential is a projected service-account
//!   token with audience `stargate`, read from its mounted file by this provider
//!   ([`TokenProvider::File`]). The kubelet rewrites the file before the token expires; the
//!   provider reads the file again on every [`TokenProvider::token`] call, so each handshake
//!   presents the token that is current at that moment. [`TokenProvider::Static`] is for tests
//!   and local development.
//! - SDD 2.1, D-DEP-07 (SRD PSA-02, PXY-12): the `auth` row of the pool-link module table. It
//!   depends on nothing Dynamo-specific, so Pylon links it without the `dynamo` feature.
//! - SDD 4.7, D-SEC-10 (SRD SEC-L2-06, OBS-06): the token is a secret. [`PoolToken`] and
//!   [`TokenProvider`] redact it in `Debug`, neither implements `Display`, no error carries it,
//!   and this module never logs it. [`PoolToken::expose`] is the only way to read it.
//!
//! Not here: sending `tokenRefresh` on the control stream before expiry (D-SEC-03, second half)
//! is the relay's (`crate::relay`). It schedules the refresh with [`refresh_time`] from the
//! expiry of the token the handshake presented, and reads the successor from this provider.
//!
//! # Source
//!
//! nvcf `src/libraries/rust/stargate/crates/stargate-auth/src/lib.rs`, `AuthTokenProvider` with
//! its `File` and `Static` variants. Kept: a file token is the file's contents with surrounding
//! whitespace trimmed, re-read on every call, and `Debug` redacts a static token. Changed:
//!
//! - The `JsonFile` and `ClientCredentials` variants are not ported. They serve legacy worker
//!   tokens (SRD PSA-13) and OAuth client credentials, which L2 pool credentials do not use
//!   (D-SEC-03).
//! - Errors are a typed [`TokenError`] instead of `anyhow`, and a file larger than
//!   [`MAX_TOKEN_FILE_BYTES`] is refused before it is read in full.
//! - [`TokenProvider::token`] returns a [`PoolToken`], which redacts itself and carries the
//!   expiry read from a JWT's `exp` claim, instead of a bare `String`.
//!
//! # Caching
//!
//! None. "Re-read when the file changes or on each handshake" (D-SEC-03) is met by reading the
//! file on every call: a projected token is about 1 KiB, a handshake happens once per tunnel
//! connection, and nothing is ever held past its expiry. A watcher would need a task or an
//! inotify handle, which this crate does not start on its own (D-PXY-13).
//!
//! Design note (D-SEC-03): the SDD does not say what a pool proxy does with a token whose `exp`
//! has passed. This provider still returns it and lets Stargate decide, because Stargate is the
//! verifier and a pool proxy whose clock runs ahead would otherwise refuse a token Stargate
//! accepts. The tunnel client logs a warning, without the token, when it presents one that is
//! already expired by its own clock.
//!
//! Design note (D-SEC-03, PSA-06): a connection presents its token in the handshake, and only the
//! relay's `tokenRefresh` renews it in band. A pool proxy has no control stream from protocol
//! version 4, so when its token expires
//! Stargate stops routing to the connection and closes it once idle or after its expiry grace (up
//! to 5 min); a stream that outlives the grace is cut, and the replica tunnel then reconnects with
//! the current token. Make-before-break reconnection is not used: today's Stargate allows one
//! tunnel per replica and NACKs a second one as `duplicate connection`.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use tokio::io::AsyncReadExt as _;

/// Largest token file accepted, in bytes (32 KiB). A projected service-account token is 1 to 2
/// KiB; the cap keeps the handshake well under the 64 KiB that Stargate reads before
/// authenticating (`crate::wire::protocol::MAX_HANDSHAKE_BYTES`).
pub const MAX_TOKEN_FILE_BYTES: usize = 32 * 1024;

// D-SEC-03 (SRD PSA-02, PSA-06): where a pool proxy's token comes from.
/// Source of the bearer token a pool proxy presents in the tunnel handshake.
///
/// Cheap to clone. Constructing one does nothing: no file is opened until [`Self::token`] is
/// called (D-PXY-13).
#[derive(Clone)]
pub enum TokenProvider {
    /// A projected service-account token file. Every [`TokenProvider::token`] call reads it again,
    /// so a token the kubelet rotated is used by the next handshake. The token is the file's
    /// contents with surrounding whitespace trimmed.
    File(PathBuf),
    /// A fixed token, for tests and local development. Never expires from the provider's point of
    /// view, whatever its `exp` claim says.
    Static(String),
}

// D-SEC-10 (SRD SEC-L2-06, OBS-06): a static token never reaches a log through `Debug`.
impl fmt::Debug for TokenProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Static(_) => f.write_str("Static(<redacted>)"),
        }
    }
}

impl TokenProvider {
    // D-SEC-03 (SRD PSA-02, PSA-06): read the current token on every handshake, no caching.
    /// The current token.
    ///
    /// For [`Self::File`], reads the file now (asynchronously, on the runtime's blocking pool),
    /// following symlinks, as the kubelet's projected volumes need. Fails when the file cannot be
    /// read, is larger than [`MAX_TOKEN_FILE_BYTES`], is not UTF-8, or holds only whitespace. A
    /// token whose `exp` has passed is still returned (see the module docs).
    pub async fn token(&self) -> Result<PoolToken, TokenError> {
        match self {
            Self::Static(token) => Ok(PoolToken::new(token.clone())),
            Self::File(path) => read_token_file(path).await,
        }
    }
}

async fn read_token_file(path: &Path) -> Result<PoolToken, TokenError> {
    let read_error = |source| TokenError::Read {
        path: path.to_path_buf(),
        source,
    };
    let file = tokio::fs::File::open(path).await.map_err(read_error)?;
    let mut contents = Vec::new();
    file.take(MAX_TOKEN_FILE_BYTES as u64 + 1)
        .read_to_end(&mut contents)
        .await
        .map_err(read_error)?;
    if contents.len() > MAX_TOKEN_FILE_BYTES {
        return Err(TokenError::TooLarge {
            path: path.to_path_buf(),
            limit: MAX_TOKEN_FILE_BYTES,
        });
    }
    let text = std::str::from_utf8(&contents).map_err(|_| TokenError::NotUtf8 {
        path: path.to_path_buf(),
    })?;
    let token = text.trim();
    if token.is_empty() {
        return Err(TokenError::Empty {
            path: path.to_path_buf(),
        });
    }
    Ok(PoolToken::new(token.to_owned()))
}

// D-SEC-03 (SRD PSA-06), D-SEC-10 (SRD SEC-L2-06, OBS-06): a token that cannot leak through
// formatting and knows its own expiry.
/// A bearer token, as read from its source.
///
/// `Debug` shows only the expiry; there is no `Display`. Equality compares the token values, so
/// a caller can tell whether a rotation changed the token.
#[derive(Clone, PartialEq, Eq)]
pub struct PoolToken {
    value: Arc<str>,
    expires_at: Option<SystemTime>,
}

impl fmt::Debug for PoolToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolToken")
            .field("value", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

impl PoolToken {
    /// Wraps a token value and reads its expiry: the `exp` claim when the value is a JWT
    /// (three base64url sections separated by dots, the middle one a JSON object), else none.
    /// The signature is not checked; Stargate verifies the token (D-SEC-04).
    pub fn new(value: impl Into<String>) -> Self {
        let value: String = value.into();
        let expires_at = jwt_expiry(&value);
        Self {
            value: value.into(),
            expires_at,
        }
    }

    /// The token value, to put on the wire. Never log it.
    pub fn expose(&self) -> &str {
        &self.value
    }

    /// When the token expires: its JWT `exp` claim, or `None` for an opaque token or a JWT
    /// without one.
    pub fn expires_at(&self) -> Option<SystemTime> {
        self.expires_at
    }

    /// Whether the token's expiry is at or before `now`. A token without a known expiry never is.
    pub fn is_expired_at(&self, now: SystemTime) -> bool {
        self.expires_at.is_some_and(|expires_at| expires_at <= now)
    }

    // D-SEC-03 (SRD PSA-06): when the relay sends `tokenRefresh` for this token.
    /// When to present this token's successor (`tokenRefresh`, D-SEC-03), judged at `now`: after
    /// [`REFRESH_AT_FRACTION`] of the lifetime remaining at `now`, but at least
    /// [`MIN_REFRESH_LEAD`] before expiry, and never before `now` (a token with less than the
    /// lead left is due at once). `None` when the expiry is unknown; the caller then refreshes
    /// when the token file changes.
    ///
    /// Read the successor from the provider at that time: the kubelet rewrites a projected token
    /// at 80 percent of its lifetime, so it is normally already there.
    pub fn refresh_at(&self, now: SystemTime) -> Option<SystemTime> {
        self.expires_at
            .map(|expires_at| refresh_time(expires_at, now))
    }
}

// D-SEC-03 (SRD PSA-06): the refresh rule, for a known expiry.
/// When to present the successor of a token that expires at `expires_at`, judged at `now`: the
/// rule of [`PoolToken::refresh_at`]. The relay applies it to the expiry the handshake
/// presented (`crate::client::TunnelSession::token_expires_at`).
pub fn refresh_time(expires_at: SystemTime, now: SystemTime) -> SystemTime {
    let remaining = expires_at.duration_since(now).unwrap_or(Duration::ZERO);
    let by_fraction = now + remaining.mul_f64(REFRESH_AT_FRACTION);
    let by_lead = expires_at
        .checked_sub(MIN_REFRESH_LEAD)
        .unwrap_or(UNIX_EPOCH);
    by_fraction.min(by_lead).max(now)
}

/// Share of a token's remaining lifetime after which [`PoolToken::refresh_at`] schedules the
/// refresh: 0.8, the point at which the kubelet rotates projected tokens.
pub const REFRESH_AT_FRACTION: f64 = 0.8;

/// Least time before expiry at which [`PoolToken::refresh_at`] schedules the refresh (30 s), so a
/// short-lived token still leaves Stargate time to re-verify its successor.
pub const MIN_REFRESH_LEAD: Duration = Duration::from_secs(30);

/// JWT segments are unpadded base64url; accept padding too, as some issuers add it.
const JWT_BASE64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::URL_SAFE,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// The `exp` claim of a JWT as a time (RFC 7519 NumericDate: seconds since the epoch, possibly
/// fractional). `None` when `token` is not a JWT, has no numeric `exp`, or `exp` is negative or
/// not finite.
fn jwt_expiry(token: &str) -> Option<SystemTime> {
    let mut sections = token.split('.');
    let (_header, payload, _signature) = (sections.next()?, sections.next()?, sections.next()?);
    if sections.next().is_some() {
        return None;
    }
    let payload = JWT_BASE64.decode(payload).ok()?;
    let claims: serde_json::Value = serde_json::from_slice(&payload).ok()?;
    let exp = claims.get("exp")?.as_f64()?;
    if !exp.is_finite() || exp < 0.0 {
        return None;
    }
    UNIX_EPOCH.checked_add(Duration::try_from_secs_f64(exp).ok()?)
}

/// Why a token could not be read. No variant carries the token or any part of it (D-SEC-10).
#[derive(Debug, thiserror::Error)]
pub enum TokenError {
    #[error("failed to read pool token file {}: {source}", path.display())]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("pool token file {} exceeds {limit} bytes", path.display())]
    TooLarge { path: PathBuf, limit: usize },
    #[error("pool token file {} is not UTF-8", path.display())]
    NotUtf8 { path: PathBuf },
    #[error("pool token file {} is empty", path.display())]
    Empty { path: PathBuf },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jwt(claims: &str) -> String {
        let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        format!(
            "{}.{}.{}",
            engine.encode(br#"{"alg":"RS256","typ":"JWT"}"#),
            engine.encode(claims.as_bytes()),
            engine.encode(b"signature")
        )
    }

    fn write(path: &Path, contents: &[u8]) {
        std::fs::write(path, contents).unwrap();
    }

    // D-SEC-10 (SRD SEC-L2-06, OBS-06): the token never appears in Debug output.
    #[tokio::test]
    async fn static_token_is_returned_and_redacted() {
        let provider = TokenProvider::Static("secret-token".to_owned());
        let token = provider.token().await.unwrap();
        assert_eq!(token.expose(), "secret-token");
        assert_eq!(token.expires_at(), None);
        assert_eq!(format!("{provider:?}"), "Static(<redacted>)");
        assert!(!format!("{token:?}").contains("secret-token"));
    }

    // D-SEC-03 (SRD PSA-02): the file token is the trimmed file contents.
    #[tokio::test]
    async fn file_token_is_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        write(&path, b"  file-token \n");
        let provider = TokenProvider::File(path.clone());
        assert_eq!(provider.token().await.unwrap().expose(), "file-token");
        assert_eq!(format!("{provider:?}"), format!("File({path:?})"));
    }

    // D-SEC-03 (SRD PSA-02, PSA-06): a rotated token is read by the next call, whether the file
    // is replaced by rename or rewritten in place.
    #[tokio::test]
    async fn file_rotation_is_read_by_the_next_call() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        let provider = TokenProvider::File(path.clone());

        write(&path, b"token-1");
        assert_eq!(provider.token().await.unwrap().expose(), "token-1");

        let staged = dir.path().join("token.new");
        write(&staged, b"token-2");
        std::fs::rename(&staged, &path).unwrap();
        assert_eq!(provider.token().await.unwrap().expose(), "token-2");

        write(&path, b"token-3");
        assert_eq!(provider.token().await.unwrap().expose(), "token-3");
    }

    // D-SEC-03 (SRD PSA-02, PSA-06): the kubelet's projected-volume layout. The mounted path is a
    // symlink through `..data`, which the kubelet swaps atomically to a new timestamped
    // directory on rotation.
    #[cfg(unix)]
    #[tokio::test]
    async fn projected_volume_symlink_swap_is_followed() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (generation, token) in [("..2026_01", "token-a"), ("..2026_02", "token-b")] {
            std::fs::create_dir(root.join(generation)).unwrap();
            write(&root.join(generation).join("token"), token.as_bytes());
        }
        symlink("..2026_01", root.join("..data")).unwrap();
        symlink("..data/token", root.join("token")).unwrap();
        let provider = TokenProvider::File(root.join("token"));
        assert_eq!(provider.token().await.unwrap().expose(), "token-a");

        symlink("..2026_02", root.join("..data_tmp")).unwrap();
        std::fs::rename(root.join("..data_tmp"), root.join("..data")).unwrap();
        assert_eq!(provider.token().await.unwrap().expose(), "token-b");
    }

    // D-SEC-10 (SRD SEC-L2-06, OBS-06): errors name the path, never the contents.
    #[tokio::test]
    async fn file_errors_name_the_path_but_not_the_token() {
        let dir = tempfile::tempdir().unwrap();

        let missing = TokenProvider::File(dir.path().join("missing"));
        let error = missing.token().await.unwrap_err();
        assert!(matches!(error, TokenError::Read { .. }));
        assert!(error.to_string().contains("missing"));

        let path = dir.path().join("token");
        for (contents, expected) in [
            (vec![0xff, 0xfe], "not UTF-8"),
            (b" \n\t".to_vec(), "is empty"),
            (vec![b'x'; MAX_TOKEN_FILE_BYTES + 1], "exceeds 32768 bytes"),
        ] {
            write(&path, &contents);
            let error = TokenProvider::File(path.clone()).token().await.unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }

        write(&path, &vec![b'x'; MAX_TOKEN_FILE_BYTES]);
        let token = TokenProvider::File(path.clone()).token().await.unwrap();
        assert_eq!(token.expose().len(), MAX_TOKEN_FILE_BYTES);
    }

    // D-SEC-03 (SRD PSA-06): the expiry comes from the JWT `exp` claim; the relay uses it
    // to refresh before expiry.
    #[test]
    fn jwt_expiry_is_read_from_the_exp_claim() {
        let token = PoolToken::new(jwt(r#"{"aud":["stargate"],"exp":1800000000}"#));
        let expires_at = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        assert_eq!(token.expires_at(), Some(expires_at));
        assert!(!token.is_expired_at(expires_at - Duration::from_secs(1)));
        assert!(token.is_expired_at(expires_at));
        assert!(!format!("{token:?}").contains(token.expose()));

        let fractional = PoolToken::new(jwt(r#"{"exp":1800000000.5}"#));
        assert_eq!(
            fractional.expires_at(),
            Some(expires_at + Duration::from_millis(500))
        );

        // Padded segments are accepted too.
        let engine = base64::engine::general_purpose::URL_SAFE;
        let padded = format!("e30=.{}.c2ln", engine.encode(br#"{"exp":1}"#));
        assert_eq!(
            PoolToken::new(padded).expires_at(),
            Some(UNIX_EPOCH + Duration::from_secs(1))
        );
    }

    // D-SEC-03 (SRD PSA-06): refresh after 80 percent of the remaining lifetime, at least 30 s
    // before expiry, never in the past.
    #[test]
    fn refresh_time_follows_the_remaining_lifetime() {
        let token = PoolToken::new(jwt(r#"{"exp":1800000000}"#));
        let expires_at = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        let hour_before = expires_at - Duration::from_secs(3600);
        assert_eq!(
            token.refresh_at(hour_before),
            Some(hour_before + Duration::from_secs(2880)),
            "80 percent of one hour"
        );
        let minute_before = expires_at - Duration::from_secs(60);
        assert_eq!(
            token.refresh_at(minute_before),
            Some(expires_at - MIN_REFRESH_LEAD),
            "48 s would leave less than the 30 s lead"
        );
        for now in [
            expires_at - Duration::from_secs(10),
            expires_at + Duration::from_secs(5),
        ] {
            assert_eq!(token.refresh_at(now), Some(now), "due at once");
        }
        assert_eq!(PoolToken::new("opaque").refresh_at(hour_before), None);
    }

    #[test]
    fn tokens_without_a_usable_exp_have_no_expiry() {
        for value in [
            "opaque-token".to_owned(),
            "a.b".to_owned(),
            "a.b.c.d".to_owned(),
            "e30.not base64!.c2ln".to_owned(),
            jwt(r#"{"aud":"stargate"}"#),
            jwt(r#"{"exp":"1800000000"}"#),
            jwt(r#"{"exp":-1}"#),
            jwt("[1,2,3]"),
        ] {
            let token = PoolToken::new(value);
            assert_eq!(token.expires_at(), None);
            assert!(!token.is_expired_at(SystemTime::now()));
        }
    }

    #[test]
    fn equality_compares_the_token_value() {
        assert_eq!(PoolToken::new("a"), PoolToken::new("a"));
        assert_ne!(PoolToken::new("a"), PoolToken::new("b"));
    }
}
