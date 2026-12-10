//! Shared JSON string encoding for byte strings.
//!
//! Bytes are written as a plain UTF-8 string when that is lossless and
//! unambiguous, and as `$HEX[<hex>]` otherwise. Used for custom charsets and
//! inline wordlists so both share one convention.

/// Whether `s` looks like a `$HEX[..]` pattern.
pub(crate) fn is_hex_pattern(s: &str) -> bool {
    s.len() >= 6
        && s.starts_with("$HEX[")
        && s.ends_with(']')
        && s[5..s.len() - 1].chars().all(|c| c.is_ascii_hexdigit())
}

/// Encode bytes for JSON.
///
/// Uses `$HEX[..]` for non-UTF-8 bytes, NUL bytes (which JSON `\u0000` escapes
/// and PostgreSQL `jsonb` rejects) and bytes that would look like a `$HEX`
/// pattern on decode.
pub(crate) fn encode(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        if !is_hex_pattern(s) && !s.contains('\0') {
            return s.to_string();
        }
    }
    format!("$HEX[{}]", hex::encode(bytes))
}

/// Decode bytes produced by [`encode`].
pub(crate) fn decode(s: &str) -> Vec<u8> {
    if s.len() >= 6 && s.starts_with("$HEX[") && s.ends_with(']') {
        if let Ok(bytes) = hex::decode(&s[5..s.len() - 1]) {
            return bytes;
        }
    }
    s.as_bytes().to_vec()
}
