//! Bloom filter used as a membership prefilter for wordlists.
//!
//! A bloom filter answers "definitely not present" or "possibly present"; a
//! positive must be confirmed with an exact lookup. It is built over a
//! wordlist's words and persisted next to the list, so a wordlist that is never
//! used as a coverage never pays for one.
//!
//! The hash is FNV-1a with fixed offset bases, from the `fnv` crate, not Rust's
//! `DefaultHasher`: persisted filters need a hash that is stable across builds
//! and runs. Two independent FNV hashes are combined by double hashing to
//! derive the bit positions.
//!
//! The offset bases and the double-hashing scheme are part of the persisted
//! format, but an existing `bloom.bin` does not show which ones it was built
//! with. Whoever changes them must raise `VERSION`: files of other versions
//! are rebuilt, while a filter read with the wrong hashes would deny words that
//! are in the list.

use sha2::{Digest, Sha256};

/// File magic: "MHHF".
const MAGIC: u32 = 0x4D48_4846;
/// Version 2 added the wordlist's content hash to the header, version 3 the
/// checksum at the end.
const VERSION: u32 = 3;
/// Header: magic, version, word count, bit count, hash count, list hash.
const HEADER_LEN: usize = 4 + 4 + 8 + 8 + 4 + 32;
/// SHA-256 of everything before it, at the end of the file.
const CHECKSUM_LEN: usize = 32;
/// Target false-positive rate: 0.1%.
const FPR_PER_MILLE: u64 = 1;
const MIN_BITS: u64 = 64;

const FNV_OFFSET_1: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_OFFSET_2: u64 = 0x9e37_79b9_7f4a_7c15;

/// FNV-1a 64-bit from the `fnv` crate, with a configurable offset basis.
fn fnv1a(bytes: &[u8], offset: u64) -> u64 {
    use std::hash::Hasher;
    let mut hasher = fnv::FnvHasher::with_key(offset);
    hasher.write(bytes);
    hasher.finish()
}

/// Bit positions for `word`: two FNV-1a hashes combined by double hashing.
fn positions(word: &[u8], num_bits: u64, num_hashes: u32) -> impl Iterator<Item = usize> {
    let h1 = fnv1a(word, FNV_OFFSET_1);
    let h2 = fnv1a(word, FNV_OFFSET_2);
    (0..num_hashes).map(move |i| (h1.wrapping_add((i as u64).wrapping_mul(h2)) % num_bits) as usize)
}

/// A bloom filter over a wordlist's words.
///
/// False positives are possible (target 0.1%), false negatives are not. The
/// filter is a prefilter: confirm positives with an exact lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bloom {
    num_bits: u64,
    num_hashes: u32,
    bits: Vec<u64>,
}

impl Bloom {
    /// Optimal `(num_bits, num_hashes)` for `n` words at the target rate.
    pub(crate) fn optimal_params(n: u64) -> (u64, u32) {
        let p = FPR_PER_MILLE as f64 / 1000.0;
        let ln2 = 2f64.ln();
        let m = (-(n as f64) * p.ln() / (ln2 * ln2)).ceil();
        let m = if m.is_finite() && m > MIN_BITS as f64 {
            m as u64
        } else {
            MIN_BITS
        };
        // FNV hashes with different offset bases can agree in their low bits,
        // as these two do in the lowest four. Reduced modulo an even number the
        // probes of a word would then share those bits and cluster.
        let m = m | 1;
        let k = ((m as f64 / n.max(1) as f64) * ln2).round();
        let k = if k.is_finite() && k >= 1.0 {
            k as u32
        } else {
            1
        };
        (m, k)
    }

    /// An empty filter with the given parameters.
    pub(crate) fn empty(num_bits: u64, num_hashes: u32) -> Bloom {
        let words = num_bits.div_ceil(64);
        Bloom {
            num_bits,
            num_hashes,
            bits: vec![0u64; words as usize],
        }
    }

    pub fn num_bits(&self) -> u64 {
        self.num_bits
    }

    pub fn num_hashes(&self) -> u32 {
        self.num_hashes
    }

    /// Record `word` in the filter.
    pub(crate) fn insert(&mut self, word: &[u8]) {
        for pos in positions(word, self.num_bits, self.num_hashes) {
            self.bits[pos / 64] |= 1u64 << (pos % 64);
        }
    }

    /// Whether `word` may be present. `false` means definitely absent.
    pub fn contains(&self, word: &[u8]) -> bool {
        positions(word, self.num_bits, self.num_hashes)
            .all(|pos| self.bits[pos / 64] & (1u64 << (pos % 64)) != 0)
    }

    /// Serialize to the persisted format.
    ///
    /// `list_hash` identifies the content the filter was built from, so a
    /// filter left over from different content is never reused.
    pub(crate) fn encode(&self, num_words: u64, list_hash: &[u8; 32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.bits.len() * 8 + CHECKSUM_LEN);
        out.extend_from_slice(&MAGIC.to_be_bytes());
        out.extend_from_slice(&VERSION.to_be_bytes());
        out.extend_from_slice(&num_words.to_be_bytes());
        out.extend_from_slice(&self.num_bits.to_be_bytes());
        out.extend_from_slice(&self.num_hashes.to_be_bytes());
        out.extend_from_slice(list_hash);
        for word in &self.bits {
            out.extend_from_slice(&word.to_be_bytes());
        }
        let checksum = Sha256::digest(&out);
        out.extend_from_slice(&checksum);
        out
    }

    /// Decode a serialized filter. Returns `None` unless the checksum and the
    /// header match and the filter was built for `expected_words` words with content hash
    /// `expected_hash`.
    pub(crate) fn decode(
        data: &[u8],
        expected_words: u64,
        expected_hash: &[u8; 32],
    ) -> Option<Bloom> {
        let (data, checksum) = data.split_last_chunk::<CHECKSUM_LEN>()?;
        if data.len() < HEADER_LEN {
            return None;
        }
        let magic = u32::from_be_bytes(data[0..4].try_into().ok()?);
        let version = u32::from_be_bytes(data[4..8].try_into().ok()?);
        let num_words = u64::from_be_bytes(data[8..16].try_into().ok()?);
        let num_bits = u64::from_be_bytes(data[16..24].try_into().ok()?);
        let num_hashes = u32::from_be_bytes(data[24..28].try_into().ok()?);
        let list_hash = &data[28..HEADER_LEN];
        if magic != MAGIC
            || version != VERSION
            || num_words != expected_words
            || list_hash != expected_hash
        {
            return None;
        }
        if num_bits < MIN_BITS || num_hashes == 0 {
            return None;
        }
        let words = num_bits.div_ceil(64);
        if (data.len() - HEADER_LEN) as u64 / 8 != words {
            return None;
        }
        if Sha256::digest(data).as_slice() != checksum {
            return None;
        }
        let (chunks, rest) = data[HEADER_LEN..].as_chunks::<8>();
        if !rest.is_empty() {
            return None;
        }
        let bits = chunks.iter().map(|c| u64::from_be_bytes(*c)).collect();
        Some(Bloom {
            num_bits,
            num_hashes,
            bits,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn build(words: &[&[u8]]) -> Bloom {
        let (m, k) = Bloom::optimal_params(words.len() as u64);
        let mut bloom = Bloom::empty(m, k);
        for word in words {
            bloom.insert(word);
        }
        bloom
    }

    #[test]
    fn test_no_false_negatives() {
        let words: Vec<&[u8]> = vec![b"password", b"admin", b"root", b"letmein"];
        let bloom = build(&words);
        for word in &words {
            assert!(bloom.contains(word), "inserted word must be present");
        }
        assert!(!bloom.contains(b"definitely-not-there-12345"));
    }

    #[test]
    fn test_empty_filter() {
        let bloom = Bloom::empty(64, 1);
        assert!(!bloom.contains(b"anything"));
        assert_eq!(bloom.num_bits(), 64);
        assert_eq!(bloom.num_hashes(), 1);
    }

    #[test]
    fn test_optimal_params() {
        for n in [1u64, 10, 1000, 1_000_000] {
            let (m, k) = Bloom::optimal_params(n);
            assert!(m >= MIN_BITS);
            assert!(m >= n);
            assert!(k >= 1);
        }
    }

    const HASH: [u8; 32] = [7u8; 32];

    #[test]
    fn test_encode_decode_roundtrip() {
        let bloom = build(&[b"one", b"two", b"three"]);
        let data = bloom.encode(3, &HASH);
        let back = Bloom::decode(&data, 3, &HASH).unwrap();
        assert_eq!(bloom, back);
        assert!(back.contains(b"two"));
    }

    #[test]
    fn test_decode_rejects_wrong_word_count() {
        let bloom = build(&[b"one", b"two"]);
        let data = bloom.encode(2, &HASH);
        assert!(Bloom::decode(&data, 3, &HASH).is_none());
    }

    #[test]
    fn test_decode_rejects_other_content() {
        let bloom = build(&[b"one", b"two"]);
        let data = bloom.encode(2, &HASH);
        assert!(Bloom::decode(&data, 2, &[8u8; 32]).is_none());
    }

    #[test]
    fn test_decode_rejects_bad_header_and_truncation() {
        let bloom = build(&[b"one"]);
        let mut data = bloom.encode(1, &HASH);
        data[0] ^= 0xff;
        assert!(Bloom::decode(&data, 1, &HASH).is_none());

        let mut data = bloom.encode(1, &HASH);
        data.pop();
        assert!(Bloom::decode(&data, 1, &HASH).is_none());

        assert!(Bloom::decode(b"", 1, &HASH).is_none());
        assert!(Bloom::decode(&[0u8; HEADER_LEN], 1, &HASH).is_none());
    }

    #[test]
    fn test_decode_rejects_damaged_bits() {
        let bloom = build(&[b"one", b"two"]);
        let good = bloom.encode(2, &HASH);
        for i in 0..good.len() {
            let mut data = good.clone();
            data[i] ^= 1;
            assert!(Bloom::decode(&data, 2, &HASH).is_none(), "byte {i}");
        }
    }

    /// If this fails, the persisted format changed: raise `VERSION`.
    #[test]
    fn test_hash_scheme_matches_version() {
        assert_eq!(VERSION, 3);
        let probes: Vec<usize> = positions(b"letmein", 1_000_003, 4).collect();
        assert_eq!(probes, [720134, 445297, 521147, 246310]);
    }

    #[test]
    fn test_false_positive_rate() {
        // 10,000 words need an even number of bits before rounding
        let words: Vec<Vec<u8>> = (0..10_000)
            .map(|i| format!("word{i}").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = words.iter().map(|w| w.as_slice()).collect();
        let bloom = build(&refs);
        let hits = (0..100_000)
            .filter(|i| bloom.contains(format!("other{i}").as_bytes()))
            .count();
        assert!(hits < 300, "{hits} false positives in 100,000");
    }

    #[test]
    fn test_deterministic_build() {
        let a = build(&[b"alpha", b"beta"]);
        let b = build(&[b"alpha", b"beta"]);
        assert_eq!(a.encode(2, &HASH), b.encode(2, &HASH));
    }
}
