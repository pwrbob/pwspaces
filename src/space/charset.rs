use itertools::Itertools;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

// define a few standard alphabets
pub(crate) const ALPH_DIGITS: &str = "0123456789";
pub(crate) const ALPH_HEX_LOWER: &str = "0123456789abcdef";
pub(crate) const ALPH_HEX_UPPER: &str = "0123456789ABCDEF";
pub(crate) const ALPH_UPPER: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub(crate) const ALPH_LOWER: &str = "abcdefghijklmnopqrstuvwxyz";
pub(crate) const ALPH_SPECIAL: &str = " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
pub(crate) const ALPH_ALLPRINTABLE: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// Byte-membership bitset of a set of bytes (bytes are in 0..=255).
fn membership(bytes: &[u8]) -> [u64; 4] {
    let mut bits = [0u64; 4];
    for &b in bytes {
        bits[b as usize >> 6] |= 1u64 << (b & 63);
    }
    bits
}

/// The byte payload of a custom charset.
///
/// Constructed only through [`CharSet::custom`], which drops duplicates while
/// preserving first-occurrence order. This keeps a `CharSet` a true set: its
/// equality, length and iteration all agree.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct CustomBytes(Vec<u8>);

impl CustomBytes {
    fn new(bytes: Vec<u8>) -> CustomBytes {
        let mut unique = Vec::with_capacity(bytes.len());
        for b in bytes {
            if !unique.contains(&b) {
                unique.push(b);
            }
        }
        CustomBytes(unique)
    }

    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

fn is_hex_pattern(s: &str) -> bool {
    s.len() >= 6
        && s.starts_with("$HEX[")
        && s.ends_with(']')
        && s[5..s.len() - 1].chars().all(|c| c.is_ascii_hexdigit())
}

/// Serialize custom bytes as a string, using `$HEX[..]` when the bytes are not
/// losslessly representable as UTF-8 or could be mistaken for a `$HEX` pattern.
fn encode_bytes(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        if !is_hex_pattern(s) && !s.contains('\0') {
            return s.to_string();
        }
    }
    format!("$HEX[{}]", hex::encode(bytes))
}

fn decode_bytes(s: &str) -> Vec<u8> {
    if s.len() >= 6 && s.starts_with("$HEX[") && s.ends_with(']') {
        if let Ok(bytes) = hex::decode(&s[5..s.len() - 1]) {
            return bytes;
        }
    }
    s.as_bytes().to_vec()
}

impl Serialize for CustomBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&encode_bytes(self.as_slice()))
    }
}

impl<'de> Deserialize<'de> for CustomBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(CustomBytes::new(decode_bytes(&s)))
    }
}

/// A set of characters that may be used for a certain index of a password candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharSet {
    Digits,
    Upper,
    Lower,
    Special,
    AllPrintable,
    HexLower,
    HexUpper,
    /// A custom set of arbitrary bytes to be used as a charset.
    ///
    /// Only constructible through [`CharSet::custom`], which enforces that the
    /// bytes are duplicate-free.
    Custom(CustomBytes),
}

/// Compares the membership sets, so custom charsets are independent of byte
/// order and named variants equal custom sets with the same bytes.
impl PartialEq for CharSet {
    fn eq(&self, other: &Self) -> bool {
        membership(self.get_alph_bytes()) == membership(other.get_alph_bytes())
    }
}

impl Eq for CharSet {}

impl CharSet {
    /// Build a custom set of bytes.
    ///
    /// Duplicate bytes are dropped, keeping the first occurrence, so a
    /// `CharSet` always represents a set: equality, [`CharSet::len`] and
    /// iteration agree on its contents.
    pub fn custom(bytes: impl Into<Vec<u8>>) -> CharSet {
        CharSet::Custom(CustomBytes::new(bytes.into()))
    }

    /// A custom `CharSet` based on the bytes of a string
    pub fn custom_str(s: &str) -> CharSet {
        CharSet::custom(s.as_bytes())
    }

    pub(crate) fn get_alph_bytes(&self) -> &[u8] {
        match self {
            CharSet::Digits => ALPH_DIGITS.as_bytes(),
            CharSet::Upper => ALPH_UPPER.as_bytes(),
            CharSet::Lower => ALPH_LOWER.as_bytes(),
            CharSet::Special => ALPH_SPECIAL.as_bytes(),
            CharSet::AllPrintable => ALPH_ALLPRINTABLE.as_bytes(),
            CharSet::HexLower => ALPH_HEX_LOWER.as_bytes(),
            CharSet::HexUpper => ALPH_HEX_UPPER.as_bytes(),
            CharSet::Custom(x) => x.as_slice(),
        }
    }

    pub fn iter(&self) -> CharSetIter {
        CharSetIter::new(self.clone())
    }

    pub fn len(&self) -> usize {
        self.get_alph_bytes().len()
    }

    pub fn contains(&self, x: &u8) -> bool {
        self.get_alph_bytes().contains(x)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a `CharSet` holding the first `size` bytes, leaving the rest in `self`.
    ///
    /// Both resulting sets stay duplicate-free because `self` is.
    pub fn split_off(&mut self, size: usize) -> CharSet {
        let mut head = self.get_alph_bytes().to_vec();
        let tail = head.split_off(size.min(head.len()));
        *self = CharSet::custom(tail);
        CharSet::custom(head)
    }

    /// returns the set union of the two `CharSet`s`
    pub fn union(&self, other: &CharSet) -> CharSet {
        let mut b = self.get_alph_bytes().to_vec();
        b.extend_from_slice(other.get_alph_bytes());
        let b: Vec<_> = b.into_iter().unique().collect();
        let union = CharSet::custom(b);
        for known in [
            CharSet::Digits,
            CharSet::Upper,
            CharSet::Lower,
            CharSet::Special,
            CharSet::AllPrintable,
            CharSet::HexLower,
            CharSet::HexUpper,
        ] {
            if union == known {
                return known;
            }
        }
        union
    }
}

#[derive(Clone)]
pub struct CharSetIter {
    set: CharSet,
    ind: usize,
    rind: usize,
}

impl CharSetIter {
    pub fn new(set: CharSet) -> CharSetIter {
        CharSetIter {
            ind: 0,
            rind: set.len(),
            set,
        }
    }
}

impl Iterator for CharSetIter {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ind >= self.rind {
            None
        } else {
            let ret = Some(self.set.get_alph_bytes()[self.ind]);
            self.ind += 1;
            ret
        }
    }
}

impl DoubleEndedIterator for CharSetIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.ind >= self.rind {
            None
        } else {
            self.rind -= 1;
            Some(self.set.get_alph_bytes()[self.rind])
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use itertools::Itertools;

    #[test]
    /// make sure ALLPRINTABLE contains all other predefined sets
    fn test_allprintable() {
        assert_eq!(
            ALPH_ALLPRINTABLE.len(),
            ALPH_DIGITS.len() + ALPH_UPPER.len() + ALPH_LOWER.len() + ALPH_SPECIAL.len(),
        );
        for s in [
            ALPH_DIGITS.to_owned(),
            ALPH_UPPER.to_owned(),
            ALPH_LOWER.to_owned(),
            ALPH_SPECIAL.to_owned(),
        ] {
            for x in s.chars() {
                assert!(ALPH_ALLPRINTABLE.contains(x));
            }
        }
    }

    #[test]
    fn test_alphabet_lengths() {
        assert_eq!(CharSet::Digits.len(), 10);
        assert_eq!(CharSet::Upper.len(), 26);
        assert_eq!(CharSet::Lower.len(), 26);
        assert_eq!(CharSet::Special.len(), 33);
        assert_eq!(CharSet::AllPrintable.len(), 10 + 2 * 26 + 33);
        assert_eq!(CharSet::HexLower.len(), 16);
        assert_eq!(CharSet::HexUpper.len(), 16);
    }

    #[test]
    fn test_charset_equality() {
        assert_eq!(CharSet::Upper, CharSet::Upper);
        assert_ne!(CharSet::Upper, CharSet::Lower);
        assert_eq!(CharSet::custom_str(ALPH_UPPER), CharSet::Upper);
        assert_eq!(CharSet::Upper, CharSet::custom_str(ALPH_UPPER));
        assert_eq!(
            CharSet::custom(vec![0, 1, 2, 3]),
            CharSet::custom(vec![0, 1, 2, 3])
        );
        // not equal
        assert_ne!(
            CharSet::custom(vec![0, 1, 2, 3]),
            CharSet::custom(vec![0, 1, 2, 4])
        );
    }

    #[test]
    fn test_charset_equality_is_set_based() {
        // order does not matter, and the relation is symmetric
        let a = CharSet::custom_str("abc");
        let b = CharSet::custom_str("cba");
        assert_eq!(a, b);
        assert_eq!(b, a);

        // duplicates are dropped on construction, so these are the same set
        assert_eq!(CharSet::custom_str("aab"), CharSet::custom_str("ba"));
        assert_eq!(CharSet::custom_str("aa").len(), 1);
        assert_eq!(
            CharSet::custom_str("aab").iter().collect::<Vec<_>>(),
            vec![b'a', b'b']
        );
    }

    #[test]
    fn test_charset_split_off() {
        let mut set = CharSet::custom_str("abc");
        let head = set.split_off(2);
        assert_eq!(head, CharSet::custom_str("ab"));
        assert_eq!(set, CharSet::custom_str("c"));

        // requesting more than available moves everything
        let mut set = CharSet::custom_str("abc");
        let head = set.split_off(10);
        assert_eq!(head, CharSet::custom_str("abc"));
        assert!(set.is_empty());

        // splitting at zero moves nothing
        let mut set = CharSet::custom_str("abc");
        let head = set.split_off(0);
        assert!(head.is_empty());
        assert_eq!(set, CharSet::custom_str("abc"));
    }

    #[test]
    fn test_charset_serde_named() {
        assert_eq!(serde_json::to_string(&CharSet::Digits).unwrap(), "\"digits\"");
        assert_eq!(
            serde_json::to_string(&CharSet::AllPrintable).unwrap(),
            "\"all_printable\""
        );
        let back: CharSet = serde_json::from_str("\"hex_upper\"").unwrap();
        assert_eq!(back, CharSet::HexUpper);
    }

    #[test]
    fn test_charset_serde_custom_utf8() {
        let set = CharSet::custom_str("abc");
        let json = serde_json::to_string(&set).unwrap();
        assert_eq!(json, r#"{"custom":"abc"}"#);
        assert_eq!(serde_json::from_str::<CharSet>(&json).unwrap(), set);
    }

    #[test]
    fn test_charset_serde_custom_binary() {
        let set = CharSet::custom(vec![0x80, 0xff]);
        let json = serde_json::to_string(&set).unwrap();
        assert_eq!(json, r#"{"custom":"$HEX[80ff]"}"#);
        assert_eq!(serde_json::from_str::<CharSet>(&json).unwrap(), set);
    }

    #[test]
    fn test_charset_serde_custom_hex_lookalike() {
        let set = CharSet::custom(b"$HEX[6162]".to_vec());
        let json = serde_json::to_string(&set).unwrap();
        assert_eq!(json, r#"{"custom":"$HEX[244845585b3631325d]"}"#);
        assert_eq!(serde_json::from_str::<CharSet>(&json).unwrap(), set);
    }

    #[test]
    fn test_charset_serde_dedups() {
        let set: CharSet = serde_json::from_str(r#"{"custom":"aab"}"#).unwrap();
        assert_eq!(set, CharSet::custom_str("ab"));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn test_charset_iter() {
        // make sure we iterate over correct set
        let v: Vec<_> = CharSet::Upper.iter().collect();
        assert_eq!(v, ALPH_UPPER.as_bytes().to_vec());
        let v: Vec<_> = CharSet::Lower.iter().collect();
        assert_eq!(v, ALPH_LOWER.as_bytes().to_vec());
        let v: Vec<_> = CharSet::AllPrintable.iter().collect();
        assert_eq!(v, ALPH_ALLPRINTABLE.as_bytes().to_vec());

        // cartesian product
        let mut it = CharSet::Upper.iter();
        assert_eq!(it.next(), Some(b'A'));
        assert_eq!(it.next(), Some(b'B'));
        assert_eq!(it.next(), Some(b'C'));
        assert_eq!(it.next(), Some(b'D'));
        assert_eq!(it.next(), Some(b'E'));
        // and reverse iteration
        let mut it = it.rev();
        assert_eq!(it.next(), Some(b'Z'));
        assert_eq!(it.next(), Some(b'Y'));
        assert_eq!(it.next(), Some(b'X'));
        // remaining elements
        let rem: Vec<_> = it.collect();
        assert_eq!(rem.len(), 26 - 5 - 3)
    }

    #[test]
    fn test_charset_cartesian_iter() {
        let v = vec![CharSet::Upper, CharSet::Upper];
        // cartesian product
        let mut it = v.iter().map(|y| y.iter()).multi_cartesian_product();
        assert_eq!(it.next(), Some(b"AA".to_vec()));
        assert_eq!(it.next(), Some(b"AB".to_vec()));
        assert_eq!(it.next(), Some(b"AC".to_vec()));
        assert_eq!(it.next(), Some(b"AD".to_vec()));
        assert_eq!(it.next(), Some(b"AE".to_vec()));
        // ...
        assert_eq!(it.last(), Some(b"ZZ".to_vec()));
    }
}
