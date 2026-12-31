use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate, split_size};
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashSet;

use super::hexbytes;

/// A password candidate space based on an inline wordlist (no file on disk).
///
/// Designed for small wordlists embedded directly in a spec, for example words
/// handed to a worker together with an expanded rule set. The space always
/// represents all words in its list; splitting physically divides it.
///
/// Duplicate words are dropped on construction, keeping the first occurrence,
/// so a space never yields the same candidate twice.
///
/// Serializes as `{"words": ["password", "admin", "$HEX[8090a0]"]}`. Bytes that
/// are not lossless, unambiguous UTF-8 are hex-encoded as `$HEX[..]`, like
/// the bytes of a custom [`CharSet`](crate::CharSet).
#[derive(Debug, Clone)]
pub struct InlineWordListSpace {
    words: Vec<PasswordCandidate>,
}

/// Set equality, as for the other spaces: the order of the words does not
/// matter, although iteration and splitting follow it.
impl PartialEq for InlineWordListSpace {
    fn eq(&self, other: &Self) -> bool {
        // Words are unique, so equally many words that are all in `other` are
        // the same words.
        self.words.len() == other.words.len() && {
            let theirs: HashSet<_> = other.words.iter().collect();
            self.words.iter().all(|word| theirs.contains(word))
        }
    }
}

impl Eq for InlineWordListSpace {}

impl InlineWordListSpace {
    /// Build a space from words, dropping duplicates while keeping the first
    /// occurrence. Inline lists are meant to be small; this uses a hash set
    /// proportional to the number of distinct words.
    pub fn new(words: Vec<PasswordCandidate>) -> Self {
        let mut seen = HashSet::with_capacity(words.len());
        let mut unique = Vec::with_capacity(words.len());
        for word in words {
            if seen.insert(word.clone()) {
                unique.push(word);
            }
        }
        InlineWordListSpace { words: unique }
    }

    pub fn word_count(&self) -> usize {
        self.words.len()
    }
}

impl Serialize for InlineWordListSpace {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let words: Vec<String> = self.words.iter().map(|w| hexbytes::encode(w)).collect();
        let mut state = serializer.serialize_struct("InlineWordListSpace", 1)?;
        state.serialize_field("words", &words)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for InlineWordListSpace {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            words: Vec<String>,
        }
        let helper = Helper::deserialize(deserializer)?;
        // Go through `new` so a deserialized space is de-duplicated exactly like
        // a constructed one. This also catches distinct encodings of the same
        // bytes, such as "a" and "$HEX[61]".
        let words = helper.words.iter().map(|s| hexbytes::decode(s)).collect();
        Ok(InlineWordListSpace::new(words))
    }
}

impl CandidateSpace for InlineWordListSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        Box::new(self.words.iter().cloned())
    }

    fn get_range(&self, range: std::ops::Range<usize>) -> Option<Vec<PasswordCandidate>> {
        let end = range.end.min(self.words.len());
        if range.start >= end {
            return Some(Vec::new());
        }
        Some(self.words[range.start..end].to_vec())
    }

    fn len(&self) -> Decimal {
        Decimal::from(self.words.len() as u64)
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        let take = split_size(size)
            .to_usize()
            .unwrap_or(usize::MAX)
            .min(self.words.len());
        let rest = self.words.split_off(take);
        let chunk = std::mem::replace(&mut self.words, rest);
        Box::new(InlineWordListSpace { words: chunk })
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        self.words.iter().any(|w| w == candidate)
    }

    fn to_concrete(&self) -> ConcreteSpace {
        ConcreteSpace::InlineWordlist(self.clone())
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn _space() -> InlineWordListSpace {
        InlineWordListSpace::new(vec![
            b"password".to_vec(),
            b"admin".to_vec(),
            b"root".to_vec(),
            b"letmein".to_vec(),
            b"qwerty".to_vec(),
        ])
    }

    #[test]
    fn test_new_and_len() {
        let space = _space();
        assert_eq!(space.len(), Decimal::from(5));
        assert_eq!(space.word_count(), 5);
        assert!(InlineWordListSpace::new(Vec::new()).is_empty());
    }

    #[test]
    fn test_iter() {
        let candidates: Vec<_> = _space().iter().collect();
        assert_eq!(
            candidates,
            vec![
                b"password".to_vec(),
                b"admin".to_vec(),
                b"root".to_vec(),
                b"letmein".to_vec(),
                b"qwerty".to_vec()
            ]
        );
    }

    #[test]
    fn test_get_range() {
        let space = _space();
        assert_eq!(
            space.get_range(1..3).unwrap(),
            vec![b"admin".to_vec(), b"root".to_vec()]
        );
        // clamped, not an error
        assert_eq!(space.get_range(3..100).unwrap().len(), 2);
        assert_eq!(space.get_range(10..20).unwrap(), Vec::<Vec<u8>>::new());
        assert_eq!(space.get_range(2..2).unwrap(), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn test_split_off() {
        let mut space = _space();
        let chunk = space.split_off(Decimal::from(2));
        assert_eq!(chunk.len(), Decimal::from(2));
        assert_eq!(
            chunk.iter().collect::<Vec<_>>(),
            vec![b"password".to_vec(), b"admin".to_vec()]
        );
        assert_eq!(space.len(), Decimal::from(3));
        assert_eq!(
            space.iter().collect::<Vec<_>>(),
            vec![b"root".to_vec(), b"letmein".to_vec(), b"qwerty".to_vec()]
        );
    }

    #[test]
    fn test_split_off_larger_than_space() {
        let mut space = InlineWordListSpace::new(vec![b"a".to_vec(), b"b".to_vec()]);
        let chunk = space.split_off(Decimal::from(10));
        assert_eq!(chunk.len(), Decimal::from(2));
        assert!(space.is_empty());
    }

    #[test]
    fn test_split_off_rounds_up_and_makes_progress() {
        let mut space = _space();
        let chunk = space.split_off(Decimal::new(15, 1));
        assert_eq!(chunk.len(), Decimal::from(2));
        assert_eq!(space.len(), Decimal::from(3));

        let mut space = _space();
        let chunk = space.split_off(Decimal::ZERO);
        assert_eq!(chunk.len(), Decimal::from(1));
        assert_eq!(space.len(), Decimal::from(4));
    }

    #[test]
    fn test_new_dedups_first_occurrence() {
        let space = InlineWordListSpace::new(vec![
            b"b".to_vec(),
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"a".to_vec(),
        ]);
        assert_eq!(space.len(), Decimal::from(3));
        assert_eq!(
            space.iter().collect::<Vec<_>>(),
            vec![b"b".to_vec(), b"a".to_vec(), b"c".to_vec()]
        );
    }

    #[test]
    fn test_contains() {
        let space = _space();
        assert!(space.contains(&b"root".to_vec()));
        assert!(!space.contains(&b"missing".to_vec()));
    }

    #[test]
    fn test_serde_plain() {
        let space = InlineWordListSpace::new(vec![b"password".to_vec(), b"admin".to_vec()]);
        let json = serde_json::to_string(&space).unwrap();
        assert_eq!(json, r#"{"words":["password","admin"]}"#);
        assert_eq!(
            serde_json::from_str::<InlineWordListSpace>(&json).unwrap(),
            space
        );
    }

    #[test]
    fn test_serde_nul_word_is_hex() {
        let space = InlineWordListSpace::new(vec![b"pas\x00word".to_vec(), b"ok".to_vec()]);
        let json = serde_json::to_string(&space).unwrap();
        assert!(!json.contains("\\u0000"), "json must not contain \\u0000");
        assert_eq!(json, r#"{"words":["$HEX[70617300776f7264]","ok"]}"#);
        assert_eq!(
            serde_json::from_str::<InlineWordListSpace>(&json).unwrap(),
            space
        );
    }

    #[test]
    fn test_serde_non_utf8_and_hex_lookalike() {
        let space = InlineWordListSpace::new(vec![
            vec![0xff, 0xfe, 0x80],
            b"plain".to_vec(),
            b"$HEX[41]".to_vec(),
            b"$HEX[zz]".to_vec(),
        ]);
        let json = serde_json::to_string(&space).unwrap();
        assert_eq!(
            json,
            r#"{"words":["$HEX[fffe80]","plain","$HEX[244845585b34315d]","$HEX[zz]"]}"#
        );
        assert_eq!(
            serde_json::from_str::<InlineWordListSpace>(&json).unwrap(),
            space
        );
    }

    #[test]
    fn test_serde_dedups_first_occurrence() {
        let space: InlineWordListSpace =
            serde_json::from_str(r#"{"words":["b","a","b","$HEX[61]","c"]}"#).unwrap();
        assert_eq!(space.len(), Decimal::from(3));
        assert_eq!(
            space.iter().collect::<Vec<_>>(),
            vec![b"b".to_vec(), b"a".to_vec(), b"c".to_vec()]
        );
    }

    #[test]
    fn test_to_concrete() {
        let space = InlineWordListSpace::new(vec![b"a".to_vec()]);
        assert!(matches!(
            space.to_concrete(),
            ConcreteSpace::InlineWordlist(_)
        ));
    }

    #[test]
    fn test_equality_is_set_based() {
        let space = |words: &[&str]| {
            InlineWordListSpace::new(words.iter().map(|w| w.as_bytes().to_vec()).collect())
        };
        assert_eq!(space(&["a", "b"]), space(&["b", "a"]));
        assert_eq!(space(&["a", "b", "a"]), space(&["b", "a"]));
        assert_ne!(space(&["a", "b"]), space(&["a", "c"]));
        assert_ne!(space(&["a", "b"]), space(&["a"]));
        assert_eq!(space(&[]), space(&[]));
    }
}
