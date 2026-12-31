use crate::{
    CandidateSpace, ConcreteSpace, InlineWordListSpace, PasswordCandidate, split_size,
    wordlist::{WordList, WordListRangeIter},
};
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::PathBuf;
use uuid::Uuid;

use super::IndexSet;

/// A password candidate space based on a wordlist.
///
/// The space is a set of indices into an on-disk [`WordList`]; the words
/// themselves stay on disk.
#[derive(Clone, Debug)]
pub struct WordListSpace {
    /// the wordlist this space is based on
    wordlist: WordList,
    /// a set of word indices in the wordlist this space represents
    indices: IndexSet,
}

impl Serialize for WordListSpace {
    /// Serializes as `{"wordlist_path": "...", "wordlist_id": "..."}` plus
    /// `"indices": [[start,end],..]` when the space does not cover the whole
    /// wordlist. The words are referenced, not embedded.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let path = self
            .wordlist
            .basedir()
            .to_str()
            .ok_or_else(|| serde::ser::Error::custom("wordlist path is not valid UTF-8"))?;
        let full = self.len() == Decimal::from(self.wordlist.len() as u64);
        let mut state = serializer.serialize_struct("WordListSpace", if full { 2 } else { 3 })?;
        state.serialize_field("wordlist_path", path)?;
        state.serialize_field("wordlist_id", &self.wordlist_id())?;
        if !full {
            state.serialize_field("indices", &self.index_ranges())?;
        }
        state.end()
    }
}

/// Deserialize an optional field that may be left out but not be `null`.
fn non_null<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for WordListSpace {
    /// Loads the wordlist and checks that it is the one the space was written
    /// for. `wordlist_id` may be missing, and then any list at the path is
    /// accepted. Unknown fields are rejected: a misspelt `indices` would
    /// otherwise turn a part of the wordlist into all of it.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Helper {
            wordlist_path: PathBuf,
            #[serde(default, deserialize_with = "non_null")]
            wordlist_id: Option<Uuid>,
            #[serde(default, deserialize_with = "non_null")]
            indices: Option<Vec<(u32, u32)>>,
        }
        // `{:#}` keeps the causes, such as the file that is missing.
        let custom = |e: anyhow::Error| serde::de::Error::custom(format!("{e:#}"));
        let helper = Helper::deserialize(deserializer)?;
        let wordlist = WordList::load(helper.wordlist_path).map_err(custom)?;
        if let Some(expected) = helper.wordlist_id
            && expected != wordlist.wordlist_id()
        {
            return Err(serde::de::Error::custom(format!(
                "{} holds wordlist {}, but the space was written for wordlist {expected}",
                wordlist.basedir().display(),
                wordlist.wordlist_id()
            )));
        }
        match helper.indices {
            None => Ok(WordListSpace::new(wordlist)),
            Some(ranges) => WordListSpace::from_ranges(wordlist, &ranges).map_err(custom),
        }
    }
}

impl WordListSpace {
    /// Create a space covering the whole wordlist.
    pub fn new(wordlist: WordList) -> Self {
        let len = wordlist.len();
        let mut indices = IndexSet::new();
        if len > 0 {
            // a wordlist holds at most u32::MAX words, so the last index fits
            let last = u32::try_from(len - 1).expect("wordlist index exceeds u32");
            indices
                .insert_range(0, last)
                .expect("0..=last is a valid range");
        }
        WordListSpace { wordlist, indices }
    }

    /// Create a space covering only the given `(start, end)` inclusive index
    /// ranges. The ranges may come in any order and may overlap; they are
    /// merged. A range with start greater than end, or reaching past the end
    /// of the wordlist, is an error.
    pub fn from_ranges(wordlist: WordList, ranges: &[(u32, u32)]) -> anyhow::Result<WordListSpace> {
        Self::from_indices(wordlist, IndexSet::from_ranges(ranges)?)
    }

    /// Create a space covering the given indices of the wordlist. Every index
    /// must lie within the wordlist.
    pub fn from_indices(wordlist: WordList, indices: IndexSet) -> anyhow::Result<WordListSpace> {
        let len = wordlist.len();
        if let Some(max) = indices.max()
            && max as usize >= len
        {
            anyhow::bail!("index {max} is outside the wordlist range 0..{len}");
        }
        Ok(WordListSpace { wordlist, indices })
    }

    /// The set of wordlist indices this space covers.
    pub fn indices(&self) -> &IndexSet {
        &self.indices
    }

    /// UUID of the underlying wordlist, assigned at import.
    pub fn wordlist_id(&self) -> Uuid {
        self.wordlist.wordlist_id()
    }

    /// Access the underlying wordlist.
    pub fn wordlist(&self) -> &WordList {
        &self.wordlist
    }

    /// The index ranges as `(start, end)` inclusive pairs.
    pub fn index_ranges(&self) -> Vec<(u32, u32)> {
        self.indices.ranges()
    }

    /// Check whether the space's index set contains the given wordlist index.
    pub fn indices_contain(&self, index: u32) -> bool {
        self.indices.contains(index)
    }

    /// Stream the words of this space in index order.
    ///
    /// Unlike [`iter`](CandidateSpace::iter), this reports errors: call
    /// [`WordListRangeIter::finish`] after iterating to find out whether the
    /// stream was complete.
    pub fn stream(&self) -> anyhow::Result<WordListRangeIter> {
        self.stream_indices(&self.indices.ranges())
    }

    /// Stream the words at the given ascending, inclusive index ranges.
    fn stream_indices(&self, ranges: &[(u32, u32)]) -> anyhow::Result<WordListRangeIter> {
        let ranges = ranges
            .iter()
            .map(|&(start, end)| start as usize..end as usize + 1)
            .collect();
        self.wordlist.stream_ranges(ranges)
    }

    /// Whether the space contains the given word.
    ///
    /// Unlike [`contains`](CandidateSpace::contains), this returns an error if
    /// the wordlist cannot be read, instead of `false`.
    pub fn try_contains(&self, candidate: &[u8]) -> anyhow::Result<bool> {
        let index = self.wordlist.try_find(candidate)?;
        Ok(index.is_some_and(|index| self.indices.contains(index)))
    }

    /// Convert this entire space into an [`InlineWordListSpace`], materialising
    /// all referenced words.
    ///
    /// Fails if the wordlist cannot be read completely.
    pub fn into_inline(self) -> anyhow::Result<InlineWordListSpace> {
        Ok(InlineWordListSpace::new(self.read_words(&self.indices)?))
    }

    /// Split off a self-contained [`InlineWordListSpace`] of at least `size`
    /// words, materialising them. The referenced wordlist is left untouched;
    /// the returned space owns its words.
    ///
    /// If the words cannot be read, an error is returned and `self` is left
    /// unchanged, so no candidates are lost.
    pub fn split_off_inline(&mut self, size: Decimal) -> anyhow::Result<InlineWordListSpace> {
        let indices = self.take_indices(size);
        match self.read_words(&indices) {
            Ok(words) => Ok(InlineWordListSpace::new(words)),
            Err(e) => {
                self.indices = self.indices.union(&indices);
                Err(e)
            }
        }
    }

    /// Read the words at `indices`, in index order.
    fn read_words(&self, indices: &IndexSet) -> anyhow::Result<Vec<PasswordCandidate>> {
        let mut stream = self.stream_indices(&indices.ranges())?;
        let mut words = Vec::with_capacity(usize::try_from(indices.len()).unwrap_or(0));
        words.extend(stream.by_ref());
        stream.finish()?;
        Ok(words)
    }

    /// Remove and return at least `size` indices, honouring the at-least split
    /// contract: round up and take at least one, unless fewer remain.
    fn take_indices(&mut self, size: Decimal) -> IndexSet {
        if self.len() < size {
            let all = self.indices.clone();
            self.indices = IndexSet::new();
            all
        } else {
            let take = split_size(size)
                .to_u64()
                .unwrap_or(u64::MAX)
                .min(self.indices.len());
            self.indices.split_off(take)
        }
    }
}

impl CandidateSpace for WordListSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        // A stream that fails ends for good, so no words are skipped.
        Box::new(self.stream().into_iter().flatten())
    }

    fn get_range(&self, range: std::ops::Range<usize>) -> Option<Vec<PasswordCandidate>> {
        if range.start >= range.end {
            return Some(Vec::new());
        }
        // Translate positions in the space into wordlist indices.
        let mut selected = Vec::new();
        let mut position = 0usize;
        for (start, end) in self.indices.ranges() {
            let len = (end - start) as usize + 1;
            if position >= range.end {
                break;
            }
            let from = range.start.max(position) - position;
            let to = range.end.min(position + len) - position;
            if from < to {
                selected.push((start + from as u32, start + (to - 1) as u32));
            }
            position += len;
        }
        let mut stream = self.stream_indices(&selected).ok()?;
        let words = stream.by_ref().collect();
        stream.finish().ok()?;
        Some(words)
    }

    fn len(&self) -> Decimal {
        Decimal::from(self.indices.len())
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        let indices = self.take_indices(size);
        Box::new(WordListSpace {
            wordlist: self.wordlist.clone(),
            indices,
        })
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        self.try_contains(candidate).unwrap_or(false)
    }

    fn to_concrete(&self) -> ConcreteSpace {
        ConcreteSpace::Wordlist(self.clone())
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn _test_space(n: usize) -> (tempfile::TempDir, WordListSpace) {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("words.txt");
        let contents: String = (0..n).map(|i| format!("w{i}\n")).collect();
        std::fs::write(&src, contents).unwrap();
        let wordlist = WordList::import(&src, dir.path().to_path_buf(), Some(2)).unwrap();
        std::fs::remove_file(&src).unwrap();
        let space = WordListSpace::new(wordlist);
        (dir, space)
    }

    #[test]
    fn test_split_off_at_least() {
        let (_dir, mut space) = _test_space(10);
        let chunk = space.split_off(Decimal::from(3));
        assert_eq!(chunk.len(), Decimal::from(3));
        assert_eq!(space.len(), Decimal::from(7));
        let words: Vec<_> = chunk.iter().collect();
        assert_eq!(words, vec![b"w0".to_vec(), b"w1".to_vec(), b"w2".to_vec()]);
    }

    #[test]
    fn test_split_off_rounds_fractional_size_up() {
        let (_dir, mut space) = _test_space(10);
        let chunk = space.split_off(Decimal::new(25, 1));
        assert_eq!(chunk.len(), Decimal::from(3));
        assert_eq!(space.len(), Decimal::from(7));
    }

    #[test]
    fn test_split_off_zero_size_takes_one() {
        let (_dir, mut space) = _test_space(10);
        let chunk = space.split_off(Decimal::ZERO);
        assert_eq!(chunk.len(), Decimal::from(1));
        assert_eq!(space.len(), Decimal::from(9));
    }

    #[test]
    fn test_split_off_whole_space_when_smaller() {
        let (_dir, mut space) = _test_space(3);
        let chunk = space.split_off(Decimal::from(10));
        assert_eq!(chunk.len(), Decimal::from(3));
        assert!(space.is_empty());

        let chunk = space.split_off(Decimal::from(10));
        assert!(chunk.is_empty());
        assert!(space.is_empty());
    }

    #[test]
    fn test_split_off_covers_space_without_overlap() {
        let (_dir, mut space) = _test_space(10);
        let mut sizes = vec![];
        let mut words = vec![];
        while !space.is_empty() {
            let chunk = space.split_off(Decimal::from(3));
            assert!(!chunk.is_empty());
            sizes.push(chunk.len());
            words.extend(chunk.iter());
        }
        assert_eq!(
            sizes,
            vec![
                Decimal::from(3),
                Decimal::from(3),
                Decimal::from(3),
                Decimal::from(1)
            ]
        );
        assert_eq!(words.len(), 10);
        for (i, word) in words.iter().enumerate() {
            assert_eq!(word, format!("w{i}").as_bytes());
        }
    }

    #[test]
    fn test_from_ranges_validation() {
        let (_dir, space) = _test_space(3);
        let wordlist = space.wordlist().clone();
        assert!(WordListSpace::from_ranges(wordlist.clone(), &[(0, 2)]).is_ok());
        assert!(WordListSpace::from_ranges(wordlist.clone(), &[(0, 3)]).is_err());
        assert!(WordListSpace::from_ranges(wordlist.clone(), &[(2, 1)]).is_err());
        // Empty range set is an empty space, distinct from the full space.
        let empty = WordListSpace::from_ranges(wordlist, &[]).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn test_from_ranges_merges_unsorted_overlapping() {
        let (_dir, space) = _test_space(10);
        let sub =
            WordListSpace::from_ranges(space.wordlist().clone(), &[(6, 8), (0, 2), (1, 3), (4, 4)])
                .unwrap();
        assert_eq!(sub.index_ranges(), vec![(0, 4), (6, 8)]);
        assert_eq!(sub.len(), Decimal::from(8));
    }

    #[test]
    fn test_from_indices() {
        let (_dir, space) = _test_space(10);
        let wl = space.wordlist().clone();
        let idx = IndexSet::from_ranges(&[(7, 9), (0, 1)]).unwrap();
        let sub = WordListSpace::from_indices(wl.clone(), idx.clone()).unwrap();
        assert_eq!(sub.index_ranges(), idx.ranges());
        assert_eq!(sub.indices(), &idx);
        assert!(sub.indices_contain(8));
        assert!(!sub.indices_contain(5));
        assert_eq!(space.indices().ranges(), vec![(0, 9)]);

        // out of range
        let bad = IndexSet::from_ranges(&[(0, 1), (9, 10)]).unwrap();
        assert!(WordListSpace::from_indices(wl.clone(), bad).is_err());
        // empty
        let empty = WordListSpace::from_indices(wl.clone(), IndexSet::new()).unwrap();
        assert!(empty.is_empty());

        // removed part of the wordlist is the complement of the kept part
        let removed = sub.indices().complement(wl.len() as u64);
        assert_eq!(removed.ranges(), vec![(2, 6)]);
        let rest = WordListSpace::from_indices(wl, removed).unwrap();
        assert_eq!(rest.len() + sub.len(), space.len());
    }

    #[test]
    fn test_iter_skips_unselected_indices() {
        let (_dir, space) = _test_space(5);
        let sub = WordListSpace::from_ranges(space.wordlist().clone(), &[(1, 2), (4, 4)]).unwrap();
        let words: Vec<_> = sub.iter().collect();
        assert_eq!(words, vec![b"w1".to_vec(), b"w2".to_vec(), b"w4".to_vec()]);
    }

    #[test]
    fn test_get_range_maps_through_indices() {
        let (_dir, space) = _test_space(5);
        let sub = WordListSpace::from_ranges(space.wordlist().clone(), &[(1, 2), (4, 4)]).unwrap();
        assert_eq!(
            sub.get_range(0..3).unwrap(),
            vec![b"w1".to_vec(), b"w2".to_vec(), b"w4".to_vec()]
        );
        assert_eq!(sub.get_range(1..2).unwrap(), vec![b"w2".to_vec()]);
        assert_eq!(sub.get_range(2..10).unwrap(), vec![b"w4".to_vec()]);
        assert_eq!(sub.get_range(5..10).unwrap(), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn test_wordlist_id_delegates() {
        let (_dir, space) = _test_space(3);
        assert_eq!(space.wordlist_id(), space.wordlist().wordlist_id());
    }

    #[test]
    fn test_into_inline() {
        let (_dir, space) = _test_space(3);
        let inline = space.into_inline().unwrap();
        assert_eq!(
            inline.iter().collect::<Vec<_>>(),
            vec![b"w0".to_vec(), b"w1".to_vec(), b"w2".to_vec()]
        );
    }

    #[test]
    fn test_into_inline_unreadable_list_is_error() {
        let (dir, space) = _test_space(5);
        std::fs::remove_file(dir.path().join("list.txt")).unwrap();
        assert!(space.into_inline().is_err());
    }

    #[test]
    fn test_split_off_inline_keeps_indices_on_error() {
        let (dir, mut space) = _test_space(5);
        std::fs::remove_file(dir.path().join("list.txt")).unwrap();
        assert!(space.split_off_inline(Decimal::from(2)).is_err());
        assert_eq!(space.len(), Decimal::from(5));
        assert_eq!(space.index_ranges(), vec![(0, 4)]);
    }

    #[test]
    fn test_split_off_inline() {
        let (_dir, mut space) = _test_space(5);
        let inline = space.split_off_inline(Decimal::from(2)).unwrap();
        assert_eq!(inline.len(), Decimal::from(2));
        assert_eq!(
            inline.iter().collect::<Vec<_>>(),
            vec![b"w0".to_vec(), b"w1".to_vec()]
        );
        assert_eq!(space.len(), Decimal::from(3));
        assert!(!space.contains(&b"w0".to_vec()));
        assert!(space.contains(&b"w2".to_vec()));
    }

    #[test]
    fn test_serde_full_space_omits_indices() {
        let (dir, space) = _test_space(3);
        let json = serde_json::to_string(&space).unwrap();
        assert!(!json.contains("indices"), "full space: {json}");
        let back: WordListSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), Decimal::from(3));
        assert_eq!(back.index_ranges(), vec![(0, 2)]);
        // Path is the tempdir; keep it alive until here.
        assert_eq!(back.wordlist().basedir(), dir.path());
    }

    #[test]
    fn test_serde_subset_roundtrip() {
        let (_dir, space) = _test_space(5);
        let sub = WordListSpace::from_ranges(space.wordlist().clone(), &[(1, 2), (4, 4)]).unwrap();
        let json = serde_json::to_string(&sub).unwrap();
        assert!(json.contains("indices"), "subset space: {json}");
        let back: WordListSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.index_ranges(), sub.index_ranges());
        assert_eq!(back.len(), Decimal::from(3));
        assert_eq!(
            back.iter().collect::<Vec<_>>(),
            sub.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_serde_rejects_out_of_bounds_indices() {
        let (dir, _space) = _test_space(3);
        let json = format!(
            r#"{{"wordlist_path":{:?},"indices":[[0,99]]}}"#,
            dir.path().to_str().unwrap()
        );
        assert!(serde_json::from_str::<WordListSpace>(&json).is_err());
    }

    #[test]
    fn test_concrete_space_tagged_serde() {
        let (_dir, space) = _test_space(3);
        let concrete = ConcreteSpace::Wordlist(space);
        let json = serde_json::to_string(&concrete).unwrap();
        assert!(json.starts_with(r#"{"type":"wordlist""#), "{json}");
        let back: ConcreteSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), Decimal::from(3));
        let json2 = serde_json::to_string(&back).unwrap();
        assert_eq!(json, json2);
    }

    /// Words w0..w9 with an index entry for every second word; the entries
    /// after the first are gone.
    fn _space_with_cut_index(ranges: &[(u32, u32)]) -> (tempfile::TempDir, WordListSpace) {
        let (dir, space) = _test_space(10);
        std::fs::write(dir.path().join("word_index-2.bin"), [0u8; 8]).unwrap();
        let space = WordListSpace::from_ranges(space.wordlist().clone(), ranges).unwrap();
        (dir, space)
    }

    #[test]
    fn test_iter_ends_at_the_first_error() {
        // w3 needs the second index entry, which cannot be read
        let (_dir, space) = _space_with_cut_index(&[(0, 0), (3, 3), (6, 7)]);
        assert_eq!(space.iter().collect::<Vec<_>>(), vec![b"w0".to_vec()]);
        let mut stream = space.stream().unwrap();
        assert_eq!(stream.by_ref().count(), 1);
        assert!(stream.next().is_none());
        assert!(stream.finish().is_err());
        assert!(space.get_range(0..4).is_none());
        assert_eq!(space.get_range(0..1).unwrap(), vec![b"w0".to_vec()]);
        assert!(space.into_inline().is_err());
    }

    #[test]
    fn test_get_range_matches_iter() {
        let (_dir, space) = _test_space(40);
        let sub = WordListSpace::from_ranges(
            space.wordlist().clone(),
            &[(1, 2), (4, 4), (9, 20), (39, 39)],
        )
        .unwrap();
        let all: Vec<_> = sub.iter().collect();
        assert_eq!(all.len(), 16);
        for start in 0..18 {
            for end in 0..20 {
                let expected = all.get(start..end.min(16)).unwrap_or_default();
                assert_eq!(sub.get_range(start..end).unwrap(), expected);
            }
        }
    }

    #[test]
    fn test_try_contains_reports_errors() {
        let (dir, space) = _test_space(5);
        let sub = WordListSpace::from_ranges(space.wordlist().clone(), &[(1, 2)]).unwrap();
        assert!(sub.try_contains(b"w1").unwrap());
        assert!(!sub.try_contains(b"w3").unwrap());
        std::fs::remove_file(dir.path().join("meta.json")).unwrap();
        assert!(sub.try_contains(b"w1").is_err());
        assert!(!sub.contains(&b"w1".to_vec()));
    }

    #[test]
    fn test_serde_rejects_another_wordlist() {
        let (dir, space) = _test_space(3);
        let sub = WordListSpace::from_ranges(space.wordlist().clone(), &[(0, 1)]).unwrap();
        for saved in [&space, &sub] {
            let json = serde_json::to_string(saved).unwrap();
            assert!(json.contains(&space.wordlist_id().to_string()), "{json}");
            assert!(serde_json::from_str::<WordListSpace>(&json).is_ok());

            let path = dir.path().to_path_buf();
            WordList::import_from_reader(&b"xray\nyankee\nzulu\n"[..], path.clone(), None).unwrap();
            let err = serde_json::from_str::<WordListSpace>(&json).unwrap_err();
            assert!(err.to_string().contains("written for wordlist"), "{err}");

            // without an id any list is accepted
            let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
            value.as_object_mut().unwrap().remove("wordlist_id");
            assert!(serde_json::from_value::<WordListSpace>(value).is_ok());
            WordList::import_from_reader(&b"w0\nw1\nw2\n"[..], path, None).unwrap();
        }
    }

    #[test]
    fn test_serde_rejects_misspelt_and_null_fields() {
        let (dir, _space) = _test_space(3);
        let path = dir.path().to_str().unwrap();
        let load = |extra: &str| {
            let json = format!(r#"{{"type":"wordlist","wordlist_path":{path:?}{extra}}}"#);
            serde_json::from_str::<ConcreteSpace>(&json)
        };
        assert_eq!(load("").unwrap().len(), Decimal::from(3));
        assert_eq!(
            load(r#","indices":[[0,0]]"#).unwrap().len(),
            Decimal::from(1)
        );
        assert!(load(r#","index":[[0,0]]"#).is_err());
        assert!(load(r#","indices":null"#).is_err());
        assert!(load(r#","wordlist_id":null"#).is_err());
    }
}
