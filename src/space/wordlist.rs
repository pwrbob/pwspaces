use crate::{
    CandidateSpace, ConcreteSpace, InlineWordListSpace, PasswordCandidate, split_size,
    wordlist::WordList,
};
use derived_deref::{Deref, DerefMut};
use range_set::RangeSet;
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use uuid::Uuid;

#[derive(Deref, DerefMut, Clone, Debug)]
struct IndexSet(RangeSet<[RangeInclusive<u32>; 1]>);

impl IndexSet {
    /// create a new empty `IndexSet`
    pub fn new() -> IndexSet {
        IndexSet(RangeSet::new())
    }

    /// the number of indices in the set
    pub fn len(&self) -> usize {
        // all ranges are inclusive, so we need the +1 for each one
        self.0
            .as_ref()
            .iter()
            .map(|x| *x.end() as usize - *x.start() as usize + 1)
            .sum()
    }

    /// Check whether the index set contains `index`.
    ///
    /// The ranges are sorted and disjoint, so this is a binary search.
    pub fn contains(&self, index: u32) -> bool {
        let ranges = self.0.as_ref();
        // first range whose end is not below `index`
        let i = ranges.partition_point(|r| *r.end() < index);
        ranges.get(i).is_some_and(|r| *r.start() <= index)
    }

    /// The index ranges as `(start, end)` inclusive pairs.
    pub fn ranges(&self) -> Vec<(u32, u32)> {
        self.0
            .as_ref()
            .iter()
            .map(|r| (*r.start(), *r.end()))
            .collect()
    }

    /// Build an `IndexSet` from `(start, end)` inclusive pairs.
    pub fn from_ranges(ranges: &[(u32, u32)]) -> IndexSet {
        let mut set = RangeSet::<[RangeInclusive<u32>; 1]>::new();
        for &(start, end) in ranges {
            set.insert_range(start..=end);
        }
        IndexSet(set)
    }

    /// Create a new `IndexSet` containing the given number of indices while removing them from this set.
    pub fn split_off(&mut self, size: usize) -> IndexSet {
        let mut newrangeset = RangeSet::<[RangeInclusive<u32>; 1]>::new();
        let mut count = 0;
        for r in self.0.as_ref().iter() {
            if size as u32 - count == 0 {
                break;
            }
            if r.end() - r.start() + 1 > size as u32 - count {
                // split and remove
                newrangeset.insert_range(*r.start()..=(r.start() + size as u32 - count - 1));
                count += size as u32 - count;
            } else {
                // range is equal or smaller: keep the whole thing
                newrangeset.insert_range(r.clone());
                count += r.end() - r.start() + 1;
            }
        }
        // now remove from ours
        for r in newrangeset.as_ref().iter() {
            self.0.remove_range(r.clone());
        }
        IndexSet(newrangeset)
    }
}

/// A password candidate space based on a wordlist.
///
/// The space is a set of indices into an on-disk [`WordList`]; the words
/// themselves stay on disk. `wordlist_id` is not stored separately: it is the
/// UUID of the underlying wordlist, exposed through [`WordListSpace::wordlist_id`].
#[derive(Clone, Debug)]
pub struct WordListSpace {
    /// the wordlist this space is based on
    wordlist: WordList,
    /// a set of word indices in the wordlist this space represents
    indices: IndexSet,
}

impl Serialize for WordListSpace {
    /// Serializes as `{"wordlist_path": "..."}` plus `"indices": [[start,end],..]`
    /// when the space does not cover the whole wordlist. Word lists larger than
    /// the space are referenced, not embedded.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let path = self
            .wordlist
            .basedir()
            .to_str()
            .ok_or_else(|| serde::ser::Error::custom("wordlist path is not valid UTF-8"))?;
        let full = self.len() == Decimal::from(self.wordlist.len() as u64);
        let mut state = serializer.serialize_struct("WordListSpace", if full { 1 } else { 2 })?;
        state.serialize_field("wordlist_path", path)?;
        if !full {
            state.serialize_field("indices", &self.index_ranges())?;
        }
        state.end()
    }
}

impl<'de> Deserialize<'de> for WordListSpace {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            wordlist_path: PathBuf,
            indices: Option<Vec<(u32, u32)>>,
        }
        let helper = Helper::deserialize(deserializer)?;
        let wordlist = WordList::load(helper.wordlist_path).map_err(serde::de::Error::custom)?;
        match helper.indices {
            None => Ok(WordListSpace::new(wordlist)),
            Some(ranges) => {
                WordListSpace::from_ranges(wordlist, &ranges).map_err(serde::de::Error::custom)
            }
        }
    }
}

impl WordListSpace {
    /// Create a space covering the whole wordlist.
    pub fn new(wordlist: WordList) -> Self {
        let len = wordlist.len();
        let mut indices = IndexSet::new();
        if len > 0 {
            indices.insert_range(0..=(len as u32 - 1));
        }
        WordListSpace { wordlist, indices }
    }

    /// Create a space covering only the given `(start, end)` inclusive index
    /// ranges. Every range must lie within the wordlist.
    pub fn from_ranges(wordlist: WordList, ranges: &[(u32, u32)]) -> anyhow::Result<WordListSpace> {
        let len = wordlist.len();
        for &(start, end) in ranges {
            if start > end || end as usize >= len {
                anyhow::bail!("index range {start}..={end} is outside 0..{len}");
            }
        }
        Ok(WordListSpace {
            wordlist,
            indices: IndexSet::from_ranges(ranges),
        })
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
                for (start, end) in indices.ranges() {
                    self.indices.insert_range(start..=end);
                }
                Err(e)
            }
        }
    }

    /// Read the words at `indices`, in index order.
    fn read_words(&self, indices: &IndexSet) -> anyhow::Result<Vec<PasswordCandidate>> {
        let mut words = Vec::with_capacity(indices.len());
        for (start, end) in indices.ranges() {
            let mut iter = self
                .wordlist
                .stream_candidates(start as usize..end as usize + 1)?;
            words.extend(iter.by_ref());
            iter.finish()?;
        }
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
                .to_usize()
                .unwrap_or(usize::MAX)
                .min(self.indices.len());
            self.indices.split_off(take)
        }
    }
}

impl CandidateSpace for WordListSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        // Stream each contiguous index range from the wordlist without
        // materialising the whole range.
        let ranges = self.indices.ranges();
        Box::new(ranges.into_iter().flat_map(move |(start, end)| {
            self.wordlist
                .stream_candidates(start as usize..end as usize + 1)
                .into_iter()
                .flatten()
        }))
    }

    fn get_range(&self, range: std::ops::Range<usize>) -> Option<Vec<PasswordCandidate>> {
        if range.start >= range.end {
            return Some(Vec::new());
        }
        let mut result = Vec::new();
        let mut position = 0usize;
        for (start, end) in self.indices.ranges() {
            let len = (end - start + 1) as usize;
            if position + len <= range.start {
                position += len;
                continue;
            }
            if position >= range.end {
                break;
            }
            let from = range.start.max(position) - position;
            let to = range.end.min(position + len) - position;
            let words = self
                .wordlist
                .load_candidates(start as usize + from..start as usize + to)
                .ok()?;
            result.extend(words);
            position += len;
        }
        Some(result)
    }

    fn len(&self) -> Decimal {
        Decimal::from(self.indices.len() as u64)
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        let indices = self.take_indices(size);
        Box::new(WordListSpace {
            wordlist: self.wordlist.clone(),
            indices,
        })
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        self.wordlist
            .find(candidate)
            .is_some_and(|index| self.indices.contains(index))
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
    fn test_indexset_insert() {
        let mut a = IndexSet::new();
        assert_eq!(a.len(), 0);
        a.insert_range(0..=99);
        assert_eq!(a.len(), 100);
        a.insert(100);
        assert_eq!(a.len(), 101);

        // 100 was already added
        a.insert_range(100..=199);
        assert_eq!(a.len(), 200);

        a.insert_range(1001..=1100);
        assert_eq!(a.len(), 300);
    }

    #[test]
    fn test_indexset_contains() {
        assert!(!IndexSet::new().contains(0));
        let set = IndexSet::from_ranges(&[(2, 4), (7, 7), (10, 12), (u32::MAX - 1, u32::MAX)]);
        let expected = [2, 3, 4, 7, 10, 11, 12];
        for i in 0..20 {
            assert_eq!(set.contains(i), expected.contains(&i), "index {i}");
        }
        assert!(set.contains(u32::MAX));
        assert!(!set.contains(u32::MAX - 2));
    }

    #[test]
    fn test_indexset_split_off() {
        let mut a = IndexSet::new();
        a.insert_range(0..=99);
        assert_eq!(a.len(), 100);
        for n in 0..=99 {
            let mut aa = a.clone();
            let b = aa.split_off(n);
            assert_eq!(aa.len(), 100 - n);
            assert_eq!(b.len(), n);
        }

        let mut a = IndexSet::new();
        a.insert_range(0..=49);
        a.insert_range(51..=100);
        assert_eq!(a.len(), 100);
        for n in 0..=99 {
            let mut aa = a.clone();
            assert_eq!(aa.len(), 100);
            let b = aa.split_off(n);
            assert_eq!(aa.len(), 100 - n);
            assert_eq!(b.len(), n);
        }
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
}
