use crate::{
    CandidateSpace, ConcreteSpace, PasswordCandidate, wordlist::WordList,
};
use derived_deref::{Deref, DerefMut};
use range_set::RangeSet;
use rust_decimal::{Decimal, prelude::ToPrimitive};
use std::ops::RangeInclusive;

#[derive(Deref, DerefMut, Clone)]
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
                newrangeset.insert_range(r.start().clone()..=(r.start() + size as u32 - count - 1));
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
#[derive(Clone)]
pub struct WordListSpace {
    /// the wordlist this space is based on
    wordlist: WordList,
    /// a set of word indices in the wordlist this space represents
    indices: IndexSet,
}

impl CandidateSpace for WordListSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        Box::new(
            self.indices
                .iter()
                .filter_map(|i| self.wordlist.get(i as usize)),
        )
    }

    fn get_range(&self, range: std::ops::Range<usize>) -> Option<Vec<crate::PasswordCandidate>> {
        self.wordlist.load_candidates(range).ok()
    }

    fn len(&self) -> Decimal {
        Decimal::from(self.indices.len())
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        if self.len() < size {
            let ret = self.clone();
            self.indices = IndexSet::new();
            Box::new(ret)
        } else {
            let size = size.to_usize().unwrap_or(usize::MAX);
            let indices = self.indices.split_off(size);
            Box::new(WordListSpace {
                wordlist: self.wordlist.clone(),
                indices,
            })
        }
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        // Provisional linear scan; the v0.4 wordlist lookup replaces this in
        // the wordlist phases.
        self.iter().any(|word| &word == candidate)
    }

    fn to_concrete(&self) -> ConcreteSpace {
        ConcreteSpace::Wordlist(self.clone())
    }
}

#[cfg(test)]
mod test {
    use super::*;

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

        let mut a = IndexSet::new();
        a.insert_range(0..=39);
        a.insert_range(51..=100);
        a.insert_range(40..=49);
        assert_eq!(a.len(), 100);
        for n in 0..=99 {
            let mut aa = a.clone();
            assert_eq!(aa.len(), 100);
            let b = aa.split_off(n);
            assert_eq!(aa.len(), 100 - n);
            assert_eq!(b.len(), n);
        }
    }
}
