use derived_deref::{Deref, DerefMut};
use range_set::RangeSet;
use std::ops::RangeInclusive;
use uuid::Uuid;

#[derive(Deref, DerefMut)]
struct IndexSet(RangeSet<[RangeInclusive<u32>; 1]>);

impl IndexSet {
    pub fn new() -> IndexSet {
        IndexSet(RangeSet::new())
    }
    pub fn len(&self) -> usize {
        // all ranges are inclusive, so we need the +1 for each one
        self.0
            .as_ref()
            .iter()
            .map(|x| *x.end() as usize - *x.start() as usize + 1)
            .sum()
    }
}

/// A password candidate space based on a wordlist.
pub struct WordListSpace {
    /// the ID of the wordlist the space is based on
    wordlist_id: Uuid,
    /// a set of word indices in the wordlist this space represents
    indices: IndexSet,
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
}
