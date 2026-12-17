//! A compact set of `u32` indices stored as inclusive ranges.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A set of `u32` indices, stored as sorted, coalesced inclusive ranges.
///
/// Ranges are kept sorted by start, never overlap and are never adjacent
/// (`(0, 4)` and `(5, 9)` are stored as `(0, 9)`), so two sets with the same
/// elements always have the same ranges and compare equal.
///
/// The set serializes as a list of `[start, end]` inclusive pairs, the same
/// shape [`WordListSpace`](crate::WordListSpace) uses for its `indices`.
/// Deserialization accepts pairs in any order, merges overlapping or adjacent
/// ones, and rejects a pair whose start is greater than its end.
///
/// ```
/// use pwspaces::IndexSet;
///
/// let a = IndexSet::from_ranges(&[(0, 9), (20, 29)])?;
/// let b = IndexSet::from_ranges(&[(5, 24)])?;
/// assert_eq!(a.union(&b).ranges(), vec![(0, 29)]);
/// assert_eq!(a.intersection(&b).ranges(), vec![(5, 9), (20, 24)]);
/// assert_eq!(a.difference(&b).ranges(), vec![(0, 4), (25, 29)]);
/// assert_eq!(a.complement(40).ranges(), vec![(10, 19), (30, 39)]);
/// assert_eq!(a.len(), 20);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct IndexSet {
    /// sorted, non-overlapping, non-adjacent inclusive ranges
    ranges: Vec<(u32, u32)>,
}

fn check_range(start: u32, end: u32) -> anyhow::Result<()> {
    if start > end {
        anyhow::bail!("invalid index range {start}..={end}: start is greater than end");
    }
    Ok(())
}

/// Number of indices in the inclusive range `(start, end)`.
fn range_len((start, end): (u32, u32)) -> u64 {
    u64::from(end) - u64::from(start) + 1
}

impl IndexSet {
    /// Create a new empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a set from `(start, end)` inclusive pairs.
    ///
    /// The pairs may come in any order; overlapping and adjacent pairs are
    /// merged. A pair whose start is greater than its end is an error.
    pub fn from_ranges(ranges: &[(u32, u32)]) -> anyhow::Result<Self> {
        for &(start, end) in ranges {
            check_range(start, end)?;
        }
        Ok(Self::from_valid_ranges(ranges.to_vec()))
    }

    /// Normalise ranges already known to satisfy `start <= end`.
    fn from_valid_ranges(mut ranges: Vec<(u32, u32)>) -> Self {
        ranges.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            match out.last_mut() {
                // u64 so that a range ending at u32::MAX does not overflow
                Some(last) if u64::from(start) <= u64::from(last.1) + 1 => {
                    last.1 = last.1.max(end);
                }
                _ => out.push((start, end)),
            }
        }
        IndexSet { ranges: out }
    }

    /// Add the inclusive range `start..=end` to the set, merging it with any
    /// overlapping or adjacent ranges. A start greater than the end is an
    /// error and leaves the set unchanged.
    pub fn insert_range(&mut self, start: u32, end: u32) -> anyhow::Result<()> {
        check_range(start, end)?;
        // First range that ends at or after `start - 1`: it touches or follows
        // the new range.
        let first = self
            .ranges
            .partition_point(|&(_, e)| u64::from(e) + 1 < u64::from(start));
        // One past the last range that starts at or before `end + 1`.
        let last = self
            .ranges
            .partition_point(|&(s, _)| u64::from(s) <= u64::from(end) + 1);
        let (mut new_start, mut new_end) = (start, end);
        if first < last {
            new_start = new_start.min(self.ranges[first].0);
            new_end = new_end.max(self.ranges[last - 1].1);
        }
        self.ranges
            .splice(first..last, std::iter::once((new_start, new_end)));
        Ok(())
    }

    /// The set as sorted, non-overlapping, non-adjacent `(start, end)`
    /// inclusive pairs.
    pub fn ranges(&self) -> Vec<(u32, u32)> {
        self.ranges.clone()
    }

    /// The number of indices in the set.
    ///
    /// This is a `u64` because a set covering every `u32` holds 2^32 indices.
    pub fn len(&self) -> u64 {
        self.ranges.iter().copied().map(range_len).sum()
    }

    /// Whether the set contains no indices.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Whether the set contains `index`. Runs in `O(log n)` in the number of
    /// ranges.
    pub fn contains(&self, index: u32) -> bool {
        let i = self.ranges.partition_point(|&(_, end)| end < index);
        self.ranges.get(i).is_some_and(|&(start, _)| start <= index)
    }

    /// The largest index in the set, if any.
    pub fn max(&self) -> Option<u32> {
        self.ranges.last().map(|&(_, end)| end)
    }

    /// The indices in either set.
    pub fn union(&self, other: &Self) -> Self {
        let mut all = Vec::with_capacity(self.ranges.len() + other.ranges.len());
        all.extend_from_slice(&self.ranges);
        all.extend_from_slice(&other.ranges);
        Self::from_valid_ranges(all)
    }

    /// The indices in both sets.
    pub fn intersection(&self, other: &Self) -> Self {
        let (a, b) = (&self.ranges, &other.ranges);
        let (mut i, mut j) = (0, 0);
        let mut out = Vec::new();
        while i < a.len() && j < b.len() {
            let start = a[i].0.max(b[j].0);
            let end = a[i].1.min(b[j].1);
            if start <= end {
                out.push((start, end));
            }
            // advance whichever range ends first
            if a[i].1 < b[j].1 {
                i += 1;
            } else {
                j += 1;
            }
        }
        // pieces of sorted, non-adjacent inputs are already sorted and
        // non-adjacent
        IndexSet { ranges: out }
    }

    /// The indices in `self` that are not in `other`.
    pub fn difference(&self, other: &Self) -> Self {
        self.intersection(&other.complement(1u64 << 32))
    }

    /// The indices in `0..universe_len` that are not in `self`.
    ///
    /// Indices of `self` at or beyond `universe_len` are ignored. A universe
    /// larger than 2^32 is treated as 2^32, since indices are `u32`.
    pub fn complement(&self, universe_len: u64) -> Self {
        if universe_len == 0 {
            return Self::new();
        }
        let upper = (universe_len - 1).min(u64::from(u32::MAX));
        let mut out = Vec::new();
        // first index not yet covered by a range of self
        let mut next: u64 = 0;
        for &(start, end) in &self.ranges {
            let start = u64::from(start);
            if start > upper {
                break;
            }
            if start > next {
                out.push((next as u32, (start - 1) as u32));
            }
            next = u64::from(end) + 1;
        }
        if next <= upper {
            out.push((next as u32, upper as u32));
        }
        IndexSet { ranges: out }
    }

    /// Remove the `size` lowest indices from this set and return them as a new
    /// set. If the set holds fewer than `size` indices, all of them are moved.
    pub(crate) fn split_off(&mut self, size: u64) -> IndexSet {
        let mut remaining = size;
        let mut taken = Vec::new();
        let mut whole = 0;
        for range in self.ranges.iter_mut() {
            if remaining == 0 {
                break;
            }
            let len = range_len(*range);
            if len <= remaining {
                // take the whole range
                taken.push(*range);
                remaining -= len;
                whole += 1;
            } else {
                // take the first `remaining` indices; `remaining < len` keeps
                // `cut` below `range.1`, so `cut + 1` cannot overflow
                let cut = range.0 + (remaining - 1) as u32;
                taken.push((range.0, cut));
                range.0 = cut + 1;
                remaining = 0;
            }
        }
        self.ranges.drain(..whole);
        IndexSet { ranges: taken }
    }
}

impl Serialize for IndexSet {
    /// Serializes as `[[start,end],..]` inclusive pairs.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.ranges.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for IndexSet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ranges = Vec::<(u32, u32)>::deserialize(deserializer)?;
        IndexSet::from_ranges(&ranges).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use std::collections::BTreeSet;

    fn set(ranges: &[(u32, u32)]) -> IndexSet {
        IndexSet::from_ranges(ranges).unwrap()
    }

    /// Ranges are sorted, non-overlapping and non-adjacent.
    fn assert_normalised(s: &IndexSet) {
        for &(start, end) in &s.ranges {
            assert!(start <= end, "{s:?}");
        }
        for w in s.ranges.windows(2) {
            assert!(u64::from(w[0].1) + 1 < u64::from(w[1].0), "{s:?}");
        }
    }

    fn to_btree(s: &IndexSet) -> BTreeSet<u32> {
        s.ranges.iter().flat_map(|&(a, b)| a..=b).collect()
    }

    /// Deterministic xorshift64 generator for the brute-force tests.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Random set over `0..universe`, built incrementally.
    fn random_set(rng: &mut XorShift, universe: u32) -> IndexSet {
        let mut s = IndexSet::new();
        for _ in 0..rng.below(6) {
            let a = rng.below(u64::from(universe)) as u32;
            let b = rng.below(u64::from(universe)) as u32;
            s.insert_range(a.min(b), a.max(b)).unwrap();
            assert_normalised(&s);
        }
        s
    }

    #[test]
    fn test_insert() {
        let mut a = IndexSet::new();
        assert_eq!(a.len(), 0);
        a.insert_range(0, 99).unwrap();
        assert_eq!(a.len(), 100);
        a.insert_range(100, 100).unwrap();
        assert_eq!(a.len(), 101);
        assert_eq!(a.ranges(), vec![(0, 100)]);

        // 100 was already added
        a.insert_range(100, 199).unwrap();
        assert_eq!(a.len(), 200);

        a.insert_range(1001, 1100).unwrap();
        assert_eq!(a.len(), 300);
        assert_eq!(a.ranges(), vec![(0, 199), (1001, 1100)]);

        // bridging insert merges both neighbours
        a.insert_range(200, 1000).unwrap();
        assert_eq!(a.ranges(), vec![(0, 1100)]);

        assert!(a.insert_range(5, 4).is_err());
        assert_eq!(a.ranges(), vec![(0, 1100)]);
    }

    #[test]
    fn test_from_ranges_merges_and_validates() {
        let s = set(&[(50, 60), (0, 9), (5, 12), (13, 13), (61, 61), (70, 80)]);
        assert_eq!(s.ranges(), vec![(0, 13), (50, 61), (70, 80)]);
        assert!(IndexSet::from_ranges(&[(0, 1), (3, 2)]).is_err());
        assert!(set(&[]).is_empty());
    }

    #[test]
    fn test_split_off() {
        let mut a = set(&[(0, 99)]);
        for n in 0..=99 {
            let mut aa = a.clone();
            let b = aa.split_off(n);
            assert_eq!(aa.len(), 100 - n);
            assert_eq!(b.len(), n);
            assert_eq!(aa.union(&b), a);
        }

        a = set(&[(0, 49), (51, 100)]);
        assert_eq!(a.len(), 100);
        for n in 0..=99 {
            let mut aa = a.clone();
            let b = aa.split_off(n);
            assert_eq!(aa.len(), 100 - n);
            assert_eq!(b.len(), n);
            assert!(b.intersection(&aa).is_empty());
            assert_eq!(aa.union(&b), a);
            assert_normalised(&aa);
            assert_normalised(&b);
        }

        // more than available takes everything
        let mut aa = a.clone();
        assert_eq!(aa.split_off(1000), a);
        assert!(aa.is_empty());
    }

    #[test]
    fn test_split_off_large() {
        let mut a = set(&[(0, u32::MAX)]);
        let b = a.split_off(1u64 << 32);
        assert!(a.is_empty());
        assert_eq!(b.len(), 1u64 << 32);

        let mut a = set(&[(0, u32::MAX)]);
        let b = a.split_off(u64::from(u32::MAX));
        assert_eq!(b.ranges(), vec![(0, u32::MAX - 1)]);
        assert_eq!(a.ranges(), vec![(u32::MAX, u32::MAX)]);
    }

    #[test]
    fn test_contains_and_max() {
        let s = set(&[(2, 4), (10, 10), (20, 30)]);
        let expected: BTreeSet<u32> = [2, 3, 4, 10]
            .into_iter()
            .chain(20..=30)
            .collect::<BTreeSet<_>>();
        for i in 0..40 {
            assert_eq!(s.contains(i), expected.contains(&i), "{i}");
        }
        assert_eq!(s.max(), Some(30));
        assert_eq!(IndexSet::new().max(), None);
        assert!(!IndexSet::new().contains(0));
    }

    #[test]
    fn test_complement_of_kept_is_removed() {
        // keep some ranges of a 100-element universe, build the removed part
        // by hand, and check that complement recovers it
        let len = 100u64;
        let kept = set(&[(0, 9), (20, 20), (40, 59), (90, 99)]);
        let removed = set(&[(10, 19), (21, 39), (60, 89)]);
        assert_eq!(kept.complement(len), removed);
        assert_eq!(removed.complement(len), kept);
        assert_eq!(kept.len() + removed.len(), len);
        assert!(kept.intersection(&removed).is_empty());
        assert_eq!(kept.union(&removed), set(&[(0, 99)]));
    }

    #[test]
    fn test_empty_sets() {
        let e = IndexSet::new();
        let s = set(&[(3, 7)]);
        assert!(e.is_empty());
        assert_eq!(e.len(), 0);
        assert_eq!(e.union(&e), e);
        assert_eq!(e.union(&s), s);
        assert_eq!(s.union(&e), s);
        assert_eq!(e.intersection(&s), e);
        assert_eq!(s.intersection(&e), e);
        assert_eq!(s.difference(&e), s);
        assert_eq!(e.difference(&s), e);
        assert_eq!(e.complement(5), set(&[(0, 4)]));
        assert_eq!(e.complement(0), e);
        assert_eq!(s.complement(0), e);
        assert_eq!(e.complement(1u64 << 32), set(&[(0, u32::MAX)]));
    }

    #[test]
    fn test_u32_max_edges() {
        let full = set(&[(0, u32::MAX)]);
        assert_eq!(full.len(), 1u64 << 32);
        assert!(full.contains(u32::MAX));
        assert_eq!(full.max(), Some(u32::MAX));
        assert!(full.complement(1u64 << 32).is_empty());
        assert!(full.complement(u64::MAX).is_empty());

        let top = set(&[(u32::MAX - 1, u32::MAX)]);
        assert_eq!(top.len(), 2);
        assert_eq!(top.complement(1u64 << 32), set(&[(0, u32::MAX - 2)]));
        assert_eq!(top.complement(10), set(&[(0, 9)]));

        // adjacency merge at the top end
        let mut s = set(&[(u32::MAX, u32::MAX), (0, 0)]);
        s.insert_range(u32::MAX - 5, u32::MAX - 1).unwrap();
        assert_eq!(s.ranges(), vec![(0, 0), (u32::MAX - 5, u32::MAX)]);
        s.insert_range(u32::MAX, u32::MAX).unwrap();
        assert_eq!(s.ranges(), vec![(0, 0), (u32::MAX - 5, u32::MAX)]);
        s.insert_range(1, u32::MAX).unwrap();
        assert_eq!(s, full);
        assert_eq!(
            set(&[(u32::MAX, u32::MAX), (5, u32::MAX)]).ranges(),
            vec![(5, u32::MAX)]
        );

        assert_eq!(
            full.difference(&top),
            set(&[(0, u32::MAX - 2)]),
            "difference at the top end"
        );
        assert!(full.difference(&full).is_empty());
        assert_eq!(full.intersection(&top), top);
    }

    #[test]
    fn test_brute_force_against_btreeset() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        const UNIVERSE: u32 = 64;
        for _ in 0..5000 {
            let a = random_set(&mut rng, UNIVERSE);
            let b = random_set(&mut rng, UNIVERSE);
            let (sa, sb) = (to_btree(&a), to_btree(&b));
            assert_eq!(a.len(), sa.len() as u64);

            let u = a.union(&b);
            let i = a.intersection(&b);
            let d = a.difference(&b);
            let universe_len = rng.below(u64::from(UNIVERSE) + 8);
            let c = a.complement(universe_len);
            for s in [&u, &i, &d, &c] {
                assert_normalised(s);
            }
            assert_eq!(to_btree(&u), &sa | &sb);
            assert_eq!(to_btree(&i), &sa & &sb);
            assert_eq!(to_btree(&d), &sa - &sb);
            let expected_c: BTreeSet<u32> = (0..universe_len as u32)
                .filter(|x| !sa.contains(x))
                .collect();
            assert_eq!(to_btree(&c), expected_c);

            // from_ranges on shuffled, overlapping pieces gives the same set
            let mut pieces = a.ranges();
            pieces.extend(b.ranges());
            pieces.reverse();
            assert_eq!(set(&pieces), u);

            for x in 0..UNIVERSE + 2 {
                assert_eq!(a.contains(x), sa.contains(&x));
            }
            assert_eq!(a.max(), sa.last().copied());
            assert_eq!(a.is_empty(), sa.is_empty());
        }
    }

    #[test]
    fn test_serde_roundtrip() {
        let s = set(&[(1, 2), (4, 4), (u32::MAX, u32::MAX)]);
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, "[[1,2],[4,4],[4294967295,4294967295]]");
        let back: IndexSet = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);

        let empty: IndexSet = serde_json::from_str("[]").unwrap();
        assert!(empty.is_empty());
        assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");

        // deserialization coalesces and validates
        let merged: IndexSet = serde_json::from_str("[[5,9],[0,4],[2,3]]").unwrap();
        assert_eq!(merged.ranges(), vec![(0, 9)]);
        assert!(serde_json::from_str::<IndexSet>("[[3,2]]").is_err());
    }
}
