use super::charset::CharSet;
use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate, split_size};
use anyhow::anyhow;
use itertools::Itertools;
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::ops::Range;

/// A set of password candidates formed by the Cartesian product of multiple [`CharSet`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartesianSet(Vec<CharSet>);

impl CartesianSet {
    pub fn from(charsets: &[CharSet]) -> CartesianSet {
        CartesianSet(charsets.to_vec())
    }

    /// Number of dimensions (charsets) in the set.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The charsets making up the dimensions of this set.
    pub fn charsets(&self) -> &[CharSet] {
        &self.0
    }

    /// Number of candidates in the product, as a decimal because it can exceed
    /// any integer width (for example 95^10).
    pub fn num_elements(&self) -> Decimal {
        self.0
            .iter()
            .map(|cs| Decimal::from(cs.len() as u64))
            .product()
    }

    pub fn iter(&self) -> impl Iterator<Item = PasswordCandidate> {
        self.0.iter().map(|x| x.iter()).multi_cartesian_product()
    }

    /// Check membership in O(dimensions): the candidate must have one byte per
    /// charset and each byte must belong to the corresponding charset.
    pub fn contains_candidate(&self, candidate: &[u8]) -> bool {
        candidate.len() == self.0.len()
            && candidate
                .iter()
                .zip(self.0.iter())
                .all(|(b, cs)| cs.contains(b))
    }

    /// Construct the candidate at the given linear index in O(dimensions).
    ///
    /// The index is decomposed in mixed-radix order with the last charset
    /// varying fastest, matching the iteration order of [`CartesianSet::iter`].
    /// Bounds are checked in `Decimal`, so this works for spaces larger than
    /// `usize`.
    pub fn candidate_at_index(&self, index: usize) -> Option<PasswordCandidate> {
        if Decimal::from(index as u64) >= self.num_elements() {
            return None;
        }
        let mut result = Vec::with_capacity(self.0.len());
        let mut remaining = index;
        for cs in self.0.iter().rev() {
            let len = cs.len();
            let digit = remaining % len;
            remaining /= len;
            result.push(cs.get_alph_bytes()[digit]);
        }
        result.reverse();
        Some(result)
    }

    /// Smallest chunk of at least `size` that a single proper split can produce.
    ///
    /// A split cuts one charset dimension at a position `k < len`, so the chunk
    /// is `k * rest` where `rest = total / len`. Among the feasible dimensions,
    /// the one with the smallest resulting chunk is chosen, which minimises the
    /// overshoot beyond `size`. Returns `None` when the whole set is not larger
    /// than `size`.
    fn best_split(&self, size: Decimal) -> Option<(Decimal, usize, usize)> {
        let total = self.num_elements();
        if total <= size {
            return None;
        }
        let mut best: Option<(Decimal, usize, usize)> = None;
        for (i, cs) in self.0.iter().enumerate() {
            let len = cs.len();
            if len < 2 {
                continue;
            }
            let rest = total / Decimal::from(len as u64);
            let k = (size / rest)
                .ceil()
                .to_u128()
                .unwrap_or(u128::MAX)
                .min(usize::MAX as u128) as usize;
            if k == 0 || k >= len {
                continue;
            }
            let chunk = Decimal::from(k as u64) * rest;
            if chunk < size {
                continue;
            }
            if best.as_ref().is_none_or(|(b, _, _)| chunk < *b) {
                best = Some((chunk, i, k));
            }
        }
        best
    }

    /// Smallest chunk of at least `size` achievable by a proper split, without
    /// mutating the set. Returns `None` if no proper split exists.
    pub fn min_chunk(&self, size: Decimal) -> Option<Decimal> {
        self.best_split(split_size(size)).map(|(chunk, _, _)| chunk)
    }

    /// Split off at least `size` candidates, leaving the complement in `self`.
    ///
    /// Returns `None` when no proper split exists: the set cannot be cut into a
    /// piece smaller than the whole, so the caller must take everything.
    pub fn split_off(&mut self, size: Decimal) -> Option<CartesianSet> {
        let (_, i, k) = self.best_split(split_size(size))?;
        let head = self.0[i].split_off(k);
        let mut chunk = self.0.clone();
        chunk[i] = head;
        Some(CartesianSet(chunk))
    }

    /// Attempt to merge two sets into one, returning `None` if it is not possible.
    ///
    /// Merging is possible if the sets have the same number of dimensions and
    /// differ in exactly one dimension; the result has the union of the
    /// differing charsets at that position.
    pub fn merge(&self, other: &CartesianSet) -> Option<CartesianSet> {
        if self.0.len() == other.0.len() {
            let mut diff_indices = vec![];
            for (k, (si, sj)) in self.0.iter().zip(other.0.iter()).enumerate() {
                if si != sj {
                    diff_indices.push(k);
                }
            }
            if diff_indices.len() == 1 {
                let k = diff_indices[0];
                let newcharset = self.0[k].union(&other.0[k]);
                let mut ret = self.clone();
                ret.0[k] = newcharset;
                return Some(ret);
            }
        }
        None
    }
}

/// Whether two charsets share at least one byte.
fn charsets_intersect(a: &CharSet, b: &CharSet) -> bool {
    a.get_alph_bytes().iter().any(|x| b.contains(x))
}

/// Whether two Cartesian products share at least one candidate.
///
/// Products of the same arity intersect iff every pair of corresponding
/// charsets intersects.
fn sets_intersect(a: &CartesianSet, b: &CartesianSet) -> bool {
    a.len() == b.len()
        && a.charsets()
            .iter()
            .zip(b.charsets())
            .all(|(x, y)| charsets_intersect(x, y))
}

/// A space of password candidates represented as a union of **pairwise
/// disjoint** Cartesian products.
///
/// - no members: the empty space
/// - one member: a single Cartesian product
/// - several members: a disjoint union
///
/// Because members are disjoint, [`CandidateSpace::len`] is the exact sum of
/// member sizes and iterating never yields a candidate twice. Overlapping
/// members are rejected by the constructors and by deserialization rather than
/// normalised.
#[derive(Debug, Clone)]
pub struct CartesianSpace {
    sets: Vec<CartesianSet>,
}

/// Number of candidates two Cartesian products have in common.
///
/// The intersection of two products of the same arity is the product of the
/// pairwise charset intersections; products of different arity share nothing.
fn intersection_size(a: &CartesianSet, b: &CartesianSet) -> Decimal {
    if a.len() != b.len() {
        return Decimal::ZERO;
    }
    a.charsets()
        .iter()
        .zip(b.charsets())
        .map(|(x, y)| {
            let common = x.get_alph_bytes().iter().filter(|c| y.contains(c)).count();
            Decimal::from(common as u64)
        })
        .product()
}

/// Set equality: order and decomposition do not matter, so
/// A x {0,1} + A x {2,3} equals A x {0,1,2,3}.
///
/// Members of each space are pairwise disjoint, so |self ∩ other| is the sum
/// of the member-wise intersection sizes, and the spaces are equal exactly
/// when that sum equals both lengths.
impl PartialEq for CartesianSpace {
    fn eq(&self, other: &Self) -> bool {
        let len = self.len();
        if len != other.len() {
            return false;
        }
        let common: Decimal = self
            .sets
            .iter()
            .flat_map(|a| other.sets.iter().map(move |b| intersection_size(a, b)))
            .sum();
        common == len
    }
}

impl Eq for CartesianSpace {}

impl Serialize for CartesianSpace {
    /// Serializes as `{"sets": [[charset, ..], ..]}`.
    ///
    /// The empty space is `{"sets": []}`; a zero-dimension set, which contains
    /// the single empty candidate, is `{"sets": [[]]}`.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let sets: Vec<Vec<CharSet>> = self
            .sets
            .iter()
            .map(|set| set.charsets().to_vec())
            .collect();
        let mut state = serializer.serialize_struct("CartesianSpace", 1)?;
        state.serialize_field("sets", &sets)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for CartesianSpace {
    /// Accepts `{"sets": []}` as the empty space. Sets without candidates are
    /// dropped, and overlapping sets are rejected.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            sets: Vec<Vec<CharSet>>,
        }
        let helper = Helper::deserialize(deserializer)?;
        let sets: Vec<CartesianSet> = helper.sets.iter().map(|s| CartesianSet::from(s)).collect();
        CartesianSpace::from_sets(&sets).map_err(de::Error::custom)
    }
}

impl CartesianSpace {
    /// The empty space.
    pub fn empty() -> CartesianSpace {
        CartesianSpace { sets: Vec::new() }
    }

    /// A space containing a single product of the given charsets.
    pub fn from_charsets(charsets: &[CharSet]) -> CartesianSpace {
        let set = CartesianSet::from(charsets);
        if set.num_elements() == Decimal::ZERO {
            Self::empty()
        } else {
            CartesianSpace { sets: vec![set] }
        }
    }

    /// Build a space from Cartesian products, which must have the same number
    /// of dimensions and must not overlap.
    ///
    /// Products with no candidates contribute nothing and are dropped.
    pub fn from_sets(sets: &[CartesianSet]) -> anyhow::Result<CartesianSpace> {
        if let Some(first) = sets.first() {
            for set in sets {
                if set.len() != first.len() {
                    return Err(anyhow!("given sets don't all have the same length!"));
                }
            }
        }
        let members: Vec<CartesianSet> = sets
            .iter()
            .filter(|set| set.num_elements() > Decimal::ZERO)
            .cloned()
            .collect();
        for i in 0..members.len() {
            for j in i + 1..members.len() {
                if sets_intersect(&members[i], &members[j]) {
                    return Err(anyhow!(
                        "cartesian union members must be disjoint, found an overlap"
                    ));
                }
            }
        }
        Ok(CartesianSpace { sets: members })
    }

    /// The disjoint Cartesian products making up this space.
    pub fn sets(&self) -> &[CartesianSet] {
        &self.sets
    }

    /// Consume the space and return its members.
    pub fn into_sets(self) -> Vec<CartesianSet> {
        self.sets
    }

    /// Whether the space consists of exactly one Cartesian product.
    pub fn is_single(&self) -> bool {
        self.sets.len() == 1
    }

    /// Check membership in O(members x dimensions) without allocating.
    pub fn contains_candidate(&self, candidate: &[u8]) -> bool {
        self.sets
            .iter()
            .any(|set| set.contains_candidate(candidate))
    }

    /// Iterate over all candidates of all members.
    pub fn iter_candidates(&self) -> impl Iterator<Item = PasswordCandidate> + '_ {
        self.sets.iter().flat_map(|set| set.iter())
    }

    /// Merge members that can be represented as a single product.
    ///
    /// Replacing two members that differ in exactly one dimension by their
    /// union preserves disjointness of the whole space.
    pub fn simplify(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            'outer: for i in 0..self.sets.len().saturating_sub(1) {
                for j in i + 1..self.sets.len() {
                    if let Some(merged) = self.sets[i].merge(&self.sets[j]) {
                        self.sets[i] = merged;
                        self.sets.remove(j);
                        changed = true;
                        break 'outer;
                    }
                }
            }
        }
    }
}

impl CandidateSpace for CartesianSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        Box::new(self.iter_candidates())
    }

    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>> {
        if range.start >= range.end {
            return Some(Vec::new());
        }
        let start = Decimal::from(range.start as u64);
        let end = Decimal::from(range.end as u64);
        let mut result = Vec::new();
        let mut offset = Decimal::ZERO;
        for set in &self.sets {
            let len = set.num_elements();
            let member_end = offset + len;
            if member_end <= start {
                offset = member_end;
                continue;
            }
            if offset >= end {
                break;
            }
            let from = start.max(offset) - offset;
            let to = end.min(member_end) - offset;
            // `from` and `to` are bounded by the requested range, hence usize.
            for i in from.to_usize().unwrap_or(0)..to.to_usize().unwrap_or(0) {
                result.push(set.candidate_at_index(i)?);
            }
            offset = member_end;
        }
        Some(result)
    }

    fn len(&self) -> Decimal {
        self.sets.iter().map(|set| set.num_elements()).sum()
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        let need = split_size(size);
        let total = self.len();
        if total == Decimal::ZERO {
            return Box::new(CartesianSpace::empty());
        }
        if total <= need {
            let all = self.clone();
            self.sets.clear();
            return Box::new(all);
        }
        // Pick the member yielding the smallest chunk of at least `need`; ties
        // keep the earlier member.
        let mut best: Option<(Decimal, usize)> = None;
        for (idx, set) in self.sets.iter().enumerate() {
            let len = set.num_elements();
            if len < need {
                continue;
            }
            let chunk = if len == need {
                len
            } else {
                set.min_chunk(need).unwrap_or(len)
            };
            if best.as_ref().is_none_or(|(b, _)| chunk < *b) {
                best = Some((chunk, idx));
            }
        }
        let Some((_, idx)) = best else {
            // No member reaches `need` on its own; hand over everything.
            let all = self.clone();
            self.sets.clear();
            return Box::new(all);
        };
        let mut set = self.sets.remove(idx);
        let len = set.num_elements();
        let chunk = if len == need {
            set
        } else {
            match set.split_off(need) {
                Some(part) => {
                    self.sets.insert(idx, set);
                    part
                }
                None => set,
            }
        };
        Box::new(CartesianSpace { sets: vec![chunk] })
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        self.sets
            .iter()
            .any(|set| set.contains_candidate(candidate))
    }

    fn to_concrete(&self) -> ConcreteSpace {
        ConcreteSpace::Cartesian(self.clone())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::space::charset::ALPH_UPPER;

    fn set(charsets: &[CharSet]) -> CartesianSet {
        CartesianSet::from(charsets)
    }

    #[test]
    fn test_from() {
        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper]);
        assert_eq!(s1.sets(), &[set(&[CharSet::Upper])]);
        assert!(s1.is_single());

        let s2 = CartesianSpace::from_sets(&[
            set(&[CharSet::Upper, CharSet::Upper]),
            set(&[CharSet::Lower, CharSet::Lower]),
        ])
        .unwrap();
        assert_eq!(
            s2.sets(),
            &[
                set(&[CharSet::Upper, CharSet::Upper]),
                set(&[CharSet::Lower, CharSet::Lower]),
            ]
        );
        assert!(!s2.is_single());

        // overlapping members are rejected instead of normalised
        assert!(
            CartesianSpace::from_sets(&[
                set(&[CharSet::Upper, CharSet::Upper]),
                set(&[CharSet::Upper, CharSet::Upper]),
            ])
            .is_err()
        );
    }

    #[test]
    fn test_cartesianset_equality() {
        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper]);
        let s2 = CartesianSpace::from_charsets(&[CharSet::custom_str(ALPH_UPPER)]);
        assert_eq!(s1, s2);

        // one CartesianSet is a single-member space
        let s1 = CartesianSpace::from_sets(&[set(&[CharSet::Upper, CharSet::Upper])]).unwrap();
        assert!(s1.is_single());
    }

    #[test]
    fn test_cartesianunion_equality_basic() {
        let s2 = CartesianSpace::from_sets(&[
            set(&[CharSet::Digits, CharSet::Lower]),
            set(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();
        assert!(!s2.is_single());
        assert_eq!(
            s2,
            CartesianSpace::from_sets(&[
                set(&[CharSet::Digits, CharSet::Lower]),
                set(&[CharSet::Upper, CharSet::Upper]),
            ])
            .unwrap()
        );
    }

    #[test]
    fn test_cartesianunion_equality_is_set_based() {
        let cs = CharSet::custom_str;
        let a = cs("ab");

        // the example from the PartialEq documentation
        let split =
            CartesianSpace::from_sets(&[set(&[a.clone(), cs("01")]), set(&[a.clone(), cs("23")])])
                .unwrap();
        let whole = CartesianSpace::from_charsets(&[a.clone(), cs("0123")]);
        assert_eq!(split, whole);
        assert_eq!(whole, split);

        // a decomposition that does not merge member by member
        let pieces = CartesianSpace::from_sets(&[
            set(&[cs("ab"), cs("x")]),
            set(&[cs("a"), cs("y")]),
            set(&[cs("b"), cs("y")]),
        ])
        .unwrap();
        let square = CartesianSpace::from_charsets(&[cs("ab"), cs("xy")]);
        assert_eq!(pieces, square);

        // same size, different candidates
        let tall = CartesianSpace::from_charsets(&[cs("a"), cs("xy")]);
        let wide = CartesianSpace::from_charsets(&[cs("ab"), cs("x")]);
        assert_ne!(tall, wide);

        // different arity, same size
        assert_ne!(
            CartesianSpace::from_charsets(&[cs("ab")]),
            CartesianSpace::from_charsets(&[cs("a"), cs("ab")])
        );

        // empty spaces are equal; the single empty candidate is not empty
        assert_eq!(CartesianSpace::empty(), CartesianSpace::empty());
        assert_ne!(CartesianSpace::empty(), CartesianSpace::from_charsets(&[]));
        assert_eq!(
            CartesianSpace::from_charsets(&[]),
            CartesianSpace::from_charsets(&[])
        );
    }

    /// order of sets in cartesian product doesn't matter
    #[test]
    fn test_cartesianunion_equality_ordering() {
        let s1 = CartesianSpace::from_sets(&[
            set(&[CharSet::Digits, CharSet::Lower]),
            set(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();

        let s2 = CartesianSpace::from_sets(&[
            set(&[CharSet::Upper, CharSet::Upper]),
            set(&[CharSet::Digits, CharSet::Lower]),
        ])
        .unwrap();

        assert_eq!(s1, s2)
    }

    #[test]
    fn test_cartesianset_iter() {
        let s = CartesianSet::from(&[CharSet::Upper, CharSet::Lower, CharSet::Digits]);
        let mut it = s.iter();

        assert_eq!(it.next(), Some(b"Aa0".to_vec()));
        assert_eq!(it.next(), Some(b"Aa1".to_vec()));
        assert_eq!(it.next(), Some(b"Aa2".to_vec()));
        assert_eq!(it.next(), Some(b"Aa3".to_vec()));
        assert_eq!(it.next(), Some(b"Aa4".to_vec()));
        let mut it = it.skip(10);
        assert_eq!(it.next(), Some(b"Ab5".to_vec()));
        assert_eq!(it.next(), Some(b"Ab6".to_vec()));
        assert_eq!(it.next(), Some(b"Ab7".to_vec()));
        assert_eq!(it.next(), Some(b"Ab8".to_vec()));
        assert_eq!(it.next(), Some(b"Ab9".to_vec()));
        let mut it = it.skip(10 * 26);
        assert_eq!(it.next(), Some(b"Bc0".to_vec()));
        assert_eq!(it.next(), Some(b"Bc1".to_vec()));
        assert_eq!(it.next(), Some(b"Bc2".to_vec()));
        assert_eq!(it.next(), Some(b"Bc3".to_vec()));
        assert_eq!(it.next(), Some(b"Bc4".to_vec()));
        // ...
        assert_eq!(it.last(), Some(b"Zz9".to_vec()));
    }

    #[test]
    fn test_cartesian_iter() {
        let s = CartesianSpace::from_sets(&[
            set(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'0', b'1', b'2']),
            ]),
            set(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'3', b'4', b'5']),
            ]),
        ])
        .unwrap();

        let mut it = s.iter_candidates();

        assert_eq!(it.next(), Some(b"a0".to_vec()));
        assert_eq!(it.next(), Some(b"a1".to_vec()));
        assert_eq!(it.next(), Some(b"a2".to_vec()));
        assert_eq!(it.next(), Some(b"b0".to_vec()));
        assert_eq!(it.next(), Some(b"b1".to_vec()));
        assert_eq!(it.next(), Some(b"b2".to_vec()));
        assert_eq!(it.next(), Some(b"c0".to_vec()));
        assert_eq!(it.next(), Some(b"c1".to_vec()));
        assert_eq!(it.next(), Some(b"c2".to_vec()));

        assert_eq!(it.next(), Some(b"a3".to_vec()));
        assert_eq!(it.next(), Some(b"a4".to_vec()));
        assert_eq!(it.next(), Some(b"a5".to_vec()));
        assert_eq!(it.next(), Some(b"b3".to_vec()));
        assert_eq!(it.next(), Some(b"b4".to_vec()));
        assert_eq!(it.next(), Some(b"b5".to_vec()));
        assert_eq!(it.next(), Some(b"c3".to_vec()));
        assert_eq!(it.next(), Some(b"c4".to_vec()));
        assert_eq!(it.next(), Some(b"c5".to_vec()));

        assert_eq!(it.next(), None);
    }

    #[test]
    fn test_cartesian_union_simplify() {
        let mut s = CartesianSpace::from_sets(&[
            set(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'0', b'1', b'2']),
            ]),
            set(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'3', b'4', b'5']),
            ]),
            set(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'6', b'7', b'8', b'9']),
            ]),
        ])
        .unwrap();

        s.simplify();

        let s2 = CartesianSpace::from_sets(&[set(&[
            CharSet::custom(vec![b'a', b'b', b'c']),
            CharSet::Digits,
        ])])
        .unwrap();
        assert_eq!(s, s2);
        assert!(s.is_single());
    }

    #[test]
    fn test_split_off_set_picks_smallest_overshoot() {
        // 10 * 10 * 26 = 2600; splitting the first two dimensions costs 260,
        // splitting the last one costs 2 * 100 = 200, so that one is chosen.
        let mut s =
            CartesianSpace::from_charsets(&[CharSet::Digits, CharSet::Digits, CharSet::Upper]);
        let chunk = s.split_off(Decimal::from(150));
        assert_eq!(chunk.len(), Decimal::from(200));
        assert_eq!(s.len(), Decimal::from(2400));
    }

    #[test]
    fn test_split_off_set_without_proper_split_takes_all() {
        // 2 * 2 = 4; a proper split can only yield 2, so 3 requires everything.
        let mut s =
            CartesianSpace::from_charsets(&[CharSet::custom_str("ab"), CharSet::custom_str("cd")]);
        let chunk = s.split_off(Decimal::from(3));
        assert_eq!(chunk.len(), Decimal::from(4));
        assert!(s.is_empty());
    }

    #[test]
    fn test_split_off_zero_size_takes_at_least_one() {
        let mut s = CartesianSpace::from_charsets(&[CharSet::Upper, CharSet::Upper]);
        let chunk = s.split_off(Decimal::ZERO);
        assert!(chunk.len() >= Decimal::ONE);
        assert_eq!(chunk.len() + s.len(), Decimal::from(676));
    }

    #[test]
    fn test_split_off_empty_space() {
        let mut s = CartesianSpace::from_charsets(&[CharSet::custom(Vec::<u8>::new())]);
        assert!(s.is_empty());
        let chunk = s.split_off(Decimal::from(5));
        assert!(chunk.is_empty());
        assert!(s.is_empty());
    }

    #[test]
    fn test_split_off_union_picks_best_member() {
        let mut s =
            CartesianSpace::from_sets(&[set(&[CharSet::Upper]), set(&[CharSet::Lower])]).unwrap();
        let chunk = s.split_off(Decimal::from(10));
        assert_eq!(chunk.len(), Decimal::from(10));
        assert_eq!(s.len(), Decimal::from(42));
        let expected: Vec<_> = CharSet::Upper.iter().take(10).map(|b| vec![b]).collect();
        assert_eq!(chunk.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn test_split_off_union_without_member_large_enough_takes_whole_union() {
        let mut s = CartesianSpace::from_sets(&[
            set(&[CharSet::custom_str("ab")]),
            set(&[CharSet::custom_str("cde")]),
        ])
        .unwrap();
        let chunk = s.split_off(Decimal::from(4));
        assert_eq!(chunk.len(), Decimal::from(5));
        assert!(s.is_empty());
    }

    #[test]
    fn test_split_off_union_covers_space_without_overlap() {
        let mut s =
            CartesianSpace::from_sets(&[set(&[CharSet::Upper]), set(&[CharSet::Lower])]).unwrap();
        let mut candidates = Vec::new();
        while !s.is_empty() {
            let chunk = s.split_off(Decimal::from(10));
            assert!(!chunk.is_empty());
            candidates.extend(chunk.iter());
        }
        assert_eq!(candidates.len(), 52);
        let mut distinct = candidates.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), 52);
    }

    #[test]
    fn test_candidate_at_index_matches_iter() {
        let set = CartesianSet::from(&[CharSet::Upper, CharSet::Lower, CharSet::Digits]);
        let expected: Vec<_> = set.iter().take(30).collect();
        for (i, candidate) in expected.iter().enumerate() {
            assert_eq!(set.candidate_at_index(i), Some(candidate.clone()));
        }
        assert_eq!(set.candidate_at_index(26 * 26 * 10), None);
    }

    #[test]
    fn test_get_range_works_for_spaces_larger_than_usize() {
        let dims = vec![CharSet::AllPrintable; 10];
        let s = CartesianSpace::from_charsets(&dims);
        assert!(s.len() > Decimal::from(u64::MAX));
        let expected: Vec<_> = s.iter_candidates().take(3).collect();
        assert_eq!(s.get_range(0..3).unwrap(), expected);
    }

    #[test]
    fn test_get_range_across_members() {
        let s = CartesianSpace::from_sets(&[
            set(&[CharSet::custom_str("ab")]),
            set(&[CharSet::custom_str("cd")]),
        ])
        .unwrap();
        assert_eq!(
            s.get_range(0..4).unwrap(),
            vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()]
        );
        assert_eq!(
            s.get_range(1..3).unwrap(),
            vec![b"b".to_vec(), b"c".to_vec()]
        );
        assert_eq!(s.get_range(9..20).unwrap(), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn test_contains_candidate() {
        let s = CartesianSpace::from_charsets(&[CharSet::Upper, CharSet::Digits]);
        assert!(s.contains(&b"A0".to_vec()));
        assert!(s.contains(&b"Z9".to_vec()));
        assert!(!s.contains(&b"a0".to_vec()));
        assert!(!s.contains(&b"A!".to_vec()));
        assert!(!s.contains(&b"A".to_vec()));
        assert!(!s.contains(&b"A00".to_vec()));
    }

    #[test]
    fn test_to_concrete() {
        let s = CartesianSpace::from_charsets(&[CharSet::Digits]);
        assert!(matches!(s.to_concrete(), ConcreteSpace::Cartesian(_)));
    }

    #[test]
    fn test_serde_set_roundtrip() {
        let s = CartesianSpace::from_charsets(&[CharSet::Digits, CharSet::Upper]);
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[["digits","upper"]]}"#);
        assert_eq!(serde_json::from_str::<CartesianSpace>(&json).unwrap(), s);
    }

    #[test]
    fn test_serde_union_roundtrip() {
        let s =
            CartesianSpace::from_sets(&[set(&[CharSet::Digits]), set(&[CharSet::Upper])]).unwrap();
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[["digits"],["upper"]]}"#);
        assert_eq!(serde_json::from_str::<CartesianSpace>(&json).unwrap(), s);
    }

    #[test]
    fn test_serde_empty_space() {
        let s = CartesianSpace::empty();
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[]}"#);
        let back: CartesianSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert!(back.is_empty());
    }

    #[test]
    fn test_serde_zero_dimensional_set() {
        let s = CartesianSpace::from_charsets(&[]);
        assert_eq!(s.len(), Decimal::ONE);
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[[]]}"#);
        let back: CartesianSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.iter().collect::<Vec<_>>(), vec![Vec::<u8>::new()]);
    }

    #[test]
    fn test_serde_normalises_empty_members() {
        let s: CartesianSpace = serde_json::from_str(r#"{"sets":[[{"custom":""}]]}"#).unwrap();
        assert_eq!(s, CartesianSpace::empty());
        assert!(s.is_empty());

        let s: CartesianSpace =
            serde_json::from_str(r#"{"sets":[[{"custom":""}],["digits"]]}"#).unwrap();
        assert_eq!(s, CartesianSpace::from_charsets(&[CharSet::Digits]));

        // An empty space is always written as {"sets":[]}, never as a set with
        // an empty charset.
        let s = CartesianSpace::from_charsets(&[CharSet::custom(Vec::<u8>::new())]);
        assert_eq!(serde_json::to_string(&s).unwrap(), r#"{"sets":[]}"#);
    }

    #[test]
    fn test_serde_rejects_mismatched_dimensions() {
        assert!(
            serde_json::from_str::<CartesianSpace>(r#"{"sets":[["digits"],["digits","upper"]]}"#)
                .is_err()
        );
    }

    #[test]
    fn test_serde_rejects_overlapping_sets() {
        assert!(
            serde_json::from_str::<CartesianSpace>(r#"{"sets":[["digits"],["digits"]]}"#).is_err()
        );
        assert!(
            serde_json::from_str::<CartesianSpace>(
                r#"{"sets":[[{"custom":"ab"}],[{"custom":"bc"}]]}"#
            )
            .is_err()
        );
    }
}
