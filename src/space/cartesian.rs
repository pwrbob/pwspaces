use super::charset::{ByteMask, CharSet};
use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate, split_size};
use anyhow::anyhow;
use itertools::Itertools;
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

/// A Cartesian product as one bitset per dimension.
pub(crate) type ProductMask = Vec<ByteMask>;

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

    /// Whether the set has no dimensions.
    ///
    /// This is about dimensions, like [`len`](CartesianSet::len), not about
    /// candidates: a set without dimensions holds one candidate, the empty
    /// string, while a set with an empty charset has dimensions but no
    /// candidates. To find out whether there are candidates, compare
    /// [`num_elements`](CartesianSet::num_elements) with zero.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The charsets making up the dimensions of this set.
    pub fn charsets(&self) -> &[CharSet] {
        &self.0
    }

    /// Number of candidates in the product, as a decimal because it can exceed
    /// any integer width (for example 95^10).
    ///
    /// # Panics
    ///
    /// If the number exceeds [`Decimal::MAX`], about 7.9e28 (14 printable
    /// characters are fine, 15 are not). The members of a [`CartesianSpace`]
    /// never do. Use [`checked_num_elements`](CartesianSet::checked_num_elements)
    /// for sets of unknown size.
    pub fn num_elements(&self) -> Decimal {
        self.checked_num_elements()
            .expect("number of candidates exceeds Decimal::MAX")
    }

    /// Number of candidates in the product, or `None` if it exceeds
    /// [`Decimal::MAX`].
    pub fn checked_num_elements(&self) -> Option<Decimal> {
        if self.0.iter().any(|cs| cs.is_empty()) {
            return Some(Decimal::ZERO);
        }
        self.0.iter().try_fold(Decimal::ONE, |n, cs| {
            n.checked_mul(Decimal::from(cs.len() as u64))
        })
    }

    /// The bitset of every dimension.
    pub(crate) fn masks(&self) -> ProductMask {
        self.0.iter().map(CharSet::mask).collect()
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
            // The smallest k with k * rest >= size. The products are exact, but
            // the quotient is rounded for large sizes, so correct the estimate.
            // It is below len because size < total.
            let covers = |k: usize| Decimal::from(k as u64) * rest >= size;
            let mut k = (size / rest).ceil().to_usize().unwrap_or(len).min(len);
            while k > 1 && covers(k - 1) {
                k -= 1;
            }
            while k < len && !covers(k) {
                k += 1;
            }
            if k == 0 || k >= len {
                continue;
            }
            let chunk = Decimal::from(k as u64) * rest;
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

/// The bytes two charsets have in common.
fn mask_and(a: &ByteMask, b: &ByteMask) -> ByteMask {
    std::array::from_fn(|i| a[i] & b[i])
}

/// Whether two Cartesian products share at least one candidate.
///
/// Products of the same arity intersect iff every pair of corresponding
/// charsets intersects.
fn masks_intersect(a: &[ByteMask], b: &[ByteMask]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| mask_and(x, y) != [0; 4])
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

/// The candidates two Cartesian products have in common, or `None` if there are
/// none.
///
/// The intersection of two products of the same arity is the product of the
/// pairwise charset intersections; products of different arity share nothing.
pub(crate) fn intersect(a: &[ByteMask], b: &[ByteMask]) -> Option<ProductMask> {
    masks_intersect(a, b).then(|| a.iter().zip(b).map(|(x, y)| mask_and(x, y)).collect())
}

/// Number of candidates in a product. It must not exceed `Decimal::MAX`, which
/// holds for every member of a space and its intersections.
pub(crate) fn product_size(masks: &[ByteMask]) -> Decimal {
    masks
        .iter()
        .map(|mask| Decimal::from(mask.iter().map(|bits| bits.count_ones()).sum::<u32>()))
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
        let theirs: Vec<_> = other.sets.iter().map(CartesianSet::masks).collect();
        let common: Decimal = self
            .sets
            .iter()
            .map(CartesianSet::masks)
            .map(|a| -> Decimal {
                let common = theirs.iter().filter_map(|b| intersect(&a, b));
                common.map(|c| product_size(&c)).sum()
            })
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
    /// Accepts `{"sets": []}` as the empty space. The rules of
    /// [`CartesianSpace::from_sets`] apply.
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
    ///
    /// # Panics
    ///
    /// If the product has more than [`Decimal::MAX`] candidates, about 7.9e28.
    /// Use [`try_from_charsets`](CartesianSpace::try_from_charsets) for charsets
    /// that come from user input.
    pub fn from_charsets(charsets: &[CharSet]) -> CartesianSpace {
        Self::try_from_charsets(charsets).expect("cartesian space is too large")
    }

    /// A space containing a single product of the given charsets. Fails if it
    /// has more than [`Decimal::MAX`] candidates.
    pub fn try_from_charsets(charsets: &[CharSet]) -> anyhow::Result<CartesianSpace> {
        Self::from_sets(&[CartesianSet::from(charsets)])
    }

    /// Build a space from Cartesian products, which must have the same number
    /// of dimensions, must not overlap and must not have more than
    /// [`Decimal::MAX`] candidates in total.
    ///
    /// Products with no candidates contribute nothing and are dropped, whatever
    /// their number of dimensions.
    pub fn from_sets(sets: &[CartesianSet]) -> anyhow::Result<CartesianSpace> {
        let mut members = Vec::with_capacity(sets.len());
        let mut total = Some(Decimal::ZERO);
        for set in sets {
            let size = set.checked_num_elements();
            if size == Some(Decimal::ZERO) {
                continue;
            }
            total = total.zip(size).and_then(|(t, n)| t.checked_add(n));
            members.push(set.clone());
        }
        if members.windows(2).any(|w| w[0].len() != w[1].len()) {
            return Err(anyhow!("given sets don't all have the same length!"));
        }
        if total.is_none() {
            return Err(anyhow!(
                "cartesian space has more than {} candidates",
                Decimal::MAX
            ));
        }
        let masks: Vec<_> = members.iter().map(CartesianSet::masks).collect();
        for (i, a) in masks.iter().enumerate() {
            if masks[i + 1..].iter().any(|b| masks_intersect(a, b)) {
                return Err(anyhow!(
                    "cartesian union members must be disjoint, found an overlap"
                ));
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

    /// Merge members that can be represented as a single product, until no two
    /// members differ in exactly one dimension.
    ///
    /// Replacing members that differ in one dimension only by their union
    /// preserves disjointness of the whole space. Merging along one dimension
    /// can rule out a merge along another, so the result is not always the
    /// smallest possible number of members.
    pub fn simplify(&mut self) {
        // All members have the same number of dimensions.
        let dimensions = self.sets.first().map_or(0, CartesianSet::len);
        let mut merged = true;
        while merged {
            merged = false;
            for k in 0..dimensions {
                merged |= self.merge_dimension(k);
            }
        }
    }

    /// Merge all members that differ in dimension `k` only. Each merged member
    /// takes the place of its first part. Returns whether anything changed.
    fn merge_dimension(&mut self, k: usize) -> bool {
        let before = self.sets.len();
        // position in `out` by the masks of all other dimensions
        let mut positions: HashMap<Vec<ByteMask>, usize> = HashMap::with_capacity(before);
        let mut out: Vec<CartesianSet> = Vec::with_capacity(before);
        for set in self.sets.drain(..) {
            let mut key = set.masks();
            key.remove(k);
            match positions.entry(key) {
                Entry::Occupied(e) => {
                    let first = &mut out[*e.get()].0[k];
                    *first = first.union(&set.0[k]);
                }
                Entry::Vacant(e) => {
                    e.insert(out.len());
                    out.push(set);
                }
            }
        }
        self.sets = out;
        self.sets.len() < before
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
        let sizes: Vec<Decimal> = self.sets.iter().map(CartesianSet::num_elements).collect();
        // Largest member from each position on.
        let mut largest = sizes.clone();
        for i in (1..largest.len()).rev() {
            largest[i - 1] = largest[i - 1].max(largest[i]);
        }
        // Take whole members from the front until one of the others can hold
        // what is still missing. That happens before the members run out,
        // because all of them together hold more than `need`.
        let mut missing = need;
        let mut whole = 0;
        while largest[whole] < missing {
            missing -= sizes[whole];
            whole += 1;
        }
        // Cut the member yielding the smallest chunk of at least `missing`; ties
        // keep the earlier member.
        let mut best: Option<(Decimal, usize)> = None;
        for (idx, set) in self.sets.iter().enumerate().skip(whole) {
            let len = sizes[idx];
            if len < missing {
                continue;
            }
            let chunk = set.min_chunk(missing).unwrap_or(len);
            if best.as_ref().is_none_or(|(b, _)| chunk < *b) {
                best = Some((chunk, idx));
            }
        }
        let (_, idx) = best.expect("a member holds at least the missing candidates");
        let last = match self.sets[idx].split_off(missing) {
            Some(part) => part,
            // No proper cut: the member goes as a whole.
            None => self.sets.remove(idx),
        };
        let mut taken: Vec<CartesianSet> = self.sets.drain(..whole).collect();
        taken.push(last);
        Box::new(CartesianSpace { sets: taken })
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
    fn test_split_off_union_combines_members() {
        let mut s = CartesianSpace::from_sets(&[
            set(&[CharSet::custom_str("ab")]),
            set(&[CharSet::custom_str("cde")]),
        ])
        .unwrap();
        let chunk = s.split_off(Decimal::from(4));
        assert_eq!(
            chunk.iter().collect::<Vec<_>>(),
            vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()]
        );
        assert_eq!(s.iter().collect::<Vec<_>>(), vec![b"e".to_vec()]);
    }

    #[test]
    fn test_split_off_union_overshoots_by_one_unit_at_most() {
        // 26 members of 26^5 candidates each
        let members: Vec<_> = (b'a'..=b'z')
            .map(|c| {
                let mut charsets = vec![CharSet::custom(vec![c])];
                charsets.extend(vec![CharSet::Lower; 5]);
                set(&charsets)
            })
            .collect();
        let whole = CartesianSpace::from_sets(&members).unwrap();
        let unit = Decimal::from(26u64.pow(4));
        for size in [1u64, 456_976, 11_881_376, 12_000_000, 300_000_000] {
            let size = Decimal::from(size);
            let mut rest = whole.clone();
            let chunk = rest.split_off(size);
            assert!(chunk.len() >= size);
            assert!(chunk.len() < size + unit, "{size}: {}", chunk.len());
            assert_eq!(chunk.len() + rest.len(), whole.len());
        }
    }

    #[test]
    fn test_split_off_small_unions_exhaustively() {
        let s = CartesianSpace::from_sets(&[
            set(&[CharSet::custom_str("ab"), CharSet::custom_str("xyz")]),
            set(&[CharSet::custom_str("c"), CharSet::custom_str("x")]),
            set(&[CharSet::custom_str("de"), CharSet::custom_str("vwxyz")]),
            set(&[CharSet::custom_str("f"), CharSet::custom_str("xy")]),
        ])
        .unwrap();
        let mut all: Vec<_> = s.iter().collect();
        all.sort();
        for size in 0..25u64 {
            let mut rest = s.clone();
            let mut seen = Vec::new();
            while !rest.is_empty() {
                let before = rest.len();
                let chunk = rest.split_off(Decimal::from(size));
                assert!(chunk.len() >= Decimal::from(size.max(1)).min(before));
                assert_eq!(chunk.len() + rest.len(), before);
                seen.extend(chunk.iter());
            }
            seen.sort();
            assert_eq!(seen, all, "size {size}");
        }
    }

    #[test]
    fn test_split_off_is_exact_for_huge_spaces() {
        // 95 * 2^89, where the quotient size / rest has to be rounded
        let mut dims = vec![CharSet::AllPrintable];
        dims.extend(vec![CharSet::custom_str("01"); 89]);
        let total = set(&dims).num_elements();
        let rest = total / Decimal::from(95);
        for k in [1u64, 40, 80, 93] {
            for (extra, expected) in [(0, k), (1, k + 1)] {
                let mut s = CartesianSpace::from_charsets(&dims);
                let size = rest * Decimal::from(k) + Decimal::from(extra);
                let chunk = s.split_off(size);
                assert_eq!(chunk.len(), rest * Decimal::from(expected), "{k} + {extra}");
            }
        }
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

    #[test]
    fn test_too_many_candidates_is_an_error() {
        let long = |cs: CharSet, n: usize| vec![cs; n];
        for (charset, fits) in [
            (CharSet::AllPrintable, 14),
            (CharSet::Lower, 20),
            (CharSet::HexLower, 23),
            (CharSet::Digits, 28),
        ] {
            assert!(CartesianSpace::try_from_charsets(&long(charset.clone(), fits)).is_ok());
            let too_long = long(charset, fits + 1);
            assert!(CartesianSpace::try_from_charsets(&too_long).is_err());
            assert_eq!(set(&too_long).checked_num_elements(), None);
            let json = serde_json::json!({ "sets": [too_long] });
            assert!(serde_json::from_value::<CartesianSpace>(json).is_err());
        }

        // each member fits, all together do not
        let members: Vec<_> = (0..8)
            .map(|i| {
                let mut dims = long(CharSet::Digits, 28);
                dims.push(CharSet::custom(vec![b'a' + i]));
                set(&dims)
            })
            .collect();
        assert!(CartesianSpace::from_sets(&members[..7]).is_ok());
        assert!(CartesianSpace::from_sets(&members).is_err());

        // no candidates, however many dimensions
        let mut dims = long(CharSet::AllPrintable, 40);
        dims.push(CharSet::custom(Vec::<u8>::new()));
        assert!(CartesianSpace::from_charsets(&dims).is_empty());
    }

    #[test]
    #[should_panic(expected = "too large")]
    fn test_from_charsets_panics_when_too_large() {
        CartesianSpace::from_charsets(&vec![CharSet::AllPrintable; 15]);
    }

    #[test]
    fn test_empty_members_are_dropped_before_comparing_lengths() {
        let s: CartesianSpace =
            serde_json::from_str(r#"{"sets":[[{"custom":""}],["digits","digits"]]}"#).unwrap();
        assert_eq!(s.len(), Decimal::from(100));
    }

    #[test]
    fn test_merge_needs_exactly_one_difference() {
        let cs = CharSet::custom_str;
        let ax = set(&[cs("a"), cs("x")]);
        assert_eq!(
            ax.merge(&set(&[cs("b"), cs("x")])),
            Some(set(&[cs("ab"), cs("x")]))
        );
        assert_eq!(ax.merge(&set(&[cs("b"), cs("y")])), None);
        assert_eq!(ax.merge(&ax), None);
        assert_eq!(ax.merge(&set(&[cs("a")])), None);

        // so members that differ in two dimensions stay apart
        let mut s = CartesianSpace::from_sets(&[ax, set(&[cs("b"), cs("y")])]).unwrap();
        s.simplify();
        assert_eq!(s.sets().len(), 2);
    }

    #[test]
    fn test_simplify_large_union() {
        // all masks of 6 characters with at least one of each class
        let classes = [
            CharSet::Lower,
            CharSet::Upper,
            CharSet::Digits,
            CharSet::Special,
        ];
        let members: Vec<_> = (0..4usize.pow(6))
            .map(|n| (0..6).map(|i| n / 4usize.pow(i) % 4).collect::<Vec<_>>())
            .filter(|mask| (0..4).all(|class| mask.contains(&class)))
            .map(|mask| set(&mask.iter().map(|&c| classes[c].clone()).collect::<Vec<_>>()))
            .collect();
        assert_eq!(members.len(), 1560);
        let original = CartesianSpace::from_sets(&members).unwrap();
        let mut s = original.clone();
        s.simplify();
        assert!(s.sets().len() < 1560);
        assert_eq!(s, original);
        // the result is a valid space, and nothing is left to merge
        CartesianSpace::from_sets(s.sets()).unwrap();
        for (i, a) in s.sets().iter().enumerate() {
            assert!(s.sets()[i + 1..].iter().all(|b| a.merge(b).is_none()));
        }
    }
}
