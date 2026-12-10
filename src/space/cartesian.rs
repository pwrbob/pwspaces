use super::charset::CharSet;
use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate};
use anyhow::anyhow;
use either::Either;
use itertools::Itertools;
use rust_decimal::{Decimal, prelude::ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::ops::Range;

/// Round a requested split size up to a whole number of at least one, matching
/// the at-least contract of [`CandidateSpace::split_off`].
fn split_size(size: Decimal) -> Decimal {
    size.max(Decimal::ONE).ceil()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartesianSet(Vec<CharSet>);

impl CartesianSet {
    pub fn from(charsets: &[CharSet]) -> CartesianSet {
        CartesianSet(charsets.to_vec())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = PasswordCandidate> {
        self.0.iter().map(|x| x.iter()).multi_cartesian_product()
    }

    /// attempt to merge two sets into one, returning None if it's not possible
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

    /// Number of candidates in the product, as a decimal because it can exceed
    /// any integer width (for example 95^10).
    pub fn num_elements(&self) -> Decimal {
        self.0.iter().map(|cs| Decimal::from(cs.len() as u64)).product()
    }

    /// The charsets making up the dimensions of this set.
    pub fn charsets(&self) -> &[CharSet] {
        &self.0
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
            if best.as_ref().map_or(true, |(b, _, _)| chunk < *b) {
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
}

#[derive(Debug, Clone, Eq)]
pub enum CartesianSpace {
    Set(CartesianSet),
    Union(Vec<CartesianSet>),
}

impl PartialEq for CartesianSpace {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Set(l0), Self::Set(r0)) => l0 == r0,
            (Self::Union(l0), Self::Union(r0)) => {
                // order of the sets in the union doesn't matter
                l0.iter().all(|li| r0.contains(li)) && r0.iter().all(|ri| l0.contains(ri))
            }
            _ => false,
        }
    }
}

impl Serialize for CartesianSpace {
    /// Serializes as `{"sets": [[charset, ..], ..]}`.
    ///
    /// An empty space serializes as `{"sets": []}`; a zero-dimension set, which
    /// contains the single empty candidate, serializes as `{"sets": [[]]}`.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let sets: Vec<Vec<CharSet>> = if self.is_empty() {
            Vec::new()
        } else {
            match self {
                Self::Set(set) => vec![set.charsets().to_vec()],
                Self::Union(sets) => sets.iter().map(|s| s.charsets().to_vec()).collect(),
            }
        };
        let mut state = serializer.serialize_struct("CartesianSpace", 1)?;
        state.serialize_field("sets", &sets)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for CartesianSpace {
    /// Accepts `{"sets": []}` as the empty space. Sets without candidates (a
    /// charset dimension with no bytes) are dropped, so those inputs also
    /// canonicalise to the empty space.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            sets: Vec<Vec<CharSet>>,
        }
        let helper = Helper::deserialize(deserializer)?;
        let mut sets: Vec<CartesianSet> = helper
            .sets
            .iter()
            .map(|s| CartesianSet::from(s))
            .filter(|s| s.num_elements() > Decimal::ZERO)
            .collect();
        match sets.len() {
            0 => Ok(Self::Union(Vec::new())),
            1 => Ok(Self::Set(sets.remove(0))),
            _ => {
                let dims = sets[0].len();
                if sets[1..].iter().any(|s| s.len() != dims) {
                    return Err(de::Error::custom(
                        "cartesian sets in a union must have the same number of dimensions",
                    ));
                }
                Ok(Self::Union(sets))
            }
        }
    }
}

impl CartesianSpace {
    pub fn from_charsets(charsets: &[CharSet]) -> CartesianSpace {
        CartesianSpace::Set(CartesianSet::from(charsets))
    }

    pub fn from_sets(sets: &[CartesianSet]) -> anyhow::Result<CartesianSpace> {
        match sets.len() {
            0 => Err(anyhow!("no sets given")),
            1 => Ok(CartesianSpace::Set(sets[0].clone())),
            _ => {
                let l = sets[0].len();
                for s in &sets[1..] {
                    if s.len() != l {
                        return Err(anyhow!("given sets don't all have the same length!"));
                    }
                }
                Ok(CartesianSpace::Union(sets.to_vec()))
            }
        }
    }

    pub fn is_union(&self) -> bool {
        match self {
            Self::Union(_) => true,
            _ => false,
        }
    }

    pub fn is_set(&self) -> bool {
        match self {
            Self::Set(_) => true,
            _ => false,
        }
    }

    /// iterate over all password candidates represented by this set
    pub fn iter_candidates(&self) -> impl Iterator<Item = PasswordCandidate> {
        match self {
            Self::Set(x) => Either::Left(x.iter()),
            Self::Union(x) => Either::Right(x.iter().flat_map(|xi| xi.iter())),
        }
    }

    /// simplify a union set by combining sets that have a simpler representation
    pub fn simplify(&mut self) {
        let mut changed = true;
        while changed {
            match self {
                // if we only have one set, there's nothing to simplify
                Self::Set(_) => return,
                Self::Union(sets) => {
                    changed = false;
                    // Union([A, B], [A, C]) => Set([A, D])
                    'outer: for i in 0..sets.len().saturating_sub(1) {
                        for j in i + 1..sets.len() {
                            // try to merge two sets into one
                            if let Some(newset) = sets[i].merge(&sets[j]) {
                                sets[i] = newset;
                                sets.remove(j);
                                changed = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        if let Self::Union(x) = self {
            if x.len() == 1 {
                *self = Self::Set(x[0].clone());
            }
        }
    }
}

impl CandidateSpace for CartesianSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        Box::new(self.iter_candidates())
    }

    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>> {
        let mut result = Vec::new();
        match self {
            Self::Set(set) => {
                let total = set.num_elements();
                for i in range.start..range.end {
                    if Decimal::from(i as u64) >= total {
                        break;
                    }
                    result.push(set.candidate_at_index(i)?);
                }
            }
            Self::Union(sets) => {
                let total: Decimal = sets.iter().map(|s| s.num_elements()).sum();
                for i in range.start..range.end {
                    if Decimal::from(i as u64) >= total {
                        break;
                    }
                    let mut offset = Decimal::ZERO;
                    let mut found = false;
                    for set in sets {
                        let len = set.num_elements();
                        if Decimal::from(i as u64) < offset + len {
                            // offset <= i, so it is representable as usize
                            let local = i - offset.to_usize().unwrap_or(usize::MAX);
                            result.push(set.candidate_at_index(local)?);
                            found = true;
                            break;
                        }
                        offset += len;
                    }
                    if !found {
                        return None;
                    }
                }
            }
        }
        Some(result)
    }

    fn len(&self) -> Decimal {
        match self {
            Self::Set(set) => set.num_elements(),
            Self::Union(sets) => sets.iter().map(|s| s.num_elements()).sum(),
        }
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        let need = split_size(size);
        // Take ownership so the replacement of `self` does not conflict with
        // the borrows used to compute the split.
        let this = std::mem::replace(self, Self::Union(Vec::new()));
        let (chunk, rest): (Box<dyn CandidateSpace>, Self) = match this {
            Self::Set(mut set) => {
                let total = set.num_elements();
                if total == Decimal::ZERO {
                    (Box::new(Self::Union(Vec::new())), Self::Union(Vec::new()))
                } else if total <= need {
                    (Box::new(Self::Set(set)), Self::Union(Vec::new()))
                } else {
                    match set.split_off(need) {
                        Some(chunk) => (Box::new(Self::Set(chunk)), Self::Set(set)),
                        None => (Box::new(Self::Set(set)), Self::Union(Vec::new())),
                    }
                }
            }
            Self::Union(mut sets) => {
                let total: Decimal = sets.iter().map(|s| s.num_elements()).sum();
                if total == Decimal::ZERO {
                    return Box::new(Self::Union(Vec::new()));
                }
                if total <= need {
                    (Box::new(Self::Union(sets)), Self::Union(Vec::new()))
                } else {
                    // Pick the member that yields the smallest chunk of at least
                    // `need`; ties keep the earlier member.
                    let mut best: Option<(Decimal, usize)> = None;
                    for (idx, set) in sets.iter().enumerate() {
                        let len = set.num_elements();
                        if len < need {
                            continue;
                        }
                        let chunk = if len == need {
                            len
                        } else {
                            set.min_chunk(need).unwrap_or(len)
                        };
                        if best.as_ref().map_or(true, |(b, _)| chunk < *b) {
                            best = Some((chunk, idx));
                        }
                    }
                    match best {
                        Some((_, idx)) => {
                            let mut set = sets.remove(idx);
                            let len = set.num_elements();
                            let chunk = if len == need {
                                Self::Set(set)
                            } else {
                                match set.split_off(need) {
                                    Some(part) => {
                                        sets.insert(idx, set);
                                        Self::Set(part)
                                    }
                                    None => Self::Set(set),
                                }
                            };
                            let rest = match sets.len() {
                                0 => Self::Union(Vec::new()),
                                1 => Self::Set(sets.remove(0)),
                                _ => Self::Union(sets),
                            };
                            (Box::new(chunk), rest)
                        }
                        None => (
                            Box::new(Self::Union(sets)),
                            Self::Union(Vec::new()),
                        ),
                    }
                }
            }
        };
        *self = rest;
        chunk
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        match self {
            Self::Set(set) => set.contains_candidate(candidate),
            Self::Union(sets) => sets.iter().any(|s| s.contains_candidate(candidate)),
        }
    }

    fn to_concrete(&self) -> ConcreteSpace {
        ConcreteSpace::Cartesian(self.clone())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::space::charset::ALPH_UPPER;

    #[test]
    fn test_from() {
        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper]);
        assert_eq!(s1, CartesianSpace::Set(CartesianSet(vec![CharSet::Upper])));

        let s2 = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();
        assert_eq!(
            s2,
            CartesianSpace::Union(vec![
                CartesianSet(vec![CharSet::Upper, CharSet::Upper]),
                CartesianSet(vec![CharSet::Upper, CharSet::Upper]),
            ])
        );
    }

    #[test]
    fn test_cartesianset_equality() {
        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper]);
        let s2 = CartesianSpace::from_charsets(&[CharSet::custom_str(ALPH_UPPER)]);
        assert_eq!(s1, s2);

        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper, CharSet::Upper]);
        let s2 = CartesianSpace::from_charsets(&[CharSet::Upper, CharSet::custom_str(ALPH_UPPER)]);
        assert_eq!(s1, s2);

        let s1 = CartesianSpace::from_charsets(&[CharSet::Upper, CharSet::Upper, CharSet::Upper]);
        let s2 = CartesianSpace::from_charsets(&[
            CharSet::Upper,
            CharSet::Upper,
            CharSet::custom_str(ALPH_UPPER),
        ]);
        assert_eq!(s1, s2);

        // just one CartesianSet -> Cartesian::Set(..)
        let s1 =
            CartesianSpace::from_sets(&vec![CartesianSet::from(&[CharSet::Upper, CharSet::Upper])])
                .unwrap();
        assert!(s1.is_set());
    }

    #[test]
    fn test_cartesianunion_equality_basic() {
        // multiple CartesianSet entries -> Cartesian::Union(..)
        let s2 = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();
        assert!(s2.is_union());

        assert_eq!(
            s2,
            CartesianSpace::Union(vec![
                CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
                CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
            ])
        )
    }

    /// order of sets in cartesian product doesn't matter
    #[test]
    fn test_cartesianunion_equality_ordering() {
        let s1 = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();

        let s2 = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
            CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
        ])
        .unwrap();

        assert_eq!(s1, s2,)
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
        let s = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'0', b'1', b'2']),
            ]),
            CartesianSet::from(&[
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
        let mut s = CartesianSpace::from_sets(&vec![
            CartesianSet::from(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'0', b'1', b'2']),
            ]),
            CartesianSet::from(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'3', b'4', b'5']),
            ]),
            CartesianSet::from(&[
                CharSet::custom(vec![b'a', b'b', b'c']),
                CharSet::custom(vec![b'6', b'7', b'8', b'9']),
            ]),
        ])
        .unwrap();

        s.simplify();

        let s2 = CartesianSpace::from_sets(&vec![CartesianSet::from(&[
            CharSet::custom(vec![b'a', b'b', b'c']),
            CharSet::Digits,
        ])])
        .unwrap();
        assert_eq!(s, s2);
    }

    // #[test]
    // fn test_simplify() {
    //     // in this case, the second set is a subset of the first one, and does not need to be kept
    //     let s1 = Cartesian::from_sets(&vec![
    //         CartesianSet::from(&[CharSet::AllPrintable, CharSet::AllPrintable]),
    //         CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
    //     ])
    //     .unwrap();
    //     s1.simplify();
    //     assert!(s1.is_set());
    //     // requires improvement to PartialEq impl of Cartesian
    //     let s2 = Cartesian::from_sets(&vec![CartesianSet::from(&[CharSet::AllPrintable, CharSet::AllPrintable])]);
    //     assert_eq!(s1, s2);
    // }

    #[test]
    fn test_split_off_set_picks_smallest_overshoot() {
        // 10 * 10 * 26 = 2600; splitting the first two dimensions costs 260,
        // splitting the last one costs 2 * 100 = 200, so that one is chosen.
        let mut s = CartesianSpace::from_charsets(&[CharSet::Digits, CharSet::Digits, CharSet::Upper]);
        let chunk = s.split_off(Decimal::from(150));
        assert_eq!(chunk.len(), Decimal::from(200));
        assert_eq!(s.len(), Decimal::from(2400));
    }

    #[test]
    fn test_split_off_set_without_proper_split_takes_all() {
        // 2 * 2 = 4; a proper split can only yield 2, so 3 requires everything.
        let mut s = CartesianSpace::from_charsets(&[
            CharSet::custom_str("ab"),
            CharSet::custom_str("cd"),
        ]);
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
        let mut s = CartesianSpace::from_sets(&[
            CartesianSet::from(&[CharSet::Upper]),
            CartesianSet::from(&[CharSet::Lower]),
        ])
        .unwrap();
        let chunk = s.split_off(Decimal::from(10));
        assert_eq!(chunk.len(), Decimal::from(10));
        assert_eq!(s.len(), Decimal::from(42));
        let expected: Vec<_> = CharSet::Upper.iter().take(10).map(|b| vec![b]).collect();
        assert_eq!(chunk.iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn test_split_off_union_without_member_large_enough_takes_whole_union() {
        let mut s = CartesianSpace::from_sets(&[
            CartesianSet::from(&[CharSet::custom_str("ab")]),
            CartesianSet::from(&[CharSet::custom_str("cde")]),
        ])
        .unwrap();
        let chunk = s.split_off(Decimal::from(4));
        assert_eq!(chunk.len(), Decimal::from(5));
        assert!(s.is_empty());
    }

    #[test]
    fn test_split_off_union_covers_space_without_overlap() {
        let mut s = CartesianSpace::from_sets(&[
            CartesianSet::from(&[CharSet::Upper]),
            CartesianSet::from(&[CharSet::Lower]),
        ])
        .unwrap();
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
        let s = CartesianSpace::from_sets(&[
            CartesianSet::from(&[CharSet::Digits]),
            CartesianSet::from(&[CharSet::Upper]),
        ])
        .unwrap();
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[["digits"],["upper"]]}"#);
        assert_eq!(serde_json::from_str::<CartesianSpace>(&json).unwrap(), s);
    }

    #[test]
    fn test_serde_empty_space() {
        let s = CartesianSpace::Union(Vec::new());
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[]}"#);
        let back: CartesianSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert!(back.is_empty());
    }

    #[test]
    fn test_serde_zero_dimensional_set() {
        let s = CartesianSpace::Set(CartesianSet::from(&[]));
        assert_eq!(s.len(), Decimal::ONE);
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(json, r#"{"sets":[[]]}"#);
        let back: CartesianSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.iter().collect::<Vec<_>>(), vec![Vec::<u8>::new()]);
    }

    #[test]
    fn test_serde_normalises_empty_members() {
        // A charset with no bytes makes a set with no candidates: it is dropped.
        let s: CartesianSpace = serde_json::from_str(r#"{"sets":[[{"custom":""}]]}"#).unwrap();
        assert_eq!(s, CartesianSpace::Union(Vec::new()));
        assert!(s.is_empty());

        let s: CartesianSpace =
            serde_json::from_str(r#"{"sets":[[{"custom":""}],["digits"]]}"#).unwrap();
        assert_eq!(s, CartesianSpace::from_charsets(&[CharSet::Digits]));

        // An empty space is always written as {"sets":[]}, never as a set with
        // an empty charset.
        let s = CartesianSpace::Set(CartesianSet::from(&[CharSet::custom(Vec::<u8>::new())]));
        assert_eq!(serde_json::to_string(&s).unwrap(), r#"{"sets":[]}"#);
    }

    #[test]
    fn test_serde_rejects_mismatched_dimensions() {
        assert!(
            serde_json::from_str::<CartesianSpace>(r#"{"sets":[["digits"],["digits","upper"]]}"#)
                .is_err()
        );
    }
}
