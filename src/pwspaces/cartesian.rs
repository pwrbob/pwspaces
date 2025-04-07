use super::charset::CharSet;
use crate::PasswordCandidate;
use anyhow::anyhow;
use either::Either;
use itertools::Itertools;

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

impl CartesianSpace {
    pub fn from_charsets(charsets: &[CharSet]) -> CartesianSpace {
        CartesianSpace::Set(CartesianSet::from(charsets))
    }

    pub fn from_sets(sets: &Vec<CartesianSet>) -> anyhow::Result<CartesianSpace> {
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
                Ok(CartesianSpace::Union(sets.clone()))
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
                    'outer: for i in 0..sets.len() - 1 {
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

#[cfg(test)]
mod test {
    use super::*;
    use crate::pwspaces::charset::ALPH_UPPER;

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
                CharSet::Custom(vec![b'a', b'b', b'c']),
                CharSet::Custom(vec![b'0', b'1', b'2']),
            ]),
            CartesianSet::from(&[
                CharSet::Custom(vec![b'a', b'b', b'c']),
                CharSet::Custom(vec![b'3', b'4', b'5']),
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
                CharSet::Custom(vec![b'a', b'b', b'c']),
                CharSet::Custom(vec![b'0', b'1', b'2']),
            ]),
            CartesianSet::from(&[
                CharSet::Custom(vec![b'a', b'b', b'c']),
                CharSet::Custom(vec![b'3', b'4', b'5']),
            ]),
            CartesianSet::from(&[
                CharSet::Custom(vec![b'a', b'b', b'c']),
                CharSet::Custom(vec![b'6', b'7', b'8', b'9']),
            ]),
        ])
        .unwrap();

        s.simplify();

        let s2 = CartesianSpace::from_sets(&vec![CartesianSet::from(&[
            CharSet::Custom(vec![b'a', b'b', b'c']),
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
}
