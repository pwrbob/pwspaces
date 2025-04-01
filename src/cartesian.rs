use crate::CharSet;
use anyhow::anyhow;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartesianSet(Vec<CharSet>);

impl CartesianSet {
    pub fn from(charsets: &[CharSet]) -> CartesianSet {
        CartesianSet(charsets.to_vec())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cartesian {
    Set(CartesianSet),
    Union(Vec<CartesianSet>),
}

impl Cartesian {
    pub fn from_charsets(charsets: &[CharSet]) -> Cartesian {
        Cartesian::Set(CartesianSet::from(charsets))
    }

    pub fn from_sets(sets: &Vec<CartesianSet>) -> anyhow::Result<Cartesian> {
        match sets.len() {
            0 => Err(anyhow!("no sets given")),
            1 => Ok(Cartesian::Set(sets[0].clone())),
            _ => {
                let l = sets[0].len();
                for s in &sets[1..] {
                    if s.len() != l {
                        return Err(anyhow!("given sets don't all have the same length!"));
                    }
                }
                Ok(Cartesian::Union(sets.clone()))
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
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::ALPH_UPPER;

    #[test]
    fn test_from() {
        let s1 = Cartesian::from_charsets(&[CharSet::Upper]);
        assert_eq!(s1, Cartesian::Set(CartesianSet(vec![CharSet::Upper])));

        let s2 = Cartesian::from_sets(&vec![
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();
        assert_eq!(
            s2,
            Cartesian::Union(vec![
                CartesianSet(vec![CharSet::Upper, CharSet::Upper]),
                CartesianSet(vec![CharSet::Upper, CharSet::Upper])
            ])
        );
    }

    #[test]
    fn test_cartesianset_equality() {
        let s1 = Cartesian::from_charsets(&[CharSet::Upper]);
        let s2 = Cartesian::from_charsets(&[CharSet::custom_str(ALPH_UPPER)]);
        assert_eq!(s1, s2);

        let s1 = Cartesian::from_charsets(&[CharSet::Upper, CharSet::Upper]);
        let s2 = Cartesian::from_charsets(&[CharSet::Upper, CharSet::custom_str(ALPH_UPPER)]);
        assert_eq!(s1, s2);

        let s1 = Cartesian::from_charsets(&[CharSet::Upper, CharSet::Upper, CharSet::Upper]);
        let s2 = Cartesian::from_charsets(&[
            CharSet::Upper,
            CharSet::Upper,
            CharSet::custom_str(ALPH_UPPER),
        ]);
        assert_eq!(s1, s2);
    }

    #[test]
    fn test_cartesianunion_equality() {
        let s1 = Cartesian::from_sets(&vec![CartesianSet::from(&[CharSet::Upper, CharSet::Upper])])
            .unwrap();
        assert!(s1.is_set());

        let s2 = Cartesian::from_sets(&vec![
            CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
            CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
        ])
        .unwrap();
        assert!(s2.is_union());

        assert_eq!(
            s2,
            Cartesian::Union(vec![
                CartesianSet::from(&[CharSet::Digits, CharSet::Lower]),
                CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
            ])
        )
    }

    // #[test]
    // fn test_simplify() {
    //     // in this case, the second set is a subset of the first one, and does not need to be kept
    //     let s3 = Cartesian::from_sets(&vec![
    //         CartesianSet::from(&[CharSet::AllPrintable, CharSet::AllPrintable]),
    //         CartesianSet::from(&[CharSet::Upper, CharSet::Upper]),
    //     ])
    //     .unwrap();
    //     s3.simplify();
    //     assert!(s3.is_set());
    // }
}
