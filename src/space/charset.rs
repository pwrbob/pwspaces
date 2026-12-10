use itertools::Itertools;

// define a few standard alphabets
pub(crate) const ALPH_DIGITS: &str = "0123456789";
pub(crate) const ALPH_HEX_LOWER: &str = "0123456789abcdef";
pub(crate) const ALPH_HEX_UPPER: &str = "0123456789ABCDEF";
pub(crate) const ALPH_UPPER: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub(crate) const ALPH_LOWER: &str = "abcdefghijklmnopqrstuvwxyz";
pub(crate) const ALPH_SPECIAL: &str = " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
pub(crate) const ALPH_ALLPRINTABLE: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

fn set_eq(a: &[u8], b: &[u8]) -> bool {
    for ai in a {
        if !b.contains(ai) {
            return false;
        }
    }
    for bi in b {
        if !a.contains(bi) {
            return false;
        }
    }
    true
}

/// A set of characters that may be used for a certain index of a password candidate.
#[derive(Debug, Clone, Eq)]
pub enum CharSet {
    Digits,
    Upper,
    Lower,
    Special,
    AllPrintable,
    HexLower,
    HexUpper,
    /// A custom set of arbitrary bytes to be used as a charset
    Custom(Vec<u8>),
}

impl PartialEq for CharSet {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Custom(l0), x) => {
                l0.len() == x.len() && l0.iter().all(|li| x.get_alph_bytes().contains(li))
            }
            (x, Self::Custom(l0)) => {
                l0.len() == x.len() && l0.iter().all(|li| x.get_alph_bytes().contains(li))
            }
            _ => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }
}

impl CharSet {
    /// A custom `CharSet` based on characters of a string
    pub fn custom_str(s: &str) -> CharSet {
        CharSet::Custom(s.as_bytes().to_vec())
    }

    fn get_alph_bytes(&self) -> &[u8] {
        match self {
            CharSet::Digits => ALPH_DIGITS.as_bytes(),
            CharSet::Upper => ALPH_UPPER.as_bytes(),
            CharSet::Lower => ALPH_LOWER.as_bytes(),
            CharSet::Special => ALPH_SPECIAL.as_bytes(),
            CharSet::AllPrintable => ALPH_ALLPRINTABLE.as_bytes(),
            CharSet::HexLower => ALPH_HEX_LOWER.as_bytes(),
            CharSet::HexUpper => ALPH_HEX_UPPER.as_bytes(),
            CharSet::Custom(x) => &x[..],
        }
    }

    pub fn iter(&self) -> CharSetIter {
        CharSetIter::new(self.clone())
    }

    pub fn len(&self) -> usize {
        self.get_alph_bytes().len()
    }

    pub fn contains(&self, x: &u8) -> bool {
        self.get_alph_bytes().contains(x)
    }

    /// returns the set union of the two `CharSet`s`
    pub fn union(&self, other: &CharSet) -> CharSet {
        let mut b = self.get_alph_bytes().to_vec();
        b.extend_from_slice(other.get_alph_bytes());
        let b: Vec<_> = b.into_iter().unique().collect();
        if set_eq(ALPH_DIGITS.as_bytes(), b.as_ref()) {
            CharSet::Digits
        } else if set_eq(ALPH_UPPER.as_bytes(), b.as_ref()) {
            CharSet::Upper
        } else if set_eq(ALPH_LOWER.as_bytes(), b.as_ref()) {
            CharSet::Lower
        } else if set_eq(ALPH_SPECIAL.as_bytes(), b.as_ref()) {
            CharSet::Special
        } else if set_eq(ALPH_ALLPRINTABLE.as_bytes(), b.as_ref()) {
            CharSet::AllPrintable
        } else if set_eq(ALPH_HEX_LOWER.as_bytes(), b.as_ref()) {
            CharSet::HexLower
        } else if set_eq(ALPH_HEX_UPPER.as_bytes(), b.as_ref()) {
            CharSet::HexUpper
        } else {
            CharSet::Custom(b)
        }
    }
}

#[derive(Clone)]
pub struct CharSetIter {
    set: CharSet,
    ind: usize,
    rind: usize,
}

impl CharSetIter {
    pub fn new(set: CharSet) -> CharSetIter {
        CharSetIter {
            ind: 0,
            rind: set.len(),
            set,
        }
    }
}

impl Iterator for CharSetIter {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ind >= self.rind {
            None
        } else {
            let ret = Some(self.set.get_alph_bytes()[self.ind]);
            self.ind += 1;
            ret
        }
    }
}

impl DoubleEndedIterator for CharSetIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.ind >= self.rind {
            None
        } else {
            self.rind -= 1;
            Some(self.set.get_alph_bytes()[self.rind])
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use itertools::Itertools;

    #[test]
    /// make sure ALLPRINTABLE contains all other predefined sets
    fn test_allprintable() {
        assert_eq!(
            ALPH_ALLPRINTABLE.len(),
            ALPH_DIGITS.len() + ALPH_UPPER.len() + ALPH_LOWER.len() + ALPH_SPECIAL.len(),
        );
        for s in [
            ALPH_DIGITS.to_owned(),
            ALPH_UPPER.to_owned(),
            ALPH_LOWER.to_owned(),
            ALPH_SPECIAL.to_owned(),
        ] {
            for x in s.chars() {
                assert!(ALPH_ALLPRINTABLE.contains(x));
            }
        }
    }

    #[test]
    fn test_alphabet_lengths() {
        assert_eq!(CharSet::Digits.len(), 10);
        assert_eq!(CharSet::Upper.len(), 26);
        assert_eq!(CharSet::Lower.len(), 26);
        assert_eq!(CharSet::Special.len(), 33);
        assert_eq!(CharSet::AllPrintable.len(), 10 + 2 * 26 + 33);
        assert_eq!(CharSet::HexLower.len(), 16);
        assert_eq!(CharSet::HexUpper.len(), 16);
    }

    #[test]
    fn test_charset_equality() {
        assert_eq!(CharSet::Upper, CharSet::Upper);
        assert_ne!(CharSet::Upper, CharSet::Lower);
        assert_eq!(CharSet::custom_str(ALPH_UPPER), CharSet::Upper);
        assert_eq!(CharSet::Upper, CharSet::custom_str(ALPH_UPPER));
        assert_eq!(
            CharSet::Custom(vec![0, 1, 2, 3]),
            CharSet::Custom(vec![0, 1, 2, 3])
        );
        // not equal
        assert_ne!(
            CharSet::Custom(vec![0, 1, 2, 3]),
            CharSet::Custom(vec![0, 1, 2, 4])
        );
    }

    #[test]
    fn test_charset_iter() {
        // make sure we iterate over correct set
        let v: Vec<_> = CharSet::Upper.iter().collect();
        assert_eq!(v, ALPH_UPPER.as_bytes().to_vec());
        let v: Vec<_> = CharSet::Lower.iter().collect();
        assert_eq!(v, ALPH_LOWER.as_bytes().to_vec());
        let v: Vec<_> = CharSet::AllPrintable.iter().collect();
        assert_eq!(v, ALPH_ALLPRINTABLE.as_bytes().to_vec());

        // cartesian product
        let mut it = CharSet::Upper.iter();
        assert_eq!(it.next(), Some(b'A'));
        assert_eq!(it.next(), Some(b'B'));
        assert_eq!(it.next(), Some(b'C'));
        assert_eq!(it.next(), Some(b'D'));
        assert_eq!(it.next(), Some(b'E'));
        // and reverse iteration
        let mut it = it.rev();
        assert_eq!(it.next(), Some(b'Z'));
        assert_eq!(it.next(), Some(b'Y'));
        assert_eq!(it.next(), Some(b'X'));
        // remaining elements
        let rem: Vec<_> = it.collect();
        assert_eq!(rem.len(), 26 - 5 - 3)
    }

    #[test]
    fn test_charset_cartesian_iter() {
        let v = vec![CharSet::Upper, CharSet::Upper];
        // cartesian product
        let mut it = v.iter().map(|y| y.iter()).multi_cartesian_product();
        assert_eq!(it.next(), Some(b"AA".to_vec()));
        assert_eq!(it.next(), Some(b"AB".to_vec()));
        assert_eq!(it.next(), Some(b"AC".to_vec()));
        assert_eq!(it.next(), Some(b"AD".to_vec()));
        assert_eq!(it.next(), Some(b"AE".to_vec()));
        // ...
        assert_eq!(it.last(), Some(b"ZZ".to_vec()));
    }
}
