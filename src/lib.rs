// define a few standard alphabets
const ALPH_DIGITS: &str = "0123456789";
const ALPH_UPPER: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const ALPH_LOWER: &str = "abcdefghijklmnopqrstuvwxyz";
const ALPH_SPECIAL: &str = " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
const ALPH_ALLPRINTABLE: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// A set of characters that may be used for a certain index of a password candidate.
pub enum CharSet {
    Digits,
    Upper,
    Lower,
    Special,
    AllPrintable,
    /// A custom set of arbitrary bytes to be used as a charset
    Custom(Vec<u8>),
}

impl CharSet {
    /// A custom `CharSet` based on characters of a string
    pub fn custom_str(s: &str) -> CharSet {
        CharSet::Custom(s.as_bytes().to_vec())
    }

    fn _get_alph(&self) -> &[u8] {
        match self {
            CharSet::Digits => ALPH_DIGITS.as_bytes(),
            CharSet::Upper => ALPH_UPPER.as_bytes(),
            CharSet::Lower => ALPH_LOWER.as_bytes(),
            CharSet::Special => ALPH_SPECIAL.as_bytes(),
            CharSet::AllPrintable => ALPH_ALLPRINTABLE.as_bytes(),
            CharSet::Custom(x) => &x[..],
        }
    }

    pub fn iter(&self) -> impl Iterator {
        self._get_alph().iter()
    }

    pub fn len(&self) -> usize {
        self._get_alph().len()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_alphabet_lengths() {
        assert_eq!(CharSet::Digits.len(), 10);
        assert_eq!(CharSet::Upper.len(), 26);
        assert_eq!(CharSet::Lower.len(), 26);
        assert_eq!(CharSet::Special.len(), 33);
        assert_eq!(CharSet::AllPrintable.len(), 10 + 2 * 26 + 33);
    }
}
