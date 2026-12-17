//! Hashcat brute-force masks (`-a 3`).
//!
//! A [`Mask`] is a sequence of positions, each holding a [`CharSet`]. It is
//! parsed from hashcat mask syntax with [`Mask::parse`] and turned into a
//! [`CartesianSpace`] with [`Mask::to_space`] (or `CartesianSpace::from(&mask)`).
//! [`Mask::to_hashcat`] renders a mask back into hashcat syntax.
//!
//! # Syntax
//!
//! The mask is processed as **bytes**, exactly like hashcat does:
//!
//! | token | meaning |
//! |---|---|
//! | `?l` | `abcdefghijklmnopqrstuvwxyz` ([`CharSet::Lower`], 26 bytes) |
//! | `?u` | `ABCDEFGHIJKLMNOPQRSTUVWXYZ` ([`CharSet::Upper`], 26 bytes) |
//! | `?d` | `0123456789` ([`CharSet::Digits`], 10 bytes) |
//! | `?h` | `0123456789abcdef` ([`CharSet::HexLower`], 16 bytes) |
//! | `?H` | `0123456789ABCDEF` ([`CharSet::HexUpper`], 16 bytes) |
//! | `?s` | `` !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~`` including the space ([`CharSet::Special`], 33 bytes) |
//! | `?a` | `?l?u?d?s` ([`CharSet::AllPrintable`], 95 bytes) |
//! | `?b` | every byte `0x00..=0xff` (256 bytes) |
//! | `?1`..`?4` | the custom charsets passed to [`Mask::parse`] (hashcat `-1`..`-4`) |
//! | `??` | a literal `?` |
//! | any other byte | that literal byte |
//!
//! A `?` at the end of the mask or followed by any other byte is an error.
//! Because the mask is handled byte-wise, a multi-byte UTF-8 character such as
//! `ä` becomes several literal positions, one per byte.
//!
//! Custom charset definitions (the arguments of hashcat's `-1`..`-4`) are
//! parsed with [`CharSet::from_hashcat`]; they may use the built-in tokens,
//! `??` and literal bytes, but not `?1`..`?4`.
//!
//! An empty mask has zero positions. Its space is the single empty candidate
//! (length 1), not the empty space.
//!
//! # Deliberately unsupported
//!
//! - **Run-length syntax such as `?d^5`.** Hashcat has no repetition operator:
//!   `?d^5` is a valid hashcat mask meaning a digit followed by the literal
//!   bytes `^` and `5`. Accepting `^k` as repetition would silently change the
//!   meaning of real hashcat masks, so `^` is an ordinary literal here too.
//! - **Hex masks** (`--hex-charset`, `$HEX[..]` masks) and charset files
//!   (`.hcchr`) as custom charset arguments.
//! - **`.hcmask` files**, whose lines carry custom charsets separated by commas
//!   with `\,` escapes; this module parses a single command-line mask.
//! - **Increment mode** (`-i`); build one mask per length instead.

use crate::space::{CartesianSpace, CharSet};
use anyhow::{anyhow, bail};

/// Maximum number of custom charsets hashcat supports (`-1`..`-4`).
pub const MAX_CUSTOM_CHARSETS: usize = 4;

/// The `?b` charset: every byte.
fn all_bytes() -> CharSet {
    CharSet::custom((0..=255u8).collect::<Vec<u8>>())
}

/// The built-in charset for a token byte (the byte after `?`), if any.
fn builtin(token: u8) -> Option<CharSet> {
    Some(match token {
        b'l' => CharSet::Lower,
        b'u' => CharSet::Upper,
        b'd' => CharSet::Digits,
        b'h' => CharSet::HexLower,
        b'H' => CharSet::HexUpper,
        b's' => CharSet::Special,
        b'a' => CharSet::AllPrintable,
        b'b' => all_bytes(),
        _ => return None,
    })
}

/// Built-in tokens in the order [`Mask::to_hashcat`] tries them.
const BUILTIN_TOKENS: [u8; 8] = [b'l', b'u', b'd', b'h', b'H', b's', b'a', b'b'];

/// One element of a mask or custom charset definition.
enum Token {
    /// `?x` for a built-in `x`.
    Builtin(CharSet),
    /// `?1`..`?4`, as a zero-based index.
    Custom(usize),
    /// A literal byte (including `?` from `??`).
    Literal(u8),
}

/// Split hashcat mask syntax into tokens. `what` names the input in errors.
fn tokenize(text: &[u8], what: &str) -> anyhow::Result<Vec<Token>> {
    let mut tokens = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let b = text[i];
        if b != b'?' {
            tokens.push(Token::Literal(b));
            i += 1;
            continue;
        }
        let Some(&t) = text.get(i + 1) else {
            bail!("{what}: dangling '?' at byte offset {i}");
        };
        let token = match t {
            b'?' => Token::Literal(b'?'),
            b'1'..=b'4' => Token::Custom((t - b'1') as usize),
            _ => match builtin(t) {
                Some(cs) => Token::Builtin(cs),
                None => bail!(
                    "{what}: unknown charset '?{}' at byte offset {i}",
                    char::from(t).escape_default()
                ),
            },
        };
        tokens.push(token);
        i += 2;
    }
    Ok(tokens)
}

/// The `?N` token for `cs`, assigning it a new custom slot unless an equal set
/// already has one.
fn custom_slot(cs: &CharSet, customs: &mut Vec<CharSet>) -> anyhow::Result<String> {
    let idx = match customs.iter().position(|c| c == cs) {
        Some(idx) => idx,
        None => {
            if customs.len() == MAX_CUSTOM_CHARSETS {
                bail!("mask needs more than {MAX_CUSTOM_CHARSETS} distinct custom charsets");
            }
            customs.push(cs.clone());
            customs.len() - 1
        }
    };
    Ok(format!("?{}", idx + 1))
}

/// Write a run of literal bytes: valid UTF-8 goes inline (with `?` escaped as
/// `??`), every other byte gets a custom slot of its own.
fn flush_literals(
    literals: &mut Vec<u8>,
    text: &mut String,
    customs: &mut Vec<CharSet>,
) -> anyhow::Result<()> {
    for chunk in literals.utf8_chunks() {
        for c in chunk.valid().chars() {
            if c == '?' {
                text.push_str("??");
            } else {
                text.push(c);
            }
        }
        for &b in chunk.invalid() {
            text.push_str(&custom_slot(&CharSet::custom(vec![b]), customs)?);
        }
    }
    literals.clear();
    Ok(())
}

/// A hashcat brute-force mask: one [`CharSet`] per candidate position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    positions: Vec<CharSet>,
}

impl Mask {
    /// Parse a mask in strict hashcat syntax (see the [module docs](self)).
    ///
    /// `custom` holds the charsets referenced by `?1`..`?4`, in that order; it
    /// may hold at most four. Referencing a custom charset that was not given,
    /// or one that is empty, is an error.
    ///
    /// ```
    /// use pwspaces::{CandidateSpace, CharSet, Mask};
    ///
    /// let mask = Mask::parse("pass?l?d", &[])?;
    /// assert_eq!(mask.len(), 6);
    /// assert!(mask.to_space().contains(&b"passa0".to_vec()));
    ///
    /// let abc = CharSet::from_hashcat("abc")?;
    /// let mask = Mask::parse("?1?1", &[abc])?;
    /// assert_eq!(mask.to_space().len(), 9.into());
    /// # anyhow::Ok(())
    /// ```
    pub fn parse(mask: &str, custom: &[CharSet]) -> anyhow::Result<Mask> {
        if custom.len() > MAX_CUSTOM_CHARSETS {
            bail!(
                "at most {MAX_CUSTOM_CHARSETS} custom charsets are supported, got {}",
                custom.len()
            );
        }
        let positions = tokenize(mask.as_bytes(), "mask")?
            .into_iter()
            .map(|token| match token {
                Token::Builtin(cs) => Ok(cs),
                Token::Literal(b) => Ok(CharSet::custom(vec![b])),
                Token::Custom(idx) => match custom.get(idx) {
                    None => Err(anyhow!(
                        "mask references custom charset ?{} but only {} were given",
                        idx + 1,
                        custom.len()
                    )),
                    Some(cs) if cs.is_empty() => {
                        Err(anyhow!("custom charset ?{} is empty", idx + 1))
                    }
                    Some(cs) => Ok(cs.clone()),
                },
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Mask { positions })
    }

    /// Build a mask directly from its positions.
    pub fn from_positions(positions: Vec<CharSet>) -> Mask {
        Mask { positions }
    }

    /// The charset of each position, in order.
    pub fn positions(&self) -> &[CharSet] {
        &self.positions
    }

    /// Number of positions, which is the length of every candidate.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the mask has no positions (it then describes the single empty
    /// candidate).
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The space of all candidates matching the mask: a single Cartesian
    /// product of the positions, in order.
    ///
    /// A mask with no positions yields the single empty candidate; a mask with
    /// an empty position (only possible via [`Mask::from_positions`]) yields
    /// the empty space.
    pub fn to_space(&self) -> CartesianSpace {
        CartesianSpace::from_charsets(&self.positions)
    }

    /// Render the mask as hashcat mask text plus the custom charsets it
    /// references as `?1`..`?4`.
    ///
    /// Each position becomes, in order of preference:
    /// - a built-in token (`?l`, `?u`, `?d`, `?h`, `?H`, `?s`, `?a`, `?b`) if
    ///   its set equals that built-in;
    /// - a literal byte if it holds exactly one byte (`?` is written `??`).
    ///   Literal bytes are written inline when they form valid UTF-8 together
    ///   with neighbouring literal positions, since the text is a `String`;
    ///   other single bytes are treated like any other custom set;
    /// - otherwise a custom slot, reusing the slot of an equal set.
    ///
    /// Fails if more than four distinct custom sets are needed or a position
    /// is empty. The result round-trips:
    /// `Mask::parse(&text, &customs)? == mask`.
    pub fn to_hashcat(&self) -> anyhow::Result<(String, Vec<CharSet>)> {
        let mut text = String::new();
        let mut customs: Vec<CharSet> = Vec::new();
        let mut literals: Vec<u8> = Vec::new();

        for (i, cs) in self.positions.iter().enumerate() {
            if cs.is_empty() {
                bail!("position {i} has an empty charset and cannot be written as a mask");
            }
            if cs.len() == 1 {
                literals.push(cs.iter().next().expect("one byte"));
                continue;
            }
            flush_literals(&mut literals, &mut text, &mut customs)?;
            let token = BUILTIN_TOKENS
                .iter()
                .find(|&&t| builtin(t).as_ref() == Some(cs));
            match token {
                Some(&t) => {
                    text.push('?');
                    text.push(char::from(t));
                }
                None => {
                    let s = custom_slot(cs, &mut customs)?;
                    text.push_str(&s);
                }
            }
        }
        flush_literals(&mut literals, &mut text, &mut customs)?;
        Ok((text, customs))
    }
}

impl From<&Mask> for CartesianSpace {
    fn from(mask: &Mask) -> CartesianSpace {
        mask.to_space()
    }
}

impl CharSet {
    /// Parse a hashcat custom charset definition, the argument of `-1`..`-4`.
    ///
    /// The definition may use the built-in tokens `?l ?u ?d ?h ?H ?s ?a ?b`,
    /// `??` for a literal `?`, and literal bytes; the result is their union.
    /// References to other custom charsets (`?1`..`?4`) and empty definitions
    /// are errors. Built-in variants are returned when the union equals one.
    ///
    /// ```
    /// use pwspaces::CharSet;
    ///
    /// let cs = CharSet::from_hashcat("?l?d")?;
    /// assert_eq!(cs, CharSet::Lower.union(&CharSet::Digits));
    /// assert_eq!(CharSet::from_hashcat("0123456789abcdef")?, CharSet::HexLower);
    /// assert!(CharSet::from_hashcat("?1").is_err());
    /// # anyhow::Ok(())
    /// ```
    pub fn from_hashcat(def: &str) -> anyhow::Result<CharSet> {
        let mut result = CharSet::custom(Vec::new());
        for token in tokenize(def.as_bytes(), "custom charset")? {
            let cs = match token {
                Token::Builtin(cs) => cs,
                Token::Literal(b) => CharSet::custom(vec![b]),
                Token::Custom(idx) => bail!(
                    "custom charset definition may not reference custom charset ?{}",
                    idx + 1
                ),
            };
            result = result.union(&cs);
        }
        if result.is_empty() {
            bail!("custom charset definition is empty");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::CandidateSpace;
    use rust_decimal::Decimal;

    fn space_len(mask: &str, custom: &[CharSet]) -> Decimal {
        Mask::parse(mask, custom).unwrap().to_space().len()
    }

    fn bytes(cs: &CharSet) -> Vec<u8> {
        let mut v: Vec<u8> = cs.iter().collect();
        v.sort_unstable();
        v
    }

    fn sorted(s: &[u8]) -> Vec<u8> {
        let mut v = s.to_vec();
        v.sort_unstable();
        v
    }

    #[test]
    fn builtin_byte_sets_match_hashcat() {
        let one = |m: &str| {
            let mask = Mask::parse(m, &[]).unwrap();
            assert_eq!(mask.len(), 1);
            bytes(&mask.positions()[0])
        };
        assert_eq!(one("?l"), b"abcdefghijklmnopqrstuvwxyz".to_vec());
        assert_eq!(one("?u"), b"ABCDEFGHIJKLMNOPQRSTUVWXYZ".to_vec());
        assert_eq!(one("?d"), b"0123456789".to_vec());
        assert_eq!(one("?h"), b"0123456789abcdef".to_vec());
        assert_eq!(one("?H"), b"0123456789ABCDEF".to_vec());
        let special = b" !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
        assert_eq!(special.len(), 33);
        assert_eq!(one("?s"), sorted(special));
        // ?s is exactly the printable ASCII bytes that are not alphanumeric
        let expected: Vec<u8> = (0x20..=0x7e)
            .filter(|b: &u8| !b.is_ascii_alphanumeric())
            .collect();
        assert_eq!(one("?s"), expected);
        // ?a is all printable ASCII, 0x20..=0x7e
        assert_eq!(one("?a"), (0x20..=0x7e).collect::<Vec<u8>>());
        assert_eq!(one("?b"), (0..=255).collect::<Vec<u8>>());

        // and the named variants are used where they exist
        let p = Mask::parse("?l?u?d?h?H?s?a", &[]).unwrap();
        assert!(matches!(p.positions()[0], CharSet::Lower));
        assert!(matches!(p.positions()[1], CharSet::Upper));
        assert!(matches!(p.positions()[2], CharSet::Digits));
        assert!(matches!(p.positions()[3], CharSet::HexLower));
        assert!(matches!(p.positions()[4], CharSet::HexUpper));
        assert!(matches!(p.positions()[5], CharSet::Special));
        assert!(matches!(p.positions()[6], CharSet::AllPrintable));
    }

    #[test]
    fn space_sizes() {
        assert_eq!(space_len("?d?d?d?d?d", &[]), Decimal::from(100_000));
        assert_eq!(space_len("?l?l?l?d", &[]), Decimal::from(175_760));
        assert_eq!(space_len("?a?a", &[]), Decimal::from(9025));
        assert_eq!(space_len("?b", &[]), Decimal::from(256));
        assert_eq!(space_len("?h?H", &[]), Decimal::from(256));
    }

    #[test]
    fn literals() {
        let mask = Mask::parse("pass?l?d", &[]).unwrap();
        assert_eq!(mask.len(), 6);
        for (i, b) in b"pass".iter().enumerate() {
            assert_eq!(mask.positions()[i], CharSet::custom(vec![*b]));
            assert_eq!(mask.positions()[i].len(), 1);
        }
        let space = mask.to_space();
        assert!(space.contains(&b"passa0".to_vec()));
        assert!(!space.contains(&b"Passa0".to_vec()));
        assert_eq!(space.len(), Decimal::from(260));

        let q = Mask::parse("??", &[]).unwrap();
        assert_eq!(q.positions(), &[CharSet::custom(vec![b'?'])]);

        // multi-byte UTF-8 becomes one literal position per byte
        let m = Mask::parse("ä?d", &[]).unwrap();
        assert_eq!(m.len(), 3);
        assert!(m.to_space().contains(&"ä1".as_bytes().to_vec()));
    }

    #[test]
    fn caret_is_a_literal() {
        let mask = Mask::parse("?d^5", &[]).unwrap();
        assert_eq!(
            mask.positions(),
            &[
                CharSet::Digits,
                CharSet::custom(vec![b'^']),
                CharSet::custom(vec![b'5']),
            ]
        );
        assert!(mask.to_space().contains(&b"7^5".to_vec()));
    }

    #[test]
    fn syntax_errors() {
        assert!(Mask::parse("?d?", &[]).is_err());
        assert!(Mask::parse("?", &[]).is_err());
        let err = Mask::parse("ab?x", &[]).unwrap_err().to_string();
        assert!(err.contains("?x") && err.contains("offset 2"), "{err}");
        assert!(Mask::parse("?5", &[]).is_err());
        assert!(Mask::parse("?L", &[]).is_err());
    }

    #[test]
    fn custom_charsets() {
        assert!(Mask::parse("?1", &[]).is_err());
        let abc = CharSet::from_hashcat("abc").unwrap();
        assert_eq!(
            space_len("?1?1", std::slice::from_ref(&abc)),
            Decimal::from(9)
        );
        // ?2 without a second charset
        assert!(Mask::parse("?1?2", std::slice::from_ref(&abc)).is_err());
        let four = vec![abc.clone(), CharSet::Digits, CharSet::Upper, CharSet::Lower];
        assert_eq!(
            space_len("?1?2?3?4", &four),
            Decimal::from(3 * 10 * 26 * 26)
        );
        let five = vec![abc.clone(); 5];
        assert!(Mask::parse("?1", &five).is_err());
        // referencing an empty custom charset is an error
        assert!(Mask::parse("?1", &[CharSet::custom(Vec::new())]).is_err());
        // unused custom charsets are fine
        assert_eq!(space_len("?d", &four), Decimal::from(10));
    }

    #[test]
    fn charset_from_hashcat() {
        let cs = CharSet::from_hashcat("?l?d").unwrap();
        assert_eq!(cs.len(), 36);
        assert_eq!(cs, CharSet::Lower.union(&CharSet::Digits));
        assert!(CharSet::from_hashcat("?1").is_err());
        assert!(CharSet::from_hashcat("ab?3").is_err());
        assert!(CharSet::from_hashcat("").is_err());
        assert!(CharSet::from_hashcat("a?").is_err());
        assert!(CharSet::from_hashcat("?q").is_err());
        // de-duplicated, ?? is a literal '?'
        assert_eq!(
            CharSet::from_hashcat("aab??").unwrap(),
            CharSet::custom_str("ab?")
        );
        assert_eq!(CharSet::from_hashcat("aab??").unwrap().len(), 3);
        // ?s already contains '?' and '_'
        assert_eq!(CharSet::from_hashcat("?s??_").unwrap(), CharSet::Special);
        // canonical variant when possible
        assert!(matches!(
            CharSet::from_hashcat("?l?u?d?s").unwrap(),
            CharSet::AllPrintable
        ));
        assert!(matches!(
            CharSet::from_hashcat("?dabcdef").unwrap(),
            CharSet::HexLower
        ));
        assert_eq!(CharSet::from_hashcat("?b").unwrap().len(), 256);
    }

    fn round_trip(mask: &Mask) -> (String, Vec<CharSet>) {
        let (text, customs) = mask.to_hashcat().unwrap();
        let back = Mask::parse(&text, &customs).unwrap();
        assert_eq!(&back, mask, "round trip of {text:?}");
        (text, customs)
    }

    #[test]
    fn to_hashcat_round_trips() {
        for text in [
            "",
            "?d?d?d?d?d",
            "pass?l?d",
            "?a?a",
            "?b?h?H?s?u",
            "??a??",
            "?d^5",
            "ä?d",
        ] {
            let mask = Mask::parse(text, &[]).unwrap();
            let (out, customs) = round_trip(&mask);
            assert_eq!(out, text);
            assert!(customs.is_empty());
        }

        // custom slots, reused for equal sets regardless of byte order
        let mask = Mask::from_positions(vec![
            CharSet::custom_str("abc"),
            CharSet::Digits,
            CharSet::custom_str("cba"),
            CharSet::custom_str("xy"),
            CharSet::custom(vec![b'?']),
        ]);
        let (text, customs) = round_trip(&mask);
        assert_eq!(text, "?1?d?1?2??");
        assert_eq!(
            customs,
            vec![CharSet::custom_str("abc"), CharSet::custom_str("xy")]
        );

        // built-ins expressed as custom sets are recognised
        let mask = Mask::from_positions(vec![
            CharSet::custom_str("zyxwvutsrqponmlkjihgfedcba"),
            CharSet::custom((0..=255u8).rev().collect::<Vec<u8>>()),
        ]);
        let (text, customs) = round_trip(&mask);
        assert_eq!(text, "?l?b");
        assert!(customs.is_empty());

        // parsed with customs
        let customs_in = vec![
            CharSet::from_hashcat("?l?d").unwrap(),
            CharSet::from_hashcat("!@#").unwrap(),
        ];
        let mask = Mask::parse("?1?2x?1", &customs_in).unwrap();
        let (text, customs) = round_trip(&mask);
        assert_eq!(text, "?1?2x?1");
        assert_eq!(customs, customs_in);

        // bytes that are not valid UTF-8 get custom slots
        let mask = Mask::from_positions(vec![
            CharSet::custom(vec![b'a']),
            CharSet::custom(vec![0xff]),
            CharSet::Digits,
        ]);
        let (text, customs) = round_trip(&mask);
        assert_eq!(text, "a?1?d");
        assert_eq!(customs, vec![CharSet::custom(vec![0xff])]);
    }

    #[test]
    fn to_hashcat_errors() {
        let five: Vec<CharSet> = ["ab", "cd", "ef", "gh", "ij"]
            .iter()
            .map(|s| CharSet::custom_str(s))
            .collect();
        assert!(Mask::from_positions(five.clone()).to_hashcat().is_err());
        // four distinct sets are fine, even when repeated
        let mut four = five[..4].to_vec();
        four.extend(five[..4].iter().cloned());
        round_trip(&Mask::from_positions(four));

        assert!(
            Mask::from_positions(vec![CharSet::custom(Vec::new())])
                .to_hashcat()
                .is_err()
        );
    }

    #[test]
    fn empty_mask_is_single_empty_candidate() {
        let mask = Mask::parse("", &[]).unwrap();
        assert!(mask.is_empty());
        let space = mask.to_space();
        assert_eq!(space, CartesianSpace::from_charsets(&[]));
        assert_eq!(space.len(), Decimal::ONE);
        assert!(space.contains(&Vec::new()));
        assert_eq!(CartesianSpace::from(&mask), space);
    }
}
