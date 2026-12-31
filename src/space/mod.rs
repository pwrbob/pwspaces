//! Concrete candidate space implementations.
//!
//! [`ConcreteSpace`] is the serializable union of all concrete spaces. Its
//! variants are added as the corresponding spaces are ported from the v0.4
//! reference snapshot.

mod cartesian;
mod charset;
mod hexbytes;
mod index_set;
mod inline_wordlist;
mod wordlist;

pub use cartesian::{CartesianSet, CartesianSpace};
pub(crate) use cartesian::{ProductMask, intersect, product_size};
pub use charset::CharSet;
pub use index_set::IndexSet;
pub use inline_wordlist::InlineWordListSpace;
pub use wordlist::WordListSpace;

use crate::{CandidateSpace, PasswordCandidate};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// An enum of all concrete [`CandidateSpace`] implementations.
///
/// This serves as both the serializable representation and a runtime type
/// that implements [`CandidateSpace`] by delegating to the inner variant.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum ConcreteSpace {
    Cartesian(CartesianSpace),
    Wordlist(WordListSpace),
    InlineWordlist(InlineWordListSpace),
}

impl ConcreteSpace {
    /// Convert this into a `Box<dyn CandidateSpace>`.
    pub fn into_boxed(self) -> Box<dyn CandidateSpace> {
        Box::new(self)
    }
}

impl CandidateSpace for ConcreteSpace {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_> {
        match self {
            Self::Cartesian(cs) => cs.iter(),
            Self::Wordlist(ws) => ws.iter(),
            Self::InlineWordlist(iw) => iw.iter(),
        }
    }

    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>> {
        match self {
            Self::Cartesian(cs) => cs.get_range(range),
            Self::Wordlist(ws) => ws.get_range(range),
            Self::InlineWordlist(iw) => iw.get_range(range),
        }
    }

    fn len(&self) -> Decimal {
        match self {
            Self::Cartesian(cs) => cs.len(),
            Self::Wordlist(ws) => ws.len(),
            Self::InlineWordlist(iw) => iw.len(),
        }
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        match self {
            Self::Cartesian(cs) => cs.split_off(size),
            Self::Wordlist(ws) => ws.split_off(size),
            Self::InlineWordlist(iw) => iw.split_off(size),
        }
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        match self {
            Self::Cartesian(cs) => cs.contains(candidate),
            Self::Wordlist(ws) => ws.contains(candidate),
            Self::InlineWordlist(iw) => iw.contains(candidate),
        }
    }

    fn to_concrete(&self) -> ConcreteSpace {
        self.clone()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_concrete_space_json_inline_wordlist() {
        let space = ConcreteSpace::InlineWordlist(InlineWordListSpace::new(vec![
            b"password".to_vec(),
            b"admin".to_vec(),
        ]));
        let json = serde_json::to_string(&space).unwrap();
        assert_eq!(
            json,
            r#"{"type":"inline_wordlist","words":["password","admin"]}"#
        );
        let back: ConcreteSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(
            back.iter().collect::<Vec<_>>(),
            space.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_concrete_space_json_cartesian() {
        let space = ConcreteSpace::Cartesian(CartesianSpace::from_charsets(&[CharSet::Digits]));
        let json = serde_json::to_string(&space).unwrap();
        assert_eq!(json, r#"{"type":"cartesian","sets":[["digits"]]}"#);
        let back: ConcreteSpace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), Decimal::from(10));
    }
}
