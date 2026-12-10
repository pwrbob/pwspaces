//! Concrete candidate space implementations.
//!
//! [`ConcreteSpace`] is the serializable union of all concrete spaces. Its
//! variants are added as the corresponding spaces are ported from the v0.4
//! reference snapshot.

mod cartesian;
mod charset;
mod wordlist;

pub use cartesian::CartesianSpace;
pub use charset::CharSet;
pub use wordlist::WordListSpace;

use crate::{CandidateSpace, PasswordCandidate};
use rust_decimal::Decimal;
use std::ops::Range;

/// An enum of all concrete [`CandidateSpace`] implementations.
///
/// This serves as both the serializable representation and a runtime type
/// that implements [`CandidateSpace`] by delegating to the inner variant.
#[derive(Clone)]
pub enum ConcreteSpace {
    Cartesian(CartesianSpace),
    Wordlist(WordListSpace),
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
        }
    }

    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>> {
        match self {
            Self::Cartesian(cs) => cs.get_range(range),
            Self::Wordlist(ws) => ws.get_range(range),
        }
    }

    fn len(&self) -> Decimal {
        match self {
            Self::Cartesian(cs) => cs.len(),
            Self::Wordlist(ws) => ws.len(),
        }
    }

    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace> {
        match self {
            Self::Cartesian(cs) => cs.split_off(size),
            Self::Wordlist(ws) => ws.split_off(size),
        }
    }

    fn contains(&self, candidate: &PasswordCandidate) -> bool {
        match self {
            Self::Cartesian(cs) => cs.contains(candidate),
            Self::Wordlist(ws) => ws.contains(candidate),
        }
    }

    fn to_concrete(&self) -> ConcreteSpace {
        self.clone()
    }
}
