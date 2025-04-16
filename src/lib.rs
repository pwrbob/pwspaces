use std::ops::Range;

/// Module containing various password candidate spaces
pub mod pwspaces;
/// General wordlist functionality like indexing, reading, etc.
pub mod wordlist;

pub use pwspaces::CharSet;

type PasswordCandidate = Vec<u8>;

pub trait CandidateSpace {
    /// iterate over elements in the space
    fn iter(&self) -> impl Iterator<Item = PasswordCandidate>;
    /// get a certain range of elements in the space
    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>>;
    /// number of elements in the space
    fn len(&self) -> usize;
    /// Split off a subspace of at least a certain size, if possibile.
    /// The result could be smaller, if the space is too small.
    fn split_off(&mut self, size: usize) -> Option<impl CandidateSpace>;
    /// check if the space contains the given password candidate
    fn contains(&self, candidate: &PasswordCandidate) -> bool;
}
