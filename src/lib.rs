/// Module containing various password candidate spaces
pub mod pwspaces;
/// General wordlist functionality like indexing, reading, etc.
pub mod wordlist;

type PasswordCandidate = Vec<u8>;

pub trait CandidateSpace {
    /// iterate over elements in the space
    fn iter(&self) -> impl Iterator;
    /// number of elements in the space
    fn len(&self) -> usize;
    /// split off a subspace of at least a certain size, if possibile
    fn split_off(&self, min_size: usize) -> Option<impl CandidateSpace>;
}
