pub mod cartesian;
pub mod charset;
pub mod wordlist;

pub trait CandidateSpace {
    /// iterate over elements in the space
    fn iter(&self) -> impl Iterator;
    /// number of elements in the space
    fn len(&self) -> usize;
    /// split off a subspace of at least a certain size, if possibile
    fn split_off(&self, min_size: usize) -> Option<impl CandidateSpace>;
}
