use rust_decimal::Decimal;
use std::ops::Range;

/// Module containing various password candidate spaces
pub mod space;
/// General wordlist functionality like indexing, reading, etc.
pub mod wordlist;

pub use space::CartesianSpace;
pub use space::CharSet;
pub use space::ConcreteSpace;
pub use space::WordListSpace;

/// A single password candidate (raw bytes).
pub type PasswordCandidate = Vec<u8>;

/// Trait that all password candidate spaces must implement.
///
/// The trait is object-safe so that spaces of different types can be stored
/// together and split results can be handed back as `Box<dyn CandidateSpace>`.
/// It also requires `Send + Sync` because spaces are shared with worker threads.
pub trait CandidateSpace: Send + Sync {
    /// iterate over elements in the space
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_>;
    /// get a certain range of elements in the space
    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>>;
    /// number of elements in the space
    fn len(&self) -> Decimal;
    /// whether the space contains no elements
    fn is_empty(&self) -> bool {
        self.len() == Decimal::ZERO
    }
    /// Split off a subspace sized as closely as possible to `size` elements.
    ///
    /// The exact contract (at most vs at least `size`) is still to be settled;
    /// see `new/docs/decisions.md`, entry 3.
    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace>;
    /// check if the space contains the given password candidate
    fn contains(&self, candidate: &PasswordCandidate) -> bool;
    /// Convert this space back into a serializable [`ConcreteSpace`].
    fn to_concrete(&self) -> ConcreteSpace;
}
