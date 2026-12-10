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
    /// Split off a subspace of at least `size` elements.
    ///
    /// The returned space contains at least `size` candidates whenever the
    /// remaining space does. If fewer than `size` elements remain, the whole
    /// remaining space is returned and `self` is emptied. Elements moved into
    /// the returned space are removed from `self`.
    ///
    /// Guarantees:
    /// - splitting a non-empty space returns a non-empty space, so repeatedly
    ///   splitting always makes progress and eventually empties the space;
    /// - `size` is rounded up to a whole number and values below one are
    ///   treated as one, so fractional or zero sizes never yield empty chunks;
    /// - an implementation that cannot cut at arbitrary boundaries may return
    ///   more than `size`.
    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace>;
    /// check if the space contains the given password candidate
    fn contains(&self, candidate: &PasswordCandidate) -> bool;
    /// Convert this space back into a serializable [`ConcreteSpace`].
    fn to_concrete(&self) -> ConcreteSpace;
}
