use rust_decimal::Decimal;
use std::ops::Range;

/// Bloom filter prefilter for wordlists.
pub mod bloom;
/// Set operations over candidate spaces.
pub mod setops;
/// Module containing various password candidate spaces
pub mod space;
/// General wordlist functionality like indexing, reading, etc.
pub mod wordlist;

pub use bloom::Bloom;
pub use setops::{DifferenceStats, Fact, FactRelation, FactSide, difference};
pub use space::CartesianSpace;
pub use space::CharSet;
pub use space::ConcreteSpace;
pub use space::IndexSet;
pub use space::InlineWordListSpace;
pub use space::WordListSpace;
pub use wordlist::WordListSummary;

/// A single password candidate (raw bytes).
pub type PasswordCandidate = Vec<u8>;

/// Round a requested split size up to a whole number of at least one, matching
/// the at-least contract of [`CandidateSpace::split_off`].
pub(crate) fn split_size(size: Decimal) -> Decimal {
    size.max(Decimal::ONE).ceil()
}

/// Trait that all password candidate spaces must implement.
///
/// The trait is object-safe so that spaces of different types can be stored
/// together and split results can be handed back as `Box<dyn CandidateSpace>`.
/// It also requires `Send + Sync` because spaces are shared with worker threads.
pub trait CandidateSpace: Send + Sync {
    /// Iterate over elements in the space.
    ///
    /// Iteration has no error channel: for spaces backed by files, an I/O
    /// failure ends the iteration early. Use [`CandidateSpace::get_range`],
    /// or [`WordListSpace::stream`], when completeness must be checked.
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_>;
    /// Get a range of elements in the space.
    ///
    /// The range is clamped to the size of the space, so a range extending past
    /// the end yields the elements that exist. `None` is reserved for failures
    /// such as unreadable backing files.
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
    ///
    /// There is no error channel: for spaces backed by files, `false` can also
    /// mean that the files could not be read. Use
    /// [`WordListSpace::try_contains`] when that matters.
    fn contains(&self, candidate: &PasswordCandidate) -> bool;
    /// Convert this space back into a serializable [`ConcreteSpace`].
    fn to_concrete(&self) -> ConcreteSpace;
}
