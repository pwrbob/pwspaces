//! Set operations over concrete candidate spaces.
//!
//! [`difference`] subtracts a list of coverage spaces from a base space and
//! streams the kept candidates into a sink. Duplicates cannot occur: wordlists
//! and inline lists are de-duplicated, and cartesian spaces are unions of
//! pairwise disjoint products.
//!
//! Strategies by base/coverage pair:
//!
//! | base \ coverage | wordlist | inline | cartesian |
//! |---|---|---|---|
//! | **wordlist** | sorted merge over `sorted.txt` | sorted merge in memory | membership predicate |
//! | **cartesian** | bloom prefilter + exact sorted lookup | hash-set membership | structural analysis + membership predicate |
//! | **inline** | bloom prefilter + exact sorted lookup | hash-set membership | membership predicate |
//!
//! Cartesian bases additionally use structural subset/disjointness analysis to
//! skip whole members without enumerating them.
//!
//! Coverages are applied exactly. The only coverage that can be skipped is a
//! wordlist without a sorted index: it is recorded in
//! [`DifferenceStats::skipped`], and the result is then an over-approximation
//! (some candidates that the skipped coverage would have removed are emitted).
//! I/O failures are returned as errors, never downgraded to skips.
//!
//! Containment and disjointness between the base and a coverage are discovered
//! as a byproduct and reported in [`DifferenceStats::facts`]; callers decide
//! whether to persist them.
//!
//! For a wordlist base, [`DifferenceStats::kept_ranges`] gives the kept
//! positions as inclusive index ranges, so the result can be used as a
//! [`WordListSpace::from_ranges`] view instead of materialising the words.
//! [`DifferenceStats::coverage`] reports, per coverage, how many base
//! candidates it matched. These counts never slow the difference down: a
//! count that would need an extra pass over a wordlist coverage (a wordlist
//! coverage of a cartesian base with members removed structurally) is `None`
//! unless [`DifferenceOptions::force_coverage_counts`] is set via
//! [`difference_with`].

use crate::bloom::Bloom;
use crate::space::{CartesianSet, CharSet};
use crate::wordlist::SortedIndexReader;
use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate, WordListSpace};
use anyhow::anyhow;
use rust_decimal::Decimal;
use std::collections::HashSet;
use std::iter::Peekable;

/// How two spaces relate, as discovered while computing a difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactRelation {
    /// left ⊇ right
    Contains,
    /// left ∩ right = ∅
    Disjoint,
}

/// Which space of a [`difference`] call a [`Fact`] refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactSide {
    Base,
    Coverage(usize),
}

/// A containment or disjointness fact between the base and one coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fact {
    pub left: FactSide,
    pub right: FactSide,
    pub relation: FactRelation,
}

/// The outcome of [`difference`].
#[derive(Debug)]
pub struct DifferenceStats {
    /// Candidates in the base space (`base.len()`).
    pub base_count: Decimal,
    /// Candidates written to the sink.
    pub kept_count: Decimal,
    /// Indexes of coverages that could not be applied because they have no
    /// sorted index. The result is then a superset of the true difference.
    pub skipped: Vec<usize>,
    /// Containment/disjointness facts discovered as a byproduct.
    pub facts: Vec<Fact>,
    /// The kept positions of a wordlist base, as inclusive `(start, end)`
    /// ranges of original wordlist indices: ascending, non-overlapping and
    /// coalesced (adjacent kept indices form one range). They lie inside the
    /// base's own ranges, so `WordListSpace::from_ranges(base_wordlist,
    /// &kept_ranges)` iterates exactly what the sink received, in the same
    /// order, and the range lengths sum to `kept_count`.
    ///
    /// `Some(vec![])` when nothing is kept; `None` for cartesian and inline
    /// bases, which have no wordlist positions.
    pub kept_ranges: Option<Vec<(u32, u32)>>,
    /// Per-coverage statistics, parallel to the `coverages` argument (same
    /// length, same order).
    pub coverage: Vec<CoverageStats>,
}

/// Statistics for one coverage of a [`difference`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageStats {
    /// Number of base candidates this coverage matches, i.e. `|base ∩ coverage|`.
    ///
    /// A candidate matched by several coverages counts once for each of them,
    /// so the sum over all coverages can exceed `base_count - kept_count`.
    /// A skipped coverage (see [`DifferenceStats::skipped`]) reports
    /// `Some(0)`.
    ///
    /// `None` only when the count would cost work the difference does not
    /// otherwise do: a wordlist coverage of a cartesian base where at least
    /// one base member was removed structurally (without enumeration),
    /// including the early exits where every member is. Counting its matches
    /// in those members would need an extra pass over the coverage's words.
    /// Set [`DifferenceOptions::force_coverage_counts`] to pay for that pass
    /// and always get `Some`. Every other count is `Some` and exact.
    ///
    /// A `Decimal` like `base_count`, because a cartesian coverage of a
    /// cartesian base can match more candidates than fit in a `u64`.
    pub removed_from_base: Option<Decimal>,
}

/// Options for [`difference_with`].
#[derive(Debug, Clone, Default)]
pub struct DifferenceOptions {
    /// Compute every per-coverage count exactly, even when that needs an
    /// extra pass over a wordlist coverage. Off by default.
    pub force_coverage_counts: bool,
}

/// Subtract `coverages` from `base`, passing every kept candidate to `sink`.
///
/// The sink receives raw candidate bytes without a trailing newline. For
/// wordlist bases the kept candidates are emitted in original file order.
///
/// Equivalent to [`difference_with`] with default [`DifferenceOptions`].
pub fn difference(
    base: &ConcreteSpace,
    coverages: &[ConcreteSpace],
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    difference_with(base, coverages, &DifferenceOptions::default(), sink)
}

/// [`difference`] with explicit [`DifferenceOptions`].
pub fn difference_with(
    base: &ConcreteSpace,
    coverages: &[ConcreteSpace],
    options: &DifferenceOptions,
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    match base {
        ConcreteSpace::Wordlist(ws) => wordlist_difference(ws, coverages, sink),
        ConcreteSpace::Cartesian(_) | ConcreteSpace::InlineWordlist(_) => {
            enumerated_difference(base, coverages, options, sink)
        }
    }
}

/// A membership predicate over coverage spaces.
type PredFn<'a> = Box<dyn Fn(&[u8]) -> bool + 'a>;

/// A coverage that provides a sorted stream of distinct words to merge against.
struct MergeCov<'a> {
    idx: usize,
    words: Peekable<Box<dyn Iterator<Item = anyhow::Result<PasswordCandidate>> + 'a>>,
    /// distinct coverage words consumed
    distinct: u64,
    /// distinct coverage words that appeared in the base
    matched_in_base: u64,
    /// distinct base words matched by this coverage
    base_hits: u64,
}

/// A coverage tested per base word.
struct PredCov<'a> {
    idx: usize,
    predicate: PredFn<'a>,
    base_hits: u64,
}

/// A one-bit-per-word kept map over the base wordlist (by original index).
struct WordBitmap {
    bits: Vec<u64>,
}

impl WordBitmap {
    fn new(len: usize) -> WordBitmap {
        WordBitmap {
            bits: vec![0u64; len.div_ceil(64)],
        }
    }

    fn set(&mut self, i: u32) {
        self.bits[(i / 64) as usize] |= 1u64 << (i % 64);
    }

    fn get(&self, i: u32) -> bool {
        self.bits[(i / 64) as usize] & (1u64 << (i % 64)) != 0
    }
}

/// Classify a coverage for the sorted-merge strategy.
enum SortedCov<'a> {
    Merge(Peekable<Box<dyn Iterator<Item = anyhow::Result<PasswordCandidate>> + 'a>>),
    Predicate(PredFn<'a>),
    /// The coverage cannot be applied exactly and must be skipped.
    Unsupported,
}

fn classify_sorted_cov<'a>(cov: &'a ConcreteSpace) -> anyhow::Result<SortedCov<'a>> {
    Ok(match cov {
        ConcreteSpace::Wordlist(ws) => {
            let Some(sorted) = ws.wordlist().stream_sorted()? else {
                // No sorted index: cannot merge exactly.
                return Ok(SortedCov::Unsupported);
            };
            // Restrict to the coverage's own index ranges; words are unique.
            let words = sorted.filter_map(move |r| match r {
                Ok((word, idx)) => {
                    if ws.indices_contain(idx) {
                        Some(Ok(word))
                    } else {
                        None
                    }
                }
                Err(e) => Some(Err(e)),
            });
            let words: Box<dyn Iterator<Item = anyhow::Result<PasswordCandidate>> + 'a> =
                Box::new(words);
            SortedCov::Merge(words.peekable())
        }
        ConcreteSpace::InlineWordlist(iws) => {
            let mut words: Vec<PasswordCandidate> = iws.iter().collect();
            words.sort();
            let words: Box<dyn Iterator<Item = anyhow::Result<PasswordCandidate>> + 'a> = Box::new(
                words
                    .into_iter()
                    .map(Ok::<PasswordCandidate, anyhow::Error>),
            );
            SortedCov::Merge(words.peekable())
        }
        ConcreteSpace::Cartesian(cs) => {
            SortedCov::Predicate(Box::new(move |word: &[u8]| cs.contains_candidate(word)))
        }
    })
}

fn wordlist_difference(
    base: &WordListSpace,
    coverages: &[ConcreteSpace],
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    let mut stats = DifferenceStats {
        base_count: base.len(),
        kept_count: Decimal::ZERO,
        skipped: Vec::new(),
        facts: Vec::new(),
        kept_ranges: None,
        coverage: Vec::new(),
    };

    let Some(sorted) = base.wordlist().stream_sorted()? else {
        return Err(anyhow!(
            "wordlist base space has no sorted index; re-import it"
        ));
    };

    let mut merge_covs: Vec<MergeCov> = Vec::new();
    let mut pred_covs: Vec<PredCov> = Vec::new();
    for (idx, cov) in coverages.iter().enumerate() {
        match classify_sorted_cov(cov)? {
            SortedCov::Merge(words) => merge_covs.push(MergeCov {
                idx,
                words,
                distinct: 0,
                matched_in_base: 0,
                base_hits: 0,
            }),
            SortedCov::Predicate(predicate) => pred_covs.push(PredCov {
                idx,
                predicate,
                base_hits: 0,
            }),
            SortedCov::Unsupported => stats.skipped.push(idx),
        }
    }

    let mut kept = WordBitmap::new(base.wordlist().len());
    let mut base_distinct: u64 = 0;

    for item in sorted {
        let (word, idx) = item?;
        if !base.indices_contain(idx) {
            // Not part of the base space; leave coverage cursors untouched.
            continue;
        }
        base_distinct += 1;
        let mut covered = false;

        for cov in merge_covs.iter_mut() {
            loop {
                match cov.words.peek() {
                    Some(Ok(cw)) if cw.as_slice() < word.as_slice() => {
                        cov.words.next();
                        cov.distinct += 1;
                    }
                    Some(Err(_)) => {
                        let err = cov.words.next().unwrap().unwrap_err();
                        return Err(err);
                    }
                    _ => break,
                }
            }
            if let Some(Ok(cw)) = cov.words.peek()
                && cw.as_slice() == word.as_slice()
            {
                covered = true;
                cov.base_hits += 1;
                cov.matched_in_base += 1;
                cov.words.next();
                cov.distinct += 1;
            }
        }

        for pc in pred_covs.iter_mut() {
            if (pc.predicate)(&word) {
                covered = true;
                pc.base_hits += 1;
            }
        }

        if !covered {
            kept.set(idx);
        }
    }

    // Drain coverage streams so their distinct counts are complete.
    for cov in merge_covs.iter_mut() {
        for item in cov.words.by_ref() {
            item?;
            cov.distinct += 1;
        }
    }

    for cov in &merge_covs {
        if cov.distinct > 0 && cov.matched_in_base == cov.distinct {
            stats.facts.push(Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(cov.idx),
                relation: FactRelation::Contains,
            });
        }
        if base_distinct > 0 && cov.base_hits == base_distinct {
            stats.facts.push(Fact {
                left: FactSide::Coverage(cov.idx),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            });
        }
        if base_distinct > 0 && cov.distinct > 0 && cov.base_hits == 0 {
            stats.facts.push(Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(cov.idx),
                relation: FactRelation::Disjoint,
            });
        }
    }
    for pc in &pred_covs {
        if base_distinct > 0 && pc.base_hits == base_distinct {
            stats.facts.push(Fact {
                left: FactSide::Coverage(pc.idx),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            });
        }
        if base_distinct > 0 && pc.base_hits == 0 {
            stats.facts.push(Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(pc.idx),
                relation: FactRelation::Disjoint,
            });
        }
    }

    let mut removed = vec![0u64; coverages.len()];
    for cov in &merge_covs {
        removed[cov.idx] = cov.base_hits;
    }
    for pc in &pred_covs {
        removed[pc.idx] = pc.base_hits;
    }
    stats.coverage = removed
        .into_iter()
        .map(|n| CoverageStats {
            removed_from_base: Some(Decimal::from(n)),
        })
        .collect();

    // Emit kept words in original file order, restricted to the base ranges,
    // and coalesce their indices into ranges on the way.
    let mut kept_count: u64 = 0;
    let mut kept_ranges: Vec<(u32, u32)> = Vec::new();
    for (start, end) in base.index_ranges() {
        let mut stream = base
            .wordlist()
            .stream_candidates(start as usize..end as usize + 1)?;
        for (idx, word) in (start..).zip(stream.by_ref()) {
            if kept.get(idx) {
                sink(&word)?;
                kept_count += 1;
                match kept_ranges.last_mut() {
                    Some((_, last)) if *last + 1 == idx => *last = idx,
                    _ => kept_ranges.push((idx, idx)),
                }
            }
        }
        stream.finish()?;
    }
    stats.kept_count = Decimal::from(kept_count);
    stats.kept_ranges = Some(kept_ranges);
    Ok(stats)
}

/// A wordlist coverage checked against its sorted index, with a bloom
/// prefilter so most negatives never reach the exact lookup.
struct OracleCov<'a> {
    idx: usize,
    ws: &'a WordListSpace,
    bloom: Bloom,
    reader: SortedIndexReader,
    hits: u64,
}

impl OracleCov<'_> {
    fn matches(&mut self, word: &[u8]) -> anyhow::Result<bool> {
        if !self.bloom.contains(word) {
            return Ok(false);
        }
        match self.reader.find(word)? {
            Some(idx) => Ok(self.ws.indices_contain(idx)),
            None => Ok(false),
        }
    }
}

fn charset_subset(a: &CharSet, b: &CharSet) -> bool {
    a.get_alph_bytes().iter().all(|c| b.contains(c))
}

fn set_subset(a: &CartesianSet, b: &CartesianSet) -> bool {
    a.len() == b.len()
        && a.charsets()
            .iter()
            .zip(b.charsets())
            .all(|(x, y)| charset_subset(x, y))
}

/// `|a ∩ b|` for two unions of pairwise disjoint products, computed per pair
/// of members as the product of the per-dimension charset intersections.
fn cartesian_overlap(a: &[&CartesianSet], b: &[CartesianSet]) -> Decimal {
    let mut total = Decimal::ZERO;
    for x in a {
        for y in b.iter().filter(|y| y.len() == x.len()) {
            total += x
                .charsets()
                .iter()
                .zip(y.charsets())
                .map(|(p, q)| {
                    Decimal::from(p.get_alph_bytes().iter().filter(|c| q.contains(c)).count())
                })
                .product::<Decimal>();
        }
    }
    total
}

/// How many words of a wordlist or inline coverage lie in `members`. The
/// words are distinct and the members pairwise disjoint, so this is the size
/// of the intersection.
fn count_words_in(cov: &ConcreteSpace, members: &[&CartesianSet]) -> anyhow::Result<u64> {
    let inside = |word: &[u8]| members.iter().any(|m| m.contains_candidate(word));
    Ok(match cov {
        ConcreteSpace::InlineWordlist(iws) => iws.iter().filter(|w| inside(w)).count() as u64,
        ConcreteSpace::Wordlist(ws) => {
            let mut n = 0u64;
            for (start, end) in ws.index_ranges() {
                let mut stream = ws
                    .wordlist()
                    .stream_candidates(start as usize..end as usize + 1)?;
                n += stream.by_ref().filter(|w| inside(w)).count() as u64;
                stream.finish()?;
            }
            n
        }
        ConcreteSpace::Cartesian(_) => unreachable!("cartesian coverages are counted structurally"),
    })
}

fn set_disjoint(a: &CartesianSet, b: &CartesianSet) -> bool {
    a.len() != b.len()
        || a.charsets()
            .iter()
            .zip(b.charsets())
            .any(|(x, y)| x.get_alph_bytes().iter().all(|c| !y.contains(c)))
}

/// Test one enumerated base candidate against the coverage predicates and
/// wordlist oracles, and emit it when uncovered.
fn process_candidate(
    word: &[u8],
    pred_covs: &mut [(usize, PredFn<'_>, u64)],
    oracle_covs: &mut [OracleCov<'_>],
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    kept_count: &mut u64,
) -> anyhow::Result<()> {
    let mut covered = false;
    for (_, predicate, hits) in pred_covs.iter_mut() {
        if predicate(word) {
            covered = true;
            *hits += 1;
        }
    }
    for cov in oracle_covs.iter_mut() {
        if cov.matches(word)? {
            covered = true;
            cov.hits += 1;
        }
    }
    if !covered {
        sink(word)?;
        *kept_count += 1;
    }
    Ok(())
}

fn enumerated_difference(
    base: &ConcreteSpace,
    coverages: &[ConcreteSpace],
    options: &DifferenceOptions,
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    let mut stats = DifferenceStats {
        base_count: base.len(),
        kept_count: Decimal::ZERO,
        skipped: Vec::new(),
        facts: Vec::new(),
        kept_ranges: None,
        coverage: Vec::new(),
    };

    // Structural analysis against cartesian bases lets us skip whole members
    // without enumerating them.
    let base_sets: Vec<&CartesianSet> = match base {
        ConcreteSpace::Cartesian(cs) => cs.sets().iter().collect(),
        _ => Vec::new(),
    };
    let mut set_skipped = vec![false; base_sets.len()];
    let mut fully_enumerated = true;
    // Every base member is removed structurally; nothing is enumerated.
    let mut all_removed = false;

    let mut pred_covs: Vec<(usize, PredFn<'_>, u64)> = Vec::new();
    let mut oracle_covs: Vec<OracleCov> = Vec::new();

    for (i, cov) in coverages.iter().enumerate() {
        if let ConcreteSpace::Cartesian(cs_cov) = cov {
            let cov_sets = cs_cov.sets();
            if !base_sets.is_empty() {
                // One coverage structurally containing the whole base ends the
                // difference immediately.
                if base_sets
                    .iter()
                    .all(|b| cov_sets.iter().any(|c| set_subset(b, c)))
                {
                    // Nothing is kept, so the result is exact whatever
                    // earlier coverages could not be applied.
                    stats.skipped.clear();
                    stats.facts.push(Fact {
                        left: FactSide::Coverage(i),
                        right: FactSide::Base,
                        relation: FactRelation::Contains,
                    });
                    all_removed = true;
                    break;
                }
                for (j, skipped) in set_skipped.iter_mut().enumerate() {
                    if cov_sets.iter().any(|c| set_subset(base_sets[j], c)) {
                        *skipped = true;
                    }
                }
                if set_skipped.iter().all(|s| *s) {
                    stats.skipped.clear();
                    all_removed = true;
                    break;
                }
                if set_skipped.iter().any(|s| *s) {
                    fully_enumerated = false;
                }
                // A coverage sharing no candidate with the base excludes
                // nothing; record the fact and drop it.
                if base_sets
                    .iter()
                    .all(|b| cov_sets.iter().all(|c| set_disjoint(b, c)))
                {
                    stats.facts.push(Fact {
                        left: FactSide::Base,
                        right: FactSide::Coverage(i),
                        relation: FactRelation::Disjoint,
                    });
                    continue;
                }
            }
        }

        match cov {
            ConcreteSpace::Cartesian(cs) => {
                pred_covs.push((
                    i,
                    Box::new(move |word: &[u8]| cs.contains_candidate(word)),
                    0,
                ));
            }
            ConcreteSpace::InlineWordlist(iws) => {
                let words: HashSet<PasswordCandidate> = iws.iter().collect();
                pred_covs.push((i, Box::new(move |word: &[u8]| words.contains(word)), 0));
            }
            ConcreteSpace::Wordlist(ws) => {
                if let Some(reader) = ws.wordlist().sorted_reader()? {
                    oracle_covs.push(OracleCov {
                        idx: i,
                        ws,
                        bloom: ws.wordlist().bloom()?,
                        reader,
                        hits: 0,
                    });
                } else {
                    stats.skipped.push(i);
                }
            }
        }
    }

    if all_removed {
        set_skipped.fill(true);
        fully_enumerated = false;
    }

    let mut kept_count: u64 = 0;
    let mut visited: u64 = 0;
    match base {
        ConcreteSpace::Cartesian(_) if all_removed => {}
        ConcreteSpace::Cartesian(cs) => {
            for (j, set) in cs.sets().iter().enumerate() {
                if set_skipped[j] {
                    continue;
                }
                for candidate in set.iter() {
                    visited += 1;
                    process_candidate(
                        &candidate,
                        &mut pred_covs,
                        &mut oracle_covs,
                        sink,
                        &mut kept_count,
                    )?;
                }
            }
        }
        ConcreteSpace::InlineWordlist(iws) => {
            for candidate in iws.iter() {
                visited += 1;
                process_candidate(
                    &candidate,
                    &mut pred_covs,
                    &mut oracle_covs,
                    sink,
                    &mut kept_count,
                )?;
            }
        }
        ConcreteSpace::Wordlist(_) => unreachable!("wordlist bases use the merge path"),
    }

    stats.kept_count = Decimal::from(kept_count);
    stats.coverage = enumerated_coverage_stats(
        coverages,
        &base_sets,
        &set_skipped,
        &stats.skipped,
        &pred_covs,
        &oracle_covs,
        options.force_coverage_counts,
    )?;

    if fully_enumerated && visited > 0 {
        for (idx, _, hits) in &pred_covs {
            if *hits == visited {
                stats.facts.push(Fact {
                    left: FactSide::Coverage(*idx),
                    right: FactSide::Base,
                    relation: FactRelation::Contains,
                });
            } else if *hits == 0 {
                stats.facts.push(Fact {
                    left: FactSide::Base,
                    right: FactSide::Coverage(*idx),
                    relation: FactRelation::Disjoint,
                });
            }
        }
        for cov in &oracle_covs {
            if cov.hits == visited {
                stats.facts.push(Fact {
                    left: FactSide::Coverage(cov.idx),
                    right: FactSide::Base,
                    relation: FactRelation::Contains,
                });
            } else if cov.hits == 0 {
                stats.facts.push(Fact {
                    left: FactSide::Base,
                    right: FactSide::Coverage(cov.idx),
                    relation: FactRelation::Disjoint,
                });
            }
        }
    }

    Ok(stats)
}

/// Per-coverage match counts for an enumerated base.
///
/// Cartesian coverages of a cartesian base are counted structurally, which is
/// exact and covers members that were never enumerated. Other coverages count
/// their hits among the enumerated candidates, plus their words inside base
/// members that were removed structurally. For an inline coverage that is an
/// in-memory scan; for a wordlist coverage it is an extra read of the
/// coverage, done only when `force` is set (the count is `None` otherwise).
fn enumerated_coverage_stats(
    coverages: &[ConcreteSpace],
    base_sets: &[&CartesianSet],
    set_skipped: &[bool],
    skipped_covs: &[usize],
    pred_covs: &[(usize, PredFn<'_>, u64)],
    oracle_covs: &[OracleCov<'_>],
    force: bool,
) -> anyhow::Result<Vec<CoverageStats>> {
    let removed_sets: Vec<&CartesianSet> = base_sets
        .iter()
        .zip(set_skipped)
        .filter(|(_, skipped)| **skipped)
        .map(|(set, _)| *set)
        .collect();
    let mut out = Vec::with_capacity(coverages.len());
    for (i, cov) in coverages.iter().enumerate() {
        let removed = match cov {
            _ if skipped_covs.contains(&i) => Some(Decimal::ZERO),
            ConcreteSpace::Cartesian(cs) if !base_sets.is_empty() => {
                Some(cartesian_overlap(base_sets, cs.sets()))
            }
            ConcreteSpace::Wordlist(_) if !removed_sets.is_empty() && !force => None,
            _ => {
                let enumerated = pred_covs
                    .iter()
                    .find(|(idx, _, _)| *idx == i)
                    .map(|(_, _, hits)| *hits)
                    .or_else(|| oracle_covs.iter().find(|c| c.idx == i).map(|c| c.hits))
                    .unwrap_or(0);
                let structural = if removed_sets.is_empty() {
                    0
                } else {
                    count_words_in(cov, &removed_sets)?
                };
                Some(Decimal::from(enumerated + structural))
            }
        };
        out.push(CoverageStats {
            removed_from_base: removed,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{CartesianSpace, CharSet, InlineWordListSpace};
    use anyhow::anyhow;
    use sha2::{Digest, Sha256};
    use tempfile::TempDir;

    fn import(contents: &[u8]) -> (TempDir, crate::wordlist::WordList) {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.txt");
        std::fs::write(&src, contents).unwrap();
        let wl =
            crate::wordlist::WordList::import(&src, dir.path().to_path_buf(), Some(2)).unwrap();
        std::fs::remove_file(&src).unwrap();
        (dir, wl)
    }

    /// A wordlist directory with metadata but no indices or sorted files.
    fn handmade(contents: &[u8]) -> (TempDir, crate::wordlist::WordList) {
        let dir = tempfile::tempdir().unwrap();
        let list = dir.path().join("list.txt");
        std::fs::write(&list, contents).unwrap();
        let size = contents
            .split(|&b| b == b'\n')
            .filter(|w| !w.is_empty())
            .count();
        let mut hasher = Sha256::new();
        for word in contents.split(|&b| b == b'\n').filter(|w| !w.is_empty()) {
            hasher.update(word);
            hasher.update(b"\n");
        }
        let hash = hex::encode(hasher.finalize());
        let meta = serde_json::json!({
            "size": size,
            "list_len": contents.len() as u64,
            "list_hash": hash,
            "source_hash": hash,
            "removed_duplicates": 0,
            "word_index_files": {},
            "sorted": null,
        });
        std::fs::write(
            dir.path().join("meta.json"),
            serde_json::to_vec(&meta).unwrap(),
        )
        .unwrap();
        let wl = crate::wordlist::WordList::load(dir.path().to_path_buf()).unwrap();
        (dir, wl)
    }

    fn full(wl: &crate::wordlist::WordList) -> WordListSpace {
        WordListSpace::new(wl.clone())
    }

    fn subset(wl: &crate::wordlist::WordList, ranges: &[(u32, u32)]) -> WordListSpace {
        WordListSpace::from_ranges(wl.clone(), ranges).unwrap()
    }

    fn run(
        base: &ConcreteSpace,
        coverages: &[ConcreteSpace],
    ) -> anyhow::Result<(Vec<PasswordCandidate>, DifferenceStats)> {
        let mut out = Vec::new();
        let stats = difference(base, coverages, &mut |word| {
            out.push(word.to_vec());
            Ok(())
        })?;
        Ok((out, stats))
    }

    fn has_fact(stats: &DifferenceStats, fact: Fact) -> bool {
        stats.facts.contains(&fact)
    }

    #[test]
    fn test_no_coverage_keeps_everything_in_file_order() {
        let (_dir, wl) = import(b"zeta\nalpha\nbeta");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[]).unwrap();
        assert_eq!(
            out,
            vec![b"zeta".to_vec(), b"alpha".to_vec(), b"beta".to_vec()]
        );
        assert_eq!(stats.base_count, Decimal::from(3));
        assert_eq!(stats.kept_count, Decimal::from(3));
        assert!(stats.facts.is_empty());
    }

    #[test]
    fn test_equal_coverage_removes_everything() {
        let (_dir, wl) = import(b"one\ntwo\nthree");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.kept_count, Decimal::ZERO);
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(0),
                relation: FactRelation::Contains,
            }
        ));
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Coverage(0),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            }
        ));
    }

    #[test]
    fn test_subset_coverage_removes_only_its_words() {
        let (_dir, wl) = import(b"one\ntwo\nthree\nfour");
        let base = ConcreteSpace::Wordlist(full(&wl));
        // coverage covers words 1 and 3 (two, four)
        let cov = ConcreteSpace::Wordlist(subset(&wl, &[(1, 1), (3, 3)]));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"one".to_vec(), b"three".to_vec()]);
        assert_eq!(stats.base_count, Decimal::from(4));
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    #[test]
    fn test_disjoint_coverage_keeps_everything_and_reports_fact() {
        let (_dir, wl) = import(b"apple\nbanana");
        let (_dir2, wl2) = import(b"cherry\ndate");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::Wordlist(full(&wl2));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"apple".to_vec(), b"banana".to_vec()]);
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(0),
                relation: FactRelation::Disjoint,
            }
        ));
    }

    #[test]
    fn test_partial_overlap() {
        let (_dir, wl) = import(b"a\nb\nc\nd");
        let (_dir2, wl2) = import(b"b\nd\ne");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::Wordlist(full(&wl2));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"c".to_vec()]);
        assert!(stats.facts.is_empty(), "no containment or disjointness");
    }

    #[test]
    fn test_base_subset_is_respected_and_emitted_in_file_order() {
        let (_dir, wl) = import(b"a\nb\nc\nd\ne");
        // base covers c and e (indices 2 and 4)
        let base = ConcreteSpace::Wordlist(subset(&wl, &[(2, 2), (4, 4)]));
        let (_dir2, wl2) = import(b"c");
        let cov = ConcreteSpace::Wordlist(full(&wl2));
        let (out, stats) = run(&base, &[cov]).unwrap();
        // c is covered, e remains
        assert_eq!(out, vec![b"e".to_vec()]);
        assert_eq!(stats.base_count, Decimal::from(2));
        assert_eq!(stats.kept_count, Decimal::ONE);

        // A coverage containing the whole wordlist contains the base subset.
        let cov_all = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov_all]).unwrap();
        assert!(out.is_empty());
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Coverage(0),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            }
        ));
    }

    #[test]
    fn test_inline_coverage() {
        let (_dir, wl) = import(b"one\ntwo\nthree");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::InlineWordlist(InlineWordListSpace::new(vec![
            b"three".to_vec(),
            b"one".to_vec(),
        ]));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"two".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::ONE);
    }

    #[test]
    fn test_cartesian_coverage() {
        let (_dir, wl) = import(b"a\nb\nc\nab");
        let base = ConcreteSpace::Wordlist(full(&wl));
        // One-character candidates from {a, b}.
        let cov =
            ConcreteSpace::Cartesian(CartesianSpace::from_charsets(&[CharSet::custom_str("ab")]));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"c".to_vec(), b"ab".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    #[test]
    fn test_unsupported_coverage_degrades() {
        let (_dir, wl) = import(b"one\ntwo");
        let (_dir2, wl2) = handmade(b"one\n");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::Wordlist(full(&wl2));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"one".to_vec(), b"two".to_vec()]);
        assert_eq!(stats.skipped, vec![0]);
    }

    #[test]
    fn test_base_without_sorted_index_is_an_error() {
        let (_dir, wl) = handmade(b"one\ntwo");
        let base = ConcreteSpace::Wordlist(full(&wl));
        assert!(run(&base, &[]).is_err());
    }

    #[test]
    fn test_io_error_on_coverage_sorted_files_propagates() {
        let (_dir, wl) = import(b"one\ntwo");
        let (_dir2, wl2) = import(b"one");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let cov = ConcreteSpace::Wordlist(full(&wl2));
        // Remove the coverage's sorted files after load: opening them fails.
        std::fs::remove_file(wl2.basedir().join("sorted.txt")).unwrap();
        assert!(run(&base, &[cov]).is_err());
    }

    #[test]
    fn test_sink_error_propagates() {
        let (_dir, wl) = import(b"one\ntwo");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let mut calls = 0;
        let res = difference(&base, &[], &mut |_| {
            calls += 1;
            Err(anyhow!("sink failed"))
        });
        assert!(res.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn test_skipped_coverage_does_not_prevent_others() {
        let (_dir, wl) = import(b"one\ntwo\nthree");
        let (_dir2, wl2) = handmade(b"one\n");
        let (_dir3, wl3) = import(b"two");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let covs = [
            ConcreteSpace::Wordlist(full(&wl2)),
            ConcreteSpace::Wordlist(full(&wl3)),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(out, vec![b"one".to_vec(), b"three".to_vec()]);
        assert_eq!(stats.skipped, vec![0]);
    }

    #[test]
    fn test_wordlist_coverage_restricted_to_its_ranges() {
        let (_dir, wl) = import(b"a\nb\nc\nd");
        let base = ConcreteSpace::Wordlist(full(&wl));
        // The coverage wordlist contains a,b,c,d but its space only covers c,d.
        let cov = ConcreteSpace::Wordlist(subset(&wl, &[(2, 3)]));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    fn inline(words: &[&[u8]]) -> ConcreteSpace {
        ConcreteSpace::InlineWordlist(InlineWordListSpace::new(
            words.iter().map(|w| w.to_vec()).collect(),
        ))
    }

    fn cartesian(charsets: &[CharSet]) -> ConcreteSpace {
        ConcreteSpace::Cartesian(CartesianSpace::from_charsets(charsets))
    }

    #[test]
    fn test_inline_base_from_json_with_duplicates_emits_each_once() {
        // Regression: deserialization used to skip de-duplication, and the
        // difference does not track duplicates.
        let base: ConcreteSpace = serde_json::from_str(
            r#"{"type":"inline_wordlist","words":["a","b","a","$HEX[62]","c"]}"#,
        )
        .unwrap();
        let (out, stats) = run(&base, &[inline(&[b"c"])]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(stats.base_count, Decimal::from(3));
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    #[test]
    fn test_wordlist_base_with_truncated_list_is_error() {
        // Regression: the kept words used to be cut short without an error.
        let (dir, wl) = import(b"one\ntwo\nthree\nfour");
        std::fs::write(dir.path().join("list.txt"), b"one\ntwo\n").unwrap();
        let base = ConcreteSpace::Wordlist(full(&wl));
        assert!(run(&base, &[inline(&[b"one"])]).is_err());
    }

    #[test]
    fn test_reimported_coverage_does_not_use_stale_bloom() {
        // Regression: a re-import with the same word count reused the old
        // bloom filter, so the new words were never removed.
        let (dir, old) = import(b"a\nb");
        old.bloom().unwrap();
        let src = dir.path().join("new.txt");
        std::fs::write(&src, b"c\nd").unwrap();
        let wl =
            crate::wordlist::WordList::import(&src, dir.path().to_path_buf(), Some(2)).unwrap();

        let base = cartesian(&[CharSet::custom_str("abcd")]);
        let (out, stats) = run(&base, &[ConcreteSpace::Wordlist(full(&wl))]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert!(stats.skipped.is_empty());
    }

    #[test]
    fn test_inline_base_minus_inline_coverage() {
        let base = inline(&[b"a", b"b", b"c"]);
        let cov = inline(&[b"b"]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"c".to_vec()]);
        assert_eq!(stats.base_count, Decimal::from(3));
        assert_eq!(stats.kept_count, Decimal::from(2));
        assert!(stats.facts.is_empty());
    }

    #[test]
    fn test_inline_base_fully_covered_reports_contains() {
        let base = inline(&[b"a", b"b"]);
        let cov = inline(&[b"b", b"a", b"c"]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert!(out.is_empty());
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Coverage(0),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            }
        ));
    }

    #[test]
    fn test_inline_base_minus_wordlist_coverage() {
        let (_dir, wl) = import(
            b"b
c",
        );
        let base = inline(&[b"a", b"b", b"c", b"d"]);
        let cov = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"d".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    #[test]
    fn test_inline_base_minus_cartesian_coverage() {
        let base = inline(&[b"a", b"b", b"ab"]);
        let cov = cartesian(&[CharSet::custom_str("ab")]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"ab".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::ONE);
    }

    #[test]
    fn test_cartesian_base_fully_covered() {
        let base = cartesian(&[CharSet::Digits]);
        let cov = cartesian(&[CharSet::Digits]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.base_count, Decimal::from(10));
        assert_eq!(stats.kept_count, Decimal::ZERO);
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Coverage(0),
                right: FactSide::Base,
                relation: FactRelation::Contains,
            }
        ));
    }

    #[test]
    fn test_full_structural_cover_is_exact_despite_skipped_coverage() {
        let (_dir, wl) = handmade(b"a\n");
        let base = cartesian(&[CharSet::Lower]);

        // one coverage contains the whole base
        let covs = [
            ConcreteSpace::Wordlist(full(&wl)),
            cartesian(&[CharSet::AllPrintable]),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert!(stats.skipped.is_empty());

        // every member is contained in some coverage member
        let base = ConcreteSpace::Cartesian(
            CartesianSpace::from_sets(&[
                CartesianSet::from(&[CharSet::Upper]),
                CartesianSet::from(&[CharSet::Lower]),
            ])
            .unwrap(),
        );
        let covs = [
            ConcreteSpace::Wordlist(full(&wl)),
            cartesian(&[CharSet::Upper]),
            cartesian(&[CharSet::Lower]),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert!(stats.skipped.is_empty());
    }

    #[test]
    fn test_cartesian_base_partially_covered_skips_members() {
        let base = ConcreteSpace::Cartesian(
            CartesianSpace::from_sets(&[
                CartesianSet::from(&[CharSet::Upper]),
                CartesianSet::from(&[CharSet::Lower]),
            ])
            .unwrap(),
        );
        let cov = cartesian(&[CharSet::Upper]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        // The Upper member is skipped structurally; only Lower is emitted.
        assert_eq!(out.len(), 26);
        assert_eq!(stats.base_count, Decimal::from(52));
        assert_eq!(stats.kept_count, Decimal::from(26));
        // Suppressed: the enumerated part is not the whole base.
        assert!(stats.facts.is_empty());
    }

    #[test]
    fn test_cartesian_base_minus_wordlist_coverage() {
        let (_dir, wl) = import(
            b"b
d",
        );
        let base = cartesian(&[CharSet::custom_str("abc")]);
        let cov = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"c".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::from(2));
    }

    #[test]
    fn test_cartesian_base_disjoint_coverage_reports_fact() {
        let base = cartesian(&[CharSet::custom_str("ab")]);
        let cov = cartesian(&[CharSet::custom_str("cd")]);
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert!(has_fact(
            &stats,
            Fact {
                left: FactSide::Base,
                right: FactSide::Coverage(0),
                relation: FactRelation::Disjoint,
            }
        ));
    }

    #[test]
    fn test_enumerated_missing_sorted_coverage_degrades() {
        let (_dir, wl) = handmade(
            b"a
",
        );
        let base = inline(&[b"a", b"b"]);
        let cov = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(stats.skipped, vec![0]);
    }

    #[test]
    fn test_inline_base_is_emitted_without_duplicates() {
        let base = ConcreteSpace::InlineWordlist(InlineWordListSpace::new(vec![
            b"a".to_vec(),
            b"a".to_vec(),
            b"b".to_vec(),
        ]));
        let (out, stats) = run(&base, &[]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(stats.base_count, stats.kept_count);
    }

    #[test]
    fn test_enumerated_wordlist_coverage_uses_bloom() {
        let (dir, wl) = import(b"a\nb\nc\nd");
        let base = inline(&[b"a", b"b", b"c", b"d", b"e"]);
        let cov = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"e".to_vec()]);
        assert_eq!(stats.kept_count, Decimal::ONE);
        // The prefilter is persisted next to the coverage wordlist.
        assert!(dir.path().join("bloom.bin").exists());
    }

    #[test]
    fn test_multiple_coverages_overlap() {
        let (_dir, wl) = import(b"a\nb\nc");
        let (_dir2, wl2) = import(b"a\nb");
        let (_dir3, wl3) = import(b"b\nc");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let covs = [
            ConcreteSpace::Wordlist(full(&wl2)),
            ConcreteSpace::Wordlist(full(&wl3)),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.kept_count, Decimal::ZERO);
    }

    #[test]
    fn test_empty_base() {
        let (_dir, wl) = import(b"");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[]).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.base_count, Decimal::ZERO);
        assert!(stats.facts.is_empty());
        assert_eq!(stats.kept_ranges, Some(vec![]));
    }

    fn removed(stats: &DifferenceStats) -> Vec<Option<Decimal>> {
        stats.coverage.iter().map(|c| c.removed_from_base).collect()
    }

    /// Expected counts, all computed.
    fn dec(values: &[u64]) -> Vec<Option<Decimal>> {
        values.iter().map(|&v| Some(Decimal::from(v))).collect()
    }

    /// Expected counts, some of which may be `None`.
    fn opt(values: &[Option<u64>]) -> Vec<Option<Decimal>> {
        values.iter().map(|v| v.map(Decimal::from)).collect()
    }

    fn run_forced(
        base: &ConcreteSpace,
        coverages: &[ConcreteSpace],
    ) -> anyhow::Result<(Vec<PasswordCandidate>, DifferenceStats)> {
        let options = DifferenceOptions {
            force_coverage_counts: true,
        };
        let mut out = Vec::new();
        let stats = difference_with(base, coverages, &options, &mut |word| {
            out.push(word.to_vec());
            Ok(())
        })?;
        Ok((out, stats))
    }

    /// The kept ranges as a view iterate exactly the sink output, and their
    /// lengths sum to `kept_count`.
    fn assert_view_matches(
        wl: &crate::wordlist::WordList,
        out: &[PasswordCandidate],
        stats: &DifferenceStats,
    ) {
        let ranges = stats.kept_ranges.as_ref().expect("wordlist base");
        let view = WordListSpace::from_ranges(wl.clone(), ranges).unwrap();
        let viewed: Vec<PasswordCandidate> = view.iter().collect();
        assert_eq!(viewed, out);
        let total: u64 = ranges.iter().map(|(s, e)| (e - s + 1) as u64).sum();
        assert_eq!(Decimal::from(total), stats.kept_count);
        assert!(ranges.windows(2).all(|w| w[0].1 + 1 < w[1].0));
    }

    #[test]
    fn test_kept_ranges_view_matches_sink_output() {
        let (_dir, wl) = import(b"a\nb\nc\nd\ne\nf\ng");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let covs = [inline(&[b"c", b"zz"]), inline(&[b"f"])];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(
            out,
            vec![
                b"a".to_vec(),
                b"b".to_vec(),
                b"d".to_vec(),
                b"e".to_vec(),
                b"g".to_vec()
            ]
        );
        assert_eq!(stats.kept_ranges, Some(vec![(0, 1), (3, 4), (6, 6)]));
        assert_view_matches(&wl, &out, &stats);
    }

    #[test]
    fn test_kept_ranges_alternating_and_prefix() {
        let (_dir, wl) = import(b"a\nb\nc\nd\ne\nf");
        let base = ConcreteSpace::Wordlist(full(&wl));

        // Every other word dropped: one single-index range per kept word.
        let (out, stats) = run(&base, &[inline(&[b"b", b"d", b"f"])]).unwrap();
        assert_eq!(stats.kept_ranges, Some(vec![(0, 0), (2, 2), (4, 4)]));
        assert_view_matches(&wl, &out, &stats);

        // A contiguous kept prefix is one range.
        let (out, stats) = run(&base, &[inline(&[b"e", b"f"])]).unwrap();
        assert_eq!(stats.kept_ranges, Some(vec![(0, 3)]));
        assert_view_matches(&wl, &out, &stats);

        // No coverage: the whole list.
        let (out, stats) = run(&base, &[]).unwrap();
        assert_eq!(stats.kept_ranges, Some(vec![(0, 5)]));
        assert_view_matches(&wl, &out, &stats);
    }

    #[test]
    fn test_kept_ranges_stay_inside_subset_base() {
        let (_dir, wl) = import(b"a\nb\nc\nd\ne\nf\ng\nh");
        // Base: a,b | d,e | g,h (c and f are not part of the base).
        let base = ConcreteSpace::Wordlist(subset(&wl, &[(0, 1), (3, 4), (6, 7)]));
        let (out, stats) = run(&base, &[inline(&[b"h"])]).unwrap();
        assert_eq!(
            out,
            vec![
                b"a".to_vec(),
                b"b".to_vec(),
                b"d".to_vec(),
                b"e".to_vec(),
                b"g".to_vec()
            ]
        );
        // The gaps at c and f are not bridged.
        assert_eq!(stats.kept_ranges, Some(vec![(0, 1), (3, 4), (6, 6)]));
        assert_view_matches(&wl, &out, &stats);

        // A coverage that also lists words outside the base does not matter.
        let (out, stats) = run(&base, &[inline(&[b"c", b"f", b"a"])]).unwrap();
        assert_eq!(stats.kept_ranges, Some(vec![(1, 1), (3, 4), (6, 7)]));
        assert_eq!(removed(&stats), dec(&[1]));
        assert_view_matches(&wl, &out, &stats);
    }

    #[test]
    fn test_kept_ranges_nothing_kept_and_not_applicable() {
        let (_dir, wl) = import(b"a\nb");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[inline(&[b"a", b"b"])]).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.kept_ranges, Some(vec![]));

        let (_, stats) = run(&inline(&[b"a"]), &[]).unwrap();
        assert_eq!(stats.kept_ranges, None);
        let (_, stats) = run(&cartesian(&[CharSet::Digits]), &[]).unwrap();
        assert_eq!(stats.kept_ranges, None);
        // Also on the structural early exit.
        let (_, stats) = run(
            &cartesian(&[CharSet::Digits]),
            &[cartesian(&[CharSet::Digits])],
        )
        .unwrap();
        assert_eq!(stats.kept_ranges, None);
    }

    #[test]
    fn test_coverage_counts_on_wordlist_base() {
        let (_dir, wl) = import(b"a\nb\nc\nd\nab");
        let (_dir2, wl2) = import(b"a\nb\nx");
        let (_dir3, skipped) = handmade(b"c\n");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let covs = [
            ConcreteSpace::Wordlist(full(&wl2)),     // a, b
            inline(&[b"b", b"c", b"y"]),             // b, c
            cartesian(&[CharSet::custom_str("ab")]), // a, b
            ConcreteSpace::Wordlist(full(&skipped)), // skipped
            inline(&[b"q"]),                         // nothing
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(out, vec![b"d".to_vec(), b"ab".to_vec()]);
        assert_eq!(stats.skipped, vec![3]);
        assert_eq!(removed(&stats), dec(&[2, 2, 2, 0, 0]));
        // Overlapping coverages are counted once each.
        let sum: Decimal = removed(&stats).into_iter().flatten().sum();
        assert!(sum > stats.base_count - stats.kept_count);
        assert_view_matches(&wl, &out, &stats);
    }

    #[test]
    fn test_coverage_counts_on_inline_base() {
        let (_dir, wl) = import(b"b\nc");
        let base = inline(&[b"a", b"b", b"c", b"d"]);
        let covs = [
            ConcreteSpace::Wordlist(full(&wl)),
            inline(&[b"c", b"d"]),
            cartesian(&[CharSet::custom_str("xyz")]),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(out, vec![b"a".to_vec()]);
        assert_eq!(removed(&stats), dec(&[2, 2, 0]));
    }

    #[test]
    fn test_coverage_counts_on_cartesian_base() {
        // Base: ?d?d (100) plus ?l?d (260).
        let base = ConcreteSpace::Cartesian(
            CartesianSpace::from_sets(&[
                CartesianSet::from(&[CharSet::Digits, CharSet::Digits]),
                CartesianSet::from(&[CharSet::Lower, CharSet::Digits]),
            ])
            .unwrap(),
        );
        let (_dir, wl) = import(b"a1\nb2\n12\nZZ\nabc");
        let covs = [
            // 0x, 1x
            cartesian(&[CharSet::custom_str("01"), CharSet::Digits]),
            // 00, a0 (00 overlaps coverage 0)
            cartesian(&[CharSet::custom_str("0a"), CharSet::custom_str("0")]),
            // a1, b2, 12 (12 overlaps coverage 0)
            ConcreteSpace::Wordlist(full(&wl)),
            // 05, z9 (05 overlaps coverage 0)
            inline(&[b"05", b"z9", b"!!"]),
            // disjoint
            cartesian(&[CharSet::Upper, CharSet::Upper]),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(removed(&stats), dec(&[20, 2, 3, 2, 0]));
        // Distinct removals: 20 + a0 + a1 + b2 + z9.
        assert_eq!(stats.kept_count, Decimal::from(360 - 24));
        assert_eq!(Decimal::from(out.len()), stats.kept_count);
    }

    #[test]
    fn test_coverage_counts_include_structurally_skipped_members() {
        let base = ConcreteSpace::Cartesian(
            CartesianSpace::from_sets(&[
                CartesianSet::from(&[CharSet::Upper]),
                CartesianSet::from(&[CharSet::Lower]),
            ])
            .unwrap(),
        );
        let (_dir, wl) = import(b"A\nB\nc\n1");
        let covs = [
            cartesian(&[CharSet::Upper]), // skips the Upper member: 26
            ConcreteSpace::Wordlist(full(&wl)),
            inline(&[b"Q", b"q", b"!"]),
            // Overlaps the first coverage on the skipped member.
            cartesian(&[CharSet::custom_str("ABCxyz")]),
        ];
        // By default the wordlist coverage is not re-read for the skipped
        // member, so its count is not computed; the cheap ones are.
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(out.len(), 26 - 2 - 3);
        assert_eq!(removed(&stats), opt(&[Some(26), None, Some(2), Some(6)]));

        // Forced: A, B and Q lie in the skipped member and still count.
        let (forced_out, stats) = run_forced(&base, &covs).unwrap();
        assert_eq!(forced_out, out);
        assert_eq!(removed(&stats), dec(&[26, 3, 2, 6]));
    }

    #[test]
    fn test_coverage_counts_on_structural_early_exit() {
        let base = ConcreteSpace::Cartesian(
            CartesianSpace::from_sets(&[
                CartesianSet::from(&[CharSet::Upper]),
                CartesianSet::from(&[CharSet::Lower]),
            ])
            .unwrap(),
        );
        let (_dir, wl) = import(b"A\nb\n12");
        let (_dir2, unsorted) = handmade(b"C\nd\n");
        // Every member removed by distinct coverages; nothing is enumerated.
        let covs = [
            ConcreteSpace::Wordlist(full(&wl)),
            ConcreteSpace::Wordlist(full(&unsorted)),
            cartesian(&[CharSet::Upper]),
            cartesian(&[CharSet::Lower]),
            inline(&[b"x", b"Y", b"zz"]),
        ];
        // Default: the wordlist counts would need a read; the rest is cheap.
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert!(stats.skipped.is_empty());
        assert_eq!(
            removed(&stats),
            opt(&[None, None, Some(26), Some(26), Some(2)])
        );

        // Forced: exact for every coverage.
        let (out, stats) = run_forced(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert!(stats.skipped.is_empty());
        assert_eq!(removed(&stats), dec(&[2, 2, 26, 26, 2]));

        // One coverage containing the whole base.
        let covs = [
            inline(&[b"a"]),
            cartesian(&[CharSet::AllPrintable]),
            ConcreteSpace::Wordlist(full(&wl)),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert_eq!(removed(&stats), opt(&[Some(1), Some(52), None]));
        let (out, stats) = run_forced(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert_eq!(removed(&stats), dec(&[1, 52, 2]));
    }

    #[test]
    fn test_early_exit_does_not_read_wordlist_coverage_by_default() {
        let base = cartesian(&[CharSet::Lower]);
        let (dir, wl) = import(b"a\nb");
        let covs = [
            cartesian(&[CharSet::AllPrintable]),
            ConcreteSpace::Wordlist(full(&wl)),
        ];
        // With the coverage's files gone, any read of it fails.
        for file in ["list.txt", "sorted.txt"] {
            std::fs::remove_file(dir.path().join(file)).unwrap();
        }
        let (out, stats) = run(&base, &covs).unwrap();
        assert!(out.is_empty());
        assert_eq!(removed(&stats), opt(&[Some(26), None]));
        assert!(run_forced(&base, &covs).is_err());
    }

    #[test]
    fn test_coverage_counts_without_structural_removal_are_always_computed() {
        // Cartesian base, nothing removed structurally: every count is a
        // byproduct of the enumeration.
        let base = cartesian(&[CharSet::custom_str("abcd")]);
        let (_dir, wl) = import(b"a\nb\nz");
        let (_dir2, unsorted) = handmade(b"c\n");
        let covs = [
            ConcreteSpace::Wordlist(full(&wl)),
            inline(&[b"b", b"c"]),
            cartesian(&[CharSet::custom_str("bx")]),
            ConcreteSpace::Wordlist(full(&unsorted)),
        ];
        let (out, stats) = run(&base, &covs).unwrap();
        assert_eq!(out, vec![b"d".to_vec()]);
        assert_eq!(stats.skipped, vec![3]);
        assert_eq!(removed(&stats), dec(&[2, 2, 1, 0]));
        let (_, forced) = run_forced(&base, &covs).unwrap();
        assert_eq!(removed(&forced), removed(&stats));
    }

    #[test]
    fn test_coverage_counts_exceed_u64() {
        // 95^12 > 2^64: counted structurally, never enumerated.
        let base = cartesian(&vec![CharSet::AllPrintable; 12]);
        let (out, stats) = run(&base, std::slice::from_ref(&base)).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.coverage[0].removed_from_base, Some(stats.base_count));
        assert!(stats.base_count > Decimal::from(u64::MAX));
    }
}
