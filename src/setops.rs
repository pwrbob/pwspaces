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
//! Cartesian bases additionally use structural analysis: base members that the
//! cartesian coverages contain, alone or together, are skipped without
//! enumerating them, and so are coverages that share nothing with the base.
//!
//! Coverages that are parts of the same wordlist, such as the chunks it was
//! split into, share its open files and bloom filter.
//!
//! Coverages are applied exactly. The only coverage that can be skipped is a
//! wordlist without a sorted index: it is recorded in
//! [`DifferenceStats::skipped`], and the result is then an over-approximation
//! (some candidates that the skipped coverage would have removed are emitted).
//! If nothing is kept, the result is exact all the same and nothing is reported
//! as skipped.
//! I/O failures are returned as errors, never downgraded to skips.
//!
//! Containment and disjointness between the base and a coverage are discovered
//! as a byproduct and reported in [`DifferenceStats::facts`]; callers decide
//! whether to persist them.

use crate::bloom::Bloom;
use crate::space::{ProductMask, intersect, product_size};
use crate::wordlist::SortedIndexReader;
use crate::{CandidateSpace, CartesianSpace, ConcreteSpace, PasswordCandidate, WordListSpace};
use anyhow::{Context, anyhow};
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
    /// sorted index. The result is then a superset of the true difference. Empty
    /// if nothing was kept, because skipping made no difference then.
    pub skipped: Vec<usize>,
    /// Containment/disjointness facts discovered as a byproduct.
    pub facts: Vec<Fact>,
}

/// Subtract `coverages` from `base`, passing every kept candidate to `sink`.
///
/// The sink receives raw candidate bytes without a trailing newline. For
/// wordlist bases the kept candidates are emitted in original file order.
pub fn difference(
    base: &ConcreteSpace,
    coverages: &[ConcreteSpace],
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    let mut stats = match base {
        ConcreteSpace::Wordlist(ws) => wordlist_difference(ws, coverages, sink),
        ConcreteSpace::Cartesian(_) | ConcreteSpace::InlineWordlist(_) => {
            enumerated_difference(base, coverages, sink)
        }
    }?;
    if stats.kept_count == Decimal::ZERO {
        // Nothing is left that a skipped coverage could have removed.
        stats.skipped.clear();
    }
    Ok(stats)
}

/// A membership predicate over coverage spaces.
type PredFn<'a> = Box<dyn Fn(&[u8]) -> bool + 'a>;

/// Words in ascending order with their index in the source.
type SortedWords<'a> =
    Peekable<Box<dyn Iterator<Item = anyhow::Result<(PasswordCandidate, u32)>> + 'a>>;

/// A sorted stream of distinct words to merge against, with the coverages that
/// consist of these words.
struct MergeSource<'a> {
    /// content hash of the wordlist, `None` for an inline list
    list_hash: Option<&'a str>,
    words: SortedWords<'a>,
    covs: Vec<MergeCov<'a>>,
}

/// A coverage holding some or all words of a [`MergeSource`].
struct MergeCov<'a> {
    idx: usize,
    /// the part of the wordlist, `None` for all words of an inline list
    part: Option<&'a WordListSpace>,
    /// number of words in the coverage
    len: u64,
    /// number of base words matched by this coverage
    base_hits: u64,
}

impl MergeSource<'_> {
    /// Advance to `word` and count it for the coverages that contain it.
    /// Returns whether there is any. Must be called with ascending words.
    fn matches(&mut self, word: &[u8]) -> anyhow::Result<bool> {
        while let Some(item) = self
            .words
            .next_if(|item| !matches!(item, Ok((w, _)) if w.as_slice() >= word))
        {
            item.with_context(|| format!("reading coverage {}", self.covs[0].idx))?;
        }
        let Some(Ok((_, index))) = self
            .words
            .next_if(|item| matches!(item, Ok((w, _)) if w.as_slice() == word))
        else {
            return Ok(false);
        };
        let mut covered = false;
        for cov in &mut self.covs {
            if cov.part.is_none_or(|ws| ws.indices_contain(index)) {
                covered = true;
                cov.base_hits += 1;
            }
        }
        Ok(covered)
    }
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
    };

    let Some(sorted) = base.wordlist().stream_sorted()? else {
        return Err(anyhow!(
            "wordlist base space has no sorted index; re-import it"
        ));
    };

    let mut sources: Vec<MergeSource> = Vec::new();
    let mut pred_covs: Vec<PredCov> = Vec::new();
    for (idx, cov) in coverages.iter().enumerate() {
        match cov {
            ConcreteSpace::Wordlist(ws) => {
                let wordlist = ws.wordlist();
                let merge_cov = MergeCov {
                    idx,
                    part: Some(ws),
                    len: ws.indices().len(),
                    base_hits: 0,
                };
                let list_hash = Some(wordlist.list_hash());
                if !wordlist.has_sorted_index() {
                    // Cannot be merged exactly.
                    stats.skipped.push(idx);
                } else if let Some(source) = sources.iter_mut().find(|s| s.list_hash == list_hash) {
                    source.covs.push(merge_cov);
                } else {
                    let words = wordlist
                        .stream_sorted()
                        .with_context(|| format!("opening coverage {idx}"))?
                        .into_iter()
                        .flatten();
                    sources.push(MergeSource {
                        list_hash,
                        words: (Box::new(words) as Box<dyn Iterator<Item = _>>).peekable(),
                        covs: vec![merge_cov],
                    });
                }
            }
            ConcreteSpace::InlineWordlist(iws) => {
                let mut words: Vec<PasswordCandidate> = iws.iter().collect();
                words.sort();
                let words = words.into_iter().map(|word| Ok((word, 0u32)));
                sources.push(MergeSource {
                    list_hash: None,
                    words: (Box::new(words) as Box<dyn Iterator<Item = _>>).peekable(),
                    covs: vec![MergeCov {
                        idx,
                        part: None,
                        len: iws.word_count() as u64,
                        base_hits: 0,
                    }],
                });
            }
            ConcreteSpace::Cartesian(cs) => pred_covs.push(PredCov {
                idx,
                predicate: Box::new(move |word: &[u8]| cs.contains_candidate(word)),
                base_hits: 0,
            }),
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

        for source in &mut sources {
            covered |= source.matches(&word)?;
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

    for cov in sources.iter().flat_map(|source| &source.covs) {
        if cov.len > 0 && cov.base_hits == cov.len {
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
        if base_distinct > 0 && cov.len > 0 && cov.base_hits == 0 {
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

    // Emit kept words in original file order, restricted to the base ranges.
    let mut kept_count: u64 = 0;
    let mut stream = base.stream()?;
    let indices = base.index_ranges();
    let indices = indices.into_iter().flat_map(|(start, end)| start..=end);
    for (idx, word) in indices.zip(stream.by_ref()) {
        if kept.get(idx) {
            sink(&word)?;
            kept_count += 1;
        }
    }
    stream.finish()?;
    stats.kept_count = Decimal::from(kept_count);
    Ok(stats)
}

/// A wordlist checked for candidates through its sorted index, with a bloom
/// prefilter so most negatives never reach the exact lookup, and the coverages
/// that are parts of it.
struct Oracle<'a> {
    list_hash: &'a str,
    bloom: Bloom,
    reader: SortedIndexReader,
    covs: Vec<OracleCov<'a>>,
}

struct OracleCov<'a> {
    idx: usize,
    ws: &'a WordListSpace,
    hits: u64,
}

impl Oracle<'_> {
    /// Count `word` for the coverages that contain it. Returns whether there is
    /// any.
    fn matches(&mut self, word: &[u8]) -> anyhow::Result<bool> {
        if !self.bloom.contains(word) {
            return Ok(false);
        }
        let found = self.reader.find(word);
        let found = found.with_context(|| format!("reading coverage {}", self.covs[0].idx))?;
        let Some(index) = found else {
            return Ok(false);
        };
        let mut covered = false;
        for cov in &mut self.covs {
            if cov.ws.indices_contain(index) {
                covered = true;
                cov.hits += 1;
            }
        }
        Ok(covered)
    }
}

/// Limit on the pieces [`is_covered`] keeps, which bounds its time and memory.
const MAX_PIECES: usize = 10_000;

/// Append the parts of `piece` outside `cut` to `out`, as disjoint products.
fn subtract(mut piece: ProductMask, cut: &ProductMask, out: &mut Vec<ProductMask>) {
    let Some(common) = intersect(&piece, cut) else {
        out.push(piece);
        return;
    };
    for (k, inside) in common.iter().enumerate() {
        // Outside in dimension k, inside in all dimensions before it.
        let outside = std::array::from_fn(|i| piece[k][i] & !inside[i]);
        if outside != [0; 4] {
            let mut rest = piece.clone();
            rest[k] = outside;
            out.push(rest);
        }
        piece[k] = *inside;
    }
}

/// Whether the cartesian coverages contain the base member `member`, alone or
/// together. `coverages` holds the members of each coverage.
///
/// `true` is always right. `false` can also mean that what the coverages leave
/// over falls into too many pieces to decide; the candidates are then
/// enumerated, which gives the same result.
fn is_covered(member: &ProductMask, coverages: &[Vec<ProductMask>]) -> bool {
    let size = product_size(member);
    let mut parts: Vec<(Decimal, ProductMask)> = Vec::new();
    let mut total = Decimal::ZERO;
    for sets in coverages {
        // Members of one coverage are disjoint, so their parts add up.
        let mut in_coverage = Decimal::ZERO;
        for part in sets.iter().filter_map(|set| intersect(member, set)) {
            let part_size = product_size(&part);
            in_coverage += part_size;
            parts.push((part_size, part));
        }
        if in_coverage == size {
            return true;
        }
        total = total.saturating_add(in_coverage);
    }
    if total < size {
        return false;
    }
    // Different coverages can overlap, so take their parts away one by one.
    // Starting with the large ones keeps the number of pieces low.
    parts.sort_by_key(|(part_size, _)| std::cmp::Reverse(*part_size));
    let mut left = vec![member.clone()];
    for (_, part) in &parts {
        let mut next = Vec::with_capacity(left.len());
        for piece in left {
            subtract(piece, part, &mut next);
        }
        left = next;
        if left.is_empty() {
            return true;
        }
        if left.len() > MAX_PIECES {
            return false;
        }
    }
    false
}

/// What the cartesian coverages of a cartesian base reveal without enumerating
/// it.
struct Structure {
    /// per base member, whether the coverages contain it
    covered: Vec<bool>,
    /// per coverage, whether it is known to share nothing with the base
    disjoint: Vec<bool>,
    facts: Vec<Fact>,
}

impl Structure {
    fn analyse(base: &CartesianSpace, coverages: &[ConcreteSpace]) -> Structure {
        let base_len = base.len();
        let members: Vec<ProductMask> = base.sets().iter().map(|set| set.masks()).collect();
        let mut structure = Structure {
            covered: vec![false; members.len()],
            disjoint: vec![false; coverages.len()],
            facts: Vec::new(),
        };
        if members.is_empty() {
            return structure;
        }
        let mut relevant: Vec<Vec<ProductMask>> = Vec::new();
        for (i, cov) in coverages.iter().enumerate() {
            let ConcreteSpace::Cartesian(cov) = cov else {
                continue;
            };
            let sets: Vec<ProductMask> = cov.sets().iter().map(|set| set.masks()).collect();
            // Members are disjoint on both sides, so this is exact.
            let common: Decimal = members
                .iter()
                .flat_map(|a| sets.iter().filter_map(|b| intersect(a, b)))
                .map(|part| product_size(&part))
                .sum();
            if common == base_len {
                structure.covered.fill(true);
                structure.facts.push(Fact {
                    left: FactSide::Coverage(i),
                    right: FactSide::Base,
                    relation: FactRelation::Contains,
                });
                return structure;
            }
            if common == Decimal::ZERO {
                structure.disjoint[i] = true;
                structure.facts.push(Fact {
                    left: FactSide::Base,
                    right: FactSide::Coverage(i),
                    relation: FactRelation::Disjoint,
                });
            } else {
                relevant.push(sets);
            }
        }
        for (member, covered) in members.iter().zip(&mut structure.covered) {
            *covered = is_covered(member, &relevant);
        }
        structure
    }
}

/// Test one enumerated base candidate against the coverage predicates and
/// wordlist oracles, and emit it when uncovered.
fn process_candidate(
    word: &[u8],
    pred_covs: &mut [(usize, PredFn<'_>, u64)],
    oracles: &mut [Oracle<'_>],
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
    for oracle in oracles.iter_mut() {
        covered |= oracle.matches(word)?;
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
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
) -> anyhow::Result<DifferenceStats> {
    let mut stats = DifferenceStats {
        base_count: base.len(),
        kept_count: Decimal::ZERO,
        skipped: Vec::new(),
        facts: Vec::new(),
    };

    // This comes before any wordlist is opened: if the cartesian coverages
    // contain the whole base, the others do not matter.
    let structure = match base {
        ConcreteSpace::Cartesian(cs) => Structure::analyse(cs, coverages),
        _ => Structure {
            covered: Vec::new(),
            disjoint: vec![false; coverages.len()],
            facts: Vec::new(),
        },
    };
    stats.facts = structure.facts;
    let set_skipped = structure.covered;
    if !set_skipped.is_empty() && set_skipped.iter().all(|s| *s) {
        return Ok(stats);
    }
    let fully_enumerated = !set_skipped.iter().any(|s| *s);

    let mut pred_covs: Vec<(usize, PredFn<'_>, u64)> = Vec::new();
    let mut oracles: Vec<Oracle> = Vec::new();

    for (i, cov) in coverages.iter().enumerate() {
        match cov {
            // Removes nothing, and the fact is already recorded.
            ConcreteSpace::Cartesian(_) if structure.disjoint[i] => {}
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
                let wordlist = ws.wordlist();
                let list_hash = wordlist.list_hash();
                let cov = OracleCov {
                    idx: i,
                    ws,
                    hits: 0,
                };
                if !wordlist.has_sorted_index() {
                    stats.skipped.push(i);
                } else if let Some(oracle) = oracles.iter_mut().find(|o| o.list_hash == list_hash) {
                    oracle.covs.push(cov);
                } else {
                    let context = || format!("opening coverage {i}");
                    if let Some(reader) = wordlist.sorted_reader().with_context(context)? {
                        oracles.push(Oracle {
                            list_hash,
                            bloom: wordlist.bloom().with_context(context)?,
                            reader,
                            covs: vec![cov],
                        });
                    }
                }
            }
        }
    }

    let mut kept_count: u64 = 0;
    let mut visited: u64 = 0;
    match base {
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
                        &mut oracles,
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
                    &mut oracles,
                    sink,
                    &mut kept_count,
                )?;
            }
        }
        ConcreteSpace::Wordlist(_) => unreachable!("wordlist bases use the merge path"),
    }

    stats.kept_count = Decimal::from(kept_count);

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
        for cov in oracles.iter().flat_map(|oracle| &oracle.covs) {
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

#[cfg(test)]
mod test {
    use super::*;
    use crate::space::CartesianSet;
    use crate::{CharSet, InlineWordListSpace};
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
    }

    #[test]
    fn test_short_sorted_list_is_error() {
        // Regression: the words after the cut were dropped from the result as
        // a base, and kept in it as a coverage.
        let (dir, wl) = import(b"a\nb\nc\nd");
        std::fs::write(dir.path().join("sorted.txt"), b"a\nb\n").unwrap();
        let list = ConcreteSpace::Wordlist(full(&wl));
        assert!(run(&list, &[]).is_err());
        assert!(run(&inline(&[b"c"]), std::slice::from_ref(&list)).is_err());
        let (_dir2, wl2) = import(b"c\nx");
        assert!(run(&ConcreteSpace::Wordlist(full(&wl2)), &[list]).is_err());
    }

    fn contains(left: FactSide, right: FactSide) -> Fact {
        Fact {
            left,
            right,
            relation: FactRelation::Contains,
        }
    }

    fn disjoint(cov: usize) -> Fact {
        Fact {
            left: FactSide::Base,
            right: FactSide::Coverage(cov),
            relation: FactRelation::Disjoint,
        }
    }

    fn split(base: &ConcreteSpace, size: u64) -> Vec<ConcreteSpace> {
        let mut rest = base.clone();
        let mut chunks = Vec::new();
        while !rest.is_empty() {
            chunks.push(rest.split_off(Decimal::from(size)).to_concrete());
        }
        chunks
    }

    #[test]
    fn test_cartesian_base_minus_its_chunks_is_not_enumerated() {
        // 95^8 candidates: this only ends if it is decided structurally
        let base = cartesian(&vec![CharSet::AllPrintable; 8]);
        let mut chunks = split(&base, 400_000_000_000_000);
        assert!(chunks.len() > 10);
        let (out, stats) = run(&base, &chunks).unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.base_count, base.len());
        assert_eq!(stats.kept_count, Decimal::ZERO);

        // the same in any order, and with overlapping coverages among them
        chunks.reverse();
        chunks.insert(0, chunks[3].clone());
        let mut partial = vec![CharSet::AllPrintable; 8];
        partial[7] = CharSet::Digits;
        chunks.insert(0, cartesian(&partial));
        chunks.push(cartesian(&[CharSet::Digits]));
        let (_, stats) = run(&base, &chunks).unwrap();
        assert_eq!(stats.kept_count, Decimal::ZERO);
        assert_eq!(stats.facts, vec![disjoint(chunks.len() - 1)]);

        // one coverage that holds the base in several members
        let sets: Vec<CartesianSet> = split(&base, 400_000_000_000_000)
            .into_iter()
            .flat_map(|c| match c {
                ConcreteSpace::Cartesian(cs) => cs.into_sets(),
                _ => unreachable!(),
            })
            .collect();
        let union = ConcreteSpace::Cartesian(CartesianSpace::from_sets(&sets).unwrap());
        let (_, stats) = run(&base, &[union]).unwrap();
        assert_eq!(stats.kept_count, Decimal::ZERO);
        assert_eq!(
            stats.facts,
            vec![contains(FactSide::Coverage(0), FactSide::Base)]
        );
    }

    #[test]
    fn test_cartesian_difference_matches_brute_force() {
        // Every pair of coverages from a pool that contains, splits, overlaps
        // and misses the base, checked against plain membership tests.
        let cs = CharSet::custom_str;
        let union = |sets: &[[&str; 2]]| {
            let sets: Vec<_> = sets
                .iter()
                .map(|[a, b]| CartesianSet::from(&[cs(a), cs(b)]))
                .collect();
            ConcreteSpace::Cartesian(CartesianSpace::from_sets(&sets).unwrap())
        };
        let bases = [
            union(&[["abc", "xyz"]]),
            union(&[["ab", "xy"], ["cd", "xyz"]]),
        ];
        let pool = [
            union(&[["a", "xyz"]]),
            union(&[["bc", "xyz"]]),
            union(&[["ab", "xyz"], ["cd", "xy"]]),
            union(&[["abcd", "z"]]),
            union(&[["abc", "xy"]]),
            union(&[["abcd", "wxyz"]]),
            union(&[["q", "xyz"]]),
            union(&[]),
            cartesian(&[cs("abc")]),
            inline(&[b"ax", b"cz", b"zz"]),
        ];
        for base in &bases {
            for a in &pool {
                for b in &pool {
                    let covs = [a.clone(), b.clone()];
                    let expected: Vec<_> = base
                        .iter()
                        .filter(|w| !covs.iter().any(|c| c.contains(w)))
                        .collect();
                    let (out, stats) = run(base, &covs).unwrap();
                    assert_eq!(out, expected, "{base:?} minus {covs:?}");
                    assert_eq!(stats.kept_count, Decimal::from(expected.len()));
                    for fact in &stats.facts {
                        let FactSide::Coverage(i) = (match fact.left {
                            FactSide::Base => fact.right,
                            side => side,
                        }) else {
                            unreachable!()
                        };
                        let hits = base.iter().filter(|w| covs[i].contains(w)).count();
                        match fact.relation {
                            FactRelation::Disjoint => assert_eq!(hits, 0),
                            FactRelation::Contains => {
                                assert_eq!(Decimal::from(hits), base.len())
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_many_chunks_of_one_wordlist() {
        // More chunks than a process may usually have open files.
        let words: String = (0..1300).map(|i| format!("w{i}\n")).collect();
        let (_dir, wl) = import(words.as_bytes());
        let whole = ConcreteSpace::Wordlist(full(&wl));
        let mut chunks = split(&whole, 2);
        assert_eq!(chunks.len(), 650);
        let removed = chunks.remove(100);

        // enumerated base
        let base = inline(&[b"w0", b"w200", b"w201", b"w1299", b"x"]);
        let (out, stats) = run(&base, &chunks).unwrap();
        assert_eq!(out, vec![b"w200".to_vec(), b"w201".to_vec(), b"x".to_vec()]);
        assert_eq!(stats.facts.len(), chunks.len() - 2, "all but two disjoint");

        // merged base
        let (out, stats) = run(&whole, &chunks).unwrap();
        assert_eq!(out, removed.iter().collect::<Vec<_>>());
        let expected: Vec<_> = (0..chunks.len())
            .map(|i| contains(FactSide::Base, FactSide::Coverage(i)))
            .collect();
        assert_eq!(stats.facts, expected);
    }

    #[test]
    fn test_result_without_kept_candidates_is_exact() {
        // Regression: the skipped coverage was still reported when the others
        // removed everything by enumeration or merging.
        let (_dir, unsorted) = handmade(b"a\n");
        let (_dir2, sorted) = import(b"a");
        let covs = [ConcreteSpace::Wordlist(full(&unsorted)), inline(&[b"a"])];
        for base in [inline(&[b"a"]), ConcreteSpace::Wordlist(full(&sorted))] {
            let (out, stats) = run(&base, &covs).unwrap();
            assert!(out.is_empty());
            assert!(stats.skipped.is_empty());
            let (_, stats) = run(&base, &covs[..1]).unwrap();
            assert_eq!(stats.skipped, vec![0]);
        }
    }

    #[test]
    fn test_cartesian_cover_needs_no_wordlist_files() {
        let (dir, wl) = import(b"a\nb");
        std::fs::remove_file(dir.path().join("sorted.txt")).unwrap();
        let list = ConcreteSpace::Wordlist(full(&wl));
        let cover = cartesian(&[CharSet::AllPrintable]);
        let base = cartesian(&[CharSet::Lower]);
        for covs in [[list.clone(), cover.clone()], [cover.clone(), list.clone()]] {
            let (_, stats) = run(&base, &covs).unwrap();
            assert_eq!(stats.kept_count, Decimal::ZERO);
        }
        // otherwise the error says which coverage and which file
        let err = run(&base, &[cartesian(&[CharSet::Digits]), list]).unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains("coverage 1"), "{err}");
        assert!(err.contains("sorted.txt"), "{err}");
    }

    #[test]
    fn test_enumerated_wordlist_coverage_is_limited_to_its_ranges() {
        let (_dir, wl) = import(b"a\nb\nc\nd");
        let cov = ConcreteSpace::Wordlist(subset(&wl, &[(2, 3)]));
        let base = inline(&[b"a", b"b", b"c", b"d", b"e"]);
        let (out, _) = run(&base, &[cov]).unwrap();
        assert_eq!(out, vec![b"a".to_vec(), b"b".to_vec(), b"e".to_vec()]);
    }

    #[test]
    fn test_products_of_other_lengths_do_not_cover() {
        let base = cartesian(&[CharSet::Digits, CharSet::Digits]);
        for other in [
            cartesian(&[CharSet::Digits]),
            cartesian(&vec![CharSet::Digits; 3]),
        ] {
            let (out, stats) = run(&base, &[other]).unwrap();
            assert_eq!(out.len(), 100);
            assert_eq!(stats.facts, vec![disjoint(0)]);
        }
    }

    #[test]
    fn test_facts_for_every_kind_of_coverage() {
        let (_dir, list) = import(b"a\nb");
        let (_dir2, more) = import(b"a\nb\nc");
        let (_dir3, other) = import(b"x\ny");
        let wordlist = |wl| ConcreteSpace::Wordlist(full(wl));
        let covers = [
            wordlist(&more),
            inline(&[b"a", b"b", b"c"]),
            cartesian(&[CharSet::Lower]),
        ];
        let misses = [
            wordlist(&other),
            inline(&[b"x"]),
            cartesian(&[CharSet::Digits]),
        ];
        for base in [
            wordlist(&list),
            inline(&[b"a", b"b"]),
            cartesian(&[CharSet::custom_str("ab")]),
        ] {
            for cov in &covers {
                let (_, stats) = run(&base, std::slice::from_ref(cov)).unwrap();
                assert_eq!(
                    stats.facts,
                    vec![contains(FactSide::Coverage(0), FactSide::Base)],
                    "{base:?} minus {cov:?}"
                );
            }
            for cov in &misses {
                let (_, stats) = run(&base, std::slice::from_ref(cov)).unwrap();
                assert_eq!(stats.facts, vec![disjoint(0)], "{base:?} minus {cov:?}");
            }
        }
    }
}
