//! Set operations over concrete candidate spaces.
//!
//! [`difference`] subtracts a list of coverage spaces from a base space and
//! streams the kept candidates into a sink. Duplicates cannot occur: wordlists
//! and inline lists are de-duplicated, and cartesian spaces are unions of
//! pairwise disjoint products.
//!
//! Implemented strategy (wordlist bases):
//!
//! | base \ coverage | wordlist | inline | cartesian |
//! |---|---|---|---|
//! | **wordlist** | sorted merge over `sorted.txt` | sorted merge in memory | membership predicate |
//!
//! Remaining bases (cartesian and inline) use an enumerated strategy added in a
//! later change. A coverage that cannot be applied (for example a wordlist with
//! no sorted index) is skipped, `degraded` is set and its index is recorded in
//! [`DifferenceStats::skipped`].
//!
//! Containment and disjointness between the base and a coverage are discovered
//! as a byproduct and reported in [`DifferenceStats::facts`]; callers decide
//! whether to persist them.

use crate::{CandidateSpace, ConcreteSpace, PasswordCandidate, WordListSpace};
use anyhow::anyhow;
use rust_decimal::Decimal;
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
    /// True when some coverage could not be applied exactly and was skipped.
    pub degraded: bool,
    /// Indexes of coverages that were skipped.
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
    match base {
        ConcreteSpace::Wordlist(ws) => wordlist_difference(ws, coverages, sink),
        _ => Err(anyhow!(
            "difference for enumerated bases is not implemented yet"
        )),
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

fn classify_sorted_cov<'a>(cov: &'a ConcreteSpace) -> SortedCov<'a> {
    match cov {
        ConcreteSpace::Wordlist(ws) => {
            let sorted = match ws.wordlist().stream_sorted() {
                Ok(Some(it)) => it,
                // No sorted index: cannot merge exactly.
                _ => return SortedCov::Unsupported,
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
            let words: Box<dyn Iterator<Item = anyhow::Result<PasswordCandidate>> + 'a> =
                Box::new(words.into_iter().map(|w| Ok::<_, anyhow::Error>(w)));
            SortedCov::Merge(words.peekable())
        }
        ConcreteSpace::Cartesian(cs) => {
            SortedCov::Predicate(Box::new(move |word: &[u8]| cs.contains_candidate(word)))
        }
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
        degraded: false,
        skipped: Vec::new(),
        facts: Vec::new(),
    };

    let Some(sorted) = base.wordlist().stream_sorted()? else {
        // Without a sorted index we can neither merge nor tell which duplicate
        // would have been kept; the caller should fall back to the original
        // space when nothing was excluded.
        stats.degraded = true;
        stats.kept_count = base.len();
        return Ok(stats);
    };

    let mut merge_covs: Vec<MergeCov> = Vec::new();
    let mut pred_covs: Vec<PredCov> = Vec::new();
    for (idx, cov) in coverages.iter().enumerate() {
        match classify_sorted_cov(cov) {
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
            SortedCov::Unsupported => {
                stats.skipped.push(idx);
                stats.degraded = true;
            }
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
            if let Some(Ok(cw)) = cov.words.peek() {
                if cw.as_slice() == word.as_slice() {
                    covered = true;
                    cov.base_hits += 1;
                    cov.matched_in_base += 1;
                    cov.words.next();
                    cov.distinct += 1;
                }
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
        while let Some(item) = cov.words.next() {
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

    // Emit kept words in original file order, restricted to the base ranges.
    let mut kept_count: u64 = 0;
    for (start, end) in base.index_ranges() {
        let stream = base
            .wordlist()
            .stream_candidates(start as usize..end as usize + 1)?;
        for (idx, word) in (start..).zip(stream) {
            if kept.get(idx) {
                sink(&word)?;
                kept_count += 1;
            }
        }
    }
    stats.kept_count = Decimal::from(kept_count);
    Ok(stats)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{CartesianSpace, CharSet, InlineWordListSpace};
    use sha2::{Digest, Sha256};
    use tempfile::TempDir;

    fn import(contents: &[u8]) -> (TempDir, crate::wordlist::WordList) {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.txt");
        std::fs::write(&src, contents).unwrap();
        let wl = crate::wordlist::WordList::import(&src, dir.path().to_path_buf(), Some(2))
            .unwrap();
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
        std::fs::write(dir.path().join("meta.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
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
        assert!(!stats.degraded);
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
        assert!(!stats.degraded);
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
        let cov = ConcreteSpace::Cartesian(CartesianSpace::from_charsets(&[
            CharSet::custom_str("ab"),
        ]));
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
        assert!(stats.degraded);
        assert_eq!(stats.skipped, vec![0]);
    }

    #[test]
    fn test_base_without_sorted_index_degrades() {
        let (_dir, wl) = handmade(b"one\ntwo");
        let base = ConcreteSpace::Wordlist(full(&wl));
        let (out, stats) = run(&base, &[]).unwrap();
        assert!(out.is_empty());
        assert!(stats.degraded);
        assert_eq!(stats.kept_count, stats.base_count);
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
        assert!(stats.degraded);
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
        assert!(!stats.degraded);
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
}
