//! Wordlist loading, indexing and lookup utilities.
//!
//! A wordlist is a directory containing:
//! - `list.txt`: one word per line, in original order
//! - `meta.json`: [`WordListMeta`] with the word count, file lengths and the
//!   names of the generated index files
//! - `word_index-<N>.bin`: `u64` byte offsets of every `N`-th word in `list.txt`
//! - `sorted.txt`, `sorted_indices.bin`, `sorted_offsets_<K>.bin`: the sorted
//!   index (see [`create_sorted_list`])
//!
//! Sorted index layout:
//! - `sorted.txt` holds the unique words in ascending byte order, one per line,
//!   in the same text form as `list.txt`
//! - `sorted_indices.bin` holds one `u32` original index per sorted word. For
//!   duplicate words the first occurrence is stored, so lookups are unambiguous
//! - `sorted_offsets_<K>.bin` holds one `u64` byte offset into `sorted.txt` per
//!   block of `K` sorted words. Lookups seek to a block and scan at most `K`
//!   words, so the checkpoint file costs `8/K` bytes per word instead of a
//!   full offset array. `K` is recorded in the metadata and in the file name.
//!
//! Byte offsets are `u64`, so wordlists larger than 4 GiB are supported.
//! Original word indices are `u32`, which caps a wordlist at [`u32::MAX`]
//! words; words are limited to [`u32::MAX`] bytes.

use crate::PasswordCandidate;
use crate::bloom::Bloom;
use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{File, metadata},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};
use uuid::Uuid;

const LIST_FILE: &str = "list.txt";
const META_FILE: &str = "meta.json";
/// Number of sorted words covered by one checkpoint offset.
const SORTED_CHECKPOINT: usize = 128;
/// Default step between the words recorded in the word index.
const DEFAULT_INDEX_STEP: usize = 5000;
const SORTED_WORDS_FILE: &str = "sorted.txt";
const SORTED_INDICES_FILE: &str = "sorted_indices.bin";
const SORTED_OFFSETS_PREFIX: &str = "sorted_offsets_";
/// Persisted bloom filter file.
const BLOOM_FILE: &str = "bloom.bin";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SortedIndexMeta {
    /// words in ascending byte order, newline-delimited
    words: PathBuf,
    /// `u32` original index per sorted word (first occurrence for duplicates)
    indices: PathBuf,
    /// `u64` byte offsets into `words`, one per checkpoint block
    offsets: PathBuf,
    /// number of sorted words per checkpoint offset
    checkpoint: usize,
    /// number of distinct words in the sorted files
    unique_words: usize,
    words_len: u64,
    indices_len: u64,
    offsets_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WordListMeta {
    /// number of elements in the wordlist
    size: usize,
    /// byte length of `list.txt` at import time, used to detect modification
    list_len: u64,
    /// SHA-256 of the de-duplicated `list.txt`, hex
    list_hash: String,
    /// SHA-256 of the input file before de-duplication, hex
    source_hash: String,
    /// number of duplicate entries removed at import
    removed_duplicates: usize,
    /// map of `N` to `word_index-<N>.bin`
    word_index_files: HashMap<usize, PathBuf>,
    /// sorted index files, if the sorted list could be built
    sorted: Option<SortedIndexMeta>,
    /// SHA-256 of every index file, hex. Empty for wordlists imported before
    /// this was recorded.
    #[serde(default)]
    index_hashes: BTreeMap<PathBuf, String>,
}

/// The result of building the sorted index, including de-duplication details.
pub(crate) struct SortedBuild {
    meta: SortedIndexMeta,
    source_hash: [u8; 32],
    list_hash: [u8; 32],
    removed_duplicates: usize,
}

/// What [`WordList::import`] would record for a wordlist file, computed by
/// [`WordList::summary`] without writing anything.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordListSummary {
    /// number of words (lines) in the file, including duplicates
    pub words: usize,
    /// number of distinct words; the imported wordlist's
    /// [`len`](WordList::len) and the `size` in `meta.json`
    pub unique_words: usize,
    /// number of duplicate entries import would remove (`words - unique_words`)
    pub removed_duplicates: usize,
    /// SHA-256 of the de-duplicated content, lowercase hex
    pub list_hash: String,
    /// SHA-256 of the file's raw bytes, lowercase hex
    pub source_hash: String,
    /// identity the imported wordlist would have
    pub wordlist_id: Uuid,
}

/// Represents a wordlist with accompanying metadata.
/// For candidate spaces based on wordlists, see `WordListSpace`.
#[derive(Debug, Clone)]
pub struct WordList {
    /// path to the directory containing the wordlist and its indices
    basedir: PathBuf,
    /// metadata, loaded and validated at construction
    meta: WordListMeta,
}

impl WordList {
    /// Load an existing wordlist that was previously imported.
    ///
    /// Fails if the metadata is missing or invalid, or if any recorded file has
    /// a different length than at import time. The contents are not read; see
    /// [`WordList::verify_hash`].
    ///
    /// A relative `basedir` is resolved against the current directory now, so
    /// changing the directory later does not affect the wordlist.
    ///
    /// The files are opened again for every operation. If another list has been
    /// imported into the directory since, operations return an error instead of
    /// working on the new words; load the wordlist again to use it.
    pub fn load(basedir: PathBuf) -> anyhow::Result<WordList> {
        let basedir = std::path::absolute(&basedir)
            .with_context(|| format!("resolving wordlist directory {basedir:?}"))?;
        let meta = read_meta(&basedir)?;
        let wordlist = WordList { basedir, meta };
        wordlist
            .validate()
            .with_context(|| format!("loading wordlist {}", wordlist.basedir.display()))?;
        Ok(wordlist)
    }

    /// Check that `meta.json` still describes the list this handle was loaded
    /// from.
    ///
    /// Import removes `meta.json` before it replaces any other file and writes
    /// the new one last. So if this succeeds *after* files were opened, those
    /// files belong to this list, and they keep their content while open.
    fn check_unchanged(&self) -> anyhow::Result<()> {
        let changed = || {
            format!(
                "wordlist {} was replaced after it was loaded",
                self.basedir.display()
            )
        };
        let current = read_meta(&self.basedir).with_context(changed)?;
        if parse_hash(&current.list_hash)? != parse_hash(&self.meta.list_hash)?
            || current.list_len != self.meta.list_len
        {
            bail!(changed());
        }
        Ok(())
    }

    /// Open a file of the wordlist directory.
    fn open(&self, name: impl AsRef<Path>) -> anyhow::Result<BufReader<File>> {
        Ok(BufReader::new(open_file(&self.basedir.join(name))?))
    }

    /// Identity of this wordlist, derived from the SHA-256 of its de-duplicated
    /// content. Re-importing the same content yields the same id.
    pub fn wordlist_id(&self) -> Uuid {
        uuid_from_hash(&self.meta.list_hash)
    }

    /// SHA-256 of the de-duplicated words, each followed by one newline, as
    /// lowercase hex.
    ///
    /// This is the hash of the `list.txt` file unless its last line has no
    /// newline: the hash does not depend on that.
    pub fn list_hash(&self) -> &str {
        &self.meta.list_hash
    }

    /// SHA-256 of the input file before de-duplication, lowercase hex.
    pub fn source_hash(&self) -> &str {
        &self.meta.source_hash
    }

    /// Number of duplicate entries removed at import.
    pub fn removed_duplicates(&self) -> usize {
        self.meta.removed_duplicates
    }

    /// Read the wordlist's files completely and compare them with the hashes
    /// recorded at import. This is too slow for large lists to be part of
    /// [`WordList::load`].
    ///
    /// Covers `list.txt` and the index files. Wordlists imported by earlier
    /// versions have no hashes for the index files; for those only `list.txt`
    /// is checked, and importing the list again adds the hashes. `bloom.bin`
    /// has its own checksum, which is checked whenever it is loaded.
    pub fn verify_hash(&self) -> anyhow::Result<()> {
        self.check_unchanged()?;
        let actual = sha256_canonical_file(&self.basedir.join(LIST_FILE))?;
        if actual != parse_hash(&self.meta.list_hash)? {
            bail!("wordlist content does not match the recorded hash");
        }
        for (name, expected) in &self.meta.index_hashes {
            if sha256_file(&self.basedir.join(name))? != parse_hash(expected)? {
                bail!("index file {name:?} does not match the recorded hash");
            }
        }
        Ok(())
    }

    /// Number of (unique) words in the wordlist. Duplicates were removed at
    /// import, so this is the `size` recorded in `meta.json`; see
    /// [`removed_duplicates`](WordList::removed_duplicates) for how many
    /// entries were dropped.
    pub fn len(&self) -> usize {
        self.meta.size
    }

    pub fn is_empty(&self) -> bool {
        self.meta.size == 0
    }

    /// Whether the sorted index (needed for exact lookups) exists.
    pub fn has_sorted_index(&self) -> bool {
        self.meta.sorted.is_some()
    }

    /// Base directory containing the wordlist and its indices.
    pub fn basedir(&self) -> &Path {
        &self.basedir
    }

    /// Check that `list.txt` and every recorded index file still have the
    /// expected length and that the lengths agree with `size`.
    ///
    /// `mtime` is deliberately not compared: without logging there is no way to
    /// report a same-length modification, so it is treated as unchanged.
    fn validate(&self) -> anyhow::Result<()> {
        parse_hash(&self.meta.list_hash)?;
        parse_hash(&self.meta.source_hash)?;
        if self.meta.size > u32::MAX as usize {
            bail!(
                "corrupt metadata: {} words exceeds the u32::MAX limit",
                self.meta.size
            );
        }
        // Every word takes at least one byte, its newline or, for the last one,
        // a character.
        if self.meta.size as u64 > self.meta.list_len {
            bail!(
                "corrupt metadata: {} words in {} bytes",
                self.meta.size,
                self.meta.list_len
            );
        }
        for (name, hash) in &self.meta.index_hashes {
            check_file_name(name)?;
            parse_hash(hash)?;
        }
        for (n, file) in &self.meta.word_index_files {
            if *n == 0 {
                bail!("corrupt metadata: word index {file:?} has step 0");
            }
            check_file_name(file)?;
        }
        if let Some(sorted) = &self.meta.sorted {
            if sorted.checkpoint == 0 {
                bail!("corrupt metadata: sorted index checkpoint is 0");
            }
            check_file_name(&sorted.words)?;
            check_file_name(&sorted.indices)?;
            check_file_name(&sorted.offsets)?;
        }
        let list_path = self.basedir.join("list.txt");
        let list_len = file_len(&list_path)?;
        if list_len != self.meta.list_len {
            bail!(
                "wordlist changed: list.txt is {list_len} bytes, expected {}",
                self.meta.list_len
            );
        }
        for (n, file) in &self.meta.word_index_files {
            let path = self.basedir.join(file);
            let expected = 8 * expected_index_entries(self.meta.size, *n);
            let found = file_len(&path)?;
            if found != expected {
                bail!(
                    "corrupt index {file:?}: {found} bytes, expected {expected} for {} words",
                    self.meta.size
                );
            }
        }
        if let Some(sorted) = &self.meta.sorted {
            if sorted.unique_words != self.meta.size {
                bail!(
                    "corrupt sorted index: it holds {} of {} words",
                    sorted.unique_words,
                    self.meta.size
                );
            }
            let words_len = file_len(&self.basedir.join(&sorted.words))?;
            if words_len != sorted.words_len {
                bail!(
                    "corrupt sorted word list: {words_len} bytes, expected {}",
                    sorted.words_len
                );
            }
            let indices_len = file_len(&self.basedir.join(&sorted.indices))?;
            let expected_indices = 4 * sorted.unique_words as u64;
            if indices_len != sorted.indices_len || indices_len != expected_indices {
                bail!(
                    "corrupt sorted index file: {indices_len} bytes, expected {expected_indices}"
                );
            }
            let offsets_len = file_len(&self.basedir.join(&sorted.offsets))?;
            let expected_offsets = 8 * num_blocks(sorted.unique_words, sorted.checkpoint) as u64;
            if offsets_len != sorted.offsets_len || offsets_len != expected_offsets {
                bail!(
                    "corrupt sorted offsets file: {offsets_len} bytes, expected {expected_offsets}"
                );
            }
        }
        Ok(())
    }

    /// Import a new wordlist and create all required indices.
    ///
    /// `basedir` is an existing directory that will store the copied wordlist,
    /// metadata and indices. It may hold an earlier import, which is replaced,
    /// and `wordlist` may be the `list.txt` of that import.
    ///
    /// Words end at a newline. Carriage returns before it are dropped, so a
    /// list with Windows line endings holds the same words as one without, and
    /// duplicates are removed keeping the first occurrence.
    ///
    /// Everything is built in a temporary directory inside `basedir` and
    /// renamed into place at the end, `meta.json` last. An import that fails
    /// while building leaves an earlier import untouched, one that is
    /// interrupted while renaming leaves a directory that does not load, and
    /// files opened before the import keep their old content.
    ///
    /// Fails if `wordlist` is one of the files import generates in `basedir`,
    /// such as `sorted.txt`, because it would be overwritten.
    pub fn import(
        wordlist: &Path,
        basedir: PathBuf,
        index_step: Option<usize>,
    ) -> anyhow::Result<WordList> {
        let step = check_import_args(&basedir, index_step)?;
        let source = File::open(wordlist)
            .with_context(|| format!("opening wordlist {}", wordlist.display()))?;
        check_import_source(wordlist, &basedir, step)?;
        Self::import_stream(source, basedir, step)
            .with_context(|| format!("importing wordlist {}", wordlist.display()))
    }

    /// Import a new wordlist from a stream, e.g. the output of
    /// [`difference`](crate::setops::difference), and create all required
    /// indices.
    ///
    /// The stream holds one word per line, like the file given to
    /// [`WordList::import`], and the result is the same as importing a file
    /// with the same bytes: same `list_hash`, `source_hash`,
    /// `removed_duplicates`, `len()` and `wordlist_id()`.
    ///
    /// Nothing in `basedir` is replaced before the stream has been read to the
    /// end and all indices are built, so a stream that fails midway leaves no
    /// partial `list.txt` and no `meta.json` behind, and an earlier import in
    /// `basedir` is left untouched.
    ///
    /// Feeding the kept candidates of a difference through a pipe or a file:
    ///
    /// ```no_run
    /// # fn main() -> anyhow::Result<()> {
    /// use std::io::{BufWriter, Write};
    /// use std::path::PathBuf;
    /// use pwspaces::{difference, ConcreteSpace};
    /// use pwspaces::wordlist::WordList;
    /// # let (base, coverages): (ConcreteSpace, Vec<ConcreteSpace>) = unimplemented!();
    ///
    /// let mut out = BufWriter::new(std::fs::File::create("remaining.txt")?);
    /// difference(&base, &coverages, &mut |word| {
    ///     out.write_all(word)?;
    ///     out.write_all(b"\n")?;
    ///     Ok(())
    /// })?;
    /// out.flush()?;
    /// drop(out);
    ///
    /// let file = std::fs::File::open("remaining.txt")?;
    /// let wl = WordList::import_from_reader(file, PathBuf::from("./wordlists/remaining"), None)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn import_from_reader(
        reader: impl Read,
        basedir: PathBuf,
        index_step: Option<usize>,
    ) -> anyhow::Result<WordList> {
        let step = check_import_args(&basedir, index_step)?;
        Self::import_stream(reader, basedir, step)
    }

    /// Count, de-duplicate and hash a wordlist file without importing it.
    ///
    /// Returns the values [`WordList::import`] would record for `path`: the
    /// hashes come from the same code as import, so `list_hash`,
    /// `source_hash`, `removed_duplicates` and `wordlist_id` match the imported
    /// wordlist, and `unique_words` matches its [`len`](WordList::len).
    ///
    /// This writes nothing to disk, but it is not cheap: to find duplicates it
    /// reads every word into memory and sorts them, so it costs the same memory
    /// and time as the sort phase of an import.
    pub fn summary(path: &Path) -> anyhow::Result<WordListSummary> {
        let words = read_deduped(path)?;
        Ok(WordListSummary {
            words: words.total_words,
            unique_words: words.entries.len(),
            removed_duplicates: words.removed_duplicates(),
            list_hash: hex::encode(words.list_hash),
            source_hash: hex::encode(words.source_hash),
            wordlist_id: uuid_from_bytes(&words.list_hash),
        })
    }

    /// The import pipeline: build all files in a temporary directory inside
    /// `basedir`, then move them into place.
    fn import_stream(
        mut reader: impl Read,
        basedir: PathBuf,
        step: usize,
    ) -> anyhow::Result<WordList> {
        // Inside `basedir`, so that the files can be renamed into place. It is
        // deleted when dropped, on success and on every error path.
        let staging = tempfile::Builder::new()
            .prefix(".import-")
            .tempdir_in(&basedir)
            .with_context(|| format!("creating a directory in {}", basedir.display()))?;
        {
            let mut list = BufWriter::new(File::create(staging.path().join(LIST_FILE))?);
            std::io::copy(&mut reader, &mut list)?;
            list.flush()?;
        }
        let meta = build_import(staging.path(), step)?;
        install_import(staging.path(), &basedir, &meta)?;
        Self::load(basedir)
    }

    /// Load words in the given range. A range extending past the end of the
    /// wordlist yields the words that exist.
    ///
    /// Returns an error if `list.txt` ends before the number of words recorded
    /// in the metadata, rather than silently returning fewer words.
    pub fn load_candidates(&self, r: Range<usize>) -> anyhow::Result<Vec<PasswordCandidate>> {
        let mut stream = self.stream_candidates(r)?;
        let words = stream.by_ref().collect();
        stream.finish()?;
        Ok(words)
    }

    /// Stream words in the given range, opening the file once.
    ///
    /// The iterator yields plain words; a read error or a `list.txt` shorter
    /// than recorded ends the iteration early. Call
    /// [`WordListRangeIter::finish`] afterwards to find out whether the stream
    /// was complete.
    pub fn stream_candidates(&self, r: Range<usize>) -> anyhow::Result<WordListRangeIter> {
        self.stream_ranges(vec![r])
    }

    /// Stream the words of several ranges, which must be ascending, with the
    /// same files. See [`WordList::stream_candidates`].
    pub(crate) fn stream_ranges(
        &self,
        ranges: Vec<Range<usize>>,
    ) -> anyhow::Result<WordListRangeIter> {
        let reader = self.open(LIST_FILE)?;
        let index = match self.meta.word_index_files.iter().next() {
            Some((step, file)) => Some(WordIndexReader {
                step: *step,
                reader: self.open(file)?,
                next_entry: 0,
            }),
            None => None,
        };
        self.check_unchanged()?;
        let mut stream = WordListRangeIter {
            reader,
            index,
            buf: Vec::new(),
            ranges: ranges.into_iter(),
            end: 0,
            position: 0,
            offset: 0,
            size: self.meta.size,
            list_len: self.meta.list_len,
            error: None,
        };
        // Report a first range that cannot be reached here, not in `finish`.
        stream.start_next_range()?;
        Ok(stream)
    }

    /// Get a single word by its original index.
    ///
    /// `None` means that there is no such word or that it could not be read;
    /// [`WordList::try_get`] tells the two apart.
    pub fn get(&self, i: usize) -> Option<PasswordCandidate> {
        self.try_get(i).ok().flatten()
    }

    /// Get a single word by its original index, or `None` if the index is past
    /// the end of the wordlist.
    pub fn try_get(&self, i: usize) -> anyhow::Result<Option<PasswordCandidate>> {
        Ok(self.load_candidates(i..i.saturating_add(1))?.pop())
    }

    /// Find the original index of a word.
    ///
    /// `None` means that the word is not in the list or that the list could not
    /// be read; [`WordList::try_find`] tells the two apart.
    pub fn find(&self, candidate: &[u8]) -> Option<u32> {
        self.try_find(candidate).ok().flatten()
    }

    /// Find the original index of a word, or `None` if it is not in the list.
    ///
    /// Uses the sorted index when available and falls back to a linear scan if
    /// the wordlist has no sorted files or the sorted lookup fails. For many
    /// lookups use [`WordList::sorted_reader`], which keeps the files open.
    pub fn try_find(&self, candidate: &[u8]) -> anyhow::Result<Option<u32>> {
        if let Ok(Some(mut reader)) = self.sorted_reader()
            && let Ok(found) = reader.find(candidate)
        {
            return Ok(found);
        }
        let mut words = self.stream_candidates(0..self.len())?;
        let found = words.by_ref().position(|word| word == candidate);
        words.finish()?;
        // `load` caps the number of words at u32::MAX
        Ok(found.map(|index| index as u32))
    }

    /// Stream `(word, original index)` pairs from the sorted word list, in
    /// ascending byte order.
    ///
    /// Returns `Ok(None)` when the wordlist has no sorted files.
    pub fn stream_sorted(&self) -> anyhow::Result<Option<SortedWordIter>> {
        let Some(sorted) = &self.meta.sorted else {
            return Ok(None);
        };
        let words = self.open(&sorted.words)?;
        let indices = self.open(&sorted.indices)?;
        self.check_unchanged()?;
        Ok(Some(SortedWordIter {
            words,
            indices,
            remaining: sorted.unique_words,
        }))
    }

    /// Build the bloom filter in a background thread, if one is not already
    /// present, so that a later [`difference`](crate::setops::difference) does
    /// not have to. Returns the join handle so callers may wait for it.
    ///
    /// Nothing starts this automatically. Failures are ignored: the filter is a
    /// cache and [`bloom`] builds it when required. A process that exits during
    /// the build can leave a temporary `.bloom-*` file behind; join the handle
    /// to avoid that.
    ///
    /// [`bloom`]: WordList::bloom
    pub fn spawn_bloom_build(&self) -> Option<std::thread::JoinHandle<()>> {
        let wordlist = self.clone();
        std::thread::Builder::new()
            .name("pwspaces-bloom".into())
            .spawn(move || {
                let _ = wordlist.bloom();
            })
            .ok()
    }

    /// The wordlist's bloom filter, loaded from `bloom.bin`, or built and saved
    /// there if it is absent, stale or damaged.
    ///
    /// Wordlists never used as a coverage never pay for one. Saving is best
    /// effort: in a directory that cannot be written to, every call builds the
    /// filter again.
    ///
    /// Fails if `list.txt` cannot be read completely or does not have the
    /// recorded hash, since a filter of other words would hide words that are
    /// in the list.
    pub fn bloom(&self) -> anyhow::Result<Bloom> {
        let n = self.len() as u64;
        let list_hash = parse_hash(&self.meta.list_hash)?;
        if let Ok(data) = std::fs::read(self.basedir.join(BLOOM_FILE))
            && let Some(bloom) = Bloom::decode(&data, n, &list_hash)
        {
            return Ok(bloom);
        }
        let (num_bits, num_hashes) = Bloom::optimal_params(n);
        let mut bloom = Bloom::empty(num_bits, num_hashes);
        let mut hasher = Sha256::new();
        let mut words = self.stream_candidates(0..self.len())?;
        for word in words.by_ref() {
            bloom.insert(&word);
            hasher.update(&word);
            hasher.update(b"\n");
        }
        words.finish()?;
        if <[u8; 32]>::from(hasher.finalize()) != list_hash {
            bail!(
                "content of {} does not match the recorded hash",
                self.basedir.join(LIST_FILE).display()
            );
        }
        // The filter is complete; without a saved copy it is only slower.
        let _ = self.save_bloom(&bloom.encode(n, &list_hash));
        Ok(bloom)
    }

    fn save_bloom(&self, data: &[u8]) -> anyhow::Result<()> {
        let mut tmp = shared_tempfile_builder()
            .prefix(".bloom-")
            .tempfile_in(&self.basedir)?;
        tmp.write_all(data)?;
        tmp.as_file().sync_all()?;
        tmp.persist(self.basedir.join(BLOOM_FILE))
            .map_err(|e| e.error)?;
        Ok(())
    }

    /// Open a reader for exact lookups over the sorted index.
    ///
    /// The checkpoint offsets are loaded once; the reader is meant to be held
    /// across many lookups. Returns `Ok(None)` when the wordlist has no sorted
    /// files.
    pub fn sorted_reader(&self) -> anyhow::Result<Option<SortedIndexReader>> {
        let Some(sorted) = &self.meta.sorted else {
            return Ok(None);
        };
        let reader = SortedIndexReader::open(&self.basedir, sorted)?;
        self.check_unchanged()?;
        Ok(Some(reader))
    }
}

fn open_file(path: &Path) -> anyhow::Result<File> {
    File::open(path).with_context(|| format!("opening {}", path.display()))
}

fn file_len(path: &Path) -> anyhow::Result<u64> {
    let md = metadata(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(md.len())
}

fn read_meta(basedir: &Path) -> anyhow::Result<WordListMeta> {
    let path = basedir.join(META_FILE);
    serde_json::from_reader(BufReader::new(open_file(&path)?))
        .with_context(|| format!("reading {}", path.display()))
}

/// Check the arguments shared by all imports, before anything is written.
/// Returns the word index step.
fn check_import_args(basedir: &Path, index_step: Option<usize>) -> anyhow::Result<usize> {
    if !basedir.is_dir() {
        bail!("basedir {basedir:?} is not a directory");
    }
    let step = index_step.unwrap_or(DEFAULT_INDEX_STEP);
    if step == 0 {
        bail!("index step must be positive");
    }
    Ok(step)
}

/// Refuse a source that is one of the files import generates in `basedir`.
///
/// Import replaces directory entries and never writes through a link, so only
/// a source that resolves to such an entry can be lost. `list.txt` itself is
/// fine: it is replaced by a list with the same words.
fn check_import_source(wordlist: &Path, basedir: &Path, step: usize) -> anyhow::Result<()> {
    let source = wordlist.canonicalize()?;
    let dir = basedir.canonicalize()?;
    let generated = [
        META_FILE.to_string(),
        BLOOM_FILE.to_string(),
        SORTED_WORDS_FILE.to_string(),
        SORTED_INDICES_FILE.to_string(),
        sorted_offsets_name(SORTED_CHECKPOINT),
        word_index_name(step),
    ];
    if let Some(name) = generated.iter().find(|name| source == dir.join(name)) {
        bail!("cannot import {wordlist:?}: import would overwrite {name} in {basedir:?}");
    }
    Ok(())
}

fn word_index_name(step: usize) -> String {
    format!("word_index-{step}.bin")
}

fn sorted_offsets_name(checkpoint: usize) -> String {
    format!("{SORTED_OFFSETS_PREFIX}{checkpoint}.bin")
}

/// Turn `dir/list.txt`, a copy of the input, into a complete wordlist
/// directory: normalise and de-duplicate it, build the indices and write
/// `meta.json`.
fn build_import(dir: &Path, step: usize) -> anyhow::Result<WordListMeta> {
    let list_path = dir.join(LIST_FILE);
    let index_name = PathBuf::from(word_index_name(step));
    let build = create_sorted_list(&list_path, dir, SORTED_CHECKPOINT)?;
    let size = create_index(&list_path, &dir.join(&index_name), step)?;
    if size > u32::MAX as usize {
        bail!("wordlist has more than u32::MAX words");
    }
    if size != build.meta.unique_words {
        bail!(
            "internal error: {size} words in the list but {} in the sorted index",
            build.meta.unique_words
        );
    }
    let index_hashes = [
        &index_name,
        &build.meta.words,
        &build.meta.indices,
        &build.meta.offsets,
    ]
    .into_iter()
    .map(|name| Ok((name.clone(), hex::encode(sha256_file(&dir.join(name))?))))
    .collect::<anyhow::Result<_>>()?;
    let meta = WordListMeta {
        size,
        list_len: file_len(&list_path)?,
        list_hash: hex::encode(build.list_hash),
        source_hash: hex::encode(build.source_hash),
        removed_duplicates: build.removed_duplicates,
        word_index_files: HashMap::from([(step, index_name)]),
        sorted: Some(build.meta),
        index_hashes,
    };
    let mut writer = BufWriter::new(File::create(dir.join(META_FILE))?);
    serde_json::to_writer(&mut writer, &meta)?;
    writer.flush()?;
    Ok(meta)
}

/// Move the files of a finished import from `staging` into `basedir`.
///
/// The old `meta.json` goes first and the new one comes last, so at no point
/// does a `meta.json` describe files of another import. The contents reach the
/// disk before the renames do, so a power loss cannot leave a loadable
/// directory with empty files either.
fn install_import(staging: &Path, basedir: &Path, meta: &WordListMeta) -> anyhow::Result<()> {
    let mut names = vec![Path::new(LIST_FILE)];
    names.extend(meta.word_index_files.values().map(PathBuf::as_path));
    if let Some(sorted) = &meta.sorted {
        names.extend([&*sorted.words, &*sorted.indices, &*sorted.offsets]);
    }
    for name in names.iter().copied().chain([Path::new(META_FILE)]) {
        sync_file(&staging.join(name))?;
    }

    remove_if_exists(&basedir.join(META_FILE))?;
    // A filter from an earlier import describes other content. The header check
    // would reject it anyway.
    remove_if_exists(&basedir.join(BLOOM_FILE))?;
    sync_dir(basedir);
    for name in names {
        rename(&staging.join(name), &basedir.join(name))?;
    }
    sync_dir(basedir);
    rename(&staging.join(META_FILE), &basedir.join(META_FILE))?;
    sync_dir(basedir);
    Ok(())
}

fn rename(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::rename(from, to).with_context(|| format!("replacing {}", to.display()))
}

fn remove_if_exists(path: &Path) -> anyhow::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(e).with_context(|| format!("removing {}", path.display()))
        }
        _ => Ok(()),
    }
}

/// Flush a file's contents to the disk.
fn sync_file(path: &Path) -> anyhow::Result<()> {
    // Windows can only flush a handle opened for writing.
    File::options()
        .write(true)
        .open(path)
        .and_then(|f| f.sync_all())
        .with_context(|| format!("syncing {}", path.display()))
}

/// Flush a directory's entries to the disk. Not every platform and file system
/// supports this, so it is best effort.
fn sync_dir(path: &Path) {
    let _ = File::open(path).and_then(|dir| dir.sync_all());
}

/// A builder for temporary files that end up in a wordlist directory.
///
/// `tempfile` makes its files private to the user, and they stay so after the
/// rename. Wordlists are shared like any other file, so leave the permissions
/// to the umask.
fn shared_tempfile_builder<'a, 'b>() -> tempfile::Builder<'a, 'b> {
    #[allow(unused_mut)]
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    builder
}

/// Number of checkpoint offsets for `unique_words` sorted entries.
fn num_blocks(unique_words: usize, checkpoint: usize) -> usize {
    if unique_words == 0 {
        0
    } else {
        unique_words.div_ceil(checkpoint)
    }
}

/// Number of entries `create_index` writes for a wordlist of `size` words with
/// step `n`: the initial offset 0 plus one per full step.
fn expected_index_entries(size: usize, n: usize) -> u64 {
    if size == 0 {
        1
    } else {
        1 + ((size - 1) / n) as u64
    }
}

/// SHA-256 of a file's words in canonical form: each word followed by a single
/// newline, independent of the input's trailing-newline convention.
fn sha256_canonical_file(path: &Path) -> anyhow::Result<[u8; 32]> {
    let mut f = BufReader::new(open_file(path)?);
    let mut hasher = Sha256::new();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if f.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let mut l = buf.len();
        if l > 0 && buf[l - 1] == b'\n' {
            l -= 1;
        }
        hasher.update(&buf[..l]);
        hasher.update(b"\n");
    }
    Ok(hasher.finalize().into())
}

/// SHA-256 of a file's raw bytes.
fn sha256_file(path: &Path) -> anyhow::Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut open_file(path)?, &mut hasher)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(hasher.finalize().into())
}

/// Check that a file name recorded in the metadata names a file directly
/// inside the wordlist directory, so a crafted `meta.json` cannot point
/// reads at arbitrary paths.
fn check_file_name(file: &Path) -> anyhow::Result<()> {
    let mut components = file.components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => bail!("corrupt metadata: {file:?} is not a plain file name"),
    }
}

/// Parse a SHA-256 hex string in either case.
fn parse_hash(hex_hash: &str) -> anyhow::Result<[u8; 32]> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(hex_hash, &mut out)
        .map_err(|_| anyhow!("invalid SHA-256 hex string: {hex_hash:?}"))?;
    Ok(out)
}

/// Derive the wordlist identity from its content hash.
///
/// The first 16 bytes of the SHA-256 become a UUID with version 8 (custom) and
/// the RFC 4122 variant set.
fn uuid_from_hash(hex_hash: &str) -> Uuid {
    uuid_from_bytes(&parse_hash(hex_hash).expect("list hash is validated on load"))
}

/// [`uuid_from_hash`] for a raw SHA-256.
fn uuid_from_bytes(hash: &[u8; 32]) -> Uuid {
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&hash[..16]);
    Uuid::new_v8(bytes)
}

fn truncated_list_message(found: usize, expected: usize) -> String {
    format!("list.txt ended after {found} words, but the metadata records {expected}")
}

/// Read a line into `buf`, without its newline. Returns the number of bytes
/// read, 0 at the end of the file, and whether there was a newline.
fn read_line(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> std::io::Result<(usize, bool)> {
    buf.clear();
    let n = reader.read_until(b'\n', buf)?;
    let terminated = buf.last() == Some(&b'\n');
    if terminated {
        buf.pop();
    }
    Ok((n, terminated))
}

/// Reader for `word_index-<N>.bin`.
struct WordIndexReader {
    step: usize,
    reader: BufReader<File>,
    /// the entry at the reader's position
    next_entry: usize,
}

impl WordIndexReader {
    /// Byte offset of word `entry * step`.
    fn offset(&mut self, entry: usize) -> anyhow::Result<u64> {
        // Relative, to keep the buffer when the entry is nearby.
        self.reader
            .seek_relative(8 * (entry as i64 - self.next_entry as i64))?;
        let mut buf = [0u8; 8];
        self.reader
            .read_exact(&mut buf)
            .context("reading the word index")?;
        self.next_entry = entry + 1;
        Ok(u64::from_be_bytes(buf))
    }
}

/// Streaming iterator over ranges of a wordlist, see
/// [`WordList::stream_candidates`].
pub struct WordListRangeIter {
    reader: BufReader<File>,
    index: Option<WordIndexReader>,
    buf: Vec<u8>,
    /// ranges not started yet, ascending
    ranges: std::vec::IntoIter<Range<usize>>,
    /// end of the current range
    end: usize,
    /// index of the next word in the file
    position: usize,
    /// byte offset of that word
    offset: u64,
    /// number of words recorded in the metadata
    size: usize,
    /// length of `list.txt` recorded in the metadata
    list_len: u64,
    /// the error that ended the iteration early, if any
    error: Option<anyhow::Error>,
}

impl WordListRangeIter {
    /// Whether the iteration so far has been error-free.
    ///
    /// Returns the read error, or a truncation error if `list.txt` ended
    /// before the requested range, that ended the iteration early. Call it
    /// after iterating, for example over [`by_ref`](Iterator::by_ref): a stream
    /// that has not been exhausted is not checked for words it has not reached
    /// yet.
    pub fn finish(self) -> anyhow::Result<()> {
        match self.error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Read the word at `position` into `buf`.
    fn read_word(&mut self) -> anyhow::Result<()> {
        let (n, terminated) =
            read_line(&mut self.reader, &mut self.buf).context("reading list.txt")?;
        self.offset += n as u64;
        // Only the last word may lack a newline, and only if the file always
        // ended there; otherwise this is the first part of a word.
        if n == 0 || (!terminated && self.offset != self.list_len) {
            bail!(truncated_list_message(self.position, self.size));
        }
        self.position += 1;
        Ok(())
    }

    /// Move to the first word of the next non-empty range. Leaves the stream at
    /// its end if there is none.
    fn start_next_range(&mut self) -> anyhow::Result<()> {
        let size = self.size;
        let Some(range) = self.ranges.find(|r| r.start < r.end.min(size)) else {
            return Ok(());
        };
        debug_assert!(range.start >= self.position, "ranges must be ascending");
        if let Some(index) = &mut self.index {
            let entry = range.start / index.step;
            // Reading on is cheaper unless the entry lies ahead.
            if entry * index.step > self.position {
                let offset = index.offset(entry)?;
                if offset < self.offset || offset > self.list_len {
                    bail!("corrupt word index: entry {entry} points to byte {offset}");
                }
                self.reader.seek_relative((offset - self.offset) as i64)?;
                self.offset = offset;
                self.position = entry * index.step;
            }
        }
        while self.position < range.start {
            self.read_word()?;
        }
        self.end = range.end.min(size);
        Ok(())
    }
}

impl Iterator for WordListRangeIter {
    type Item = PasswordCandidate;

    fn next(&mut self) -> Option<Self::Item> {
        if self.error.is_some() {
            return None;
        }
        let read = if self.position < self.end {
            self.read_word()
        } else {
            match self.start_next_range() {
                Ok(()) if self.position >= self.end => return None,
                Ok(()) => self.read_word(),
                Err(e) => Err(e),
            }
        };
        match read {
            Ok(()) => Some(self.buf.clone()),
            Err(e) => {
                self.error = Some(e);
                None
            }
        }
    }
}

/// Create `indexfile` with the `u64` byte offsets of every `n`-th word in
/// `wordlist`. Returns the number of words in the file.
pub fn create_index(wordlist: &Path, indexfile: &Path, n: usize) -> anyhow::Result<usize> {
    if n == 0 {
        bail!("index step must be positive");
    }
    let md = metadata(wordlist)?;
    if !md.is_file() {
        bail!("provided wordlist must be a file");
    }
    let file_size = md.len();
    let mut f = BufReader::new(File::open(wordlist)?);
    let mut buf = Vec::with_capacity(20);
    let mut indices: Vec<u64> = vec![0];
    let mut byte_index: u64 = 0;
    let mut word_index = 0;
    loop {
        buf.clear();
        let n_read = f.read_until(b'\n', &mut buf)? as u64;
        if n_read == 0 {
            break;
        }
        byte_index += n_read;
        word_index += 1;
        if word_index % n == 0 && byte_index < file_size {
            indices.push(byte_index);
        }
    }
    let outbuf: Vec<u8> = indices.iter().flat_map(|x| x.to_be_bytes()).collect();
    std::fs::write(indexfile, &outbuf)?;
    Ok(word_index)
}

/// Byte range of a word in an arena plus its original index.
struct SortEntry {
    offset: usize,
    len: u32,
    orig: u32,
}

/// The words of a list file, normalised, sorted and de-duplicated in memory,
/// with the hashes recorded at import. Built by [`read_deduped`].
struct DedupedWords {
    /// bytes of every word read, concatenated without separators
    arena: Vec<u8>,
    /// unique words in ascending byte order. `orig` is the word's index in the
    /// de-duplicated list, i.e. its rank among first occurrences.
    entries: Vec<SortEntry>,
    /// number of words (lines) read, including duplicates
    total_words: usize,
    /// whether carriage returns were dropped from any line
    stripped_cr: bool,
    /// SHA-256 of the raw input bytes
    source_hash: [u8; 32],
    /// SHA-256 of the unique words in first-occurrence order, each followed by
    /// one newline
    list_hash: [u8; 32],
}

impl DedupedWords {
    fn word(&self, entry: &SortEntry) -> &[u8] {
        &self.arena[entry.offset..entry.offset + entry.len as usize]
    }

    fn removed_duplicates(&self) -> usize {
        self.total_words - self.entries.len()
    }

    /// Whether the words differ from the lines of the file they were read from.
    fn needs_rewrite(&self) -> bool {
        self.stripped_cr || self.removed_duplicates() > 0
    }
}

/// Read `wordlist` into memory, sort it and drop duplicate words, keeping the
/// first occurrence. Writes nothing.
///
/// Carriage returns at the end of a line are not part of the word: they come
/// from Windows line endings, and a word that keeps one matches nothing. All of
/// them are dropped, so that importing an imported list changes nothing.
///
/// Words are read into a single arena buffer with one small entry per word and
/// sorted by `(bytes, original index)`. The SHA-256 of the input bytes and of
/// the de-duplicated list are computed here. This is the analysis phase of
/// import, shared by [`create_sorted_list`] and [`WordList::summary`] so both
/// report the same counts and hashes.
fn read_deduped(wordlist: &Path) -> anyhow::Result<DedupedWords> {
    let mut f = BufReader::new(File::open(wordlist)?);
    let mut arena: Vec<u8> = Vec::new();
    let mut entries: Vec<SortEntry> = Vec::new();
    let mut buf = Vec::new();
    let mut offset: usize = 0;
    let mut source_hasher = Sha256::new();
    let mut canonical_hasher = Sha256::new();
    let mut stripped_cr = false;
    loop {
        buf.clear();
        if f.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        source_hasher.update(&buf);
        let mut l = buf.len();
        if l > 0 && buf[l - 1] == b'\n' {
            l -= 1;
        }
        while l > 0 && buf[l - 1] == b'\r' {
            l -= 1;
            stripped_cr = true;
        }
        canonical_hasher.update(&buf[..l]);
        canonical_hasher.update(b"\n");
        if entries.len() > u32::MAX as usize {
            bail!("wordlist has more than u32::MAX words");
        }
        if l > u32::MAX as usize {
            bail!("word is longer than u32::MAX bytes");
        }
        arena.extend_from_slice(&buf[..l]);
        entries.push(SortEntry {
            offset,
            len: l as u32,
            orig: entries.len() as u32,
        });
        offset += l;
    }
    drop(f);

    fn word_cmp(arena: &[u8], a: &SortEntry, b: &SortEntry) -> std::cmp::Ordering {
        arena[a.offset..a.offset + a.len as usize].cmp(&arena[b.offset..b.offset + b.len as usize])
    }

    entries.sort_by(|a, b| word_cmp(&arena, a, b).then(a.orig.cmp(&b.orig)));
    let total_words = entries.len();
    entries.dedup_by(|a, b| word_cmp(&arena, a, b) == std::cmp::Ordering::Equal);
    let list_hash: [u8; 32] = if entries.len() < total_words {
        // Hash the unique words in first-occurrence order, renumbering the
        // surviving entries to their index in the de-duplicated list, then
        // restore word order.
        entries.sort_by_key(|e| e.orig);
        let mut list_hasher = Sha256::new();
        for (new_index, entry) in entries.iter_mut().enumerate() {
            list_hasher.update(&arena[entry.offset..entry.offset + entry.len as usize]);
            list_hasher.update(b"\n");
            entry.orig = new_index as u32;
        }
        entries.sort_by(|a, b| word_cmp(&arena, a, b));
        list_hasher.finalize().into()
    } else {
        // Without duplicates the canonical input is the de-duplicated list.
        canonical_hasher.finalize().into()
    };
    Ok(DedupedWords {
        arena,
        entries,
        total_words,
        stripped_cr,
        source_hash: source_hasher.finalize().into(),
        list_hash,
    })
}

/// Create the sorted index files in `basedir` and return the build result.
///
/// The words are read and de-duplicated by [`read_deduped`]. If any duplicates
/// or carriage returns were dropped, `wordlist` is overwritten in place with
/// the unique words in first-occurrence order, so it must be import's own copy
/// of the input. The output is `sorted.txt` (words, newline-delimited), `sorted_indices.bin`
/// (`u32` original indices) and `sorted_offsets_<K>.bin` (sparse `u64` offsets
/// every `checkpoint` words).
pub(crate) fn create_sorted_list(
    wordlist: &Path,
    basedir: &Path,
    checkpoint: usize,
) -> anyhow::Result<SortedBuild> {
    if checkpoint == 0 {
        bail!("sorted checkpoint must be positive");
    }
    let words = read_deduped(wordlist)?;
    if words.needs_rewrite() {
        rewrite_deduped_list(wordlist, &words)?;
    }
    let meta = write_sorted_files(&words, basedir, checkpoint)?;
    Ok(SortedBuild {
        meta,
        source_hash: words.source_hash,
        list_hash: words.list_hash,
        removed_duplicates: words.removed_duplicates(),
    })
}

/// Overwrite `wordlist` with the unique words of `words` in first-occurrence
/// order.
fn rewrite_deduped_list(wordlist: &Path, words: &DedupedWords) -> anyhow::Result<()> {
    // `orig` numbers the unique words 0..n in first-occurrence order, so it
    // inverts directly into a permutation without another sort.
    let mut order = vec![0u32; words.entries.len()];
    for (pos, entry) in words.entries.iter().enumerate() {
        order[entry.orig as usize] = pos as u32;
    }
    let mut out = BufWriter::new(File::create(wordlist)?);
    for pos in order {
        out.write_all(words.word(&words.entries[pos as usize]))?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}

/// Write `sorted.txt`, `sorted_indices.bin` and `sorted_offsets_<K>.bin` for
/// `words` into `basedir`.
fn write_sorted_files(
    words: &DedupedWords,
    basedir: &Path,
    checkpoint: usize,
) -> anyhow::Result<SortedIndexMeta> {
    let offsets_name = sorted_offsets_name(checkpoint);
    let mut words_out = BufWriter::new(File::create(basedir.join(SORTED_WORDS_FILE))?);
    let mut indices = BufWriter::new(File::create(basedir.join(SORTED_INDICES_FILE))?);
    let mut offsets = BufWriter::new(File::create(basedir.join(&offsets_name))?);

    let mut off: u64 = 0;
    for (pos, entry) in words.entries.iter().enumerate() {
        if pos % checkpoint == 0 {
            offsets.write_all(&off.to_be_bytes())?;
        }
        let word = words.word(entry);
        words_out.write_all(word)?;
        words_out.write_all(b"\n")?;
        indices.write_all(&entry.orig.to_be_bytes())?;
        off += word.len() as u64 + 1;
    }
    words_out.flush()?;
    indices.flush()?;
    offsets.flush()?;

    let unique_words = words.entries.len();
    let blocks = num_blocks(unique_words, checkpoint);
    Ok(SortedIndexMeta {
        words: PathBuf::from(SORTED_WORDS_FILE),
        indices: PathBuf::from(SORTED_INDICES_FILE),
        offsets: PathBuf::from(offsets_name),
        checkpoint,
        unique_words,
        words_len: off,
        indices_len: 4 * unique_words as u64,
        offsets_len: 8 * blocks as u64,
    })
}

/// Streaming iterator over the sorted word list.
///
/// Yields `(word, original index)` in ascending byte order. Words are unique;
/// for duplicates the first original index is stored. The iteration ends after
/// the first error.
pub struct SortedWordIter {
    words: BufReader<File>,
    indices: BufReader<File>,
    remaining: usize,
}

impl Iterator for SortedWordIter {
    type Item = anyhow::Result<(PasswordCandidate, u32)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let item = self.read_entry();
        match item {
            Ok(_) => self.remaining -= 1,
            // Words and indices may no longer line up, so do not go on.
            Err(_) => self.remaining = 0,
        }
        Some(item)
    }
}

impl SortedWordIter {
    fn read_entry(&mut self) -> anyhow::Result<(PasswordCandidate, u32)> {
        let mut word = Vec::new();
        read_sorted_word(&mut self.words, &mut word)?;
        Ok((word, read_sorted_index(&mut self.indices)?))
    }
}

/// Read a word of `sorted.txt` into `buf`. Every word there ends with a
/// newline, so anything else means that the file was cut short.
fn read_sorted_word(words: &mut impl BufRead, buf: &mut Vec<u8>) -> anyhow::Result<()> {
    let (_, terminated) = read_line(words, buf).context("reading the sorted word list")?;
    if !terminated {
        bail!("the sorted word list ends early");
    }
    Ok(())
}

fn read_sorted_index(indices: &mut impl Read) -> anyhow::Result<u32> {
    let mut buf = [0u8; 4];
    indices
        .read_exact(&mut buf)
        .context("reading the sorted index")?;
    Ok(u32::from_be_bytes(buf))
}

/// Exact word lookup over the sorted index.
///
/// The checkpoint offsets are loaded once at construction. A lookup binary
/// searches the blocks by their first word, then scans at most `checkpoint`
/// words of the matching block.
pub struct SortedIndexReader {
    words: BufReader<File>,
    indices: BufReader<File>,
    offsets: Vec<u64>,
    checkpoint: usize,
    unique_words: usize,
}

impl SortedIndexReader {
    fn open(basedir: &Path, meta: &SortedIndexMeta) -> anyhow::Result<SortedIndexReader> {
        let mut offsets_data = Vec::new();
        open_file(&basedir.join(&meta.offsets))?
            .read_to_end(&mut offsets_data)
            .context("reading the sorted offsets")?;
        let (chunks, rest) = offsets_data.as_chunks::<8>();
        if !rest.is_empty() || chunks.len() != num_blocks(meta.unique_words, meta.checkpoint) {
            bail!(
                "corrupt sorted offsets file: unexpected length {}",
                offsets_data.len()
            );
        }
        let offsets = chunks.iter().map(|c| u64::from_be_bytes(*c)).collect();
        Ok(SortedIndexReader {
            words: BufReader::new(open_file(&basedir.join(&meta.words))?),
            indices: BufReader::new(open_file(&basedir.join(&meta.indices))?),
            offsets,
            checkpoint: meta.checkpoint,
            unique_words: meta.unique_words,
        })
    }

    /// Original index of `word`, or `None` if it is not present.
    pub fn find(&mut self, word: &[u8]) -> anyhow::Result<Option<u32>> {
        if self.offsets.is_empty() {
            return Ok(None);
        }
        // Locate the last block whose first word is <= the target.
        let (mut lo, mut hi) = (0usize, self.offsets.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let first = self.read_word_at(self.offsets[mid])?;
            if first.as_slice() <= word {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let block = lo - 1;
        let start = block * self.checkpoint;
        let end = (start + self.checkpoint).min(self.unique_words);
        self.words.seek(SeekFrom::Start(self.offsets[block]))?;
        self.indices.seek(SeekFrom::Start(4 * start as u64))?;
        let mut buf = Vec::new();
        for _ in start..end {
            read_sorted_word(&mut self.words, &mut buf)?;
            let index = read_sorted_index(&mut self.indices)?;
            match buf.as_slice().cmp(word) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Ok(Some(index)),
                std::cmp::Ordering::Greater => return Ok(None),
            }
        }
        Ok(None)
    }

    fn read_word_at(&mut self, offset: u64) -> anyhow::Result<Vec<u8>> {
        self.words.seek(SeekFrom::Start(offset))?;
        let mut buf = Vec::new();
        read_sorted_word(&mut self.words, &mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod test {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn test_linear_read() {
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let c = wl.load_candidates(0..4).unwrap();
        assert_eq!(
            c,
            vec![
                b"Asdf".to_vec(),
                b"Bla".to_vec(),
                b"Qwerty".to_vec(),
                b"Password1".to_vec()
            ]
        )
    }

    #[test]
    fn test_create_index() {
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        let mut wordlist = tempdir.path().to_path_buf();
        let mut indexfile = wordlist.clone();
        wordlist.push("list.txt");
        indexfile.push("list.txt");
        create_index(&wordlist, &indexfile, 2).unwrap();

        // u64 offsets: word 0 at byte 0, word 2 ("Qwerty") at byte 9
        let file_bytes = std::fs::read(&indexfile).unwrap();
        assert_eq!(
            file_bytes,
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x09"
        );

        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1\nAsdf\nBla\nQwerty\nPassword1\nAsdf\nBla\nQwerty\nPassword1");
        let mut wordlist = tempdir.path().to_path_buf();
        let mut indexfile = wordlist.clone();
        wordlist.push("list.txt");
        indexfile.push("list.txt");
        create_index(&wordlist, &indexfile, 3).unwrap();

        // u64 offsets: word 0 at 0, word 3 at 16, word 6 at 35, word 9 at 57
        let file_bytes = std::fs::read(&indexfile).unwrap();
        assert_eq!(
            file_bytes,
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00\x23\x00\x00\x00\x00\x00\x00\x00\x39"
        );
    }

    fn _setup_wordlist(contents: &[u8]) -> TempDir {
        let tempdir = tempfile::tempdir().unwrap();
        let wordlist = tempdir.path().join("list.txt");
        std::fs::write(&wordlist, contents).unwrap();
        let size = contents
            .split(|&b| b == b'\n')
            .filter(|s| !s.is_empty())
            .count();
        let hash = hex::encode(sha256_canonical_file(&wordlist).unwrap());
        let meta = WordListMeta {
            size,
            list_len: contents.len() as u64,
            list_hash: hash.clone(),
            source_hash: hash,
            removed_duplicates: 0,
            word_index_files: HashMap::new(),
            sorted: None,
            index_hashes: BTreeMap::new(),
        };
        let meta_path = tempdir.path().join("meta.json");
        let w = BufWriter::new(File::create(&meta_path).unwrap());
        serde_json::to_writer(w, &meta).unwrap();
        tempdir
    }

    fn _setup_wordlist_with_index(contents: &[u8], n: usize) -> TempDir {
        let tempdir = _setup_wordlist(contents);
        let wordlist_orig = tempdir.path().join("tmp.txt");
        std::fs::write(&wordlist_orig, contents).unwrap();
        WordList::import(&wordlist_orig, tempdir.path().to_path_buf(), Some(n)).unwrap();
        std::fs::remove_file(wordlist_orig).unwrap();
        tempdir
    }

    fn _import_wordlist(contents: &[u8]) -> (TempDir, WordList) {
        let tempdir = tempfile::tempdir().unwrap();
        let src = tempdir.path().join("tmp.txt");
        std::fs::write(&src, contents).unwrap();
        let wl = WordList::import(&src, tempdir.path().to_path_buf(), None).unwrap();
        std::fs::remove_file(&src).unwrap();
        (tempdir, wl)
    }

    #[test]
    fn test_index_read() {
        let tempdir = _setup_wordlist_with_index(b"Asdf\nBla\nQwerty\nPassword1", 100);
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let c = wl.load_candidates(0..4).unwrap();
        assert_eq!(
            c,
            vec![
                b"Asdf".to_vec(),
                b"Bla".to_vec(),
                b"Qwerty".to_vec(),
                b"Password1".to_vec()
            ]
        )
    }

    #[test]
    fn test_index_read2() {
        let tempdir = _setup_wordlist_with_index(b"Asdf\nBla\nQwerty\nPassword1", 100);
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let c = wl.load_candidates(0..4).unwrap();
        assert_eq!(
            c,
            vec![
                b"Asdf".to_vec(),
                b"Bla".to_vec(),
                b"Qwerty".to_vec(),
                b"Password1".to_vec()
            ]
        )
    }

    #[test]
    fn test_index_read3() {
        let tempdir = _setup_wordlist_with_index(b"Aaa\nBbb\nCcc\nDdd\nEee\nFff\nGgg\nHhh", 2);
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();

        let c1 = wl.load_candidates(0..4).unwrap();
        let c2 = wl.load_candidates(4..8).unwrap();
        assert_eq!(
            c1,
            vec![
                b"Aaa".to_vec(),
                b"Bbb".to_vec(),
                b"Ccc".to_vec(),
                b"Ddd".to_vec()
            ]
        );
        assert_eq!(
            c2,
            vec![
                b"Eee".to_vec(),
                b"Fff".to_vec(),
                b"Ggg".to_vec(),
                b"Hhh".to_vec()
            ]
        );

        let c3 = wl.load_candidates(2..6).unwrap();
        assert_eq!(
            c3,
            vec![
                b"Ccc".to_vec(),
                b"Ddd".to_vec(),
                b"Eee".to_vec(),
                b"Fff".to_vec()
            ]
        );
    }

    #[test]
    fn test_index_wordcount() {
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        let wordlist = tempdir.path().join("list.txt");
        let index = tempdir.path().join("word_index-2.bin");
        let size = create_index(&wordlist, &index, 2).unwrap();
        assert_eq!(size, 4);
    }

    #[test]
    fn test_load_candidates_range_past_eof_linear() {
        let tempdir = _setup_wordlist(b"one\ntwo\nthree");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let c = wl.load_candidates(1..100).unwrap();
        assert_eq!(c, vec![b"two".to_vec(), b"three".to_vec()]);
    }

    #[test]
    fn test_load_candidates_range_past_eof_indexed() {
        let tempdir = _setup_wordlist_with_index(b"one\ntwo\nthree\nfour\nfive", 2);
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let c = wl.load_candidates(3..100).unwrap();
        assert_eq!(c, vec![b"four".to_vec(), b"five".to_vec()]);
    }

    #[test]
    fn test_stream_candidates_linear() {
        let tempdir = _setup_wordlist(b"one\ntwo\nthree\nfour\nfive");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let words: Vec<_> = wl.stream_candidates(0..5).unwrap().collect();
        assert_eq!(
            words,
            vec![
                b"one".to_vec(),
                b"two".to_vec(),
                b"three".to_vec(),
                b"four".to_vec(),
                b"five".to_vec()
            ]
        );
    }

    #[test]
    fn test_stream_candidates_range() {
        let tempdir = _setup_wordlist(b"one\ntwo\nthree\nfour\nfive");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let words: Vec<_> = wl.stream_candidates(2..4).unwrap().collect();
        assert_eq!(words, vec![b"three".to_vec(), b"four".to_vec()]);
    }

    #[test]
    fn test_stream_candidates_indexed() {
        let tempdir = _setup_wordlist_with_index(b"one\ntwo\nthree\nfour\nfive", 2);
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let words: Vec<_> = wl.stream_candidates(1..4).unwrap().collect();
        assert_eq!(
            words,
            vec![b"two".to_vec(), b"three".to_vec(), b"four".to_vec()]
        );
    }

    #[test]
    fn test_stream_candidates_past_eof() {
        let tempdir = _setup_wordlist(b"one\ntwo\nthree");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let words: Vec<_> = wl.stream_candidates(1..100).unwrap().collect();
        assert_eq!(words, vec![b"two".to_vec(), b"three".to_vec()]);
    }

    /// A loaded five-word list whose `list.txt` is then cut down to two words.
    /// The placeholder `bloom.bin` shows whether a filter was saved.
    fn _truncated_wordlist() -> (TempDir, WordList) {
        let tempdir = _setup_wordlist(b"one\ntwo\nthree\nfour\nfive");
        std::fs::write(tempdir.path().join(BLOOM_FILE), b"placeholder").unwrap();
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        std::fs::write(tempdir.path().join("list.txt"), b"one\ntwo\n").unwrap();
        (tempdir, wl)
    }

    #[test]
    fn test_stream_candidates_truncated_list_is_error() {
        let (_dir, wl) = _truncated_wordlist();
        let mut stream = wl.stream_candidates(0..5).unwrap();
        let words: Vec<_> = stream.by_ref().collect();
        assert_eq!(words, vec![b"one".to_vec(), b"two".to_vec()]);
        assert!(stream.finish().is_err());

        // starting past the truncation point fails up front
        assert!(wl.stream_candidates(3..5).is_err());

        // a complete stream finishes cleanly
        let mut stream = wl.stream_candidates(0..2).unwrap();
        assert_eq!(stream.by_ref().count(), 2);
        assert!(stream.finish().is_ok());
    }

    #[test]
    fn test_load_candidates_truncated_list_is_error() {
        let (_dir, wl) = _truncated_wordlist();
        assert!(wl.load_candidates(0..5).is_err());
        assert!(wl.load_candidates(3..4).is_err());
        assert_eq!(wl.load_candidates(0..2).unwrap().len(), 2);
    }

    #[test]
    fn test_bloom_not_built_from_truncated_list() {
        let (dir, wl) = _truncated_wordlist();
        assert!(wl.bloom().is_err());
        // the placeholder is left alone; no incomplete filter replaces it
        assert_eq!(
            std::fs::read(dir.path().join(BLOOM_FILE)).unwrap(),
            b"placeholder"
        );
    }

    #[test]
    fn test_find_with_import() {
        let (_dir, wl) = _import_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        assert_eq!(wl.find(b"Asdf"), Some(0));
        assert_eq!(wl.find(b"Bla"), Some(1));
        assert_eq!(wl.find(b"Qwerty"), Some(2));
        assert_eq!(wl.find(b"Password1"), Some(3));
        assert_eq!(wl.find(b"Missing"), None);
    }

    #[test]
    fn test_find_linear_fallback() {
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        assert_eq!(wl.find(b"Asdf"), Some(0));
        assert_eq!(wl.find(b"Password1"), Some(3));
        assert_eq!(wl.find(b"Missing"), None);
    }

    #[test]
    fn test_import_dedups_duplicates() {
        let (dir, wl) = _import_wordlist(b"Asdf\nBla\nAsdf\nQwerty");
        // First occurrence wins:
        assert_eq!(
            std::fs::read(dir.path().join("list.txt")).unwrap(),
            b"Asdf\nBla\nQwerty\n"
        );
        assert_eq!(wl.len(), 3);
        assert_eq!(wl.find(b"Asdf"), Some(0));
        assert_eq!(wl.find(b"Bla"), Some(1));
        assert_eq!(wl.find(b"Qwerty"), Some(2));
    }

    #[test]
    fn test_import_self_copy() {
        let tempdir = tempfile::tempdir().unwrap();
        let src = tempdir.path().join("tmp.txt");
        std::fs::write(&src, b"one\ntwo\nthree").unwrap();
        let wl = WordList::import(&src, tempdir.path().to_path_buf(), Some(2)).unwrap();
        let list = tempdir.path().join("list.txt");
        assert_eq!(std::fs::read(&list).unwrap(), b"one\ntwo\nthree");
        assert_eq!(wl.len(), 3);
        // Importing the already imported list must not truncate it.
        let wl = WordList::import(&list, tempdir.path().to_path_buf(), Some(2)).unwrap();
        assert_eq!(wl.len(), 3);
        assert_eq!(std::fs::read(&list).unwrap(), b"one\ntwo\nthree");
    }

    #[test]
    fn test_sorted_files_layout() {
        let (_dir, wl) = _import_wordlist(b"Asdf\nBla\nAsdf\nQwerty");
        let sorted = wl.meta.sorted.as_ref().unwrap();
        assert_eq!(sorted.unique_words, 3);
        assert_eq!(sorted.checkpoint, SORTED_CHECKPOINT);
        assert_eq!(
            sorted.offsets,
            PathBuf::from(format!("{SORTED_OFFSETS_PREFIX}{SORTED_CHECKPOINT}.bin"))
        );
        assert_eq!(sorted.indices_len, 4 * 3);
        assert_eq!(sorted.offsets_len, 8);
        // unique words, ascending: Asdf, Bla, Qwerty
        assert_eq!(
            std::fs::read(wl.basedir().join(SORTED_WORDS_FILE)).unwrap(),
            b"Asdf\nBla\nQwerty\n"
        );
        let indices = std::fs::read(wl.basedir().join(SORTED_INDICES_FILE)).unwrap();
        let (chunks, rest) = indices.as_chunks::<4>();
        assert!(rest.is_empty());
        let indices: Vec<u32> = chunks.iter().map(|c| u32::from_be_bytes(*c)).collect();
        assert_eq!(indices, vec![0, 1, 2]);
    }

    #[test]
    fn test_stream_sorted_order_and_indices() {
        let (_dir, wl) = _import_wordlist(b"zeta\nalpha\nbeta\nalpha");
        let pairs: Vec<_> = wl
            .stream_sorted()
            .unwrap()
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(
            pairs,
            vec![
                (b"alpha".to_vec(), 1),
                (b"beta".to_vec(), 2),
                (b"zeta".to_vec(), 0)
            ]
        );
    }

    #[test]
    fn test_sorted_reader_matches_find() {
        let (_dir, wl) = _import_wordlist(b"zeta\nalpha\nbeta\nalpha\nmissing");
        let mut reader = wl.sorted_reader().unwrap().unwrap();
        assert_eq!(reader.find(b"alpha").unwrap(), Some(1));
        assert_eq!(reader.find(b"beta").unwrap(), Some(2));
        assert_eq!(reader.find(b"zeta").unwrap(), Some(0));
        assert_eq!(reader.find(b"missing").unwrap(), Some(3));
        assert_eq!(reader.find(b"nope").unwrap(), None);
        assert_eq!(reader.find(b"").unwrap(), None);
    }

    #[test]
    fn test_sorted_reader_across_blocks() {
        // 300 words imported in reverse order, so sorting and checkpoint block
        // boundaries are exercised.
        let contents: String = (0..300).rev().map(|i| format!("w{i:03}\n")).collect();
        let (_dir, wl) = _import_wordlist(contents.as_bytes());
        assert_eq!(wl.len(), 300);
        let sorted = wl.meta.sorted.as_ref().unwrap();
        assert_eq!(sorted.unique_words, 300);
        assert_eq!(num_blocks(300, SORTED_CHECKPOINT), 3);
        let mut reader = wl.sorted_reader().unwrap().unwrap();
        for i in 0..300 {
            let word = format!("w{i:03}");
            assert_eq!(
                reader.find(word.as_bytes()).unwrap(),
                Some(299 - i as u32),
                "lookup for {word}"
            );
            assert_eq!(wl.find(word.as_bytes()), Some(299 - i as u32));
        }
    }

    #[test]
    fn test_load_rejects_truncated_wordlist() {
        let (dir, _wl) = _import_wordlist(b"one\ntwo\nthree");
        std::fs::write(dir.path().join("list.txt"), b"one\ntwo").unwrap();
        assert!(WordList::load(dir.path().to_path_buf()).is_err());
    }

    #[test]
    fn test_load_rejects_bad_index_length() {
        let (dir, _wl) = _import_wordlist(b"one\ntwo\nthree");
        let index = dir.path().join("word_index-5000.bin");
        let mut data = std::fs::read(&index).unwrap();
        data.push(0);
        std::fs::write(&index, data).unwrap();
        assert!(WordList::load(dir.path().to_path_buf()).is_err());
    }

    #[test]
    fn test_load_rejects_bad_sorted_length() {
        let (dir, _wl) = _import_wordlist(b"one\ntwo\nthree");
        let indices = dir.path().join(SORTED_INDICES_FILE);
        let mut data = std::fs::read(&indices).unwrap();
        data.pop();
        std::fs::write(&indices, data).unwrap();
        assert!(WordList::load(dir.path().to_path_buf()).is_err());
    }

    #[test]
    fn test_load_requires_meta() {
        let tempdir = tempfile::tempdir().unwrap();
        std::fs::write(tempdir.path().join("list.txt"), b"one\ntwo").unwrap();
        assert!(WordList::load(tempdir.path().to_path_buf()).is_err());
    }

    #[test]
    fn test_import_records_hashes_after_dedup() {
        let (dir, wl) = _import_wordlist(b"b\na\nb\na\nc\n");
        assert_eq!(wl.len(), 3);
        assert_eq!(wl.removed_duplicates(), 2);
        assert_ne!(wl.source_hash(), wl.list_hash());
        let list_path = dir.path().join("list.txt");
        assert_eq!(
            wl.list_hash(),
            hex::encode(sha256_canonical_file(&list_path).unwrap())
        );
        let source_hash = hex::encode(Sha256::digest(b"b\na\nb\na\nc\n"));
        assert_eq!(wl.source_hash(), source_hash);
        wl.verify_hash().unwrap();
    }

    #[test]
    fn test_import_without_duplicates_has_equal_hashes() {
        let (_dir, wl) = _import_wordlist(b"one\ntwo\nthree\n");
        assert_eq!(wl.removed_duplicates(), 0);
        assert_eq!(wl.source_hash(), wl.list_hash());
        wl.verify_hash().unwrap();
    }

    #[test]
    fn test_wordlist_id_is_content_derived() {
        let (_dir1, wl1) = _import_wordlist(b"one\ntwo\nthree");
        let (_dir2, wl2) = _import_wordlist(b"one\ntwo\nthree");
        assert_eq!(wl1.wordlist_id(), wl2.wordlist_id());

        let (_dir3, wl3) = _import_wordlist(b"one\ntwo\nfour");
        assert_ne!(wl1.wordlist_id(), wl3.wordlist_id());

        // Identity is derived from the de-duplicated content, so duplicate
        // entries do not change it.
        let (_dir4, wl4) = _import_wordlist(b"one\ntwo\nthree\ntwo");
        assert_eq!(wl1.wordlist_id(), wl4.wordlist_id());
    }

    #[test]
    fn test_verify_hash_detects_same_length_change() {
        let (dir, _wl) = _import_wordlist(b"abcd\n");
        std::fs::write(dir.path().join("list.txt"), b"abce\n").unwrap();
        // Same length, so load accepts it; only the explicit check notices.
        let wl = WordList::load(dir.path().to_path_buf()).unwrap();
        assert!(wl.verify_hash().is_err());
    }

    #[test]
    fn test_bloom_contains_all_words_and_persists() {
        let (dir, wl) = _import_wordlist(b"one\ntwo\nthree");
        let bloom = wl.bloom().unwrap();
        for word in [&b"one"[..], &b"two"[..], &b"three"[..]] {
            assert!(bloom.contains(word));
        }
        let path = dir.path().join(BLOOM_FILE);
        assert!(path.exists());
        // A second call loads the persisted filter.
        let again = wl.bloom().unwrap();
        assert_eq!(again, bloom);
    }

    #[test]
    fn test_corrupt_bloom_is_rebuilt() {
        let (dir, wl) = _import_wordlist(b"one\ntwo");
        let _ = wl.bloom().unwrap();
        std::fs::write(dir.path().join(BLOOM_FILE), b"garbage").unwrap();
        let bloom = wl.bloom().unwrap();
        assert!(bloom.contains(b"one"));
        assert!(bloom.contains(b"two"));
    }

    #[test]
    fn test_reimport_does_not_reuse_stale_bloom() {
        let (dir, wl) = _import_wordlist(b"one\ntwo");
        let old = wl.bloom().unwrap();
        assert!(old.contains(b"one"));

        // different content, same number of words, same directory
        let src = dir.path().join("other.txt");
        std::fs::write(&src, b"three\nfour").unwrap();
        let wl = WordList::import(&src, dir.path().to_path_buf(), None).unwrap();
        let bloom = wl.bloom().unwrap();
        assert!(bloom.contains(b"three"));
        assert!(bloom.contains(b"four"));

        // a filter of other content written later is not picked up either
        let hash = parse_hash(wl.list_hash()).unwrap();
        let mut foreign = hash;
        foreign[0] ^= 0xff;
        std::fs::write(dir.path().join(BLOOM_FILE), old.encode(2, &foreign)).unwrap();
        assert!(wl.bloom().unwrap().contains(b"three"));
    }

    #[test]
    fn test_spawn_bloom_build() {
        let (dir, wl) = _import_wordlist(b"one\ntwo\nthree");
        let path = dir.path().join(BLOOM_FILE);
        let _ = std::fs::remove_file(&path);
        let handle = wl.spawn_bloom_build().expect("spawn thread");
        handle.join().unwrap();
        assert!(path.exists());
        let bloom = wl.bloom().unwrap();
        assert!(bloom.contains(b"two"));
    }

    #[test]
    fn test_bloom_for_handmade_list() {
        let tempdir = _setup_wordlist(b"alpha\nbeta");
        let wl = WordList::load(tempdir.path().to_path_buf()).unwrap();
        let bloom = wl.bloom().unwrap();
        assert!(bloom.contains(b"alpha"));
        assert!(bloom.contains(b"beta"));
        assert!(!bloom.contains(b"missing-word"));
    }

    /// Import a three-word list, apply `patch` to its meta.json (with the
    /// wordlist directory as second argument) and try to load it.
    fn _load_with_patched_meta(
        patch: impl FnOnce(&mut serde_json::Value, &Path),
    ) -> anyhow::Result<WordList> {
        let (dir, _wl) = _import_wordlist(b"one\ntwo\nthree\n");
        let meta_path = dir.path().join("meta.json");
        let mut meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        patch(&mut meta, dir.path());
        std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
        WordList::load(dir.path().to_path_buf())
    }

    #[test]
    fn test_load_rejects_zero_checkpoint() {
        // used to panic with a division by zero
        assert!(_load_with_patched_meta(|m, _| m["sorted"]["checkpoint"] = 0.into()).is_err());
    }

    #[test]
    fn test_load_rejects_zero_index_step() {
        // used to panic with a division by zero
        let r = _load_with_patched_meta(|m, _| {
            m["word_index_files"] = serde_json::json!({"0": "word_index-5000.bin"})
        });
        assert!(r.is_err());
    }

    #[test]
    fn test_load_rejects_size_over_u32() {
        // Without index files to contradict it, a huge size used to load
        // and was then truncated by WordListSpace::new.
        let r = _load_with_patched_meta(|m, _| {
            m["size"] = 5_000_000_000u64.into();
            m["word_index_files"] = serde_json::json!({});
            m["sorted"] = serde_json::Value::Null;
        });
        assert!(r.is_err());
    }

    #[test]
    fn test_load_accepts_unpatched_metadata() {
        // guards the tests above: only the patch makes them fail
        assert!(_load_with_patched_meta(|_, _| {}).is_ok());
    }

    #[test]
    fn test_load_rejects_paths_outside_the_wordlist_directory() {
        // Each path names a file with the right contents, so only the file
        // name rule can reject it.
        let absolute = _load_with_patched_meta(|m, dir| {
            let path = dir.join("word_index-5000.bin");
            m["word_index_files"] = serde_json::json!({"5000": path});
        });
        assert!(absolute.is_err(), "absolute path must be rejected");

        let parent = _load_with_patched_meta(|m, dir| {
            let name = dir.file_name().unwrap().to_str().unwrap();
            m["sorted"]["words"] = format!("../{name}/{SORTED_WORDS_FILE}").into();
        });
        assert!(parent.is_err(), "path through .. must be rejected");

        let nested = _load_with_patched_meta(|m, dir| {
            std::fs::create_dir(dir.join("sub")).unwrap();
            std::fs::copy(
                dir.join(SORTED_INDICES_FILE),
                dir.join("sub").join(SORTED_INDICES_FILE),
            )
            .unwrap();
            m["sorted"]["indices"] = format!("sub/{SORTED_INDICES_FILE}").into();
        });
        assert!(nested.is_err(), "path into a subdirectory must be rejected");
    }

    #[test]
    fn test_load_rejects_invalid_hash_metadata() {
        let (dir, _wl) = _import_wordlist(b"one\ntwo\n");
        let meta_path = dir.path().join("meta.json");
        let mut meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        meta["list_hash"] = serde_json::Value::String("not-a-hash".to_string());
        std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
        assert!(WordList::load(dir.path().to_path_buf()).is_err());
    }

    /// Inputs covering duplicates, trailing newlines and the empty list.
    const IMPORT_CASES: &[&[u8]] = &[
        b"one\ntwo\nthree\n",
        b"one\ntwo\nthree",
        b"b\na\nb\na\nc\n",
        b"b\na\nb\na\nc",
        b"x\nx\nx",
        b"",
    ];

    fn _import_from_reader(contents: &[u8]) -> (TempDir, WordList) {
        let tempdir = tempfile::tempdir().unwrap();
        let wl =
            WordList::import_from_reader(contents, tempdir.path().to_path_buf(), None).unwrap();
        (tempdir, wl)
    }

    fn _dir_listing(dir: &Path) -> Vec<std::ffi::OsString> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn test_import_from_reader_matches_import() {
        for contents in IMPORT_CASES {
            let (_d1, from_file) = _import_wordlist(contents);
            let (dir, from_reader) = _import_from_reader(contents);
            let case = String::from_utf8_lossy(contents);
            assert_eq!(from_reader.list_hash(), from_file.list_hash(), "{case:?}");
            assert_eq!(
                from_reader.source_hash(),
                from_file.source_hash(),
                "{case:?}"
            );
            assert_eq!(
                from_reader.removed_duplicates(),
                from_file.removed_duplicates(),
                "{case:?}"
            );
            assert_eq!(from_reader.len(), from_file.len(), "{case:?}");
            assert_eq!(
                from_reader.wordlist_id(),
                from_file.wordlist_id(),
                "{case:?}"
            );
            assert_eq!(
                from_reader.load_candidates(0..from_reader.len()).unwrap(),
                from_file.load_candidates(0..from_file.len()).unwrap(),
                "{case:?}"
            );
            from_reader.verify_hash().unwrap();
            // no temporary file is left behind
            assert!(
                _dir_listing(dir.path())
                    .iter()
                    .all(|n| !n.to_string_lossy().starts_with(".list-import-")),
                "{case:?}"
            );
        }
    }

    #[test]
    fn test_import_from_reader_known_values() {
        let (_dir, wl) = _import_from_reader(b"b\na\nb\na\nc\n");
        assert_eq!(wl.len(), 3);
        assert_eq!(wl.removed_duplicates(), 2);
        assert_eq!(
            wl.source_hash(),
            hex::encode(Sha256::digest(b"b\na\nb\na\nc\n"))
        );
        assert_eq!(wl.list_hash(), hex::encode(Sha256::digest(b"b\na\nc\n")));
        assert_eq!(wl.find(b"c"), Some(2));
    }

    #[test]
    fn test_import_from_reader_rejects_non_directory() {
        let tempdir = tempfile::tempdir().unwrap();
        let file = tempdir.path().join("not-a-dir");
        std::fs::write(&file, b"x").unwrap();
        assert!(WordList::import_from_reader(&b"one\n"[..], file.clone(), None).is_err());
        assert!(WordList::import(&file, file.clone(), None).is_err());
        let missing = tempdir.path().join("missing");
        assert!(WordList::import_from_reader(&b"one\n"[..], missing.clone(), None).is_err());
        assert!(!missing.exists());
    }

    /// Yields some bytes, then fails.
    struct FailingReader {
        data: &'static [u8],
    }

    impl Read for FailingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.data.is_empty() {
                return Err(std::io::Error::other("stream broke"));
            }
            let n = buf.len().min(self.data.len());
            buf[..n].copy_from_slice(&self.data[..n]);
            self.data = &self.data[n..];
            Ok(n)
        }
    }

    #[test]
    fn test_import_from_reader_error_leaves_nothing_behind() {
        let tempdir = tempfile::tempdir().unwrap();
        let reader = FailingReader {
            data: b"one\ntwo\nthr",
        };
        assert!(WordList::import_from_reader(reader, tempdir.path().to_path_buf(), None).is_err());
        // no list.txt, no meta.json, no temporary file
        assert!(_dir_listing(tempdir.path()).is_empty());
    }

    #[test]
    fn test_import_from_reader_error_keeps_earlier_import() {
        let (dir, before) = _import_wordlist(b"one\ntwo\nthree\n");
        let list_before = std::fs::read(dir.path().join("list.txt")).unwrap();
        let meta_before = std::fs::read(dir.path().join("meta.json")).unwrap();
        let reader = FailingReader { data: b"four\n" };
        assert!(WordList::import_from_reader(reader, dir.path().to_path_buf(), None).is_err());
        assert_eq!(
            std::fs::read(dir.path().join("list.txt")).unwrap(),
            list_before
        );
        assert_eq!(
            std::fs::read(dir.path().join("meta.json")).unwrap(),
            meta_before
        );
        let after = WordList::load(dir.path().to_path_buf()).unwrap();
        assert_eq!(after.list_hash(), before.list_hash());
        assert_eq!(after.len(), 3);
    }

    #[test]
    fn test_summary_matches_import() {
        for contents in IMPORT_CASES {
            let srcdir = tempfile::tempdir().unwrap();
            let src = srcdir.path().join("source.txt");
            std::fs::write(&src, contents).unwrap();
            let listing = _dir_listing(srcdir.path());

            let summary = WordList::summary(&src).unwrap();
            // nothing was written next to the source
            assert_eq!(_dir_listing(srcdir.path()), listing);
            assert_eq!(std::fs::read(&src).unwrap(), *contents);

            let (_dir, wl) = _import_wordlist(contents);
            let case = String::from_utf8_lossy(contents);
            assert_eq!(summary.unique_words, wl.len(), "{case:?}");
            assert_eq!(
                summary.removed_duplicates,
                wl.removed_duplicates(),
                "{case:?}"
            );
            assert_eq!(
                summary.words,
                summary.unique_words + summary.removed_duplicates,
                "{case:?}"
            );
            assert_eq!(summary.list_hash, wl.list_hash(), "{case:?}");
            assert_eq!(summary.source_hash, wl.source_hash(), "{case:?}");
            assert_eq!(summary.wordlist_id, wl.wordlist_id(), "{case:?}");
        }
    }

    #[test]
    fn test_summary_counts() {
        let srcdir = tempfile::tempdir().unwrap();
        let src = srcdir.path().join("source.txt");
        std::fs::write(&src, b"b\na\nb\na\nc").unwrap();
        let summary = WordList::summary(&src).unwrap();
        assert_eq!(summary.words, 5);
        assert_eq!(summary.unique_words, 3);
        assert_eq!(summary.removed_duplicates, 2);
        assert_eq!(summary.list_hash, hex::encode(Sha256::digest(b"b\na\nc\n")));
        assert_eq!(
            summary.source_hash,
            hex::encode(Sha256::digest(b"b\na\nb\na\nc"))
        );
        assert!(WordList::summary(&srcdir.path().join("missing.txt")).is_err());
    }

    /// The entries of a wordlist directory imported with step 2.
    fn _reimport_dir(contents: &[u8]) -> (TempDir, WordList) {
        let dir = tempfile::tempdir().unwrap();
        let wl = WordList::import_from_reader(contents, dir.path().to_path_buf(), Some(2)).unwrap();
        wl.bloom().unwrap();
        (dir, wl)
    }

    fn _words(wl: &WordList) -> Vec<PasswordCandidate> {
        wl.load_candidates(0..wl.len()).unwrap()
    }

    #[test]
    fn test_reimport_from_own_directory_under_any_spelling() {
        let (dir, wl) = _reimport_dir(b"one\ntwo\nthree\n");
        let words = _words(&wl);
        let base = dir.path();
        let name = base.file_name().unwrap();
        std::fs::create_dir(base.join("sub")).unwrap();
        let mut spellings = vec![
            base.join("list.txt"),
            base.join("./list.txt"),
            base.join("sub/../list.txt"),
            base.join("..").join(name).join("list.txt"),
        ];
        let links = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            let link = links.path().join("symlink.txt");
            std::os::unix::fs::symlink(base.join("list.txt"), &link).unwrap();
            spellings.push(link);
        }
        let hard = links.path().join("hard.txt");
        if std::fs::hard_link(base.join("list.txt"), &hard).is_ok() {
            spellings.push(hard);
        }
        for source in spellings {
            let again = WordList::import(&source, base.to_path_buf(), Some(2)).unwrap();
            assert_eq!(_words(&again), words, "{source:?}");
            again.verify_hash().unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_import_does_not_write_through_a_symlinked_list() {
        let outside = tempfile::tempdir().unwrap();
        let original = outside.path().join("rockyou.txt");
        std::fs::write(&original, b"b\na\nb\n").unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(&original, dir.path().join("list.txt")).unwrap();

        let wl = WordList::import(&original, dir.path().to_path_buf(), None).unwrap();
        assert_eq!(_words(&wl), vec![b"b".to_vec(), b"a".to_vec()]);
        assert_eq!(std::fs::read(&original).unwrap(), b"b\na\nb\n");
    }

    #[test]
    fn test_import_refuses_generated_files_as_source() {
        let (dir, wl) = _reimport_dir(b"zebra\napple\nkiwi\n");
        for name in [
            "sorted.txt",
            "sorted_indices.bin",
            "sorted_offsets_128.bin",
            "word_index-2.bin",
            "meta.json",
            "bloom.bin",
        ] {
            let source = dir.path().join(name);
            let before = std::fs::read(&source).unwrap();
            let err = WordList::import(&source, dir.path().to_path_buf(), Some(2)).unwrap_err();
            assert!(err.to_string().contains(name), "{err}");
            assert_eq!(std::fs::read(&source).unwrap(), before, "{name}");
        }
        wl.verify_hash().unwrap();

        // the same file is a normal source for another directory
        let other = tempfile::tempdir().unwrap();
        let sorted = dir.path().join("sorted.txt");
        let wl = WordList::import(&sorted, other.path().to_path_buf(), None).unwrap();
        assert_eq!(wl.len(), 3);
    }

    #[test]
    fn test_import_with_step_zero_keeps_earlier_import() {
        let (dir, before) = _reimport_dir(b"one\ntwo\n");
        let listing = _dir_listing(dir.path());
        let src = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(src.path(), b"six\nten\n").unwrap();
        assert!(WordList::import(src.path(), dir.path().to_path_buf(), Some(0)).is_err());
        assert!(
            WordList::import_from_reader(&b"x\n"[..], dir.path().to_path_buf(), Some(0)).is_err()
        );
        assert_eq!(_dir_listing(dir.path()), listing);
        let after = WordList::load(dir.path().to_path_buf()).unwrap();
        assert_eq!(_words(&after), _words(&before));
        after.verify_hash().unwrap();
    }

    #[test]
    fn test_interrupted_install_does_not_load() {
        // A re-import with the same lengths, stopped after each step: the
        // directory must load as the old list, as the new one or not at all.
        let new = tempfile::tempdir().unwrap();
        std::fs::write(new.path().join("list.txt"), b"500000\n500001\n").unwrap();
        let meta = build_import(new.path(), 2).unwrap();

        // Block one rename at a time with a non-empty directory of that name.
        let sorted = meta.sorted.as_ref().unwrap();
        for blocked in [&*sorted.words, &*sorted.indices, &*sorted.offsets] {
            let (dir, _) = _reimport_dir(b"000000\n000001\n");
            let target = dir.path().join(blocked);
            std::fs::remove_file(&target).unwrap();
            std::fs::create_dir(&target).unwrap();
            std::fs::write(target.join("x"), b"").unwrap();

            let staging = tempfile::tempdir_in(dir.path()).unwrap();
            for entry in std::fs::read_dir(new.path()).unwrap() {
                let entry = entry.unwrap();
                std::fs::copy(entry.path(), staging.path().join(entry.file_name())).unwrap();
            }
            assert!(install_import(staging.path(), dir.path(), &meta).is_err());
            assert!(!dir.path().join("meta.json").exists(), "{blocked:?}");
            assert!(WordList::load(dir.path().to_path_buf()).is_err());
        }
    }

    #[test]
    fn test_reimport_does_not_disturb_open_streams() {
        let old: String = (0..5000).map(|i| format!("old{i}\n")).collect();
        let (dir, wl) = _reimport_dir(old.as_bytes());
        let mut stream = wl.stream_candidates(0..wl.len()).unwrap();
        let mut sorted = wl.stream_sorted().unwrap().unwrap();
        let mut words: Vec<_> = stream.by_ref().take(100).collect();
        let mut pairs: Vec<_> = sorted.by_ref().take(100).map(|r| r.unwrap()).collect();

        let new: String = (0..9000).map(|i| format!("a-new-word{i}\n")).collect();
        WordList::import_from_reader(new.as_bytes(), dir.path().to_path_buf(), Some(2)).unwrap();

        words.extend(stream.by_ref());
        stream.finish().unwrap();
        assert_eq!(words.len(), 5000);
        assert!(words.iter().all(|w| w.starts_with(b"old")));
        pairs.extend(sorted.map(|r| r.unwrap()));
        assert_eq!(pairs.len(), 5000);
        assert!(pairs.iter().all(|(w, _)| w.starts_with(b"old")));
    }

    #[test]
    fn test_import_drops_carriage_returns() {
        let (dir, wl) = _import_wordlist(b"abc\r\nletmein\r\nabc\n\r\nx\ry\r\r\nlast\r");
        let expected: Vec<&[u8]> = vec![b"abc", b"letmein", b"", b"x\ry", b"last"];
        assert_eq!(_words(&wl), expected);
        assert_eq!(wl.find(b"letmein"), Some(1));
        assert_eq!(wl.removed_duplicates(), 1);
        assert_eq!(
            std::fs::read(dir.path().join("list.txt")).unwrap(),
            b"abc\nletmein\n\nx\ry\nlast\n"
        );
        wl.verify_hash().unwrap();

        // the same list with Unix line endings is the same wordlist
        let (_dir, unix) = _import_wordlist(b"abc\nletmein\nabc\n\nx\ry\nlast\n");
        assert_eq!(unix.wordlist_id(), wl.wordlist_id());

        // importing the result changes nothing
        let again =
            WordList::import(&dir.path().join("list.txt"), dir.path().to_path_buf(), None).unwrap();
        assert_eq!(again.wordlist_id(), wl.wordlist_id());
        assert_eq!(again.source_hash(), again.list_hash());
    }

    #[cfg(unix)]
    #[test]
    fn test_imported_files_follow_the_umask() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path| metadata(path).unwrap().permissions().mode() & 0o777;
        let srcdir = tempfile::tempdir().unwrap();
        let plain = srcdir.path().join("plain");
        std::fs::write(&plain, b"").unwrap();

        // Duplicates make import rewrite list.txt; the source is read-only.
        let src = srcdir.path().join("src.txt");
        std::fs::write(&src, b"a\nb\na\n").unwrap();
        std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o444)).unwrap();
        let dir = tempfile::tempdir().unwrap();
        for _ in 0..2 {
            let wl = WordList::import(&src, dir.path().to_path_buf(), Some(2)).unwrap();
            wl.bloom().unwrap();
        }
        for name in _dir_listing(dir.path()) {
            let path = dir.path().join(&name);
            if !name.to_string_lossy().starts_with('.') {
                assert_eq!(mode(&path), mode(&plain), "{name:?}");
            }
        }
    }

    #[test]
    fn test_import_leaves_no_staging_directory() {
        let (dir, _wl) = _reimport_dir(b"b\na\nb\n");
        assert_eq!(
            _dir_listing(dir.path()),
            [
                "bloom.bin",
                "list.txt",
                "meta.json",
                "sorted.txt",
                "sorted_indices.bin",
                "sorted_offsets_128.bin",
                "word_index-2.bin"
            ]
        );
    }

    fn _overwrite(dir: &TempDir, name: &str, data: &[u8]) {
        std::fs::write(dir.path().join(name), data).unwrap();
    }

    #[test]
    fn test_short_sorted_list_is_error() {
        // cut at a line boundary and inside a word
        for cut in [&b"alpha\nbeta\n"[..], b"alpha\nbeta\nde", b""] {
            let (dir, wl) = _import_wordlist(b"delta\nalpha\ngamma\nbeta\n");
            let mut open_reader = wl.sorted_reader().unwrap().unwrap();
            _overwrite(&dir, SORTED_WORDS_FILE, cut);

            let mut sorted = wl.stream_sorted().unwrap().unwrap();
            let items: Vec<_> = sorted.by_ref().collect();
            assert!(items.last().unwrap().is_err());
            assert!(items.iter().rev().skip(1).all(|r| r.is_ok()));
            assert!(sorted.next().is_none(), "the iteration ends after an error");

            for reader in [&mut open_reader, &mut wl.sorted_reader().unwrap().unwrap()] {
                assert!(reader.find(b"delta").is_err());
                assert!(reader.find(b"gamma").is_err());
            }
            // the linear scan still finds it
            assert_eq!(wl.try_find(b"gamma").unwrap(), Some(2));
        }
    }

    #[test]
    fn test_short_sorted_offsets_and_indices_are_errors() {
        let words: String = (0..300).map(|i| format!("w{i:03}\n")).collect();
        let (dir, wl) = _import_wordlist(words.as_bytes());
        let offsets = std::fs::read(dir.path().join("sorted_offsets_128.bin")).unwrap();
        _overwrite(&dir, "sorted_offsets_128.bin", &offsets[..8]);
        assert!(wl.sorted_reader().is_err());

        let (dir, wl) = _import_wordlist(b"one\ntwo\n");
        _overwrite(&dir, SORTED_INDICES_FILE, &[0, 0, 0, 0]);
        let mut sorted = wl.stream_sorted().unwrap().unwrap();
        assert!(sorted.next().unwrap().is_ok());
        assert!(sorted.next().unwrap().is_err());
        assert!(sorted.next().is_none());
    }

    #[test]
    fn test_list_cut_inside_a_word_is_error() {
        for (contents, cut) in [
            (&b"one\ntwo\nthree"[..], &b"one\ntwo\nthr"[..]),
            (b"one\ntwo\nthree\n", b"one\ntwo\nthr"),
            (b"one\ntwo\nthree\n", b"one\ntwo\nthree"),
        ] {
            let (dir, wl) = _import_wordlist(contents);
            assert_eq!(_words(&wl).len(), 3);
            _overwrite(&dir, "list.txt", cut);
            let mut stream = wl.stream_candidates(0..3).unwrap();
            assert_eq!(stream.by_ref().count(), 2);
            assert!(stream.finish().is_err());
            assert!(wl.load_candidates(2..3).is_err());
        }
    }

    #[test]
    fn test_handle_of_a_replaced_list_is_error() {
        let (dir, old) = _import_wordlist(b"a\nb\nc\nd\n");
        let path = dir.path().to_path_buf();
        let all_fail = |wl: &WordList| {
            assert!(wl.load_candidates(0..4).is_err());
            assert!(wl.stream_candidates(0..4).is_err());
            assert!(wl.stream_sorted().is_err());
            assert!(wl.sorted_reader().is_err());
            assert!(wl.try_find(b"a").is_err());
            assert!(wl.try_get(0).is_err());
            assert!(wl.bloom().is_err());
            assert!(wl.verify_hash().is_err());
        };

        let new = WordList::import_from_reader(&b"w\nx\ny\nz\n"[..], path.clone(), None).unwrap();
        all_fail(&old);
        assert_eq!(_words(&new).len(), 4);

        // importing the old content again makes the old handle valid again
        WordList::import_from_reader(&b"a\nb\nc\nd\n"[..], path, None).unwrap();
        assert_eq!(old.try_find(b"d").unwrap(), Some(3));
        all_fail(&new);

        // as during an import
        std::fs::remove_file(dir.path().join("meta.json")).unwrap();
        all_fail(&old);
    }

    #[test]
    fn test_stream_ranges_matches_single_words() {
        let words: Vec<String> = (0..200)
            .map(|i| "x".repeat(i % 7) + &i.to_string())
            .collect();
        for step in [1, 2, 7, 64, 5000] {
            let dir = tempfile::tempdir().unwrap();
            let contents = words.join("\n");
            let wl = WordList::import_from_reader(
                contents.as_bytes(),
                dir.path().to_path_buf(),
                Some(step),
            )
            .unwrap();
            for (gap, len) in [(1, 1), (3, 2), (50, 9), (1, 60)] {
                let mut ranges = Vec::new();
                let mut start = gap;
                while start < words.len() {
                    ranges.push(start..start + len);
                    start += len + gap;
                }
                // an empty range and one past the end contribute nothing
                ranges.insert(0, 0..0);
                ranges.push(500..600);
                let expected: Vec<&[u8]> = ranges
                    .iter()
                    .flat_map(|r| r.clone())
                    .filter_map(|i| words.get(i).map(|w| w.as_bytes()))
                    .collect();
                let mut stream = wl.stream_ranges(ranges).unwrap();
                let got: Vec<_> = stream.by_ref().collect();
                stream.finish().unwrap();
                assert_eq!(got, expected, "step {step}, gap {gap}, len {len}");
            }
        }
    }

    #[test]
    fn test_load_rejects_sorted_index_of_part_of_the_list() {
        let (dir, _wl) = _import_wordlist(b"a\nb\nc\nd\ne\n");
        let (part, _wl) = _import_wordlist(b"a\nb\nc\n");
        let read = |dir: &TempDir| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(dir.path().join("meta.json")).unwrap()).unwrap()
        };
        let mut meta = read(&dir);
        meta["sorted"] = read(&part)["sorted"].clone();
        for name in [
            SORTED_WORDS_FILE,
            SORTED_INDICES_FILE,
            "sorted_offsets_128.bin",
        ] {
            std::fs::copy(part.path().join(name), dir.path().join(name)).unwrap();
        }
        _overwrite(&dir, "meta.json", &serde_json::to_vec(&meta).unwrap());
        let err = WordList::load(dir.path().to_path_buf()).unwrap_err();
        assert!(format!("{err:#}").contains("3 of 5 words"), "{err:#}");
    }

    #[test]
    fn test_load_rejects_more_words_than_bytes() {
        let load = |size: u64| {
            _load_with_patched_meta(|m, _| {
                m["size"] = size.into();
                m["word_index_files"] = serde_json::json!({});
                m["sorted"] = serde_json::Value::Null;
            })
        };
        // the list is 14 bytes long
        assert!(load(14).is_ok());
        assert!(load(15).is_err());
        assert!(load(4_000_000_000).is_err());
    }

    #[test]
    fn test_load_checks_every_recorded_file_name() {
        for field in ["words", "indices", "offsets"] {
            let r = _load_with_patched_meta(|m, dir| {
                let name = m["sorted"][field].as_str().unwrap().to_string();
                m["sorted"][field] = dir.join(name).to_str().unwrap().into();
            });
            let err = format!("{:#}", r.unwrap_err());
            assert!(err.contains("not a plain file name"), "{field}: {err}");
        }
        let r = _load_with_patched_meta(|m, _| {
            m["index_hashes"] = serde_json::json!({"../x": "00".repeat(32)});
        });
        assert!(r.is_err());
    }

    #[test]
    fn test_unreadable_list_is_not_reported_as_absent() {
        let (dir, wl) = _import_wordlist(b"one\ntwo\n");
        assert_eq!(wl.try_find(b"two").unwrap(), Some(1));
        assert_eq!(wl.try_find(b"six").unwrap(), None);
        assert_eq!(wl.try_get(1).unwrap(), Some(b"two".to_vec()));
        assert_eq!(wl.try_get(2).unwrap(), None);
        assert_eq!(wl.get(usize::MAX), None);

        std::fs::remove_file(dir.path().join("list.txt")).unwrap();
        std::fs::remove_file(dir.path().join(SORTED_WORDS_FILE)).unwrap();
        let err = format!("{:#}", wl.try_find(b"two").unwrap_err());
        assert!(err.contains("list.txt"), "names the file: {err}");
        assert!(wl.try_get(1).is_err());
        assert_eq!(wl.find(b"two"), None);
        assert_eq!(wl.get(1), None);
    }

    #[test]
    fn test_verify_hash_covers_index_files() {
        for name in [
            SORTED_WORDS_FILE,
            SORTED_INDICES_FILE,
            "sorted_offsets_128.bin",
            "word_index-5000.bin",
        ] {
            let (dir, _wl) = _import_wordlist(b"one\ntwo\nthree\nfour\n");
            let len = metadata(dir.path().join(name)).unwrap().len();
            _overwrite(&dir, name, &vec![1u8; len as usize]);
            let wl = WordList::load(dir.path().to_path_buf()).unwrap();
            let err = wl.verify_hash().unwrap_err().to_string();
            assert!(err.contains(name), "{err}");
        }
    }

    #[test]
    fn test_verify_hash_accepts_older_and_uppercase_metadata() {
        let (dir, wl) = _import_wordlist(b"one\ntwo\n");
        let path = dir.path().join("meta.json");
        let mut meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        meta.as_object_mut().unwrap().remove("index_hashes");
        let upper = wl.list_hash().to_uppercase();
        assert_ne!(upper, wl.list_hash());
        meta["list_hash"] = upper.into();
        std::fs::write(&path, serde_json::to_vec(&meta).unwrap()).unwrap();
        WordList::load(dir.path().to_path_buf())
            .unwrap()
            .verify_hash()
            .unwrap();
        // handles compare the hash, not its spelling
        assert_eq!(_words(&wl).len(), 2);
    }

    #[test]
    fn test_bloom_is_not_built_from_other_words() {
        let (dir, _wl) = _import_wordlist(b"letmein\nadmin\n");
        _overwrite(&dir, "list.txt", b"letmexx\nadmin\n");
        let wl = WordList::load(dir.path().to_path_buf()).unwrap();
        assert!(wl.bloom().is_err());
        assert!(!dir.path().join(BLOOM_FILE).exists());

        _overwrite(&dir, "list.txt", b"letmein\nadmin\n");
        assert!(wl.bloom().unwrap().contains(b"letmein"));
    }

    #[test]
    fn test_bloom_works_when_it_cannot_be_saved() {
        let (dir, wl) = _import_wordlist(b"one\ntwo\n");
        // A non-empty directory in its place cannot be replaced by a file.
        let blocker = dir.path().join(BLOOM_FILE);
        std::fs::create_dir(&blocker).unwrap();
        std::fs::write(blocker.join("x"), b"").unwrap();
        assert!(wl.bloom().unwrap().contains(b"two"));
        assert!(
            _dir_listing(dir.path())
                .iter()
                .all(|n| !n.to_string_lossy().starts_with(".bloom-"))
        );
    }

    #[test]
    fn test_import_and_load_do_not_build_a_bloom_filter() {
        for _ in 0..50 {
            let (dir, _wl) = _import_wordlist(b"one\ntwo\n");
            WordList::load(dir.path().to_path_buf()).unwrap();
            assert!(!dir.path().join(BLOOM_FILE).exists());
            dir.close().unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_relative_basedir_becomes_absolute() {
        let (dir, _wl) = _import_wordlist(b"one\n");
        let up: PathBuf = std::env::current_dir()
            .unwrap()
            .components()
            .skip(1)
            .map(|_| "..")
            .collect();
        let relative = up.join(dir.path().strip_prefix("/").unwrap());
        assert!(relative.is_relative());
        let wl = WordList::load(relative).unwrap();
        assert!(wl.basedir().is_absolute());
        assert_eq!(wl.get(0), Some(b"one".to_vec()));
    }

    #[test]
    fn test_load_error_names_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let err = format!(
            "{:#}",
            WordList::load(dir.path().to_path_buf()).unwrap_err()
        );
        assert!(err.contains("meta.json"), "{err}");
        let missing = dir.path().join("rockyou.txt");
        let err = WordList::import(&missing, dir.path().to_path_buf(), None).unwrap_err();
        assert!(format!("{err:#}").contains("rockyou.txt"), "{err:#}");
    }
}
