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
use anyhow::{anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{File, metadata},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};
use uuid::Uuid;

/// Number of sorted words covered by one checkpoint offset.
const SORTED_CHECKPOINT: usize = 128;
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
}

/// The result of building the sorted index, including de-duplication details.
pub(crate) struct SortedBuild {
    meta: SortedIndexMeta,
    source_hash: [u8; 32],
    list_hash: [u8; 32],
    removed_duplicates: usize,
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
    /// a different length than at import time.
    pub fn load(basedir: PathBuf) -> anyhow::Result<WordList> {
        let meta_path = basedir.join("meta.json");
        let f = BufReader::new(File::open(&meta_path)?);
        let meta: WordListMeta = serde_json::from_reader(f)?;
        let wordlist = WordList { basedir, meta };
        wordlist.validate()?;
        // Hide the bloom build latency behind the load: if no filter exists yet,
        // build it in the background. Errors are ignored (it is only a cache;
        // `bloom()` rebuilds synchronously when needed).
        if !wordlist.basedir.join(BLOOM_FILE).exists() {
            wordlist.spawn_bloom_build();
        }
        Ok(wordlist)
    }

    /// Identity of this wordlist, derived from the SHA-256 of its de-duplicated
    /// content. Re-importing the same content yields the same id.
    pub fn wordlist_id(&self) -> Uuid {
        uuid_from_hash(&self.meta.list_hash)
    }

    /// SHA-256 of the de-duplicated `list.txt`, lowercase hex.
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

    /// Recompute the canonical SHA-256 of `list.txt` and compare it with the
    /// recorded hash. This reads the whole file, so it is not part of
    /// [`WordList::load`].
    pub fn verify_hash(&self) -> anyhow::Result<()> {
        let path = self.basedir.join("list.txt");
        let actual = sha256_canonical_file(&path)?;
        if hex::encode(actual) != self.meta.list_hash {
            bail!("wordlist content does not match the recorded hash");
        }
        Ok(())
    }

    /// Number of words in the wordlist.
    pub fn len(&self) -> usize {
        self.meta.size
    }

    pub fn is_empty(&self) -> bool {
        self.meta.size == 0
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
        let list_len = metadata(&list_path)?.len();
        if list_len != self.meta.list_len {
            bail!(
                "wordlist changed: list.txt is {list_len} bytes, expected {}",
                self.meta.list_len
            );
        }
        for (n, file) in &self.meta.word_index_files {
            let path = self.basedir.join(file);
            let expected = 8 * expected_index_entries(self.meta.size, *n);
            let found = metadata(&path)?.len();
            if found != expected {
                bail!(
                    "corrupt index {file:?}: {found} bytes, expected {expected} for {} words",
                    self.meta.size
                );
            }
        }
        if let Some(sorted) = &self.meta.sorted {
            if sorted.unique_words > self.meta.size {
                bail!(
                    "corrupt sorted index: {} distinct words for {} words",
                    sorted.unique_words,
                    self.meta.size
                );
            }
            let words_len = metadata(self.basedir.join(&sorted.words))?.len();
            if words_len != sorted.words_len {
                bail!(
                    "corrupt sorted word list: {words_len} bytes, expected {}",
                    sorted.words_len
                );
            }
            let indices_len = metadata(self.basedir.join(&sorted.indices))?.len();
            let expected_indices = 4 * sorted.unique_words as u64;
            if indices_len != sorted.indices_len || indices_len != expected_indices {
                bail!(
                    "corrupt sorted index file: {indices_len} bytes, expected {expected_indices}"
                );
            }
            let offsets_len = metadata(self.basedir.join(&sorted.offsets))?.len();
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
    /// metadata and indices.
    pub fn import(
        wordlist: &Path,
        basedir: PathBuf,
        index_step: Option<usize>,
    ) -> anyhow::Result<WordList> {
        if !basedir.is_dir() {
            bail!("basedir {:?} is not a directory", basedir);
        }
        let list_path = basedir.join("list.txt");
        // Skip the copy when the source is already the destination: copying a
        // file onto itself truncates it.
        if wordlist != list_path {
            std::fs::copy(wordlist, &list_path)?;
        }
        Self::import_list(basedir, index_step)
    }

    /// The import pipeline after `basedir/list.txt` is in place: de-duplicate
    /// it, build the indices and write `meta.json`.
    fn import_list(basedir: PathBuf, index_step: Option<usize>) -> anyhow::Result<WordList> {
        let list_path = basedir.join("list.txt");
        let n = index_step.unwrap_or(5000);
        let index_name = PathBuf::from(format!("word_index-{n}.bin"));
        let index_path = basedir.join(&index_name);
        // The sorted pass also de-duplicates: if the list contained duplicate
        // words, it replaces `list.txt` with a de-duplicated version in
        // first-occurrence order.
        let build = create_sorted_list(&list_path, &basedir, SORTED_CHECKPOINT)?;
        let size = create_index(&list_path, &index_path, n)?;
        if size > u32::MAX as usize {
            bail!("wordlist has more than u32::MAX words");
        }
        if size != build.meta.unique_words {
            bail!(
                "internal error: {size} words in the list but {} in the sorted index",
                build.meta.unique_words
            );
        }
        let list_len = metadata(&list_path)?.len();
        let meta = WordListMeta {
            size,
            list_len,
            list_hash: hex::encode(build.list_hash),
            source_hash: hex::encode(build.source_hash),
            removed_duplicates: build.removed_duplicates,
            word_index_files: HashMap::from([(n, index_name)]),
            sorted: Some(build.meta),
        };
        // A filter from an earlier import describes other content. The header
        // check would reject it anyway; removing it lets `load` start a fresh
        // background build instead of deferring it to first use.
        match std::fs::remove_file(basedir.join(BLOOM_FILE)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        // Write to a temporary file and rename it into place, so a crash
        // cannot leave a half-written meta.json behind.
        let meta_path = basedir.join("meta.json");
        let tmp = tempfile::Builder::new()
            .prefix(".meta-")
            .tempfile_in(&basedir)?;
        {
            let mut writer = BufWriter::new(tmp.as_file());
            serde_json::to_writer(&mut writer, &meta)?;
            writer.flush()?;
        }
        tmp.persist(&meta_path).map_err(|e| e.error)?;
        Self::load(basedir)
    }

    /// Load words in the given range. A range extending past the end of the
    /// wordlist yields the words that exist.
    ///
    /// Returns an error if `list.txt` ends before the number of words recorded
    /// in the metadata, rather than silently returning fewer words.
    pub fn load_candidates(&self, r: Range<usize>) -> anyhow::Result<Vec<PasswordCandidate>> {
        let r = r.start..r.end.min(self.meta.size);
        if r.start >= r.end {
            return Ok(Vec::new());
        }
        let wordlist_path = self.basedir.join("list.txt");
        let mut ret = Vec::new();
        let mut f: BufReader<File>;
        let mut word_index: usize;
        let mut buf = Vec::new();

        if let Some((n, file)) = self.meta.word_index_files.iter().next() {
            let word_index_path = self.basedir.join(file);
            let i = r.start / *n;
            let mut rdr = BufReader::new(File::open(&word_index_path)?);
            rdr.seek(SeekFrom::Start(8 * i as u64))?;
            let mut buf8 = [0u8; 8];
            rdr.read_exact(&mut buf8)?;
            let byte_index = u64::from_be_bytes(buf8);
            f = BufReader::new(File::open(&wordlist_path)?);
            f.seek(SeekFrom::Start(byte_index))?;
            word_index = *n * i;
        } else {
            f = BufReader::new(File::open(&wordlist_path)?);
            word_index = 0;
        }

        while word_index < r.start {
            buf.clear();
            if f.read_until(b'\n', &mut buf)? == 0 {
                bail!("{}", truncated_list_message(word_index, self.meta.size));
            }
            word_index += 1;
        }
        while word_index < r.end {
            buf.clear();
            if f.read_until(b'\n', &mut buf)? == 0 {
                bail!("{}", truncated_list_message(word_index, self.meta.size));
            }
            word_index += 1;
            let mut l = buf.len();
            if l > 0 && buf[l - 1] == b'\n' {
                l -= 1;
            }
            ret.push(buf[..l].to_vec());
        }
        Ok(ret)
    }

    /// Stream words in the given range, opening the file once.
    ///
    /// The iterator yields plain words; a read error or a `list.txt` shorter
    /// than recorded ends the iteration early. Call
    /// [`WordListRangeIter::finish`] afterwards to find out whether the stream
    /// was complete.
    pub fn stream_candidates(&self, r: Range<usize>) -> anyhow::Result<WordListRangeIter> {
        let wordlist_path = self.basedir.join("list.txt");
        let mut reader = BufReader::new(File::open(&wordlist_path)?);
        let end = r.end.min(self.meta.size);
        if r.start >= end {
            return Ok(WordListRangeIter {
                reader,
                buf: Vec::new(),
                remaining: 0,
                position: end,
                size: self.meta.size,
                error: None,
            });
        }

        if let Some((n, file)) = self.meta.word_index_files.iter().next() {
            let idx_path = self.basedir.join(file);
            let i = r.start / *n;
            let mut idx_rdr = BufReader::new(File::open(&idx_path)?);
            idx_rdr.seek(SeekFrom::Start(8 * i as u64))?;
            let mut buf8 = [0u8; 8];
            idx_rdr.read_exact(&mut buf8)?;
            reader.seek(SeekFrom::Start(u64::from_be_bytes(buf8)))?;
            let mut word_index = *n * i;
            let mut skip_buf = Vec::new();
            while word_index < r.start {
                skip_buf.clear();
                if reader.read_until(b'\n', &mut skip_buf)? == 0 {
                    bail!("{}", truncated_list_message(word_index, self.meta.size));
                }
                word_index += 1;
            }
        } else {
            let mut skip_buf = Vec::new();
            for word_index in 0..r.start {
                skip_buf.clear();
                if reader.read_until(b'\n', &mut skip_buf)? == 0 {
                    bail!("{}", truncated_list_message(word_index, self.meta.size));
                }
            }
        }

        Ok(WordListRangeIter {
            reader,
            buf: Vec::new(),
            remaining: end - r.start,
            position: r.start,
            size: self.meta.size,
            error: None,
        })
    }

    /// Get a single word by its original index.
    pub fn get(&self, i: usize) -> Option<PasswordCandidate> {
        let mut data = self.load_candidates(i..i + 1).ok()?;
        if data.is_empty() {
            None
        } else {
            Some(data.remove(0))
        }
    }

    /// Find the original index of a word.
    ///
    /// Uses the sorted index when available and falls back to a linear scan if
    /// the wordlist has no sorted files or the sorted lookup fails. For
    /// duplicate words the first occurrence is returned.
    pub fn find(&self, candidate: &[u8]) -> Option<u32> {
        if let Ok(Some(mut reader)) = self.sorted_reader()
            && let Ok(found) = reader.find(candidate)
        {
            return found;
        }
        self.find_linear(candidate)
    }

    fn find_linear(&self, candidate: &[u8]) -> Option<u32> {
        let wordlist_path = self.basedir.join("list.txt");
        let mut reader = BufReader::new(File::open(&wordlist_path).ok()?);
        let mut buf = Vec::new();
        let mut index: u32 = 0;
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf).ok()?;
            if n == 0 {
                break;
            }
            let mut l = buf.len();
            if l > 0 && buf[l - 1] == b'\n' {
                l -= 1;
            }
            if buf[..l] == *candidate {
                return Some(index);
            }
            index = index.checked_add(1)?;
        }
        None
    }

    /// Stream `(word, original index)` pairs from the sorted word list, in
    /// ascending byte order.
    ///
    /// Returns `Ok(None)` when the wordlist has no sorted files.
    pub fn stream_sorted(&self) -> anyhow::Result<Option<SortedWordIter>> {
        let Some(sorted) = &self.meta.sorted else {
            return Ok(None);
        };
        let words = BufReader::new(File::open(self.basedir.join(&sorted.words))?);
        let indices = BufReader::new(File::open(self.basedir.join(&sorted.indices))?);
        Ok(Some(SortedWordIter {
            words,
            indices,
            remaining: sorted.unique_words,
        }))
    }

    /// Start building the bloom filter in a background thread, if one is not
    /// already present. Returns the join handle so callers may wait for it;
    /// `WordList::load` spawns this automatically and ignores the handle.
    ///
    /// Failures are intentionally ignored: the filter is a cache and [`bloom`]
    /// rebuilds it synchronously when required.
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

    /// The wordlist's bloom filter, loaded from `bloom.bin` and built and
    /// persisted first if absent, stale or unreadable.
    ///
    /// Built lazily, at most once: wordlists never used as a coverage never pay
    /// for one. A failed or truncated file is rebuilt; the write goes to a
    /// temporary file first and is renamed into place.
    pub fn bloom(&self) -> anyhow::Result<Bloom> {
        let n = self.len() as u64;
        let list_hash = parse_hash(&self.meta.list_hash)?;
        let path = self.basedir.join(BLOOM_FILE);
        if let Ok(data) = std::fs::read(&path)
            && let Some(bloom) = Bloom::decode(&data, n, &list_hash)
        {
            return Ok(bloom);
        }
        let (num_bits, num_hashes) = Bloom::optimal_params(n);
        let mut bloom = Bloom::empty(num_bits, num_hashes);
        // A filter missing words would give false negatives, so it must
        // never be persisted from an incomplete read.
        let mut words = self.stream_candidates(0..self.len())?;
        for word in words.by_ref() {
            bloom.insert(&word);
        }
        words.finish()?;
        let mut tmp = tempfile::Builder::new()
            .prefix(".bloom-")
            .tempfile_in(&self.basedir)?;
        tmp.write_all(&bloom.encode(n, &list_hash))?;
        tmp.flush()?;
        tmp.persist(&path).map_err(|e| e.error)?;
        Ok(bloom)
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
        Ok(Some(SortedIndexReader::open(&self.basedir, sorted)?))
    }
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
    let mut f = BufReader::new(File::open(path)?);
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

/// Parse a lowercase SHA-256 hex string.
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
    let hash = parse_hash(hex_hash).expect("list hash is validated on load");
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&hash[..16]);
    Uuid::new_v8(bytes)
}

/// Streaming iterator over a range of words in a wordlist file.
///
/// Opens the file once and reads words sequentially, yielding one at a time.
fn truncated_list_message(found: usize, expected: usize) -> String {
    format!("list.txt ended after {found} words, but the metadata records {expected}")
}

/// Streaming iterator over a range of a wordlist, see
/// [`WordList::stream_candidates`].
pub struct WordListRangeIter {
    reader: BufReader<File>,
    buf: Vec<u8>,
    remaining: usize,
    /// index of the next word to be read
    position: usize,
    /// number of words recorded in the metadata
    size: usize,
    /// the error that ended the iteration early, if any
    error: Option<anyhow::Error>,
}

impl WordListRangeIter {
    /// Whether the iteration so far has been error-free.
    ///
    /// Returns the read error, or a truncation error if `list.txt` ended
    /// before the requested range, that ended the iteration early. Call it
    /// after iterating: a stream that has not been exhausted is not checked
    /// for words it has not reached yet.
    pub fn finish(&mut self) -> anyhow::Result<()> {
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Iterator for WordListRangeIter {
    type Item = PasswordCandidate;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.buf.clear();
        let n = match self.reader.read_until(b'\n', &mut self.buf) {
            Ok(n) => n,
            Err(e) => {
                self.remaining = 0;
                self.error = Some(anyhow::Error::from(e).context("reading list.txt"));
                return None;
            }
        };
        if n == 0 {
            self.remaining = 0;
            self.error = Some(anyhow!(truncated_list_message(self.position, self.size)));
            return None;
        }
        self.remaining -= 1;
        self.position += 1;
        let mut l = self.buf.len();
        if l > 0 && self.buf[l - 1] == b'\n' {
            l -= 1;
        }
        Some(self.buf[..l].to_vec())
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

/// The words of a list file, sorted and de-duplicated in memory, with the
/// hashes recorded at import. Built by [`read_deduped`].
struct DedupedWords {
    /// bytes of every word read, concatenated without separators
    arena: Vec<u8>,
    /// unique words in ascending byte order. `orig` is the word's index in the
    /// de-duplicated list, i.e. its rank among first occurrences.
    entries: Vec<SortEntry>,
    /// number of words (lines) read, including duplicates
    total_words: usize,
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
}

/// Read `wordlist` into memory, sort it and drop duplicate words, keeping the
/// first occurrence. Writes nothing.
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
        // Without duplicates the de-duplicated list is the input itself.
        canonical_hasher.finalize().into()
    };
    Ok(DedupedWords {
        arena,
        entries,
        total_words,
        source_hash: source_hasher.finalize().into(),
        list_hash,
    })
}

/// Create the sorted index files in `basedir` and return the build result.
///
/// The words are read and de-duplicated by [`read_deduped`]. If any
/// duplicates were found, `wordlist` is replaced with the unique words in
/// first-occurrence order (via a temporary file renamed into place). The
/// output is `sorted.txt` (words, newline-delimited), `sorted_indices.bin`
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
    if words.removed_duplicates() > 0 {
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

/// Replace `wordlist` with the unique words of `words` in first-occurrence
/// order.
fn rewrite_deduped_list(wordlist: &Path, words: &DedupedWords) -> anyhow::Result<()> {
    // `orig` numbers the unique words 0..n in first-occurrence order, so it
    // inverts directly into a permutation without another sort.
    let mut order = vec![0u32; words.entries.len()];
    for (pos, entry) in words.entries.iter().enumerate() {
        order[entry.orig as usize] = pos as u32;
    }
    let parent = wordlist.parent().unwrap_or_else(|| Path::new("."));
    let tmp = tempfile::Builder::new()
        .prefix(".list-dedup-")
        .tempfile_in(parent)?;
    {
        let mut out = BufWriter::new(tmp.as_file());
        for pos in order {
            out.write_all(words.word(&words.entries[pos as usize]))?;
            out.write_all(b"\n")?;
        }
        out.flush()?;
    }
    tmp.persist(wordlist).map_err(|e| e.error)?;
    Ok(())
}

/// Write `sorted.txt`, `sorted_indices.bin` and `sorted_offsets_<K>.bin` for
/// `words` into `basedir`.
fn write_sorted_files(
    words: &DedupedWords,
    basedir: &Path,
    checkpoint: usize,
) -> anyhow::Result<SortedIndexMeta> {
    let offsets_name = format!("{SORTED_OFFSETS_PREFIX}{checkpoint}.bin");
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
/// for duplicates the first original index is stored.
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
        let mut buf = Vec::new();
        match self.words.read_until(b'\n', &mut buf) {
            Ok(0) => {
                self.remaining = 0;
                return None;
            }
            Ok(_) => {}
            Err(e) => return Some(Err(anyhow::Error::from(e))),
        }
        let mut l = buf.len();
        if l > 0 && buf[l - 1] == b'\n' {
            l -= 1;
        }
        buf.truncate(l);
        let mut idx_buf = [0u8; 4];
        if let Err(e) = self.indices.read_exact(&mut idx_buf) {
            return Some(Err(anyhow::Error::from(e).context("truncated sorted index")));
        }
        self.remaining -= 1;
        Some(Ok((buf, u32::from_be_bytes(idx_buf))))
    }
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
        let offsets_data = std::fs::read(basedir.join(&meta.offsets))?;
        let (chunks, rest) = offsets_data.as_chunks::<8>();
        if !rest.is_empty() {
            bail!("corrupt sorted offsets file: length is not a multiple of 8");
        }
        let offsets = chunks.iter().map(|c| u64::from_be_bytes(*c)).collect();
        Ok(SortedIndexReader {
            words: BufReader::new(File::open(basedir.join(&meta.words))?),
            indices: BufReader::new(File::open(basedir.join(&meta.indices))?),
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
            buf.clear();
            if self.words.read_until(b'\n', &mut buf)? == 0 {
                break;
            }
            let mut l = buf.len();
            if l > 0 && buf[l - 1] == b'\n' {
                l -= 1;
            }
            let mut idx_buf = [0u8; 4];
            self.indices.read_exact(&mut idx_buf)?;
            let index = u32::from_be_bytes(idx_buf);
            match buf[..l].cmp(word) {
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
        self.words.read_until(b'\n', &mut buf)?;
        let mut l = buf.len();
        if l > 0 && buf[l - 1] == b'\n' {
            l -= 1;
        }
        buf.truncate(l);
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
    /// A placeholder `bloom.bin` keeps `load` from starting a background build.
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
}
