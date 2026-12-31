# Password Candidate Spaces

A Rust library for reasoning about **candidate spaces**: the sets of strings a
brute-force or dictionary attack enumerates. It is meant to be the shared
vocabulary between a scheduler, a cracker and a storage layer, so that spaces
can be counted, split, serialized, compared and subtracted without any of them
disagreeing about what a space contains.

The library does not compute hashes or run attacks. It provides:

- object-safe candidate spaces with exact lengths, streaming iteration and
  cheap indexed access;
- a typed JSON representation for every space;
- wordlist import with indexing, de-duplication, content identity, binary
  search and a persisted bloom filter;
- set difference of one space against many, streaming the kept candidates and
  reporting the containment/disjointness it discovers on the way.

## Design invariants

These are enforced, not just documented:

- **A space is a set.** Wordlists and inline wordlists are de-duplicated on
  construction/import (first occurrence wins); custom charsets are sets; a
  cartesian union is a union of *pairwise disjoint* products. Iterating a space
  therefore never yields the same candidate twice, and `len()` is exact.
- **Lengths are `Decimal`.** Spaces routinely exceed 64 bits (95^10 candidates
  is already 5.99e19) while indices stay `usize`.
- **Splitting makes progress.** `split_off(size)` returns at least `size`
  candidates unless fewer remain; fractional and zero sizes round up to one.
  Spaces that cannot be cut at arbitrary boundaries may overshoot by one
  indivisible unit.
- **Deserialization validates.** Overlapping union members, out-of-range
  wordlist indices, inconsistent wordlist files and malformed metadata are
  errors, never silently repaired.

## Quick tour

```rust
use pwspaces::{CandidateSpace, CartesianSpace, CharSet};

// Brute force: all 2-character candidates over the printable alphabet.
let space = CartesianSpace::from_charsets(&[CharSet::AllPrintable, CharSet::AllPrintable]);
assert_eq!(space.len(), rust_decimal::Decimal::from(95 * 95));

// Indexed access does not iterate from the start.
let candidates = space.get_range(0..2).unwrap();

// Splitting yields a piece of at least the requested size.
let mut space = CartesianSpace::from_charsets(&[CharSet::Digits, CharSet::Digits]);
let chunk = space.split_off(rust_decimal::Decimal::from(50));
assert!(chunk.len() >= rust_decimal::Decimal::from(50));
```

Wordlists:

```rust
use std::path::{Path, PathBuf};
use pwspaces::wordlist::WordList;
use pwspaces::{CandidateSpace, WordListSpace};

// The directory must exist; import fills it.
std::fs::create_dir_all("./wordlists/rockyou")?;
let wl = WordList::import(
    Path::new("rockyou.txt"),
    PathBuf::from("./wordlists/rockyou"),
    Some(5000), // one index entry per 5000 words
)?;
println!("{} words, id {:?}", wl.len(), wl.wordlist_id());
let space = WordListSpace::new(wl.clone());

// Exact lookup via the sorted index.
let _is_present = space.contains(&b"letmein".to_vec());
```

Subtracting a dictionary from a brute-force space:

```rust
use pwspaces::{difference, CartesianSpace, CharSet, ConcreteSpace, WordListSpace};

let base = ConcreteSpace::Cartesian(CartesianSpace::from_charsets(&[
    CharSet::Lower, CharSet::Lower, CharSet::Lower,
]));
let coverage = ConcreteSpace::Wordlist(WordListSpace::new(wl));

let mut kept = Vec::new();
let stats = difference(&base, &[coverage], &mut |candidate| {
    kept.push(candidate.to_vec());
    Ok(())
})?;
println!("{} kept, skipped coverages: {:?}", stats.kept_count, stats.skipped);
```

## The `CandidateSpace` trait

```rust
pub trait CandidateSpace: Send + Sync {
    fn iter(&self) -> Box<dyn Iterator<Item = PasswordCandidate> + '_>;
    fn get_range(&self, range: Range<usize>) -> Option<Vec<PasswordCandidate>>;
    fn len(&self) -> Decimal;
    fn is_empty(&self) -> bool;
    fn split_off(&mut self, size: Decimal) -> Box<dyn CandidateSpace>;
    fn contains(&self, candidate: &PasswordCandidate) -> bool;
    fn to_concrete(&self) -> ConcreteSpace;
}
```

- The trait is object-safe: spaces of different types can be stored together
  and split results can be returned as `Box<dyn CandidateSpace>`.
- `get_range` clamps to the size of the space; `None` is reserved for failures
  such as unreadable backing files.
- `split_off` removes the returned candidates from `self`.
- `to_concrete` recovers the serializable representation.

`ConcreteSpace` is the tagged enum implementing the trait for all concrete
spaces, so a heterogeneous spec can be deserialized and used directly.

## Spaces

| Space | Description | Representation |
|---|---|---|
| `CharSet` | set of bytes for one password position | built-in alphabet or custom de-duplicated byte set |
| `CartesianSpace` | product of charsets, or a disjoint union of products | opaque `Vec<CartesianSet>`, pairwise disjoint |
| `WordList` | on-disk wordlist plus indices | directory with `list.txt` and metadata |
| `WordListSpace` | selected index ranges of a wordlist | path + inclusive index ranges |
| `InlineWordListSpace` | small embedded wordlist | de-duplicated words in the spec |

### `CharSet`

Built-in variants: `Digits`, `Upper`, `Lower`, `Special`, `AllPrintable`,
`HexLower`, `HexUpper`. Custom sets are created with `CharSet::custom(bytes)`
or `custom_str`; duplicates are dropped keeping the first occurrence.

Equality is set equality (order-insensitive, byte-membership based), so
`CharSet::custom_str("cba") == CharSet::custom_str("abc")` and
`CharSet::Upper == CharSet::custom_str("ABCDEFGHIJKLMNOPQRSTUVWXYZ")`.

`split_off(k)` moves the first `k` bytes into the returned charset and leaves
the rest in place; `union` returns a canonical built-in variant when possible.

In JSON a built-in charset is its name (`"digits"`, `"upper"`, `"lower"`,
`"special"`, `"all_printable"`, `"hex_lower"`, `"hex_upper"`) and a custom one is
an object with its bytes:

```json
{"custom":"abc"}
```

The bytes serialize losslessly: a plain string when they are valid, unambiguous
UTF-8, otherwise `$HEX[..]`, as in `{"custom":"$HEX[80ff]"}`. The same
convention is shared with inline wordlists.

### `CartesianSpace`

A cartesian space is a list of products that are pairwise disjoint, so length
is the exact sum and candidates are unique by construction. Overlapping
products are rejected by `from_sets` and by JSON deserialization.

- `candidate_at_index` uses mixed-radix arithmetic, last charset fastest.
- `contains` checks one byte per dimension.
- `split_off` takes whole products from the front while no single product is
  large enough, then cuts one charset dimension of one product, choosing the cut
  that overshoots the requested size the least; a product without a proper cut
  is handed over whole.
- `simplify` merges members that can be expressed as a single product.
- All products must have the same number of dimensions. Products without
  candidates are dropped first.
- A space holds at most `Decimal::MAX` candidates, about 7.9e28. Larger ones
  are errors in `from_sets`, `try_from_charsets` and JSON; `from_charsets`
  panics.

JSON:

```json
{"type":"cartesian","sets":[["digits","upper"],["lower","lower"]]}
```

An empty space is `{"sets": []}`; a zero-dimension set (`{"sets": [[]]}`) is the
single empty candidate, which is different from empty.

## Wordlists

A wordlist is a directory:

```
rockyou/
  list.txt                    one word per line, de-duplicated
  meta.json                   size, hashes, file names and lengths
  word_index-5000.bin         u64 offsets of every 5000th word
  sorted.txt                  unique words, byte-sorted, one per line
  sorted_indices.bin          u32 original index per sorted word
  sorted_offsets_128.bin      u64 offset every 128 sorted words
  bloom.bin                   lazy membership prefilter
```

Import pipeline:

1. copy the input into a temporary directory inside the wordlist directory;
2. read it once into memory, drop carriage returns at line ends, sort by
   `(word, original index)`, drop duplicate runs keeping the first occurrence,
   and compute both hashes;
3. if that changed anything, rewrite the copy in first-occurrence order;
4. write the sorted files, the per-N word index and `meta.json`;
5. flush everything to disk, remove the old `meta.json`, and rename the files
   into place with the new `meta.json` last.

A failure in steps 1 to 4 leaves an earlier import untouched. An interruption
during step 5 leaves a directory without `meta.json`, which does not load; the
import has to be repeated. Files that are already open keep their old content.
A list may be re-imported from its own `list.txt`, but not from another file
that import generates in the same directory.

Lists with Windows line endings give the same words, and the same
`wordlist_id`, as lists with Unix line endings. A word can therefore not end in
a carriage return.

`WordList::import_from_reader(reader, basedir, index_step)` runs the same
pipeline on a stream, for example the kept candidates of `difference` written
one per line into a file or pipe. A failed stream leaves neither `list.txt` nor
`meta.json` behind. The result is identical to importing a file with the same
bytes.

`WordList::summary(path)` returns what an import would record (`words`
including duplicates, `unique_words`, `removed_duplicates`, both hashes and the
`wordlist_id`) without writing anything. It shares step 2 with import, so it
needs the same memory and time as that sort: it is free of disk writes, not
cheap.

`WordList::len()` is the number of unique words (`size` in `meta.json`).
`WordList::load` validates metadata and file lengths cheaply; a full hash check
is a separate, explicit `verify_hash()`.

### Identity, de-duplication and hashes

`meta.json` records:

- `list_hash`: SHA-256 over the canonical de-duplicated content (each word plus
  one newline), so a trailing-newline difference does not change identity;
- `source_hash`: SHA-256 of the raw input bytes before de-duplication;
- `removed_duplicates`: how many entries were dropped.

`wordlist_id()` is derived from `list_hash` (first 16 bytes as a UUID), so the
same content always has the same identity: there is no separate random UUID to
drift from the content.

### Lookup

- `find(word) -> Option<u32>` uses the sorted index: binary search over
  checkpoint blocks, then at most 128 sequential entries. A linear scan is the
  fallback for lists without sorted files.
- `stream_sorted()` yields `(word, original index)` in byte order.
- `sorted_reader()` is the reusable handle for many lookups (offsets loaded
  once).
- `stream_candidates(range)` streams a range without materialising it.

### Bloom filter

`bloom()` lazily builds and persists `bloom.bin` (FNV-1a, 0.1% false-positive
target, magic/version header carrying the list's content hash, atomic rename).
A filter built for other content is never reused, and import removes any
existing filter. It is a prefilter only: positives
are confirmed by the sorted index. Loading a wordlist starts the build in a
background thread when no filter exists, so first use is usually free.

## `WordListSpace`

```rust
use pwspaces::WordListSpace;

let full = WordListSpace::new(wl.clone());
let subset = WordListSpace::from_ranges(wl, &[(0, 9), (50, 99)])?;
assert_eq!(subset.index_ranges(), vec![(0, 9), (50, 99)]);
```

The selected indices are an `IndexSet`: sorted, coalesced inclusive `u32`
ranges with set operations. Build one incrementally or from ranges in any
order, combine it, and turn it back into a space:

```rust
use pwspaces::{IndexSet, WordListSpace};

let mut kept = IndexSet::new();
kept.insert_range(50, 99)?;
kept.insert_range(0, 9)?;
let extra = IndexSet::from_ranges(&[(95, 120), (8, 12)])?;

assert_eq!(kept.union(&extra).ranges(), vec![(0, 12), (50, 120)]);
assert_eq!(kept.intersection(&extra).ranges(), vec![(8, 9), (95, 99)]);
assert_eq!(kept.difference(&extra).ranges(), vec![(0, 7), (50, 94)]);
assert_eq!(kept.len(), 60);
assert!(kept.contains(75));

// everything in the wordlist that is not kept
assert_eq!(subset.indices(), &kept);
let wl = subset.wordlist().clone();
let removed = kept.complement(wl.len() as u64);
let rest = WordListSpace::from_indices(wl, removed)?;
```

- `from_ranges` and `from_indices` reject indices past the end of the
  wordlist; `from_ranges` merges unsorted and overlapping ranges.
- `IndexSet::len()` is a `u64`; `complement(n)` is taken within `0..n`.
- `IndexSet` serializes as `[[start,end],..]`, the same shape as `indices`.

- The space references the wordlist by path; words stay on disk.
- `get_range` maps positions through the index ranges, so a subset space
  returns its own words, not raw wordlist positions.
- `iter` streams each contiguous range.
- `into_inline()` / `split_off_inline()` materialise words into an
  `InlineWordListSpace`.

JSON omits `indices` when the space covers the whole wordlist:

```json
{"type":"wordlist","wordlist_path":"/data/wordlists/rockyou","indices":[[0,9]]}
```

## `InlineWordListSpace`

Small, self-contained wordlists embedded in a spec; de-duplicated on
construction, `$HEX` encoded when needed. Two inline spaces are equal if they
hold the same words in any order.

```json
{"type":"inline_wordlist","words":["password","admin","$HEX[8090a0]"]}
```

## Set difference

`setops::difference(base, coverages, sink)` streams every kept candidate and
returns statistics:

- `base_count`, `kept_count`;
- `skipped`: coverage indexes that could not be applied (only a wordlist
  coverage without a sorted index); the result is then a superset of the true
  difference, never a subset;
- `facts`: containment/disjointness relations discovered for free.

Strategies:

| base \ coverage | wordlist | inline | cartesian |
|---|---|---|---|
| wordlist | sorted merge | sorted merge in memory | membership predicate |
| cartesian | bloom + exact lookup | hash set | structural analysis + predicate |
| inline | bloom + exact lookup | hash set | predicate |

Missing sorted indices on a base or during a read are errors, not skips; I/O
failures propagate. `skipped.is_empty()` is the exactness signal. There is no
duplicate tracking because no base can contain a candidate twice.

### Intersection

`setops::intersection(a, b)` takes two `WordListSpace`s and returns the words
they share as positions, not words:

```rust
let common = pwspaces::intersection(&a, &b)?;
// common.count: number of shared words
// common.in_a / common.in_b: inclusive, ascending, coalesced (start, end)
// index ranges into a's and b's wordlists
let a_and_b = WordListSpace::from_ranges(a.wordlist().clone(), &common.in_a)?;
```

`from_ranges(a's wordlist, in_a)` and `from_ranges(b's wordlist, in_b)` hold
the same words, so `A = (A \ B) ⊔ (A ∩ B)` can be built without reading the
lists into memory. Only each space's own index ranges are considered, so
subset views work; both sides may use the same wordlist. The work is one
sorted merge over both `sorted.txt` files, and memory is one bit per word of
each wordlist (about 108 MB for 866M lines). Membership is exact; a missing
sorted index on either side is an error.

## Splitting contract

`split_off(size)` returns **at least** `size` candidates when the space has
them. Fractions round up; sizes below one are treated as one. A cartesian product
is cut along one charset dimension, so a chunk is always a multiple of
`total / charset_len`; the least-overshooting dimension is chosen. If no proper
cut exists (for example a 2x2 product asked for 3), the whole product is
returned. A union gives whole products and at most one cut one, so only that
last piece can overshoot. Repeated splitting therefore always makes progress and eventually
empties the space.

## JSON overview

```json
{"type":"cartesian","sets":[["digits","digits"],["lower",{"custom":"abc"}]]}
{"type":"wordlist","wordlist_path":"/data/rockyou","indices":[[0,4999]]}
{"type":"inline_wordlist","words":["password","admin"]}
```

## Hashcat mapping

| hashcat | type | representation here | status |
|---|---|---|---|
| `-a 0` | dictionary | `WordListSpace` | supported |
| `-a 1` | combinator | — | not represented yet |
| `-a 3` | brute force | `CartesianSpace` | supported |
| `-a 6/7` | hybrid | — | not represented yet |
| `-a 0 -r` | rules | `RuledSpace` | deferred until rules are implemented |

Unlike hashcat, wordlist import does not decode `$HEX[..]` lines. A line such as
`$HEX[703a77]`, which hashcat reads as `p:w`, is the 12-character word itself here,
as with hashcat's `--wordlist-autohex-disable`. Decode such lines before
importing a list of cracked passwords. (`$HEX[..]` in the JSON of a space is
decoded.)

## Limits

- Wordlists: at most `u32::MAX` words and `u32::MAX` bytes per word; byte
  offsets are `u64`, so lists larger than 4 GiB work.
- Space lengths are `Decimal`: exact up to about 7.9e28, the largest space.
- Wordlist import and sorted-index construction currently hold the list in
  memory; a bounded-memory external sort is a recorded follow-up.

## Not implemented yet

- Rule application (`RuledSpace`): deferred. Rule expansion can produce
  duplicate candidates, so de-duplication must be reconsidered when it lands.
- Multi-space (concatenation of spaces) and hybrid attack representations.
- External-sort wordlist import for very large lists on small machines.
- Index and bloom files are caches; a bloom filter can be deleted safely and
  is rebuilt, while deleting index files requires re-importing the list.

## Building and testing

```sh
cargo build
cargo test
```

The crate uses `rust_decimal` for lengths, `serde`/`serde_json` for the typed
representation, `sha2`/`hex` for content
hashes and `$HEX` encoding, and `uuid` for content-derived identities.
