use crate::PasswordCandidate;
use anyhow::anyhow;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{File, metadata},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom},
    ops::Range,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};
use uuid::Uuid;

#[derive(Deserialize, Serialize)]
struct WordListMeta {
    wordlist_id: Uuid,
    /// number of elements in the wordlist
    size: usize,
    /// map of `N` to `word_index-<N>.bin`
    word_index_files: HashMap<usize, PathBuf>,
}

/// Represents a wordlist with accompanying metadata.
/// For candidate spaces based on wordlists, see `WordListSpace`.
#[derive(Clone)]
pub struct WordList {
    /// path to the directory containing the wordlist and its indices
    basedir: PathBuf,
}

impl WordList {
    /// load an existing wordlist that was previously imported
    pub fn load(basedir: PathBuf) -> WordList {
        WordList { basedir }
    }

    /// import a new wordlist and create all required indices
    pub fn import(
        wordlist: &Path,
        basedir: PathBuf,
        index_step: Option<usize>,
    ) -> anyhow::Result<WordList> {
        // copy the wordlist
        let mut wordlistfile = basedir.clone();
        wordlistfile.push("list.txt");
        std::fs::copy(wordlist, &wordlistfile)?;
        // create indices
        let mut indexfile = basedir.clone();
        let n = index_step.unwrap_or(5000);
        indexfile.push(format!("word_index-{n}.bin"));
        let size = create_index(&wordlistfile, &indexfile, n)?;
        // store metadata
        let word_index_files = HashMap::from([(n, indexfile)]);
        let wordlist_id = Uuid::new_v4();
        let meta = WordListMeta {
            wordlist_id,
            size,
            word_index_files,
        };
        let mut metafile = basedir.clone();
        metafile.push("meta.json");
        let w = BufWriter::new(File::create(&metafile)?);
        serde_json::to_writer(w, &meta)?;
        Ok(Self::load(basedir))
    }

    /// Load words in the given range from the wordlist
    pub fn load_candidates(&self, r: Range<usize>) -> anyhow::Result<Vec<PasswordCandidate>> {
        // convention 1: metadata about the wordlist is contained in the file `<basedir>/meta.json`
        let mut meta_path = self.basedir.clone();
        meta_path.push("meta.json");
        // convention 2: wordlist is stored in a file `<basedir>/list.txt`
        let mut wordlist_path = self.basedir.clone();
        wordlist_path.push("list.txt");

        let mut ret = Vec::new();
        if meta_path.exists() {
            let f = std::fs::File::open(&meta_path)?;
            let f = BufReader::new(f);
            let meta: WordListMeta = serde_json::from_reader(f)?;

            if meta.word_index_files.len() > 0 {
                // convention 3: `<basedir>/word_index-<N>.bin contains index of the first byte of every N-th word
                let mut word_index_path = self.basedir.clone();
                let (n, word_index_file) = meta
                    .word_index_files
                    .iter()
                    .nth(0)
                    .ok_or(anyhow!("error getting first index file info"))?;
                word_index_path.push(word_index_file);
                // word w_i with i = n*i is in the index. To get i we divide by n with truncation.
                let i = r.start / n;
                // now we read the i-the value of the index, which is at byte position
                // 4*word_index : 4*(word_index+1), since we encode the indices as u32.
                let mut rdr = BufReader::new(std::fs::File::open(&word_index_path)?);
                rdr.seek(SeekFrom::Start(4 * i as u64))?;
                let mut buf = [0u8; 4];
                rdr.read_exact(&mut buf)?;
                let byte_index = u32::from_be_bytes(buf);
                let mut byte_index = byte_index as usize;

                let mut f = BufReader::new(std::fs::File::open(&wordlist_path)?);
                f.seek(SeekFrom::Start(byte_index as u64))?;
                // now, we know we're close to the index we want, but need to count up a bit
                let mut word_index = n * i;
                let mut buf = Vec::new();
                while word_index < r.start {
                    f.read_until(b'\n', &mut buf)?;
                    word_index += 1;
                    buf.clear();
                }
                // from here, we iterate until we have the number of words we want
                while word_index < r.end {
                    byte_index += f.read_until(b'\n', &mut buf)?;
                    word_index += 1;
                    let mut l = buf.len();
                    // don't remove if we're at the end of the file
                    if buf[l - 1] == b'\n' {
                        l -= 1;
                    }
                    ret.push(buf[..l].to_vec());
                    buf.clear();
                }
            }
        } else {
            // log::warn!("no word index found, falling back to linear read");
            let mut f = BufReader::new(std::fs::File::open(&wordlist_path)?);
            let mut word_index = 0;
            let mut buf = Vec::new();
            while word_index < r.start {
                f.read_until(b'\n', &mut buf)?;
                word_index += 1;
                buf.clear();
            }
            while word_index < r.end {
                f.read_until(b'\n', &mut buf)?;
                word_index += 1;
                let mut l = buf.len();
                // don't remove if we're at the end of the file
                if buf[l - 1] == b'\n' {
                    l -= 1;
                }
                ret.push(buf[..l].to_vec());
                buf.clear();
            }
        }
        Ok(ret)
    }

    pub fn get(&self, i: usize) -> Option<PasswordCandidate> {
        let mut data = self.load_candidates(i..i + 1).ok()?;
        if data.len() < 1 {
            None
        } else {
            Some(data.remove(0))
        }
    }
}

/// Create the file `indexfile` with the byte indices of each `n`-th word in `wordlist`.
/// Returns the number of words in the file
pub fn create_index(wordlist: &Path, indexfile: &Path, n: usize) -> anyhow::Result<usize> {
    let md = metadata(wordlist)?;
    let file_size = md.size() as usize;
    if !md.is_file() {
        return Err(anyhow!("provided wordlist must be a file"));
    } else if file_size > 1 << 32 {
        return Err(anyhow!("cannot create index for file larger than 2^32"));
    }
    let mut f = BufReader::new(File::open(wordlist)?);
    let mut buf = Vec::with_capacity(20);
    let mut indices: Vec<u32> = vec![0];
    let mut byte_index = 0;
    let mut word_index = 0;
    loop {
        // step n ahead
        byte_index += f.read_until(b'\n', &mut buf)?;
        if buf.len() == 0 {
            break;
        }
        word_index += 1;
        if word_index % n == 0 && byte_index < file_size {
            indices.push(byte_index as u32);
        }
        buf.clear();
    }
    // now, write the indices to file
    let outbuf: Vec<u8> = indices.iter().map(|x| x.to_be_bytes()).flatten().collect();
    std::fs::write(indexfile, &outbuf)?;
    Ok(word_index)
}

#[cfg(test)]
mod test {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn test_linear_read() {
        // create a file with some known contents
        let tempdir = tempfile::tempdir().unwrap();
        let mut wordlist = tempdir.path().to_path_buf();
        wordlist.push("list.txt");
        std::fs::write(wordlist, b"Asdf\nBla\nQwerty\nPassword1").unwrap();

        // iterate over elements

        let wl = WordList::load(tempdir.path().to_path_buf());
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

        let file_bytes = std::fs::read(&indexfile).unwrap();
        assert_eq!(file_bytes, b"\x00\x00\x00\x00\x00\x00\x00\x09");

        // same thing with more words
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1\nAsdf\nBla\nQwerty\nPassword1\nAsdf\nBla\nQwerty\nPassword1");
        let mut wordlist = tempdir.path().to_path_buf();
        let mut indexfile = wordlist.clone();
        wordlist.push("list.txt");
        indexfile.push("list.txt");
        create_index(&wordlist, &indexfile, 3).unwrap();

        let file_bytes = std::fs::read(&indexfile).unwrap();
        assert_eq!(
            file_bytes,
            b"\x00\x00\x00\x00\x00\x00\x00\x10\x00\x00\x00\x23\x00\x00\x00\x39"
        );
    }

    fn _setup_wordlist(contents: &[u8]) -> TempDir {
        // create a file with some known contents
        let tempdir = tempfile::tempdir().unwrap();
        let mut wordlist = tempdir.path().to_path_buf();
        wordlist.push("list.txt");
        std::fs::write(wordlist, contents).unwrap();
        tempdir
    }

    fn _setup_wordlist_with_index(contents: &[u8], n: usize) -> TempDir {
        let tempdir = _setup_wordlist(contents);
        let mut wordlist_orig = tempdir.path().to_path_buf();
        wordlist_orig.push("tmp.txt");
        std::fs::write(&wordlist_orig, contents).unwrap();
        let _wl = WordList::import(&wordlist_orig, tempdir.path().to_path_buf(), Some(n)).unwrap();
        std::fs::remove_file(wordlist_orig).unwrap();
        tempdir
    }

    #[test]
    fn test_index_read() {
        // iterate over elements
        let tempdir = _setup_wordlist_with_index(b"Asdf\nBla\nQwerty\nPassword1", 100);
        let wl = WordList::load(tempdir.path().to_path_buf());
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
        // iterate over elements
        let tempdir = _setup_wordlist_with_index(b"Asdf\nBla\nQwerty\nPassword1", 100);
        let wl = WordList::load(tempdir.path().to_path_buf());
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
        // iterate over elements
        let tempdir = _setup_wordlist_with_index(
            b"Asdf\nBla\nQwerty\nPassword1\nAsdf\nBla\nQwerty\nPassword1",
            2,
        );
        let wl = WordList::load(tempdir.path().to_path_buf());

        let c1 = wl.load_candidates(0..4).unwrap();
        let c2 = wl.load_candidates(4..8).unwrap();
        let expected = vec![
            b"Asdf".to_vec(),
            b"Bla".to_vec(),
            b"Qwerty".to_vec(),
            b"Password1".to_vec(),
        ];
        assert_eq!(c1, expected);
        assert_eq!(c2, expected);

        let c3 = wl.load_candidates(2..6).unwrap();
        let expected = vec![
            b"Qwerty".to_vec(),
            b"Password1".to_vec(),
            b"Asdf".to_vec(),
            b"Bla".to_vec(),
        ];
        assert_eq!(c3, expected);
    }

    #[test]
    fn test_index_wordcount() {
        // test that create_index returns the correct number of words in the file
        let tempdir = _setup_wordlist(b"Asdf\nBla\nQwerty\nPassword1");
        let mut wordlist = tempdir.path().to_path_buf();
        wordlist.push("list.txt");
        // create an index- here we have so few file that we only have one entry
        let mut index = tempdir.path().to_path_buf();
        let indexfile = format!("word_index-{}.bin", 2);
        index.push(&indexfile);
        let size = create_index(&wordlist, &index, 2).unwrap();
        assert_eq!(size, 4);
    }
}
