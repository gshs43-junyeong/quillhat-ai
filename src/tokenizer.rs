//! Byte-level BPE tokenizer, trained from scratch on our own chat data.
//!
//! The old word-level tokenizer could not read a word it had never seen. Here every text
//! can be encoded, because unknown words fall back to smaller pieces (down to single bytes).

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

/// Marks the end of a conversation.
pub const END: u16 = 0;
/// Starts a message from the human.
pub const USER: u16 = 1;
/// Starts a message from the AI.
pub const BOT: u16 = 2;
/// Stands for the name of the human. The program fills in the real name, so even a name that the
/// AI has never seen is always spelled correctly. At the very start of a conversation it tells
/// the AI that the name is known.
pub const NAME: u16 = 3;
/// Starts a passage of an uploaded file.
pub const FILE: u16 = 4;
/// Ids `BYTE0..BYTE0 + 256` are the raw bytes.
const BYTE0: u16 = 5;
/// How `NAME` is written inside a text (a character that real text does not use).
pub const NAME_MARK: char = '\u{E000}';
const FIRST_MERGE: usize = BYTE0 as usize + 256;

#[derive(Serialize, Deserialize)]
struct Saved {
    merges: Vec<(u16, u16)>,
}

pub struct Tokenizer {
    merges: Vec<(u16, u16)>,
    /// Pair -> id of the merged token. A lower id was learned earlier, so it has priority.
    ranks: HashMap<(u16, u16), u16>,
    /// Token id -> the bytes it stands for.
    bytes: Vec<Vec<u8>>,
    cache: RefCell<HashMap<String, Vec<u16>>>,
}

/// Splits text into words (with their leading space), numbers and punctuation.
fn chunks(text: &str) -> impl Iterator<Item = &str> {
    #[derive(PartialEq, Clone, Copy)]
    enum Kind {
        Letter,
        Digit,
        Space,
        Other,
    }
    let kind = |c: char| match c {
        c if c.is_alphabetic() || c == '\'' => Kind::Letter,
        c if c.is_numeric() => Kind::Digit,
        c if c.is_whitespace() => Kind::Space,
        _ => Kind::Other,
    };
    let mut rest = text;
    std::iter::from_fn(move || {
        let mut it = rest.char_indices().peekable();
        let (_, first) = it.next()?;
        let mut k = kind(first);
        // One leading space joins the chunk that follows it.
        if first == ' ' {
            if let Some(&(_, c)) = it.peek() {
                k = kind(c);
            }
        }
        let end = it.find(|&(_, c)| kind(c) != k).map_or(rest.len(), |(i, _)| i);
        let (head, tail) = rest.split_at(end);
        rest = tail;
        Some(head)
    })
}

fn merge_in_place(word: &mut Vec<u16>, pair: (u16, u16), id: u16) {
    let (mut read, mut write) = (0, 0);
    while read < word.len() {
        if read + 1 < word.len() && (word[read], word[read + 1]) == pair {
            word[write] = id;
            read += 2;
        } else {
            word[write] = word[read];
            read += 1;
        }
        write += 1;
    }
    word.truncate(write);
}

impl Tokenizer {
    fn from_merges(merges: Vec<(u16, u16)>) -> Result<Self> {
        let mut bytes: Vec<Vec<u8>> = vec![vec![]; BYTE0 as usize];
        bytes.extend((0..=255u8).map(|b| vec![b]));
        let mut ranks = HashMap::new();
        for &(a, b) in &merges {
            let id = bytes.len();
            ensure!((a as usize) < id && (b as usize) < id, "damaged tokenizer file");
            let joined = [bytes[a as usize].as_slice(), &bytes[b as usize]].concat();
            ranks.insert((a, b), id as u16);
            bytes.push(joined);
        }
        Ok(Self { merges, ranks, bytes, cache: RefCell::default() })
    }

    /// Learns the most useful `vocab_size` pieces from `texts`.
    pub fn train(texts: &[&str], vocab_size: usize) -> Result<Self> {
        ensure!((FIRST_MERGE..=u16::MAX as usize).contains(&vocab_size), "bad vocab size {vocab_size}");
        let counts: HashMap<&str, i64> = texts
            .par_iter()
            .fold(HashMap::new, |mut m, t| {
                for c in t.split(NAME_MARK).flat_map(chunks) {
                    *m.entry(c).or_insert(0) += 1;
                }
                m
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        // Sorted so that the same data always gives the same tokenizer.
        let mut counts: Vec<_> = counts.into_iter().collect();
        counts.sort_unstable();
        let mut words: Vec<(Vec<u16>, i64)> = counts
            .into_iter()
            .map(|(w, n)| (w.bytes().map(|b| b as u16 + BYTE0).collect(), n))
            .collect();

        let mut pair_count: HashMap<(u16, u16), i64> = HashMap::new();
        let mut pair_words: HashMap<(u16, u16), HashSet<usize>> = HashMap::new();
        for (i, (w, n)) in words.iter().enumerate() {
            for p in w.windows(2) {
                *pair_count.entry((p[0], p[1])).or_insert(0) += n;
                pair_words.entry((p[0], p[1])).or_default().insert(i);
            }
        }
        let mut heap: BinaryHeap<(i64, (u16, u16))> = pair_count.iter().map(|(&p, &n)| (n, p)).collect();
        let mut merges = vec![];
        while FIRST_MERGE + merges.len() < vocab_size {
            let Some((n, pair)) = heap.pop() else { break };
            let now = pair_count.get(&pair).copied().unwrap_or(0);
            if n != now {
                // Stale entry: the count changed since it was pushed.
                if now > 0 && now < n {
                    heap.push((now, pair));
                }
                continue;
            }
            if n < 2 {
                break;
            }
            let id = (FIRST_MERGE + merges.len()) as u16;
            merges.push(pair);
            let mut touched = HashSet::new();
            for i in pair_words.remove(&pair).unwrap_or_default() {
                let (w, n) = &mut words[i];
                for p in w.windows(2) {
                    *pair_count.entry((p[0], p[1])).or_insert(0) -= *n;
                }
                merge_in_place(w, pair, id);
                for p in w.windows(2) {
                    let p = (p[0], p[1]);
                    *pair_count.entry(p).or_insert(0) += *n;
                    pair_words.entry(p).or_default().insert(i);
                    touched.insert(p);
                }
            }
            pair_count.remove(&pair);
            for p in touched {
                if let Some(&n) = pair_count.get(&p) {
                    heap.push((n, p));
                }
            }
        }
        Self::from_merges(merges)
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u16> {
        let mut w: Vec<u16> = chunk.bytes().map(|b| b as u16 + BYTE0).collect();
        while let Some((id, pair)) = w
            .windows(2)
            .filter_map(|p| self.ranks.get(&(p[0], p[1])).map(|&id| (id, (p[0], p[1]))))
            .min()
        {
            merge_in_place(&mut w, pair, id);
        }
        w
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut cache = self.cache.borrow_mut();
        let mut out = vec![];
        for (i, part) in text.split(NAME_MARK).enumerate() {
            if i > 0 {
                out.push(NAME);
            }
            for c in chunks(part) {
                if let Some(ids) = cache.get(c) {
                    out.extend_from_slice(ids);
                } else {
                    let ids = self.encode_chunk(c);
                    out.extend_from_slice(&ids);
                    cache.insert(c.to_string(), ids);
                }
            }
        }
        out
    }

    pub fn token_bytes(&self, id: u16) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b)
    }

    /// Back to text, with `name` in place of every `NAME`.
    pub fn decode(&self, ids: &[u16], name: &str) -> String {
        let piece = |&i: &u16| if i == NAME { name.as_bytes() } else { self.token_bytes(i) };
        let bytes: Vec<u8> = ids.iter().flat_map(piece).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string(&Saved { merges: self.merges.clone() })?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_merges(serde_json::from_str::<Saved>(&s)?.merges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_keep_every_character() {
        for t in ["Hello, how are you?", "  two  spaces ", "I'm 25!\nOk", "", " ", "안녕 hi"] {
            assert_eq!(chunks(t).collect::<String>(), t);
        }
        assert_eq!(chunks("Hi, I'm 25.").collect::<Vec<_>>(), ["Hi", ",", " I'm", " 25", "."]);
    }

    #[test]
    fn round_trip_and_compression() {
        let text = "the cat sat on the mat. the cat ate the rat. ".repeat(20);
        let t = Tokenizer::train(&[&text], 300).unwrap();
        for s in [text.as_str(), "unseen words: zebra!", "안녕하세요 😀"] {
            assert_eq!(t.decode(&t.encode(s), ""), s);
        }
        let ids = t.encode(&format!("the cat, {NAME_MARK}!"));
        assert_eq!(ids.iter().filter(|i| **i == NAME).count(), 1);
        assert_eq!(t.decode(&ids, "정준"), "the cat, 정준!");
        assert!(t.encode(&text).len() * 2 < text.len());
    }
}
