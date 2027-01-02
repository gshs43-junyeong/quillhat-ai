//! Turns raw conversation files into token files, and serves random training batches.

use crate::file;
use crate::names::{self, mark, replace_word, words};
use crate::write;
use crate::tokenizer::{BOT, END, FILE, NAME, NAME_MARK, Tokenizer, USER};
use anyhow::{Context, Result, bail, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Field, Row};
use parquet::schema::types::Type;
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The name that the AI uses for itself inside the conversations of others.
const BOT_NAME: &str = "Wizard";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chat {
    /// Alternating messages. Even positions are the human, odd positions are the AI.
    /// `NAME_MARK` stands for the name of the human.
    pub turns: Vec<String>,
    /// Passage of an uploaded file that the conversation is about.
    pub file: Option<String>,
    /// The AI knows the name of the human. Always true when a message contains the name.
    pub named: bool,
}

/// A data source, with how often it is picked at the start and at the end of training.
/// Early on the model mostly learns English from the big set, later it leans towards the
/// assistant-like conversations.
pub struct SourceInfo {
    pub name: &'static str,
    weight_start: f64,
    weight_end: f64,
}

pub const SOURCES: [SourceInfo; 9] = [
    SourceInfo { name: "soda", weight_start: 0.43, weight_end: 0.28 },
    SourceInfo { name: "persona", weight_start: 0.10, weight_end: 0.12 },
    SourceInfo { name: "everyday", weight_start: 0.05, weight_end: 0.10 },
    SourceInfo { name: "mine", weight_start: 0.01, weight_end: 0.03 },
    SourceInfo { name: "file", weight_start: 0.12, weight_end: 0.10 },
    SourceInfo { name: "story", weight_start: 0.10, weight_end: 0.10 },
    SourceInfo { name: "ask", weight_start: 0.02, weight_end: 0.04 },
    SourceInfo { name: "skill", weight_start: 0.10, weight_end: 0.16 },
    SourceInfo { name: "fact", weight_start: 0.07, weight_end: 0.07 },
];

const MINE: usize = 3;
const FILES: usize = 4;
/// Sources from here on are longer texts, which `reinforce` cannot judge. They may be missing.
const TEXTS: usize = 5;

/// Share of training (from the end) that uses the `weight_end` mix.
const FINAL_PHASE: f64 = 0.25;

/// Plain ASCII punctuation and single spaces, so that the model sees one way to write things.
pub fn clean(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{02BC}' | '`' | '\u{00B4}' => s.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' | '\u{00AB}' | '\u{00BB}' => s.push('"'),
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2212}' => s.push('-'),
            '\u{2014}' | '\u{2015}' => s.push_str(" - "),
            '\u{2026}' => s.push_str("..."),
            '\u{00D7}' => s.push('x'),
            '\u{2022}' | '\u{00B7}' => s.push_str(" - "),
            // Invisible: soft hyphen, zero-width space and joiners, byte order mark.
            '\u{00AD}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}' => {}
            c if c.is_whitespace() => s.push(' '),
            c if !c.is_ascii() && plain_letter(c).is_some() => s.push_str(plain_letter(c).unwrap()),
            c => s.push(c),
        }
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A Latin letter with an accent, without it: "é" -> "e", "ß" -> "ss".
fn plain_letter(c: char) -> Option<&'static str> {
    const FROM: &str = "ÀÁÂÃÄÅàáâãäåÇçÈÉÊËèéêëÌÍÎÏìíîïÑñÒÓÔÕÖØòóôõöøÙÚÛÜùúûüÝýÿĀāĂăĄąĆćČčĎďĒēĘęĚěĞğĪīİıŁłŃńŇňŌōŐőŘřŚśŞşŠšŢţŤťŪūŮůŰűŹźŻżŽž";
    const TO: &[&str] = &[
        "A", "A", "A", "A", "A", "A", "a", "a", "a", "a", "a", "a", "C", "c", "E", "E", "E", "E", "e", "e", "e", "e",
        "I", "I", "I", "I", "i", "i", "i", "i", "N", "n", "O", "O", "O", "O", "O", "O", "o", "o", "o", "o", "o", "o",
        "U", "U", "U", "U", "u", "u", "u", "u", "Y", "y", "y", "A", "a", "A", "a", "A", "a", "C", "c", "C", "c", "D", "d",
        "E", "e", "E", "e", "E", "e", "G", "g", "I", "i", "I", "i", "L", "l", "N", "n", "N", "n", "O", "o", "O", "o",
        "R", "r", "S", "s", "S", "s", "S", "s", "T", "t", "T", "t", "U", "u", "U", "u", "U", "u", "Z", "z", "Z", "z", "Z", "z",
    ];
    match c {
        'ß' => Some("ss"),
        'Æ' => Some("AE"),
        'æ' => Some("ae"),
        'Œ' => Some("OE"),
        'œ' => Some("oe"),
        _ => FROM.chars().position(|f| f == c).map(|i| TO[i]),
    }
}

/// Plain English without markup, as the AI should write it.
pub fn is_plain(text: &str) -> bool {
    !text.is_empty()
        && text.chars().all(|c| c.is_ascii() || c == NAME_MARK)
        && !text.contains(['[', ']', '{', '}', '<', '>'])
}

/// Cleans a conversation and checks that a two-person chat can be learned from it.
fn finish(messages: Vec<(bool, String)>) -> Option<Chat> {
    let mut turns: Vec<String> = vec![];
    let mut last = None;
    for (is_first, text) in messages {
        let text = clean(&text);
        if !is_plain(&text) {
            return None;
        }
        if last == Some(is_first) {
            let m = turns.last_mut()?;
            m.push(' ');
            m.push_str(&text);
        } else {
            turns.push(text);
        }
        last = Some(is_first);
    }
    if turns.len() % 2 == 1 {
        turns.pop(); // The AI always has the last word.
    }
    let named = turns.iter().any(|t| t.contains(NAME_MARK));
    (turns.len() >= 2).then_some(Chat { turns, file: None, named })
}

fn read_parquet(path: &Path, columns: &[&str], mut each: impl FnMut(&Row) -> Result<()>) -> Result<()> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let reader = SerializedFileReader::new(file)?;
    let root = reader.metadata().file_metadata().schema();
    let fields: Vec<Arc<Type>> = root
        .get_fields()
        .iter()
        .filter(|f| columns.contains(&f.name()))
        .cloned()
        .collect();
    ensure!(fields.len() == columns.len(), "{} lacks one of {columns:?}", path.display());
    let projection = Type::group_type_builder(root.name()).with_fields(fields).build()?;
    for row in reader.get_row_iter(Some(projection))? {
        each(&row?)?;
    }
    Ok(())
}

fn column<'a>(row: &'a Row, name: &str) -> Option<&'a Field> {
    row.get_column_iter().find(|(n, _)| *n == name).map(|(_, f)| f)
}

fn string_list(field: Option<&Field>) -> Vec<String> {
    let Some(Field::ListInternal(list)) = field else { return vec![] };
    list.elements()
        .iter()
        .filter_map(|f| if let Field::Str(s) = f { Some(s.clone()) } else { None })
        .collect()
}

/// "Hey, Ann! How are you, Ann?" -> "Hey! How are you?"
fn without_address(line: &str, names: &[&str]) -> String {
    let mut s = line.trim().to_string();
    for name in names {
        // At the start: "Ann, look!" -> "Look!"
        if let Some(rest) = s.strip_prefix(name).and_then(|r| r.strip_prefix(", ")) {
            let mut c = rest.chars();
            s = c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect());
        }
        for before in [", ", "Hi ", "Hey ", "Hello ", "Thanks ", "hi ", "hey ", "hello ", "thanks ", "you "] {
            for after in [".", "!", "?", ",", ";"] {
                let kept = if before == ", " { "" } else { before.trim_end() };
                s = s.replace(&format!("{before}{name}{after}"), &format!("{kept}{after}"));
            }
        }
    }
    s
}

/// Puts the name mark for the human and "Wizard" for the AI into a dialogue of two named people.
fn anonymize(lines: Vec<(bool, String)>, human: &[&str], bot: &[&str]) -> Option<Vec<(bool, String)>> {
    if human.iter().any(|n| bot.contains(n)) {
        return None;
    }
    lines
        .into_iter()
        .map(|(is_human, line)| {
            let mut s = line;
            for b in bot {
                for intro in ["name is ", "name's ", "I'm ", "I am "] {
                    if !is_human {
                        s = s.replace(&format!("{intro}{b}"), &format!("{intro}{BOT_NAME}"));
                    }
                }
            }
            if is_human {
                // The human rarely calls the AI by its name, so it is simply left out.
                s = without_address(&s, bot);
            }
            (!words(&s).any(|w| bot.contains(&w))).then(|| (is_human, mark(&s, human)))
        })
        .collect()
}

/// SODA: short everyday dialogues between two named people, each with a short story about it.
/// Returns the dialogues and the stories.
fn load_soda(path: &Path) -> Result<(Vec<Chat>, Vec<String>)> {
    let (mut chats, mut stories) = (vec![], vec![]);
    read_parquet(path, &["dialogue", "speakers", "narrative"], |row| {
        if let Some(Field::Str(s)) = column(row, "narrative") {
            let s = clean(s);
            if is_plain(&s) && (40..500).contains(&s.len()) {
                stories.push(s);
            }
        }
        let lines = string_list(column(row, "dialogue"));
        let who = string_list(column(row, "speakers"));
        if lines.len() != who.len() || lines.is_empty() {
            return Ok(());
        }
        let Some(second) = who.iter().find(|w| **w != who[0]) else { return Ok(()) };
        if who.iter().any(|w| *w != who[0] && w != second) {
            return Ok(()); // More than two people.
        }
        let lines = lines.into_iter().zip(&who).map(|(l, w)| (*w == who[0], l)).collect();
        let lines = anonymize(lines, &names::parts(&who[0]), &names::parts(second));
        chats.extend(lines.and_then(finish));
        Ok(())
    })?;
    Ok((chats, stories))
}

/// Everyday Conversations: very simple user/assistant chats.
fn load_everyday(path: &Path) -> Result<Vec<Chat>> {
    let mut chats = vec![];
    read_parquet(path, &["messages"], |row| {
        let Some(Field::ListInternal(list)) = column(row, "messages") else { return Ok(()) };
        let text = |m: &Row, name: &str| match column(m, name) {
            Some(Field::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let turns = list
            .elements()
            .iter()
            .filter_map(|f| if let Field::Group(m) = f { Some(m) } else { None })
            .map(|m| (text(m, "role") == "user", text(m, "content")))
            .collect();
        chats.extend(finish(turns));
        Ok(())
    })?;
    Ok(chats)
}

/// Short questions and requests with an answer that a small model can learn. Long answers are cut
/// to their first paragraph; code, formulas and lists are left out.
fn load_ask(path: &Path) -> Result<Vec<Chat>> {
    const START: &[&str] = &["what", "why", "how", "when", "who", "where", "is", "are", "do", "does", "can", "could", "explain",
        "describe", "write", "tell", "give", "define", "compare", "which", "should"];
    const NOT: &[&str] = &["python", "javascript", "java", "html", "code", "function", "sql", "algorithm", "json", "excel", "equation",
        "script", "api", "http", "following", "below", "certainly", "let's", "here", "passage", "paragraph"];
    let mut chats = vec![];
    read_parquet(path, &["messages"], |row| {
        let Some(Field::ListInternal(list)) = column(row, "messages") else { return Ok(()) };
        let text = |m: &Row, name: &str| match column(m, name) {
            Some(Field::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let all: Vec<(String, String)> = list
            .elements()
            .iter()
            .filter_map(|f| if let Field::Group(m) = f { Some((text(m, "role"), text(m, "content"))) } else { None })
            .collect();
        let [(role, q), (_, a), ..] = &all[..] else { return Ok(()) };
        let first = a.trim().lines().next().unwrap_or("");
        let (q, a) = (q.trim(), clean(first));
        let low = format!("{q} {a}").to_lowercase();
        let good = role == "user"
            && !q.contains('\n')
            && (8..=150).contains(&q.len())
            && (30..=420).contains(&a.len())
            && a.ends_with(['.', '!', '"'])
            && q.split(' ').next().is_some_and(|w| START.contains(&w.to_lowercase().as_str()))
            && !low.split(|c: char| !c.is_alphanumeric() && c != '\'').any(|w| NOT.contains(&w))
            && !low.contains(['$', '\\', '=', '*', '#', '_', '|']);
        if good {
            chats.extend(finish(vec![(true, q.to_string()), (false, a)]));
        }
        Ok(())
    })?;
    Ok(chats)
}

/// "(name)" -> "[name]": some chats write their placeholders in round brackets.
fn square_placeholders(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once('(') {
        out.push_str(before);
        match after.split_once(')') {
            Some((inner, next)) if inner.len() <= 30 && inner.trim().to_lowercase().ends_with("name") => {
                out.push_str(&format!("[{inner}]"));
                rest = next;
            }
            _ => {
                out.push('(');
                rest = after;
            }
        }
    }
    out + rest
}

/// "I'm [user 1's name]" -> the name mark. Other placeholders stay and rule the chat out later.
fn fill_placeholders(text: &str) -> String {
    let text = square_placeholders(text);
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some((before, (inner, after))) =
        rest.split_once('[').and_then(|(b, r)| Some((b, r.split_once(']')?)))
    {
        out.push_str(before);
        let low = inner.to_lowercase();
        match (low.contains("name"), low.contains("user 1"), low.contains("user 2")) {
            (true, true, false) => out.push(NAME_MARK),
            (true, false, true) => out.push_str(BOT_NAME),
            _ => out.push_str(&format!("[{inner}]")),
        }
        rest = after;
    }
    out + rest
}

/// Synthetic-Persona-Chat: two strangers getting to know each other.
fn load_persona(path: &Path) -> Result<Vec<Chat>> {
    let mut reader = csv::ReaderBuilder::new().flexible(true).from_path(path)?;
    let mut chats = vec![];
    for rec in reader.records() {
        let rec = rec?;
        let Some(text) = rec.get(2) else { continue };
        let turns: Option<Vec<(bool, String)>> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let (who, said) = l.split_once(':')?;
                match who.trim() {
                    "User 1" => Some((true, said.to_string())),
                    "User 2" => Some((false, said.to_string())),
                    _ => None,
                }
            })
            .collect();
        let Some(mut turns) = turns else { continue };
        for (_, t) in &mut turns {
            *t = fill_placeholders(t);
        }
        // "Hi, I'm Sarah." - the human's name becomes the mark, the AI's name becomes "Wizard".
        let intro = |first: bool| {
            turns.iter().take(4).filter(|(f, _)| *f == first).find_map(|(_, t)| names::introduced(t))
        };
        let (human, bot) = (intro(true), intro(false));
        for (_, t) in &mut turns {
            if let Some(n) = &human {
                *t = mark(t, &[n]);
            }
            if let Some(n) = &bot {
                *t = replace_word(t, n, BOT_NAME);
            }
        }
        chats.extend(finish(turns));
    }
    Ok(chats)
}

/// The user's own file: `User:` / `Bot:` lines, a blank line between conversations, `#` comments.
/// `{name}` stands for the name of the human, and a `File:` line for an uploaded file.
fn parse_mine(text: &str) -> Result<Vec<Chat>> {
    let text = text.replace("{name}", &NAME_MARK.to_string());
    let mut chats = vec![];
    let mut file = None;
    let mut turns: Vec<(bool, String)> = vec![];
    for (n, line) in text.lines().map(str::trim).chain([""]).enumerate() {
        if line.starts_with('#') {
            continue;
        }
        if line.is_empty() {
            if !turns.is_empty() {
                let start = turns[0].1.clone();
                ensure!(turns[0].0, "conversation {start:?} must start with \"User:\"");
                let mut chat = finish(std::mem::take(&mut turns)).with_context(|| {
                    format!("conversation {start:?} needs a Bot answer and plain English text")
                })?;
                chat.file = file.take();
                chats.push(chat);
            }
        } else if let Some(t) = line.strip_prefix("User:") {
            turns.push((true, t.to_string()));
        } else if let Some(t) = line.strip_prefix("Bot:") {
            turns.push((false, t.to_string()));
        } else if let Some(t) = line.strip_prefix("File:") {
            file = Some(clean(t));
        } else {
            bail!("line {}: expected \"User: ...\" or \"Bot: ...\", got {line:?}", n + 1);
        }
    }
    Ok(chats)
}

/// What comes before the messages: whether the name is known, and the passage of a file.
pub fn encode_header(tok: &Tokenizer, named: bool, file: Option<&str>) -> Vec<u16> {
    let mut ids = vec![];
    if named {
        ids.push(NAME);
    }
    if let Some(f) = file {
        ids.push(FILE);
        ids.extend(tok.encode(f));
    }
    ids
}

fn encode_chat(tok: &Tokenizer, chat: &Chat) -> Vec<u16> {
    let mut ids = encode_header(tok, chat.named, chat.file.as_deref());
    for (i, m) in chat.turns.iter().enumerate() {
        ids.push(if i % 2 == 0 { USER } else { BOT });
        ids.extend(tok.encode(m));
    }
    ids.push(END);
    ids
}

/// Token ids of many conversations, back to back. Each one ends with `END`.
pub struct TokenFile {
    tokens: Vec<u16>,
    /// Start of each conversation, plus the total length at the end.
    starts: Vec<usize>,
}

impl TokenFile {
    fn new(tokens: Vec<u16>) -> Self {
        let mut starts = vec![0];
        starts.extend(tokens.iter().enumerate().filter(|(_, t)| **t == END).map(|(i, _)| i + 1));
        Self { tokens, starts }
    }

    fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path)
            .with_context(|| format!("cannot read {} - run `chat-ai prepare` first", path.display()))?;
        Ok(Self::new(raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()))
    }

    fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, self.tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }

    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    fn chat(&self, i: usize) -> &[u16] {
        &self.tokens[self.starts[i]..self.starts[i + 1]]
    }
}

/// A conversation up to the point where the AI has to answer, and the answer in the data.
pub struct Question {
    pub prompt: Vec<u16>,
    pub answer: Vec<u16>,
}

pub struct Batches {
    sources: Vec<TokenFile>,
}

impl Batches {
    pub fn load(dir: &Path, split: &str) -> Result<Self> {
        let sources = SOURCES
            .iter()
            .map(|s| TokenFile::load(&dir.join(format!("{}.{split}.bin", s.name))))
            .collect::<Result<Vec<_>>>()?;
        ensure!(sources.iter().any(|s| s.len() > 0), "no {split} conversations in {}", dir.display());
        Ok(Self { sources })
    }

    pub fn total_tokens(&self) -> usize {
        self.sources.iter().map(|s| s.tokens.len()).sum()
    }

    /// A random source. `progress` runs from 0 to 1 over the training and picks the mix.
    fn pick(&self, rng: &mut StdRng, progress: f64) -> &TokenFile {
        self.pick_from(&self.sources, rng, progress)
    }

    fn pick_from<'a>(&self, sources: &'a [TokenFile], rng: &mut StdRng, progress: f64) -> &'a TokenFile {
        let usable: Vec<(f64, &TokenFile)> = SOURCES
            .iter()
            .zip(sources)
            .filter(|(_, s)| s.len() > 0)
            .map(|(info, s)| (if progress >= 1.0 - FINAL_PHASE { info.weight_end } else { info.weight_start }, s))
            .collect();
        usable.choose_weighted(rng, |(w, _)| *w).expect("load refuses empty data").1
    }

    /// A random place where the AI has to answer, at most `longest` tokens into a conversation.
    pub fn question(&self, rng: &mut StdRng, longest: usize) -> Question {
        loop {
            let src = self.pick_from(&self.sources[..self.sources.len().min(TEXTS)], rng, 1.0);
            let chat = src.chat(rng.random_range(0..src.len()));
            let places: Vec<usize> = (0..chat.len().min(longest)).filter(|&i| chat[i] == BOT).collect();
            let Some(&i) = places.choose(rng) else { continue };
            let answer: Vec<u16> =
                chat[i + 1..].iter().copied().take_while(|&t| t != USER && t != END).collect();
            if !answer.is_empty() {
                return Question { prompt: chat[..=i].to_vec(), answer };
            }
        }
    }

    /// `batch` rows of `ctx + 1` tokens, each filled with random whole conversations.
    pub fn sample(&self, rng: &mut StdRng, batch: usize, ctx: usize, progress: f64) -> Vec<u32> {
        let mut out = Vec::with_capacity(batch * (ctx + 1));
        for _ in 0..batch {
            let mut room = ctx + 1;
            while room > 0 {
                let src = self.pick(rng, progress);
                let mut chat = src.chat(rng.random_range(0..src.len()));
                // A conversation longer than the window starts at a random user message,
                // so that its later parts are seen as well.
                if room == ctx + 1 && chat.len() > room {
                    let turns: Vec<usize> =
                        (0..chat.len()).filter(|&i| chat[i] == USER && i + room / 2 < chat.len()).collect();
                    if chat[0] == NAME {
                        out.push(NAME as u32);
                        room -= 1;
                    }
                    let first = chat.iter().position(|&t| t == USER).unwrap_or(0);
                    chat = &chat[*turns.choose(rng).unwrap_or(&first)..];
                }
                let n = chat.len().min(room);
                out.extend(chat[..n].iter().map(|&t| t as u32));
                room -= n;
            }
        }
        out
    }
}

/// Adds a copy of about half of the chats in which the AI greets the human by name.
fn greet_by_name(chats: &mut Vec<Chat>, rng: &mut StdRng) {
    let mut more = vec![];
    for c in chats.iter().filter(|_| rng.random_bool(0.5)) {
        for hello in ["Hello", "Hi", "Hey"] {
            if let Some(rest) = c.turns[1].strip_prefix(&format!("{hello}!")) {
                let mut c = c.clone();
                c.turns[1] = format!("{hello}, {NAME_MARK}!{rest}");
                c.named = true;
                more.push(c);
                break;
            }
        }
    }
    chats.extend(more);
}

const STARTER_CHATS: &str = include_str!("starter_chats.txt");

/// Reads the raw files in `data/raw` and `data/my_chats.txt`, learns the tokenizer, and
/// writes `data/ready`.
///
/// The word pieces of an earlier run are kept, because a model can only learn further from data
/// that is written in the same pieces.
pub fn prepare(data: &Path, vocab_size: Option<usize>, new_words: bool) -> Result<()> {
    let raw = data.join("raw");
    let ready = data.join("ready");
    let mine = data.join("my_chats.txt");
    if !mine.exists() {
        fs::write(&mine, STARTER_CHATS)?;
        println!("Created {} - edit it to teach your AI its own answers.", mine.display());
    }
    let mut files: Vec<PathBuf> = fs::read_dir(&raw)
        .with_context(|| format!("cannot read {}", raw.display()))?
        .map(|e| Ok(e?.path()))
        .collect::<Result<_>>()?;
    files.sort();

    let mut groups: Vec<Vec<Chat>> = SOURCES.iter().map(|_| vec![]).collect();
    let mut stories = vec![];
    let loaded: Vec<(usize, (Vec<Chat>, Vec<String>))> = files
        .par_iter()
        .filter_map(|p| {
            let name = p.file_name()?.to_str()?;
            let i = SOURCES.iter().position(|s| name.starts_with(&format!("{}_", s.name)))?;
            let chats = match SOURCES[i].name {
                "soda" => load_soda(p),
                "persona" => load_persona(p).map(|c| (c, vec![])),
                "everyday" => load_everyday(p).map(|c| (c, vec![])),
                "story" => fs::read_to_string(p)
                    .map(|t| (write::make_chats(&t, &mut StdRng::seed_from_u64(7)), vec![]))
                    .map_err(Into::into),
                "ask" => load_ask(p).map(|c| (c, vec![])),
                // Chats in the format of `my_chats.txt`, made by `tools/v1.1/generate.py`.
                "skill" | "fact" => fs::read_to_string(p).map_err(Into::into).and_then(|t| parse_mine(&t)).map(|c| (c, vec![])),
                _ => return None,
            };
            Some(chats.with_context(|| format!("in {}", p.display())).map(|c| (i, c)))
        })
        .collect::<Result<_>>()?;
    for (i, (chats, more)) in loaded {
        groups[i].extend(chats);
        stories.extend(more);
    }
    let mine_text = fs::read_to_string(&mine)?;
    groups[MINE] = parse_mine(&mine_text).with_context(|| format!("in {}", mine.display()))?;
    let mut rng = StdRng::seed_from_u64(42);
    greet_by_name(&mut groups[2], &mut rng);
    let small_talk: Vec<Chat> = groups[2].iter().chain(&groups[MINE]).filter(|c| c.file.is_none()).cloned().collect();
    groups[FILES] = file::make_chats(&stories, &small_talk, &mut rng);
    // Knowing the name does not mean using it every time.
    for c in groups[..2].iter_mut().flatten() {
        c.named |= rng.random_bool(0.1);
    }
    for (s, g) in SOURCES.iter().zip(&groups).take(TEXTS) {
        ensure!(!g.is_empty(), "found no usable \"{}\" conversations", s.name);
    }

    // Shuffle with a fixed seed, so that the held-out test part stays the same.
    // Each source has its own seed, so that a change in one does not reorder the others.
    for (i, g) in groups.iter_mut().enumerate() {
        g.shuffle(&mut StdRng::seed_from_u64(100 + i as u64));
    }

    let words = ready.join("tokenizer.json");
    let tok = if words.exists() && !new_words {
        let tok = Tokenizer::load(&words)?;
        ensure!(
            vocab_size.is_none_or(|v| v == tok.vocab_size()),
            "the word pieces already exist; --new-words replaces them, but then earlier models cannot learn further"
        );
        println!("Keeping the word pieces, so that earlier models can learn from this data too.");
        tok
    } else {
        let size = vocab_size.unwrap_or(8192);
        println!("Learning {size} word pieces ...");
        let texts: Vec<&str> =
            groups.iter().flatten().flat_map(|c| c.turns.iter().chain(&c.file)).map(String::as_str).collect();
        Tokenizer::train(&texts, size)?
    };

    fs::create_dir_all(&ready)?;
    println!("{:<10} {:>14} {:>14}", "source", "conversations", "tokens");
    for (i, (info, chats)) in SOURCES.iter().zip(&groups).enumerate() {
        // 1% is held out to measure the model on conversations it never saw.
        // The user's own few conversations are all used for training.
        let held_out = if i == MINE { 0 } else { (chats.len() / 100).max(1).min(chats.len()) };
        let mut total = 0;
        for (split, part) in [("test", &chats[..held_out]), ("train", &chats[held_out..])] {
            let tokens: Vec<u16> = part.iter().flat_map(|c| encode_chat(&tok, c)).collect();
            total += tokens.len();
            TokenFile::new(tokens).save(&ready.join(format!("{}.{split}.bin", info.name)))?;
        }
        println!("{:<10} {:>14} {:>14}", info.name, chats.len(), total);
    }
    tok.save(&words)?;
    println!("Ready: {}", ready.display());
    Ok(())
}

// ---- Plain texts ("doc"): articles, stories and explanations, not chats ----

/// Longest text that is kept; a longer one keeps its first part, up to the end of a sentence.
const DOC_CHARS: usize = 6000;
/// Shortest text that is kept.
const DOC_MIN_CHARS: usize = 200;
/// Words per shingle and hashes per text for finding near copies (MinHash, 16 bands of 4).
const SHINGLE: usize = 5;
const BANDS: usize = 16;
const ROWS: usize = 4;

/// Why a text was left out.
#[derive(Default, Debug)]
pub struct DocCount {
    pub read: usize,
    pub kept: usize,
    pub short: usize,
    pub messy: usize,
    pub numbers: usize,
    pub copy: usize,
    pub eval: usize,
    pub cut: usize,
}

fn hash64(x: u64) -> u64 {
    // splitmix64
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash_str(s: &str) -> u64 {
    s.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
}

/// A cleaned text, or why it cannot be used. Lines with a web address, markup, code or other
/// characters than plain ASCII are dropped; the text is dropped when too little of it is left.
pub fn clean_doc(raw: &str) -> std::result::Result<(String, bool), &'static str> {
    let mut kept = String::with_capacity(raw.len().min(DOC_CHARS + 200));
    let (mut total, mut good) = (0usize, 0usize);
    for line in raw.lines() {
        let line = clean(line);
        if line.is_empty() {
            continue;
        }
        total += line.len();
        let lower = line.to_ascii_lowercase();
        let code = ["http", "www.", ".com", "();", "==", "&&", "def ", "function(", "return ", "#include", "\\", "_"]
            .iter()
            .any(|w| lower.contains(w));
        // Footnote numbers such as "[3]" go; other brackets mean markup.
        let line = strip_footnotes(&line);
        if code || !is_plain(&line) || line.contains(['|', '@', '^', '~', '=']) {
            continue;
        }
        good += line.len();
        if !kept.is_empty() {
            kept.push(' ');
        }
        kept.push_str(&line);
        if kept.len() > DOC_CHARS {
            break;
        }
    }
    if total == 0 || good * 10 < total * 7 {
        return Err("messy");
    }
    let cut = kept.len() > DOC_CHARS;
    if cut {
        let end = kept[..DOC_CHARS].rfind(['.', '!', '?']).map_or(DOC_CHARS, |i| i + 1);
        kept.truncate(end);
    }
    if kept.len() < DOC_MIN_CHARS {
        return Err("short");
    }
    let digits = kept.bytes().filter(u8::is_ascii_digit).count();
    if digits * 100 > kept.len() * 5 {
        return Err("numbers");
    }
    Ok((kept, cut))
}

fn strip_footnotes(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(i) = rest.find('[') {
        let close = rest[i..].find(']').map(|j| i + j);
        match close {
            Some(j) if j > i + 1 && rest[i + 1..j].bytes().all(|b| b.is_ascii_digit()) => {
                out.push_str(rest[..i].trim_end());
                rest = &rest[j + 1..];
            }
            _ => {
                out.push_str(&rest[..=i]);
                rest = &rest[i + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The text's band keys for near copies, and a key for exact copies.
fn doc_keys(text: &str) -> (Vec<u64>, u64) {
    let words: Vec<u64> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| hash_str(&w.to_ascii_lowercase()))
        .collect();
    let exact = words.iter().fold(0u64, |h, w| hash64(h ^ w));
    let mut mins = [u64::MAX; BANDS * ROWS];
    for sh in words.windows(SHINGLE.min(words.len()).max(1)) {
        let base = sh.iter().fold(0u64, |h, w| hash64(h ^ w));
        for (k, m) in mins.iter_mut().enumerate() {
            *m = (*m).min(hash64(base ^ (k as u64).wrapping_mul(0x9E37_79B9)));
        }
    }
    let bands = mins.chunks(ROWS).enumerate().map(|(b, r)| r.iter().fold(b as u64, |h, x| hash64(h ^ x))).collect();
    (bands, exact)
}

/// Remembers the texts seen so far, to drop exact and near copies.
#[derive(Default)]
struct Seen {
    bands: std::collections::HashSet<u64>,
    exact: std::collections::HashSet<u64>,
}

impl Seen {
    /// True when the text is new; then it is remembered.
    fn add(&mut self, bands: &[u64], exact: u64) -> bool {
        if self.exact.contains(&exact) || bands.iter().any(|b| self.bands.contains(b)) {
            return false;
        }
        self.exact.insert(exact);
        self.bands.extend(bands);
        true
    }
}

/// Reads the texts of one file: parquet (column "text"), or JSON lines (field "text").
fn read_docs(path: &Path, mut each: impl FnMut(String) -> Result<()>) -> Result<()> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("parquet") => read_parquet(path, &["text"], |row| match column(row, "text") {
            Some(Field::Str(t)) => each(t.clone()),
            _ => Ok(()),
        }),
        Some("jsonl") => {
            use std::io::BufRead;
            for line in std::io::BufReader::new(File::open(path)?).lines() {
                let v: serde_json::Value = serde_json::from_str(&line?)?;
                if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
                    each(t.to_string())?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Texts of the test sets (`data/eval_texts`: .txt with one text per line, .jsonl or .parquet with
/// "text", or SODA-like .parquet with "dialogue"), so that training texts that copy them are dropped.
fn eval_texts(dir: &Path) -> Result<Vec<String>> {
    let mut out = vec![];
    let Ok(entries) = fs::read_dir(dir) else { return Ok(out) };
    for e in entries {
        let p = e?.path();
        match p.extension().and_then(|e| e.to_str()) {
            Some("txt") => out.extend(fs::read_to_string(&p)?.lines().filter(|l| l.len() > 40).map(clean)),
            Some("parquet") if read_parquet(&p, &["dialogue"], |_| Ok(())).is_ok() => {
                read_parquet(&p, &["dialogue"], |row| {
                    out.push(clean(&string_list(column(row, "dialogue")).join(" ")));
                    Ok(())
                })?
            }
            _ => read_docs(&p, |t| {
                out.push(clean(&t));
                Ok(())
            })?,
        }
    }
    Ok(out)
}

/// Turns the plain texts in `data/raw_docs` into `data/ready/doc_{name}.{train|test}.bin`. A file
/// `fineweb_003.parquet` belongs to `doc_fineweb`. Each text ends with `END`; the training program
/// packs them into windows. Uses the existing word pieces and does not touch the chat files.
pub fn prepare_docs(data: &Path) -> Result<()> {
    let raw = data.join("raw_docs");
    let ready = data.join("ready");
    let words = ready.join("tokenizer.json");
    ensure!(words.exists(), "run `prepare` first: the word pieces in {} are needed", words.display());
    let mut files: Vec<PathBuf> = fs::read_dir(&raw)
        .with_context(|| format!("cannot read {}", raw.display()))?
        .map(|e| Ok(e?.path()))
        .collect::<Result<_>>()?;
    files.sort();
    let mut names: Vec<String> = files
        .iter()
        .filter_map(|p| Some(p.file_name()?.to_str()?.split(['_', '.']).next()?.to_string()))
        .collect();
    names.dedup();

    // Test texts go first, so that a training text that copies one is dropped.
    let mut seen = Seen::default();
    let tests = eval_texts(&data.join("eval_texts"))?;
    for t in &tests {
        let (bands, exact) = doc_keys(t);
        seen.add(&bands, exact);
    }
    let eval_bands = seen.bands.clone();
    println!("{} test texts to keep out", tests.len());

    println!("{:<14} {:>9} {:>9} {:>7} {:>7} {:>7} {:>7} {:>6} {:>13}", "source", "read", "kept", "short", "messy", "numbers", "copies", "tests", "tokens");
    for name in names {
        let mut count = DocCount::default();
        let (mut train, mut test) = (vec![], vec![]);
        let mut batch: Vec<String> = vec![];
        let mut flush = |batch: &mut Vec<String>, count: &mut DocCount, seen: &mut Seen| -> Result<()> {
            count.read += batch.len();
            let cleaned: Vec<_> = batch.par_drain(..).map(|t| clean_doc(&t).map(|(c, cut)| { let k = doc_keys(&c); (c, cut, k) })).collect();
            let mut keep = vec![];
            for r in cleaned {
                match r {
                    Err("short") => count.short += 1,
                    Err("numbers") => count.numbers += 1,
                    Err(_) => count.messy += 1,
                    Ok((text, cut, (bands, exact))) => {
                        if seen.add(&bands, exact) {
                            count.cut += cut as usize;
                            keep.push((text, exact));
                        } else if bands.iter().any(|b| eval_bands.contains(b)) {
                            count.eval += 1;
                        } else {
                            count.copy += 1;
                        }
                    }
                }
            }
            count.kept += keep.len();
            let encoded: Vec<(Vec<u16>, bool)> = keep
                .par_chunks(512)
                .map_init(
                    || Tokenizer::load(&words).expect("word pieces"),
                    |tok, chunk| {
                        chunk.iter().map(|(t, exact)| {
                            let mut ids = tok.encode(t);
                            ids.push(END);
                            // 1 text in 200 is held out, picked by its content so that it stays the same.
                            (ids, exact % 200 == 0)
                        }).collect::<Vec<_>>()
                    },
                )
                .flatten()
                .collect();
            for (ids, held_out) in encoded {
                if held_out { test.extend(ids) } else { train.extend(ids) }
            }
            Ok(())
        };
        for p in files.iter().filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.split(['_', '.']).next() == Some(&name))) {
            read_docs(p, |t| {
                batch.push(t);
                if batch.len() >= 20_000 {
                    flush(&mut batch, &mut count, &mut seen)?;
                }
                Ok(())
            })
            .with_context(|| format!("in {}", p.display()))?;
        }
        flush(&mut batch, &mut count, &mut seen)?;
        let tokens = train.len() + test.len();
        TokenFile::new(train).save(&ready.join(format!("doc_{name}.train.bin")))?;
        TokenFile::new(test).save(&ready.join(format!("doc_{name}.test.bin")))?;
        println!(
            "{:<14} {:>9} {:>9} {:>7} {:>7} {:>7} {:>7} {:>6} {:>13}",
            format!("doc_{name}"), count.read, count.kept, count.short, count.messy, count.numbers, count.copy, count.eval, tokens
        );
    }
    println!("Ready: {}", ready.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turns(c: &Chat) -> Vec<String> {
        c.turns.iter().map(|t| t.replace(NAME_MARK, "{name}")).collect()
    }

    #[test]
    fn clean_writes_plain_ascii() {
        assert_eq!(clean("Caf\u{e9} \u{201C}na\u{ef}ve\u{201D} \u{2014} 3\u{d7}4\u{2026}"), "Cafe \"naive\" - 3x4...");
        assert_eq!(clean("Stra\u{df}e, \u{141}\u{f3}d\u{17a}, soft\u{ad}ware"), "Strasse, Lodz, software");
    }

    #[test]
    fn docs_are_cleaned_and_copies_found() {
        let text = "Plants make their own food. They use light from the sun, water and air. [2]\nSee https://example.com for more.\nThis is why leaves are green and turn toward the light. Most plants also need soil, which gives them minerals and holds their roots in place.";
        let (doc, cut) = clean_doc(text).unwrap();
        assert!(!cut && !doc.contains("http") && !doc.contains("[2]") && doc.starts_with("Plants make"));
        assert_eq!(clean_doc("short text"), Err("short"));
        assert_eq!(clean_doc(&"1234 5678 9012 apples. ".repeat(20)), Err("numbers"));
        assert_eq!(clean_doc(&"int x = 3; return x;\n".repeat(20)), Err("messy"));
        let mut seen = Seen::default();
        let near = doc.replace("green", "very green");
        let (b1, e1) = doc_keys(&doc);
        let (b2, e2) = doc_keys(&near);
        let (b3, e3) = doc_keys("A completely different text about the moon, the tides and how the sea rises and falls every day.");
        assert!(seen.add(&b1, e1) && !seen.add(&b1, e1) && !seen.add(&b2, e2) && seen.add(&b3, e3));
    }

    #[test]
    fn starter_chats_are_valid() {
        let chats = parse_mine(STARTER_CHATS).unwrap();
        assert!(chats.len() >= 60);
        assert!(chats.iter().any(|c| c.named) && chats.iter().any(|c| !c.named));
    }

    #[test]
    fn names_are_taken_out() {
        let f = |s: &str| without_address(s, &["Ann"]);
        assert_eq!(f("Hey, Ann! How are you, Ann?"), "Hey! How are you?");
        assert_eq!(f("Hi Ann, thanks."), "Hi, thanks.");
        assert_eq!(f("Ann, look!"), "Look!");
        assert_eq!(f("I met Ann."), "I met Ann.");
    }

    #[test]
    fn dialogues_call_the_human_by_the_mark() {
        let l = |h, s: &str| (h, s.to_string());
        let lines = vec![l(true, "Hi Bob, it's Ann."), l(false, "Hey, Ann! I'm Bob."), l(true, "Ok"), l(false, "Bye")];
        let chat = finish(anonymize(lines, &["Ann"], &["Bob"]).unwrap()).unwrap();
        assert_eq!(turns(&chat), ["Hi, it's {name}.", "Hey, {name}! I'm Wizard.", "Ok", "Bye"]);
        assert!(chat.named);
        assert!(anonymize(vec![l(true, "I saw Bob there")], &["Ann"], &["Bob"]).is_none());
        assert_eq!(fill_placeholders("I'm [User 2's name], hi [user 1's name]."), format!("I'm Wizard, hi {NAME_MARK}."));
        assert_eq!(fill_placeholders("in [city]"), "in [city]");
        assert_eq!(fill_placeholders("(Yes) I'm (user 2's name), hi (User 1 name)."), format!("(Yes) I'm Wizard, hi {NAME_MARK}."));
        assert_eq!(fill_placeholders("I'm (name) :( (ok)"), "I'm [name] :( (ok)");
    }

    #[test]
    fn mine_reports_mistakes() {
        assert!(parse_mine("Hello there").is_err());
        assert!(parse_mine("User: hi").is_err());
        assert!(parse_mine("Bot: hi\nUser: yo\nBot: ok").is_err());
        let ok = parse_mine("# note\nFile: some text\nUser: hi\nBot: hello\nBot: {name}\n\nUser: a\nBot: b").unwrap();
        assert_eq!(turns(&ok[0]), ["hi", "hello {name}"]);
        assert_eq!((ok[0].file.as_deref(), ok[0].named), (Some("some text"), true));
        assert_eq!((turns(&ok[1]), &ok[1].file, ok[1].named), (vec!["a".into(), "b".into()], &None, false));
    }

    #[test]
    fn finish_rejects_bad_text_and_ends_with_the_bot() {
        let t = |b, s: &str| (b, s.to_string());
        assert!(finish(vec![t(true, "Hi [name]"), t(false, "yo")]).is_none());
        assert!(finish(vec![t(true, "안녕"), t(false, "yo")]).is_none());
        let c = finish(vec![t(true, "It\u{2019}s  me"), t(false, "yo"), t(true, "bye")]).unwrap();
        assert_eq!(c.turns, ["It's me", "yo"]);
    }

    #[test]
    fn samples_have_the_right_size_and_keep_the_name_mark() {
        let long: Vec<u16> =
            [NAME].into_iter().chain((0..50).flat_map(|_| [USER, 9, 9, BOT, 8, 8])).chain([END]).collect();
        let mut sources: Vec<_> = (0..4).map(|_| TokenFile::new(vec![USER, 5, BOT, 6, END])).collect();
        sources.push(TokenFile::new(long));
        let b = Batches { sources };
        let mut rng = StdRng::seed_from_u64(1);
        for p in [0.0, 1.0] {
            let s = b.sample(&mut rng, 64, 32, p);
            assert_eq!(s.len(), 64 * 33);
            assert!(s.chunks(33).all(|r| r[0] == USER as u32 || (r[0], r[1]) == (NAME as u32, USER as u32)));
            assert!(s.chunks(33).any(|r| r[0] == NAME as u32));
        }
    }
}
