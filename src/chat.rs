//! Generating answers. The terminal chat and the web page both use `Session`.

use crate::{about, calc, correct, dictionary, write};
use crate::data::{clean, encode_header};
use crate::file::{self, Document};
use crate::model::{Cache, Model};
use crate::names::{self, mark};
use crate::tokenizer::{BOT, END, FILE, NAME, Tokenizer, USER};
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use rand::prelude::*;
use rand::rngs::StdRng;
use std::io::{BufRead, IsTerminal, Write};

pub struct Sampling {
    /// Lower is safer and more repetitive, higher is more surprising. 0 always takes the best word.
    pub temperature: f32,
    /// Only the likeliest words that together reach this probability are considered.
    pub top_p: f32,
    /// Makes words that were already used in this answer less likely. 1 turns it off.
    pub repeat_penalty: f32,
    pub max_tokens: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: 0.7, top_p: 0.9, repeat_penalty: 1.1, max_tokens: 100 }
    }
}

fn pick(logits: &mut [f32], used: &[u16], s: &Sampling, rng: &mut StdRng) -> u16 {
    for (i, &t) in used.iter().enumerate() {
        if !used[..i].contains(&t) {
            let l = &mut logits[t as usize];
            *l = if *l > 0.0 { *l / s.repeat_penalty } else { *l * s.repeat_penalty };
        }
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    if s.temperature <= 0.0 {
        return order[0] as u16;
    }
    let best = logits[order[0]];
    let weights: Vec<f32> = order.iter().map(|&i| ((logits[i] - best) / s.temperature).exp()).collect();
    let total: f32 = weights.iter().sum();
    let (mut kept, mut sum) = (0, 0.0);
    while kept < weights.len() && (kept == 0 || sum < s.top_p * total) {
        sum += weights[kept];
        kept += 1;
    }
    let mut r = rng.random::<f32>() * sum;
    for i in 0..kept {
        r -= weights[i];
        if r <= 0.0 {
            return order[i] as u16;
        }
    }
    order[kept - 1] as u16
}

/// Keeps quotations true: after "The file says:" only real sentences of the passage can follow.
/// The AI chooses the sentence when the question is about the whole file.
pub struct Quotes {
    /// The answer has to be a quotation.
    must: bool,
    intros: Vec<Vec<u16>>,
    sentences: Vec<Vec<u16>>,
}

impl Quotes {
    pub fn new(tok: &Tokenizer, passage: &str) -> Self {
        Self {
            must: false,
            intros: [file::QUOTE, file::SHORT].iter().map(|s| tok.encode(s)).collect(),
            sentences: file::sentences(passage).iter().map(|s| tok.encode(&format!(" {s}"))).collect(),
        }
    }

    /// The tokens that may follow `out`, or None when `out` is not a quotation.
    pub fn allowed(&self, out: &[u16]) -> Option<Vec<u16>> {
        let begun: Vec<u16> = self.intros.iter().filter_map(|i| i.strip_prefix(out)?.first().copied()).collect();
        if self.must && !begun.is_empty() {
            return Some(begun);
        }
        let said = self.intros.iter().find_map(|i| out.strip_prefix(i.as_slice()))?;
        let fitting = self.sentences.iter().filter_map(|s| s.strip_prefix(said));
        Some(fitting.map(|rest| rest.first().copied().unwrap_or(END)).collect())
    }

    /// Rules out every token that would make a quotation in `out` wrong.
    pub fn restrict(&self, out: &[u16], scores: &mut [f32]) {
        if let Some(ok) = self.allowed(out).filter(|ok| !ok.is_empty()) {
            for (t, s) in scores.iter_mut().enumerate() {
                if !ok.contains(&(t as u16)) {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Generates the answer that follows `prompt`. `each` gets every token as soon as it exists and
/// returns false to stop.
fn generate(
    model: &Model,
    tok: &Tokenizer,
    prompt: &[u16],
    quotes: Option<&Quotes>,
    s: &Sampling,
    rng: &mut StdRng,
    dev: &Device,
    mut each: impl FnMut(u16) -> bool,
) -> Result<()> {
    // With a file the answer is a quotation, so it may repeat its words.
    let about_file = prompt.contains(&FILE);
    let name_known = prompt.first() == Some(&NAME);
    // Without a file there is nothing to quote: rules out how such an answer goes on.
    let about_files = [(file::QUOTE, "The"), (file::SHORT, "In"), (file::MISSING, "I couldn't")];
    let no_file: Vec<(Vec<u16>, usize)> = about_files.iter().map(|(all, start)| (tok.encode(all), tok.encode(start).len())).collect();
    let mut cache = Cache::default();
    let mut next: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let mut out = vec![];
    while out.len() < s.max_tokens && cache.len() + next.len() <= model.cfg.ctx {
        let n = next.len();
        let logits = model.forward(&Tensor::from_vec(next, (1, n), dev)?, Some(&mut cache))?;
        let mut logits = logits.get(n - 1)?.to_vec1::<f32>()?;
        let mut never = vec![BOT, FILE];
        if !name_known {
            never.push(NAME);
        }
        if out.is_empty() {
            never.extend([END, USER]); // Never answer with nothing.
        }
        if !about_file {
            never.extend(no_file.iter().filter(|(all, n)| out[..] == all[..*n]).map(|(all, n)| all[*n]));
        }
        for t in never {
            logits[t as usize] = f32::NEG_INFINITY;
        }
        if let Some(q) = quotes {
            q.restrict(&out, &mut logits);
        }
        // Punctuation and tiny pieces repeat naturally, so they are not punished.
        let used: Vec<u16> =
            out.iter().copied().filter(|&t| !about_file && tok.token_bytes(t).len() > 2).collect();
        let t = pick(&mut logits, &used, s, rng);
        if t == END || t == USER || !each(t) {
            break;
        }
        out.push(t);
        next = vec![t as u32];
    }
    Ok(())
}

/// The AI only learned English.
pub fn is_foreign(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    text.chars().filter(|c| c.is_alphabetic() && !c.is_ascii()).count() * 2 > letters
}

/// What the program answers by itself, because the AI is too small to do it reliably. `earlier` is
/// the question before this one, `said` the AI's answer to it.
pub fn sure_answer(question: &str, earlier: Option<&str>, said: Option<&str>, file: Option<&Document>) -> Option<String> {
    let in_file = file.and_then(|f| file::about(question, &f.passage(question)));
    calc::answer(question)
        .or_else(|| calc::correction(earlier?, question))
        .or_else(|| dictionary::answer(question).filter(|_| in_file != Some(true)))
        .or_else(|| correct::answer(question).filter(|a| earlier.is_some_and(|e| correct::fits(a, e, said))))
        .or_else(|| match file {
            None => file::without(question).map(str::to_string),
            Some(f) => match in_file? {
                true => f.best(question).map(|s| format!("{} {s}", file::QUOTE)),
                false => Some(file::MISSING.to_string()),
            },
        })
}

/// How many tokens were read and written for an answer. An answer of the program counts like one of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Usage {
    pub input: usize,
    pub output: usize,
}

/// One conversation, with everything the AI knows about it.
#[derive(Default)]
pub struct Session {
    pub name: Option<String>,
    /// The model's name, such as "Wizard v1.1 flash", for questions about the AI itself.
    pub model: Option<String>,
    pub file: Option<Document>,
    /// Alternating messages, the human first.
    pub turns: Vec<String>,
}

impl Session {
    /// A conversation from the chat page: `name` from the settings, then the messages, the human's
    /// first. A name that the human states in the chat ("My name is Sam.") counts from there on.
    pub fn from_messages(name: Option<String>, messages: &[String]) -> Self {
        let mut s = Session { name, ..Session::default() };
        for (i, m) in messages.iter().enumerate() {
            if i % 2 == 0 { s.say(m) } else { s.turns.push(m.clone()) }
        }
        s
    }

    /// Adds a message of the human, and remembers the name if it is stated there.
    pub fn say(&mut self, text: &str) {
        if let Some(n) = names::stated(text) {
            self.name = Some(n);
        }
        self.turns.push(text.to_string());
    }

    /// The part of the file that fits the last message. Small talk gets none, because the AI would
    /// quote from it.
    pub fn passage(&self) -> Option<String> {
        let message = self.turns.last()?;
        let passage = self.file.as_ref()?.passage(message);
        (file::about(message, &passage).is_some() || file::may_be_about(message)).then_some(passage)
    }

    /// The question before message `i`.
    fn earlier(&self, i: usize) -> Option<&str> {
        self.turns.get(i.checked_sub(2)?).map(String::as_str)
    }

    /// The AI's answer just before message `i`.
    fn said(&self, i: usize) -> Option<&str> {
        self.turns.get(i.checked_sub(1)?).map(String::as_str)
    }

    /// Whether the program answered message `i`. The AI does not see such answers, because the
    /// dictionary and numbers confuse what it says next.
    fn by_program(&self, i: usize) -> bool {
        let Some([question, answer]) = self.turns.get(i..i + 2) else { return false };
        if correct::answer(question).as_ref() == Some(answer) {
            return false; // It says something about the conversation.
        }
        answer == file::MISSING || sure_answer(question, self.earlier(i), self.said(i), None).as_ref() == Some(answer)
    }

    /// The tokens that the AI continues. The oldest messages are left out until they fit in `room`.
    /// A question about the file, or a request for a story, stands alone: the AI never learned to go
    /// from small talk to one.
    pub fn prompt(&self, tok: &Tokenizer, passage: Option<&str>, room: usize) -> Vec<u16> {
        let name: Vec<&str> = self.name.iter().map(String::as_str).collect();
        let mut ids = encode_header(tok, self.name.is_some(), passage);
        let room = room.saturating_sub(ids.len() + 1);
        let mut kept: Vec<Vec<u16>> = vec![];
        let mut size = 0;
        let alone = passage.zip(self.turns.last()).is_some_and(|(p, t)| file::about(t, p).is_some())
            || self.turns.last().is_some_and(|t| write::stands_alone(t));
        for (i, t) in self.turns.iter().enumerate().rev().take(if alone { 1 } else { usize::MAX }) {
            if self.by_program(i / 2 * 2) {
                continue;
            }
            let mut m = tok.encode(&clean(&mark(t, &name)));
            if kept.is_empty() && m.len() + 1 > room {
                m.drain(..m.len() + 1 - room); // One very long message: keep its end.
            }
            size += m.len() + 1;
            if size > room {
                break;
            }
            m.insert(0, if i % 2 == 0 { USER } else { BOT });
            kept.push(m);
        }
        // Always start with a message of the human.
        if kept.len() % 2 == 0 {
            kept.pop();
        }
        ids.extend(kept.into_iter().rev().flatten());
        ids.push(BOT);
        ids
    }

    /// Answers the last message and adds the answer. `each` gets the text piece by piece, with the
    /// tokens used so far, and returns false to stop.
    pub fn answer(
        &mut self,
        model: &Model,
        tok: &Tokenizer,
        s: &Sampling,
        rng: &mut StdRng,
        dev: &Device,
        mut each: impl FnMut(&str, Usage) -> bool,
    ) -> Result<Usage> {
        ensure!(self.turns.len() % 2 == 1, "there is no message to answer");
        let passage = self.passage();
        let question = self.turns.last().map_or("", |t| t);
        let me = self.model.as_deref().and_then(|m| about::answer(question, m, &model.cfg));
        let sure = me.or_else(|| names::answer(question, self.name.as_deref())).or_else(|| sure_answer(question, self.earlier(self.turns.len() - 1), self.said(self.turns.len() - 1), self.file.as_ref()));
        // CHAT_AI_MODEL_ONLY=1 turns the program's answers off, to grade the model alone against other models.
        let sure = sure.filter(|_| std::env::var_os("CHAT_AI_MODEL_ONLY").is_none());
        if let Some(a) = sure {
            let input = self.prompt(tok, passage.as_deref(), model.cfg.ctx - s.max_tokens).len();
            let usage = Usage { input, output: tok.encode(&a).len() };
            each(&a, usage);
            self.turns.push(a);
            return Ok(usage);
        }
        let quotes = passage.as_deref().map(|p| Quotes { must: file::about(question, p).is_some(), ..Quotes::new(tok, p) });
        // A story is longer, and the same names and words appear again and again.
        let long = Sampling { max_tokens: write::LONGEST, repeat_penalty: 1.0, ..*s };
        let s = if quotes.as_ref().is_none_or(|q| !q.must) && write::is_request(question) { &long } else { s };
        let prompt = self.prompt(tok, passage.as_deref(), model.cfg.ctx - s.max_tokens);
        let name = self.name.clone().unwrap_or_default();
        let mut pending: Vec<u8> = vec![];
        let mut said = String::new();
        let mut usage = Usage { input: prompt.len(), output: 0 };
        generate(model, tok, &prompt, quotes.as_ref(), s, rng, dev, |t| {
            usage.output += 1;
            pending.extend(if t == NAME { name.as_bytes() } else { tok.token_bytes(t) });
            // A character can be split over several tokens, so pass on only complete ones.
            let Ok(text) = std::str::from_utf8(&pending) else { return true };
            let text = if said.is_empty() { text.trim_start() } else { text }.to_string();
            pending.clear();
            said.push_str(&text);
            text.is_empty() || each(&text, usage)
        })?;
        self.turns.push(said);
        Ok(usage)
    }
}

pub fn read_file(path: &str) -> Result<Document> {
    ensure!(path.to_lowercase().ends_with(".txt"), "only .txt files can be read");
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
    let doc = Document::new(&text);
    ensure!(!doc.is_empty(), "{path} is empty");
    Ok(doc)
}

pub fn interactive(
    model: &Model,
    tok: &Tokenizer,
    label: &str,
    name: Option<String>,
    s: &Sampling,
    rng: &mut StdRng,
    dev: &Device,
) -> Result<()> {
    let typed = std::io::stdin().is_terminal();
    println!("Chat in English. /file notes.txt reads a file, /reset starts again, /quit ends.\n");
    let mut session = Session { name: name.clone(), model: Some(label.to_string()), ..Session::default() };
    let mut lines = std::io::stdin().lock().lines();
    loop {
        print!("You:    ");
        std::io::stdout().flush()?;
        let Some(line) = lines.next() else { break };
        let line = line?;
        if !typed {
            println!("{line}");
        }
        match line.trim() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                session = Session { name: name.clone(), model: Some(label.to_string()), ..Session::default() };
                println!("(new conversation)\n");
                continue;
            }
            text if text.starts_with("/file ") => {
                match read_file(text[6..].trim()) {
                    Ok(doc) => {
                        session.file = Some(doc);
                        println!("(file loaded - ask about it)\n");
                    }
                    Err(e) => println!("({e:#})\n"),
                }
                continue;
            }
            text if is_foreign(text) && names::stated(text).is_none() => {
                println!("(This AI only understands English.)\n");
                continue;
            }
            text => session.say(text),
        }
        print!("Wizard: ");
        session.answer(model, tok, s, rng, dev, |text, _| {
            print!("{text}");
            std::io::stdout().flush().is_ok()
        })?;
        println!("\n");
    }
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        Tokenizer::train(&["hello there my friend, hello again"], 280).unwrap()
    }

    #[test]
    fn prompt_has_name_file_and_messages() {
        let tok = tok();
        let mut s = Session { file: Some(Document::new("hello again.")), ..Session::default() };
        s.say("hello, I'm 정준.");
        assert_eq!(s.name.take().as_deref(), Some("정준"));
        s.turns.clear();
        s.say("my name is 정준");
        let ids = s.prompt(&tok, Some("hello again."), 200);
        assert_eq!((ids[0], ids[1], *ids.last().unwrap()), (NAME, FILE, BOT));
        assert_eq!(ids.iter().filter(|t| **t == NAME).count(), 2);
        assert!(tok.decode(&ids, "정준").contains("my name is 정준"));
    }

    #[test]
    fn a_question_about_the_file_stands_alone() {
        let tok = tok();
        let mut s = Session { file: Some(Document::new("Tom has a cat.")), ..Session::default() };
        s.turns = ["hello there", "hello again", "who has a cat?"].map(String::from).to_vec();
        let text = |s: &Session| tok.decode(&s.prompt(&tok, s.passage().as_deref(), 200), "");
        assert!(text(&s).ends_with("who has a cat?") && !text(&s).contains("hello"));
        s.turns[2] = "Write a story about a cat.".into();
        assert!(!text(&s).contains("hello"));
        s.turns[2] = "how are you?".into();
        assert!(text(&s).contains("hello there") && text(&s).contains("hello again"));
    }

    #[test]
    fn answers_of_the_program_are_not_shown_to_the_model() {
        let tok = tok();
        let mut s = Session::default();
        s.turns = ["hello there", "hello again", "What is 12 x 7?", "The answer is 84.", "how are you?"].map(String::from).to_vec();
        let text = tok.decode(&s.prompt(&tok, None, 200), "");
        assert!(text.contains("hello again") && text.contains("how are you?") && !text.contains("84") && !text.contains("12"));
    }

    #[test]
    fn prompt_drops_old_messages_first() {
        let tok = tok();
        let mut s = Session::default();
        for i in 0..21 {
            s.turns.push(format!("hello number {i}"));
        }
        let ids = s.prompt(&tok, None, 60);
        assert!(ids.len() <= 60 && ids[0] == USER);
        assert!(tok.decode(&ids, "").ends_with("hello number 20"));
        s.turns = vec!["hello ".repeat(200) + "end"];
        let ids = s.prompt(&tok, None, 60);
        assert!(ids.len() <= 60 && ids[0] == USER && tok.decode(&ids, "").ends_with("end"));
    }

    #[test]
    fn quotations_are_exact() {
        let tok = tok();
        let q = Quotes::new(&tok, "Tom has a cat. Tom likes tea.");
        assert!(q.allowed(&tok.encode("Hello")).is_none() && q.allowed(&[]).is_none());
        let must = Quotes { must: true, ..Quotes::new(&tok, "Tom has a cat.") };
        let mut out = vec![];
        while let Some(&t) = must.allowed(&out).unwrap().first().filter(|t| **t != END) {
            out.push(t);
        }
        assert_eq!(tok.decode(&out, ""), "The file says: Tom has a cat.");
        let mut out = tok.encode(file::QUOTE);
        loop {
            let t = *q.allowed(&out).unwrap().last().unwrap();
            if t == END {
                break;
            }
            out.push(t);
        }
        assert_eq!(tok.decode(&out, ""), "The file says: Tom likes tea.");
    }

    #[test]
    fn a_name_stated_earlier_in_the_chat_counts() {
        let m = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let s = Session::from_messages(None, &m(&["My name is Sam.", "Nice to meet you, Sam!", "What is my name?"]));
        assert_eq!(names::answer(s.turns.last().unwrap(), s.name.as_deref()).as_deref(), Some("Your name is Sam."));
        // The name from the settings, until the chat says otherwise.
        let s = Session::from_messages(Some("Mina".into()), &m(&["Hi!", "Hello!", "What is my name?"]));
        assert_eq!(s.name.as_deref(), Some("Mina"));
        let s = Session::from_messages(Some("Mina".into()), &m(&["Call me Jo.", "Okay, Jo!", "What is my name?"]));
        assert_eq!(s.name.as_deref(), Some("Jo"));
        // The AI's own words name nobody.
        let s = Session::from_messages(None, &m(&["Hi!", "Hi, I'm Wizard. My name is Wizard.", "What is my name?"]));
        assert_eq!(s.name, None);
    }

    #[test]
    fn foreign_text_is_noticed() {
        assert!(is_foreign("안녕하세요") && !is_foreign("Hi, I'm 정준") && !is_foreign("123 ?"));
    }

    #[test]
    fn pick_respects_temperature_and_top_p() {
        let mut rng = StdRng::seed_from_u64(0);
        let mut s = Sampling { temperature: 0.0, ..Default::default() };
        assert_eq!(pick(&mut [0.0, 3.0, 1.0], &[], &s, &mut rng), 1);
        assert_eq!(pick(&mut [0.0, 3.0, 2.9], &[1], &s, &mut rng), 2);
        s = Sampling { temperature: 1.0, top_p: 0.5, ..Default::default() };
        assert!((0..50).all(|_| pick(&mut [0.0, 3.0, 1.0], &[], &s, &mut rng) == 1));
        s.top_p = 1.0;
        assert!((0..500).any(|_| pick(&mut [0.0, 1.0, 0.5], &[], &s, &mut rng) != 1));
    }
}
