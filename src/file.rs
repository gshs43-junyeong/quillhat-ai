//! Uploaded text files: finding the passage that fits a question, and the training
//! conversations that teach the AI to answer from such a passage.

use crate::data::{Chat, clean};
use crate::names::words;
use rand::prelude::*;
use rand::rngs::StdRng;
use std::collections::{HashMap, HashSet};

/// A passage has at most this many characters (about 170 tokens).
const PASSAGE: usize = 700;

/// Words that say nothing about what a question is about.
const COMMON: &[&str] = &[
    "a", "about", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "but",
    "by", "can", "could", "did", "do", "document", "does", "doing", "don", "explain", "file", "find", "for", "from",
    "get", "give", "had", "has", "have", "he", "hello", "her", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "know", "like", "ll", "main", "me", "mean", "mention", "more", "my", "no", "not", "now", "of", "on",
    "or", "our", "out", "please", "point", "read", "re", "s", "said", "say", "says", "she", "should", "so", "some",
    "summarize", "summary", "t", "tell", "text", "than", "that", "the", "their", "them", "then", "there", "they",
    "this", "to", "txt", "up", "upload", "uploaded", "us", "ve", "very", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "would", "write", "written", "you", "your",
];

/// A rough word stem, so that "plants", "planted" and "planting" match "plant".
fn stem(word: &str) -> String {
    let w = word.to_lowercase();
    for end in ["ing", "ed", "es", "s"] {
        if let Some(s) = w.strip_suffix(end) {
            if s.len() >= 3 {
                return s.trim_end_matches('e').to_string();
            }
        }
    }
    w.trim_end_matches('e').to_string()
}

/// The words of `text` that carry meaning.
fn topics(text: &str) -> HashSet<String> {
    words(text).filter(|w| !COMMON.contains(&w.to_lowercase().as_str())).map(stem).collect()
}

const ASKING: &[&str] = &[
    "what", "who", "whom", "when", "where", "which", "why", "how", "does", "did", "is", "are", "was", "were", "can", "tell",
    "find", "explain", "summarize", "read", "give",
];
const FILE_WORDS: &[&str] = &["file", "document", "text", "txt", "summarize", "summary", "uploaded"];

/// Words of questions about the whole file, which do not have to appear in it.
const WHOLE: &[&str] = &[
    "brief", "briefly", "content", "everything", "happen", "idea", "important", "key", "long", "message", "most", "overall",
    "next", "part", "quick", "quickly", "short", "story", "thing", "topic", "title", "whole",
];

/// Whether `message` is a question about the file that `passage` comes from, and if so, whether
/// the file has something to say about it. The AI is too small to decide this reliably.
pub fn about(message: &str, passage: &str) -> Option<bool> {
    let all: Vec<String> = words(message).map(str::to_lowercase).collect();
    let has = |list: &[&str]| all.iter().any(|w| list.contains(&w.as_str()));
    let it_says = all.windows(2).any(|w| w[0] == "it" && ["say", "says", "mention"].contains(&w[1].as_str()));
    let file = has(FILE_WORDS) || it_says;
    let personal = is_personal(&all);
    let asks = asks(message, &all);
    let mut asked = topics(message);
    let found = !asked.is_disjoint(&topics(passage));
    for w in WHOLE.iter().chain(FILE_WORDS) {
        asked.remove(&stem(w));
    }
    // "Where is the hospital?" wants a fact, so it is about the file even when nothing fits.
    // "What is a good way to relax?" wants advice.
    let first = all.iter().find(|w| !["and", "so", "but", "ok", "okay", "then"].contains(&w.as_str()));
    let question = first.is_some_and(|w| ["what", "who", "whose", "when", "where", "which", "how", "why"].contains(&w.as_str()))
        || has(&["the"]) && first.is_some_and(|w| ["is", "are", "was", "were", "does", "did", "do", "has", "have"].contains(&w.as_str()));
    // "How much do I pay?"
    let visit = first.is_some_and(|w| ["when", "where"].contains(&w.as_str())) || all.windows(2).any(|w| w[0] == "how" && ["much", "many"].contains(&w[1].as_str()));
    let chat = has(&["i"]) && !visit || has(&["me", "my", "we", "us", "our", "you", "your", "should", "good", "best", "better", "fun", "up", "going", "new"]);
    let fact = question && !chat && !asked.is_empty();
    (asks && (file || found && !personal || fact)).then_some(found || asked.is_empty())
}

/// "Do you like music?" is for the AI, even when the file is about music.
fn is_personal(all: &[String]) -> bool {
    let has = |list: &[&str]| all.iter().any(|w| list.contains(&w.as_str()));
    has(&["you", "your", "yourself"]) && !has(&["know", "tell", "find", "can", "could"])
}

fn asks(message: &str, all: &[String]) -> bool {
    message.contains('?') || all.first().is_some_and(|w| ASKING.contains(&w.as_str()))
}

/// Whether `message`, for which `about` finds nothing, can still be about the whole file: "What happened?"
pub fn may_be_about(message: &str) -> bool {
    let all: Vec<String> = words(message).map(str::to_lowercase).collect();
    let mut asked = topics(message);
    for w in WHOLE {
        asked.remove(&stem(w));
    }
    let me = all.iter().any(|w| ["i", "me", "my", "up"].contains(&w.as_str()));
    asks(message, &all) && !is_personal(&all) && !me && asked.is_empty()
}

/// Answers about a file that was never added. The AI often believes that there is one.
pub fn without(message: &str) -> Option<&'static str> {
    let low = message.to_lowercase().replace('\u{2019}', "'");
    let all: Vec<&str> = low.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect();
    let has = |list: &[&str]| all.iter().any(|w| list.contains(w));
    let file = has(&["file", "document", "txt"]);
    let added = has(&["upload", "uploaded", "add", "added", "send", "sent", "give", "gave", "attach", "attached", "have", "ask", "asked"]);
    let no = has(&["didn't", "didnt", "not", "never", "haven't", "no", "don't", "without"]);
    if no && (file && added || has(&["upload", "uploaded"])) {
        return Some("You're right, there is no file. Sorry for the mix-up!");
    }
    let asks = message.contains('?') || all.first().is_some_and(|w| ASKING.contains(w));
    let that_one = all.windows(2).any(|w| ["the", "this", "my"].contains(&w[0]) && ["file", "document", "txt"].contains(&w[1]));
    (asks && that_one).then_some("I don't see a file. Please add a .txt file first.")
}

pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    for line in text.lines() {
        let line = clean(line);
        let mut start = 0;
        for (i, _) in line.match_indices(['.', '!', '?']) {
            let rest = &line[i + 1..];
            let quote = rest.starts_with(['"', '\'', ')']) as usize;
            let title = ["Mr", "Mrs", "Ms", "Dr", "St"].iter().any(|t| line[..i].ends_with(t));
            if !title && rest[quote..].starts_with(' ') {
                out.push(line[start..i + 1 + quote].trim().to_string());
                start = i + 1 + quote;
            }
        }
        out.push(line[start..].trim().to_string());
    }
    // Very long sentences are cut, so that one always fits.
    out.retain(|s| !s.is_empty());
    out.into_iter()
        .map(|s| if s.len() > 300 { s.chars().take(300).collect::<String>().trim().to_string() } else { s })
        .collect()
}

const TIMES: &[&str] = &[
    "oclock", "am", "pm", "noon", "midnight", "morning", "afternoon", "evening", "night", "day", "week", "month", "year",
    "today", "tomorrow", "yesterday", "weekend", "spring", "summer", "autumn", "fall", "winter", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "before", "after", "during", "until", "ago", "dark",
];
const NUMBERS: &[&str] = &[
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "hundred", "thousand", "million", "half", "free",
];
const PLACES: &[&str] = &[
    "at", "behind", "below", "beside", "between", "from", "in", "inside", "near", "next", "on", "outside", "over", "to", "under",
];
const REASONS: &[&str] = &["because", "since", "so", "due"];

/// Whether `sentence` has what the question word asks for: a time for "when", a number for "how many".
fn has_the_kind(question: &str, sentence: &str) -> bool {
    let q: Vec<String> = words(question).map(str::to_lowercase).collect();
    let is = |w: &str| q.iter().any(|x| x == w);
    let how = |list: &[&str]| q.windows(2).any(|w| w[0] == "how" && list.contains(&w[1].as_str()));
    let any = |list: &[&str]| {
        words(sentence).map(str::to_lowercase).any(|w| list.contains(&w.as_str()) || list.contains(&w.trim_end_matches('s')))
    };
    let number = any(NUMBERS) || sentence.contains(|c: char| c.is_ascii_digit());
    if is("when") || is("what") && (is("time") || is("day")) || how(&["long"]) {
        number || any(TIMES)
    } else if how(&["many", "much", "old", "far", "big", "tall", "often"]) || is("price") {
        number
    } else if is("where") {
        any(PLACES)
    } else if is("who") {
        // A name: a capital letter, but not only because the sentence begins there.
        words(sentence).enumerate().any(|(i, w)| {
            w.len() > 1 && w.starts_with(char::is_uppercase) && (i > 0 || !COMMON.contains(&w.to_lowercase().as_str()))
        })
    } else {
        is("why") && any(REASONS)
    }
}

pub struct Document {
    sentences: Vec<String>,
    topics: Vec<HashSet<String>>,
    /// In how many sentences a word appears.
    counts: HashMap<String, usize>,
}

impl Document {
    pub fn new(text: &str) -> Self {
        let sentences = sentences(text.trim_start_matches('\u{feff}'));
        let topics: Vec<_> = sentences.iter().map(|s| topics(s)).collect();
        let mut counts = HashMap::new();
        for w in topics.iter().flatten() {
            *counts.entry(w.clone()).or_insert(0) += 1;
        }
        Self { sentences, topics, counts }
    }

    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// How much a word of the question says: a word that is everywhere in the file says little.
    fn weight(&self, word: &String) -> f64 {
        (1.0 + self.sentences.len() as f64 / self.counts[word] as f64).ln()
    }

    /// The one sentence that answers `question`, or None when it is about the whole file. The AI
    /// often picks the wrong one when the same words appear in many sentences.
    pub fn best(&self, question: &str) -> Option<&str> {
        let mut asked = topics(question);
        for w in WHOLE.iter().chain(FILE_WORDS) {
            asked.remove(&stem(w));
        }
        let fit = |i: usize| -> f64 { asked.intersection(&self.topics[i]).map(|w| self.weight(w)).sum() };
        let mut best = (0.0, None);
        for (i, s) in self.sentences.iter().enumerate() {
            let mut score = fit(i);
            if score == 0.0 {
                continue;
            }
            // "It opens at seven." is about what the sentence before it is about.
            if i > 0 && words(s).next().is_some_and(|w| ["It", "He", "She", "They"].contains(&w)) {
                let before: f64 =
                    asked.intersection(&self.topics[i - 1]).filter(|w| !self.topics[i].contains(*w)).map(|w| self.weight(w)).sum();
                score += before / 2.0;
            }
            if has_the_kind(question, s) {
                score += 1.0;
            }
            if score > best.0 {
                best = (score, Some(s.as_str()));
            }
        }
        best.1
    }

    /// The sentences that fit `question` best, in their original order. Without a match it is
    /// the beginning of the file.
    pub fn passage(&self, question: &str) -> String {
        let asked = topics(question);
        let score = |i: usize| -> f64 { asked.intersection(&self.topics[i]).map(|w| self.weight(w)).sum() };
        let scores: Vec<f64> = (0..self.sentences.len()).map(score).collect();
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a])); // Stable: ties keep their order.
        let found = order.first().is_some_and(|&i| scores[i] > 0.0);
        let (mut picked, mut size) = (vec![], 0);
        for i in order {
            if (found && scores[i] == 0.0) || size + self.sentences[i].len() > PASSAGE {
                break;
            }
            size += self.sentences[i].len() + 1;
            picked.push(i);
        }
        picked.sort_unstable();
        picked.iter().map(|&i| self.sentences[i].as_str()).collect::<Vec<_>>().join(" ")
    }
}

const ABOUT: &[&str] = &[
    "What is this file about?", "What's this file about?", "What is this about?", "What does the file say?",
    "Summarize this file.", "Can you summarize the file?", "Give me a summary.", "summarize this", "What is in the file?",
    "Can you read this file?", "Read this file.", "Explain this file.", "Tell me about this file.",
    "What is the main point?", "I uploaded a file. What does it say?", "what is this text about",
];
const TOPIC: &[&str] = &[
    "What does the file say about {}?", "What does it say about {}?", "Tell me about {}.", "What about {}?",
    "Does the file mention {}?", "What is said about {}?", "Find {} in the file.", "Is there anything about {}?",
    "What is the {}?", "Where is the {}?", "When is the {}?", "Why is {} important?", "How does the {} work?",
    "How many {} are there?", "Who has the {}?", "What happened with the {}?", "Do you know anything about {}?",
];
const PERSON: &[&str] =
    &["Who is {}?", "What did {} do?", "What does {} do?", "Tell me about {}.", "What about {}?", "What happened to {}?"];
/// How an answer begins that quotes the file.
pub const QUOTE: &str = "The file says:";
pub const SHORT: &str = "In short:";
pub const MISSING: &str = "I couldn't find that in the file.";

/// A word that appears in exactly one sentence of `doc`: (sentence, the word as written).
fn pick_topic(doc: &Document, rng: &mut StdRng) -> Option<(usize, String)> {
    let mut all = vec![];
    for (i, s) in doc.sentences.iter().enumerate() {
        for w in words(s).filter(|w| w.len() >= 4 && !COMMON.contains(&w.to_lowercase().as_str())) {
            if doc.counts.get(&stem(w)) == Some(&1) {
                all.push((i, w));
            }
        }
    }
    all.choose(rng).map(|(i, w)| (*i, w.to_string()))
}

/// Conversations about files, made from short stories. The answers quote the file, because a
/// model this small cannot be trusted to put it into its own words.
pub fn make_chats(stories: &[String], small_talk: &[Chat], rng: &mut StdRng) -> Vec<Chat> {
    let mut chats = vec![];
    for (n, story) in stories.iter().enumerate().take(60_000) {
        // Sometimes several stories together, so that the right sentence has to be found.
        let text = (0..rng.random_range(0..3))
            .filter_map(|_| stories.choose(rng).cloned())
            .chain([story.clone()])
            .collect::<Vec<_>>()
            .join("\n");
        let doc = Document::new(&text);
        let passage = doc.passage("");
        let doc = Document::new(&passage);
        if doc.is_empty() {
            continue;
        }
        let named = rng.random_bool(0.3);
        if n % 10 == 0 {
            // A file does not turn every conversation into one about the file.
            if let Some(c) = small_talk.choose(rng) {
                chats.push(Chat { file: Some(passage), ..c.clone() });
            }
            continue;
        }
        let mut turns = vec![];
        for _ in 0..rng.random_range(1..=3) {
            let kind = rng.random::<f64>();
            if kind < 0.3 {
                turns.push(ABOUT.choose(rng).unwrap().to_string());
                turns.push(format!("{SHORT} {}", doc.sentences[0]));
            } else if kind < 0.9 {
                let Some((i, w)) = pick_topic(&doc, rng) else { continue };
                // A capital letter inside a sentence: most likely a name.
                let name = w.starts_with(char::is_uppercase) && !doc.sentences[i].starts_with(&w);
                let question = if name { PERSON } else { TOPIC }.choose(rng).unwrap();
                turns.push(question.replace("{}", &if name { w } else { w.to_lowercase() }));
                turns.push(format!("{QUOTE} {}", doc.sentences[i]));
            } else {
                let other = Document::new(stories.choose(rng).unwrap());
                let Some((_, w)) = pick_topic(&other, rng) else { continue };
                if !doc.counts.contains_key(&stem(&w)) {
                    turns.push(TOPIC.choose(rng).unwrap().replace("{}", &w));
                    turns.push(MISSING.to_string());
                }
            }
        }
        if !turns.is_empty() {
            chats.push(Chat { turns, file: Some(passage), named });
        }
    }
    chats
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "Our garden club meets on Monday. Mr. Kim brings tomato seeds.\nThe library opens at nine! Bring a friend.";

    #[test]
    fn splits_sentences() {
        let d = Document::new(TEXT);
        assert_eq!(d.sentences.len(), 4);
        assert_eq!(d.sentences[1], "Mr. Kim brings tomato seeds.");
        assert!(Document::new(" \n ").is_empty());
    }

    #[test]
    fn finds_the_fitting_sentence() {
        let d = Document::new(TEXT);
        assert_eq!(d.passage("When does the library open?"), "The library opens at nine!");
        assert_eq!(d.passage("who has tomatoes or tomato seed"), "Mr. Kim brings tomato seeds.");
        assert!(d.passage("What is this file about?").starts_with("Our garden club"));
        let long = Document::new(&"Some words are here. ".repeat(500));
        assert!(long.passage("hi").len() <= PASSAGE);
    }

    #[test]
    fn best_sentence_when_words_come_back() {
        let d = Document::new(
            "The Blue Door is a bakery near the bridge. It opens at seven and closes at four. The most popular cake is the \
             lemon cake. A slice of cake costs three dollars. The bakery is closed on Tuesdays. Next summer they want to open a second shop.",
        );
        for (q, a) in [
            ("When does the bakery open?", "It opens at seven and closes at four."),
            ("What is the most popular cake?", "The most popular cake is the lemon cake."),
            ("How much is the cake?", "A slice of cake costs three dollars."),
            ("Where is the bakery?", "The Blue Door is a bakery near the bridge."),
        ] {
            assert_eq!(d.best(q), Some(a), "{q}");
        }
        assert_eq!(d.best("What is this file about?"), None);
        assert_eq!(d.best("What about dragons?"), None);
    }

    #[test]
    fn knows_when_there_is_no_file() {
        for m in ["I didn't ask about the file. I didn't upload any file.", "no, i didn't upload it.", "I haven\u{2019}t sent a file"] {
            assert!(without(m).unwrap().starts_with("You're right"), "{m}");
        }
        for m in ["What does the file say about tea?", "Summarize this file.", "can you read my document?"] {
            assert!(without(m).unwrap().starts_with("I don't see"), "{m}");
        }
        for m in ["How are you?", "I didn't like it.", "I did not file my taxes.", "What is a file?", "No, I don't have a dog."] {
            assert_eq!(without(m), None, "{m}");
        }
    }

    #[test]
    fn notices_questions_about_the_file() {
        let d = Document::new(TEXT);
        let fit = |m: &str| about(m, &d.passage(m));
        for m in ["When does the library open?", "who brings the seeds", "Summarize this file.", "What is the most important thing in the file?", "Can you tell me about the garden?"] {
            assert_eq!(fit(m), Some(true), "{m}");
        }
        for m in [
            "What does the file say about dragons?", "What does it say about the moon?", "Where is the hospital?", "What color is the submarine?",
            "How tall is the tower?", "Who is the president?", "How much is a ticket?", "Is the museum big?", "How much do I pay?",
        ] {
            assert_eq!(fit(m), Some(false), "{m}");
        }
        for m in [
            "How are you today?", "I love my garden.", "What about you?", "Tell me a joke.", "Do you have a garden?", "", "What should I cook?",
            "What is a good way to relax?", "How is it going?", "I had a long day.", "What's up?",
        ] {
            assert_eq!(fit(m), None, "{m}");
            assert!(!may_be_about(m), "{m}");
        }
        assert!(may_be_about("What happened?") && may_be_about("What is this about?"));
    }

    #[test]
    fn made_chats_quote_their_file() {
        let stories: Vec<String> =
            (0..40).map(|i| format!("Person{i} bought apples{i} today. They cooked dinner{i} for Guest{i}.")).collect();
        let talk = Chat { turns: vec!["Hi".into(), "Hello!".into()], ..Chat::default() };
        let chats = make_chats(&stories, &[talk], &mut StdRng::seed_from_u64(1));
        assert!(chats.len() > 30);
        for c in &chats {
            let file = c.file.as_ref().unwrap();
            for a in c.turns.iter().skip(1).step_by(2) {
                let quoted = a.split_once(": ").is_some_and(|(_, q)| file.contains(q));
                assert!(quoted || a == MISSING || a == "Hello!", "{a}");
            }
        }
    }
}
