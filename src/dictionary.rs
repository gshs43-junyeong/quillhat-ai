//! An English dictionary (Open English WordNet). The AI is too small to know what words mean, so
//! the program looks them up.

use crate::names::words;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

static LOADED: OnceLock<Dictionary> = OnceLock::new();

/// Reads `data/dictionary.txt`. Without that file the AI answers by itself.
pub fn load(data: &Path) {
    if let Ok(text) = std::fs::read_to_string(data.join("dictionary.txt")) {
        let _ = LOADED.set(Dictionary::new(text));
    }
}

/// The meaning, when `message` asks for nothing but the meaning of a word.
pub fn answer(message: &str) -> Option<String> {
    LOADED.get()?.answer(message)
}

struct Dictionary {
    /// Lines of: word, kind, meaning, example, second meaning.
    text: String,
    /// Where the line of each word is, in small letters. The usual kind of word comes first.
    lines: HashMap<String, (usize, usize)>,
    nouns: HashMap<String, (usize, usize)>,
}

/// "What is the weather?" is small talk and not about the word.
const TALK: &[&str] = &[
    "it", "that", "this", "he", "she", "they", "you", "i", "we", "up", "time", "date", "today", "tomorrow", "matter",
    "problem", "news", "weather", "name", "plan", "wizard", "wrong", "new", "next", "file", "document", "text", "all", "so",
    "happening", "life", "cooking", "good",
];

/// Words that are asked for with "the". "What's the rush?" is small talk.
const WITH_THE: &[&str] = &[
    "sun", "moon", "earth", "sky", "universe", "internet", "ocean", "sea", "heart", "brain", "equator", "atmosphere",
    "solar system", "milky way", "stock market", "renaissance", "constitution", "alphabet",
];

impl Dictionary {
    fn new(text: String) -> Self {
        let (mut lines, mut nouns) = (HashMap::new(), HashMap::new());
        let mut start = 0;
        for line in text.split_inclusive('\n') {
            if let Some((word, rest)) = line.split_once('\t') {
                let at = (start, start + line.trim_end_matches(['\r', '\n']).len());
                lines.entry(word.to_lowercase()).or_insert(at);
                if rest.starts_with("noun\t") {
                    nouns.entry(word.to_lowercase()).or_insert(at);
                }
            }
            start += line.len();
        }
        Self { text, lines, nouns }
    }

    fn find(&self, word: &str, noun: bool) -> Option<Vec<&str>> {
        let one = |ending: &str, new: &str| word.strip_suffix(ending).map(|w| format!("{w}{new}"));
        let forms = [Some(word.to_string()), one("s", ""), one("es", ""), one("ies", "y"), one("ves", "f")];
        let lines = if noun { &self.nouns } else { &self.lines };
        let &(a, b) = forms.iter().flatten().filter(|w| w.len() > 1).find_map(|w| lines.get(w))?;
        Some(self.text[a..b].split('\t').collect())
    }

    fn answer(&self, message: &str) -> Option<String> {
        let low = message.to_lowercase().replace('\u{2019}', "'").replace(['"', '\u{201c}', '\u{201d}'], "");
        let mut q = low.trim().trim_end_matches(['?', '!', '.', ' ']);
        for polite in ["hey ", "hi ", "ok ", "please ", "can you ", "could you ", "do you know ", "tell me ", "please "] {
            q = q.strip_prefix(polite).unwrap_or(q);
        }
        let q = q.strip_suffix(" please").unwrap_or(q).trim_end_matches(',');
        let between = |a: &str, b: &str| q.strip_prefix(a)?.strip_suffix(b);
        let asked = between("what does ", " mean")
            .or_else(|| between("what do ", " mean"))
            .or_else(|| between("what ", " means"))
            .or_else(|| between("explain what ", " means"))
            .or_else(|| between("what is ", " mean")) // Not correct English, but clear.
            .or_else(|| between("what's ", " mean"))
            .or_else(|| between("what ", " mean"))
            .or_else(|| between("define ", ""))
            .or_else(|| ["meaning of ", "definition of "].iter().find_map(|m| q.split_once(m).map(|(_, w)| w)));
        // Less clear: "What is gravity?", but also "What is wrong?"
        let maybe = between("explain what ", " is")
            .or_else(|| between("explain ", ""))
            .or_else(|| ["what is ", "what's ", "what are ", "whats "].iter().find_map(|s| between(s, "")));
        let clear = asked.is_some();
        let mut word = asked.or(maybe)?.trim().trim_matches('\'');
        for small in ["the word ", "the term ", "a ", "an "] {
            word = word.strip_prefix(small).unwrap_or(word);
        }
        word = word.strip_prefix("the ").filter(|w| WITH_THE.contains(w)).unwrap_or(word);
        if TALK.contains(&word) || words(word).count() > 4 {
            return None;
        }
        let Some(line) = self.find(word, !clear) else {
            let simple = clear && word.len() > 1 && word.chars().all(|c| c.is_ascii_alphabetic());
            return simple.then(|| "I couldn't find that word in my dictionary.".to_string());
        };
        let [word, kind, meaning, example, second] = line[..] else { return None };
        let mut c = word.chars();
        let word: String = c.next()?.to_uppercase().chain(c).collect();
        let example = if example.is_empty() { String::new() } else { format!(" For example: \"{example}\"") };
        let second = if second.is_empty() { String::new() } else { format!(" It can also mean: {second}.") };
        Some(format!("{word} ({kind}): {meaning}.{example}{second}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explains_words() {
        let d = Dictionary::new(
            "# note\nblack hole\tnoun\ta region of space\t\t\ngravity\tnoun\tthe force of attraction\tthe less the gravity\t\n\
             happy\tadjective\tfeeling joy\t\t\nberry\tnoun\ta small fruit\t\t\nmarch\tverb\tto walk\t\t\nmarch\tnoun\ta walk\t\t\n\
             weather\tnoun\tsun and rain\t\t\nrush\tnoun\ta hurry\t\t\nsun\tnoun\ta star\t\tany star\nhappening\tnoun\tan event\t\t\n"
                .into(),
        );
        for (q, a) in [
            ("What is gravity?", "Gravity (noun): the force of attraction. For example: \"the less the gravity\""),
            ("what does \"happy\" mean", "Happy (adjective): feeling joy."),
            ("Define black hole.", "Black hole (noun): a region of space."),
            ("What's a black hole?", "Black hole (noun): a region of space."),
            ("Can you tell me the meaning of berries?", "Berry (noun): a small fruit."),
            ("Do you know what march means?", "March (verb): to walk."),
            ("What is a march?", "March (noun): a walk."),
            ("Can you explain what a berry is?", "Berry (noun): a small fruit."),
            ("What is the sun?", "Sun (noun): a star. It can also mean: any star."),
            ("What does blorf mean?", "I couldn't find that word in my dictionary."),
        ] {
            assert_eq!(d.answer(q).as_deref(), Some(a), "{q}");
        }
        for q in ["What is the weather like?", "What's the weather?", "What is happy?", "What is your name?", "What's happening?", "What's the rush?", "What does that mean?",
            "What are you doing?", "What do you do for fun?", "What do you mean?", "gravity", "What is blorf?", "How are you?", ""] {
            assert_eq!(d.answer(q), None, "{q}");
        }
    }
}
