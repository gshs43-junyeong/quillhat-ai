//! Writing: conversations in which the AI tells a short story or makes a sentence, made from a
//! collection of simple stories.

use crate::data::{Chat, clean, is_plain};
use crate::file::sentences;
use crate::names::words;
use rand::prelude::*;
use rand::rngs::StdRng;
use std::collections::HashMap;

/// A story may be this long, in tokens. Other answers are shorter.
pub const LONGEST: usize = 260;

/// Whether `message` asks for a text that is longer than a normal answer.
pub fn is_request(message: &str) -> bool {
    let all: Vec<String> = words(message).map(str::to_lowercase).collect();
    let has = |list: &[&str]| all.iter().any(|w| list.contains(&w.as_str()));
    has(&["story", "stories", "tale"]) && has(&["write", "tell", "make", "create", "hear", "give", "want", "another", "more"])
}

/// Whether `message` asks for a story or a sentence. The AI only learned to write at the start of a
/// conversation, so it does not see the earlier messages then.
pub fn stands_alone(message: &str) -> bool {
    let all: Vec<String> = words(message).map(str::to_lowercase).collect();
    let has = |list: &[&str]| all.iter().any(|w| list.contains(&w.as_str()));
    is_request(message) || has(&["sentence", "sentences"]) && has(&["write", "make", "use", "give"])
}

const ANY: &[&str] = &[
    "Tell me a story.", "Tell me a short story.", "Write a story.", "Write a short story.", "Can you tell me a story?",
    "Can you write a short story for me?", "I want to hear a story.", "Tell me a bedtime story, please.", "Make up a story.",
    "Write me a story.", "tell me a story", "Could you write a story?",
];
const ABOUT: &[&str] = &[
    "Tell me a story about {}.", "Write a story about {}.", "Write a short story about {}.", "Can you write a story about {}?",
    "Can you tell me a story about {}?", "Make up a story about {}.", "I want to hear a story about {}.",
    "Please write a short story about {}.", "write a story about {}", "tell me a story about {}",
];
const SENTENCE: &[&str] = &[
    "Write a sentence with the word \"{}\".", "Use the word \"{}\" in a sentence.", "Make a sentence with \"{}\".",
    "Can you write a sentence with the word {}?", "Give me an example sentence with {}.", "write a sentence with {}",
];
/// Frequent words of children's stories that are not what a story is about.
const NOT_TOPICS: &[&str] = &[
    "day", "time", "end", "way", "lot", "thing", "things", "one", "other", "others", "next", "first", "last", "best", "same",
    "big", "small", "little", "new", "old", "red", "blue", "green", "good", "bad", "nice", "happy", "sad", "pretty", "whole",
    "very", "long", "tall", "special", "great", "loud", "soft", "hard", "hot", "cold", "top", "side", "name", "idea", "place",
    "mom", "dad", "mommy", "daddy", "mother", "father", "friend", "friends", "hand", "hands", "head", "eyes", "face", "home",
    "fun", "smile", "hug", "moral", "story", "voice", "mum", "brown", "yellow", "black", "white", "pink", "shiny", "bright",
    "kind", "brave", "scary", "funny", "beautiful", "colorful", "two", "three", "few", "more", "bit", "back", "right", "girl", "boy",
];

/// What a story is about: the word that most often follows "the", "a", "his" and so on.
fn topic(story: &str) -> Option<String> {
    let all: Vec<&str> = words(story).collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for w in all.windows(2) {
        let before = ["a", "an", "the", "his", "her", "their"].contains(&w[0].to_lowercase().as_str());
        if before && w[1].len() > 2 && w[1].chars().all(|c| c.is_ascii_lowercase()) && !NOT_TOPICS.contains(&w[1]) {
            *counts.entry(w[1]).or_insert(0) += 1;
        }
    }
    let (w, n) = counts.into_iter().max_by_key(|(w, n)| (*n, *w))?;
    (n >= 3).then(|| w.to_string())
}

fn with_article(word: &str) -> String {
    match word {
        w if w.ends_with('s') && !w.ends_with("ss") => w.to_string(),
        w if w.starts_with(['a', 'e', 'i', 'o', 'u']) => format!("an {w}"),
        w => format!("a {w}"),
    }
}

pub fn make_chats(text: &str, rng: &mut StdRng) -> Vec<Chat> {
    let chat = |question: String, answer: String| Chat { turns: vec![question, answer], file: None, named: false };
    let mut chats = vec![];
    for story in text.split("<|endoftext|>").map(clean) {
        if !(200..=800).contains(&story.len()) || !is_plain(&story) || !story.ends_with(['.', '!', '"']) {
            continue;
        }
        let about = topic(&story);
        if let Some(t) = about.as_ref().filter(|_| rng.random_bool(0.4)) {
            let fits = |s: &String| (20..120).contains(&s.len()) && !s.contains('"') && words(s).any(|w| w == t) && s.ends_with('.');
            if let Some(s) = sentences(&story).into_iter().filter(fits).choose(rng) {
                chats.push(chat(SENTENCE.choose(rng).unwrap().replace("{}", t), s));
            }
        }
        let question = match about {
            Some(t) if rng.random_bool(0.8) => ABOUT.choose(rng).unwrap().replace("{}", &with_article(&t)),
            _ => ANY.choose(rng).unwrap().to_string(),
        };
        chats.push(chat(question, story));
    }
    chats
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    const STORY: &str = "Once upon a time, Tom lost his ball. He looked for the ball in the park. A dog found the ball and \
        ran to Tom. Tom was so happy that he gave the dog a hug. He put the ball in his bag and they went home to eat.";

    #[test]
    fn makes_requests_for_stories() {
        assert_eq!(topic(STORY).as_deref(), Some("ball"));
        let text = [STORY; 40].join("\n<|endoftext|>\n") + "<|endoftext|>Too short.";
        let chats = make_chats(&text, &mut StdRng::seed_from_u64(1));
        let stories = chats.iter().filter(|c| c.turns[1] == STORY).count();
        assert!(stories == 40 && chats.len() > 45);
        for c in &chats {
            let story = c.turns[1] == STORY;
            assert_eq!(is_request(&c.turns[0]), story, "{}", c.turns[0]);
            assert!(stands_alone(&c.turns[0]), "{}", c.turns[0]);
            assert!(story || c.turns[0].contains("ball") && c.turns[1].contains("ball"));
        }
        assert!(!stands_alone("I had a long day.") && !is_request("I read a story today.") && !is_request("Tell me a joke."));
    }
}
