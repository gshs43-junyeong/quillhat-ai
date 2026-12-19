//! Finding and replacing people's names.

use crate::tokenizer::NAME_MARK;

/// Words that follow "I'm" with a capital letter but are not names.
const NOT_NAMES: &[&str] = &[
    "American", "Canadian", "Christian", "Catholic", "Muslim", "Jewish", "Buddhist", "British", "English", "Irish",
    "Italian", "Mexican", "German", "French", "Korean", "Chinese", "Japanese", "Indian", "Australian", "African",
    "Asian", "Hispanic", "Spanish", "Russian", "Vegan", "Republican", "Democrat", "OK", "Ok", "Okay", "Sorry", "Good",
    "Fine", "Great", "A", "The", "I", "Not", "Just", "User", "From", "In", "Happy", "Sad", "Tired", "Wizard",
];

pub fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty())
}

/// The parts of a full name that are worth looking for: "Ann Lee" -> ["Ann Lee", "Ann", "Lee"].
pub fn parts(full: &str) -> Vec<&str> {
    let mut p = vec![];
    if full.contains(' ') {
        p.push(full);
    }
    p.extend(full.split_whitespace().filter(|n| n.chars().count() > 2 && n.starts_with(char::is_uppercase)));
    p
}

/// Replaces `word` where it stands alone, so "Ann" does not change "Anna".
pub fn replace_word(text: &str, word: &str, with: &str) -> String {
    if word.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut end = 0;
    for (i, m) in text.match_indices(word) {
        let before = text[..i].chars().next_back().is_some_and(char::is_alphanumeric);
        let after = text[i + m.len()..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
        if !before && !after {
            out.push_str(&text[end..i]);
            out.push_str(with);
            end = i + m.len();
        }
    }
    out + &text[end..]
}

/// Replaces each of `names` by the name mark.
pub fn mark(text: &str, names: &[&str]) -> String {
    let m = NAME_MARK.to_string();
    names.iter().fold(text.to_string(), |s, n| replace_word(&s, n, &m)).replace(&format!("{m} {m}"), &m)
}

/// The name in "Hi, I'm Sarah." Only clear cases count.
pub fn introduced(text: &str) -> Option<String> {
    for intro in ["name is ", "name's ", "I'm ", "I am "] {
        for (i, _) in text.match_indices(intro) {
            let rest = &text[i + intro.len()..];
            let end = rest.find(|c: char| !c.is_alphabetic()).unwrap_or(rest.len());
            let (word, after) = rest.split_at(end);
            let clear = intro.starts_with("name") || after.is_empty() || after.starts_with(['.', ',', '!']);
            if clear && word.chars().count() > 1 && word.starts_with(|c: char| c.is_uppercase() || !c.is_ascii()) && !NOT_NAMES.contains(&word) {
                return Some(word.to_string());
            }
        }
    }
    None
}

/// The name that a person gives in the chat: "my name is tom", "Call me Tom", "I'm Tom."
pub fn stated(text: &str) -> Option<String> {
    let low = text.to_ascii_lowercase(); // Keeps all byte positions.
    for intro in ["my name is ", "my name's ", "call me ", "제 이름은 ", "내 이름은 "] {
        let Some(i) = low.find(intro) else { continue };
        let rest = &text[i + intro.len()..];
        let word: String = rest.chars().take_while(|c| c.is_alphabetic()).take(20).collect();
        let no = ["later", "back", "when", "if", "a", "at", "the", "tomorrow", "maybe", "not", "on", "in", "what"];
        let mut c = word.chars();
        if let Some(first) = c.next().filter(|_| !no.contains(&word.to_lowercase().as_str())) {
            return Some(first.to_uppercase().chain(c).collect());
        }
    }
    introduced(text)
}

/// The answer to "What is my name?" and "What is your name?". The AI itself often mixes them up.
pub fn answer(question: &str, name: Option<&str>) -> Option<String> {
    let low = question.to_lowercase().replace(['\'', '’'], "");
    let extra = ["hey", "hi", "hello", "ok", "okay", "so", "and", "now", "wizard", "please", "again", "then", "still"];
    let plain: Vec<&str> = words(&low).filter(|w| !extra.contains(w)).collect();
    let asked = [
        "what is my name", "whats my name", "what was my name", "who am i", "say my name", "tell me my name",
        "do you know my name", "do you remember my name", "can you tell me my name", "can you say my name",
        "do you know what my name is", "do you remember what my name is", "do you know who i am",
    ];
    let plain = plain.join(" ");
    if ["what is your name", "whats your name", "who are you", "do you have a name", "can you tell me your name", "tell me your name"].contains(&plain.as_str()) {
        return Some("I'm Wizard, a small chat AI.".to_string());
    }
    asked.contains(&plain.as_str()).then(|| match name {
        Some(n) => format!("Your name is {n}."),
        None => "I don't know your name yet. You can tell me like this: My name is Tom.".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_the_name_of_the_human() {
        for q in ["What is my name?", "what's my name", "Hey Wizard, do you remember my name?", "So, who am I?"] {
            assert_eq!(answer(q, Some("Mina")).as_deref(), Some("Your name is Mina."), "{q}");
            assert!(answer(q, None).unwrap().starts_with("I don't know your name yet."), "{q}");
        }
        for q in ["What is your name?", "Hi! Who are you?"] {
            assert_eq!(answer(q, None).as_deref(), Some("I'm Wizard, a small chat AI."), "{q}");
        }
        for q in ["My name is Tom.", "What is your dog's name?", "Who are you talking to?", "What is my dog's name?", "Who am I talking to?"] {
            assert_eq!(answer(q, Some("Mina")), None, "{q}");
        }
    }

    #[test]
    fn whole_words_only() {
        assert_eq!(replace_word("Ann and Anna, Ann's", "Ann", "X"), "X and Anna, X's");
        assert_eq!(mark("Ann Lee, hi Ann", &parts("Ann Lee")), format!("{NAME_MARK}, hi {NAME_MARK}"));
    }

    #[test]
    fn finds_stated_names() {
        let f = |s: &str| stated(s);
        assert_eq!(f("hi, my name is tom and I like tea").as_deref(), Some("Tom"));
        assert_eq!(f("Call me 정준!").as_deref(), Some("정준"));
        assert_eq!(f("Hello, I'm Sarah.").as_deref(), Some("Sarah"));
        for s in ["I'm Korean.", "Call me later", "I'm happy.", "What is my name?", "I'm Going to work"] {
            assert_eq!(f(s), None, "{s}");
        }
    }
}
