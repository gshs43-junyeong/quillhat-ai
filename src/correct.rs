//! Corrections of what the AI said: "No, I said Monday." The AI knows that it should say sorry, but
//! often repeats a wrong word, so the program answers the clear cases.

const DENIALS: &[&str] = &[
    "no", "nope", "wait", "wrong", "actually", "that's wrong", "that is wrong", "you're wrong", "you are wrong", "that's not right",
    "you got it wrong", "you got that wrong", "that's not what i said",
];
/// What follows "it's" when nothing is corrected: "No, it's fine."
const NOTHING: &[&str] = &["ok", "okay", "fine", "good", "great", "alright", "nothing", "not", "no", "yes", "true", "false", "wrong", "right", "because", "just", "so", "too"];
const PERSONAL: &[&str] = &["i", "i'm", "me", "my", "mine", "you", "you're", "your", "yours", "we", "our", "us", "that", "this", "what"];

const SAID: &str = "Sorry, my mistake! You said";

/// Whether the program should give `answer`, a correction of the AI. `earlier` is the person's message
/// before it, `said` is the AI's reply to that. When the person asked something and the AI answered,
/// "No, it's Osaka." is about a fact, and the person can be wrong too, so the AI decides. What the
/// person said about themselves ("No, I said pancakes.") stays the program's, and so does an answer
/// that the AI did not know.
pub fn fits(answer: &str, earlier: &str, said: Option<&str>) -> bool {
    answer.starts_with(SAID) || !asks(earlier) || said.is_none_or(unsure)
}

fn asks(text: &str) -> bool {
    const WORDS: &[&str] = &["what", "what's", "who", "who's", "where", "when", "which", "why", "how", "is", "are", "was", "were", "do", "does", "did", "can", "name", "tell"];
    let t = text.trim().replace('\u{2019}', "'").to_lowercase();
    t.ends_with('?') || t.split_whitespace().next().is_some_and(|w| WORDS.contains(&w.trim_end_matches([',', ':'])))
}

fn unsure(text: &str) -> bool {
    let t = text.replace('\u{2019}', "'").to_lowercase();
    ["don't know", "not sure", "no idea", "can't tell", "what do you think", "what is it", "what's the answer"].iter().any(|s| t.contains(s))
}

/// `text` without `start`, when a word ends there. Upper and lower case are the same.
fn after<'a>(text: &'a str, start: &str) -> Option<&'a str> {
    let head = text.get(..start.len())?;
    let rest = &text[start.len()..];
    let ends = !rest.starts_with(|c: char| c.is_alphanumeric() || c == '\'');
    (head.eq_ignore_ascii_case(start) && ends).then(|| rest.trim_start_matches([' ', ',', '.', '!', ';', ':']))
}

/// The thing itself: a few words that mean the same when the AI says them.
fn thing(text: &str) -> Option<&str> {
    let t = text.trim().trim_end_matches(['.', '!', ',']).trim();
    let all: Vec<String> = t.split_whitespace().map(str::to_lowercase).collect();
    let fits = (1..=5).contains(&all.len()) && !t.contains(['.', '?', '!', ',', ';', '"']);
    (fits && !NOTHING.contains(&all[0].as_str()) && !all.iter().any(|w| PERSONAL.contains(&w.as_str()))).then_some(t)
}

/// The first part of "Monday, not Tuesday".
fn before_not(text: &str) -> Option<&str> {
    let low = text.to_ascii_lowercase(); // Keeps all byte positions.
    thing(&text[..low.find(", not ").or_else(|| low.find(" not "))?])
}

pub fn answer(message: &str) -> Option<String> {
    let message = message.replace('\u{2019}', "'");
    if message.contains('?') || message.len() > 120 {
        return None;
    }
    let mut rest = message.trim();
    let mut denied = false;
    while let Some(r) = DENIALS.iter().filter_map(|d| after(rest, d)).min_by_key(|r| r.len()) {
        (rest, denied) = (r, true);
    }
    if let Some(r) = after(rest, "i said") {
        let said = before_not(r).or_else(|| thing(r))?;
        return Some(format!("{SAID} {said}."));
    }
    if let Some(r) = after(rest, "the answer is") {
        return Some(format!("Thank you for telling me! The answer is {}.", thing(r)?));
    }
    let is = |r: &str| Some(format!("You're right, it's {}. Sorry about that!", thing(r)?));
    for start in ["it's", "it is", "it was"] {
        let Some(r) = after(rest, start) else { continue };
        if let Some(right) = before_not(r) {
            return is(right);
        }
        // "It's not a cat, it's a dog."
        if let Some((_, right)) = after(r, "not").and_then(|r| r.split_once([',', '.'])) {
            return is(after(right.trim(), "it's").or_else(|| after(right.trim(), "it is"))?);
        }
        return if denied { is(r) } else { None };
    }
    // "Not tennis. Golf!"
    let (wrong, right) = after(rest, "not")?.split_once(['.', ',', '!'])?;
    let right = right.trim();
    if wrong.split_whitespace().count() > 3 || right.split_whitespace().count() > 3 {
        return None;
    }
    // "Basketball" only has a capital letter because a sentence begins there.
    let small = wrong.starts_with(char::is_lowercase) && right.is_ascii() && !right.is_empty();
    if small { is(&(right[..1].to_lowercase() + &right[1..])) } else { is(right) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_the_right_thing() {
        for (m, a) in [
            ("No, I said pancakes.", "Sorry, my mistake! You said pancakes."),
            ("That's wrong. I said a dentist.", "Sorry, my mistake! You said a dentist."),
            ("I said Monday, not Tuesday.", "Sorry, my mistake! You said Monday."),
            ("No, it\u{2019}s New Delhi.", "You're right, it's New Delhi. Sorry about that!"),
            ("You got it wrong. It's a cat, not a dog.", "You're right, it's a cat. Sorry about that!"),
            ("It's not a cat, it's a dog.", "You're right, it's a dog. Sorry about that!"),
            ("Not hockey. Basketball!", "You're right, it's basketball. Sorry about that!"),
            ("Not Monday, Tuesday.", "You're right, it's Tuesday. Sorry about that!"),
            ("the answer is Paris", "Thank you for telling me! The answer is Paris."),
        ] {
            assert_eq!(answer(m).as_deref(), Some(a), "{m}");
        }
    }

    #[test]
    fn leaves_the_rest_to_the_ai() {
        for m in [
            "No, it's fine.", "It's cold outside.", "No, it's not.", "I said no.", "I said that you are nice.", "Not really.", "Not today, thanks for asking me.",
            "No.", "No, I don't like it.", "It's Monday.", "No, it's my birthday.", "Is it Monday, not Tuesday?", "", "No, thank you.", "not bad", "Nothing much.",
            "Actually, I like it.", "Now I said it all and it was not good at all for me.",
        ] {
            assert_eq!(answer(m), None, "{m}");
        }
    }

    #[test]
    fn leaves_a_fact_to_the_ai_after_it_answered() {
        let fits = |m: &str, earlier: &str, said: &str| fits(&answer(m).unwrap(), earlier, Some(said));
        // The person can be wrong about a fact.
        assert!(!fits("No, it's Osaka.", "What is the capital of Japan?", "The capital of Japan is Tokyo."));
        assert!(!fits("Wrong, it's 11.", "what is 9 plus 1", "9 plus 1 is 10."));
        assert!(!fits("the answer is Paris", "Trivia time! What is the capital of France?", "It's Lyon."));
        // What the person said about themselves, and an answer that the AI did not know.
        assert!(fits("No, I said pancakes.", "What should I eat?", "How about pizza?"));
        assert!(fits("That's wrong. It's New Delhi.", "What is the capital of India?", "I don't know. What is it?"));
        assert!(fits("Not hockey. Basketball!", "I watched a game today.", "Nice! Do you like hockey?"));
        assert!(fits("No, it's Tuesday.", "The test is on Tuesday.", "Good luck on Monday!"));
    }
}
