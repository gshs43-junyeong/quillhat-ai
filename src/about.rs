//! Questions about the AI itself: its name, model, version and size. The program answers them from
//! the model's folder name and config, because the AI only learned "Wizard" and cannot know its
//! own version or size.

use crate::model::Config;

/// "wizard-v1.0-flash" -> "Wizard v1.0 flash"
pub fn label(id: &str) -> String {
    let s = id.replace(['-', '_'], " ");
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

const NAME: &[&str] = &[
    "your name", "who are you", "what are you called", "what should i call you", "what do i call you",
    "introduce yourself", "tell me about yourself",
];
const MODEL: &[&str] = &[
    "your model", "model are you", "model is this", "what ai model", "which ai model", "what language model",
    "which language model", "what model do you use", "which model do you use", "what kind of model",
    "what type of model", "what model you are", "which model you are", "your version", "version are you",
    "version is this", "what ai are you", "which ai are you",
];
const OTHER_AI: &[&str] = &[
    "are you chatgpt", "are you gpt", "are you claude", "are you gemini", "are you llama", "are you siri",
    "are you alexa", "are you copilot",
];
const SPECS: &[&str] = &[
    "your specs", "your spec", "your specifications", "your architecture", "your size", "how big are you",
    "how large are you", "how small are you", "how big is this model", "how big is your model",
];
const PARAMS: &[&str] = &["how many parameters", "parameter count", "your parameters", "parameters do you have"];
const LAYERS: &[&str] = &["how many layers", "your layers", "layers do you have"];
const CONTEXT: &[&str] = &[
    "context window", "context length", "context size", "how many tokens can you", "your context",
];
const VOCAB: &[&str] = &["vocabulary size", "your vocabulary", "how many tokens do you know", "how many word pieces"];

/// Lower case, plain apostrophes, no other punctuation, one space between words, a space at both ends.
fn plain(text: &str) -> String {
    let t: String = text
        .to_lowercase()
        .chars()
        .map(|c| match c {
            '\u{2019}' | '\u{2018}' => '\'',
            c if c.is_alphanumeric() || c == '\'' => c,
            _ => ' ',
        })
        .collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn has(text: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|p| text.contains(&format!(" {p} ")))
}

/// 8192 -> "8,192"
fn grouped(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// 17301504 -> "about 17.3 million"
fn millions(n: usize) -> String {
    format!("about {:.1} million", n as f64 / 1e6)
}

/// The answer to a question about the AI itself, or None for any other message.
pub fn answer(question: &str, label: &str, cfg: &Config) -> Option<String> {
    let q = plain(question);
    let q = q.replace(" what's ", " what is ").replace(" who's ", " who is ");
    let params = cfg.param_count();
    let parts = [has(&q, PARAMS), has(&q, LAYERS), has(&q, CONTEXT), has(&q, VOCAB)];
    let specs = format!(
        "I'm {label}: {} parameters ({}), {} layers {} wide with {} attention heads, a context of {} tokens and {} word pieces.",
        millions(params),
        grouped(params),
        cfg.layers,
        cfg.dim,
        cfg.heads,
        grouped(cfg.ctx),
        grouped(cfg.vocab)
    );
    if has(&q, SPECS) || parts.iter().filter(|p| **p).count() > 1 {
        return Some(specs);
    }
    if parts[0] {
        return Some(format!("I have {} parameters ({}).", millions(params), grouped(params)));
    }
    if parts[1] {
        return Some(format!("I have {} layers, each {} wide with {} attention heads.", cfg.layers, cfg.dim, cfg.heads));
    }
    if parts[2] {
        return Some(format!("I can read the last {} tokens (word pieces) of our chat at once.", grouped(cfg.ctx)));
    }
    if parts[3] {
        return Some(format!("I know {} word pieces (tokens).", grouped(cfg.vocab)));
    }
    if has(&q, OTHER_AI) {
        return Some(format!("No, I'm {label}, a small chat AI."));
    }
    if has(&q, MODEL) {
        return Some(format!("I'm {label}, a small chat AI with {} parameters.", millions(params)));
    }
    if has(&q, NAME) {
        return Some(format!("I'm {label}, a small chat AI."));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash() -> Config {
        Config { vocab: 8192, ctx: 512, dim: 384, layers: 8, heads: 6, hidden: 1024 }
    }

    fn ask(q: &str) -> Option<String> {
        answer(q, "Wizard v1.1 flash", &flash())
    }

    #[test]
    fn labels_come_from_folder_names() {
        assert_eq!(label("wizard-v1.2-sage"), "Wizard v1.2 sage");
    }

    #[test]
    fn questions_about_the_ai_get_its_real_name_and_size() {
        for q in ["What is your model?", "what's your model", "Which model are you?", "What version are you?", "what ai are you"] {
            assert_eq!(ask(q).as_deref(), Some("I'm Wizard v1.1 flash, a small chat AI with about 17.3 million parameters."), "{q}");
        }
        for q in ["What's your name?", "who are you", "Who\u{2019}s this? Who are you?", "Tell me about yourself."] {
            assert_eq!(ask(q).as_deref(), Some("I'm Wizard v1.1 flash, a small chat AI."), "{q}");
        }
        assert_eq!(ask("Are you ChatGPT?").as_deref(), Some("No, I'm Wizard v1.1 flash, a small chat AI."));
        assert_eq!(ask("How many parameters do you have?").as_deref(), Some("I have about 17.3 million parameters (17,301,504)."));
        assert_eq!(ask("how many layers?").as_deref(), Some("I have 8 layers, each 384 wide with 6 attention heads."));
        assert_eq!(ask("What is your context window?").as_deref(), Some("I can read the last 512 tokens (word pieces) of our chat at once."));
        let specs = "I'm Wizard v1.1 flash: about 17.3 million parameters (17,301,504), 8 layers 384 wide with 6 attention heads, a context of 512 tokens and 8,192 word pieces.";
        assert_eq!(ask("What are your specs?").as_deref(), Some(specs));
        assert_eq!(ask("How many layers and parameters do you have?").as_deref(), Some(specs));
    }

    #[test]
    fn other_messages_are_left_to_the_ai() {
        for q in [
            "What model of car do you like?", "I love my new phone model.", "What's your favorite color?",
            "Who is your best friend?", "Do you remember my name?", "What is my name?", "Are you happy?",
            "Tell me about your day.", "The new version of the game is out.",
        ] {
            assert_eq!(ask(q), None, "{q}");
        }
    }
}
