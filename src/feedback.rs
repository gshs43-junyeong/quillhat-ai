//! Ratings of answers in `data/feedback.jsonl`, and example answers in `data/lessons.jsonl`.
//! `reinforce` uses both. Neither file is part of this repository.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rating {
    #[serde(default)]
    pub name: Option<String>,
    /// The part of an uploaded file that the AI saw.
    #[serde(default)]
    pub source: Option<String>,
    /// Alternating messages, the human first and last.
    pub messages: Vec<String>,
    pub answer: String,
    /// None takes an earlier rating back.
    pub good: Option<bool>,
}

/// All ratings that still count. The last one for the same answer wins.
pub fn load(path: &Path) -> Vec<Rating> {
    let text = fs::read_to_string(path).unwrap_or_default();
    let mut all: Vec<Rating> = vec![];
    for r in text.lines().filter_map(|l| serde_json::from_str::<Rating>(l).ok()) {
        all.retain(|o| (&o.messages, &o.source, &o.answer) != (&r.messages, &r.source, &r.answer));
        all.push(r);
    }
    all.retain(|r| r.good.is_some());
    all
}

/// A question with a good and a bad answer, from `data/lessons.jsonl`.
#[derive(Clone, Debug, Deserialize)]
pub struct Lesson {
    pub kind: String,
    /// Only for testing, never for learning.
    pub test: bool,
    pub messages: Vec<String>,
    pub chosen: String,
    pub rejected: String,
}

pub fn lessons(path: &Path) -> Vec<Lesson> {
    let text = fs::read_to_string(path).unwrap_or_default();
    text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result};
    use std::fs::OpenOptions;
    use std::io::Write;

    fn add(path: &Path, r: &Rating) -> Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok(file.write_all(format!("{}\n", serde_json::to_string(r)?).as_bytes())?)
    }

    #[test]
    fn the_last_rating_counts() {
        let path = std::env::temp_dir().join(format!("chat-ai-feedback-{}.jsonl", std::process::id()));
        let _ = fs::remove_file(&path);
        assert!(load(&path).is_empty());
        let rate = |answer: &str, good| {
            let r = Rating { name: None, source: None, messages: vec!["Hi".into()], answer: answer.into(), good };
            add(&path, &r).unwrap();
        };
        rate("Hello!", Some(true));
        rate("Bye.", Some(true));
        rate("Hello!", Some(false));
        rate("Bye.", None);
        let all = load(&path);
        assert_eq!((all.len(), all[0].answer.as_str(), all[0].good), (1, "Hello!", Some(false)));
        fs::remove_file(&path).unwrap();
    }
}
