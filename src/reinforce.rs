//! Reinforcement learning: the model answers the same question several times, every answer gets a
//! reward, and answers that are better than the others become more likely.
//!
//! The rewards come from fixed rules and from a frozen copy of the model (see `judge`), and from
//! the ratings of the user. Lessons are pairs of a good and a bad answer: the good one becomes
//! likelier than the bad one (this is like DPO, with some plain learning of the good answer).
//! Normal training text is mixed in, so that the model does not forget its English. The model on disk only changes when a test shows that it became better.

use crate::chat::{Quotes, Session, sure_answer};
use crate::data::{Batches, Question, clean};
use crate::feedback::{self, Lesson, Rating};
use crate::file::{self, Document, MISSING, QUOTE, SHORT};
use crate::model::{Cache, Model};
use crate::names::{mark, words};
use crate::tokenizer::{BOT, END, FILE, NAME, NAME_MARK, Tokenizer, USER};
use crate::train::{self, AdamW, minutes};
use anyhow::{Result, bail, ensure};
use candle_core::{Device, Tensor};
use rand::prelude::*;
use rand::rngs::StdRng;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub struct Options {
    pub data: PathBuf,
    pub from: PathBuf,
    pub out: PathBuf,
    pub minutes: f64,
    pub lr: f64,
    /// The kind that half of the lessons are of.
    pub focus: Option<String>,
    /// The share of the time that the GPU works (1 = always). After every step the program rests, so
    /// that a big model does not make the Mac slow to use. --minutes counts only the working time.
    pub pace: f64,
}

/// Tokens per row in a step. Every model can look back at least 384.
const WIDTH: usize = 320;
const LONGEST_PROMPT: usize = 240;
const LONGEST_ANSWER: usize = WIDTH - LONGEST_PROMPT;
/// Questions per step, and answers to each of them.
const QUESTIONS: usize = 2;
const ANSWERS: usize = 8;
/// Rows of normal training text, and rated answers, per step.
const TEXT_ROWS: usize = 4;
const RATED_ROWS: usize = 2;
/// Questions of the test, which are never used for learning.
const TEST_QUESTIONS: usize = 60;
/// How strongly the answers are held to what the model said before.
const KEEP: f32 = 0.15;
/// After a test that is not better, the model learns at half the speed, but never slower than this
/// part of the first speed. Without it, five bad tests in a row left 1/128 and the rest of the time
/// did almost nothing (2026-12-27).
const SLOWEST: f64 = 1.0 / 8.0;
/// Limits for a version that gets saved: the test loss may rise by this much, and the reward may
/// fall by this much while the model learns the user's ratings.
const MAX_FORGET: f32 = 0.1;
const MAX_WORSE: f32 = 0.02;
/// New lessons shake the model more, and count much more in the test.
const MAX_WORSE_LESSONS: f32 = 0.06;
/// The reward that fully learned ratings are worth in the test.
const RATED_VALUE: f32 = 0.1;
/// Lessons per step, how fast a lesson counts as learned, and what learned ones are worth in the test.
const LESSONS: usize = 6;
const LESSON_SPEED: f32 = 0.1;
const LESSON_VALUE: f32 = 0.3;

/// Rows of tokens, with a weight for each one that has to be predicted.
struct Rows {
    width: usize,
    x: Vec<u32>,
    y: Vec<u32>,
    w: Vec<f32>,
}

impl Rows {
    fn new(width: usize) -> Self {
        Self { width, x: vec![], y: vec![], w: vec![] }
    }

    /// Adds an answer, in which every token has the same `weight`.
    fn add(&mut self, prompt: &[u16], answer: &[u16], weight: f32) {
        let all: Vec<u32> = prompt.iter().chain(answer).map(|&t| t as u32).collect();
        let n = all.len() - 1;
        assert!(n <= self.width && !prompt.is_empty());
        let end = self.x.len() + self.width;
        self.x.extend(&all[..n]);
        self.y.extend(&all[1..]);
        self.w.extend((0..n).map(|i| if i + 1 >= prompt.len() { weight } else { 0.0 }));
        self.x.resize(end, END as u32);
        self.y.resize(end, END as u32);
        self.w.resize(end, 0.0);
    }

    fn tensors(&self, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let n = self.x.len();
        Ok((
            Tensor::from_slice(&self.x, (n / self.width, self.width), dev)?,
            Tensor::from_slice(&self.y, n, dev)?,
            Tensor::from_slice(&self.w, n, dev)?,
        ))
    }
}

/// The logarithm of the probability that `model` gives each (prompt, answer).
fn log_probs(model: &Model, pairs: &[(&[u16], &[u16])], dev: &Device) -> Result<Vec<f32>> {
    let longest = pairs.iter().map(|(p, a)| p.len() + a.len() - 1).max().unwrap_or(1);
    let mut rows = Rows::new(longest.next_multiple_of(32).min(WIDTH));
    pairs.iter().for_each(|(p, a)| rows.add(p, a, 1.0));
    let (x, y, _) = rows.tensors(dev)?;
    let losses = model.token_losses(&x, &y)?.to_vec1::<f32>()?;
    let sum = |(l, w): (&[f32], &[f32])| -l.iter().zip(w).map(|(l, w)| l * w).sum::<f32>();
    Ok(losses.chunks(rows.width).zip(rows.w.chunks(rows.width)).map(sum).collect())
}

struct Answer {
    /// Includes the token that ends the answer, if it came to an end.
    tokens: Vec<u16>,
    log_prob: f32,
}

impl Answer {
    fn ended(&self) -> bool {
        matches!(self.tokens.last(), Some(&END | &USER))
    }
}

/// Answers `prompt` several times at once. As in a real chat, a quotation from a file is always one
/// of its sentences, but otherwise the answers have exactly the probabilities of the model.
fn draw(model: &Model, prompt: &[u16], quotes: Option<&Quotes>, count: usize, rng: &mut StdRng, dev: &Device) -> Result<Vec<Answer>> {
    let mut all: Vec<Answer> = (0..count).map(|_| Answer { tokens: vec![], log_prob: 0.0 }).collect();
    let mut cache = Cache::default();
    let mut next: Vec<u32> = (0..count).flat_map(|_| prompt.iter().map(|&t| t as u32)).collect();
    for step in 0..LONGEST_ANSWER {
        let n = next.len() / count;
        let scores = model.forward(&Tensor::from_vec(next, (count, n), dev)?, Some(&mut cache))?;
        let scores = scores.reshape((count, n, model.cfg.vocab))?.narrow(1, n - 1, 1)?.squeeze(1)?.to_vec2::<f32>()?;
        next = vec![];
        for (a, mut z) in all.iter_mut().zip(scores) {
            if a.ended() {
                next.push(END as u32);
                continue;
            }
            // The probability before anything is ruled out, which is the one that learning changes.
            let likely = |z: &[f32], t: usize| {
                let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                z[t] - top - z.iter().map(|v| (v - top).exp()).sum::<f32>().ln()
            };
            let free = z.clone();
            for t in [BOT, FILE] {
                z[t as usize] = f32::NEG_INFINITY;
            }
            if prompt[0] != NAME {
                z[NAME as usize] = f32::NEG_INFINITY;
            }
            if step == 0 {
                z[END as usize] = f32::NEG_INFINITY;
                z[USER as usize] = f32::NEG_INFINITY;
            }
            if let Some(q) = quotes {
                q.restrict(&a.tokens, &mut z);
            }
            let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = z.iter().map(|v| (v - top).exp()).collect();
            let total: f32 = p.iter().sum();
            let mut left = rng.random::<f32>() * total;
            let mut t = p.iter().position(|v| *v == 1.0).unwrap_or(0);
            for (i, v) in p.iter().enumerate() {
                left -= v;
                if left < 0.0 {
                    t = i;
                    break;
                }
            }
            a.tokens.push(t as u16);
            a.log_prob += likely(&free, t);
            next.push(t as u32);
        }
        if all.iter().all(Answer::ended) {
            break;
        }
    }
    Ok(all)
}

fn is_about_file(answer: &str) -> bool {
    answer.starts_with(QUOTE) || answer.starts_with(SHORT) || answer == MISSING
}

/// How good an answer about a file is. `right` is the answer in the data.
fn judge_file(answer: &str, right: &str, passage: &str) -> f32 {
    if answer == right {
        return 1.0;
    }
    if answer == MISSING {
        return -0.3;
    }
    let quoted = [QUOTE, SHORT].iter().find_map(|i| answer.strip_prefix(i));
    match quoted.map(str::trim) {
        Some(q) if right != MISSING && right.ends_with(q) && !q.is_empty() => 0.8, // Only the other beginning.
        Some(q) if file::sentences(passage).iter().any(|s| s == q) => -0.1,
        _ => -0.7, // Invented, or not about the file at all.
    }
}

/// How good an answer in a normal conversation is.
///
/// `fits` and `fits_other` are the average log-probabilities per token that the frozen model gives
/// the answer after the real conversation and after a different one. An answer that would fit
/// anywhere, like "I don't know", gains little from the real one.
fn judge_chat(answer: &str, question: &str, fits: f32, fits_other: f32) -> f32 {
    if is_about_file(answer) {
        return -0.7;
    }
    let said: Vec<String> = words(answer).map(str::to_lowercase).collect();
    let asked: Vec<String> = words(question).map(str::to_lowercase).collect();
    let mut reward = (fits - fits_other).clamp(-0.5, 1.5) + 0.25 * fits.clamp(-5.0, 0.0) + 0.4;
    if said.len() < 3 {
        reward -= 0.4;
    }
    // Saying the same three words again, or repeating the question.
    let triples: Vec<&[String]> = said.windows(3).collect();
    let again = triples.iter().enumerate().filter(|(i, t)| triples[..*i].contains(t)).count();
    let parrot = triples.iter().filter(|t| asked.windows(3).any(|a| a == **t)).count();
    if !triples.is_empty() {
        reward -= (2.0 * again as f32 + parrot as f32) / triples.len() as f32;
    }
    reward
}

/// What the AI sees of a file, and the last message of the human.
fn read_prompt(tok: &Tokenizer, prompt: &[u16]) -> (String, String) {
    let text = |ids: &[u16]| tok.decode(ids, &NAME_MARK.to_string());
    let body = &prompt[..prompt.len() - 1]; // Without the final BOT.
    let passage = body.iter().position(|&t| t == FILE).map_or(String::new(), |i| {
        let end = body.iter().position(|&t| t == USER).unwrap_or(body.len());
        text(&body[i + 1..end])
    });
    let last = body.iter().rposition(|&t| t == USER).map_or(0, |i| i + 1);
    (passage, text(&body[last..]))
}

struct Judged {
    tokens: Vec<u16>,
    reward: f32,
    /// How far the model has moved away from the frozen one with this answer.
    moved: f32,
    /// For questions about a file: whether the answer is the right one.
    right: Option<bool>,
}

/// Lets `model` answer all questions and judges the answers.
fn try_answers(
    model: &Model,
    frozen: &Model,
    tok: &Tokenizer,
    questions: &[Question],
    rng: &mut StdRng,
    dev: &Device,
) -> Result<Vec<Vec<Judged>>> {
    let mut drawn = vec![];
    for q in questions {
        let (passage, _) = read_prompt(tok, &q.prompt);
        let quotes = (!passage.is_empty()).then(|| Quotes::new(tok, &passage));
        drawn.push(draw(model, &q.prompt, quotes.as_ref(), ANSWERS, rng, dev)?);
    }
    // Every answer after its own question, then after the question next to it.
    let pairs = |shift: usize| -> Vec<(&[u16], &[u16])> {
        let prompt = |i: usize| questions[(i + shift) % questions.len()].prompt.as_slice();
        drawn.iter().enumerate().flat_map(|(i, all)| all.iter().map(move |a| (prompt(i), a.tokens.as_slice()))).collect()
    };
    let own = log_probs(frozen, &pairs(0), dev)?;
    let other = log_probs(frozen, &pairs(1), dev)?;
    let mut scores = own.into_iter().zip(other);
    let mut out = vec![];
    for (q, all) in questions.iter().zip(&drawn) {
        let right = tok.decode(&q.answer, &NAME_MARK.to_string());
        let (passage, asked) = read_prompt(tok, &q.prompt);
        let mut judged = vec![];
        for a in all {
            let (own, other) = scores.next().expect("one score per answer");
            let n = a.tokens.len() as f32;
            let end = a.tokens.len() - a.ended() as usize;
            let text = tok.decode(&a.tokens[..end], &NAME_MARK.to_string());
            let mut reward = if is_about_file(&right) {
                judge_file(text.trim(), &right, &passage)
            } else {
                judge_chat(text.trim(), &asked, own / n, other / n)
            };
            if !a.ended() {
                reward -= 0.7; // It never came to an end.
            }
            judged.push(Judged {
                tokens: a.tokens.clone(),
                reward,
                moved: (a.log_prob - own) / n,
                right: is_about_file(&right).then(|| text.trim() == right),
            });
        }
        out.push(judged);
    }
    Ok(out)
}

/// A rated answer, ready for learning.
struct Rated {
    prompt: Vec<u16>,
    answer: Vec<u16>,
    /// 1 for a good answer, -1 for a bad one.
    sign: f32,
    /// What the frozen model thinks of it.
    before: f32,
}

impl Rated {
    fn new(r: Rating, tok: &Tokenizer) -> Option<Self> {
        let file = r.source.as_deref().map(Document::new);
        let earlier = r.messages.len().checked_sub(3).map(|i| r.messages[i].as_str());
        let said = r.messages.len().checked_sub(2).map(|i| r.messages[i].as_str());
        if sure_answer(r.messages.last()?, earlier, said, file.as_ref()).is_some() {
            return None; // That was the program, not the AI.
        }
        let names: Vec<&str> = r.name.iter().map(String::as_str).collect();
        let mut answer = tok.encode(&clean(&mark(&r.answer, &names)));
        answer.truncate(LONGEST_ANSWER);
        let sign = if r.good? { 1.0 } else { -1.0 };
        let session = Session { name: r.name, file: None, turns: r.messages, ..Session::default() };
        let prompt = session.prompt(tok, r.source.as_deref(), LONGEST_PROMPT);
        (!answer.is_empty() && prompt.len() <= LONGEST_PROMPT).then_some(Self { prompt, answer, sign, before: 0.0 })
    }
}

/// Above 0 when good answers became likelier and bad ones less likely, at most 1.
fn rated_gain(model: &Model, rated: &[Rated], dev: &Device) -> Result<f32> {
    let mut sum = 0.0;
    for part in rated.chunks(8) {
        let pairs: Vec<_> = part.iter().map(|r| (r.prompt.as_slice(), r.answer.as_slice())).collect();
        for (r, now) in part.iter().zip(log_probs(model, &pairs, dev)?) {
            sum += (r.sign * (now - r.before) * 0.5).tanh();
        }
    }
    Ok(sum / rated.len().max(1) as f32)
}

/// A lesson, ready for learning.
struct Pair {
    kind: String,
    prompt: Vec<u16>,
    good: Vec<u16>,
    bad: Vec<u16>,
    /// How much likelier the good answer is than the bad one for the frozen model.
    before: f32,
}

impl Pair {
    fn new(l: Lesson, tok: &Tokenizer) -> Option<Self> {
        let earlier = l.messages.len().checked_sub(3).map(|i| l.messages[i].as_str());
        let said = l.messages.len().checked_sub(2).map(|i| l.messages[i].as_str());
        if sure_answer(l.messages.last()?, earlier, said, None).is_some() {
            return None; // The program answers this.
        }
        let session = Session { name: None, file: None, turns: l.messages, ..Session::default() };
        let prompt = session.prompt(tok, None, LONGEST_PROMPT);
        let mut good = tok.encode(&clean(&l.chosen));
        good.push(END);
        let mut bad = tok.encode(&clean(&l.rejected));
        let room = WIDTH.checked_sub(prompt.len())?;
        good.truncate(room);
        bad.truncate(room);
        (!bad.is_empty() && room > 20).then_some(Self { kind: l.kind, prompt, good, bad, before: 0.0 })
    }

    /// 0 at the start, near 1 when the good answer has become much likelier than the bad one.
    fn learned(&self, now: f32) -> f32 {
        (LESSON_SPEED * (now - self.before)).tanh()
    }
}

/// (log-probability of the good answer, of the bad one) for each lesson.
fn both(model: &Model, pairs: &[&Pair], dev: &Device) -> Result<Vec<(f32, f32)>> {
    let mut out = vec![];
    for part in pairs.chunks(8) {
        let rows: Vec<(&[u16], &[u16])> =
            part.iter().flat_map(|p| [(p.prompt.as_slice(), p.good.as_slice()), (p.prompt.as_slice(), p.bad.as_slice())]).collect();
        out.extend(log_probs(model, &rows, dev)?.chunks(2).map(|c| (c[0], c[1])));
    }
    Ok(out)
}

struct Exam {
    /// How far the lessons of the test are learned, and the share in which the good answer is
    /// likelier than the bad one, per token.
    learned: f32,
    prefers: f32,
    reward: f32,
    /// Share of right answers about files.
    file: f32,
    loss: f32,
    rated: f32,
}

impl Exam {
    fn score(&self) -> f32 {
        self.reward + RATED_VALUE * self.rated + LESSON_VALUE * self.learned
    }

    fn show(&self, rated: bool) -> String {
        let mut s = format!(
            "reward {:+.3} | file answers right {:.0}% | test loss {:.3}",
            self.reward,
            self.file * 100.0,
            self.loss
        );
        if self.prefers > 0.0 {
            s += &format!(" | prefers the good answer {:.0}%", self.prefers * 100.0);
        }
        if rated {
            s += &format!(" | your ratings {:+.0}%", self.rated * 100.0);
        }
        s
    }
}

/// Moves the answers with a reward above the average of their question up, and the others down.
fn advantages(all: &[Judged]) -> Vec<f32> {
    let value: Vec<f32> = all.iter().map(|j| j.reward - KEEP * j.moved).collect();
    let mean = value.iter().sum::<f32>() / value.len() as f32;
    let spread = (value.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / value.len() as f32).sqrt();
    value.iter().map(|v| ((v - mean) / spread.max(0.2)).clamp(-2.0, 2.0)).collect()
}

pub fn reinforce(o: &Options, dev: &Device) -> Result<()> {
    let state = train::read_state(&o.from)?;
    train::check_words(&o.data, &o.from)?;
    if o.from != o.out && o.out.join("state.json").exists() {
        bail!("{} already exists; choose another --name", o.out.display());
    }
    if state.progress() < 1.0 {
        println!("Note: the training of this model is not finished. Rewards work best afterwards.");
    }
    let ready = o.data.join("ready");
    let (data, test) = (Batches::load(&ready, "train")?, Batches::load(&ready, "test")?);
    let (mut model, tok) = train::load_model(&o.from, dev)?;
    ensure!(model.cfg.ctx >= WIDTH, "this model cannot look back far enough");
    // Training changes weights in place, so the frozen model needs its own copy.
    let (frozen, _) = train::load_model(&o.from, dev)?;

    let mut rated: Vec<Rated> =
        feedback::load(&o.data.join("feedback.jsonl")).into_iter().filter_map(|r| Rated::new(r, &tok)).collect();
    for part in rated.chunks_mut(8) {
        let pairs: Vec<_> = part.iter().map(|r| (r.prompt.as_slice(), r.answer.as_slice())).collect();
        let before = log_probs(&frozen, &pairs, dev)?;
        part.iter_mut().zip(before).for_each(|(r, b)| r.before = b);
    }
    let liked = rated.iter().filter(|r| r.sign > 0.0).count();
    println!("Your ratings from the chat page: {liked} good, {} bad", rated.len() - liked);

    let (exam_lessons, lessons): (Vec<Lesson>, Vec<Lesson>) =
        feedback::lessons(&o.data.join("lessons.jsonl")).into_iter().partition(|l| l.test);
    let ready_pairs = |all: Vec<Lesson>| -> Result<Vec<Pair>> {
        let mut all: Vec<Pair> = all.into_iter().filter_map(|l| Pair::new(l, &tok)).collect();
        let before = both(&frozen, &all.iter().collect::<Vec<_>>(), dev)?;
        all.iter_mut().zip(before).for_each(|(p, (g, b))| p.before = g - b);
        Ok(all)
    };
    let (lessons, exam_lessons) = (ready_pairs(lessons)?, ready_pairs(exam_lessons)?);
    println!("Lessons with a good and a bad answer: {} to learn from, {} for the test", lessons.len(), exam_lessons.len());
    let mut kinds: Vec<&str> = lessons.iter().map(|l| l.kind.as_str()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let focus = o.focus.as_deref();
    ensure!(focus.is_none_or(|f| kinds.contains(&f)), "there are no lessons of the kind {focus:?}, only {kinds:?}");

    let mut rng = StdRng::seed_from_u64(99);
    let exam_questions: Vec<Question> =
        (0..TEST_QUESTIONS).map(|_| test.question(&mut rng, LONGEST_PROMPT)).collect();
    let examine = |model: &Model| -> Result<Exam> {
        let mut rng = StdRng::seed_from_u64(5); // The same luck every time, so that results compare.
        let mut all = vec![];
        for q in exam_questions.chunks(QUESTIONS) {
            all.extend(try_answers(model, &frozen, &tok, q, &mut rng, dev)?.into_iter().flatten());
        }
        let files: Vec<bool> = all.iter().filter_map(|j| j.right).collect();
        let found = both(model, &exam_lessons.iter().collect::<Vec<_>>(), dev)?;
        let n = exam_lessons.len().max(1) as f32;
        let per_token = |p: &Pair, (g, b): (f32, f32)| g / p.good.len() as f32 > b / p.bad.len() as f32;
        Ok(Exam {
            learned: exam_lessons.iter().zip(&found).map(|(p, (g, b))| p.learned(g - b)).sum::<f32>() / n,
            prefers: exam_lessons.iter().zip(&found).filter(|(p, f)| per_token(p, **f)).count() as f32 / n,
            reward: all.iter().map(|j| j.reward).sum::<f32>() / all.len() as f32,
            file: files.iter().filter(|r| **r).count() as f32 / files.len().max(1) as f32,
            loss: train::evaluate(model, &test, 8, dev)?,
            rated: rated_gain(model, &rated, dev)?,
        })
    };
    let stop = train::stop_flag()?;
    let first = examine(&model)?;
    println!("Before: {}", first.show(!rated.is_empty()));
    println!("Learning from rewards for {:.0} minutes. Ctrl+C tests, saves if better, and stops.", o.minutes);

    let mut opt = AdamW::new(&model)?;
    let mut lr = o.lr;
    let mut rng = StdRng::seed_from_u64(rand::random());
    let total = o.minutes * 60.0;
    let check_every = (total / 4.0).clamp(20.0, 300.0);
    let (began, mut last_log) = (Instant::now(), Instant::now());
    // Seconds spent resting (see `pace`), and the working time of the last test.
    let (mut rested, mut checked_at) = (0.0, 0.0);
    // `step` counts from the last time that the optimizer was new.
    let (mut step, mut sum, mut count) = (0, 0.0, 0);
    let mut best = first.score();
    let mut saved = false;
    loop {
        let work = Instant::now();
        let used = began.elapsed().as_secs_f64() - rested;
        let done = used >= total || stop.load(Ordering::SeqCst);
        if step > 0 && (done || used - checked_at >= check_every) {
            let e = examine(&model)?;
            let harmless = e.loss < first.loss + MAX_FORGET && e.reward > first.reward - if lessons.is_empty() { MAX_WORSE } else { MAX_WORSE_LESSONS };
            let better = harmless && e.score() > best + 0.005;
            println!("--- {} | {}", e.show(!rated.is_empty()), if better { "better, saved" } else { "not better, going back" });
            if better {
                best = e.score();
                saved = true;
                fs::create_dir_all(&o.out)?;
                if o.from != o.out {
                    train::write_setup(&o.out, &model, &tok)?;
                }
                model.save(&o.out.join("model.safetensors"))?;
                if o.from != o.out {
                    fs::copy(o.from.join("state.json"), o.out.join("state.json"))?;
                }
            } else if !done {
                // Try again from the best version, more carefully.
                model = train::load_model(if saved { &o.out } else { &o.from }, dev)?.0;
                opt = AdamW::new(&model)?;
                (lr, step) = ((lr / 2.0).max(o.lr * SLOWEST), 0);
            }
            (checked_at, last_log) = (used, Instant::now());
        }
        if done {
            break;
        }

        let questions: Vec<Question> = (0..QUESTIONS).map(|_| data.question(&mut rng, LONGEST_PROMPT)).collect();
        let judged = try_answers(&model, &frozen, &tok, &questions, &mut rng, dev)?;
        let answered: usize = judged.iter().flatten().map(|j| j.tokens.len()).sum();
        // As narrow as possible, to save memory.
        let longest = questions.iter().zip(&judged).flat_map(|(q, all)| all.iter().map(|j| q.prompt.len() + j.tokens.len()));
        let mut rows = Rows::new(longest.max().unwrap_or(1).next_multiple_of(32).min(WIDTH));
        for (q, all) in questions.iter().zip(&judged) {
            for (j, a) in all.iter().zip(advantages(all)) {
                rows.add(&q.prompt, &j.tokens, a / answered as f32);
                sum += j.reward;
                count += 1;
            }
        }
        let mut texts = Rows::new(WIDTH);
        for text in data.sample(&mut rng, TEXT_ROWS, WIDTH, 1.0).chunks(WIDTH + 1) {
            let ids: Vec<u16> = text.iter().map(|&t| t as u16).collect();
            texts.add(&ids[..1], &ids[1..], 1.0 / (TEXT_ROWS * WIDTH) as f32);
        }
        let some: Vec<&Rated> = rated.iter().sample(&mut rng, RATED_ROWS);
        if !some.is_empty() {
            let pairs: Vec<_> = some.iter().map(|r| (r.prompt.as_slice(), r.answer.as_slice())).collect();
            for (r, now) in some.iter().zip(log_probs(&model, &pairs, dev)?) {
                // Fades out once the model has learned the rating, so that nothing is overdone.
                let need = 1.0 / (1.0 + (r.sign * (now - r.before) * 0.5).exp());
                texts.add(&r.prompt, &r.answer, 0.5 * r.sign * need / (some.len() * r.answer.len()) as f32);
            }
        }
        // Every kind of lesson comes up equally often, however many there are of it.
        let mut some: Vec<&Pair> = vec![];
        for i in 0..if kinds.is_empty() { 0 } else { LESSONS } {
            let kind = focus.filter(|_| i % 2 == 0).unwrap_or(*kinds.choose(&mut rng).unwrap());
            some.extend(lessons.iter().filter(|l| l.kind == kind).choose(&mut rng));
        }
        let longest = some.iter().map(|p| p.prompt.len() + p.good.len().max(p.bad.len())).max().unwrap_or(1);
        let mut taught = Rows::new(longest.next_multiple_of(32).min(WIDTH));
        if !some.is_empty() {
            for (p, (g, b)) in some.iter().zip(both(&model, &some, dev)?) {
                // The push away from the bad answer fades out once the lesson is learned.
                let need = 1.0 / (1.0 + (LESSON_SPEED * (g - b - p.before)).exp());
                taught.add(&p.prompt, &p.good, (0.5 + need) / (some.len() * p.good.len()) as f32);
                taught.add(&p.prompt, &p.bad, -0.5 * need / (some.len() * p.bad.len()) as f32);
            }
        }
        let mut grads: Vec<Tensor> = vec![];
        for part in [rows, texts, taught] {
            if part.x.is_empty() {
                continue;
            }
            let (x, y, w) = part.tensors(dev)?;
            let (loss, g) = model.gradients(&x, &y, &w)?;
            // Reading the loss waits for the GPU, which keeps the memory use bounded.
            ensure!(loss.to_scalar::<f32>()?.is_finite(), "the training broke down; try a lower --lr");
            grads = if grads.is_empty() {
                g
            } else {
                grads.iter().zip(&g).map(|(a, b)| a + b).collect::<candle_core::Result<_>>()?
            };
        }
        step += 1;
        opt.step(&model, &grads, lr * (step as f64 / 20.0).min(1.0), step)?;

        if last_log.elapsed().as_secs_f64() >= 10.0 {
            println!(
                "{:>3.0}% | reward of new answers {:+.3} | {} left",
                used / total * 100.0,
                sum / count as f32,
                minutes((total - used) / o.pace)
            );
            (sum, count, last_log) = (0.0, 0, Instant::now());
        }
        if o.pace < 1.0 {
            let rest = work.elapsed().as_secs_f64() * (1.0 / o.pace - 1.0);
            let until = Instant::now() + Duration::from_secs_f64(rest);
            // In small parts, so that Ctrl+C still stops soon.
            while Instant::now() < until && !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(200).min(until - Instant::now()));
            }
            rested += rest;
        }
    }
    if saved {
        println!("Done. The improved model is in {}", o.out.display());
    } else {
        println!("Done. No version was better in the test, so nothing was changed.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;

    const PASSAGE: &str = "Tom has a cat. Anna likes tea.";

    #[test]
    fn true_quotations_are_rewarded() {
        let right = "The file says: Tom has a cat.";
        let f = |a: &str| judge_file(a, right, PASSAGE);
        assert_eq!(f(right), 1.0);
        let rest = ["In short: Tom has a cat.", "The file says: Anna likes tea.", MISSING, "The file says: Tom has a dog."];
        assert!(rest.windows(2).all(|w| f(w[0]) > f(w[1])));
        assert_eq!(f("I like cats."), f("The file says:"));
        assert!(judge_file("The file says: Tom has a cat.", MISSING, PASSAGE) < 0.0);
    }

    #[test]
    fn fitting_answers_beat_empty_and_repeating_ones() {
        let q = "what do you like to eat for dinner?";
        let good = judge_chat("I love pasta with fresh tomatoes.", q, -1.5, -2.5);
        assert!(good > judge_chat("I love pasta with fresh tomatoes.", q, -1.5, -1.5), "fits anywhere");
        assert!(good > judge_chat("Yes.", q, -1.5, -2.5));
        assert!(good > judge_chat("I like it. I like it. I like it.", q, -1.5, -2.5));
        assert!(good > judge_chat("What do you like to eat for dinner?", q, -1.5, -2.5));
        assert!(good > judge_chat("The file says: pasta is good.", q, -1.5, -2.5));
    }

    #[test]
    fn lessons_count_as_learned_when_the_good_answer_wins() {
        let p = Pair { kind: "x".into(), prompt: vec![USER, 9, BOT], good: vec![7], bad: vec![8], before: -10.0 };
        assert_eq!(p.learned(-10.0), 0.0);
        assert!(p.learned(0.0) > 0.7 && p.learned(-20.0) < -0.7 && p.learned(30.0) > 0.99);
    }

    #[test]
    fn only_the_answer_has_weight() {
        let mut r = Rows::new(6);
        r.add(&[7, 8, 2], &[9, 0], 0.5);
        assert_eq!((&r.x[..4], &r.y[..4]), (&[7, 8, 2, 9][..], &[8, 2, 9, 0][..]));
        assert_eq!(r.w, [0.0, 0.0, 0.5, 0.5, 0.0, 0.0]);
    }

    /// The whole loop on a tiny model: answers with a chosen word get the reward.
    #[test]
    fn rewarded_answers_become_likelier() {
        let dev = Device::new_metal(0).unwrap();
        let cfg = Config { vocab: 24, ctx: 384, dim: 32, layers: 2, heads: 2, hidden: 64 };
        let model = Model::new(cfg, &dev).unwrap();
        let opt = AdamW::new(&model).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        let prompt = [USER, 10, 11, BOT];
        let all = draw(&model, &prompt, None, 4, &mut rng, &dev).unwrap();
        // `draw` must report the same probability that `log_probs` finds. Both leave out other tokens.
        let pairs: Vec<_> = all.iter().map(|a| (&prompt[..], a.tokens.as_slice())).collect();
        for (a, p) in all.iter().zip(log_probs(&model, &pairs, &dev).unwrap()) {
            assert!((a.log_prob - p).abs() / (a.tokens.len() as f32) < 0.01, "{} vs {p}", a.log_prob);
        }
        let share = |rng: &mut StdRng| {
            let all = draw(&model, &prompt, None, 64, rng, &dev).unwrap();
            all.iter().filter(|a| a.tokens[0] == 15).count()
        };
        let before = share(&mut rng);
        for step in 1..=60 {
            let judged: Vec<Judged> = draw(&model, &prompt, None, 12, &mut rng, &dev)
                .unwrap()
                .into_iter()
                .map(|a| Judged { reward: (a.tokens[0] == 15) as u8 as f32, tokens: a.tokens[..1].to_vec(), moved: 0.0, right: None })
                .collect();
            let mut rows = Rows::new(8);
            for (j, a) in judged.iter().zip(advantages(&judged)) {
                rows.add(&prompt, &j.tokens, a / 12.0);
            }
            let (x, y, w) = rows.tensors(&dev).unwrap();
            let (_, grads) = model.gradients(&x, &y, &w).unwrap();
            opt.step(&model, &grads, 3e-3, step).unwrap();
        }
        let after = share(&mut rng);
        assert!(before < 20 && after > 40, "{before} -> {after}");
    }
}
