//! The training loop: AdamW, learning-rate schedule, checkpoints and resuming.

use crate::chat::{Sampling, Session};
use crate::file::Document;
use crate::data::Batches;
use crate::gpu::{P, run};
use crate::model::{Config, Model, Size, save_tensors};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, Tensor};
use rand::prelude::*;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// The two betas are also written in the `adam` kernel.
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.95;
const WEIGHT_DECAY: f64 = 0.05;
const MAX_GRAD_NORM: f64 = 1.0;
const WARMUP: f64 = 0.02;
const MIN_LR: f64 = 0.05;

pub struct Options {
    pub data: PathBuf,
    pub out: PathBuf,
    pub start: Start,
    /// Nothing means: like the model it starts from, or the default.
    pub size: Option<Size>,
    pub ctx: Option<usize>,
    pub lr: Option<f64>,
    pub batch: usize,
    pub length: Option<Length>,
    pub save_minutes: f64,
}

/// What a training begins with.
pub enum Start {
    /// Random weights.
    New,
    /// The same training, where it was stopped.
    Resume,
    /// Another round for a finished model.
    More,
    /// The knowledge of another model, for its successor.
    From(PathBuf),
}

/// Highest learning rate for a model that knows nothing yet, and for one that learns further.
const LR_NEW: f64 = 1e-3;
const LR_FURTHER: f64 = 5e-4;

/// When the training is finished.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum Length {
    Hours(f64),
    Steps(usize),
}

#[derive(Serialize, Deserialize)]
pub struct State {
    step: usize,
    seconds: f64,
    length: Length,
    batch: usize,
    lr: f64,
}

impl State {
    /// 0 at the start, 1 when the training is finished.
    pub fn progress(&self) -> f64 {
        match self.length {
            Length::Hours(h) => self.seconds / (h * 3600.0),
            Length::Steps(n) => self.step as f64 / n as f64,
        }
    }

    /// Short warm-up, then a smooth decrease.
    fn current_lr(&self) -> f64 {
        let p = self.progress().min(1.0);
        let warm = ((self.step + 1) as f64 / 50.0).min(1.0).min((p + 1e-3) / WARMUP).min(1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
        self.lr * warm * (MIN_LR + (1.0 - MIN_LR) * cos)
    }
}

/// Keeps a running mean (`m`) and spread (`v`) of the gradient of every weight.
pub struct AdamW {
    names: Vec<String>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
}

impl AdamW {
    pub fn new(model: &Model) -> Result<Self> {
        let weights = model.weights();
        let zeros = || weights.iter().map(|(_, w)| Ok(w.zeros_like()?)).collect::<Result<Vec<_>>>();
        Ok(Self { m: zeros()?, v: zeros()?, names: weights.iter().map(|(n, _)| n.clone()).collect() })
    }

    /// Changes the weights of `model` in place. `step` counts from 1.
    pub fn step(&self, model: &Model, grads: &[Tensor], lr: f64, step: usize) -> Result<()> {
        // Shrink the whole gradient when it is too large. This stays on the GPU.
        let squares = grads.iter().map(|g| g.sqr()?.sum_all()).collect::<candle_core::Result<Vec<_>>>()?;
        let norm = Tensor::stack(&squares, 0)?.sum_all()?.sqrt()?;
        let clip = ((norm + 1e-6)?.recip()? * MAX_GRAD_NORM)?.minimum(1f32)?;
        let p = P {
            w: (lr / (1.0 - BETA1.powi(step as i32))) as f32,
            x: (1.0 - lr * WEIGHT_DECAY) as f32,
            y: (1.0 / (1.0 - BETA2.powi(step as i32))) as f32,
            ..P::default()
        };
        for (i, (_, w)) in model.weights().into_iter().enumerate() {
            run("adam", &[&grads[i], &clip], &[w, &self.m[i], &self.v[i]], 1, w.elem_count(), p)?;
        }
        Ok(())
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut map = HashMap::new();
        for (i, n) in self.names.iter().enumerate() {
            map.insert(format!("m.{n}"), self.m[i].clone());
            map.insert(format!("v.{n}"), self.v[i].clone());
        }
        save_tensors(&map, path)
    }

    fn load(&mut self, path: &Path, dev: &Device) -> Result<()> {
        let mut map = candle_core::safetensors::load(path, dev)?;
        for (i, n) in self.names.iter().enumerate() {
            self.m[i] = map.remove(&format!("m.{n}")).context("damaged optimizer file")?;
            self.v[i] = map.remove(&format!("v.{n}")).context("damaged optimizer file")?;
        }
        Ok(())
    }
}

/// Inputs and next-token targets from rows of `ctx + 1` ids.
fn to_tensors(rows: &[u32], ctx: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let b = rows.len() / (ctx + 1);
    let x: Vec<u32> = rows.chunks(ctx + 1).flat_map(|r| &r[..ctx]).copied().collect();
    let y: Vec<u32> = rows.chunks(ctx + 1).flat_map(|r| &r[1..]).copied().collect();
    Ok((Tensor::from_vec(x, (b, ctx), dev)?, Tensor::from_vec(y, b * ctx, dev)?))
}

/// Runs one training step and returns the loss.
fn train_step(model: &Model, opt: &AdamW, rows: &[u32], lr: f64, step: usize, dev: &Device) -> Result<f32> {
    let (x, y) = to_tensors(rows, model.cfg.ctx, dev)?;
    let n = y.elem_count();
    let (loss, grads) = model.gradients(&x, &y, &Tensor::full(1.0 / n as f32, n, dev)?)?;
    opt.step(model, &grads, lr, step)?;
    // Reading the loss waits for the GPU, which also keeps its memory use bounded.
    Ok(loss.to_scalar()?)
}

/// Average loss on held-out conversations. Always the same ones, so that numbers compare.
pub fn evaluate(model: &Model, test: &Batches, batch: usize, dev: &Device) -> Result<f32> {
    let mut rng = StdRng::seed_from_u64(7);
    let rounds = 8;
    let mut sum = 0.0;
    for _ in 0..rounds {
        let rows = test.sample(&mut rng, batch, model.cfg.ctx, 0.0);
        let (x, y) = to_tensors(&rows, model.cfg.ctx, dev)?;
        sum += model.loss(&x, &y)?.to_scalar::<f32>()?;
    }
    Ok(sum / rounds as f32)
}

/// Everything that belongs to a model except its weights and progress.
pub fn write_setup(out: &Path, model: &Model, tok: &Tokenizer) -> Result<()> {
    fs::write(out.join("config.json"), serde_json::to_string_pretty(&model.cfg)?)?;
    tok.save(&out.join("tokenizer.json"))
}

fn save_all(out: &Path, model: &Model, opt: &AdamW, state: &State) -> Result<()> {
    model.save(&out.join("model.safetensors"))?;
    opt.save(&out.join("optimizer.safetensors"))?;
    fs::write(out.join("state.json"), serde_json::to_string_pretty(state)?)?;
    Ok(())
}

pub fn load_model(dir: &Path, dev: &Device) -> Result<(Model, Tokenizer)> {
    let cfg = fs::read_to_string(dir.join("config.json"))
        .with_context(|| format!("there is no trained model in {}", dir.display()))?;
    let model = Model::load(serde_json::from_str::<Config>(&cfg)?, &dir.join("model.safetensors"), dev)?;
    let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
    ensure!(tok.vocab_size() == model.cfg.vocab, "the tokenizer does not belong to this model");
    Ok((model, tok))
}

pub fn minutes(seconds: f64) -> String {
    let m = (seconds / 60.0).round() as u64;
    format!("{}h{:02}m", m / 60, m % 60)
}

pub fn read_state(dir: &Path) -> Result<State> {
    let text = fs::read_to_string(dir.join("state.json"))
        .with_context(|| format!("there is no trained model in {}", dir.display()))?;
    Ok(serde_json::from_str(&text)?)
}

/// A model can only learn from data that is written in its own word pieces.
pub fn check_words(data: &Path, model: &Path) -> Result<()> {
    let read = |dir: &Path| fs::read(dir.join("tokenizer.json")).with_context(|| format!("no word pieces in {}", dir.display()));
    ensure!(
        read(&data.join("ready"))? == read(model)?,
        "the word pieces of the data were replaced after {} was trained, so it cannot learn from this data",
        model.display()
    );
    Ok(())
}

/// Becomes true when the user presses Ctrl+C. A second Ctrl+C leaves at once.
pub fn stop_flag() -> Result<Arc<AtomicBool>> {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || {
        if flag.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
        eprintln!("\nStopping after this step and saving ...");
    })?;
    Ok(stop)
}

pub fn train(o: &Options, dev: &Device) -> Result<()> {
    let ready = o.data.join("ready");
    let data = Batches::load(&ready, "train")?;
    let test = Batches::load(&ready, "test")?;

    let name = o.out.file_name().unwrap_or_default().to_string_lossy();
    let (model, tok, mut opt, mut state);
    if let Start::Resume = o.start {
        state = read_state(&o.out)?;
        if let Some(l) = o.length {
            state.length = l;
        }
        if state.progress() >= 1.0 {
            bail!("this training is already finished; teach the model more with --more 1 (hours)");
        }
        check_words(&o.data, &o.out)?;
        (model, tok) = load_model(&o.out, dev)?;
        opt = AdamW::new(&model)?;
        opt.load(&o.out.join("optimizer.safetensors"), dev)?;
        println!("Resuming at step {} after {}", state.step, minutes(state.seconds));
    } else {
        let base = match &o.start {
            Start::From(dir) => Some(dir),
            Start::More => Some(&o.out),
            _ => None,
        };
        if let Start::More = o.start {
            ensure!(read_state(&o.out)?.progress() >= 1.0, "this training is not finished yet; continue it with --resume");
        // Without state.json nothing was saved yet, for example after a crash in the first minutes.
        } else if o.out.join("state.json").exists() {
            bail!(
                "{} already exists. Use --resume if its training was stopped, --more 1 to teach it for another \
                 hour, or --from {name} --name NEW-NAME for a successor",
                o.out.display()
            );
        }
        if let Some(dir) = base {
            check_words(&o.data, dir)?;
            let (old, words) = load_model(dir, dev)?;
            let mut cfg = o.size.map_or(old.cfg.clone(), |s| Config::new(s, old.cfg.vocab, old.cfg.ctx));
            cfg.ctx = o.ctx.unwrap_or(cfg.ctx);
            (model, tok) = (old.grow(cfg, dev)?, words);
            println!("Starting with what {} knows | test loss {:.3}", dir.display(), evaluate(&model, &test, o.batch, dev)?);
        } else {
            tok = Tokenizer::load(&ready.join("tokenizer.json"))?;
            let cfg = Config::new(o.size.unwrap_or(Size::Medium), tok.vocab_size(), o.ctx.unwrap_or(512));
            model = Model::new(cfg, dev)?;
        }
        opt = AdamW::new(&model)?;
        state = State {
            step: 0,
            seconds: 0.0,
            length: o.length.unwrap_or(Length::Hours(2.0)),
            batch: o.batch,
            lr: o.lr.unwrap_or(if base.is_some() { LR_FURTHER } else { LR_NEW }),
        };
        fs::create_dir_all(&o.out)?;
        // With --more these files are already there. Only a save changes the model.
        if !matches!(o.start, Start::More) {
            write_setup(&o.out, &model, &tok)?;
        }
    }
    let (ctx, batch) = (model.cfg.ctx, state.batch);
    println!(
        "Model: {:.1} million parameters | data: {:.1} million tokens | {} x {} tokens per step",
        model.cfg.param_count() as f64 / 1e6,
        data.total_tokens() as f64 / 1e6,
        batch,
        ctx
    );
    match state.length {
        Length::Hours(h) => println!("Training for {} in total. Ctrl+C saves and stops.", minutes(h * 3600.0)),
        Length::Steps(n) => println!("Training for {n} steps in total. Ctrl+C saves and stops."),
    }

    let stop = stop_flag()?;

    // A different random stream after each resume, so that it does not repeat the same batches.
    let mut rng = StdRng::seed_from_u64(1234 + state.step as u64);
    let before = state.seconds;
    let began = Instant::now();
    let (mut last_save, mut last_log) = (Instant::now(), Instant::now());
    let (mut sum, mut count) = (0.0, 0);
    while state.progress() < 1.0 && !stop.load(Ordering::SeqCst) {
        let rows = data.sample(&mut rng, batch, ctx, state.progress());
        let lr = state.current_lr();
        let loss = train_step(&model, &opt, &rows, lr, state.step + 1, dev)?;
        ensure!(
            loss.is_finite(),
            "the loss became {loss}; the last checkpoint is still good, try --resume or a lower --lr"
        );
        state.step += 1;
        state.seconds = before + began.elapsed().as_secs_f64();
        sum += loss;
        count += 1;

        if last_log.elapsed().as_secs_f64() >= 10.0 || state.step == 1 {
            let speed = (count * batch * ctx) as f64 / last_log.elapsed().as_secs_f64();
            let p = state.progress().min(1.0);
            println!(
                "step {:>6} | {:>5.1}% | loss {:.3} | {:>6.0} tokens/s | {} left",
                state.step,
                p * 100.0,
                sum / count as f32,
                speed,
                minutes(state.seconds / p * (1.0 - p)),
            );
            (sum, count, last_log) = (0.0, 0, Instant::now());
        }
        if last_save.elapsed().as_secs_f64() >= o.save_minutes * 60.0 {
            save_all(&o.out, &model, &opt, &state)?;
            report(&model, &tok, &test, batch, dev)?;
            (last_save, last_log) = (Instant::now(), Instant::now());
            (sum, count) = (0.0, 0);
        }
    }
    save_all(&o.out, &model, &opt, &state)?;
    report(&model, &tok, &test, batch, dev)?;
    if state.progress() >= 1.0 {
        println!("Training finished. Next: ./ai reinforce --name {name}   or talk to it: ./ai chat --name {name}");
    } else {
        println!("Saved. Continue later: ./ai train --resume --name {name}");
        std::process::exit(130); // So that `./ai train && ...` does not go on.
    }
    Ok(())
}

/// Shows how good the model is right now: its test loss and a few sample answers.
pub fn report(model: &Model, tok: &Tokenizer, test: &Batches, batch: usize, dev: &Device) -> Result<()> {
    println!("--- saved | test loss {:.3}", evaluate(model, test, batch, dev)?);
    let mut rng = StdRng::seed_from_u64(3);
    let story = "Emma planted a small garden behind her house. Every morning she gives the tomatoes water.";
    for (q, name, file) in [
        ("Hi, how are you?", Some("Alex"), None),
        ("What do you like to do on weekends?", None, None),
        ("What does the file say about tomatoes?", None, Some(story)),
    ] {
        let mut s = Session { name: name.map(String::from), file: file.map(Document::new), ..Session::default() };
        s.say(q);
        s.answer(model, tok, &Sampling::default(), &mut rng, dev, |_, _| true)?;
        println!("    User: {q}\n    Bot:  {}", s.turns[1]);
    }
    Ok(())
}

/// Measures the training speed of one model size on this machine.
pub fn bench(size: Size, ctx: usize, batch: usize, dev: &Device) -> Result<()> {
    let model = Model::new(Config::new(size, 8192, ctx), dev)?;
    let opt = AdamW::new(&model)?;
    let mut rng = StdRng::seed_from_u64(0);
    let rows: Vec<u32> = (0..batch * (ctx + 1)).map(|_| rng.random_range(3..8192)).collect();
    for step in 1..=3 {
        train_step(&model, &opt, &rows, 1e-4, step, dev)?; // Warm-up.
    }
    let t = Instant::now();
    let mut steps = 0;
    while t.elapsed().as_secs_f64() < 8.0 {
        steps += 1;
        train_step(&model, &opt, &rows, 1e-4, 3 + steps, dev)?;
    }
    let speed = (steps * batch * ctx) as f64 / t.elapsed().as_secs_f64();
    println!(
        "{size:?}: {:.1}M parameters, batch {batch}: {speed:.0} tokens/s, {:.1}M tokens per hour",
        model.cfg.param_count() as f64 / 1e6,
        speed * 3600.0 / 1e6
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny model must be able to learn a short repeating text, also across save and load.
    #[test]
    fn learns_and_resumes() {
        let dev = Device::new_metal(0).unwrap();
        let cfg = Config { vocab: 16, ctx: 16, dim: 32, layers: 2, heads: 2, hidden: 64 };
        let rows: Vec<u32> = (0..4).flat_map(|r| (0..17).map(move |i| (i * (r + 1)) % 13)).collect();
        let model = Model::new(cfg.clone(), &dev).unwrap();
        let opt = AdamW::new(&model).unwrap();
        let first = train_step(&model, &opt, &rows, 3e-3, 1, &dev).unwrap();
        let mut last = first;
        for s in 2..=150 {
            last = train_step(&model, &opt, &rows, 3e-3, s, &dev).unwrap();
        }
        assert!(first > 2.0 && last < 0.5, "{first} -> {last}");

        let dir = std::env::temp_dir().join(format!("chat-ai-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        model.save(&dir.join("m.safetensors")).unwrap();
        opt.save(&dir.join("o.safetensors")).unwrap();
        let again = Model::load(cfg, &dir.join("m.safetensors"), &dev).unwrap();
        let mut opt2 = AdamW::new(&again).unwrap();
        opt2.load(&dir.join("o.safetensors"), &dev).unwrap();
        for s in 151..154 {
            let a = train_step(&model, &opt, &rows, 3e-3, s, &dev).unwrap();
            let b = train_step(&again, &opt2, &rows, 3e-3, s, &dev).unwrap();
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn learning_rate_rises_then_falls() {
        let at = |step| State { step, seconds: 0.0, length: Length::Steps(1000), batch: 1, lr: 1.0 }.current_lr();
        assert!(at(0) < 0.1 && at(60) > 0.9 && at(500) < at(60) && at(999) < 0.06);
    }
}
