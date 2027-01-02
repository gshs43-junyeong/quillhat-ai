//! Train your own small English chat model from scratch, and talk to it.

mod about;
mod calc;
mod chat;
mod correct;
mod data;
mod dictionary;
mod feedback;
mod file;
mod gpu;
mod model;
mod names;
mod reinforce;
mod serve;
mod tokenizer;
mod train;
mod write;

use anyhow::{Context, Result};
use candle_core::Device;
use clap::{Parser, Subcommand};
use model::Size;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::PathBuf;

/// Folder name of the model "Wizard v1.0 flash".
const DEFAULT_NAME: &str = "wizard-v1.0-flash";

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Folder with the training data
    #[arg(long, global = true, default_value = "data")]
    data: PathBuf,
    /// Folder that holds the trained models
    #[arg(long, global = true, default_value = "models")]
    models: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Step 1: turn the raw conversations into training data
    Prepare {
        /// Number of word pieces the AI knows [default: 8192]
        #[arg(long, value_parser = clap::value_parser!(u32).range(512..=32768))]
        vocab: Option<u32>,
        /// Learn the word pieces again. Earlier models cannot learn from the new data then
        #[arg(long)]
        new_words: bool,
        /// Only prepare the plain texts in data/raw_docs (articles, stories), with the existing
        /// word pieces; the chat files stay as they are
        #[arg(long, conflicts_with_all = ["vocab", "new_words"])]
        docs: bool,
    },
    /// Step 2: train a model
    Train {
        /// Name of the model
        #[arg(long, default_value = DEFAULT_NAME)]
        name: String,
        /// Start with the knowledge of this model, to make its successor
        #[arg(long, value_name = "NAME", conflicts_with = "resume")]
        from: Option<String>,
        /// Teach a finished model for so many more hours
        #[arg(long, value_name = "HOURS", value_parser = positive,
              conflicts_with_all = ["resume", "from", "hours", "steps", "size", "context"])]
        more: Option<f64>,
        /// Number of parameters [default: medium, or like the model in --from]
        #[arg(long, value_enum)]
        size: Option<Size>,
        /// Total training time in hours [default: 2]
        #[arg(long, conflicts_with = "steps", value_parser = positive)]
        hours: Option<f64>,
        /// Total number of steps, instead of a time
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        steps: Option<u32>,
        /// Continue a training that was stopped
        #[arg(long)]
        resume: bool,
        /// Conversations per step; lower it when memory is short
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=256))]
        batch: u32,
        /// How many tokens the AI can look back [default: 512]
        #[arg(long, value_parser = clap::value_parser!(u32).range(384..=2048))]
        context: Option<u32>,
        /// Highest learning rate [default: 0.001, or 0.0005 to learn further]
        #[arg(long, value_parser = positive)]
        lr: Option<f64>,
        /// Minutes between checkpoints
        #[arg(long, default_value_t = 10.0, value_parser = positive)]
        save_minutes: f64,
    },
    /// Step 3: improve a trained model with rewards and with your ratings from the chat page
    Reinforce {
        /// Name of the model
        #[arg(long, default_value = DEFAULT_NAME)]
        name: String,
        /// Leave this model as it is and save the improved one under --name
        #[arg(long, value_name = "NAME")]
        from: Option<String>,
        #[arg(long, default_value_t = 30.0, value_parser = positive)]
        minutes: f64,
        #[arg(long, default_value_t = 1e-4, value_parser = positive)]
        lr: f64,
        /// Half of the lessons are of this kind, see data/lessons.jsonl
        #[arg(long, value_name = "KIND")]
        focus: Option<String>,
        /// Percent of the time that the GPU works; the rest it pauses, so the Mac stays usable
        /// (50 takes twice as long). --minutes counts only the working time.
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u8).range(10..=100))]
        pace: u8,
    },
    /// Step 4: open the chat page (index.html) in the browser
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Do not open the browser
        #[arg(long)]
        no_open: bool,
    },
    /// Talk to a trained model in the terminal
    Chat {
        #[arg(long, default_value = DEFAULT_NAME)]
        name: String,
        /// Your name, so that the AI can use it
        #[arg(long)]
        user: Option<String>,
        /// 0 = always the safest answer, 1 = very creative
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Same number, same answers
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Measure the training speed of a model size on this computer
    Bench {
        #[arg(long, value_enum, default_value = "medium")]
        size: Size,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 512)]
        context: usize,
    },
}

fn positive(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v > 0.0 && v.is_finite() => Ok(v),
        _ => Err("must be a number above 0".into()),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Training needs Apple's graphics chip. Answering also works on the processor, as on Windows,
    // and there QUILLHAT_CPU=1 tries that on a Mac.
    let device = || Device::new_metal(0).context("training needs a Mac with Apple silicon");
    let any_device = || match std::env::var_os("QUILLHAT_CPU") {
        None if cfg!(target_os = "macos") => device(),
        _ => Ok(Device::Cpu),
    };
    if matches!(cli.command, Command::Reinforce { .. } | Command::Serve { .. } | Command::Chat { .. }) {
        dictionary::load(&cli.data);
    }
    match cli.command {
        Command::Prepare { docs: true, .. } => data::prepare_docs(&cli.data),
        Command::Prepare { vocab, new_words, .. } => data::prepare(&cli.data, vocab.map(|v| v as usize), new_words),
        Command::Train { name, from, more, size, hours, steps, resume, batch, context, lr, save_minutes } => {
            let length = match (hours.or(more), steps) {
                (Some(h), _) => Some(train::Length::Hours(h)),
                (_, Some(s)) => Some(train::Length::Steps(s as usize)),
                _ => None,
            };
            let options = train::Options {
                data: cli.data.clone(),
                out: cli.models.join(name),
                start: match from {
                    Some(f) => train::Start::From(cli.models.join(f)),
                    None if resume => train::Start::Resume,
                    None if more.is_some() => train::Start::More,
                    None => train::Start::New,
                },
                size,
                ctx: context.map(|c| c as usize),
                batch: batch as usize,
                lr,
                length,
                save_minutes,
            };
            train::train(&options, &device()?)
        }
        Command::Reinforce { name, from, minutes, lr, focus, pace } => {
            let out = cli.models.join(&name);
            let options = reinforce::Options {
                data: cli.data.clone(),
                from: from.map_or(out.clone(), |f| cli.models.join(f)),
                out,
                minutes,
                lr,
                focus,
                pace: pace as f64 / 100.0,
            };
            reinforce::reinforce(&options, &device()?)
        }
        Command::Serve { port, no_open } => {
            serve::serve(PathBuf::from("index.html"), cli.models, &cli.data, port, !no_open, any_device()?)
        }
        Command::Chat { name, user, temperature, top_p, seed } => {
            let dev = any_device()?;
            let (model, tok) = train::load_model(&cli.models.join(&name), &dev)?;
            let sampling = chat::Sampling { temperature, top_p, ..Default::default() };
            let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(rand::random));
            chat::interactive(&model, &tok, &about::label(&name), user, &sampling, &mut rng, &dev)
        }
        Command::Bench { size, batch, context } => train::bench(size, context, batch, &device()?),
    }
}
