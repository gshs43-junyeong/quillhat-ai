//! A small GPT-style transformer: RMS normalization, rotary positions, SwiGLU and shared
//! input/output embeddings. The backward pass is written out by hand, so that only the few
//! tensors it really needs are kept in memory.

use crate::gpu::{P, run};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Size {
    /// About 5.2 million parameters
    Tiny,
    /// About 13.8 million parameters
    Small,
    /// About 17.3 million parameters
    Medium,
    /// About 30 million parameters
    Large,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub ctx: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub hidden: usize,
}

impl Config {
    pub fn new(size: Size, vocab: usize, ctx: usize) -> Self {
        let (dim, layers, heads, hidden) = match size {
            Size::Tiny => (256, 4, 4, 683),
            Size::Small => (384, 6, 6, 1024),
            Size::Medium => (384, 8, 6, 1024),
            Size::Large => (512, 8, 8, 1365),
        };
        Self { vocab, ctx, dim, layers, heads, hidden }
    }

    pub fn param_count(&self) -> usize {
        self.vocab * self.dim + self.layers * (4 * self.dim * self.dim + 3 * self.dim * self.hidden)
    }
}

/// Weights are stored as (outputs, inputs).
#[derive(Clone)]
struct Layer {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    attn_out: Tensor,
    ff_in: Tensor,
    ff_out: Tensor,
}

/// What one layer has to remember for its backward pass.
struct Saved {
    x: Tensor,
    n1: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    probs: Tensor,
    merged: Tensor,
    x1: Tensor,
    n2: Tensor,
    f: Tensor,
    u: Tensor,
}

#[derive(Clone)]
pub struct Model {
    pub cfg: Config,
    embed: Tensor,
    layers: Vec<Layer>,
}

/// Keys and values of the tokens read so far, one pair per layer. Makes chatting fast.
#[derive(Default)]
pub struct Cache {
    layers: Vec<(Tensor, Tensor)>,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |(k, _)| k.dims()[2])
    }
}

/// `a * b` with b transposed.
fn mul_t(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(a.matmul(&b.t()?)?)
}

/// `a * b` with a transposed.
fn t_mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(a.t()?.matmul(b)?)
}

fn norm(x: &Tensor) -> Result<Tensor> {
    let (n, d) = x.dims2()?;
    run("norm", &[x], &[], (n, d), n, P { a: d as u32, ..P::default() })
}

fn norm_bwd(x: &Tensor, y: &Tensor, g: &Tensor) -> Result<Tensor> {
    let (n, d) = x.dims2()?;
    run("norm_bwd", &[x, y, g], &[], (n, d), n, P { a: d as u32, ..P::default() })
}

/// Shapes of the attention, and the position of the first token.
#[derive(Clone, Copy)]
struct Heads {
    batch: usize,
    time: usize,
    heads: usize,
    size: usize,
    start: usize,
}

impl Heads {
    fn params(&self, rotation: f32) -> P {
        P {
            a: self.heads as u32,
            b: self.time as u32,
            c: self.size as u32,
            d: self.start as u32,
            w: rotation,
            ..P::default()
        }
    }

    /// `(batch * time, dim)` -> `(batch, heads, time, size)`
    fn split(&self, x: &Tensor, rotation: f32) -> Result<Tensor> {
        let threads = self.batch * self.time * self.heads;
        run("split", &[x], &[], (self.batch, self.heads, self.time, self.size), threads, self.params(rotation))
    }

    fn merge(&self, x: &Tensor, rotation: f32) -> Result<Tensor> {
        let n = self.batch * self.time;
        run("merge", &[x], &[], (n, self.heads * self.size), n * self.heads, self.params(rotation))
    }

    fn attend_params(&self) -> P {
        P {
            a: self.time as u32,
            b: (self.start + self.time) as u32,
            d: self.start as u32,
            w: (self.size as f32).powf(-0.5),
            ..P::default()
        }
    }
}

impl Model {
    pub fn new(cfg: Config, dev: &Device) -> Result<Self> {
        let (d, h) = (cfg.dim, cfg.hidden);
        ensure!(d % cfg.heads == 0 && (d / cfg.heads) % 2 == 0, "bad head count");
        let std = 0.02;
        let std_out = std / (2.0 * cfg.layers as f32).sqrt();
        let normal = |std: f32, shape: (usize, usize)| Tensor::randn(0f32, std, shape, dev);
        let layers = (0..cfg.layers)
            .map(|_| {
                Ok(Layer {
                    wq: normal(std, (d, d))?,
                    wk: normal(std, (d, d))?,
                    wv: normal(std, (d, d))?,
                    attn_out: normal(std_out, (d, d))?,
                    ff_in: normal(std, (2 * h, d))?,
                    ff_out: normal(std_out, (d, h))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { embed: normal(std, (cfg.vocab, d))?, layers, cfg })
    }

    /// All weights with their names. `gradients` uses the same order.
    pub fn weights(&self) -> Vec<(String, &Tensor)> {
        let mut w = vec![("embed".to_string(), &self.embed)];
        for (i, l) in self.layers.iter().enumerate() {
            for (name, t) in [
                ("wq", &l.wq),
                ("wk", &l.wk),
                ("wv", &l.wv),
                ("attn_out", &l.attn_out),
                ("ff_in", &l.ff_in),
                ("ff_out", &l.ff_out),
            ] {
                w.push((format!("layers.{i}.{name}"), t));
            }
        }
        w
    }

    /// The same order as `weights`.
    fn weights_mut(&mut self) -> Vec<&mut Tensor> {
        let layers = self.layers.iter_mut().flat_map(|l| {
            [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.attn_out, &mut l.ff_in, &mut l.ff_out]
        });
        std::iter::once(&mut self.embed).chain(layers).collect()
    }

    fn layer_forward(&self, l: &Layer, hs: Heads, x: Tensor, old: Option<&(Tensor, Tensor)>) -> Result<(Tensor, Saved)> {
        let n1 = norm(&x)?;
        let q = hs.split(&mul_t(&n1, &l.wq)?, 1.0)?;
        let mut k = hs.split(&mul_t(&n1, &l.wk)?, 1.0)?;
        let mut v = hs.split(&mul_t(&n1, &l.wv)?, 0.0)?;
        if let Some((old_k, old_v)) = old {
            k = Tensor::cat(&[old_k, &k], 2)?.contiguous()?;
            v = Tensor::cat(&[old_v, &v], 2)?.contiguous()?;
        }
        let scores = mul_t(&q, &k)?;
        let rows = hs.batch * hs.heads * hs.time;
        let probs = run("attend", &[&scores], &[], scores.shape(), rows, hs.attend_params())?;
        drop(scores);
        let merged = hs.merge(&probs.matmul(&v)?, 0.0)?;
        let x1 = (&x + mul_t(&merged, &l.attn_out)?)?;

        let n2 = norm(&x1)?;
        let f = mul_t(&n2, &l.ff_in)?;
        let h = self.cfg.hidden;
        let n = x.dim(0)?;
        let u = run("glu", &[&f], &[], (n, h), n * h, P { a: h as u32, ..P::default() })?;
        let out = (&x1 + mul_t(&u, &l.ff_out)?)?;
        Ok((out, Saved { x, n1, q, k, v, probs, merged, x1, n2, f, u }))
    }

    /// Takes the gradient of the layer's output. Returns the gradient of its input, and of its
    /// weights in the order of `weights`.
    fn layer_backward(&self, l: &Layer, hs: Heads, s: Saved, g: Tensor) -> Result<(Tensor, [Tensor; 6])> {
        let h = self.cfg.hidden;
        let n = g.dim(0)?;
        let d_ff_out = t_mul(&g, &s.u)?;
        let gu = g.matmul(&l.ff_out)?;
        let gf = run("glu_bwd", &[&s.f, &gu], &[], (n, 2 * h), n * h, P { a: h as u32, ..P::default() })?;
        let d_ff_in = t_mul(&gf, &s.n2)?;
        let g = (g + norm_bwd(&s.x1, &s.n2, &gf.matmul(&l.ff_in)?)?)?;

        let d_attn_out = t_mul(&g, &s.merged)?;
        let go = hs.split(&g.matmul(&l.attn_out)?, 0.0)?;
        let g_probs = mul_t(&go, &s.v)?;
        let gv = hs.merge(&t_mul(&s.probs, &go)?, 0.0)?;
        let rows = hs.batch * hs.heads * hs.time;
        let gs = run("attend_bwd", &[&s.probs, &g_probs], &[], s.probs.shape(), rows, hs.attend_params())?;
        let gq = hs.merge(&gs.matmul(&s.k)?, -1.0)?;
        let gk = hs.merge(&t_mul(&gs, &s.q)?, -1.0)?;
        let (d_wq, d_wk, d_wv) = (t_mul(&gq, &s.n1)?, t_mul(&gk, &s.n1)?, t_mul(&gv, &s.n1)?);
        let g_n1 = ((gq.matmul(&l.wq)? + gk.matmul(&l.wk)?)? + gv.matmul(&l.wv)?)?;
        let g = (g + norm_bwd(&s.x, &s.n1, &g_n1)?)?;
        Ok((g, [d_wq, d_wk, d_wv, d_attn_out, d_ff_in, d_ff_out]))
    }

    fn heads(&self, batch: usize, time: usize, start: usize) -> Result<Heads> {
        let ctx = self.cfg.ctx;
        ensure!(start + time <= ctx, "{} tokens do not fit in a window of {ctx}", start + time);
        Ok(Heads { batch, time, heads: self.cfg.heads, size: self.cfg.dim / self.cfg.heads, start })
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        let (n, d) = (ids.elem_count(), self.cfg.dim);
        run("embed", &[&ids.flatten_all()?, &self.embed], &[], (n, d), n * d, P { a: d as u32, ..P::default() })
    }

    /// Token ids `(batch, time)` -> scores for the next token `(batch * time, vocab)`.
    /// With a cache, `ids` continue the tokens that are already in it.
    pub fn forward(&self, ids: &Tensor, mut cache: Option<&mut Cache>) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let hs = self.heads(b, t, cache.as_ref().map_or(0, |c| c.len()))?;
        let mut x = self.embed(ids)?;
        for (i, l) in self.layers.iter().enumerate() {
            let old = cache.as_ref().and_then(|c| c.layers.get(i));
            let (out, saved) = self.layer_forward(l, hs, x, old)?;
            x = out;
            if let Some(c) = cache.as_mut() {
                let kv = (saved.k, saved.v);
                if i < c.layers.len() { c.layers[i] = kv } else { c.layers.push(kv) }
            }
        }
        mul_t(&norm(&x)?, &self.embed)
    }

    /// How badly each of `targets (batch * time)` is predicted from `ids (batch, time)`:
    /// minus the logarithm of its probability.
    pub fn token_losses(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor> {
        let scores = self.forward(ids, None)?;
        let (n, v) = scores.dims2()?;
        let weights = Tensor::zeros(n, DType::F32, ids.device())?;
        run("loss", &[targets, &weights], &[&scores], n, n, P { a: v as u32, ..P::default() })
    }

    /// Mean loss for predicting `targets (batch * time)` from `ids (batch, time)`.
    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor> {
        Ok(self.token_losses(ids, targets)?.mean_all()?)
    }

    /// The sum of `weight * loss` over all targets, and its gradient for every weight of the model
    /// in the order of `weights`.
    pub fn gradients(&self, ids: &Tensor, targets: &Tensor, weight: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let (b, t) = ids.dims2()?;
        let hs = self.heads(b, t, 0)?;
        let mut x = self.embed(ids)?;
        let mut saved = vec![];
        for l in &self.layers {
            let (out, s) = self.layer_forward(l, hs, x, None)?;
            x = out;
            saved.push(s);
        }
        let y = norm(&x)?;
        let scores = mul_t(&y, &self.embed)?;
        let (n, v) = scores.dims2()?;
        // This also turns the scores into their gradient.
        let each = run("loss", &[targets, weight], &[&scores], n, n, P { a: v as u32, ..P::default() })?;
        let loss = (each * weight)?.sum_all()?;
        let d_embed = t_mul(&scores, &y)?;
        let mut g = norm_bwd(&x, &y, &scores.matmul(&self.embed)?)?;
        drop(scores);

        let mut grads = vec![];
        for l in self.layers.iter().rev() {
            let (next, d) = self.layer_backward(l, hs, saved.pop().unwrap(), g)?;
            g = next;
            grads.push(d);
        }
        let p = P { a: self.cfg.dim as u32, ..P::default() };
        run("embed_bwd", &[&ids.flatten_all()?, &g], &[&d_embed], 1, g.elem_count(), p)?;
        Ok((loss, std::iter::once(d_embed).chain(grads.into_iter().rev().flatten()).collect()))
    }

    /// The same model with more room to learn: it gives the same answers as before, but has the
    /// larger size `cfg`.
    ///
    /// New parts start without any effect, because whatever they write is zero. All weights shrink
    /// by `k`, which makes up for the normalization now averaging over more numbers.
    pub fn grow(&self, cfg: Config, dev: &Device) -> Result<Self> {
        let old = &self.cfg;
        ensure!(cfg.vocab == old.vocab, "a model cannot change its word pieces");
        ensure!(
            cfg.dim >= old.dim && cfg.layers >= old.layers && cfg.hidden >= old.hidden,
            "the new model must not be smaller than the one it starts from"
        );
        ensure!(cfg.dim / cfg.heads == old.dim / old.heads, "the sizes do not fit together");
        if (cfg.dim, cfg.layers, cfg.hidden) == (old.dim, old.layers, old.hidden) {
            return Ok(Self { cfg, ..self.clone() });
        }
        let k = (old.dim as f32 / cfg.dim as f32).sqrt();
        // Puts `a` into the larger `b`. `row` says where its rows go. The rest of `b` stays random,
        // or becomes zero for weights that write to the main path.
        let put = |a: &Tensor, b: &Tensor, row: &dyn Fn(usize) -> usize, writes: bool| -> Result<Tensor> {
            let (from, to) = (a.dims2()?, b.dims2()?);
            let a: Vec<f32> = a.flatten_all()?.to_vec1()?;
            let mut out = if writes { vec![0.0; to.0 * to.1] } else { b.flatten_all()?.to_vec1()? };
            for (i, line) in a.chunks(from.1).enumerate() {
                let start = row(i) * to.1;
                for (o, v) in out[start..].iter_mut().zip(line) {
                    *o = v * k;
                }
            }
            Ok(Tensor::from_vec(out, to, dev)?)
        };
        let same = |i: usize| i;
        // The first layer halves are the gates, the second halves the values.
        let halves = |i: usize| if i < old.hidden { i } else { i - old.hidden + cfg.hidden };
        let mut new = Self::new(cfg.clone(), dev)?;
        new.embed = put(&self.embed, &new.embed, &same, true)?;
        for (i, b) in new.layers.iter_mut().enumerate() {
            let Some(a) = self.layers.get(i) else {
                b.attn_out = b.attn_out.zeros_like()?;
                b.ff_out = b.ff_out.zeros_like()?;
                continue;
            };
            *b = Layer {
                wq: put(&a.wq, &b.wq, &same, false)?,
                wk: put(&a.wk, &b.wk, &same, false)?,
                wv: put(&a.wv, &b.wv, &same, false)?,
                attn_out: put(&a.attn_out, &b.attn_out, &same, true)?,
                ff_in: put(&a.ff_in, &b.ff_in, &halves, false)?,
                ff_out: put(&a.ff_out, &b.ff_out, &same, true)?,
            };
        }
        Ok(new)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        save_tensors(&self.weights().into_iter().map(|(n, t)| (n, t.clone())).collect(), path)
    }

    pub fn load(cfg: Config, path: &Path, dev: &Device) -> Result<Self> {
        let mut model = Self::new(cfg, dev)?;
        let mut map = candle_core::safetensors::load(path, dev)
            .with_context(|| format!("cannot load {}", path.display()))?;
        let names: Vec<String> = model.weights().into_iter().map(|(n, _)| n).collect();
        for (name, t) in names.into_iter().zip(model.weights_mut()) {
            let new = map.remove(&name).with_context(|| format!("{name} is missing in the model file"))?;
            ensure!(new.shape() == t.shape() && new.dtype() == DType::F32, "{name} has a wrong shape");
            *t = new;
        }
        Ok(model)
    }
}

/// Writes to a temporary file first, so that a crash cannot damage an existing checkpoint.
pub fn save_tensors(map: &HashMap<String, Tensor>, path: &Path) -> Result<()> {
    let tmp = path.with_extension("tmp");
    candle_core::safetensors::save(map, &tmp)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Device {
        Device::new_metal(0).unwrap()
    }

    fn tiny(dev: &Device) -> Model {
        Model::new(Config { vocab: 20, ctx: 12, dim: 16, layers: 2, heads: 2, hidden: 24 }, dev).unwrap()
    }

    fn ids(rows: usize, v: &[u32], dev: &Device) -> Tensor {
        Tensor::from_vec(v.to_vec(), (rows, v.len() / rows), dev).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn assert_close(a: &[f32], b: &[f32], eps: f32) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < eps));
    }

    #[test]
    fn sizes_have_the_stated_parameters() {
        for (s, want) in [(Size::Tiny, 5.2), (Size::Small, 13.8), (Size::Medium, 17.3), (Size::Large, 29.4)] {
            let n = Config::new(s, 8192, 256).param_count();
            assert!((n as f64 / 1e6 - want).abs() < 0.1, "{s:?} has {n}");
        }
        let m = tiny(&gpu());
        assert_eq!(m.cfg.param_count(), m.weights().iter().map(|(_, t)| t.elem_count()).sum::<usize>());
    }

    #[test]
    fn cannot_see_the_future() {
        let dev = gpu();
        let m = tiny(&dev);
        let a = flat(&m.forward(&ids(1, &[1, 2, 3, 4, 5], &dev), None).unwrap());
        let b = flat(&m.forward(&ids(1, &[1, 2, 3, 9, 9], &dev), None).unwrap());
        assert_close(&a[..60], &b[..60], 1e-5);
        assert!((a[60] - b[60]).abs() > 1e-6);
    }

    #[test]
    fn order_of_the_words_matters() {
        let dev = gpu();
        let m = tiny(&dev);
        let a = flat(&m.forward(&ids(1, &[1, 2, 3], &dev), None).unwrap());
        let b = flat(&m.forward(&ids(1, &[2, 1, 3], &dev), None).unwrap());
        assert!(a[40..].iter().zip(&b[40..]).any(|(x, y)| (x - y).abs() > 1e-6));
    }

    #[test]
    fn rows_of_a_batch_are_independent() {
        let dev = gpu();
        let m = tiny(&dev);
        let both = flat(&m.forward(&ids(2, &[1, 2, 3, 4, 5, 6], &dev), None).unwrap());
        let second = flat(&m.forward(&ids(1, &[4, 5, 6], &dev), None).unwrap());
        assert_close(&both[60..], &second, 1e-5);
    }

    #[test]
    fn cache_gives_the_same_answer() {
        let dev = gpu();
        let m = tiny(&dev);
        let full = flat(&m.forward(&ids(1, &[1, 2, 3, 4, 5, 6], &dev), None).unwrap());
        let mut c = Cache::default();
        m.forward(&ids(1, &[1, 2, 3], &dev), Some(&mut c)).unwrap();
        m.forward(&ids(1, &[4], &dev), Some(&mut c)).unwrap();
        let last = flat(&m.forward(&ids(1, &[5, 6], &dev), Some(&mut c)).unwrap());
        assert_close(&full[80..], &last, 1e-4);
    }

    /// Without the graphics chip, as on Windows, the model must give the same answers.
    #[test]
    fn the_processor_gives_the_same_answers() {
        let (dev, cpu) = (gpu(), Device::Cpu);
        let m = tiny(&dev);
        let path = std::env::temp_dir().join(format!("chat-ai-cpu-{}.safetensors", std::process::id()));
        m.save(&path).unwrap();
        let on_cpu = Model::load(m.cfg.clone(), &path, &cpu).unwrap();
        std::fs::remove_file(&path).unwrap();
        let rows = [1, 2, 3, 4, 5, 6];
        let want = flat(&m.forward(&ids(2, &rows, &dev), None).unwrap());
        assert_close(&flat(&on_cpu.forward(&ids(2, &rows, &cpu), None).unwrap()), &want, 1e-4);
        let full = flat(&m.forward(&ids(1, &rows, &dev), None).unwrap());
        let mut c = Cache::default();
        on_cpu.forward(&ids(1, &[1, 2, 3], &cpu), Some(&mut c)).unwrap();
        let last = flat(&on_cpu.forward(&ids(1, &[4, 5, 6], &cpu), Some(&mut c)).unwrap());
        assert_close(&last, &full[60..], 1e-4);
    }

    /// The loss kernel against a plain calculation on the processor.
    #[test]
    fn loss_is_cross_entropy() {
        let dev = gpu();
        let m = tiny(&dev);
        let x = ids(1, &[1, 2, 3], &dev);
        let z = flat(&m.forward(&x, None).unwrap());
        let targets = [2usize, 3, 4];
        let want: f32 = (0..3)
            .map(|r| {
                let row = &z[r * 20..(r + 1) * 20];
                row.iter().map(|v| v.exp()).sum::<f32>().ln() - row[targets[r]]
            })
            .sum::<f32>() / 3.0;
        let y = Tensor::new(&[2u32, 3, 4], &dev).unwrap();
        assert!((m.loss(&x, &y).unwrap().to_scalar::<f32>().unwrap() - want).abs() < 1e-5);
    }

    #[test]
    fn a_grown_model_gives_the_same_answers_and_can_learn() {
        let dev = gpu();
        let mut m = tiny(&dev);
        for t in m.weights_mut() {
            *t = (&*t * 10.0).unwrap();
        }
        let x = ids(2, &[1, 2, 3, 4, 7, 1, 2, 9], &dev);
        let before = flat(&m.forward(&x, None).unwrap());
        let cfg = Config { vocab: 20, ctx: 16, dim: 24, layers: 3, heads: 3, hidden: 40 };
        let big = m.grow(cfg.clone(), &dev).unwrap();
        assert_eq!(big.cfg, cfg);
        assert_close(&before, &flat(&big.forward(&x, None).unwrap()), 1e-2);
        assert!(big.grow(m.cfg.clone(), &dev).is_err());
        // The new parts are not stuck at zero: what they write gets a gradient.
        let y = Tensor::new(&[2u32, 3, 4, 5, 1, 2, 9, 9], &dev).unwrap();
        let (_, grads) = big.gradients(&x, &y, &Tensor::full(0.125f32, 8, &dev).unwrap()).unwrap();
        for ((name, _), g) in big.weights().iter().zip(&grads) {
            if name.ends_with("attn_out") || name.ends_with("ff_out") {
                assert!(flat(g).iter().any(|v| v.abs() > 1e-6), "{name}");
            }
        }
    }

    /// Checks the whole hand-written backward pass against numerical gradients.
    #[test]
    fn gradients_match_finite_differences() {
        let dev = gpu();
        let mut m = tiny(&dev);
        // Larger weights than at the start of a training, so that every path has a clear gradient.
        let scale = |t: &mut Tensor, k: f64| *t = (&*t * k).unwrap();
        scale(&mut m.embed, 20.0);
        for l in &mut m.layers {
            for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.ff_in] {
                scale(t, 15.0);
            }
            scale(&mut l.attn_out, 30.0);
            scale(&mut l.ff_out, 30.0);
        }
        let x = ids(2, &[1, 2, 3, 4, 7, 1, 2, 9], &dev);
        let y = Tensor::new(&[2u32, 3, 4, 5, 1, 2, 9, 9], &dev).unwrap();
        // Different weights per token, also negative ones as in reinforcement learning.
        let each = Tensor::new(&[0.2f32, 0.1, 0.0, 0.3, -0.1, 0.2, -0.2, 0.1], &dev).unwrap();
        let (_, grads) = m.gradients(&x, &y, &each).unwrap();
        for (i, (name, w)) in m.weights().into_iter().enumerate() {
            let (g, v) = (flat(&grads[i]), flat(w));
            let size = g.iter().map(|g| g * g).sum::<f32>().sqrt();
            assert!(size > 1e-3, "{name} has no gradient");
            // The slope of the loss along a direction of length 1.
            let slope = |dir: &[f32]| {
                let at = |step: f32| {
                    let moved = v.iter().zip(dir).map(|(v, d)| v + step * d).collect();
                    let mut changed = m.clone();
                    *changed.weights_mut()[i] = Tensor::from_vec(moved, w.shape(), &dev).unwrap();
                    let all = changed.token_losses(&x, &y).unwrap();
                    (all * &each).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap()
                };
                (at(0.0025) - at(-0.0025)) / 0.005
            };
            let all: Vec<f32> = g.iter().map(|g| g / size).collect();
            assert!((slope(&all) / size - 1.0).abs() < 0.01, "{name}: {} vs {size}", slope(&all));
            // Single weights, spread over the whole tensor, so that no part can be missing.
            for k in (0..12).map(|k| (k * 7919 + 3) % g.len()) {
                let mut one = vec![0.0; g.len()];
                one[k] = 1.0;
                let s = slope(&one);
                assert!((s - g[k]).abs() < 1e-3 + 0.01 * size, "{name}[{k}]: {s} vs {}", g[k]);
            }
        }
    }
}
