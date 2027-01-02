//! Runs our own Metal kernels (`kernels.metal`) on candle tensors. Without Apple's graphics chip,
//! as on Windows, the kernels that answering needs run on the processor instead.

use anyhow::{Result, bail};
use candle_core::{Device, Shape, Tensor};
#[cfg(target_os = "macos")]
use {
    anyhow::{Context, ensure},
    candle_core::op::BackpropOp,
    candle_core::{DType, MetalStorage, Storage},
    candle_metal_kernels::metal::ComputePipeline,
    objc2_metal::MTLSize,
    std::collections::HashMap,
    std::sync::{LazyLock, Mutex},
};

/// Settings of a kernel. What each field means is written next to the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct P {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Compiled kernels by name.
#[cfg(target_os = "macos")]
static PIPELINES: LazyLock<Mutex<HashMap<&str, ComputePipeline>>> = LazyLock::new(Default::default);

#[cfg(target_os = "macos")]
fn pipeline(dev: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let mut all = PIPELINES.lock().unwrap();
    if all.is_empty() {
        let lib = dev.metal_device().new_library_with_source(include_str!("kernels.metal"), None)?;
        for k in [
            "norm", "norm_bwd", "split", "merge", "attend", "attend_bwd", "glu", "glu_bwd", "loss", "embed",
            "embed_bwd", "adam",
        ] {
            let f = lib.get_function(k, None)?;
            all.insert(k, dev.metal_device().new_compute_pipeline_state_with_function(&f)?);
        }
    }
    all.get(name).cloned().with_context(|| format!("no kernel {name}"))
}

/// Runs `kernel` with `threads` threads and returns its new output tensor. The kernel gets the
/// `inputs`, then the tensors it `changes` in place, then the output, then `p`.
pub fn run(
    kernel: &'static str,
    inputs: &[&Tensor],
    changes: &[&Tensor],
    out: impl Into<Shape>,
    threads: usize,
    p: P,
) -> Result<Tensor> {
    let shape = out.into();
    match inputs[0].device() {
        Device::Cpu => on_cpu(kernel, inputs, shape, p),
        #[cfg(target_os = "macos")]
        Device::Metal(dev) => on_metal(dev, kernel, inputs, changes, shape, threads, p),
        _ => {
            let _ = (changes, threads);
            bail!("{kernel}: this device is not supported")
        }
    }
}

#[cfg(target_os = "macos")]
fn on_metal(
    dev: &candle_core::MetalDevice,
    kernel: &'static str,
    inputs: &[&Tensor],
    changes: &[&Tensor],
    shape: Shape,
    threads: usize,
    p: P,
) -> Result<Tensor> {
    let count = shape.elem_count();
    let pipe = pipeline(dev, kernel)?;
    let result = dev.allocate_buffer(count * 4)?;
    let tensors: Vec<_> = inputs.iter().chain(changes).map(|t| t.storage_and_layout()).collect();
    {
        let guard = dev.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        for (i, (storage, layout)) in tensors.iter().enumerate() {
            let Storage::Metal(s) = &**storage else { bail!("{kernel}: tensor is not on the GPU") };
            ensure!(layout.is_contiguous(), "{kernel}: tensor {i} is not contiguous");
            let offset = layout.start_offset() * 4; // Only 4-byte types are used.
            if i < inputs.len() {
                enc.set_input_buffer(i, Some(s.buffer()), offset);
            } else {
                enc.set_output_buffer(i, Some(s.buffer()), offset);
            }
        }
        enc.set_output_buffer(tensors.len(), Some(&result), 0);
        enc.set_bytes(tensors.len() + 1, &p);
        let size = |width| MTLSize { width, height: 1, depth: 1 };
        enc.dispatch_threads(size(threads), size(pipe.max_total_threads_per_threadgroup().min(256)));
    }
    drop(tensors);
    let storage = MetalStorage::new(result, dev.clone(), count, DType::F32);
    Ok(Tensor::from_storage(Storage::Metal(storage), shape, BackpropOp::none(), false))
}

/// Rotary position, as in `kernels.metal`: turns each pair (v[i], v[i + half]) by an angle that
/// grows with the position.
fn rotate_copy(from: &[f32], to: &mut [f32], pos: usize, sign: f32) {
    if sign == 0.0 {
        to.copy_from_slice(from);
        return;
    }
    let half = from.len() / 2;
    for i in 0..half {
        let angle = sign * pos as f32 * (-9.210340372f32 * i as f32 / half as f32).exp();
        let (s, c) = angle.sin_cos();
        let (u, v) = (from[i], from[i + half]);
        to[i] = u * c - v * s;
        to[i + half] = u * s + v * c;
    }
}

/// The kernels that answering needs, on the processor. Each does what its Metal version does.
fn on_cpu(kernel: &str, inputs: &[&Tensor], shape: Shape, p: P) -> Result<Tensor> {
    let values = |t: &Tensor| t.flatten_all().and_then(|t| t.to_vec1::<f32>());
    let (a, b, c, d) = (p.a as usize, p.b as usize, p.c as usize, p.d as usize);
    let mut y = vec![0f32; shape.elem_count()];
    match kernel {
        "embed" => return Ok(inputs[1].index_select(&inputs[0].flatten_all()?, 0)?.reshape(shape)?),
        "norm" => {
            let x = values(inputs[0])?;
            for (x, y) in x.chunks(a).zip(y.chunks_mut(a)) {
                let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / a as f32 + 1e-5).sqrt();
                y.iter_mut().zip(x).for_each(|(y, x)| *y = x * s);
            }
        }
        "split" | "merge" => {
            let x = values(inputs[0])?;
            for r in 0..y.len() / c {
                let (h, t, batch) = (r % a, r / a % b, r / a / b);
                let heads = ((batch * a + h) * b + t) * c;
                let (from, to) = if kernel == "split" { (r * c, heads) } else { (heads, r * c) };
                rotate_copy(&x[from..from + c], &mut y[to..to + c], t + d, p.w);
            }
        }
        "attend" => {
            let s = values(inputs[0])?;
            for (r, (s, y)) in s.chunks(b).zip(y.chunks_mut(b)).enumerate() {
                let seen = d + r % a + 1;
                let top = s[..seen].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let mut sum = 0.0;
                for i in 0..seen {
                    y[i] = ((s[i] - top) * p.w).exp();
                    sum += y[i];
                }
                y[..seen].iter_mut().for_each(|v| *v /= sum);
            }
        }
        "glu" => {
            let f = values(inputs[0])?;
            for (i, y) in y.iter_mut().enumerate() {
                let j = i + i / a * a;
                let u = f[j];
                *y = u / (1.0 + (-u).exp()) * f[j + a];
            }
        }
        _ => bail!("training needs a Mac with Apple silicon"),
    }
    Ok(Tensor::from_vec(y, shape, &Device::Cpu)?)
}
