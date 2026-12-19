//! Runs our own Metal kernels (`kernels.metal`) on candle tensors.

use anyhow::{Context, Result, bail, ensure};
use candle_core::op::BackpropOp;
use candle_core::{DType, Device, MetalStorage, Shape, Storage, Tensor};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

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
static PIPELINES: LazyLock<Mutex<HashMap<&str, ComputePipeline>>> = LazyLock::new(Default::default);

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
    let Device::Metal(dev) = inputs[0].device() else { bail!("this program needs the graphics chip") };
    let shape = out.into();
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
