use super::Activation;
use crate::{Result, stacks::gpu};
use kernite_cuda::{Cuda, Grid};

pub(crate) fn value(kind: &str, x: f64) -> f64 {
    let sigmoid = || 1.0 / (1.0 + (-x).exp());
    let softplus = || x.exp().ln_1p();
    match kind {
        "relu" => x.max(0.0),
        "leaky-relu" => x.max(0.01 * x),
        "relu6" => x.clamp(0.0, 6.0),
        "relu-squared" => x.max(0.0).powi(2),
        "elu" => {
            if x > 0.0 {
                x
            } else {
                x.exp_m1()
            }
        }
        "selu" => {
            1.0507009874
                * if x > 0.0 {
                    x
                } else {
                    1.6732632424 * x.exp_m1()
                }
        }
        "gelu" => 0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x.powi(3))).tanh()),
        "silu" => x * sigmoid(),
        "tanh" => x.tanh(),
        "sigmoid" => sigmoid(),
        "softplus" => softplus(),
        "softsign" => x / (1.0 + x.abs()),
        "hard-tanh" => x.clamp(-1.0, 1.0),
        "hard-sigmoid" => ((x + 3.0) / 6.0).clamp(0.0, 1.0),
        "hard-swish" => x * ((x + 3.0) / 6.0).clamp(0.0, 1.0),
        "mish" => x * softplus().tanh(),
        "sine" => x.sin(),
        "gaussian" => (-x * x).exp(),
        "abs" => x.abs(),
        "identity" => x,
        "situ" => 4.0 * (x / 4.0).tanh() * sigmoid(),
        _ => panic!("unrecognized activation {kind}"),
    }
}

#[test]
#[ignore = "requires NVIDIA CUDA"]
fn gpu_activations_and_both_gate_derivatives_match_fp64() -> Result<()> {
    let cuda = Cuda::new()?;
    let kernels = gpu::Kernels::load(&cuda)?;
    let xs = [-6.25, -4.25, -1.85, -0.25, 0.375, 1.625, 4.5, 6.75];
    let us = [0.25, -1.5, 0.5, -4.0, 5.0, -2.0, 0.5, 1.25];
    let g = cuda.upload(&xs)?;
    let u = cuda.upload(&us)?;
    let dy = cuda.upload(&[1.0f32; 8])?;
    let out = cuda.alloc::<f32>(xs.len())?;
    let dg = cuda.alloc::<f32>(xs.len())?;
    let du = cuda.alloc::<f32>(xs.len())?;
    let grid = Grid::new(1, 32);
    let eps = 1e-6;
    for name in Activation::NAMES {
        let kind = Activation::parse(name)?;
        let product = |x, u: f64| {
            value(name, x)
                * if kind == Activation::SITU {
                    25.0 * (u / 25.0).tanh()
                } else {
                    u
                }
        };
        // Every buffer contains all the pairs processed by the grid.
        unsafe {
            kernels.gate::<false>(
                grid,
                out.ptr(),
                du.ptr(),
                g.ptr(),
                u.ptr(),
                dy.ptr(),
                8,
                kind.0,
            )?;
            kernels.gate::<true>(
                grid,
                dg.ptr(),
                du.ptr(),
                g.ptr(),
                u.ptr(),
                dy.ptr(),
                8,
                kind.0,
            )?;
        }
        let (out, dg, du) = (out.read()?, dg.read()?, du.read()?);
        for i in 0..xs.len() {
            let x = f64::from(xs[i]);
            let u = f64::from(us[i]);
            let reference = [
                product(x, u),
                (product(x + eps, u) - product(x - eps, u)) / (2.0 * eps),
                (product(x, u + eps) - product(x, u - eps)) / (2.0 * eps),
            ];
            for (got, want) in [out[i], dg[i], du[i]].into_iter().zip(reference) {
                assert!(
                    (f64::from(got) - want).abs() < 2e-5 * want.abs().max(1.0),
                    "{name} at {x}, {u}: {got} versus {want}"
                );
            }
        }
    }
    Ok(())
}
