//! Paired comparison on rotated 128-vectors. Build with rustc --edition=2024 -O.
mod codebook;
mod codebook_evaluation;
mod coupling;
mod coupling_evaluation;
mod frontier;
mod frontier_evaluation;
mod mixture_grid;
mod pivotal;
mod regroup;
mod regroup_evaluation;
mod sequential;
mod sequential_evaluation;
use mixture_grid::{FP4, Grids, WEIGHTS};
use std::array;
use std::f64::consts::TAU;

const N: usize = 128;
const G: usize = N / 16;
const SEED: u64 = 20261204;

struct Rng(u64);
impl Rng {
    fn next_word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn unit(word: u64) -> f64 {
        (word >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self) -> f64 {
        Self::unit(self.next_word())
    }

    fn gaussian(&mut self) -> [f64; N] {
        let mut out = [0.; N];
        for pair in out.chunks_exact_mut(2) {
            let r = (-2. * (-self.uniform()).ln_1p()).sqrt();
            let (s, c) = (TAU * self.uniform()).sin_cos();
            pair.copy_from_slice(&[r * c, r * s]);
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Choice {
    lo: usize,
    hi: usize,
    weight: usize,
    loss: f64,
}

struct Estimate {
    mse: f64,
    draw: [f64; N],
}
impl Default for Estimate {
    fn default() -> Self {
        Self {
            mse: 0.,
            draw: [0.; N],
        }
    }
}

fn scaled_group(grids: &Grids, x: &[f64; 16], coin: f64, t: f64, choice: Choice) -> [f64; 16] {
    let curve = grids.curve(choice.lo, choice.hi, choice.weight);
    array::from_fn(|i| t * curve.cell(x[i].abs()).sample(coin, x[i] < 0.))
}

fn search(grids: &Grids, y: &[f64; N], maximum: f64, coins: &[f64; G], cap: f64) -> [Estimate; 4] {
    let mut out = array::from_fn(|_| Estimate::default());
    let t = maximum / (6. * cap);
    for (g, group) in y.chunks_exact(16).enumerate() {
        let x: [f64; 16] = array::from_fn(|j| group[j] / maximum * (6. * cap));
        let mag = x.map(f64::abs);
        let peak = mag.iter().copied().fold(0., f64::max);
        let first = grids.scales.partition_point(|s| 6. * s < peak).max(1);
        let ceiling = Choice {
            lo: first,
            hi: first,
            weight: 1,
            loss: grids.curve(first, first, 1).group_mse(&mag),
        };
        let mut fixed = ceiling;
        let mut equal = ceiling;
        let mut mixture = ceiling;
        // Search a neighborhood of the ordinary upward scale in E4M3 code order.
        for hi in first..=(first + 6).min(126) {
            for lo in first.saturating_sub(4).max(1)..=hi {
                for (index, &weight) in WEIGHTS.iter().enumerate() {
                    if lo == hi && index != 1 {
                        continue;
                    }
                    if 6. * (weight * grids.scales[lo] + (1. - weight) * grids.scales[hi]) < peak {
                        continue;
                    }
                    let loss = grids.curve(lo, hi, index).group_mse(&mag);
                    let candidate = Choice {
                        lo,
                        hi,
                        weight: index,
                        loss,
                    };
                    if lo == hi && loss < fixed.loss {
                        fixed = candidate;
                    }
                    if index == 1 && loss < equal.loss {
                        equal = candidate;
                    }
                    if loss < mixture.loss {
                        mixture = candidate;
                    }
                }
            }
        }
        for (method, choice) in out.iter_mut().zip([ceiling, fixed, equal, mixture]) {
            method.mse += t * t * choice.loss / G as f64;
            method.draw[16 * g..16 * (g + 1)]
                .copy_from_slice(&scaled_group(grids, &x, coins[g], t, choice));
        }
    }
    out
}

fn neighbors(grid: &[f64], x: f64) -> (f64, f64) {
    let i = grid.partition_point(|v| *v < x);
    let hi = grid[i.min(grid.len() - 1)];
    let lo = if hi == x {
        hi
    } else {
        grid[i.saturating_sub(1)]
    };
    (lo, hi)
}

fn nearest(grid: &[f64], x: f64) -> f64 {
    let (a, b) = neighbors(grid, x);
    if x - a <= b - x { a } else { b }
}

fn ms_eden(grids: &Grids, y: &[f64; N], maximum: f64, coins: &[f64; G]) -> Estimate {
    let mut out = Estimate::default();
    let s = 6. * (16. / 17.) / 0.93;
    let t = maximum / (s * 256.);
    for (g, group) in y.chunks_exact(16).enumerate() {
        let peak = group.iter().map(|x| x.abs()).fold(0., f64::max);
        let scale = nearest(&grids.scales, peak / maximum * 256.);
        if scale == 0. {
            out.mse += group.iter().map(|v| v * v).sum::<f64>() / N as f64;
            continue;
        }
        let code: [f64; 16] = array::from_fn(|j| {
            let z = group[j] / (scale * t);
            let (a, b) = neighbors(&FP4, z.abs());
            if z < 0. {
                if z.abs() - a < b - z.abs() { -a } else { -b }
            } else {
                nearest(&FP4, z)
            }
        });
        let norm = group.iter().map(|v| v * v).sum::<f64>();
        let dot = group
            .iter()
            .zip(code)
            .map(|(v, c)| v * c * t * scale)
            .sum::<f64>();
        let target = if dot == 0. { 0. } else { scale * norm / dot };
        let (a, b) = neighbors(&grids.scales, target);
        let p = if a == b { 0. } else { (target - a) / (b - a) };
        for j in 0..16 {
            let a = code[j] * t * a;
            let b = code[j] * t * b;
            out.draw[g * 16 + j] = if coins[g] < p { b } else { a };
            out.mse += ((1. - p) * (a - group[j]).powi(2) + p * (b - group[j]).powi(2)) / N as f64;
        }
    }
    out
}

fn evaluate(grids: &Grids, y: &[f64; N], coins: &[f64; G]) -> [Estimate; 5] {
    let maximum = y.iter().map(|x| x.abs()).fold(0., f64::max);
    if maximum == 0. {
        return array::from_fn(|_| Estimate::default());
    }
    let [ceil, fixed, equal, mixture] = search(grids, y, maximum, coins, 448.);
    let [_, other_fixed, other_equal, other_mixture] = search(grids, y, maximum, coins, 256.);
    let better = |a: Estimate, b: Estimate| if a.mse <= b.mse { a } else { b };
    [
        ms_eden(grids, y, maximum, coins),
        ceil,
        better(fixed, other_fixed),
        better(equal, other_equal),
        better(mixture, other_mixture),
    ]
}

#[derive(Clone, Copy, Default)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn add(&mut self, v: f64) {
        self.n += 1;
        let delta = v - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (v - self.mean);
    }
    fn se(&self) -> f64 {
        (self.m2 / self.n as f64 / (self.n - 1) as f64).sqrt()
    }
}

fn dot(x: &[f64; N], y: &[f64; N]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--frontier") {
        frontier_evaluation::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--sequential") {
        sequential_evaluation::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--couple") {
        coupling_evaluation::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--regroup") {
        regroup_evaluation::run();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--codebook") {
        codebook_evaluation::run();
        return;
    }
    let samples: usize = std::env::args()
        .nth(1)
        .map_or(20000, |v| v.parse().expect("number of pairs"));
    assert!(samples >= 2);
    let grids = Grids::new();
    let mut inputs = Rng(SEED);
    let mut coins = Rng(SEED ^ 0x485da976ec377cb1);
    let mut mse = [Moments::default(); 5];
    let mut product = [Moments::default(); 5];
    let mut gain = Moments::default();
    let mut dot_gain = Moments::default();
    for _ in 0..samples {
        let a = inputs.gaussian();
        let b = inputs.gaussian();
        let x = evaluate(&grids, &a, &array::from_fn(|_| coins.uniform()));
        let y = evaluate(&grids, &b, &array::from_fn(|_| coins.uniform()));
        let target = dot(&a, &b);
        let losses: [f64; 5] = array::from_fn(|i| (x[i].mse + y[i].mse) / 2.);
        let errors: [f64; 5] = array::from_fn(|i| (dot(&x[i].draw, &y[i].draw) - target).powi(2));
        for i in 0..5 {
            mse[i].add(losses[i]);
            product[i].add(errors[i]);
        }
        gain.add(losses[1] - losses[4]);
        dot_gain.add(errors[1] - errors[4]);
    }
    println!("Gaussian pairs {samples}, dimension {N}, seed {SEED}");
    println!("method   coordinate-MSE(SE)   dot-MSE(SE)");
    for (i, name) in [
        "MS-EDEN",
        "ceiling",
        "best fixed",
        "equal mixture",
        "scale mixture",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "{name:14} {:.7} ({:.7})   {:.5} ({:.5})",
            mse[i].mean,
            mse[i].se(),
            product[i].mean,
            product[i].se()
        );
    }
    println!(
        "paired ceiling minus mixture: {:.7} ({:.7})   {:.5} ({:.5})",
        gain.mean,
        gain.se(),
        dot_gain.mean,
        dot_gain.se()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_represents_the_correlated_rounding_witness_exactly() {
        let grids = Grids::new();
        let y = array::from_fn(|j| if j % 16 == 0 { 6. } else { 0.75 });
        for u in [0.125, 0.875] {
            let [_, ceil, fixed, _, mixture] = evaluate(&grids, &y, &[u; G]);
            assert!((ceil.mse - 15. / 256.).abs() < 1e-12);
            assert_eq!(fixed.mse, 0.);
            assert_eq!(mixture.mse, 0.);
            assert_eq!(mixture.draw, y);
        }
    }

    #[test]
    fn zero_tiny_and_mixed_sign_groups_are_covered() {
        let grids = Grids::new();
        assert!(
            evaluate(&grids, &[0.; N], &[0.5; G])
                .iter()
                .all(|e| e.mse == 0. && e.draw == [0.; N])
        );
        let y = array::from_fn(|j| match j / 16 {
            0 => 1.,
            1 => -1e-10,
            2 => {
                if j % 2 == 0 {
                    0.125
                } else {
                    -0.375
                }
            }
            _ => 0.,
        });
        let [_, ceil, fixed, equal, mixture] = evaluate(&grids, &y, &[0.55; G]);
        assert!(
            0. <= mixture.mse
                && mixture.mse <= equal.mse
                && equal.mse <= fixed.mse
                && fixed.mse <= ceil.mse
        );
        assert!(mixture.draw[48..].iter().all(|v| *v == 0.));
    }
}
