//! Products of batches of rows with a fixed matrix in FP32, and work shared by a few threads.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The outputs a panel holds side by side.
const PANEL: usize = 16;
/// The rows a kernel call takes together.
const TOGETHER: usize = 6;

/// A matrix kept output by input in the weight files, repacked into panels of [`PANEL`] outputs.
pub struct Packed {
    inputs: usize,
    outputs: usize,
    panels: Vec<[f32; PANEL]>,
}

impl Packed {
    pub fn new(weights: &[f32], outputs: usize, inputs: usize) -> Self {
        assert_eq!(weights.len(), outputs * inputs);
        let mut panels = vec![[0.0; PANEL]; outputs.div_ceil(PANEL) * inputs];
        for output in 0..outputs {
            for input in 0..inputs {
                panels[output / PANEL * inputs + input][output % PANEL] = weights[output * inputs + input];
            }
        }
        Self { inputs, outputs, panels }
    }

    /// `product[row] = matrix · rows[row]` for every row.
    pub fn apply(&self, rows: &[f32], product: &mut [f32]) {
        let count = rows.len() / self.inputs;
        assert_eq!((rows.len(), product.len()), (count * self.inputs, count * self.outputs));
        for first in (0..count).step_by(TOGETHER) {
            for (panel, weights) in self.panels.chunks_exact(self.inputs).enumerate() {
                if first + TOGETHER <= count {
                    self.kernel::<TOGETHER>(weights, rows, product, first, panel);
                } else {
                    (first..count).for_each(|row| self.kernel::<1>(weights, rows, product, row, panel));
                }
            }
        }
    }

    #[inline(always)]
    fn kernel<const ROWS: usize>(
        &self,
        weights: &[[f32; PANEL]],
        rows: &[f32],
        product: &mut [f32],
        first: usize,
        panel: usize,
    ) {
        let inputs = self.inputs;
        let row: [&[f32]; ROWS] = std::array::from_fn(|offset| &rows[(first + offset) * inputs..][..inputs]);
        let mut sums = [[0.0f32; PANEL]; ROWS];
        for (input, weight) in weights.iter().enumerate() {
            for offset in 0..ROWS {
                let value = row[offset][input];
                for lane in 0..PANEL {
                    sums[offset][lane] = weight[lane].mul_add(value, sums[offset][lane]);
                }
            }
        }
        let start = panel * PANEL;
        let width = PANEL.min(self.outputs - start);
        for (offset, sum) in sums.iter().enumerate() {
            product[(first + offset) * self.outputs + start..][..width].copy_from_slice(&sum[..width]);
        }
    }
}

/// `e^value` to FP32 rounding, written so that a loop over it runs in vector instructions.
#[inline(always)]
pub fn exponential(value: f32) -> f32 {
    /// 1.5 · 2²³: added to a small number, it leaves the nearest integer in the low bits.
    const SHIFT: f32 = 12_582_912.0;
    let value = value.clamp(-87.0, 88.0);
    let shifted = value * std::f32::consts::LOG2_E + SHIFT;
    let whole = shifted - SHIFT;
    let rest = whole.mul_add(2.121_944_4e-4, whole.mul_add(-0.693_359_4, value));
    let mut series = 1.987_569_1e-4f32;
    for coefficient in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        series = series.mul_add(rest, coefficient);
    }
    let fraction = (series * rest).mul_add(rest, rest) + 1.0;
    fraction * f32::from_bits((shifted.to_bits() << 23).wrapping_add(1.0f32.to_bits()))
}

/// Deals the numbers below `count` out in runs of `run` to `threads` threads and returns what each
/// thread's `state` held at the end.
pub fn shared<State: Send>(
    threads: usize,
    count: usize,
    run: usize,
    state: impl Fn() -> State + Sync,
    work: impl Fn(&mut State, std::ops::Range<usize>) + Sync,
) -> Vec<State> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut own = state();
                    loop {
                        let first = next.fetch_add(run, Ordering::Relaxed);
                        if first >= count {
                            return own;
                        }
                        work(&mut own, first..(first + run).min(count));
                    }
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("a thread failed")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_agree_with_the_definition() {
        let (outputs, inputs, count) = (97, 13, 11);
        let weights: Vec<f32> = (0..outputs * inputs).map(|index| (index as f32 * 0.7).sin()).collect();
        let rows: Vec<f32> = (0..count * inputs).map(|index| (index as f32 * 1.3).cos()).collect();
        let mut product = vec![0.0; count * outputs];
        Packed::new(&weights, outputs, inputs).apply(&rows, &mut product);
        for row in 0..count {
            for output in 0..outputs {
                let sum: f32 =
                    (0..inputs).map(|input| weights[output * inputs + input] * rows[row * inputs + input]).sum();
                assert!((sum - product[row * outputs + output]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn the_exponential_is_right_to_rounding() {
        for step in -8000..8000 {
            let value = step as f32 * 0.01;
            let exact = f64::from(value).exp();
            assert!((f64::from(exponential(value)) / exact - 1.0).abs() < 3e-7, "{value}");
        }
    }

    #[test]
    fn every_number_is_dealt_once() {
        let parts = shared(3, 1000, 7, Vec::new, |own: &mut Vec<usize>, range| own.extend(range));
        let mut all = parts.concat();
        all.sort_unstable();
        assert_eq!(all, (0..1000).collect::<Vec<_>>());
    }
}
