//! The rate of every update and AdamW's scalars, as `capri_milli_v2` has them.

/// The rate of update `step` (from 1) of `updates` as a fraction of the peak, as in
/// `capri_milli_v2.py`: a linear warmup over the first 1% of the updates, then 1, then a cosine to
/// 0 over the last 10%, the last update included.
pub fn wsd(step: usize, updates: usize) -> f64 {
    warmed(step, updates, ((0.01 * updates as f64).round() as usize).max(1))
}

/// [`wsd`] with a warmup of `warmup` updates in place of the first 1%.
pub fn warmed(step: usize, updates: usize, warmup: usize) -> f64 {
    let cooldown = updates - (0.10 * updates as f64).round() as usize;
    if step > cooldown {
        0.5 * (1.0 + (std::f64::consts::PI * (step - cooldown) as f64 / (updates - cooldown) as f64).cos())
    } else {
        (step as f64 / warmup as f64).min(1.0)
    }
}

/// AdamW's scalars of update `step` (from 1) at the fraction `peak` of the rate, as `finish_backward` and `adamw` of
/// `capri_milli_v2.cu` make them in FP32: the decay's shrink `1 − rate · decay`, the step
/// `rate / (1 − 0.9^step)` and `√(1 − 0.98^step)`.
pub fn scalars(step: usize, peak: f64, rate: f64, decay: f64) -> [f32; 3] {
    let lr = (rate * peak) as f32;
    let bc1 = (1.0 - 0.9f64.powi(step as i32)) as f32;
    let root = (1.0 - 0.98f64.powi(step as i32)).sqrt() as f32;
    [1.0 - lr * decay as f32, lr / bc1, root]
}
