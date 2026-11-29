//! Scalar reference for the complex residual, FFN and readout normalization.

use super::{Engine, Result, weights::Projection};
use crate::suite::Shape;

fn attention_norm([a, b]: [f64; 2]) -> [f64; 2] {
    let gain = 2.0_f64.sqrt() / (a.hypot(b) + 1e-6);
    [gain * a, gain * b]
}

#[test]
#[ignore = "requires CUDA"]
fn mask92_logits_match_single_token_attention_and_ffn() -> Result<()> {
    let inputs = [0.25_f32, 2e-15, 0.0];
    let shape = Shape {
        width: 2,
        heads: 1,
        layers: 1,
        vocab: 6,
        max_length: 1,
        max_batch: 3,
    };
    let mut engine = Engine::new(shape, 1, 0)?;
    let mut weights = vec![0.0; engine.parameters.len()];
    for (token, value) in inputs.iter().enumerate() {
        weights[4 * token] = *value;
    }
    // Tied class rows expose the two real coordinates and the second imaginary coordinate.
    weights[4 * 3] = 2.0;
    weights[4 * 4 + 2] = 2.0;
    weights[4 * 5 + 3] = 2.0;
    let layer = &engine.parameters.layers[0];
    let mut set = |p: &Projection, row: usize, col: usize, value: [f32; 2]| {
        let (base, _, cols) = p.layout();
        let at = base + 2 * (row * cols + col);
        weights[at..at + 2].copy_from_slice(&value);
    };
    // Singleton complex attention has weight 1+i. O cancels it, so attention writes [0, x[0]].
    set(&layer.v, 0, 1, [1.0, 0.0]);
    set(&layer.o, 1, 1, [0.5, -0.5]);
    set(&layer.gate, 0, 0, [1.0, 1.0]);
    set(&layer.gate, 0, 1, [2.0, -1.0]);
    set(&layer.up, 0, 0, [1.0, 0.0]);
    set(&layer.down, 0, 1, [1.0, 0.0]);
    engine.restore(&weights)?;
    engine.forward(&[0, 1, 2], &[u32::MAX; 3], 3, 1)?;

    let scale = 1.0 / 2.0_f64.sqrt();
    let logits = engine.logits.read()?;
    for (input, scores) in inputs
        .into_iter()
        .map(f64::from)
        .zip(logits.chunks_exact(6))
    {
        let [skip, _] = attention_norm([input, 0.0]);
        let [a, b] = attention_norm([skip, scale * input]);
        let input_rms = ((a * a + b * b) / 4.0 + 1e-5).sqrt();
        let (u, v) = (a / input_rms, b / input_rms);
        let gate_rms = (7.0 * u * u / 16.0 + 1e-5).sqrt();
        let write = scale * u * u / gate_rms;
        let hidden = [u, v + write, write];
        let readout_rms = (hidden.iter().map(|h| h * h).sum::<f64>() / 4.0 + 1e-5).sqrt();
        for (&actual, h) in scores[3..].iter().zip(hidden) {
            let wanted = h / readout_rms;
            assert!(
                (f64::from(actual) - wanted).abs() < 3e-6,
                "input {input}: got {actual}, expected {wanted}"
            );
        }
    }
    Ok(())
}
