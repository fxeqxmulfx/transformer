//! Complex skip and write gates around each residual sublayer.
use super::{
    Result,
    tape::{Context, Pair, Tape},
    weights::{Layer, Parameters},
};

/// Both complex gates read the same normalized token. The skip carries that
/// token and the write carries the raw branch output (Rotate90 mask 72).
pub(super) struct Sublayer {
    skip: Pair,
    normalized: Pair,
    write_gate: Pair,
    width: usize,
}

impl Sublayer {
    pub fn read(
        tape: &mut Tape,
        ctx: &Context<'_>,
        params: &Parameters,
        layer: &Layer,
        sublayer: usize,
        state: Pair,
        width: usize,
    ) -> Result<Self> {
        let normalized = tape.rms(ctx, state, width)?;
        let gate = |offsets: [usize; 2]| params.pair(offsets[sublayer], 2 * width);
        Ok(Self {
            skip: tape.gate_rows(ctx, normalized, normalized, gate(layer.skip_gates))?,
            normalized,
            write_gate: gate(layer.write_gates),
            width,
        })
    }

    pub fn write(
        self,
        tape: &mut Tape,
        ctx: &Context<'_>,
        branch: Pair,
        scale: f32,
    ) -> Result<Pair> {
        let write = tape.gate_rows(ctx, branch, self.normalized, self.write_gate)?;
        let sum = tape.sum(ctx, self.skip, write, scale)?;
        tape.rms(ctx, sum, self.width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{Engine, weights::Projection},
        suite::Shape,
    };

    fn norm([a, b]: [f64; 2]) -> [f64; 2] {
        let gain = 2.0_f64.sqrt() / (a.hypot(b) + 1e-6);
        [gain * a, gain * b]
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn mask72_logits_match_single_token_attention_and_ffn() -> Result<()> {
        let inputs = [0.25_f32, 1e-19, 1e-25];
        let shape = Shape {
            width: 2,
            heads: 1,
            layers: 1,
            vocab: 5,
            max_length: 1,
            max_batch: 3,
        };
        let mut engine = Engine::new(shape, 1, 0)?;
        let mut weights = vec![0.0; engine.parameters.len()];
        for (token, value) in inputs.iter().enumerate() {
            weights[4 * token] = *value;
        }
        // The last two tied class rows expose both real hidden coordinates as logits.
        weights[4 * 3] = 2.0;
        weights[4 * 4 + 2] = 2.0;
        let layer = &engine.parameters.layers[0];
        let mut set = |p: &Projection, row: usize, col: usize, value: [f32; 2]| {
            let (base, _, cols) = p.layout();
            let at = base + 2 * (row * cols + col);
            weights[at..at + 2].copy_from_slice(&value);
        };
        // Singleton complex attention has weight 1+i. O cancels it, so attention
        // writes [0, x[0]]. The product FFN writes [0, x[0]^2].
        set(&layer.v, 0, 1, [1.0, 0.0]);
        set(&layer.o, 1, 1, [0.5, -0.5]);
        set(&layer.gate, 0, 0, [1.0, 0.0]);
        set(&layer.up, 0, 0, [1.0, 0.0]);
        set(&layer.down, 0, 1, [1.0, 0.0]);
        weights[layer.skip_gates[0]] = 0.25;
        weights[layer.write_gates[0]] = -0.5;
        weights[layer.skip_gates[1] + 2] = 0.5;
        weights[layer.write_gates[1]] = 0.25;
        engine.restore(&weights)?;
        engine.forward(&[0, 1, 2], &[u32::MAX; 3], 3, 1)?;

        // Small embeddings distinguish an extra embedding, FFN-input or final RMS:
        // native complex RMS is not idempotent close to the epsilon floor.
        let scale = 1.0 / 2.0_f64.sqrt();
        let logits = engine.logits.read()?;
        for (input, scores) in inputs
            .into_iter()
            .map(f64::from)
            .zip(logits.chunks_exact(5))
        {
            let [n, _] = norm([input, 0.0]);
            let attn = norm([(1.0 + 0.25 * n) * n, scale * (1.0 - 0.5 * n) * input]);
            let [u, v] = norm(attn);
            let skip = 1.0 + 0.5 * v;
            let write = scale * (1.0 + 0.25 * u) * attn[0].powi(2);
            let expected = norm([skip * u, skip * v + write]);
            for (&actual, wanted) in scores[3..].iter().zip(expected) {
                assert!(
                    (f64::from(actual) - wanted).abs() < 3e-6,
                    "input {input}: got {actual}, expected {wanted}"
                );
            }
        }
        Ok(())
    }
}
