//! Controlled changes to the initial embedding table or square FFN matrices.
use crate::{Result, data, random::Random};
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

#[derive(Clone, Copy)]
enum Change {
    Baseline,
    FfnScale(f64),
    FfnUniform(f64),
    FfnTruncated,
    FfnOrthogonal,
    FfnSign,
    FfnIdentity,
    FfnZero,
    EmbeddingScale(f64),
    EmbeddingUniform,
    EmbeddingRowRms,
    EmbeddingSign,
    SwapVariances,
}

#[derive(Clone, Copy)]
pub(crate) struct Initialization(pub &'static str, Change);

impl Initialization {
    pub const BASELINE: Self = Self("he-normal", Change::Baseline);
    pub const EMBEDDING_HE: Self = Self("embedding-he", Change::EmbeddingScale(SQRT_2));
    pub const DEFAULTS: [Self; 20] = [
        Self::BASELINE,
        Self("xavier-normal", Change::FfnScale(FRAC_1_SQRT_2)),
        Self("he-uniform", Change::FfnUniform(1.0)),
        Self("xavier-uniform", Change::FfnUniform(FRAC_1_SQRT_2)),
        Self("he-truncated", Change::FfnTruncated),
        Self("orthogonal", Change::FfnOrthogonal),
        Self("rademacher", Change::FfnSign),
        Self("identity", Change::FfnIdentity),
        Self("zero", Change::FfnZero),
        Self("ffn-1-16", Change::FfnScale(1.0 / 16.0)),
        Self("ffn-quarter", Change::FfnScale(0.25)),
        Self("ffn-half", Change::FfnScale(0.5)),
        Self("ffn-double", Change::FfnScale(2.0)),
        Self("ffn-quad", Change::FfnScale(4.0)),
        Self("embedding-quarter", Change::EmbeddingScale(0.25)),
        Self("embedding-half", Change::EmbeddingScale(0.5)),
        Self("embedding-double", Change::EmbeddingScale(2.0)),
        Self("embedding-quad", Change::EmbeddingScale(4.0)),
        Self("embedding-uniform", Change::EmbeddingUniform),
        Self("embedding-row-rms", Change::EmbeddingRowRms),
    ];
    const FOLLOW_UP: [Self; 3] = [
        Self::EMBEDDING_HE,
        Self("embedding-sign", Change::EmbeddingSign),
        Self("swapped-variances", Change::SwapVariances),
    ];

    pub fn parse(name: &str) -> Result<Self> {
        Self::DEFAULTS
            .into_iter()
            .chain(Self::FOLLOW_UP)
            .find(|init| init.0 == name)
            .ok_or_else(|| format!("unknown Capri initialization {name}").into())
    }

    pub fn weights(self, seed: u32, width: usize, depth: usize) -> Result<Vec<f32>> {
        self.apply(data::initial(seed, width, depth), seed, width)
    }

    /// The same interventions on both square projections, with the original embedding baseline.
    pub fn projected_weights(self, seed: u32, width: usize, depth: usize) -> Result<Vec<f32>> {
        let weights = data::initial_with_ffn(
            seed,
            width,
            depth,
            2 * width * width,
            (2.0 / width as f64).sqrt(),
        );
        self.apply(weights, seed, width)
    }

    fn apply(self, mut weights: Vec<f32>, seed: u32, width: usize) -> Result<Vec<f32>> {
        let (embeddings, blocks) = weights.split_at_mut(data::P * width);
        let embedding_std = (1.0 / width as f64).sqrt();
        let ffn_std = (2.0 / width as f64).sqrt();
        // Separate streams preserve the entire untouched tensor group.
        let mut ffn_rng = Random(u64::from(seed) ^ 0x63617072695f6666);
        let mut embedding_rng = Random(u64::from(seed) ^ 0x63617072695f656d);
        match self.1 {
            Change::Baseline => {}
            Change::FfnScale(scale) => rescale(blocks, scale),
            Change::FfnUniform(scale) => uniform(blocks, scale * ffn_std, &mut ffn_rng),
            Change::FfnTruncated => {
                // The standard normal restricted to [-2, 2] has this standard deviation.
                let truncated_std = 0.8796256610342398;
                let samples = std::iter::repeat_with(|| ffn_rng.normals(1024, 1.0))
                    .flatten()
                    .filter(|value| value.abs() <= 2.0);
                for (weight, sample) in blocks.iter_mut().zip(samples) {
                    *weight = (f64::from(sample) * ffn_std / truncated_std) as f32;
                }
            }
            Change::FfnOrthogonal => {
                for matrix in blocks.chunks_exact_mut(width * width) {
                    orthogonal(matrix, width)?;
                }
            }
            Change::FfnSign => {
                for weight in blocks {
                    *weight = (ffn_std as f32).copysign(*weight);
                }
            }
            Change::FfnIdentity => {
                for matrix in blocks.chunks_exact_mut(width * width) {
                    matrix.fill(0.0);
                    for j in 0..width {
                        matrix[j * (width + 1)] = SQRT_2 as f32;
                    }
                }
            }
            Change::FfnZero => blocks.fill(0.0),
            Change::EmbeddingScale(scale) => rescale(embeddings, scale),
            Change::EmbeddingUniform => uniform(embeddings, embedding_std, &mut embedding_rng),
            Change::EmbeddingSign => {
                for weight in embeddings {
                    *weight = (embedding_std as f32).copysign(*weight);
                }
            }
            Change::SwapVariances => {
                rescale(embeddings, SQRT_2);
                rescale(blocks, FRAC_1_SQRT_2);
            }
            Change::EmbeddingRowRms => {
                for row in embeddings.chunks_exact_mut(width) {
                    let rms = (row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
                        / width as f64)
                        .sqrt();
                    rescale(row, embedding_std / rms);
                }
            }
        }
        Ok(weights)
    }
}

fn rescale(weights: &mut [f32], scale: f64) {
    for weight in weights {
        *weight = (f64::from(*weight) * scale) as f32;
    }
}

fn uniform(weights: &mut [f32], stddev: f64, rng: &mut Random) {
    let bound = 3.0_f64.sqrt() * stddev;
    for weight in weights {
        *weight = ((2.0 * rng.unit() - 1.0) * bound) as f32;
    }
}

fn orthogonal(matrix: &mut [f32], width: usize) -> Result<()> {
    let mut rows: Vec<_> = matrix.iter().copied().map(f64::from).collect();
    for i in 0..width {
        let (preceding, rest) = rows.split_at_mut(i * width);
        let row = &mut rest[..width];
        // Two passes of modified Gram-Schmidt keep near-dependent rows orthogonal.
        for _ in 0..2 {
            for unit in preceding.chunks_exact(width) {
                let dot = row.iter().zip(unit).map(|(x, u)| x * u).sum::<f64>();
                for (x, u) in row.iter_mut().zip(unit) {
                    *x -= dot * u;
                }
            }
        }
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err("cannot orthogonalize a degenerate FFN matrix".into());
        }
        for x in row {
            *x /= norm;
        }
    }
    for (weight, value) in matrix.iter_mut().zip(rows) {
        *weight = (SQRT_2 * value) as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_variant_changes_the_intended_parameter_groups() -> Result<()> {
        let width = 32;
        for seed in [11, 17, 23] {
            let original = data::initial(seed, width, 2);
            for init in Initialization::DEFAULTS
                .into_iter()
                .chain(Initialization::FOLLOW_UP)
            {
                let weights = init.weights(seed, width, 2)?;
                assert_eq!(weights.len(), original.len());
                assert!(weights.iter().all(|x| x.is_finite()), "{}", init.0);
                let boundary = data::P * width;
                match init.1 {
                    Change::Baseline => assert_eq!(weights, original),
                    Change::EmbeddingScale(_)
                    | Change::EmbeddingUniform
                    | Change::EmbeddingRowRms
                    | Change::EmbeddingSign => {
                        assert_eq!(weights[boundary..], original[boundary..], "{}", init.0);
                        assert_ne!(weights[..boundary], original[..boundary], "{}", init.0);
                    }
                    Change::SwapVariances => {
                        assert_ne!(weights[..boundary], original[..boundary]);
                        assert_ne!(weights[boundary..], original[boundary..]);
                    }
                    _ => {
                        assert_eq!(weights[..boundary], original[..boundary], "{}", init.0);
                        assert_ne!(weights[boundary..], original[boundary..], "{}", init.0);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn orthogonal_rows_have_the_he_norm() -> Result<()> {
        const WIDTH: usize = 32;
        let weights = Initialization::parse("orthogonal")?.weights(11, WIDTH, 2)?;
        for matrix in weights[data::P * WIDTH..].chunks_exact(WIDTH * WIDTH) {
            for (i, a) in matrix.chunks_exact(WIDTH).enumerate() {
                for (j, b) in matrix.chunks_exact(WIDTH).enumerate().take(i + 1) {
                    let dot = a
                        .iter()
                        .zip(b)
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum::<f64>();
                    let target = if i == j { 2.0 } else { 0.0 };
                    assert!((dot - target).abs() < 1e-6, "rows {i} and {j}: {dot}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn projected_interventions_preserve_the_baseline_and_cover_both_projections() -> Result<()> {
        const WIDTH: usize = 32;
        const DEPTH: usize = 4;
        for seed in [11, 17, 23] {
            let baseline = Initialization::BASELINE.projected_weights(seed, WIDTH, DEPTH)?;
            let projected =
                crate::engine::projected_initial_in(data::P, seed, WIDTH, DEPTH, WIDTH, 1);
            let embedding_he =
                Initialization::EMBEDDING_HE.projected_weights(seed, WIDTH, DEPTH)?;
            assert_eq!(embedding_he, projected);
            let zero = Initialization::parse("zero")?.projected_weights(seed, WIDTH, DEPTH)?;
            let boundary = data::P * WIDTH;
            assert_eq!(zero[..boundary], baseline[..boundary]);
            assert_eq!(zero.len(), boundary + 2 * DEPTH * WIDTH * WIDTH);
            assert!(zero[boundary..].iter().all(|&x| x == 0.0));
        }
        Ok(())
    }
}
