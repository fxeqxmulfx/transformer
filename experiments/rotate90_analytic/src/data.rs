use crate::random::Random;

pub const P: usize = 97;
pub const W: usize = 128;
pub const HALF: usize = 4656;
pub const BATCH: usize = 512;
pub const E: usize = P * W;
pub const PARAMETERS: usize = E + W * W;
pub type Row = [u32; 3];

pub fn initial(seed: u32, width: usize, depth: usize) -> Vec<f32> {
    initial_with_ffn(
        seed,
        width,
        depth,
        width * width,
        (2.0 / width as f64).sqrt(),
    )
}

/// Share the embedding initialization and draw each layer's independent FFN weights.
pub(crate) fn initial_with_ffn(
    seed: u32,
    width: usize,
    depth: usize,
    ffn_parameters: usize,
    ffn_stddev: f64,
) -> Vec<f32> {
    initial_in_vocabulary(P, seed, width, depth, ffn_parameters, ffn_stddev)
}

/// `initial_with_ffn` with `vocabulary` embedding rows, drawn first from the same stream.
pub(crate) fn initial_in_vocabulary(
    vocabulary: usize,
    seed: u32,
    width: usize,
    depth: usize,
    ffn_parameters: usize,
    ffn_stddev: f64,
) -> Vec<f32> {
    let mut rng = Random(u64::from(seed) ^ 0x73696d706c650004);
    let mut weights = rng.normals(vocabulary * width, (1.0 / width as f64).sqrt());
    for _ in 0..depth {
        weights.extend(rng.normals(ffn_parameters, ffn_stddev));
    }
    weights
}

pub struct Split {
    pub train: Vec<Row>,
    pub heldout: Vec<Row>,
}

impl Split {
    pub fn new(seed: u32) -> Self {
        let prime = P as u32;
        let inverses: Vec<_> = (1..prime)
            .map(|b| (1..prime).find(|i| (b * i) % prime == 1).unwrap())
            .collect();
        let mut rows = Vec::with_capacity(2 * HALF);
        for a in 0..prime {
            for (i, inv) in inverses.iter().enumerate() {
                rows.push([a, i as u32 + 1, a * inv % prime]);
            }
        }
        Random(u64::from(seed) ^ 0x73706c6974730002).shuffle(&mut rows);
        let heldout = rows.split_off(HALF);
        Self {
            train: rows,
            heldout,
        }
    }
}

pub struct Sampler {
    rng: Random,
    order: Vec<usize>,
    next: usize,
}

impl Sampler {
    pub fn new(seed: u32) -> Self {
        Self::with_rows(seed, HALF)
    }

    pub(crate) fn with_rows(seed: u32, rows: usize) -> Self {
        assert!(rows > 0);
        Self {
            rng: Random(u64::from(seed) ^ 0x6261746368657303),
            order: (0..rows).collect(),
            next: rows,
        }
    }
    pub fn next(&mut self) -> &[usize] {
        let rows = self.order.len();
        if self.next == rows {
            self.rng.shuffle(&mut self.order);
            self.next = 0;
        }
        let start = self.next;
        self.next = (start + BATCH).min(rows);
        &self.order[start..self.next]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn small_epochs_stay_within_the_subset_and_keep_partial_batches() {
        for rows in [128, 724] {
            let mut sampler = Sampler::with_rows(11, rows);
            for _ in 0..2 {
                let mut used = Vec::new();
                while used.len() < rows {
                    let expected = (rows - used.len()).min(BATCH);
                    let batch = sampler.next();
                    assert_eq!(batch.len(), expected);
                    used.extend_from_slice(batch);
                }
                used.sort_unstable();
                assert!(used.into_iter().eq(0..rows));
            }
        }
    }

    #[test]
    fn deep_stack_reuses_the_first_matrix_and_draws_each_later_matrix_separately() {
        for seed in [11, 17, 23] {
            let weights = initial(seed, 32, 16);
            assert_eq!(weights.len(), 19_488);
            assert!(weights.starts_with(&initial(seed, 32, 1)));
            let matrices: Vec<_> = weights[P * 32..].chunks_exact(32 * 32).collect();
            for (i, matrix) in matrices.iter().enumerate() {
                assert!(!matrices[..i].contains(matrix));
            }
        }
    }

    #[test]
    fn archived_seed11_weights_splits_and_first_21_batches() {
        let digest = |bytes: Vec<u8>| {
            Sha256::digest(bytes)
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<String>()
        };
        for (width, expected) in [
            (
                W,
                "b90448461caff3b6e04bd9ead0a3f7e7f055e8c1cd71ce19f1069186c74ae04b",
            ),
            (
                32,
                "e81b4ca9d1d0625cbdcde867a6e22bb3ec84140651dcbe1b355ee1c32c36fe39",
            ),
        ] {
            let weights = initial(11, width, 1);
            assert_eq!(
                digest(weights.iter().flat_map(|x| x.to_le_bytes()).collect()),
                expected
            );
        }
        let split = Split::new(11);
        for (rows, expected) in [
            (
                &split.train,
                "af1518d3d6d9f078a11a6cfcdd0ed6318c2386ea41a9b6d9826d4064e1c1b01e",
            ),
            (
                &split.heldout,
                "fabbebaf7ab9a960308e775938abe42b8f5ced24da85f69f9890c078467c94ec",
            ),
        ] {
            assert_eq!(
                digest(
                    rows.iter()
                        .flatten()
                        .flat_map(|&v| i64::from(v).to_le_bytes())
                        .collect()
                ),
                expected
            );
        }
        let mut sampler = Sampler::new(11);
        let mut bytes = Vec::new();
        for step in 0..21 {
            let ix = sampler.next();
            assert_eq!(ix.len(), if step % 10 == 9 { 48 } else { 512 });
            bytes.extend(ix.iter().flat_map(|&v| (v as i64).to_le_bytes()));
        }
        assert_eq!(
            digest(bytes),
            "245d3c3e5b08ad5aa96fe0307175fba4fd3af991d9ee99d925f1d2b0564f50b7"
        );
    }
}
