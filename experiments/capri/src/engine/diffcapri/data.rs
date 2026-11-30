//! Periodic series on the native DiffGPT level grid.
use crate::{Result, random::Random};
use source_codec::{Difference, Domain, Grid, Matrix, Tokenizer, decode, encode};

pub const SIDE: usize = 16;
pub const HORIZON: usize = 2 * SIDE;
pub const CELLS: usize = SIDE * SIDE;
pub const DATA_VOCAB: usize = 32;
const LEVELS: [f64; 4] = [-3.0, -1.0, 1.0, 3.0];
pub const PATTERNS: usize = LEVELS.len();

pub type Strip = [u32; SIDE];
pub type Tile = [u32; CELLS];

fn level(pattern: usize, phase: usize) -> f64 {
    [LEVELS[pattern], 0.0, -LEVELS[pattern], 0.0][phase % 4]
}

pub struct Book {
    pub strips: [Strip; PATTERNS],
    codec: Tokenizer,
    grid: Grid,
    op: [Difference; 1],
    prefix: Matrix<f64>,
}

impl Book {
    pub fn new(codec: Tokenizer) -> Result<Self> {
        let op = [Difference::order(1)?];
        let mut strips = [[0; SIDE]; PATTERNS];
        let mut grid = None;
        for (pattern, strip) in strips.iter_mut().enumerate() {
            let input = Matrix::new(
                1,
                [0.0]
                    .into_iter()
                    .chain((0..2 * SIDE).map(|i| level(pattern, i)))
                    .collect(),
            )?;
            let encoded = encode(
                &input,
                DATA_VOCAB as i64,
                &[Domain::symmetric(8.0)],
                &op,
                codec,
            )?;
            let (first, second) = encoded.tokens.values().split_at(SIDE);
            if encoded.clipped_tokens != 0 || first != second {
                return Err("expected exact periodic difference tokens without clipping".into());
            }
            for (slot, &token) in strip.iter_mut().zip(first) {
                *slot = token as u32;
            }
            grid = Some(encoded.grid);
        }
        Ok(Self {
            strips,
            codec,
            grid: grid.unwrap(),
            op,
            prefix: Matrix::new(1, vec![0.0])?,
        })
    }

    pub fn history_bank(&self) -> [Tile; PATTERNS] {
        self.strips
            .map(|strip| std::array::from_fn(|i| strip[i % SIDE]))
    }

    pub fn target(&self, case: &Series, stage: usize) -> Strip {
        self.strips[case.columns[stage]]
    }

    pub fn decode(&self, forecast: &[u32; HORIZON]) -> Result<Vec<f64>> {
        let tokens = Matrix::new(1, forecast.iter().copied().map(i64::from).collect())?;
        let levels = decode(
            &self.prefix,
            &self.grid,
            &tokens,
            DATA_VOCAB as i64,
            &self.op,
            self.codec,
        )?;
        Ok(levels.values()[1..].to_vec())
    }
}

pub struct Series {
    pub columns: Vec<usize>,
}

impl Series {
    pub fn new(id: u32, side: usize) -> Self {
        let mut rng = Random::words(&[0x4c415247, id]);
        let columns = (0..side / SIDE)
            .map(|i| {
                if i < 4 {
                    ((id >> (2 * i)) & 3) as usize
                } else {
                    rng.below(PATTERNS as u32) as usize
                }
            })
            .collect();
        Self { columns }
    }

    pub fn future(&self, i: usize) -> f64 {
        level(self.columns[i / SIDE], i % SIDE)
    }
}

pub fn split_ids() -> [Vec<u32>; 3] {
    let mut ids: Vec<u32> = (0..4_u32.pow(4)).collect();
    Random::words(&[0x4c53504c]).shuffle(&mut ids);
    [
        ids[..160].to_vec(),
        ids[160..208].to_vec(),
        ids[208..].to_vec(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_tiles_match_full_native_history_and_forecast() -> Result<()> {
        let side = 64;
        let case = Series::new(123, side);
        let lgt = Book::new(Tokenizer::Lgt)?;
        let mash = Book::new(Tokenizer::Mash)?;
        assert_eq!(lgt.strips, mash.strips);
        assert_eq!(lgt.grid.scale, mash.grid.scale);
        assert_eq!(lgt.grid.zero, mash.grid.zero);
        for codec in [Tokenizer::Lgt, Tokenizer::Mash, Tokenizer::MashHalf] {
            let book = Book::new(codec)?;
            let raw = [0.0].into_iter().chain(
                (0..side * side + HORIZON).map(|i| level(case.columns[i % side / SIDE], i % SIDE)),
            );
            let native = encode(
                &Matrix::new(1, raw.collect())?,
                DATA_VOCAB as i64,
                &[Domain::symmetric(8.0)],
                &[Difference::order(1)?],
                codec,
            )?;
            assert_eq!(native.clipped_tokens, 0);
            for (i, &token) in native.tokens.values().iter().enumerate() {
                assert_eq!(
                    token,
                    i64::from(book.strips[case.columns[i % side / SIDE]][i % SIDE])
                );
            }
            let forecast = std::array::from_fn(|i| book.target(&case, i / SIDE)[i % SIDE]);
            for (i, value) in book.decode(&forecast)?.into_iter().enumerate() {
                assert_eq!(value.round_ties_even(), case.future(i));
            }
        }
        Ok(())
    }
}
