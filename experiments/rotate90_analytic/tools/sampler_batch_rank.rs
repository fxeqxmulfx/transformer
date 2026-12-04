//! Binary rank after removing the common power of two in the incidence rows.

use super::{Random, TRAINING_ROWS};

const BATCH_SIZE: usize = 512;
const LENGTH_DIVISOR: usize = 16;

struct BinaryBasis {
    rows: Vec<Option<Vec<u64>>>,
    rank: usize,
}

impl BinaryBasis {
    fn new(columns: usize) -> Self {
        Self {
            rows: vec![None; columns],
            rank: 0,
        }
    }

    fn insert(&mut self, mut row: Vec<u64>) {
        for word in (0..row.len()).rev() {
            while row[word] != 0 {
                let bit = u64::BITS - 1 - row[word].leading_zeros();
                let column = word * u64::BITS as usize + bit as usize;
                match &self.rows[column] {
                    Some(pivot) => {
                        for (entry, other) in row[..=word].iter_mut().zip(&pivot[..=word]) {
                            *entry ^= *other;
                        }
                    }
                    None => {
                        row.truncate(word + 1);
                        self.rows[column] = Some(row);
                        self.rank += 1;
                        return;
                    }
                }
            }
        }
    }
}

fn scaled_incidence_mod_two(columns: usize, divisor: usize, batch: &[usize]) -> Vec<u64> {
    assert!(batch.len().is_multiple_of(divisor));
    let mut row = vec![0; columns.div_ceil(u64::BITS as usize)];
    let last = columns - 1;
    for &position in batch {
        assert!(position < columns);
        if position != last {
            row[position / 64] ^= 1 << (position % 64);
        }
    }
    // In the rational column transform, the last entry is the sum of
    // all original entries divided by the common length divisor.
    if (batch.len() / divisor) % 2 == 1 {
        row[last / 64] |= 1 << (last % 64);
    }
    row
}

pub(super) fn prefix_rank(word: u64, max_epochs: usize) -> (usize, usize, usize) {
    let mut rng = Random(word);
    // An unknown carried order at this word permutes the input columns
    // of the untransformed rational incidence matrix.
    let mut order: Vec<_> = (0..TRAINING_ROWS).collect();
    let mut basis = BinaryBasis::new(TRAINING_ROWS);
    let mut updates = 0;
    for epoch in 1..=max_epochs {
        rng.shuffle(&mut order);
        for batch in order.chunks(BATCH_SIZE) {
            updates += 1;
            basis.insert(scaled_incidence_mod_two(
                TRAINING_ROWS,
                LENGTH_DIVISOR,
                batch,
            ));
            if basis.rank == TRAINING_ROWS {
                return (epoch, updates, basis.rank);
            }
        }
    }
    (max_epochs, updates, basis.rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_length_distinguishes_rows_with_even_cardinality() {
        let rows = [[0, 1], [0, 2], [1, 2]];
        let mut basis = BinaryBasis::new(3);
        for row in rows {
            basis.insert(scaled_incidence_mod_two(3, 2, &row));
        }
        assert_eq!(basis.rank, 3);
        basis.insert(scaled_incidence_mod_two(3, 2, &rows[0]));
        assert_eq!(basis.rank, 3);
    }
}
