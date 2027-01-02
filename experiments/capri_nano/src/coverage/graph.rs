//! Check connectivity and existence of a permutation in a binary pattern.
//! A zero flag proves both properties. A nonzero flag calls the full search.
use crate::Outcome;
use crate::data::{P, Task};

/// Mimic the device's two passes using a single integer per row. First try
/// every greedy edge. Then patch the unmatched rows in reverse order, using
/// a different matched edge and an unused column on each successful patch.
fn shortcut<const SIZE: usize>(rows: &[u128; SIZE]) -> (u8, u8) {
    let mut unused = (1_u128 << SIZE) - 1;
    let mut matched = [0_u128; SIZE];
    let mut pending = Vec::new();
    let mut flags = 0;
    for (index, &row) in rows.iter().enumerate() {
        if row & rows[0] == 0 {
            flags |= 1;
        }
        let choice = (row & unused).isolate_lowest_one();
        unused ^= choice;
        matched[index] = choice;
        if choice == 0 {
            pending.push(row);
        }
    }
    let deficit = pending.len() as u8;
    if deficit <= 8 {
        for (&row, choice) in rows.iter().zip(matched) {
            let Some(&waiting) = pending.last() else { break };
            let replacement = (row & unused).isolate_lowest_one();
            if choice & waiting != 0 && replacement != 0 {
                unused ^= replacement;
                pending.pop();
            }
        }
    }
    if !pending.is_empty() {
        flags |= 2;
    }
    (deficit, flags)
}

pub(crate) fn connected<const SIZE: usize>(rows: &[u128; SIZE]) -> bool {
    let mut reached = rows[0];
    loop {
        let before = reached;
        for &row in rows {
            if row & reached != 0 {
                reached |= row;
            }
        }
        if reached == before {
            return reached == (1_u128 << SIZE) - 1 && !rows.contains(&0);
        }
    }
}

fn augment<const SIZE: usize>(
    left: usize,
    rows: &[u128; SIZE],
    occupied: &mut [Option<usize>; SIZE],
    visited: &mut u128,
) -> bool {
    while rows[left] & !*visited != 0 {
        let bit = (rows[left] & !*visited).isolate_lowest_one();
        *visited |= bit;
        let right = bit.trailing_zeros() as usize;
        if occupied[right].is_none_or(|prior| augment(prior, rows, occupied, visited)) {
            occupied[right] = Some(left);
            return true;
        }
    }
    false
}

fn permutation<const SIZE: usize>(rows: &[u128; SIZE]) -> bool {
    let mut occupied = [None; SIZE];
    for left in 0..SIZE {
        if !augment(left, rows, &mut occupied, &mut 0) {
            return false;
        }
    }
    let mut seen = 0_u128;
    for (right, owner) in occupied.into_iter().enumerate() {
        let Some(left) = owner else { return false };
        if rows[left] & (1 << right) == 0 || seen & (1 << left) != 0 {
            return false;
        }
        seen |= 1 << left;
    }
    seen == (1 << SIZE) - 1
}

#[derive(Default)]
pub(super) struct Checks {
    pub(super) greedy: u64,
    pub(super) repaired: u64,
    pub(super) searched: u64,
    pub(super) largest_deficit: u8,
}

impl Checks {
    pub(super) fn verify(&mut self, seed: u32, packed: u64, sample: bool) -> Outcome {
        let deficit = (packed >> 48) as u8;
        let flags = (packed >> 56) as u8;
        if packed != u64::MAX && (deficit > P as u8 || flags > 3 || (deficit > 8 && flags & 2 == 0)) {
            return Err(format!("invalid graph result at seed {seed}").into());
        }
        if flags != 0 || sample {
            let (training, _) = Task::Addition.split(seed);
            let mut rows = [0_u128; P];
            for [left, right, _] in training {
                rows[left as usize] |= 1 << right;
            }
            let expected = shortcut(&rows);
            if packed != u64::MAX && (deficit, flags) != expected {
                return Err(format!(
                    "graph check disagrees for seed {seed}, received ({deficit}, {flags}) and expected {expected:?}"
                )
                .into());
            }
            if !connected(&rows) || !permutation(&rows) {
                return Err(format!("seed {seed} fails the rank-one recovery criterion").into());
            }
            self.largest_deficit = self.largest_deficit.max(expected.0);
        } else {
            self.largest_deficit = self.largest_deficit.max(deficit);
        }
        if flags != 0 {
            self.searched += 1;
        } else if deficit == 0 {
            self.greedy += 1;
        } else {
            self.repaired += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_every_four_by_four_pattern_with_all_possible_permutations() {
        let choices: Vec<_> = (0..256_usize)
            .map(|number| std::array::from_fn::<_, 4, _>(|index| 1_u128 << ((number >> (2 * index)) & 3)))
            .filter(|columns| columns.iter().fold(0, |mask, column| mask | column) == 15)
            .collect();
        assert_eq!(choices.len(), 24);
        for pattern in 0..=u16::MAX {
            let rows = std::array::from_fn::<_, 4, _>(|index| u128::from((pattern >> (4 * index)) & 15));
            let contains =
                choices.iter().any(|columns| rows.iter().zip(columns).all(|(row, column)| row & column != 0));
            assert_eq!(permutation(&rows), contains);
            let (_, flags) = shortcut(&rows);
            if flags & 2 == 0 {
                assert!(contains);
            }
            if flags == 0 {
                assert!(connected(&rows));
            }
        }
    }

    #[test]
    fn graph_conditions_are_distinct_and_shortcuts_may_be_inconclusive() {
        let disconnected = [1, 2, 4];
        assert!(!connected(&disconnected) && permutation(&disconnected));
        let deficient = [1, 1, 7];
        assert!(connected(&deficient) && !permutation(&deficient));
        let chain = [3, 6, 1];
        assert!(connected(&chain) && permutation(&chain));
        assert_ne!(shortcut(&chain).1, 0);
        assert_eq!(shortcut(&[3, 5, 1]), (1, 0));
    }
}
