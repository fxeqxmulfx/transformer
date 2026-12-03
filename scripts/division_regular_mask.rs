//! Compute a regular bipartite subgraph of each exact division training split.
//! Run with `rustc -O scripts/division_regular_mask.rs -o /tmp/division_regular_mask`
//! and then run `/tmp/division_regular_mask`. Output columns use bit 0 for numerator 1.

use std::collections::VecDeque;

const SIDE: usize = 96;
const SOURCE: usize = SIDE * 2;
const SINK: usize = SOURCE + 1;
const VERTICES: usize = SINK + 1;

fn training_order(seed: u64) -> Vec<usize> {
    let mut state = seed ^ 0x7370_6c69_7473_0002;
    let mut slots: Vec<_> = (0..(SIDE + 1) * SIDE).collect();
    for end in (1..slots.len()).rev() {
        let bound = (end + 1) as u64;
        let index = loop {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut word = state;
            word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            word ^= word >> 31;
            if word >= bound.wrapping_neg() % bound {
                break (word % bound) as usize;
            }
        };
        slots.swap(end, index);
    }
    slots.truncate(4656);
    slots
}

fn regular_columns(slots: &[usize], degree: u8) -> Option<[u128; SIDE]> {
    let mut capacity = vec![vec![0_u8; VERTICES]; VERTICES];
    for row in 0..SIDE {
        capacity[SOURCE][row] = degree;
        capacity[SIDE + row][SINK] = degree;
    }
    for &slot in slots {
        if slot >= SIDE {
            capacity[slot / SIDE - 1][SIDE + slot % SIDE] = 1;
        }
    }
    for _ in 0..SIDE * usize::from(degree) {
        let mut previous = [None; VERTICES];
        previous[SOURCE] = Some(SOURCE);
        let mut queue = VecDeque::from([SOURCE]);
        while let Some(vertex) = queue.pop_front() {
            if vertex == SINK {
                break;
            }
            for (next, &edge) in capacity[vertex].iter().enumerate() {
                if edge > 0 && previous[next].is_none() {
                    previous[next] = Some(vertex);
                    queue.push_back(next);
                }
            }
        }
        previous[SINK]?;
        let mut vertex = SINK;
        while vertex != SOURCE {
            let parent = previous[vertex].expect("visited vertex has a predecessor");
            capacity[parent][vertex] -= 1;
            capacity[vertex][parent] += 1;
            vertex = parent;
        }
    }
    Some(std::array::from_fn(|column| {
        (0..SIDE)
            .map(|row| u128::from(capacity[SIDE + column][row]) << row)
            .sum()
    }))
}

fn max_gram_row_sum(columns: &[u128; SIDE], degree: u8) -> u32 {
    columns
        .iter()
        .map(|&column| {
            columns
                .iter()
                .map(|&other| {
                    ((SIDE as u32) * (column & other).count_ones())
                        .abs_diff(u32::from(degree).pow(2))
                })
                .sum()
        })
        .max()
        .expect("nonempty set of columns")
}

fn main() {
    for seed in [11, 17] {
        let slots = training_order(seed);
        let (degree, columns) = (32..=48)
            .rev()
            .find_map(|degree| regular_columns(&slots, degree).map(|columns| (degree, columns)))
            .expect("a regular subgraph of degree at least 32");
        eprintln!(
            "seed {seed}, degree {degree}, max Gram row numerator {}",
            max_gram_row_sum(&columns, degree)
        );
        println!("def divisionRegularColumns{seed} : Vector Nat 96 := ⟨#[");
        for (index, column) in columns.iter().enumerate() {
            let comma = if index + 1 == SIDE { "" } else { "," };
            println!("  0x{column:024x}{comma}");
        }
        println!("], by decide⟩\n");
    }
}
