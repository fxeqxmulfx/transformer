//! The hidden pairs of the recorded splits of `(a / b + c) mod 97` as masks for Lean.
//!
//! `rustc -O scripts/table_price_hidden_masks.rs && ./table_price_hidden_masks 4` prints the two
//! definitions of the split of seed 4 in `src/Transformer/TwoBases/TablePrice/Splits/`: bit `q` of
//! mask `x` of `rows4`, and of mask `c` of `columns4`, is set when the pair `(x, c)`, `x = a / b`,
//! with the answer `q = x + c` is hidden. The pairs are those of `Divide::hiding(seed, 500)` in
//! `experiments/capri_milli_mixed/src/data.rs`, whose generator and shuffle are copied here.

const PRIME: usize = 97;
const HIDDEN: usize = 500;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
        word ^ (word >> 31)
    }

    /// A uniform draw below `bound`, without the bias of a plain remainder.
    fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }

    fn shuffle(&mut self, values: &mut [usize]) {
        for end in (1..values.len()).rev() {
            let other = self.below(end + 1);
            values.swap(end, other);
        }
    }
}

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|seed| seed.parse().ok())
        .expect("give a seed");
    let mut order: Vec<usize> = (0..PRIME * PRIME).collect();
    Random(seed ^ 0x6869646570616972).shuffle(&mut order);
    let (mut rows, mut columns) = ([0u128; PRIME], [0u128; PRIME]);
    for pair in &order[..HIDDEN] {
        let (quotient, summand) = (pair / PRIME, pair % PRIME);
        let answer = 1 << ((quotient + summand) % PRIME);
        rows[quotient] |= answer;
        columns[summand] |= answer;
    }
    for (name, label, masks) in [("rows", "x", rows), ("columns", "c", columns)] {
        println!(
            "/-- The answers of the hidden pairs of seed {seed}, a mask for each `{label}`. -/"
        );
        println!("def {name}{seed} : ℕ := packed [");
        let lines: Vec<String> = masks
            .chunks(3)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|mask| format!("{mask:#x}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect();
        println!("  {}]\n", lines.join(",\n  "));
    }
}
