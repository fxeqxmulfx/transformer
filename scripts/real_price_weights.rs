//! Weights of the pairs of a recorded split of `(a / b + c) mod 97`, for Lean.
//!
//! `rustc -O scripts/real_price_weights.rs && ./real_price_weights 4` prints
//! `src/Transformer/TwoBases/TablePrice/Splits/Weights4.lean`: six lists of 97 numbers that give
//! each hidden pair the weight `-9 / 20` and each seen one a weight between `0.807` and `1.357`,
//! such that the weights of every line, the pairs with one `x`, with one `c` or with one answer,
//! sum to the same. The kernel checks what the proofs need of them (`Certified` in
//! `SplitWeights.lean`). The hidden pairs are those of `Divide::hiding(seed, 500)` in
//! `experiments/capri_milli_mixed/src/data.rs`, as in `scripts/table_price_hidden_masks.rs`.

const PRIME: usize = 97;
const HIDDEN: usize = 500;
/// The weight `1` before it is multiplied by `97 ^ 2`.
const SCALE: i64 = 100_000;
const HIDDEN_WEIGHT: f64 = -0.45;
/// The mean entry: the weights sum to `8909 - 225`, and each entry is its weight and one more.
const MIDDLE: i64 = (9409 + 8909 - 225) * SCALE;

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
}

type Table<Value> = Vec<Vec<Value>>;

fn hidden_pairs(seed: u64) -> Table<bool> {
    let mut order: Vec<usize> = (0..PRIME * PRIME).collect();
    let mut random = Random(seed ^ 0x6869646570616972);
    for end in (1..order.len()).rev() {
        let other = random.below(end + 1);
        order.swap(end, other);
    }
    let mut hidden = vec![vec![false; PRIME]; PRIME];
    for pair in &order[..HIDDEN] {
        hidden[pair / PRIME][pair % PRIME] = true;
    }
    hidden
}

/// The three lines of a pair: its quotient, its summand and its answer.
fn lines(quotient: usize, summand: usize) -> [usize; 3] {
    [quotient, summand, (quotient + summand) % PRIME]
}

/// A number for each line, such that the weights of all lines sum to the same.
fn even_parts(hidden: &Table<bool>) -> [Vec<f64>; 3] {
    let mut parts = [vec![0.0; PRIME], vec![0.0; PRIME], vec![0.0; PRIME]];
    let goal = (8909.0 + 500.0 * HIDDEN_WEIGHT) / PRIME as f64;
    for step in 0..1500 {
        let family = step % 3;
        let (mut total, mut seen) = (vec![0.0; PRIME], vec![0.0; PRIME]);
        for quotient in 0..PRIME {
            for summand in 0..PRIME {
                let line = lines(quotient, summand);
                if hidden[quotient][summand] {
                    total[line[family]] += HIDDEN_WEIGHT;
                } else {
                    total[line[family]] +=
                        1.0 + (0..3).map(|side| parts[side][line[side]]).sum::<f64>();
                    seen[line[family]] += 1.0;
                }
            }
        }
        for line in 0..PRIME {
            parts[family][line] += (goal - total[line]) / seen[line];
        }
    }
    parts
}

/// The lists: three for the seen pairs and three for the hidden ones.
fn entry_lists(hidden: &Table<bool>) -> Vec<Vec<i64>> {
    let parts = even_parts(hidden);
    let shifts = [1.0, 0.5, 0.5];
    let rounded: Vec<Vec<i64>> = (0..3)
        .map(|side| {
            let round = |part: &f64| ((part + shifts[side]) * SCALE as f64).round() as i64;
            parts[side].iter().map(round).collect()
        })
        .collect();
    let hidden_entry = ((1.0 + HIDDEN_WEIGHT) * SCALE as f64).round() as i64;
    let mut sums = vec![vec![0i64; PRIME]; 3];
    for quotient in 0..PRIME {
        for summand in 0..PRIME {
            let line = lines(quotient, summand);
            let value = if hidden[quotient][summand] {
                hidden_entry
            } else {
                (0..3).map(|side| rounded[side][line[side]]).sum()
            };
            (0..3).for_each(|side| sums[side][line[side]] += value);
        }
    }
    // each pair gets what its three lines lack, which makes the sums of all lines the same
    let largest = *sums.iter().flatten().max().unwrap();
    let total: i64 = sums[0].iter().sum();
    let prime = PRIME as i64;
    let lacking = prime * MIDDLE - 9409 * largest - 194 * (prime * largest - total);
    assert_eq!(lacking % prime, 0);
    let rest = lacking / prime;
    let lack: Vec<Vec<i64>> = sums
        .iter()
        .map(|side| side.iter().map(|sum| prime * (largest - sum)).collect())
        .collect();
    let first = |side: usize, value: i64| if side == 0 { value + rest } else { value };
    let mut lists: Vec<Vec<i64>> = (0..3)
        .map(|side| {
            (0..PRIME)
                .map(|line| first(side, 9409 * rounded[side][line]) + lack[side][line])
                .collect()
        })
        .collect();
    lists.extend((0..3).map(|side| {
        let start = if side == 0 {
            9409 * hidden_entry + rest
        } else {
            0
        };
        lack[side]
            .iter()
            .map(|value| value + start)
            .collect::<Vec<i64>>()
    }));
    assert!(lists
        .iter()
        .flatten()
        .all(|value| (0..1 << 32).contains(value)));
    lists
}

/// What two quotients share at most, in hundredths, and the summands may share the rest of 25.6.
fn share(hidden: &Table<bool>, lists: &[Vec<i64>]) -> i64 {
    let distance = |quotient: usize, summand: usize| {
        let line = lines(quotient, summand);
        let start = if hidden[quotient][summand] { 3 } else { 0 };
        let entry: i64 = (0..3).map(|side| lists[start + side][line[side]]).sum();
        (entry - MIDDLE).abs() as f64 / (9409 * SCALE) as f64
    };
    let most = |value: &dyn Fn(usize, usize) -> f64| {
        let mut most = 0.0f64;
        for first in 0..PRIME {
            for second in 0..first {
                most = most.max(
                    (0..PRIME)
                        .map(|answer| value(first, answer) * value(second, answer))
                        .sum(),
                );
            }
        }
        most
    };
    let quotients =
        most(&|quotient, answer| distance(quotient, (answer + PRIME - quotient) % PRIME));
    let summands = most(&|summand, answer| distance((answer + PRIME - summand) % PRIME, summand));
    assert!(quotients + summands < 25.58);
    ((quotients + 25.6 - summands) * 50.0).round() as i64
}

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|seed| seed.parse().ok())
        .expect("give a seed");
    let hidden = hidden_pairs(seed);
    let lists = entry_lists(&hidden);
    let share = share(&hidden, &lists);
    let masks = [
        "Seeds0And1",
        "Seeds2And3",
        "Seeds4And5",
        "Seeds6And7",
        "Seeds8And9",
    ][seed as usize / 2];
    println!(
        "module

public import Transformer.TwoBases.TablePrice.Splits.{masks}
public import Transformer.TwoBases.TablePrice.SplitWeights

/-!
# The weights of the pairs of the recorded split of seed {seed}

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
`scripts/real_price_weights.rs` prints this file from the seed. The kernel squares three tables of
97 rows three times each, and checks the lines, the characters and what two rows share.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice.Splits

/-- The numbers for the `x`, the `c` and the answers of seed {seed}. -/
def lists{seed} : Lists where"
    );
    let names = [
        "seenRow",
        "seenColumn",
        "seenAnswer",
        "hiddenRow",
        "hiddenColumn",
        "hiddenAnswer",
    ];
    for (name, list) in names.iter().zip(&lists) {
        println!("  {name} := packedList [");
        let mut line = String::from("   ");
        for (place, value) in list.iter().enumerate() {
            let word = if place + 1 == list.len() {
                format!(" {value}]")
            } else {
                format!(" {value},")
            };
            if line.len() + word.len() > 100 {
                println!("{line}");
                line = String::from("   ");
            }
            line += &word;
        }
        println!("{line}");
    }
    println!(
        "
/-- **The weights of seed {seed} are what they should be.** -/
theorem certified{seed} : Certified rows{seed} lists{seed} {share} where"
    );
    let checks = [
        "row_even",
        "column_even",
        "answer_even",
        "fits",
        "norm",
        "answer_norm",
        "summand_norm",
        "wave",
        "summand_wave",
        "answer_wave",
        "answer_share",
        "summand_share",
    ];
    for check in checks {
        println!("  {check} := by decide +kernel");
    }
    println!(
        "
end Transformer.TwoBases.TablePrice.Splits"
    );
}
