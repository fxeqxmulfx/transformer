//! What the last block reads at `c`, changed while the whole network trains on the card: the network's own table over `(x, c)`, the part
//! `i(x, c)` of the state there that is, in the mean over `b`, neither of `x` nor of `c`, taken out, dealt to other triples or added once more.
//! It is worked out from all triples every so many updates. The backward pass takes what is added for a constant.

use super::alone::{dealt_pair, interaction};
use crate::data::Row;
use crate::model::P;
use crate::recipe::{self, Recipe};
use crate::{Result, asked};
use std::cell::RefCell;
use std::rc::Rc;

/// How much of `i` of the triple's own pair is added to the state, and of a pair drawn at random for each triple.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dose {
    own: f32,
    dealt: f32,
}

impl Dose {
    pub fn named(name: &str) -> Result<Self> {
        let (own, dealt) = match name {
            "watched" => (0.0, 0.0),
            "additive" => (-1.0, 0.0),
            "dealt" => (-1.0, 1.0),
            "doubled" => (1.0, 0.0),
            "doubled-dealt" => (0.0, 1.0),
            other => {
                return Err(format!("no front {other}: watched, additive, dealt, doubled or doubled-dealt").into());
            }
        };
        Ok(Dose { own, dealt })
    }
}

/// What a pass does with the states.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Plain,
    Measured,
    Changed,
}

struct Table {
    stage: Stage,
    dose: Dose,
    seed: u64,
    width: usize,
    /// `a / b` by `a` and `b`.
    quotients: Vec<usize>,
    /// The sums of the states of each pair `(x, c)` over `b`, while they are measured.
    sums: Vec<f32>,
    /// `i`, by `x`, `c` and channel.
    rest: Vec<f32>,
}

/// The two BF16 values of a word, the first in the low half.
fn halves(word: u32) -> [f32; 2] {
    [f32::from_bits(word << 16), f32::from_bits(word & 0xffff_0000)]
}

/// A number in BF16, as `bf16` rounds it, without its case of what is no number.
fn rounded(number: f32) -> u32 {
    let bits = number.to_bits();
    (bits + 0x7fff + (bits >> 16 & 1)) >> 16
}

impl Table {
    /// Changes the packed `rows` of the windows of `tokens`, by position, or adds them up. A window with `b = 0` fills a batch.
    fn visit(&mut self, tokens: &[u32], rows: &mut [u32]) -> bool {
        if self.stage == Stage::Plain {
            return false;
        }
        let (words, windows) = (self.width / 2, tokens.len() / 3);
        for (window, row) in rows.chunks_exact_mut(words).enumerate() {
            let [a, b, c] = [0, 1, 2].map(|t| tokens[t * windows + window] as usize);
            if b == 0 {
                continue;
            }
            let x = self.quotients[a * P + b];
            let pair = (x * P + c) * self.width;
            if self.stage == Stage::Measured {
                let sums = &mut self.sums[pair..pair + self.width];
                sums.as_chunks_mut::<2>().0.iter_mut().zip(&*row).for_each(|(sums, &word)| {
                    let [low, high] = halves(word);
                    *sums = [sums[0] + low, sums[1] + high];
                });
                continue;
            }
            let other = dealt_pair(self.seed, (x * P + b) * P + c) * self.width;
            let [own, dealt] = [pair, other].map(|at| self.rest[at..at + self.width].as_chunks::<2>().0);
            for (word, (own, dealt)) in row.iter_mut().zip(own.iter().zip(dealt)) {
                let state = halves(*word);
                let changed = [0, 1].map(|i| state[i] + self.dose.own * own[i] + self.dose.dealt * dealt[i]);
                *word = rounded(changed[0]) | rounded(changed[1]) << 16;
            }
        }
        self.stage == Stage::Changed
    }
}

/// The last block's reading of a model on the card, changed.
pub struct Between {
    table: Rc<RefCell<Table>>,
    every: usize,
    tokens: Vec<[u32; 3]>,
    targets: Vec<[u32; 3]>,
}

/// What a measurement found: the share of the variance of the mean state of `(x, c)` that `i` holds, and how far `i` had come from the one in use,
/// as a share of its own power.
pub struct Measured {
    pub share: f64,
    pub stale: f64,
}

impl Between {
    /// Puts the change of `dose` before the last block of `model`; `rows` are all triples.
    pub fn new(
        model: &mut Recipe,
        width: usize,
        last: usize,
        dose: Dose,
        seed: u64,
        every: usize,
        rows: &[Row],
    ) -> Self {
        let mut quotients = vec![0; P * P];
        (0..P).for_each(|x| (1..P).for_each(|b| quotients[x * b % P * P + b] = x));
        let zeros = || vec![0f32; P * P * width];
        let table = Table { stage: Stage::Changed, dose, seed, width, quotients, sums: zeros(), rest: zeros() };
        let table = Rc::new(RefCell::new(table));
        let shared = Rc::clone(&table);
        let change: recipe::Between =
            Box::new(move |tokens, mut rows| shared.borrow_mut().visit(tokens, &mut rows).then_some(rows));
        model.between = Some((last, change));
        let (tokens, targets) = rows.iter().map(|&row| asked(row, false)).unzip();
        Between { table, every, tokens, targets }
    }

    /// Whether `i` is to be worked out anew before update `step`.
    pub fn due(&self, step: usize) -> bool {
        step.is_multiple_of(self.every)
    }

    /// Works `i` out anew, from the states of all triples as the blocks before the last one now give them.
    pub fn measure(&self, model: &mut Recipe) -> Result<Measured> {
        {
            let mut table = self.table.borrow_mut();
            table.stage = Stage::Measured;
            table.sums.fill(0.0);
        }
        model.score(&self.tokens, &self.targets)?;
        let mut table = self.table.borrow_mut();
        table.stage = Stage::Changed;
        let means = table.sums.iter().map(|sum| f64::from(*sum) / (P - 1) as f64).collect();
        let (rest, [own, whole]) = interaction(means, table.width);
        let far: f64 = rest.iter().zip(&table.rest).map(|(new, old)| (new - f64::from(*old)).powi(2)).sum();
        table.rest = rest.into_iter().map(|value| value as f32).collect();
        Ok(Measured { share: own / whole, stale: far / own })
    }

    /// Runs `ask` on the network as it is, unchanged.
    pub fn plain<T>(&self, ask: impl FnOnce() -> Result<T>) -> Result<T> {
        self.table.borrow_mut().stage = Stage::Plain;
        let answer = ask();
        self.table.borrow_mut().stage = Stage::Changed;
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{bf16, pack};

    /// States that are a function of `x`, one of `c` and a table, given to the sums and then changed: without their own table they are the two
    /// functions, and with it once more the table is there twice.
    #[test]
    fn the_table_is_taken_out_and_added() -> Result<()> {
        let width = 4;
        let mut random = crate::data::Random(3);
        // Values that BF16 holds to 1 in 256.
        let [of_x, of_c, rest] = [P, P, P * P].map(|count| random.normals(count * width, 1.0));
        let mut quotients = vec![0; P * P];
        (0..P).for_each(|x| (1..P).for_each(|b| quotients[x * b % P * P + b] = x));
        let state = |x: usize, c: usize| -> Vec<f32> {
            (0..width).map(|j| of_x[x * width + j] + of_c[c * width + j] + rest[(x * P + c) * width + j]).collect()
        };
        let mut tokens = [Vec::new(), Vec::new(), Vec::new()];
        let mut rows = Vec::new();
        for (x, b, c) in (0..P).flat_map(|x| (1..P).flat_map(move |b| (0..P).map(move |c| (x, b, c)))) {
            [x * b % P, b, c].iter().zip(&mut tokens).for_each(|(token, all)| all.push(*token as u32));
            rows.extend(pack(&state(x, c)));
        }
        let tokens = tokens.concat();
        let table = |dose: &str| -> Result<Vec<u32>> {
            let mut table = Table {
                stage: Stage::Measured,
                dose: Dose::named(dose)?,
                seed: 5,
                width,
                quotients: quotients.clone(),
                sums: vec![0.0; P * P * width],
                rest: Vec::new(),
            };
            assert!(!table.visit(&tokens, &mut rows.clone()));
            let means = table.sums.iter().map(|sum| f64::from(*sum) / (P - 1) as f64).collect();
            table.rest = interaction(means, width).0.into_iter().map(|value| value as f32).collect();
            table.stage = Stage::Changed;
            let mut changed = rows.clone();
            assert!(table.visit(&tokens, &mut changed));
            Ok(changed)
        };
        let share = |rows: &[u32]| {
            let mut means = vec![0f64; P * P * width];
            for (i, row) in rows.chunks_exact(width / 2).enumerate() {
                let pair = (i / P / (P - 1) * P + i % P) * width;
                let values = row.iter().flat_map(|&word| halves(word));
                means[pair..pair + width]
                    .iter_mut()
                    .zip(values)
                    .for_each(|(sum, v)| *sum += f64::from(v) / (P - 1) as f64);
            }
            let (_, [own, whole]) = interaction(means, width);
            own / whole
        };
        for number in random.normals(1000, 3.0).into_iter().chain([0.0, -0.0, 1e-30]) {
            assert_eq!(rounded(number), u32::from(bf16(number)));
        }
        let own = share(&rows);
        assert!((own - 1.0 / 3.0).abs() < 0.05, "{own}");
        assert!(table("watched")? == rows);
        assert!(share(&table("additive")?) < 1e-4);
        assert!((share(&table("doubled")?) - 4.0 * own / (1.0 + 3.0 * own)).abs() < 0.01);
        assert!(share(&table("dealt")?) < 0.01);
        assert!((share(&table("doubled-dealt")?) - own).abs() < 0.02);
        Ok(())
    }
}
