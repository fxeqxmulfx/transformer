//! `why basis-change tables DIR UPDATE...`: the network's own table over `(x, c)` in the state at `c`, the part that is, in the mean over `b`, neither
//! of `x` nor of `c`: its share of the variance after each write in front of the last block, and which write made it.

use super::alone::interaction;
use super::network::{Change, Network, Pairs, Parts, Run};
use crate::model::P;

/// What one network shows.
pub struct Tables {
    /// The shares right of the seen, the held-out and the hidden triples, in 100.
    pub right: [f64; 3],
    /// By state at `c` in front of the last block, from the first write on, the share of its variance over `(x, c)`, in 100.
    pub shares: Vec<f64>,
    /// How much of the last state's table each write made, by its projection on it; they add up to 100.
    pub written: Vec<f64>,
}

impl Tables {
    pub fn of(network: &Network, threads: usize, parts: &Parts) -> Self {
        let (width, states) = (network.shape.width, 2 * (network.shape.layers - 1));
        let runs = network.fold(
            threads,
            &Pairs::all(),
            &Change::default(),
            |_| (vec![vec![0f32; P * width]; states], [0f64; 3], [0f64; 3]),
            |(sums, right, count), run: &Run| {
                for (sums, state) in sums.iter_mut().zip(&run.states[1..]) {
                    sums.iter_mut().zip(state).for_each(|(sum, value)| *sum += value);
                }
                for (c, scores) in run.scores.chunks_exact(P).enumerate() {
                    let best = (0..P).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap_or(0);
                    let part = parts.of(run.a, run.b, c);
                    count[part] += 1.0;
                    right[part] += f64::from(best == (run.x + c) % P);
                }
            },
        );
        let tables: Vec<(Vec<f64>, [f64; 2])> = (0..states)
            .map(|i| {
                let means = runs.iter().flat_map(|(sums, ..)| &sums[i]).map(|sum| f64::from(*sum) / (P - 1) as f64);
                interaction(means.collect(), width)
            })
            .collect();
        let sum = |of: &dyn Fn(usize) -> f64| (0..P).map(of).sum::<f64>();
        let (whole, along) = (&tables[states - 1].0, |table: &[f64], other: &[f64]| -> f64 {
            table.iter().zip(other).map(|(a, b)| a * b).sum()
        });
        let up_to: Vec<f64> =
            tables.iter().map(|(table, _)| 100.0 * along(table, whole) / along(whole, whole)).collect();
        Tables {
            right: [0, 1, 2].map(|part| 100.0 * sum(&|x| runs[x].1[part]) / sum(&|x| runs[x].2[part]).max(1.0)),
            shares: tables.iter().map(|(_, [own, whole])| 100.0 * own / whole.max(1e-30)).collect(),
            written: (0..states).map(|i| up_to[i] - if i > 0 { up_to[i - 1] } else { 0.0 }).collect(),
        }
    }

    pub fn print(&self, update: usize) {
        let row = |values: &[f64]| values.iter().map(|value| format!("{value:7.2}")).collect::<String>();
        println!(
            "{update:7}  right {}   table {}   made by {}",
            row(&self.right),
            row(&self.shares),
            row(&self.written)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;
    use crate::model::Shape;

    /// The writes together make the whole table, and a network whose values are 0 in the attention at every block has none: `c` sees itself alone.
    #[test]
    fn the_writes_make_the_table() {
        let shape = Shape::new(16, 2, 24, 3);
        let mut weights: Vec<f64> = initial(7, shape).into_iter().map(|w| 3.0 * f64::from(w)).collect();
        let parts = Parts::new(7, 500);
        let made = Tables::of(&Network::new(&weights, shape), 4, &parts);
        assert_eq!((made.shares.len(), made.written.len()), (4, 4));
        assert!((made.written.iter().sum::<f64>() - 100.0).abs() < 1e-6);
        assert!(made.shares.iter().all(|share| (0.0..=100.0).contains(share)) && made.shares[3] > 0.1);
        for l in 0..3 {
            weights[shape.v(l)..shape.v(l) + 16 * 16].fill(0.0);
        }
        let none = Tables::of(&Network::new(&weights, shape), 4, &parts);
        assert!(none.shares.iter().all(|share| *share < 1e-6), "{:?}", none.shares);
    }
}
