//! The largest margin of a network of square neurons over the seen pairs, and the least margin that a
//! network near it can give hidden ones.
//!
//! A network is a sum of neurons of norm 1 with weights `≥ 0`: a neuron scaled by `t` counts `t³`
//! times, in its scores and in the cube of the `L₂,₃` norm alike, so a network of norm at most 1 is a
//! mixture of unit neurons of total weight at most 1. Both questions are then linear programs over
//! the infinitely many neurons. Neurons come in by turns (column generation): the program over the
//! neurons at hand gives weights of the margins, and [`Weighting::climb`] seeks the neurons that those
//! weights like best.
//!
//! The network found is a bound from one side by its own margins. The bound from the other side is
//! the value of the best neuron for the weights, and rests on the search finding it.

use crate::linear_program::{Program, THREADS, dot};
use crate::neuron::{Neuron, Random, Weighting, clock_neuron, purity};
use crate::task::{Cell, Pair, Task, full_margin};

/// How hard to look: the random starts of a round, the gap to stop at, and the rounds.
#[derive(Clone, Copy)]
pub struct Effort {
    pub starts: usize,
    pub gap: f64,
    pub rounds: usize,
}

pub enum Question<'a> {
    /// The most that every seen margin can reach.
    Largest,
    /// The least mean of the hidden margins `aim` with every seen margin at least `floor`; `start` is
    /// a network that keeps the floor.
    Least { aim: &'a [Cell], floor: f64, start: &'a Network },
}

/// A mixture of neurons and the bounds of what it answers, in units of [`full_margin`].
pub struct Network {
    pub neurons: Vec<Neuron>,
    pub weights: Vec<f64>,
    /// The value that the network itself reaches, and the bound that no network passes.
    pub reached: f64,
    pub bound: f64,
    pub rounds: usize,
}

impl Task {
    /// The least margin of a network over some pairs.
    pub fn least_margin(&self, network: &Network, pairs: &[Pair]) -> f64 {
        let margins = self.cells(pairs).into_iter().map(|cell| {
            let parts = network.neurons.iter().zip(&network.weights);
            parts.map(|(neuron, weight)| weight * self.margin(neuron, cell)).sum::<f64>()
        });
        margins.fold(f64::INFINITY, f64::min)
    }

    /// The clock neurons of every frequency, their phases at the moves of the pairs.
    fn clock_neurons(&self) -> Vec<Neuron> {
        let modulus = self.modulus;
        let phase = |at: usize| at as f64 / modulus as f64;
        (1..=modulus / 2)
            .flat_map(|k| (0..modulus * modulus).map(move |at| (k, at)))
            .map(|(k, at)| clock_neuron(modulus, k, (phase(at / modulus), phase(at % modulus))))
            .collect()
    }

    /// The neurons that a search on `weighting` ends at, the best first, no two alike.
    fn search(
        &self,
        weighting: &Weighting,
        start: &[Neuron],
        effort: Effort,
        random: &mut Random,
    ) -> Vec<(f64, Neuron)> {
        let size = 3 * self.modulus;
        let climb = |neurons: Vec<Neuron>, steps: usize| -> Vec<(f64, Neuron)> {
            std::thread::scope(|scope| {
                let parts = neurons.chunks(neurons.len().div_ceil(THREADS));
                let climbs = parts.map(|part| {
                    scope.spawn(move || part.iter().map(|one| weighting.climb(one.clone(), steps)).collect::<Vec<_>>())
                });
                climbs.collect::<Vec<_>>().into_iter().flat_map(|climb| climb.join().unwrap()).collect()
            })
        };
        let mut neurons = start.to_vec();
        neurons.extend((0..effort.starts).map(|_| Neuron((0..size).map(|_| random.centered()).collect())));
        let mut found = climb(neurons, 300);
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        // The best few to the end.
        let rest = found.split_off(found.len().min(20));
        found = climb(found.into_iter().map(|(_, neuron)| neuron).collect(), 20_000);
        found.extend(rest);
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut kept: Vec<(f64, Neuron)> = Vec::new();
        for (value, neuron) in found {
            let alike = |other: &Neuron| {
                let outputs = dot(&neuron.0[2 * self.modulus..], &other.0[2 * self.modulus..]);
                let inputs = dot(&neuron.0[..2 * self.modulus], &other.0[..2 * self.modulus]);
                outputs + inputs.abs() > 1.0 - 1e-9
            };
            if !kept.iter().any(|(_, other)| alike(other)) {
                kept.push((value, neuron));
            }
        }
        kept
    }

    pub fn answer(&self, question: &Question, effort: Effort, random: &mut Random) -> Network {
        let (aim, floor, sign) = match question {
            Question::Largest => (&[][..], 0.0, 1.0),
            Question::Least { aim, floor, .. } => (*aim, *floor, -1.0),
        };
        let largest = matches!(question, Question::Largest);
        let orbits = self.orbits(aim);
        let mean = |neuron: &Neuron, cells: &[Cell]| {
            cells.iter().map(|&cell| self.margin(neuron, cell)).sum::<f64>() / cells.len() as f64
        };
        let mut neurons = self.clock_neurons();
        if let Question::Least { start, .. } = question {
            neurons.extend(start.heaviest(1000));
        }
        let mut columns: Vec<Vec<f64>> = Vec::new();
        let mut aims: Vec<f64> = Vec::new();
        // The weights of the best bound so far. A round asks between them and the program's own.
        let mut center: Option<Vec<f64>> = None;
        let mut bound = sign * f64::INFINITY;
        let mut round = 0;
        loop {
            round += 1;
            for neuron in &neurons[columns.len()..] {
                columns.push(orbits.iter().map(|orbit| mean(neuron, orbit)).collect());
                aims.push(if aim.is_empty() { 0.0 } else { mean(neuron, aim) });
            }
            let count = neurons.len();
            // The rows: every orbit's margin at least the floor (or the last variable), the norm at
            // most 1.
            let last = if largest { vec![-1.0] } else { vec![] };
            let mut rows: Vec<Vec<f64>> = (0..orbits.len())
                .map(|orbit| columns.iter().map(|column| column[orbit]).chain(last.iter().copied()).collect())
                .collect();
            rows.push((0..count).map(|_| -1.0).chain(last.iter().map(|_| 0.0)).collect());
            let cost: Vec<f64> = aims.iter().copied().chain(last.iter().copied()).collect();
            let mut floors = vec![floor; orbits.len()];
            floors.push(-1.0);
            let solution = Program { cost, rows, floor: floors }.solve(1e-3 * effort.gap);
            let mut weights = solution.primal[..count].to_vec();
            if largest {
                let total: f64 = weights.iter().sum();
                weights.iter_mut().for_each(|weight| *weight /= total);
            }
            let reached = if largest {
                let of = |orbit: usize| columns.iter().zip(&weights).map(|(column, w)| column[orbit] * w).sum::<f64>();
                (0..orbits.len()).map(of).fold(f64::INFINITY, f64::min)
            } else {
                dot(&aims, &weights)
            };
            let network = Network { neurons: neurons.clone(), weights, reached, bound, rounds: round };
            let duals = &solution.dual[..orbits.len()];
            let sum: f64 = if largest { duals.iter().sum() } else { 1.0 };
            let own: Vec<f64> = duals.iter().map(|dual| dual / sum).collect();
            for pull in [0.7, 0.0] {
                let asked: Vec<f64> = match &center {
                    Some(center) => center.iter().zip(&own).map(|(c, o)| pull * c + (1.0 - pull) * o).collect(),
                    None => own.clone(),
                };
                let mut weighting = Weighting::zero(self.modulus);
                let unit = full_margin(self.modulus);
                for (orbit, weight) in orbits.iter().zip(&asked) {
                    for &(pair, distance) in orbit {
                        weighting.add_margin(pair, distance, weight / (orbit.len() as f64 * unit));
                    }
                }
                for &(pair, distance) in aim {
                    weighting.add_margin(pair, distance, -1.0 / (aim.len() as f64 * unit));
                }
                let found = self.search(&weighting, &network.heaviest(40), effort, random);
                let most = found[0].0;
                // No network of norm 1 has a larger least margin than the value of the best neuron;
                // and the aim is at least the floor times the weights, less that value.
                let here = if largest { most } else { floor * asked.iter().sum::<f64>() - most.max(0.0) };
                if sign * here < sign * bound {
                    bound = here;
                    center = Some(asked);
                }
                // The neurons that the program's own weights would take in.
                let price = if largest { reached } else { *solution.dual.last().unwrap() };
                let before = neurons.len();
                for (_, neuron) in found {
                    let value: f64 = orbits.iter().zip(&own).map(|(orbit, w)| w * mean(&neuron, orbit)).sum();
                    let value = if aim.is_empty() { value } else { value - mean(&neuron, aim) };
                    if value > price && neurons.len() < before + 60 {
                        neurons.push(neuron);
                    }
                }
                if neurons.len() > before {
                    break;
                }
            }
            let done = (bound - reached).abs() < effort.gap * reached.abs().max(1.0);
            if done || neurons.len() == count || round == effort.rounds {
                return Network { bound, ..network };
            }
        }
    }
}

impl Network {
    fn heaviest(&self, count: usize) -> Vec<Neuron> {
        let mut order: Vec<usize> = (0..self.neurons.len()).filter(|&at| self.weights[at] > 1e-9).collect();
        order.sort_by(|&a, &b| self.weights[b].total_cmp(&self.weights[a]));
        order.into_iter().take(count).map(|at| self.neurons[at].clone()).collect()
    }

    /// The mean [`purity`] of the neurons by weight: 1 for a network of clock neurons.
    pub fn purity(&self, modulus: usize) -> f64 {
        let total: f64 = self.weights.iter().sum();
        let pure: f64 = self.neurons.iter().zip(&self.weights).map(|(neuron, w)| w * purity(modulus, neuron)).sum();
        pure / total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With every pair seen the largest margin is that of the theorem, reached by clock neurons.
    #[test]
    fn with_every_pair_seen_the_margin_is_the_theorems() {
        for modulus in [5, 7, 11] {
            let task = Task::new(modulus, Vec::new());
            let effort = Effort { starts: 200, gap: 1e-6, rounds: 30 };
            let network = task.answer(&Question::Largest, effort, &mut Random(1));
            assert!((network.reached - 1.0).abs() < 1e-5, "{modulus}: {}", network.reached);
            assert!((network.bound - 1.0).abs() < 1e-5, "{modulus}: {}", network.bound);
            assert!(network.purity(modulus) > 1.0 - 1e-4, "{modulus}: {}", network.purity(modulus));
        }
    }
}
