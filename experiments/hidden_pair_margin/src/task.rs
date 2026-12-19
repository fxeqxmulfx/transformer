//! Addition mod `p` with pairs hidden, and the symmetries that keep the hidden set.

use crate::neuron::Neuron;

pub type Pair = (usize, usize);

/// One margin: of the pair `(x, c)` over the candidate at a distance 1 to `modulus − 1` from its
/// answer.
pub type Cell = (Pair, usize);

/// `(x + c) mod modulus` with some pairs `(x, c)` hidden.
pub struct Task {
    pub modulus: usize,
    pub seen: Vec<Pair>,
    pub hidden: Vec<Pair>,
}

/// The largest margin of a network that sees every pair (Morwani et al., arXiv 2311.07568,
/// Theorem 7).
pub fn full_margin(modulus: usize) -> f64 {
    (2.0f64 / 27.0).sqrt() / ((modulus as f64).sqrt() * (modulus - 1) as f64)
}

impl Task {
    pub fn new(modulus: usize, hidden: Vec<Pair>) -> Self {
        let seen = (0..modulus * modulus).map(|at| (at / modulus, at % modulus)).filter(|p| !hidden.contains(p));
        Task { modulus, seen: seen.collect(), hidden }
    }

    /// Every margin of some pairs.
    pub fn cells(&self, pairs: &[Pair]) -> Vec<Cell> {
        pairs.iter().flat_map(|&pair| (1..self.modulus).map(move |distance| (pair, distance))).collect()
    }

    /// A neuron's margin in units of [`full_margin`].
    pub fn margin(&self, neuron: &Neuron, ((x, c), distance): Cell) -> f64 {
        let modulus = self.modulus;
        let output = &neuron.0[2 * modulus..];
        let answer = (x + c) % modulus;
        let square = (neuron.0[x] + neuron.0[modulus + c]).powi(2);
        square * (output[answer] - output[(answer + distance) % modulus]) / full_margin(modulus)
    }

    /// The seen margins in sets that the symmetries move onto one another, of the symmetries
    /// `x ↦ a x + i`, `c ↦ a c + j`, with or without `x` and `c` exchanged, that keep the hidden pairs
    /// and the set `aim` of hidden margins. Moving a network's neurons by such a symmetry moves its
    /// margins alike and keeps its norm, so the mean of the moved networks is as good as the network
    /// for every question that is asked of `aim`'s mean and of the least seen margin. Only the means
    /// over these sets then count.
    pub fn orbits(&self, aim: &[Cell]) -> Vec<Vec<Cell>> {
        let modulus = self.modulus;
        let place = |((x, c), distance): Cell| (x * modulus + c) * modulus + distance;
        let mut group: Vec<usize> = (0..modulus * modulus * modulus).collect();
        fn root(group: &mut [usize], mut at: usize) -> usize {
            while group[at] != at {
                group[at] = group[group[at]];
                at = group[at];
            }
            at
        }
        let mut is_hidden = vec![false; modulus * modulus];
        self.hidden.iter().for_each(|&(x, c)| is_hidden[x * modulus + c] = true);
        let mut is_aim = vec![false; modulus * modulus * modulus];
        aim.iter().for_each(|&cell| is_aim[place(cell)] = true);
        let seen = self.cells(&self.seen);
        for code in 0..2 * (modulus - 1) * modulus * modulus {
            let (scale, i, j) =
                (code / 2 % (modulus - 1) + 1, code / 2 / (modulus - 1) % modulus, code / 2 / (modulus - 1) / modulus);
            let moved = |((x, c), distance): Cell| {
                let (x, c) = if code % 2 == 1 { (c, x) } else { (x, c) };
                (((scale * x + i) % modulus, (scale * c + j) % modulus), scale * distance % modulus)
            };
            let keeps = self.hidden.iter().all(|&pair| {
                let (x, c) = moved((pair, 1)).0;
                is_hidden[x * modulus + c]
            }) && aim.iter().all(|&cell| is_aim[place(moved(cell))]);
            if keeps {
                for &cell in &seen {
                    let (one, other) = (root(&mut group, place(cell)), root(&mut group, place(moved(cell))));
                    group[one] = other;
                }
            }
        }
        let mut orbits: Vec<Vec<Cell>> = vec![Vec::new(); modulus * modulus * modulus];
        seen.iter().for_each(|&cell| orbits[root(&mut group, place(cell))].push(cell));
        orbits.retain(|orbit| !orbit.is_empty());
        orbits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neuron::Random;

    /// The margin of a neuron is the difference of its two scores.
    #[test]
    fn margins_are_differences_of_scores() {
        let task = Task::new(5, vec![(1, 2)]);
        let mut random = Random(2);
        let neuron = Neuron((0..15).map(|_| random.centered()).collect());
        let score = |q: usize| (neuron.0[3] + neuron.0[5 + 4]).powi(2) * neuron.0[10 + q];
        for distance in 1..5 {
            let margin = task.margin(&neuron, ((3, 4), distance)) * full_margin(5);
            assert!((margin - (score(2) - score((2 + distance) % 5))).abs() < 1e-15);
        }
        assert_eq!((task.seen.len(), task.hidden.len()), (24, 1));
    }

    /// With nothing hidden all margins are alike. With one hidden pair the sets have at most
    /// `2 (p − 1)` margins, and one margin aimed at leaves only the exchange of `x` and `c`.
    #[test]
    fn orbits_are_those_of_the_symmetries() {
        assert_eq!(Task::new(7, Vec::new()).orbits(&[]).len(), 1);
        let task = Task::new(7, vec![(2, 3)]);
        let orbits = task.orbits(&task.cells(&task.hidden));
        assert_eq!(orbits.iter().map(Vec::len).sum::<usize>(), 48 * 6);
        assert!(orbits.iter().all(|orbit| orbit.len() == 6 || orbit.len() == 12));
        assert!(task.orbits(&[((2, 3), 1)]).iter().all(|orbit| orbit.len() <= 2));
    }
}
