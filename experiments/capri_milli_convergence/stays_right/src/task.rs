//! The seen half of a run, as `Divide::hiding` of `../capri_milli_mixed/src/data.rs` makes it from the seed: the triples
//! `(a, b, c)` with `b ≠ 0`, shuffled and cut in two, and then every seen triple of the first `hidden_pairs` pairs
//! `(a / b, c)` of another shuffle exchanged for a held-out triple of the other pairs.

pub const PRIME: usize = 97;
/// The number `N` of seen triples.
pub const HALF: usize = PRIME * (PRIME - 1) * PRIME / 2;

/// A triple and its answer, `[a, b, c, a / b + c]`.
pub type Triple = [usize; 4];

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    /// A uniform draw below `bound`.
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

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for end in (1..values.len()).rev() {
            let other = self.below(end + 1);
            values.swap(end, other);
        }
    }
}

/// Which pairs `97 x + c`, `x = a / b`, a run hides.
pub fn hidden(seed: u64, hidden_pairs: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..PRIME * PRIME).collect();
    Random(seed ^ 0x6869646570616972).shuffle(&mut order);
    let mut chosen = vec![false; PRIME * PRIME];
    order[..hidden_pairs].iter().for_each(|&index| chosen[index] = true);
    chosen
}

/// The seen triples of a run.
pub fn seen(seed: u64, hidden_pairs: usize) -> Vec<Triple> {
    let inverse: Vec<usize> =
        (0..PRIME).map(|value| (1..PRIME).find(|other| value * other % PRIME == 1).unwrap_or(0)).collect();
    let mut triples = Vec::with_capacity(2 * HALF);
    for a in 0..PRIME {
        for b in 1..PRIME {
            for c in 0..PRIME {
                triples.push([a, b, c, (a * inverse[b] + c) % PRIME]);
            }
        }
    }
    let mut state = seed ^ 0x6469766964650001;
    for index in (1..triples.len()).rev() {
        state = state.wrapping_add(1);
        triples.swap(index, (Random(state).next() % (index as u64 + 1)) as usize);
    }
    let held = triples.split_off(HALF);
    if hidden_pairs == 0 {
        return triples;
    }
    let chosen = hidden(seed, hidden_pairs);
    let hidden = |&[_, _, c, answer]: &Triple| chosen[(answer + PRIME - c) % PRIME * PRIME + c];
    let mut kept: Vec<Triple> = triples.into_iter().filter(|triple| !hidden(triple)).collect();
    let mut others: Vec<Triple> = held.into_iter().filter(|triple| !hidden(triple)).collect();
    let back = others.split_off(others.len() - (HALF - kept.len()));
    kept.extend(back);
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_seen_half_lacks_whole_pairs() {
        let triples = seen(3, 500);
        assert_eq!(triples.iter().collect::<HashSet<_>>().len(), HALF);
        let pairs: HashSet<_> = triples.iter().map(|&[_, _, c, answer]| ((answer + PRIME - c) % PRIME, c)).collect();
        assert_eq!(pairs.len(), PRIME * PRIME - 500);
        assert!(triples.iter().all(|&[a, b, c, answer]| b * ((answer + PRIME - c) % PRIME) % PRIME == a));
    }
}
