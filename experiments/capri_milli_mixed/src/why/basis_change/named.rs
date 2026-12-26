//! `why basis-change named DIR UPDATE`: whether the state at `b` and at `c` tells the value of `x = a / b`, after each write, of the pairs
//! `(a, b)` seen in training and of the hidden ones. A pair is given the value whose mean state over the seen pairs is nearest.

use super::network::{Change, Network, Pairs, Parts};
use crate::model::P;

/// The shares of the seen and of the hidden pairs given their own `x`. `states` holds a row of `width` for each `x` and each `b` from 1.
fn shares(states: &[f32], width: usize, hidden: impl Fn(usize, usize) -> bool) -> [f64; 2] {
    let row = |x: usize, b: usize| {
        let at = (x * (P - 1) + b - 1) * width;
        &states[at..at + width]
    };
    let mut means = vec![0f64; P * width];
    for (x, mean) in means.chunks_exact_mut(width).enumerate() {
        let seen: Vec<usize> = (1..P).filter(|&b| !hidden(x, b)).collect();
        for &b in &seen {
            mean.iter_mut().zip(row(x, b)).for_each(|(mean, value)| *mean += f64::from(*value) / seen.len() as f64);
        }
    }
    let (mut right, mut count) = ([0usize; 2], [0usize; 2]);
    for x in 0..P {
        for b in 1..P {
            let part = usize::from(hidden(x, b));
            // A seen pair is taken out of the mean of its own value.
            let others = (1..P).filter(|&b| !hidden(x, b)).count() as f64;
            let own = if part == 0 { others / (others - 1.0) } else { 1.0 };
            let away = |value: usize| {
                let parts = row(x, b).iter().zip(&means[value * width..(value + 1) * width]);
                let far = parts.map(|(state, mean)| (f64::from(*state) - mean).powi(2)).sum::<f64>();
                if value == x { far * own * own } else { far }
            };
            let nearest = (0..P).map(away).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).map(|(value, _)| value);
            right[part] += usize::from(nearest == Some(x));
            count[part] += 1;
        }
    }
    [0, 1].map(|part| 100.0 * right[part] as f64 / count[part].max(1) as f64)
}

/// Prints the shares after each write, at `b` and, in the mean over all `c`, at `c`.
pub fn print(network: &Network, parts: &Parts, threads: usize) {
    let width = network.shape.width;
    let count = 2 * network.shape.layers + 1;
    let kept = network.fold(
        threads,
        &Pairs::all(),
        &Change::default(),
        |_| vec![Vec::<f32>::new(); 2 * count],
        |kept, run| {
            for i in 0..count {
                kept[2 * i].extend_from_slice(&run.states_b[i]);
                let mean = |v: usize| run.states[i].iter().skip(v).step_by(width).sum::<f32>() / P as f32;
                kept[2 * i + 1].extend((0..width).map(mean));
            }
        },
    );
    let hidden = |x: usize, b: usize| parts.of(x * b % P, b, 0) == 2;
    println!("pairs given their own x: seen and hidden at b, seen and hidden at c");
    for i in 0..count {
        let of = |place: usize| {
            shares(
                &kept.iter().flat_map(|kept| kept[2 * i + place].iter().copied()).collect::<Vec<f32>>(),
                width,
                hidden,
            )
        };
        let ([seen_b, hidden_b], [seen_c, hidden_c]) = (of(0), of(1));
        println!("after write {i}: {seen_b:7.2} {hidden_b:7.2} {seen_c:7.2} {hidden_c:7.2}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// States that are a code of `x` and noise name every pair; where the hidden pairs hold the code of another value, only the seen ones; and
    /// noise alone names one in 97.
    #[test]
    fn a_code_of_values_is_read() {
        let width = 32;
        let mut random = Random(4);
        let code: Vec<f32> = random.normals(P * width, 1.0);
        let hidden = |x: usize, b: usize| (x + 7 * b).is_multiple_of(19);
        let mut states = |code_of: &dyn Fn(usize, usize) -> Option<usize>| {
            let mut states = random.normals(P * (P - 1) * width, 0.3);
            for (i, row) in states.chunks_exact_mut(width).enumerate() {
                if let Some(value) = code_of(i / (P - 1), i % (P - 1) + 1) {
                    row.iter_mut().zip(&code[value * width..]).for_each(|(state, code)| *state += code);
                }
            }
            states
        };
        let whole = states(&|x, _| Some(x));
        assert_eq!(shares(&whole, width, hidden), [100.0, 100.0]);
        let table = states(&|x, b| Some(if hidden(x, b) { (x + 1 + b) % P } else { x }));
        let [seen, others] = shares(&table, width, hidden);
        assert!(seen == 100.0 && others < 3.0, "{others}");
        let noise = shares(&states(&|_, _| None), width, hidden);
        assert!(noise.iter().all(|&share| share < 4.0), "{noise:?}");
    }
}
