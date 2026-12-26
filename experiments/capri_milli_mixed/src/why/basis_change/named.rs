//! `why basis-change named DIR UPDATE`: whether the state at `b` and at `c` tells the value of `x = a / b`, after each write. A pair `(a, b)`
//! is given the value whose mean state over the other pairs is nearest.

use super::network::{Change, Network, Pairs};
use crate::model::P;

/// The share of the pairs given their own `x`. `states` holds a row of `width` for each `x` and each of its `b`, as many for every `x`.
pub fn share(states: &[f32], width: usize) -> f64 {
    let count = states.len() / width / P;
    let rows = || states.chunks_exact(width).enumerate().map(|(i, row)| (i / count, row));
    let mut means = vec![0f64; P * width];
    for (x, row) in rows() {
        let mean = means[x * width..].iter_mut();
        mean.zip(row).for_each(|(mean, value)| *mean += f64::from(*value) / count as f64);
    }
    // A pair is taken out of the mean of its own value.
    let own = (count as f64 / (count - 1) as f64).powi(2);
    let named = |x: usize, row: &[f32]| {
        let away = means.chunks_exact(width).enumerate().map(|(value, mean)| {
            let far = row.iter().zip(mean).map(|(state, mean)| (f64::from(*state) - mean).powi(2)).sum::<f64>();
            if value == x { far * own } else { far }
        });
        away.enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).is_some_and(|(value, _)| value == x)
    };
    100.0 * rows().filter(|(x, row)| named(*x, row)).count() as f64 / (P * count) as f64
}

/// Prints the share after each write, at `b` and, in the mean over all `c`, at `c`.
pub fn print(network: &Network, threads: usize) {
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
    println!("pairs (a, b) given their own x, at b and at c");
    for i in 0..count {
        let of =
            |place: usize| share(&kept.iter().flat_map(|kept| kept[2 * i + place].clone()).collect::<Vec<_>>(), width);
        println!("after write {i}: {:7.2} {:7.2}", of(0), of(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    /// States that are a code of `x` and noise name every pair; noise alone names one in 97.
    #[test]
    fn a_code_of_values_is_read() {
        let width = 32;
        let mut random = Random(4);
        let code: Vec<f32> = random.normals(P * width, 1.0);
        let mut states = random.normals(P * (P - 1) * width, 0.3);
        assert!(share(&states, width) < 3.0);
        for (i, row) in states.chunks_exact_mut(width).enumerate() {
            row.iter_mut().zip(&code[i / (P - 1) * width..]).for_each(|(state, code)| *state += code);
        }
        assert_eq!(share(&states, width), 100.0);
    }
}
