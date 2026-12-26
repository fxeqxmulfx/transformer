//! How strongly a rule couples one function of each token: the largest
//! `T = Σ u(a) v(b) w(c) z(q)` over the triples and unit `u`, `v`, `w`, `z`, `u` over `a ≠ 0` and `z` of mean 0. It is the slope
//! that one unit made of a product sees near a start that knows nothing, where the loss falls by `T` times its size.
//!
//! Of the plain rule it is `√97` exactly. In characters `χₖ` of `a` and `b` and waves `ψⱼ` of `c` and `q` it is
//! `Σ ûₖ v̂ₖ G(k, j) ŵⱼ ẑⱼ` with `G` the Gauss sums, all of size `√97`, so by Cauchy and Schwarz no more, and one character with one
//! wave reaches it. Any other names of the quotients leave `Σⱼ |G(48, j)|² = 97 · 96` over the 96 waves, so that some wave
//! has `√97` or more with the real character 48: the field's own names couple the least of all.

use super::rules::Table;
use crate::data::Random;
use crate::model::P;

/// Divides by the length; a vector of zeros stays.
fn unit(mut values: Vec<f64>) -> Vec<f64> {
    let length = values.iter().map(|value| value * value).sum::<f64>().sqrt();
    if length > 0.0 {
        values.iter_mut().for_each(|value| *value /= length);
    }
    values
}

/// `values` less their mean over the places from `first` on, and 0 before it.
fn centered(mut values: Vec<f64>, first: usize) -> Vec<f64> {
    let mean = values[first..].iter().sum::<f64>() / (values.len() - first) as f64;
    values.iter_mut().enumerate().for_each(|(at, value)| *value = if at < first { 0.0 } else { *value - mean });
    values
}

/// The local maxima of `T` that `starts` climbs from random vectors end in, each vector in turn put to its best.
pub fn climbs(table: &Table, starts: usize, seed: u64) -> Vec<f64> {
    // Of a rule of a / b, a = 0 is the quotient 0 for every b, which a network learns first and apart from the rest.
    let first = usize::from(!table.rule.has_random_quotient());
    let pairs: Vec<(usize, usize, usize)> =
        (first..P).flat_map(|a| (1..P).map(move |b| (a, b, table.quotient[a * P + b]))).collect();
    let mut random = Random(seed ^ 0x636f_7570_6c65);
    (0..starts)
        .map(|_| {
            let mut draw = |from: usize| {
                let values = random.normals(P, 1.0).into_iter().map(f64::from).collect();
                unit(centered(values, from))
            };
            let (mut v, mut w, mut z) = (draw(1), draw(0), draw(0));
            let mut reached = 0.0;
            for _ in 0..2_000 {
                let mut second = vec![0.0; P];
                for (cell, &q) in table.answer.iter().enumerate() {
                    second[cell / P] += w[cell % P] * z[q];
                }
                let mut u = vec![0.0; P];
                pairs.iter().for_each(|&(a, b, x)| u[a] += v[b] * second[x]);
                let u = unit(centered(u, first));
                v = vec![0.0; P];
                pairs.iter().for_each(|&(a, b, x)| v[b] += u[a] * second[x]);
                v = unit(v);
                let mut quotients = vec![0.0; P];
                pairs.iter().for_each(|&(a, b, x)| quotients[x] += u[a] * v[b]);
                w = vec![0.0; P];
                table.answer.iter().enumerate().for_each(|(cell, &q)| w[cell % P] += quotients[cell / P] * z[q]);
                w = unit(w);
                z = vec![0.0; P];
                table.answer.iter().enumerate().for_each(|(cell, &q)| z[q] += quotients[cell / P] * w[cell % P]);
                z = centered(z, 0);
                let now = z.iter().map(|value| value * value).sum::<f64>().sqrt();
                z = unit(z);
                if now - reached < 1e-7 * now {
                    return now;
                }
                reached = now;
            }
            reached
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::rules::Rule;
    use super::*;

    /// The derived bound of the plain rule is reached and not passed, other names couple more, and by the logarithm
    /// the real character 48, `(−1)ⁿ` of `n = log x`, meets the wave 48, `cos (2π · 48 n / 97)`, with `97 · 2 / π`.
    #[test]
    fn the_plain_rule_couples_by_the_root_of_97() {
        let most = |rule: Rule| climbs(&Table::new(rule, 3), 12, 1).into_iter().fold(0.0, f64::max);
        let root = (P as f64).sqrt();
        let plain = most(Rule::Plain);
        assert!((plain - root).abs() < 1e-3, "{plain}");
        assert!(most(Rule::Renamed) > 1.3 * root);
        let logarithm = most(Rule::Logarithm);
        assert!((logarithm - 97.0 * std::f64::consts::FRAC_2_PI).abs() < 0.05, "{logarithm}");
    }
}
