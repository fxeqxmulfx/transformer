//! A hidden score behind the winners (`waves/swap.md`): wave `k` wins when `p_k + f_k + noise` passes a cut, `p`
//! from its power in the first table, `f` from how the directions of the waves meet the matrices. All parts are
//! taken as Gaussian and of total variance 1, so the overlap of two networks tells which share of the variance
//! they have in common, and shares of independent parts add up where overlaps do not.

/// The density of the normal law.
fn density(place: f64) -> f64 {
    (-place * place / 2.0).exp() / std::f64::consts::TAU.sqrt()
}

/// Simpson's rule on 200 intervals.
fn integral(low: f64, high: f64, value: impl Fn(f64) -> f64) -> f64 {
    let step = (high - low) / 200.0;
    let weight = |place: usize| if place == 0 || place == 200 { 1.0 } else { [2.0, 4.0][place % 2] };
    (0..=200).map(|place| weight(place) * value(low + place as f64 * step)).sum::<f64>() * step / 3.0
}

/// The chance of a normal variable to lie above `cut`.
pub fn above(cut: f64) -> f64 {
    let half = integral(0.0, cut.abs().min(9.0), density);
    if cut > 0.0 { (0.5 - half).max(0.0) } else { 0.5 + half }
}

/// The cut that a share `winning` of the waves passes.
pub fn cut(winning: f64) -> f64 {
    let (mut low, mut high) = (-6.0, 6.0);
    for _ in 0..50 {
        let middle = (low + high) / 2.0;
        if above(middle) > winning { low = middle } else { high = middle }
    }
    (low + high) / 2.0
}

/// The overlap, the correlation of the winners, of two networks whose scores have the correlation `shared`.
pub fn overlap(shared: f64, winning: f64) -> f64 {
    if shared >= 1.0 {
        return 1.0;
    }
    let (cut, spread) = (cut(winning), (1.0 - shared * shared).sqrt());
    let both = integral(cut, 9.0, |score| density(score) * above((cut - shared * score) / spread));
    (both - winning * winning) / (winning * (1.0 - winning))
}

/// The overlap at shares from -0.5 to 1, to read shares off overlaps.
pub struct Scale(Vec<(f64, f64)>);

impl Scale {
    pub fn new(winning: f64) -> Self {
        // Closer together near 1, where the overlap rises steeply.
        let shared = |place: usize| 1.0 - 1.5 * (1.0 - f64::from(place as u32) / 300.0).powi(2);
        Self((0..=300).map(|place| (shared(place), overlap(shared(place), winning))).collect())
    }

    /// The share of the score's variance that networks of this overlap have in common.
    pub fn shared(&self, overlap: f64) -> f64 {
        let place = self.0.partition_point(|&(_, value)| value < overlap).clamp(1, self.0.len() - 1);
        let ((low, below), (high, over)) = (self.0[place - 1], self.0[place]);
        low + (high - low) * ((overlap - below) / (over - below)).clamp(0.0, 1.0)
    }
}

/// `[a, b]` of the likeliest law `P(win) = 1 - above(a + b x)`, by Fisher's scoring.
pub fn line(points: &[(f64, bool)]) -> [f64; 2] {
    let [mut constant, mut slope] = [-1.0, 0.5];
    for _ in 0..25 {
        let (mut pull, mut weight) = ([0.0; 2], [0.0; 3]);
        for &(place, wins) in points {
            let score = constant + slope * place;
            let chance = (1.0 - above(score)).clamp(1e-9, 1.0 - 1e-9);
            let scale = density(score) / (chance * (1.0 - chance));
            let residual = (f64::from(u8::from(wins)) - chance) * scale;
            let information = density(score) * scale;
            pull = [pull[0] + residual, pull[1] + residual * place];
            weight =
                [weight[0] + information, weight[1] + information * place, weight[2] + information * place * place];
        }
        let determinant = weight[0] * weight[2] - weight[1] * weight[1];
        constant += (weight[2] * pull[0] - weight[1] * pull[1]) / determinant;
        slope += (weight[0] * pull[1] - weight[1] * pull[0]) / determinant;
    }
    [constant, slope]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    #[test]
    fn the_normal_law_is_right() {
        assert!((above(1.0) - 0.158_655_254).abs() < 1e-7);
        assert!((above(-2.0) - 0.977_249_868).abs() < 1e-7);
        assert!((cut(0.025) - 1.959_963_985).abs() < 1e-6);
    }

    /// At the cut 0 the overlap is known in closed form, `2 asin(shared) / pi`; independent scores share nothing.
    #[test]
    fn overlaps_of_halves_are_an_arc_sine() {
        for shared in [0.2_f64, 0.5, 0.9] {
            let known = 2.0 * shared.asin() / std::f64::consts::PI;
            assert!((overlap(shared, 0.5) - known).abs() < 1e-5, "{shared}");
        }
        assert!(overlap(0.0, 0.12).abs() < 1e-7);
    }

    #[test]
    fn shares_are_read_off_overlaps() {
        let scale = Scale::new(0.12);
        for shared in [0.0, 0.3, 0.5, 0.97] {
            assert!((scale.shared(overlap(shared, 0.12)) - shared).abs() < 1e-3, "{shared}");
        }
    }

    /// The line is found again from winners drawn by it, and its slope gives the share of the known part.
    #[test]
    fn the_line_is_found() {
        let mut random = Random(7);
        let known: Vec<f64> = random.normals(20_000, 1.0).into_iter().map(f64::from).collect();
        let noise = random.normals(20_000, 1.0);
        let points: Vec<(f64, bool)> = known
            .iter()
            .zip(noise)
            .map(|(&place, noise)| (place, -1.5 + 0.8 * place + f64::from(noise) > 0.0))
            .collect();
        let [constant, slope] = line(&points);
        assert!((constant + 1.5).abs() < 0.06 && (slope - 0.8).abs() < 0.05, "{constant} {slope}");
    }
}
