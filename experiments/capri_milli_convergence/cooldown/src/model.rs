//! The model of `src/Transformer/TwoBases/Cooldown.lean` with the numbers of the recipe.

/// The updates of a recorded training, and those before its cooldown.
pub const UPDATES: usize = 441_047;
pub const COOLDOWN: usize = 396_942;
pub const PEAK: f64 = 0.01;

/// The rate of an update, counted from 1, after the warmup.
pub fn rate(update: usize) -> f64 {
    if update <= COOLDOWN {
        return PEAK;
    }
    let share = (update - COOLDOWN) as f64 / (UPDATES - COOLDOWN) as f64;
    PEAK * (1.0 + (std::f64::consts::PI * share).cos()) / 2.0
}

/// `meanSquare`: one update of the mean square of the distance from the minimum, for the kick 1.
pub fn next_square(square: f64, rate: f64, pull: f64) -> f64 {
    (1.0 - rate * pull).powi(2) * square + rate * rate
}

/// The mean square at rest under a constant rate.
pub fn rest(rate: f64, pull: f64) -> f64 {
    rate / (pull * (2.0 - rate * pull))
}

/// The mean squares after the updates `after`, in rising order, of a place at rest when the cooldown begins.
pub fn squares(pull: f64, after: &[usize]) -> Vec<f64> {
    let mut square = rest(PEAK, pull);
    let mut done = COOLDOWN;
    let advance = |&until: &usize| {
        while done < until {
            done += 1;
            square = next_square(square, rate(done), pull);
        }
        square
    };
    after.iter().map(advance).collect()
}

/// `tail`: the probability that a normal draw is at least `height`, by Simpson's rule on the density.
pub fn tail(height: f64) -> f64 {
    if height < 0.0 {
        return 1.0 - tail(-height);
    }
    const PIECES: usize = 400;
    let width = 12.0 / PIECES as f64;
    let density = |place: f64| (-place * place / 2.0).exp();
    let weight = |piece: usize| if piece == 0 || piece == PIECES { 1.0 } else { 2.0 + 2.0 * (piece % 2) as f64 };
    let sum: f64 = (0..=PIECES).map(|piece| weight(piece) * density(height + piece as f64 * width)).sum();
    sum * width / 3.0 / std::f64::consts::TAU.sqrt()
}

/// The height that a normal draw passes with the probability `chance`, for `chance` up to one half.
pub fn height(chance: f64) -> f64 {
    let (mut low, mut high) = (0.0, 40.0);
    for _ in 0..80 {
        let middle = (low + high) / 2.0;
        if tail(middle) > chance { low = middle } else { high = middle }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tail_and_the_rates() {
        assert!((tail(0.0) - 0.5).abs() < 1e-8);
        assert!((tail(1.0) - 0.158_655_253_931).abs() < 1e-8);
        assert!((height(tail(3.5)) - 3.5).abs() < 1e-9);
        assert_eq!(rate(COOLDOWN), PEAK);
        assert!(rate(UPDATES).abs() < 1e-18);
        let square = rest(PEAK, 2.0);
        assert!((next_square(square, PEAK, 2.0) - square).abs() < 1e-15);
    }
}
