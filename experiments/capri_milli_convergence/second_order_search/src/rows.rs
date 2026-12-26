//! The inequality of a row that the theorems on real factors rest on, `RealFactors.RealRowsFit`, on a grid.

/// The numbers that a limit of AdamW allows for one row are tried on a grid: the energy `middle` of the row, its largest
/// entry `peak`, the cost `high` and the reading. Returns the largest quotient of the left side by the right one.
pub fn worst_quotient(pairs: f64, vectors: f64, ratio: f64, gain: f64) -> f64 {
    let largest = pairs / (4.0 * ratio);
    let mut worst: f64 = 0.0;
    for middle_step in 0..=400 {
        let share = middle_step as f64 / 400.0;
        let middle = 1e-3f64.powf(1.0 - share) * largest.powf(share);
        let room = (pairs * pairs - 4.0 * pairs * ratio * middle).max(0.0).sqrt();
        let (least_reading, most_reading) = ((pairs - room) / 2.0, (pairs + room) / 2.0);
        for peak_step in 1..=60 {
            let peak = middle * (peak_step as f64 / 60.0).powi(2);
            let (least_high, most_high) = (middle + peak * peak, middle * middle + 2.0 * middle);
            if least_high > most_high {
                continue;
            }
            for high_step in 0..=12 {
                let high = least_high + (most_high - least_high) * high_step as f64 / 12.0;
                let cubic = 4.0 / 27.0 * middle.powi(3) / high;
                let escape = middle.min(middle * middle * peak / 4.0 / high).min(cubic);
                let cost = high + 2.02 * vectors + 2.0 * (2.0 * vectors * high).sqrt();
                for reading_step in 0..=60 {
                    let reading = least_reading * (most_reading / least_reading).powf(reading_step as f64 / 60.0);
                    let errors = reading - ratio * middle;
                    let square = reading * reading;
                    let plain = (pairs * ratio * escape + gain * square) * cost / (vectors * vectors * square);
                    let turned = errors + 2.0 * ratio * ((2.0 + peak).powi(2) - 0.99) * middle;
                    let corrected =
                        2.0 * (ratio * escape * turned + gain * square) * cost / (vectors * vectors * square);
                    worst = worst.max(plain.min(corrected));
                }
            }
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::worst_quotient;

    #[test]
    fn the_ratio_of_the_theorem_fits_and_the_recorded_one_does_not() {
        assert!(worst_quotient(9312.0, 31.0, 85.0, 0.01) < 1.0);
        assert!(worst_quotient(9312.0, 31.0, 0.9, 0.01) > 1.0);
    }
}
