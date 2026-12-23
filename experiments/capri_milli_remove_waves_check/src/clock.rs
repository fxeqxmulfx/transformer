//! What a clock alone would do after a change at `c`: scores that depend on the answer's distance only, plus an even
//! noise of the size of all that the network's scores hold besides. No changed network is run for these numbers.

use crate::bases::{Basis, Change, FREQUENCIES, Random};
use crate::experiment::Clock;
use crate::task::MODULUS;

/// The amplitude of every wave of the clock's face, 1 to 48: of its cosine, which peaks at the answer.
pub fn amplitudes(clock: &Clock) -> Vec<f64> {
    (1..=FREQUENCIES)
        .map(|frequency| {
            let score = |(distance, score): (usize, &f64)| score * Basis::Waves.phase(frequency, distance).cos();
            2.0 / MODULUS as f64 * clock.face.iter().enumerate().map(score).sum::<f64>()
        })
        .collect()
}

/// The mean square of the clock and of the rest of the scores.
pub fn squares(clock: &Clock) -> (f64, f64) {
    let own = clock.face.iter().map(|score| score * score).sum::<f64>() / MODULUS as f64;
    (own, clock.square - own)
}

/// The share of answers that a clock changed at `c` gets right, and the share that lands on `q + shift`, with a
/// normal `noise` on every score, over `draws` draws for each `x`; and the mean lead without noise.
pub fn predicted(clock: &Clock, change: &Change, noise: f64, shift: usize, draws: usize) -> (f64, f64, f64) {
    let mut random = Random(97);
    let (mut right, mut landed, mut lead) = (0, 0, 0.0);
    for quotient in 0..MODULUS {
        // The scores of the classes at c = 0, where the answer is x.
        let scores: Vec<f64> = (0..MODULUS)
            .map(|class| {
                let face = |from: usize| clock.face[(class + MODULUS - from) % MODULUS];
                let weights = &change.0[quotient * MODULUS..][..MODULUS];
                face(quotient) + weights.iter().enumerate().map(|(from, weight)| weight * face(from)).sum::<f64>()
            })
            .collect();
        let others = (0..MODULUS).filter(|&class| class != quotient).map(|class| scores[class]);
        lead += scores[quotient] - others.fold(f64::NEG_INFINITY, f64::max);
        for _ in 0..draws {
            let noisy: Vec<f64> = scores.iter().map(|score| score + noise * random.normal()).collect();
            let answer = (0..MODULUS).fold(0, |best, class| if noisy[class] > noisy[best] { class } else { best });
            right += usize::from(answer == quotient);
            landed += usize::from(answer == (quotient + shift) % MODULUS);
        }
    }
    let count = (draws * MODULUS) as f64;
    (right as f64 / count, landed as f64 / count, lead / MODULUS as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::Task;

    /// A clock of three waves loses its lead only with its last wave, and lands where the waves are turned to.
    #[test]
    fn a_clean_clock_leads_until_its_last_wave_goes() {
        let task = Task::new(0, 0);
        let face = (0..MODULUS)
            .map(|distance| {
                [(3, 5.0), (8, 4.0), (30, 1.0)]
                    .iter()
                    .map(|&(k, size)| size * Basis::Waves.phase(k, distance).cos())
                    .sum()
            })
            .collect();
        let clock = Clock { face, square: 21.0 };
        let sizes = amplitudes(&clock);
        assert!((sizes[2] - 5.0).abs() < 1e-9 && (sizes[29] - 1.0).abs() < 1e-9 && sizes[4].abs() < 1e-9);
        assert!((squares(&clock).0 - 21.0).abs() < 1e-9 && squares(&clock).1.abs() < 1e-9);
        let remove = |waves: &[usize]| {
            let span = Basis::Waves.span(&task, waves);
            predicted(&clock, &Change::remove(&span, &vec![1.0; span.len()]), 0.0, 1, 1)
        };
        assert_eq!(remove(&[3, 8]).0, 1.0);
        assert!(remove(&[3, 8]).2 > 0.0);
        assert!(remove(&[3, 8, 30]).2.abs() < 1e-9);
        let turned = predicted(&clock, &Change::shift(&task, Basis::Waves, &[3, 8, 30], 11), 0.0, 11, 1);
        assert_eq!((turned.0, turned.1), (0.0, 1.0));
    }
}
