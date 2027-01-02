//! Probe one real GD step by applying the endpoint inequalities to
//! shorter chords. Bisection follows a strong lower bound. It need
//! not find the maximum to certify the reported lower bounds.
use super::super::network::Evaluation;
use super::super::{Interval, Network, SCALE, Task, endpoints, selected_seeds, squared_norm, start};
use super::{Bounds, from_moments};
use crate::comparison::checkpoint_epoch;
use crate::data::Row;
use crate::{Outcome, list};
use std::path::Path;
use std::rc::Rc;

struct Step<'a> {
    start: &'a [Interval],
    gradient: &'a [Interval],
    rows: &'a [Row],
}

impl Step<'_> {
    fn evaluate(&self, numerator: i128, denominator: i128) -> Rc<Evaluation> {
        let weights: Vec<_> = self
            .start
            .iter()
            .zip(self.gradient)
            .map(|(&weight, &change)| weight - change.divide(denominator).times(numerator))
            .collect();
        Rc::new(Network::new(&weights).training(self.rows))
    }
}

struct Chord {
    index: i128,
    denominator: i128,
    first: Rc<Evaluation>,
    last: Rc<Evaluation>,
}

impl Chord {
    fn bisect(&self, step: &Step<'_>) -> [Self; 2] {
        let index = self.index * 2;
        let denominator = self.denominator * 2;
        let middle = step.evaluate(index + 1, denominator);
        [
            Self { index, denominator, first: self.first.clone(), last: middle.clone() },
            Self { index: index + 1, denominator, first: middle, last: self.last.clone() },
        ]
    }

    fn bounds(&self, step: &Step<'_>) -> Outcome<Bounds> {
        let direction: Vec<_> = step.gradient.iter().map(|value| value.divide(self.denominator)).collect();
        let square = squared_norm(&direction);
        let mut change = Interval::ZERO;
        let mut projection = Interval::ZERO;
        let mut initial = Interval::ZERO;
        for ((&before, &after), &component) in self.first.gradient.iter().zip(&self.last.gradient).zip(&direction) {
            let difference = before - after;
            change += difference.square();
            projection += component * difference;
            initial += component * before;
        }
        let weighted = (self.last.loss - self.first.loss + initial).times(2);
        from_moments(square, change, projection, weighted)
    }
}

fn strongest(
    step: &Step<'_>,
    chords: impl IntoIterator<Item = Chord>,
    mut inspect: impl FnMut(&Chord, &Bounds),
) -> Outcome<Chord> {
    let mut best = None;
    let mut largest = -1;
    for chord in chords {
        let result = chord.bounds(step)?;
        inspect(&chord, &result);
        // The ambient bound can use points outside the line. Never use
        // it to estimate the restricted constant.
        let lower = result.projected.lower().max(result.integrated.lower());
        if lower > largest {
            largest = lower;
            best = Some(chord);
        }
    }
    best.ok_or_else(|| "no chords for this step".into())
}

fn inspect_step(
    step: &Step<'_>,
    first: Rc<Evaluation>,
    last: Rc<Evaluation>,
    subdivisions: i128,
    refinements: usize,
    mut inspect: impl FnMut(usize, &Chord, &Bounds),
) -> Outcome {
    let mut previous = first;
    let chords = (0..subdivisions).map(|index| {
        let right = if index + 1 == subdivisions { last.clone() } else { step.evaluate(index + 1, subdivisions) };
        let left = std::mem::replace(&mut previous, right.clone());
        Chord { index, denominator: subdivisions, first: left, last: right }
    });
    let mut best = strongest(step, chords, |chord, result| inspect(0, chord, result))?;
    for level in 1..=refinements {
        best = strongest(step, best.bisect(step), |chord, result| inspect(level, chord, result))?;
    }
    Ok(())
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let epochs = list::<String>(arguments, "epochs", "0");
    let steps = list::<usize>(arguments, "steps", "1")[0];
    let subdivisions = list::<i128>(arguments, "subdivisions", "8")[0];
    let refinements = list::<usize>(arguments, "refinements", "0")[0];
    if epochs.is_empty() || steps == 0 || subdivisions <= 0 || refinements > 96 || subdivisions > SCALE >> refinements {
        return Err("choose positive steps and subdivisions with final spacing at least 2^-96".into());
    }
    println!(concat!(
        "seed,start_epoch,step,level,index,subdivisions,scale,",
        "secant_lower,secant_upper,projected_lower,projected_upper,",
        "integrated_lower,integrated_upper,ambient_lower,ambient_upper"
    ));
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        let rows = Task::Addition.split(seed).0;
        for selected in &epochs {
            let epoch = checkpoint_epoch(&folder, seed, selected)?;
            let mut weights = start(&folder, seed, epoch, 0)?;
            let mut current = Rc::new(Network::new(&weights).training(&rows));
            for number in 0..steps {
                let step = Step { start: &weights, gradient: &current.gradient, rows: &rows };
                let last = step.evaluate(1, 1);
                inspect_step(
                    &step,
                    current.clone(),
                    last.clone(),
                    subdivisions,
                    refinements,
                    |level, chord, result| {
                        println!(
                            "{seed},{epoch},{number},{level},{},{},{SCALE},{},{},{},{}",
                            chord.index,
                            chord.denominator,
                            endpoints(result.secant),
                            endpoints(result.projected),
                            endpoints(result.integrated),
                            endpoints(result.ambient)
                        );
                    },
                )?;
                for (weight, &change) in weights.iter_mut().zip(&current.gradient) {
                    *weight = *weight - change;
                }
                current = last;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::{PARAMETERS, initial};
    use super::*;

    #[test]
    fn the_full_chord_agrees_with_the_unit_step_and_refinement_reuses_endpoints() {
        let rows = [[0, 0, 0], [18, 79, 0], [42, 90, 35]];
        let weights = initial::weights(41);
        let first = Rc::new(Network::new(&weights).training(&rows));
        let step = Step { start: &weights, gradient: &first.gradient, rows: &rows };
        let last = step.evaluate(1, 1);
        let expected = super::super::bounds(&first.gradient, &last.gradient, last.loss - first.loss).unwrap();
        let mut intervals = Vec::new();
        inspect_step(&step, first.clone(), last.clone(), 1, 2, |level, chord, result| {
            if level == 0 {
                assert!(Rc::ptr_eq(&chord.first, &first) && Rc::ptr_eq(&chord.last, &last));
                assert_eq!(result.projected, expected.projected);
                assert_eq!(result.integrated, expected.integrated);
                assert_eq!(result.ambient, expected.ambient);
            }
            intervals.push((level, chord.index, chord.denominator));
        })
        .unwrap();
        assert_eq!(&intervals[..3], &[(0, 0, 1), (1, 0, 2), (1, 1, 2)]);
        assert_eq!(intervals.len(), 5);
        assert_eq!(intervals[3].1 % 2, 0);
        assert_eq!(intervals[4], (2, intervals[3].1 + 1, 4));
    }

    #[test]
    fn quadratic_chords_use_the_full_displacement_scaled_by_the_interval_length() {
        // F(x) = x², x(t) = 1 - 2t. On [1/4,1/2], the endpoint
        // gradients are one and zero while the displacement is 1/2.
        let mut direction = vec![Interval::ZERO; PARAMETERS];
        direction[0] = Interval::ONE.times(2);
        let step = Step { start: &direction, gradient: &direction, rows: &[] };
        let sample = |slope: Interval| {
            let mut gradient = vec![Interval::ZERO; PARAMETERS];
            gradient[0] = slope;
            Rc::new(Evaluation { loss: slope.square().divide(4), gradient, predictions: Default::default() })
        };
        let chord = Chord { index: 1, denominator: 4, first: sample(Interval::ONE), last: sample(Interval::ZERO) };
        let result = chord.bounds(&step).unwrap();
        for bound in [result.secant, result.projected, result.integrated, result.ambient] {
            assert!(bound.lower() <= 2 * SCALE && 2 * SCALE <= bound.upper());
            assert!(bound.upper() - bound.lower() < 1000);
        }
    }
}
