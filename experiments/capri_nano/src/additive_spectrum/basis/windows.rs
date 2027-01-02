//! Follow the old leaders through a finite displacement. The new
//! leaders only enter the final nonnegative change of selection.
use super::{Coordinates, Directions, Fourier, PAIRS, scores};
use crate::{Outcome, list};
use std::collections::VecDeque;
use std::path::Path;

struct Spectrum {
    pairs: Vec<Coordinates>,
    order: [usize; PAIRS],
    total: f64,
}

impl Spectrum {
    fn new(pairs: Vec<Coordinates>) -> Outcome<Self> {
        let powers: Vec<_> = pairs.iter().map(Coordinates::energy).collect();
        let total = powers.iter().sum::<f64>();
        if !(powers.len() == PAIRS && total.is_finite() && total > 0.0) {
            return Err("expected positive finite power across the 48 pairs".into());
        }
        let mut order = std::array::from_fn(|index| index);
        order.sort_by(|&first, &second| powers[second].total_cmp(&powers[first]));
        Ok(Self { pairs, order, total })
    }

    fn power(&self, selection: &[usize]) -> f64 {
        selection.iter().map(|&index| self.pairs[index].energy()).sum()
    }

    fn change(&self, after: &Self, count: usize) -> Outcome<Change> {
        let selection = &self.order[..count];
        let leaders = &after.order[..count];
        let initial = self.power(selection);
        let terminal = after.power(leaders);
        let mut work = 0.0;
        let mut motion = 0.0;
        for &index in selection {
            let before = &self.pairs[index];
            let end = &after.pairs[index];
            let difference = Coordinates {
                real: std::array::from_fn(|channel| end.real[channel] - before.real[channel]),
                imaginary: std::array::from_fn(|channel| end.imaginary[channel] - before.imaginary[channel]),
            };
            work += 2.0 * before.product(&difference);
            motion += difference.energy();
        }
        let exchanges = leaders.iter().filter(|index| !selection.contains(index)).count();
        let selection_gain = if exchanges == 0 { 0.0 } else { terminal - after.power(selection) };
        let residual = terminal - initial - work - motion - selection_gain;
        if !(selection_gain >= -1e-13 && residual.abs() < 1e-12) {
            return Err("the finite power identity failed".into());
        }
        Ok(Change {
            initial,
            terminal,
            work,
            motion,
            exchanges,
            selection_gain,
            fraction_change: terminal / after.total - initial / self.total,
        })
    }
}

struct Change {
    initial: f64,
    terminal: f64,
    work: f64,
    motion: f64,
    exchanges: usize,
    selection_gain: f64,
    fraction_change: f64,
}

pub(in crate::additive_spectrum) fn report(directory: &Path, seeds: &[u32], arguments: &[String]) -> Outcome {
    let start = list::<String>(arguments, "start", "0");
    let through = list::<String>(arguments, "through", "first");
    let lengths = list::<usize>(arguments, "windows", "1,4,16,64,128,256,512,1024");
    let counts = list::<usize>(arguments, "pairs", "4");
    let maximum = *lengths.iter().max().ok_or("missing window lengths")?;
    if lengths.contains(&0)
        || maximum > 4096
        || counts.is_empty()
        || counts.iter().any(|count| !(1..=PAIRS).contains(count))
    {
        return Err("choose positive window lengths up to 4096 and between 1 and 48 pairs".into());
    }
    let fourier = Fourier::new();
    println!(
        "seed,start,finish,length,pairs,initial_power,final_power,work,motion_power,exchanges,selection_gain,fraction_change"
    );
    for &seed in seeds {
        let folder = directory.join(format!("seed-{seed}"));
        let beginning = scores::epoch(&folder, seed, &start[0])?;
        let end = scores::epoch(&folder, seed, &through[0])?;
        if end <= beginning || lengths.iter().all(|length| *length > end - beginning) {
            return Err("no complete power window in the requested range".into());
        }
        let mut history: VecDeque<Spectrum> = VecDeque::new();
        for epoch in beginning..=end {
            let weights = scores::load_run(&folder, seed, epoch)?.w;
            let current = Spectrum::new(fourier.transform(&Directions::new(&weights).values))?;
            for &length in &lengths {
                if length > history.len() {
                    continue;
                }
                let previous = &history[history.len() - length];
                for &count in &counts {
                    let change = previous.change(&current, count)?;
                    println!(
                        "{seed},{},{epoch},{length},{count},{},{},{},{},{},{},{}",
                        epoch - length,
                        change.initial,
                        change.terminal,
                        change.work,
                        change.motion,
                        change.exchanges,
                        change.selection_gain,
                        change.fraction_change
                    );
                }
            }
            history.push_back(current);
            if history.len() > maximum {
                history.pop_front();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::additive_spectrum::WIDTH;

    fn spectrum(first: f64, second: f64) -> Outcome<Spectrum> {
        let mut pairs = vec![Coordinates { real: [0.0; WIDTH], imaginary: [0.0; WIDTH] }; PAIRS];
        pairs[0].real[0] = first;
        pairs[1].imaginary[3] = second;
        Spectrum::new(pairs)
    }

    #[test]
    fn a_change_of_leader_can_outweigh_negative_work() -> Outcome {
        let first = spectrum(2.0, 1.0)?;
        let second = spectrum(1.0, 3.0)?;
        let change = first.change(&second, 1)?;
        assert_eq!((change.initial, change.terminal, change.exchanges), (8.0, 18.0, 1));
        assert_eq!((change.work, change.motion, change.selection_gain), (-8.0, 2.0, 16.0));
        let combined = first.change(&second, 2)?;
        assert_eq!((combined.work, combined.motion, combined.selection_gain), (0.0, 10.0, 0.0));
        Ok(())
    }

    #[test]
    fn opposite_phases_cancel_the_linear_work_with_motion_power() -> Outcome {
        let before = spectrum(0.0, 1.0)?;
        let change = before.change(&spectrum(0.0, -1.0)?, 1)?;
        assert_eq!((change.work, change.motion), (-8.0, 8.0));
        assert_eq!(change.initial, change.terminal);
        assert_eq!(change.fraction_change, 0.0);
        assert!(spectrum(0.0, 0.0).is_err());
        Ok(())
    }
}
