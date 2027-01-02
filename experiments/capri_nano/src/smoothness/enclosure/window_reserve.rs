//! Certify every contiguous mean with at least the requested number
//! of states. Each saved weight has an independent optional radius.
//! A shorter window with a strictly negative margin proves sharpness.
use super::{Interval, Network, SCALE, endpoints, selected_seeds, start};
use crate::data::{P, Row, Task};
use crate::{Outcome, list};
use std::path::Path;

#[derive(Clone, Copy, Debug)]
struct Witness {
    row: Row,
    rival: usize,
    first: usize,
    end: usize,
    sum: Interval,
}

impl Witness {
    fn print(&self, seed: u32, start: usize, kind: &str, reserve: i128, radius: i128) {
        let [left, right, answer] = self.row;
        let count = self.end - self.first;
        let margin = self.sum.divide(count as i128) + Interval::point(reserve);
        println!(
            "{seed},{kind},{SCALE},{radius},{reserve},{},{},{count},{left},{right},{answer},{},{},{}",
            start + self.first,
            start + self.end - 1,
            self.rival,
            endpoints(self.sum),
            endpoints(margin)
        );
    }
}

#[derive(Default)]
struct Test {
    longer: Option<Witness>,
    shorter: Option<Witness>,
}

// Prefixes accumulate the lower and upper endpoints independently in
// exact integer units. Subtract the same side at both times to retain
// precisely the sum of that side over [first, end).
fn portion(prefixes: &[Interval], first: usize, end: usize) -> Interval {
    Interval::new(prefixes[end].lower() - prefixes[first].lower(), prefixes[end].upper() - prefixes[first].upper())
}

impl Test {
    fn observe(&mut self, row: Row, rival: usize, prefixes: &[Interval], length: usize) {
        let mut maximum = 0;
        for end in length - 1..prefixes.len() {
            let first = end - (length - 1);
            let sum = portion(prefixes, first, end);
            if self.shorter.is_none_or(|saved| sum.upper() < saved.sum.upper()) {
                self.shorter = Some(Witness { row, rival, first, end, sum });
            }
            if end >= length {
                let eligible = end - length;
                if prefixes[eligible].lower() > prefixes[maximum].lower() {
                    maximum = eligible;
                }
                let sum = portion(prefixes, maximum, end);
                if self.longer.is_none_or(|saved| sum.lower() < saved.sum.lower()) {
                    self.longer = Some(Witness { row, rival, first: maximum, end, sum });
                }
            }
        }
    }

    fn row(&mut self, row: Row, models: &[Network], length: usize, reserve: i128) {
        let answer = row[2] as usize;
        let mut prefixes = vec![vec![Interval::ZERO; models.len() + 1]; P];
        for (index, model) in models.iter().enumerate() {
            let logits = model.logits(row);
            let threshold = logits[answer] - Interval::point(reserve);
            for (rival, values) in prefixes.iter_mut().enumerate() {
                values[index + 1] = values[index] + (threshold - logits[rival]);
            }
        }
        for (rival, values) in prefixes.iter().enumerate() {
            if rival != answer {
                self.observe(row, rival, values, length);
            }
        }
    }
}

pub(in crate::smoothness) fn report(directory: &Path, arguments: &[String]) -> Outcome {
    let first = list::<usize>(arguments, "start", "0")[0];
    let last = list::<usize>(arguments, "through", "0")[0];
    let length = list::<usize>(arguments, "states", "2")[0];
    let reserve = list::<i128>(arguments, "reserve_units", "0")[0];
    let radius = list::<i128>(arguments, "radius_units", "0")[0];
    if first > last || last - first >= 4096 || last > 100_000 || !(2..=last - first + 1).contains(&length) {
        return Err("choose between 2 and 4096 saved states and a valid minimum length of at least two".into());
    }
    if !(0..=SCALE).contains(&reserve) || !(0..=SCALE).contains(&radius) {
        return Err("reserve and radius must be in [0,1] in units of two to the minus 96".into());
    }
    println!(
        "seed,kind,scale,radius,reserve,start,finish,states,left,right,answer,rival,sum_lower,sum_upper,margin_lower,margin_upper"
    );
    for seed in selected_seeds(arguments, directory)? {
        let folder = directory.join(format!("seed-{seed}"));
        let mut models = Vec::with_capacity(last - first + 1);
        for epoch in first..=last {
            models.push(Network::new(&start(&folder, seed, epoch, radius)?));
        }
        let mut result = Test::default();
        let (training, held) = Task::Addition.split(seed);
        let mut count = 0;
        for row in training.into_iter().chain(held) {
            result.row(row, &models, length, reserve);
            count += 1;
            if count % 128 == 0 {
                eprintln!("seed={seed} rows={count} remaining={}", P * P - count);
            }
        }
        if count != P * P {
            return Err("incomplete addition table".into());
        }
        let longer = result.longer.ok_or("missing window bound")?;
        let shorter = result.shorter.ok_or("missing shorter window")?;
        longer.print(seed, first, "minimum_sum", reserve, radius);
        shorter.print(seed, first, "shorter", reserve, radius);
        let short_total = shorter.sum + Interval::point(reserve).times((length - 1) as i128);
        eprintln!(
            "seed={seed} rows={count} certified={} shorter_fails={}",
            longer.sum.lower() > 0,
            short_total.upper() < 0
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_prefix_maxima_with_all_contiguous_windows() {
        for length in 2..=8 {
            for pattern in 0..256 {
                let mut prefixes = vec![Interval::ZERO];
                for index in 0..8 {
                    let increment =
                        if pattern & (1 << index) != 0 { Interval::new(-5, -3) } else { Interval::new(2, 3) };
                    prefixes.push(prefixes[index] + increment);
                }
                let mut test = Test::default();
                test.observe([1, 2, 3], 5, &prefixes, length);
                let mut longer = i128::MAX;
                let mut shorter = i128::MAX;
                for start in 0..8 {
                    let mut sum = Interval::ZERO;
                    for end in start + 1..=8 {
                        let increment =
                            if pattern & (1 << (end - 1)) != 0 { Interval::new(-5, -3) } else { Interval::new(2, 3) };
                        sum += increment;
                        if end - start >= length {
                            longer = longer.min(sum.lower());
                        } else if end - start + 1 == length {
                            shorter = shorter.min(sum.upper());
                        }
                    }
                }
                assert_eq!(test.longer.unwrap().sum.lower(), longer);
                assert_eq!(test.shorter.unwrap().sum.upper(), shorter);
            }
        }
    }
}
