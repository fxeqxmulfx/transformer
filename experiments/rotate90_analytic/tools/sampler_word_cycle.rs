//! Follow only potential rejection events in the native division sampler.
include!(env!("ROTATE90_SAMPLER_MODULE"));

mod sampler_batch_rank;

use random::Random;

const WORDS: u128 = 1 << 64;
const ADVANCE: u64 = 0x9e3779b97f4a7c15;
const MIX_FIRST: u64 = 0xbf58476d1ce4e5b9;
const MIX_SECOND: u64 = 0x94d049bb133111eb;
const TRAINING_ROWS: usize = 4656;
const UPDATES_PER_EPOCH: u128 = 10;
const ORIGINAL_EPOCHS: usize = 200;

/// One zero-based raw offset within a word wrap, with its possible rejection value.
type Event = (u128, u64);

fn inverse_odd(value: u64) -> u64 {
    let mut inverse = 1_u64;
    for _ in 0..6 {
        inverse = inverse.wrapping_mul(2_u64.wrapping_sub(value.wrapping_mul(inverse)));
    }
    assert_eq!(value.wrapping_mul(inverse), 1);
    inverse
}

fn undo_xor_shift(mut word: u64, mut shift: u32) -> u64 {
    while shift < u64::BITS {
        word ^= word >> shift;
        shift *= 2;
    }
    word
}

fn potential_rejections(start_word: u64, threshold: u64) -> Vec<Event> {
    let inverse_advance = inverse_odd(ADVANCE);
    let inverse_first = inverse_odd(MIX_FIRST);
    let inverse_second = inverse_odd(MIX_SECOND);
    let mut events = (0..threshold)
        .map(|output| {
            let second = undo_xor_shift(output, 31).wrapping_mul(inverse_second);
            let first = undo_xor_shift(second, 27).wrapping_mul(inverse_first);
            let word = undo_xor_shift(first, 30);
            let offset = word
                .wrapping_sub(start_word)
                .wrapping_mul(inverse_advance)
                .wrapping_sub(1);
            let mut source = Random(start_word.wrapping_add(offset.wrapping_mul(ADVANCE)));
            assert_eq!(source.next(), output);
            (u128::from(offset), output)
        })
        .collect::<Vec<_>>();
    events.sort_unstable();
    assert!(events.windows(2).all(|pair| pair[0].0 < pair[1].0));
    events
}

struct SamplerWords<'a> {
    words: u128,
    rows: u128,
    thresholds: &'a [u64],
    events: &'a [Event],
}

#[derive(Debug, PartialEq, Eq)]
struct Return {
    transient_wraps: usize,
    period_wraps: usize,
    cutoff_draws: u128,
    cutoff_epochs: u128,
    period_epochs: u128,
}

impl SamplerWords<'_> {
    fn draws_per_epoch(&self) -> u128 {
        self.rows - 1
    }

    fn residue(&self, accepted: u128) -> u128 {
        accepted % self.draws_per_epoch()
    }

    fn step(&self, accepted: &mut u128, output: u64) -> bool {
        let bound = self.rows - self.residue(*accepted);
        if output < self.thresholds[bound as usize] {
            return false;
        }
        *accepted += 1;
        true
    }

    fn finish_wrap(&self, mut accepted: u128) -> (u128, bool) {
        let mut raw = 0;
        let mut last_accepted = false;
        for &(offset, output) in self.events {
            accepted += offset - raw;
            last_accepted = self.step(&mut accepted, output);
            raw = offset + 1;
        }
        (
            accepted + self.words - raw,
            raw < self.words || last_accepted,
        )
    }

    fn finish_epoch(&self, mut raw: u128, mut accepted: u128, last_accepted: bool) -> (u128, u128) {
        if self.residue(accepted) == 0 && last_accepted {
            return (raw, accepted);
        }
        let goal = (accepted / self.draws_per_epoch() + 1) * self.draws_per_epoch();
        while accepted < goal {
            let wrap_start = raw / self.words * self.words;
            let event = self
                .events
                .partition_point(|&(offset, _)| wrap_start + offset < raw);
            let (next_raw, output) = match self.events.get(event) {
                Some(&(offset, output)) => (wrap_start + offset, output),
                None => (wrap_start + self.words + self.events[0].0, self.events[0].1),
            };
            let gap = next_raw - raw;
            if goal - accepted <= gap {
                return (raw + goal - accepted, goal);
            }
            accepted += gap;
            self.step(&mut accepted, output);
            raw = next_raw + 1;
        }
        (raw, accepted)
    }

    fn cutoff_in_last_transient_wrap(
        &self,
        wrap: usize,
        mut actual: u128,
        mut periodic: u128,
    ) -> (u128, u128) {
        assert_ne!(self.residue(actual), self.residue(periodic));
        let mut raw = 0;
        for &(offset, output) in self.events {
            let gap = offset - raw;
            actual += gap;
            periodic += gap;
            let actual_accepted = self.step(&mut actual, output);
            let periodic_accepted = self.step(&mut periodic, output);
            raw = offset + 1;
            if self.residue(actual) == self.residue(periodic) {
                return self.finish_epoch(
                    wrap as u128 * self.words + raw,
                    actual,
                    actual_accepted && periodic_accepted,
                );
            }
        }
        panic!("The transient and periodic counters must merge in this wrap");
    }

    fn find_return(&self) -> Return {
        let mut seen = vec![None; self.draws_per_epoch() as usize];
        let mut starts = Vec::new();
        let mut accepted = 0;
        let mut last_accepted = false;
        let transient = loop {
            let phase = self.residue(accepted) as usize;
            if let Some(previous) = seen[phase] {
                break previous;
            }
            seen[phase] = Some(starts.len());
            starts.push(accepted);
            (accepted, last_accepted) = self.finish_wrap(accepted);
        };
        let period_accepts = accepted - starts[transient];
        assert_eq!(self.residue(period_accepts), 0);
        let (cutoff_draws, cutoff_accepts) = if transient == 0 {
            self.finish_epoch(0, 0, last_accepted)
        } else {
            self.cutoff_in_last_transient_wrap(
                transient - 1,
                starts[transient - 1],
                *starts.last().unwrap(),
            )
        };
        assert_eq!(self.residue(cutoff_accepts), 0);
        Return {
            transient_wraps: transient,
            period_wraps: starts.len() - transient,
            cutoff_draws,
            cutoff_epochs: cutoff_accepts / self.draws_per_epoch(),
            period_epochs: period_accepts / self.draws_per_epoch(),
        }
    }
}

fn main() {
    let rank = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--rank" => true,
        _ => panic!("usage: sampler-word-cycle [--rank]"),
    };
    let thresholds: Vec<_> = (0..=TRAINING_ROWS)
        .map(|bound| {
            if bound < 2 {
                0
            } else {
                (WORDS % bound as u128) as u64
            }
        })
        .collect();
    let rejection_values = *thresholds.iter().max().unwrap();
    if rank {
        println!("seed,cutoff_word,epochs_sampled,updates_sampled,transformed_binary_rank");
    } else {
        println!(
            "seed,start_word,rejection_values,transient_wraps,period_wraps,cutoff_epochs,cutoff_updates,period_epochs,cutoff_word"
        );
    }
    for seed in [17_u32, 11] {
        let mut rng = Random(u64::from(seed) ^ 0x6261746368657303);
        let mut order: Vec<_> = (0..TRAINING_ROWS).collect();
        for _ in 0..ORIGINAL_EPOCHS {
            rng.shuffle(&mut order);
        }
        let events = potential_rejections(rng.0, rejection_values);
        let result = SamplerWords {
            words: WORDS,
            rows: TRAINING_ROWS as u128,
            thresholds: &thresholds,
            events: &events,
        }
        .find_return();
        let cutoff_word = rng
            .0
            .wrapping_add((result.cutoff_draws as u64).wrapping_mul(ADVANCE));
        if rank {
            let (epochs, updates, dimension) = sampler_batch_rank::prefix_rank(cutoff_word, 1_000);
            println!("{seed},{cutoff_word:#018x},{epochs},{updates},{dimension}");
        } else {
            println!(
                "{seed},{:#018x},{rejection_values},{},{},{},{},{},{cutoff_word:#018x}",
                rng.0,
                result.transient_wraps,
                result.period_wraps,
                result.cutoff_epochs,
                UPDATES_PER_EPOCH * result.cutoff_epochs,
                result.period_epochs
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_every_raw_draw_on_small_streams() {
        for words in 8_u128..=17 {
            for rows in 3_u128..=7 {
                for rotation in 0..words {
                    let values: Vec<_> = (0..words)
                        .map(|i| ((i + rotation) % words) as u64)
                        .collect();
                    let thresholds: Vec<_> = (0..=rows)
                        .map(|n| if n < 2 { 0 } else { (words % n) as u64 })
                        .collect();
                    let threshold = *thresholds.iter().max().unwrap();
                    let events: Vec<_> = values
                        .iter()
                        .enumerate()
                        .filter(|(_, x)| **x < threshold)
                        .map(|(i, &x)| (i as u128, x))
                        .collect();
                    let compressed = SamplerWords {
                        words,
                        rows,
                        thresholds: &thresholds,
                        events: &events,
                    };
                    let result = compressed.find_return();
                    let mut seen = vec![None; words as usize];
                    let mut raw = 0_u128;
                    let mut epoch = 0_u128;
                    loop {
                        let position = (raw % words) as usize;
                        if let Some((earlier_epoch, earlier_raw)) = seen[position] {
                            assert_eq!(
                                result.cutoff_epochs, earlier_epoch,
                                "{words} words, {rows} rows, rotation {rotation}"
                            );
                            assert_eq!(result.cutoff_draws, earlier_raw);
                            assert_eq!(result.period_epochs, epoch - earlier_epoch);
                            break;
                        }
                        seen[position] = Some((epoch, raw));
                        for bound in (2..=rows as usize).rev() {
                            loop {
                                let output = values[(raw % words) as usize];
                                raw += 1;
                                if output >= thresholds[bound] {
                                    break;
                                }
                            }
                        }
                        epoch += 1;
                    }
                }
            }
        }
    }
}
