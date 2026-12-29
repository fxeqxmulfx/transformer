//! Answer-first generator shared with the N-Hop experiments in Capri-Milli v3 and v4.
use capri_milli_mixed::data::mix64;

pub const WINDOWS: usize = 64;
pub const QUESTIONS: usize = 10;
pub const POSITIONS: usize = 144;
pub const ROWS: usize = WINDOWS * POSITIONS;
pub const TEST: u64 = 0x74657374;
pub const VALIDATION: u64 = 0x76616c6964;
const LETTERS: usize = 5;
const NAMES: usize = 60;
const TABLE: usize = LETTERS + NAMES;
const QUESTION: usize = TABLE + 1;
pub const PADDING: usize = QUESTION + 1;
pub const VOCABULARY: usize = PADDING + 1;
pub const SAMPLES: usize = WINDOWS * QUESTIONS;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Curriculum {
    Original,
    Focused,
}

pub fn passes(seed: u64, update: usize) -> usize {
    1 + (mix64(seed ^ mix64(0x706173736573 + update as u64)) % 5) as usize
}

struct Generator(u64);
impl Generator {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(1);
        (mix64(self.0) % bound as u64) as usize
    }

    fn order(&mut self) -> [usize; LETTERS] {
        let mut order = [0; LETTERS];
        for index in 0..LETTERS {
            let other = self.below(index + 1);
            order[index] = order[other];
            order[other] = index;
        }
        order
    }
}

/// Store integer indices as exactly representable floats for one contiguous device transfer.
/// Only selected positions contribute to the loss. Scoring consumes the first WINDOWS entries.
pub fn batch(seed: u64, first: usize, bound: usize, training: bool) -> Vec<f32> {
    generate(seed, first, bound, training.then_some(Curriculum::Original))
}

pub fn generate(seed: u64, first: usize, bound: usize, curriculum: Option<Curriculum>) -> Vec<f32> {
    let training = curriculum.is_some();
    let mut data = vec![PADDING as f32; ROWS + 2 * SAMPLES];
    let (tokens, samples) = data.split_at_mut(ROWS);
    samples.fill(0.0);
    let (positions, targets) = samples.split_at_mut(SAMPLES);
    for window in 0..WINDOWS {
        let counter = first + window;
        let mut random = Generator(mix64(seed ^ mix64(counter as u64)));
        // Only selected training windows change. Independent window seeds keep
        // the other three quarters identical at a given update and bound.
        let focused = curriculum == Some(Curriculum::Focused) && counter.is_multiple_of(4);
        let hops = if training {
            let sampled = random.below(bound + 1);
            if focused { bound } else { sampled }
        } else if bound > 10 {
            1 + counter % 10
        } else {
            bound
        };
        let mut names: [usize; NAMES] = std::array::from_fn(|index| index + LETTERS);
        for index in 0..(hops + 1) * LETTERS {
            names.swap(index, index + random.below(NAMES - index));
        }
        let mut letters = [0; LETTERS];
        for (letter, index) in random.order().into_iter().enumerate() {
            letters[index] = letter;
        }
        let mut cursor = window * POSITIONS;
        for index in random.order() {
            tokens[cursor] = names[hops * LETTERS + index] as f32;
            tokens[cursor + 1] = letters[index] as f32;
            cursor += 2;
        }
        for table in (0..hops).rev() {
            tokens[cursor] = TABLE as f32;
            cursor += 1;
            for index in random.order() {
                tokens[cursor] = names[table * LETTERS + index] as f32;
                tokens[cursor + 1] = names[(table + 1) * LETTERS + index] as f32;
                cursor += 2;
            }
        }
        for question in 0..if training { QUESTIONS } else { 1 } {
            let index = random.below(LETTERS);
            let sampled = if training { random.below(hops + 1) } else { 0 };
            let pool = if focused { 0 } else { sampled };
            tokens[cursor] = QUESTION as f32;
            tokens[cursor + 1] = names[pool * LETTERS + index] as f32;
            positions[question * WINDOWS + window] = (cursor + 1) as f32;
            targets[question * WINDOWS + window] = letters[index] as f32;
            cursor += 2;
        }
        assert!(cursor <= (window + 1) * POSITIONS);
    }
    data
}

#[test]
fn following_the_printed_tables_recovers_each_target() {
    for curriculum in [None, Some(Curriculum::Original), Some(Curriculum::Focused)] {
        let training = curriculum.is_some();
        for bound in 0..=10 {
            let data = generate(100, 128, bound, curriculum);
            for sample in 0..if training { SAMPLES } else { WINDOWS } {
                let start = sample % WINDOWS * POSITIONS;
                let mut index = start + 10;
                let mut links = [None; VOCABULARY];
                while data[index] as usize == TABLE {
                    for row in 0..LETTERS {
                        let key = data[index + 1 + 2 * row] as usize;
                        assert!(links[key].replace(data[index + 2 + 2 * row] as usize).is_none());
                    }
                    index += 11;
                }
                let position = data[ROWS + sample] as usize;
                assert_eq!(data[position - 1] as usize, QUESTION);
                let mut key = data[position] as usize;
                let mut distance = 0;
                while let Some(value) = links[key] {
                    key = value;
                    distance += 1;
                    assert!(distance <= bound);
                }
                if !training || (curriculum == Some(Curriculum::Focused) && sample.is_multiple_of(4)) {
                    assert_eq!(distance, bound);
                }
                let option = (0..LETTERS).find(|row| data[start + row * 2] as usize == key).unwrap();
                assert_eq!(data[start + option * 2 + 1], data[ROWS + SAMPLES + sample]);
            }
        }
    }
}

#[test]
fn identical_unforced_windows_and_labels() {
    for bound in 0..=10 {
        let original = batch(100, 128, bound, true);
        let focused = generate(100, 128, bound, Some(Curriculum::Focused));
        for window in 0..WINDOWS {
            if bound > 0 && window.is_multiple_of(4) {
                continue;
            }
            let start = window * POSITIONS;
            assert_eq!(original[start..start + POSITIONS], focused[start..start + POSITIONS]);
            for index in (ROWS + window..original.len()).step_by(WINDOWS) {
                assert_eq!(original[index], focused[index]);
            }
        }
    }
}
