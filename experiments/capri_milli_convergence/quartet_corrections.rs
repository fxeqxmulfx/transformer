//! Quotient-dependent corrections measured on the unmodified network.
use crate::data::{Random, inverses};
use crate::reference::{Earlier, LAYERS, Memory, Model, UNITS};
use crate::split::MODULUS;

const ORDER: usize = MODULUS - 1;
const BLOCKS: usize = LAYERS - 1;
type Means = Vec<[[f64; UNITS]; BLOCKS]>;

pub struct Condition {
    pub component: &'static str,
    pub permutation: usize,
    corrections: Vec<[[f32; UNITS]; BLOCKS]>,
    source_factors: [usize; 2],
}

/// The rows of one denominator batch are in denominator order, starting at one.
pub fn quotients(numerator: usize) -> [usize; ORDER] {
    let inverse = inverses();
    std::array::from_fn(|index| numerator * inverse[index + 1] as usize % MODULUS)
}

fn clean_means(model: &Model, first: &Memory) -> Means {
    let mut sums = vec![[[0.0; UNITS]; BLOCKS]; MODULUS];
    for numerator in 1..MODULUS {
        let quotients = quotients(numerator);
        model.advance_with_units(
            &mut model.look_up(1..MODULUS),
            &[Earlier {
                memory: first,
                row: numerator,
            }],
            |_, _| (),
            |layer, units| {
                if layer < BLOCKS {
                    for (&quotient, row) in quotients.iter().zip(units.chunks_exact(UNITS)) {
                        for (sum, &value) in sums[quotient][layer].iter_mut().zip(row) {
                            *sum += f64::from(value);
                        }
                    }
                }
            },
        );
    }
    for value in sums.iter_mut().flatten().flatten() {
        *value /= ORDER as f64;
        assert!(value.is_finite());
    }
    sums
}

/// Values at the four successive multiples by 22, starting from the chosen quotient.
fn parts([value, neighbor, opposite, other]: [f64; 4]) -> [f64; 3] {
    let odd = (value - opposite) / 2.0;
    let paired = ((value + opposite) - (neighbor + other)) / 4.0;
    [odd, paired, odd + paired]
}

fn assignments(permutation: usize) -> [usize; MODULUS] {
    let mut sources = std::array::from_fn(|number| number);
    if permutation != 0 {
        Random(permutation as u64).shuffle(&mut sources[1..]);
    }
    sources
}

fn unedited_units(component: &'static str, source_factors: [usize; 2]) -> Condition {
    Condition {
        component,
        permutation: 0,
        corrections: Vec::new(),
        source_factors,
    }
}

/// Which numerator indexes each memory read at the shift. Both use the original denominator.
pub fn swaps() -> Vec<Condition> {
    vec![
        unedited_units("clean", [1, 1]),
        unedited_units("numerator_other_pair", [22, 1]),
        unedited_units("denominator_other_pair", [1, 22]),
        unedited_units("both_other_pair", [22, 22]),
        unedited_units("numerator_opposite", [96, 1]),
        unedited_units("denominator_opposite", [1, 96]),
        unedited_units("both_opposite", [96, 96]),
    ]
}

pub fn conditions(model: &Model, first: &Memory) -> Vec<Condition> {
    let means = clean_means(model, first);
    let mut result = vec![unedited_units("clean", [1, 1])];
    for (index, component) in ["odd", "paired", "within"].into_iter().enumerate() {
        for permutation in 0..=3 {
            let corrections = assignments(permutation)
                .into_iter()
                .map(|source| {
                    let quartet = [1, 22, 96, 75].map(|factor| source * factor % MODULUS);
                    std::array::from_fn(|layer| {
                        std::array::from_fn(|unit| {
                            let values = quartet.map(|member| means[member][layer][unit]);
                            parts(values)[index] as f32
                        })
                    })
                })
                .collect();
            result.push(Condition {
                component,
                permutation,
                corrections,
                source_factors: [1, 1],
            });
        }
    }
    result
}

impl Condition {
    pub fn sources(&self, numerator: usize) -> [usize; 2] {
        self.source_factors
            .map(|factor| numerator * factor % MODULUS)
    }

    pub fn denominator(
        &self,
        model: &Model,
        first: &Memory,
        numerator: usize,
        quotients: &[usize; ORDER],
    ) -> Memory {
        let earlier = [Earlier {
            memory: first,
            row: numerator,
        }];
        let mut rows = model.look_up(1..MODULUS);
        if self.corrections.is_empty() {
            return model.advance(&mut rows, &earlier, |_, _| ());
        }
        model.advance_with_units(
            &mut rows,
            &earlier,
            |_, _| (),
            |layer, units| {
                if layer < BLOCKS {
                    for (&quotient, row) in quotients.iter().zip(units.chunks_exact_mut(UNITS)) {
                        for (value, correction) in
                            row.iter_mut().zip(&self.corrections[quotient][layer])
                        {
                            *value -= correction;
                        }
                    }
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_swap_keeps_the_other_memory_fixed() {
        let conditions = swaps();
        for numerator in 1..MODULUS {
            let opposite = MODULUS - numerator;
            let neighbor = 22 * numerator % MODULUS;
            let observed: Vec<_> = conditions
                .iter()
                .map(|edit| edit.sources(numerator))
                .collect();
            assert_eq!(
                observed,
                [
                    [numerator, numerator],
                    [neighbor, numerator],
                    [numerator, neighbor],
                    [neighbor, neighbor],
                    [opposite, numerator],
                    [numerator, opposite],
                    [opposite, opposite],
                ]
            );
        }
    }

    #[test]
    fn isolate_odd_and_paired_variation_for_every_starting_point() {
        let mut quartet = [7.0, 11.0, -1.0, 3.0];
        for _ in 0..4 {
            let [odd, paired, within] = parts(quartet);
            assert_eq!(quartet[0] - within, 5.0);
            assert_eq!(quartet[0] - odd, (quartet[0] + quartet[2]) / 2.0);
            assert_eq!(paired, (quartet[0] + quartet[2]) / 2.0 - 5.0);
            quartet.rotate_left(1);
        }
        assert_eq!(parts([1.0, 0.0, -1.0, 0.0]), [1.0, 0.0, 1.0]);
        assert_eq!(parts([1.0, -1.0, 1.0, -1.0]), [0.0, 1.0, 1.0]);
        assert_eq!(parts([3.0; 4]), [0.0; 3]);
    }

    #[test]
    fn each_control_preserves_the_full_grid_of_corrections() {
        let identity = assignments(0);
        for permutation in 1..=3 {
            let mut sources = assignments(permutation);
            assert_eq!(sources[0], 0);
            assert_ne!(sources, identity);
            sources.sort();
            assert_eq!(sources, identity);
        }
        for numerator in 1..MODULUS {
            let mut rows = quotients(numerator);
            for (index, quotient) in rows.iter().enumerate() {
                assert_eq!(quotient * (index + 1) % MODULUS, numerator);
            }
            rows.sort();
            assert_eq!(rows, identity[1..]);
        }
    }
}
