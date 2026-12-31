//! At the shift position, replace one earlier position's keys and values in all four layers.
//! The source and donor differ only in the numerator. See tracks/four-answers.md.

use crate::model::{Earlier, Model, PARAMETERS, Program, WIDTH, product};
use crate::split::MODULUS;
use crate::{Outcome, network};
use std::path::Path;

type InverseNames = [usize; MODULUS];

fn invert(names: &[usize]) -> Option<InverseNames> {
    if names.len() != MODULUS || names[0] != 0 {
        return None;
    }
    let mut inverse = [MODULUS; MODULUS];
    for (quotient, &name) in names.iter().enumerate() {
        if name >= MODULUS || inverse[name] != MODULUS {
            return None;
        }
        inverse[name] = quotient;
    }
    Some(inverse)
}

#[derive(Clone, Copy)]
enum Position {
    Clean,
    Numerator,
    Denominator,
}

impl Position {
    fn sources(self, original: usize, donor: usize) -> (usize, usize) {
        match self {
            Self::Clean => (original, original),
            Self::Numerator => (donor, original),
            Self::Denominator => (original, donor),
        }
    }
}

type Condition = (Position, usize, &'static str);
const CONDITIONS: [Condition; 5] = [
    (Position::Clean, 1, "clean"),
    (Position::Denominator, 5, "denominator"),
    (Position::Numerator, 5, "numerator"),
    (Position::Denominator, 22, "denominator"),
    (Position::Numerator, 22, "numerator"),
];

#[derive(Clone, Copy, Default)]
struct Counts {
    total: usize,
    original: usize,
    donor: usize,
    donor_group: usize,
}

impl Counts {
    fn observe(&mut self, predicted: usize, original: usize, donor: usize) {
        self.total += 1;
        self.original += usize::from(predicted == original);
        self.donor += usize::from(predicted == donor);
        self.donor_group += usize::from([1, 22, 96, 75].iter().any(|factor| predicted == donor * factor % MODULUS));
    }
}

fn measure(
    model: &Model,
    inverse: &InverseNames,
    denominator: usize,
    conditions: &[Condition],
    shifts: &[usize],
) -> Vec<Counts> {
    let first = model.advance(&mut model.look_up(0..MODULUS), &[], |_, _| ());
    let second: Vec<_> = (0..MODULUS)
        .map(|numerator| {
            let mut row = model.look_up(std::iter::once(denominator));
            model.advance(&mut row, &[Earlier { memory: &first, row: numerator }], |_, _| ())
        })
        .collect();
    let mut counts = vec![Counts::default(); conditions.len()];
    for quotient in 1..MODULUS {
        for (counter, &(position, multiplier, _)) in counts.iter_mut().zip(conditions) {
            let donor = quotient * multiplier % MODULUS;
            let (first_row, second_row) =
                position.sources(quotient * denominator % MODULUS, donor * denominator % MODULUS);
            let mut rows = model.look_up(shifts.iter().copied());
            let earlier = [Earlier { memory: &first, row: first_row }, Earlier { memory: &second[second_row], row: 0 }];
            model.advance(&mut rows, &earlier, |_, _| ());
            for (&shift, row) in shifts.iter().zip(rows.chunks_exact(WIDTH)) {
                let mut winner = 0;
                let mut maximum = f32::NEG_INFINITY;
                for (class, weights) in model.table.chunks_exact(WIDTH).enumerate() {
                    let score = product(row, weights);
                    assert!(score.is_finite());
                    if score > maximum {
                        winner = class;
                        maximum = score;
                    }
                }
                counter.observe(inverse[(winner + MODULUS - shift) % MODULUS], quotient, donor);
            }
        }
    }
    counts
}

pub(super) fn run(files: &[&str], sweep: bool) -> Outcome {
    let conditions = if sweep {
        (1..MODULUS).map(|multiplier| (Position::Denominator, multiplier, "denominator")).collect::<Vec<_>>()
    } else {
        CONDITIONS.to_vec()
    };
    let shifts = if sweep { vec![0, 24, 48, 72] } else { (0..MODULUS).collect() };
    let denominators = if sweep { 5..=8 } else { 1..=4 };
    println!("weights\tposition\tmultiplier\ttotal\toriginal_exact\tdonor_exact\tdonor_group");
    for file in files {
        let path = Path::new(file);
        let directory = path.parent().ok_or("expected a directory of composition weights")?;
        let settings = std::fs::read_to_string(directory.join("settings.txt"))?;
        let names = settings
            .lines()
            .find_map(|line| line.strip_prefix("names [")?.strip_suffix(']'))
            .ok_or("missing quotient names")?
            .split(", ")
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let inverse = invert(&names).ok_or("expected a permutation fixing zero")?;
        if path.metadata()?.len() != 4 * PARAMETERS as u64 {
            return Err(format!("unexpected weight count in {file}").into());
        }
        let model = Model::new(&network::parameters(path)?, Program::Mixed);
        let mut totals = vec![Counts::default(); conditions.len()];
        std::thread::scope(|scope| {
            let handles = denominators
                .clone()
                .map(|denominator| {
                    scope.spawn({
                        let model = &model;
                        let inverse = &inverse;
                        let conditions = &conditions;
                        let shifts = &shifts;
                        move || measure(model, inverse, denominator, conditions, shifts)
                    })
                })
                .collect::<Vec<_>>();
            for handle in handles {
                for (total, measured) in totals.iter_mut().zip(handle.join().unwrap()) {
                    total.total += measured.total;
                    total.original += measured.original;
                    total.donor += measured.donor;
                    total.donor_group += measured.donor_group;
                }
            }
        });
        for (counts, &(_, multiplier, position)) in totals.into_iter().zip(&conditions) {
            let Counts { total, original, donor, donor_group } = counts;
            println!("{file}\t{position}\t{multiplier}\t{total}\t{original}\t{donor}\t{donor_group}");
        }
    }
    Ok(())
}

#[test]
fn swap_only_one_position_and_score_the_correct_group() {
    assert_eq!(Position::Numerator.sources(7, 35), (35, 7));
    assert_eq!(Position::Denominator.sources(7, 35), (7, 35));
    let mut counts = Counts::default();
    for predicted in 0..MODULUS {
        counts.observe(predicted, 7, 35);
    }
    assert_eq!((counts.total, counts.original, counts.donor, counts.donor_group), (97, 1, 1, 4));
    let mut names: InverseNames = std::array::from_fn(|number| number);
    names[1..].rotate_left(7);
    let inverse = invert(&names).unwrap();
    for quotient in 0..MODULUS {
        assert_eq!(inverse[names[quotient]], quotient);
    }
    names[1] = names[2];
    assert!(invert(&names).is_none());
}
