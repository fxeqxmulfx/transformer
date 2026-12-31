//! Replay sampled examples at intermediate checkpoints. Split each test by whether the name changed.
//! For changed names compare the pre-shuffle answer with every other wrong moved name at the same shift.

use super::split::{LABELS, Names, Split, naming};
use crate::data::Row;
use crate::model::{P as MODULUS, Shape};
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Result, SAMPLE, SCORE_WINDOWS, asked};
use kernite_cuda::Cuda;
use std::path::Path;

struct Renaming {
    previous: Names,
    moved: Vec<usize>,
}

impl Renaming {
    fn new(before: Names, after: Names) -> Self {
        let mut previous = [0; MODULUS];
        for (old, new) in before.into_iter().zip(after) {
            previous[new] = old;
        }
        let moved = (1..MODULUS).filter(|&name| previous[name] != name).collect();
        Self { previous, moved }
    }

    fn observe(&self, counts: &mut [Counts; 2], row: Row, scores: &[f32]) {
        let [_, _, shift, answer] = row.map(|value| value as usize);
        let name = (answer + MODULUS - shift) % MODULUS;
        let old = self.previous[name];
        let changed = name != old;
        let group = &mut counts[usize::from(changed)];
        let winner = (1..MODULUS).fold(0, |best, next| if scores[next] > scores[best] { next } else { best });
        group.total += 1;
        group.correct += usize::from(winner == answer);
        // Invert the task's naming before comparing the multiplicative phases.
        // The old name of a nonzero quotient is its exponent plus one.
        let phase = |candidate: usize| self.previous[(candidate + MODULUS - shift) % MODULUS];
        let predicted = phase(winner);
        if winner != answer && predicted != 0 {
            for (index, period) in PERIODS.iter().enumerate() {
                group.confusions[index] += usize::from(predicted % period == old % period);
            }
        }
        let mut inside = f32::INFINITY;
        let mut outside = f32::NEG_INFINITY;
        let mut lower_of_opposites = f32::INFINITY;
        let mut best_other = f32::NEG_INFINITY;
        for (candidate, &score) in scores.iter().enumerate() {
            let exponent = phase(candidate);
            if exponent != 0 && exponent % 48 == old % 48 {
                lower_of_opposites = lower_of_opposites.min(score);
            } else {
                best_other = best_other.max(score);
            }
            if exponent != 0 && exponent % 24 == old % 24 {
                inside = inside.min(score);
            } else {
                outside = outside.max(score);
            }
        }
        group.four_leaders += usize::from(inside > outside);
        group.two_leaders += usize::from(lower_of_opposites > best_other);
        if changed {
            let original = (old + shift) % MODULUS;
            group.old_answers += usize::from(winner == original);
            for &alternative in &self.moved {
                if alternative == name || alternative == old {
                    continue;
                }
                let candidate = (alternative + shift) % MODULUS;
                group.other_answers += usize::from(winner == candidate);
                group.wins += usize::from(scores[original] > scores[candidate]);
                group.ties += usize::from(scores[original] == scores[candidate]);
            }
        }
    }
}

const PERIODS: [usize; 10] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48];

#[derive(Default)]
struct Counts {
    total: usize,
    correct: usize,
    old_answers: usize,
    other_answers: usize,
    wins: usize,
    ties: usize,
    four_leaders: usize,
    two_leaders: usize,
    confusions: [usize; PERIODS.len()],
}

pub(super) fn run(directory: &Path, seed: u64, task: &str, stop: usize, pairs: bool) -> Result<()> {
    if stop == 0 || stop > super::SCHEDULE || !stop.is_multiple_of(super::SAVE_INTERVAL) {
        return Err("trace needs a saved multiple of 10000 within the schedule".into());
    }
    let names = naming(seed, task)?;
    let settings = std::fs::read_to_string(directory.join("settings.txt"))?;
    if !settings.starts_with(&format!("composition 1\nseed {seed}\ntask {task}\n"))
        || !settings.contains(&format!("names {names:?}\n"))
    {
        return Err("task or seed differs from the saved run".into());
    }
    let renaming = Renaming::new(naming(seed, "shuffle-0")?, names);
    let split = Split::new(seed, &names)?;
    let history = super::history(directory, stop)?;
    let shape = Shape::new(128, 4, 128, 4).check()?;
    let cuda = Cuda::new()?;
    let zeroes = vec![0.0; shape.parameters()];
    let mut model = Recipe::new(&cuda, shape, &zeroes, 2048, SCORE_WINDOWS, EVERY)?.with_trainer(Trainer::Fused);
    print!("seed\ttask\tupdate\tgroup\tchanged\ttotal\tcorrect\told_answers\tother_answers\talternatives\twins\tties");
    print!("\tfour_leaders");
    for period in PERIODS {
        print!("\twrong_modulo_{period}");
    }
    if pairs {
        print!("\ttwo_leaders");
    }
    println!();
    for line in history.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        let update = fields[0].parse::<usize>()?;
        if !update.is_multiple_of(super::SAVE_INTERVAL) {
            continue;
        }
        if fields.len() != 1 + 3 * LABELS.len() {
            return Err("incomplete sample".into());
        }
        let weights: Vec<f32> =
            crate::analysis::weights_of(directory, update, shape)?.into_iter().map(|weight| weight as f32).collect();
        model.resume(&weights, &zeroes, &zeroes)?;
        for (index, label) in LABELS.iter().enumerate().take(5).skip(1) {
            let examples = &split.groups[index];
            let rows = &examples[..examples.len().min(SAMPLE)];
            let windows: Vec<_> = rows.iter().map(|&row| asked(row, false).0).collect();
            let logits = model.last_logits(&windows)?;
            if logits.len() != rows.len() * MODULUS || !logits.iter().all(|value| value.is_finite()) {
                return Err("invalid output scores".into());
            }
            let mut groups = [Counts::default(), Counts::default()];
            for (&row, scores) in rows.iter().zip(logits.chunks_exact(MODULUS)) {
                renaming.observe(&mut groups, row, scores);
            }
            if groups[0].correct + groups[1].correct != fields[1 + 3 * index].parse::<usize>()?
                || rows.len() != fields[2 + 3 * index].parse::<usize>()?
            {
                return Err(format!("replay differs at update {update} for {label}").into());
            }
            for (changed, group) in groups.into_iter().enumerate() {
                let Counts {
                    total,
                    correct,
                    old_answers,
                    other_answers,
                    wins,
                    ties,
                    four_leaders,
                    two_leaders,
                    confusions,
                } = group;
                let alternatives = changed * renaming.moved.len().saturating_sub(2);
                print!(
                    "{seed}\t{task}\t{update}\t{label}\t{changed}\t{total}\t{correct}\t{old_answers}\t{other_answers}\t{alternatives}\t{wins}\t{ties}\t{four_leaders}"
                );
                for count in confusions {
                    print!("\t{count}");
                }
                if pairs {
                    print!("\t{two_leaders}");
                }
                println!();
            }
        }
    }
    Ok(())
}

#[test]
fn compare_the_old_name_only_with_other_wrong_moved_names() {
    let before: Names = std::array::from_fn(|name| name);
    let mut after = before;
    after[1..=4].rotate_left(1);
    let renaming = Renaming::new(before, after);
    assert_eq!(renaming.moved, [1, 2, 3, 4]);
    let mut groups = [Counts::default(), Counts::default()];
    let mut scores = [0.0; MODULUS];
    scores[0] = 1.0;
    scores[2] = 1.0;
    // At shift 96 the previous name 1 gives 0. Candidate 2 ties and 3 loses.
    renaming.observe(&mut groups, [1, 1, 96, 1], &scores);
    scores[3] = 2.0;
    renaming.observe(&mut groups, [1, 1, 96, 1], &scores);
    scores[1] = 3.0;
    renaming.observe(&mut groups, [1, 1, 96, 1], &scores);
    renaming.observe(&mut groups, [5, 1, 93, 1], &scores);
    let [fixed, changed] = groups;
    assert_eq!((fixed.total, fixed.correct, fixed.wins), (1, 1, 0));
    assert_eq!((changed.total, changed.correct, changed.old_answers, changed.other_answers), (3, 1, 1, 1));
    assert_eq!((changed.wins, changed.ties), (1, 3));
}

#[test]
fn recover_four_candidates_after_renaming_and_wrapping_the_shift() {
    let before: Names = std::array::from_fn(|name| name);
    let mut after = before;
    after.swap(24, 7);
    after.swap(48, 12);
    let renaming = Renaming::new(before, after);
    let mut groups = [Counts::default(), Counts::default()];
    let mut scores = [0.0; MODULUS];
    for exponent in [24, 48, 72, 96] {
        scores[(after[exponent] + 96) % MODULUS] = 1.0;
    }
    scores[11] = 2.0;
    renaming.observe(&mut groups, [24, 1, 96, 6], &scores);
    scores[96] = 2.0;
    renaming.observe(&mut groups, [24, 1, 96, 6], &scores);
    scores[96] = 3.0;
    renaming.observe(&mut groups, [24, 1, 96, 6], &scores);
    assert_eq!(groups[1].four_leaders, 1);
    assert_eq!(groups[1].confusions[7], 2);
    assert_eq!(groups[1].confusions[9], 0);
}

#[test]
fn require_both_opposites_strictly_above_every_other_answer() {
    let before: Names = std::array::from_fn(|name| name);
    let mut after = before;
    after.swap(48, 12);
    after.swap(96, 37);
    let renaming = Renaming::new(before, after);
    let mut groups = [Counts::default(), Counts::default()];
    let mut scores = [0.0; MODULUS];
    // The target has exponent 47, its opposite has exponent 95. Add 96 to both names.
    scores[11] = 1.0;
    scores[36] = 2.0;
    let row = [1, 1, 96, 11];
    renaming.observe(&mut groups, row, &scores);
    // An outside tie at the second score, even with the zero quotient, disqualifies the pair.
    scores[96] = 1.0;
    renaming.observe(&mut groups, row, &scores);
    scores[96] = 0.0;
    scores[23] = 3.0;
    renaming.observe(&mut groups, row, &scores);
    assert_eq!(groups[1].two_leaders, 1);
    assert_eq!(groups[1].confusions[9], 2);
    assert_eq!(groups[1].confusions[7], 3);
}
