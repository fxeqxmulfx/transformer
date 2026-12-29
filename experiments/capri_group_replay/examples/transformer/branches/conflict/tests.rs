use super::geometry::{KINDS, Kind, Pairs};
use super::statistics::{Ratio, correlation};
use super::*;
use crate::branches::training;
use crate::decoder::Tree;
use capri_group_replay::policy::{PREFIX_LIMIT, PrefixValues, sigmoid};

const POSITIVE: [usize; 3] = [2, 4, 9];
const NEGATIVE: [usize; 3] = [3, 7, 15];

fn example(active: usize) -> (Network, [Draw; PROMPTS]) {
    let mut parameters = Parameters::new(987);
    parameters.readout = [0.1, -0.2, 0.3, 0.4, -0.4, 0.3, -0.2, 0.1];
    let network = Network::new(parameters);
    let answers = Answers::new(TaskFamily::Suffix, 0);
    let draws = std::array::from_fn(|prompt| {
        let group = if prompt < active {
            [18, 18, 18, 31, 31, 31, 31, 31]
        } else {
            [31; 8]
        };
        Draw::new(&answers, network.trees[prompt].logits, group)
    });
    (network, draws)
}

#[test]
fn categories_count_unordered_pairs_and_every_score_agrees_at_sampling() {
    let (network, draws) = example(2);
    let mut pairs = Pairs::default();
    pairs.measure(&network, &draws);
    // On each prompt there are three positive and three negative prefixes.
    // The root has zero mass but its gradient is nonzero.
    for (kind, count) in KINDS.into_iter().zip([18, 18, 6, 6, 12, 18]) {
        let rows = &pairs.0[kind as usize];
        assert_eq!(rows[0].count, count);
        assert_eq!(rows[0].comparable, count);
        assert!(rows.windows(2).all(|pair| pair[0] == pair[1]));
    }
}

fn scores(draw: &Draw, logits: &PrefixValues, method: Method) -> PrefixValues {
    std::array::from_fn(|index| {
        let mass = draw.batch.mass[index];
        let logit = logits[index];
        let normalizer = if method == Method::Capri || (method == Method::Negative && mass < 0.0) {
            sigmoid(draw.sampling[index]) * logit
        } else {
            logit.exp().ln_1p()
        };
        draw.batch.chosen[index] * logit - mass * normalizer
    })
}

#[test]
fn products_match_independent_finite_differences_in_all_weights() {
    let (mut network, draws) = example(1);
    network.replay(&draws, Method::Negative, 7);
    let mut pairs = Pairs::default();
    pairs.measure(&network, &draws);
    let mut parameters = network.parameters.clone();
    let mut differences = Vec::new();
    let step = 1e-5;
    for (block, rows) in network.parameters.blocks().iter().enumerate() {
        for (row, vector) in rows.iter().enumerate() {
            for (column, &weight) in vector.iter().enumerate() {
                parameters.blocks()[block][row][column] = weight + step;
                let plus = Tree::new(&parameters, 0).logits;
                parameters.blocks()[block][row][column] = weight - step;
                let minus = Tree::new(&parameters, 0).logits;
                parameters.blocks()[block][row][column] = weight;
                differences.push(METHODS.map(|method| {
                    let upper = scores(&draws[0], &plus, method);
                    let lower = scores(&draws[0], &minus, method);
                    std::array::from_fn::<_, PREFIX_LIMIT, _>(|index| {
                        (upper[index] - lower[index]) / (2.0 * step)
                    })
                }));
            }
        }
    }
    assert_eq!(differences.len(), 600);
    for (method, totals) in pairs.0[Kind::Opposite as usize].iter().enumerate() {
        let mut signed = 0.0;
        let mut conflict = 0.0;
        let mut cosine = 0.0;
        let mut negative = 0;
        for first in POSITIVE {
            for second in NEGATIVE {
                let product = |left: usize, right: usize| {
                    differences
                        .iter()
                        .map(|gradient| gradient[method][left] * gradient[method][right])
                        .sum::<f64>()
                };
                let value = product(first, second);
                signed += value;
                conflict += (-value).max(0.0);
                cosine += value / (product(first, first) * product(second, second)).sqrt();
                negative += usize::from(value < 0.0);
            }
        }
        assert!((totals.product - signed).abs() < 1e-7);
        assert!((totals.conflict - conflict).abs() < 1e-7);
        assert!((totals.cosine - cosine).abs() < 1e-7);
        assert_eq!(totals.negative, negative);
    }
}

#[test]
fn empty_groups_have_no_pairs_and_zero_denominators_are_undefined() {
    let (network, draws) = example(0);
    let mut pairs = Pairs::default();
    pairs.measure(&network, &draws);
    for scores in pairs.0 {
        assert!(scores.iter().all(|row| row.count == 0));
    }
    assert!(Ratio::new([(0.0, 0.0); 2].into_iter()).is_none());
}

#[test]
fn measuring_preserves_the_previous_trajectory_at_round_sixty_four() {
    let tasks = std::array::from_fn(|prompt| Answers::new(TaskFamily::Fork, prompt));
    assert_eq!(CHECKPOINTS[1], crate::ROUNDS);
    for method in METHODS {
        let measured = train(731, &tasks, method);
        let original = training::train(731, &tasks, method, None);
        assert_eq!(measured[1].reward, original[0]);
    }
}

#[test]
fn continuation_with_the_same_score_matches_uninterrupted_training() {
    let tasks = std::array::from_fn(|prompt| Answers::new(TaskFamily::Copy, prompt));
    let rows = continuation::schedules(802, &tasks);
    let [
        selected,
        later_ordinary,
        later_centered,
        early_ordinary,
        ordinary,
        early_centered,
        centered,
    ] = rows;
    assert_eq!(selected[0], later_ordinary[0]);
    assert_eq!(selected[0], later_centered[0]);
    assert_eq!(early_ordinary[0], ordinary[0]);
    assert_eq!(early_centered[0], centered[0]);
    for (method, expected) in METHODS.into_iter().zip([selected, ordinary, centered]) {
        let measured = train(802, &tasks, method);
        for (window, reward) in measured[1..].iter().zip(expected) {
            assert_eq!(window.reward, reward);
        }
    }
}

#[test]
fn opposite_signs_do_not_imply_disjoint_prefixes() {
    let (network, mut draws) = example(0);
    let tasks = Answers::new(TaskFamily::Suffix, 0);
    draws[0] = Draw::new(
        &tasks,
        network.trees[0].logits,
        [18, 26, 26, 26, 16, 16, 16, 16],
    );
    let mut pairs = Pairs::default();
    pairs.measure(&network, &draws);
    let total = pairs.0[Kind::Opposite as usize][0].count;
    let disjoint = pairs.0[Kind::DisjointOpposite as usize][0].count;
    assert!(disjoint > 0 && disjoint < total);
}

#[test]
fn paired_uncertainty_uses_seeds_and_accounts_for_variable_counts() {
    let ratio = Ratio::new([(3.0, 3.0), (0.0, 1.0)].into_iter()).unwrap();
    assert_eq!(ratio.estimate(None).mean, 0.75);
    assert_eq!(ratio.estimate(None).error, 0.375);
    assert_eq!(ratio.estimate(Some(&ratio)).error, 0.0);
    let estimate = correlation(&[(0.0, 3.0), (1.0, 2.0), (2.0, 1.0), (3.0, 0.0)]).unwrap();
    assert_eq!(estimate.mean, -1.0);
    assert!(estimate.error < 1e-14);
    assert!(correlation(&[(0.0, 0.0); 4]).is_none());
}
