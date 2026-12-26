use super::*;
use crate::data::initial;

/// A long run is a short one bit for bit until the short one's cooldown, of the same warmup.
#[test]
fn the_length_changes_nothing_before_the_cooldown() {
    for warmup in [1, 1_000, 4_410] {
        assert!((1..=90_000).all(|step| crate::warmed(step, 100_000, warmup) == crate::warmed(step, 441_047, warmup)));
        assert_ne!(crate::warmed(90_001, 100_000, warmup), crate::warmed(90_001, 441_047, warmup));
    }
    assert!((1..=100_000).all(|step| crate::warmed(step, 100_000, 1_000) == crate::wsd(step, 100_000)));
}

/// The shares of a sum of a function of `a`, one of `b` and `c` with no part of either alone, and a constant.
#[test]
fn the_shares_split_a_sum() {
    let sign = |bit: usize| if bit.is_multiple_of(2) { 1.0 } else { -1.0 };
    let [numerators, denominators, shifts] = GRID;
    let mut values = Vec::new();
    for a in 0..numerators {
        for b in 0..denominators {
            values.extend((0..shifts).flat_map(|c| [5.0 + 3.0 * sign(a), 4.0 * sign(b) * sign(c)]));
        }
    }
    let (parts, variance) = shares(&values, 2);
    assert!((variance - 25.0).abs() < 1e-9, "{variance}");
    let expected = [9.0 / 25.0, 0.0, 0.0, 0.0, 0.0, 16.0 / 25.0, 0.0];
    assert!(parts.iter().zip(expected).all(|(part, one)| (part - one).abs() < 1e-9), "{parts:?}");
}

/// The attention read here mixes the values into the write that `model::trace` makes.
#[test]
fn the_attention_is_that_of_the_model() {
    let shape = Shape::new(16, 2, 16, 2);
    let mut weights: Vec<f64> = initial(3, shape).into_iter().map(f64::from).collect();
    weights[shape.gains()..].iter_mut().enumerate().for_each(|(i, weight)| *weight += 0.1 * i as f64);
    let trace = model::trace(&weights, shape, &[5, 7, 11]);
    for (block, at) in [(0, 1), (0, 2), (1, 1), (1, 2)] {
        let x = &trace.states[2 * block];
        let parts = attention(&weights, shape, block, x, at);
        let square = shape.width * shape.width;
        let values: Vec<Vec<f64>> =
            x.iter().map(|x| apply(&weights[shape.v(block)..shape.v(block) + square], x)).collect();
        let mixed: Vec<f64> =
            (0..shape.width).map(|j| (0..=at).map(|t| parts[j / shape.head()][t] * values[t][j]).sum()).collect();
        let write = rms_norm(&apply(&weights[shape.out(block)..shape.out(block) + square], &mixed), model::ROW_EPS);
        for j in 0..shape.width {
            let after = x[at][j] + shape.gamma() * write[j];
            assert!((after - trace.states[2 * block + 1][at][j]).abs() < 1e-9);
        }
    }
}

/// Heads of no query look alike at every position, a unit against what all rows share is off, one along it on, and the
/// scores of a model whose blocks write one same vector are a function of `c` alone.
#[test]
fn the_state_of_a_model_made_by_hand() {
    let shape = Shape::new(16, 2, 16, 1);
    let mut weights: Vec<f64> = initial(4, shape).into_iter().map(f64::from).collect();
    weights[..shape.q(0)].chunks_mut(16).for_each(|row| {
        row[0] = 0.0;
        let others = size(row) * 4.0;
        row[0] = 3.0 * others;
    });
    weights[shape.q(0)..shape.q(0) + 256].fill(0.0);
    let (out, up, down) = (shape.out(0), shape.up(0), shape.down(0));
    weights[out..down].fill(0.0);
    weights[down..shape.gains()].fill(0.0);
    (weights[up], weights[up + 16]) = (-10.0, 10.0);
    // The only write is of the unit that is on, along coordinate 3.
    weights[down + 3 * 16 + 1] = 1.0;
    let reading = state(&weights, shape);
    let number = |value: &Value| value.as_f64().unwrap();
    let at = &reading["at_c"];
    assert!((number(&at["entropy"][0][1]) - 3f64.ln()).abs() < 1e-9);
    assert!((number(&at["attention"][0][0][2]) - 1.0 / 3.0).abs() < 1e-9);
    assert!((number(&at["off"][0]) - 1.0 / 16.0).abs() < 1e-9 && (number(&at["on"][0]) - 1.0 / 16.0).abs() < 1e-9);
    assert!((number(&reading["scores"]["c"]) - 1.0).abs() < 1e-6, "{}", reading["scores"]);
    // Rows of 9 parts in 10 along one coordinate.
    assert!((number(&reading["table_common"]) - 0.9).abs() < 0.02, "{}", reading["table_common"]);
}

/// Of rows along two directions alike, 2 directions; of one, 1.
#[test]
fn the_spread_counts_directions() {
    let two = [1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0];
    assert!((spread(&two, 3).0 - 2.0).abs() < 1e-12);
    assert!((spread(&two[..6], 3).0 - 1.0).abs() < 1e-12);
}

/// The sizes of the matrices whose scale the scores do not see change no score, and those of Up do; the grafted sizes are
/// the donor's.
#[test]
fn a_graft_of_unseen_sizes_changes_no_score() {
    let shape = Shape::new(16, 2, 16, 2);
    let host: Vec<f64> = initial(5, shape).into_iter().map(f64::from).collect();
    let donor: Vec<f64> = initial(6, shape).into_iter().map(|weight| 3.0 * f64::from(weight)).collect();
    let logits = |weights: &[f64]| model::logits(weights, shape, &[2, 3, 4]);
    let far =
        |weights: &[f64]| logits(weights).iter().zip(logits(&host)).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let unseen = matrices(shape, "unseen").unwrap();
    let sized = grafted(&host, &donor, &unseen, true);
    // Not 0 for the `ε` of the norms.
    assert!(far(&sized) < 1e-2, "{}", far(&sized));
    assert!(unseen.iter().all(|range| (size(&sized[range.clone()]) / size(&donor[range.clone()]) - 1.0).abs() < 1e-9));
    assert!(far(&grafted(&host, &donor, &matrices(shape, "up").unwrap(), true)) > 0.1);
    let taken = grafted(&host, &donor, &matrices(shape, "key").unwrap(), false);
    assert_eq!(taken[shape.k(1)..shape.v(1)], donor[shape.k(1)..shape.v(1)]);
    assert_eq!(taken[shape.v(0)..shape.k(1)], host[shape.v(0)..shape.k(1)]);
}

#[test]
fn a_report_is_read() {
    let line =
        "   250  train 43.9398  seen 5.0934 acc 0.0128  held-out 5.1211 acc 0.0115  pairs 6.5680 acc 0.0025     0.2 s";
    let expected = Report { update: 250, train: 43.9398, seen: 0.0128, held_loss: 5.1211, held: 0.0115 };
    assert_eq!(report(line), Some(expected));
    assert_eq!(report("final  seen 5.0934 acc 0.0128  held-out 5.1211 acc 0.0115"), None);
}

/// Pairs `(a, c)` hidden take no answer from any `c` and pairs `(a, q)` none either, where pairs `(x, c)` take about 5% from
/// each: `alone` of the triples trained on says how much an answer is known from `c` and from `a` alone.
#[test]
fn only_hidden_pairs_of_the_answer_tell_it_from_one_input() {
    let by = |pair: fn(&Row) -> usize| alone(&Divide::hiding_by(7, 500, pair).seen);
    let sampled = alone(&Divide::new(7).seen);
    let shift = by(|&[_, _, c, q]| (q as usize + P - c as usize) % P * P + c as usize);
    assert_eq!(shift, alone(&Divide::hiding(7, 500).seen));
    let numerator = by(|&[a, _, c, _]| a as usize * P + c as usize);
    let answer = by(|&[a, _, _, q]| a as usize * P + q as usize);
    // What a random half gives by chance: `96 · 96` free numbers over twice 451,632 triples, and half of that as the half is
    // drawn without replacement.
    let chance = (96.0 * 96.0) / (4.0 * 451_632.0);
    for (name, known, expected) in [
        ("none", sampled, [chance; 3]),
        ("(x, c)", shift, [chance + 0.055, chance, chance]),
        ("(a, c)", numerator, [chance; 3]),
        ("(a, q)", answer, [chance, chance + 0.055, chance]),
    ] {
        for (one, about) in known.iter().zip(expected) {
            assert!((one - about).abs() < 0.003, "{name}: {known:?} for {expected:?}");
        }
    }
}

/// Rows taken apart share nothing, rows turned share as much as before, and the table keeps its size.
#[test]
fn parted_rows_share_nothing_and_turned_ones_as_much() {
    let shape = Shape::new(16, 2, 16, 2);
    let mut weights: Vec<f64> = initial(8, shape).into_iter().map(f64::from).collect();
    weights[..shape.q(0)].chunks_mut(16).for_each(|row| row[5] += 1.0);
    let common = |weights: &[f64]| spread(&weights[..shape.q(0)], 16).1;
    let (apart, turned) = (parted(&weights, shape, false), parted(&weights, shape, true));
    assert!(common(&weights) > 0.4 && common(&apart) < 1e-20);
    assert!((common(&turned) - common(&weights)).abs() < 0.03, "{} {}", common(&turned), common(&weights));
    for moved in [apart, turned] {
        assert!((size(&moved[..shape.q(0)]) / size(&weights[..shape.q(0)]) - 1.0).abs() < 1e-12);
        assert_eq!(moved[shape.q(0)..], weights[shape.q(0)..]);
    }
}

/// Two reports in a row make a mark and one does not, the high loss of the start is no learning by rote, and a run by rote can leave.
#[test]
fn a_run_is_marked_by_two_reports_in_a_row() {
    let run = |rows: &[(f64, f64, f64)]| {
        let one = |(i, &(train, held_loss, held)): (usize, &(f64, f64, f64))| Report {
            update: 250 * (i + 1),
            train,
            seen: 0.0,
            held_loss,
            held,
        };
        marks(&rows.iter().enumerate().map(one).collect::<Vec<_>>())
    };
    let start = (43.9, 5.1, 0.011);
    let stands = (4.53, 4.54, 0.021);
    let rote = (4.3, 4.9, 0.018);
    let out = (2.5, 2.6, 0.12);
    assert_eq!(run(&[start, start, stands, stands]), [None; 3]);
    assert_eq!(run(&[start, start, stands, rote, stands, out, stands]), [None, None, Some(1_000)]);
    assert_eq!(run(&[start, start, stands, rote, rote, out, out]), [Some(1_500), Some(1_000), Some(1_000)]);
}
