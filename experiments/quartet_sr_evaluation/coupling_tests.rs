use super::*;

#[test]
fn matching_equals_exhaustive_minimum_including_ties() {
    fn enumerate(cost: &[[f64; K]; K], order: &mut [usize; K], i: usize, best: &mut f64) {
        if i == K {
            *best = best.min((0..K).map(|l| cost[l][order[l]]).sum());
            return;
        }
        for j in i..K {
            order.swap(i, j);
            enumerate(cost, order, i + 1, best);
            order.swap(i, j);
        }
    }
    for cost in [
        [[0.; K]; K],
        array::from_fn(|i| array::from_fn(|j| ((3 * i + 5 * j + i * j) % 11) as f64 - 6.)),
    ] {
        let mut identity = array::from_fn(|i| i);
        let mut best = f64::INFINITY;
        enumerate(&cost, &mut identity, 0, &mut best);
        let pick = matching(&cost);
        assert_eq!(
            pick.iter()
                .enumerate()
                .map(|(l, &j)| cost[l][j])
                .sum::<f64>(),
            best
        );
        let mut sorted = pick;
        sorted.sort();
        assert_eq!(sorted, identity);
    }
}

#[test]
fn opposite_slots_remove_the_entire_product_error() {
    let mut a = [[0.; N]; K];
    let mut b = [[0.; N]; K];
    for i in 0..K {
        let word = if i < K / 2 { 0.5 } else { 1. };
        a[i][0] = word;
        a[i][WIDTH] = word;
        b[i][0] = 1.;
        b[i][WIDTH] = 1.;
    }
    let (left, right) = balance(&[a], &[b]);
    assert_eq!(mean(&left[0]), mean(&a));
    assert_eq!(mean(&right[0]), mean(&b));
    assert_eq!(independent_variance(&a, &b, &mean(&a), &mean(&b)), 0.125);
    for x in &left[0] {
        for z in &right[0] {
            assert_eq!(inner(x, z), 1.5);
        }
    }
    let split = array::from_fn(|g| (3 * g + 1) % K);
    let independent = draw(&a, &split, true);
    for (g, group) in independent.chunks_exact(WIDTH).enumerate() {
        assert_eq!(group, &a[split[g]][g * WIDTH..(g + 1) * WIDTH]);
    }
}

// The numerical cost formula is independent of the matching routine. Check
// it against every independent binary choice for two nonconstant groups.
#[test]
fn conditional_product_risk_matches_all_binary_draws() {
    let build = |k: usize| {
        array::from_fn(|l| {
            array::from_fn(|j| {
                if j < 2 * WIDTH && j % WIDTH <= 2 {
                    ((j + k + 2) * (1 + l % 2) + k * j) as f64 / 32.
                } else {
                    0.
                }
            })
        })
    };
    let a = build(1);
    let b = build(3);
    let center = inner(&mean(&a), &mean(&b));
    let binary = |n: usize| array::from_fn(|g| if g < 2 { (n >> g) & 1 } else { 0 });
    let mut exhaustive = 0.;
    for i in 0..4 {
        for j in 0..4 {
            exhaustive +=
                (inner(&draw(&a, &binary(i), true), &draw(&b, &binary(j), true)) - center).powi(2)
                    / 16.;
        }
    }
    assert_eq!(
        independent_variance(&a, &b, &mean(&a), &mean(&b)),
        exhaustive
    );
    let left = [a, build(2)];
    let right = [b, build(4), build(5)];
    let (u, v) = balance(&left, &right);
    let mut baseline = 0.;
    let mut coupled = 0.;
    for (s, r) in left.iter().zip(&u).chain(right.iter().zip(&v)) {
        for g in 0..G {
            let range = g * WIDTH..(g + 1) * WIDTH;
            let mut before = s.map(|x| {
                x[range.clone()]
                    .iter()
                    .map(|y| y.to_bits())
                    .collect::<Vec<_>>()
            });
            let mut after = r.map(|x| {
                x[range.clone()]
                    .iter()
                    .map(|y| y.to_bits())
                    .collect::<Vec<_>>()
            });
            before.sort();
            after.sort();
            assert_eq!(before, after);
        }
    }
    for (i, x) in left.iter().enumerate() {
        for (j, z) in right.iter().enumerate() {
            baseline += independent_variance(x, z, &mean(x), &mean(z));
            coupled += coupled_variance(&u[i], &v[j], inner(&mean(x), &mean(z)));
        }
    }
    assert!(coupled <= baseline);
}

#[test]
fn slot_bits_are_disjoint_from_the_jitter() {
    let high = 0xb2b4fe34cef80000;
    let mut counts = [0; K];
    for low in 0..2048 {
        let word = high | low;
        assert_eq!(super::super::Rng::unit(word), super::super::Rng::unit(high));
        counts[slot_bits(word)] += 1;
    }
    assert_eq!(counts, [2048 / K; K]);
}
