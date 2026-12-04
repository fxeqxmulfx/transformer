use super::*;

fn distance(x: &Group, y: &Group) -> f64 {
    (0..D).map(|j| (x[j] - y[j]).powi(2)).sum()
}

fn three(x: f64, y: f64, z: f64) -> Group {
    let mut v = [0.; D];
    v[..3].copy_from_slice(&[x, y, z]);
    v
}

#[test]
fn finite_and_continuous_oracles_match_exhaustive_words() {
    let scales = array::from_fn(e4m3);
    for center in [
        three(0., 0., 0.),
        three(-0.75, 1.25, 0.25),
        three(-11.1, -5.7, 3.5),
        three(0.000073, 0., -0.00019),
        three(5000., -100., 0.125),
    ] {
        let finite = nearest_word(&center, 110, 1., &scales).values(1.);
        let continuous = nearest_ray(&center);
        let mut grid_min = dot(&center, &center);
        let mut ray_min = grid_min;
        for a in FP4 {
            for b in FP4 {
                for c in FP4 {
                    let q = three(
                        a * center[0].signum(),
                        b * center[1].signum(),
                        c * center[2].signum(),
                    );
                    let norm = dot(&q, &q);
                    if norm == 0. {
                        continue;
                    }
                    let projection = dot(&center, &q) / norm;
                    ray_min = ray_min.min(distance(&center, &q.map(|v| v * projection)));
                    for s in &scales[1..] {
                        grid_min = grid_min.min(distance(&center, &q.map(|v| v * s)));
                    }
                }
            }
        }
        assert!((distance(&center, &finite) - grid_min).abs() < 1e-12 * (1. + grid_min));
        assert!((distance(&center, &continuous) - ray_min).abs() < 1e-12 * (1. + ray_min));
    }
}

#[test]
fn simplex_probabilities_reconstruct_the_block_and_its_cost() {
    let scales = array::from_fn(e4m3);
    let raw = array::from_fn(|j| (j as f64 - 8.) * (0.8 + (j % 3) as f64));
    let plan = solve(&raw, &scales, true).unwrap();
    assert!(plan.atoms.len() <= 17);
    let mut mean = [0.; D];
    let mut cost = 0.;
    let mut mass = 0.;
    for (word, p) in &plan.atoms {
        assert!((1..=126).contains(&word.scale));
        assert!(word.codes.iter().all(|v| v.unsigned_abs() <= 7));
        assert!(*p > 0.);
        let v = word.values(1.);
        let midpoint = mass + p / 2.;
        if mass < midpoint && midpoint < mass + p {
            assert_eq!(plan.sample(midpoint), v);
        }
        mass += p;
        for j in 0..D {
            mean[j] += p * v[j];
        }
        cost += p * distance(&v, &raw) / D as f64;
    }
    assert!((mass - 1.).abs() < 1e-12);
    assert!(distance(&mean, &raw) < 1e-21);
    assert!((plan.coordinate_mse - cost).abs() < 1e-12);
    assert!((plan.lower_bound - cost).abs() < 1e-10);
    assert!(plan.free_scale_bound <= cost + 1e-10);
}

#[test]
fn scalar_union_hull_and_saturated_inputs() {
    let scales = array::from_fn(e4m3);
    for v in [0., -0.00001, 17.3, 2687., 2688.] {
        let raw = three(v, 0., 0.);
        let plan = solve(&raw, &scales, false).unwrap_or_else(|| panic!("coverable scalar {v}"));
        let values = scales.iter().flat_map(|s| FP4.map(|q| s * q));
        let lo = values.clone().filter(|z| *z <= v.abs()).fold(0., f64::max);
        let hi = values
            .filter(|z| *z >= v.abs())
            .fold(f64::INFINITY, f64::min);
        assert!((plan.coordinate_mse - (v.abs() - lo) * (hi - v.abs()) / D as f64).abs() < 1e-9);
    }
    assert!(solve(&three(2689., 0., 0.), &scales, false).is_none());
    assert!(solve(&three(f64::NAN, 0., 0.), &scales, false).is_none());
}

#[test]
fn the_optimal_triangle_requires_three_group_scales() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut touching = BTreeMap::<(i64, i64), BTreeSet<usize>>::new();
    // Tensor scale one. In units of 1/1024 every coordinate is integral.
    // Twice the sphere center is (27, 11) in these units.
    for scale in 1..=126 {
        let unit = (512. * e4m3(scale)) as i64;
        for a in -7i8..=7 {
            for b in -7i8..=7 {
                let value = |c: i8| {
                    unit * i64::from(c.signum()) * (2. * FP4[c.unsigned_abs() as usize]) as i64
                };
                let point = (value(a), value(b));
                let radius = (2 * point.0 - 27).pow(2) + (2 * point.1 - 11).pow(2);
                assert!(radius >= 10);
                if radius == 10 {
                    touching.entry(point).or_default().insert(scale);
                }
            }
        }
    }
    assert_eq!(
        touching,
        BTreeMap::from([
            ((12, 6), BTreeSet::from([1, 2, 3, 6])),
            ((14, 7), BTreeSet::from([7])),
            ((15, 5), BTreeSet::from([5])),
        ])
    );
    // The triangle's centroid is strictly interior. Any nonzero value in
    // the remaining 14 coordinates increases the distance to the center.
    let raw = three(41. / (3. * 1024.), 6. / 1024., 0.);
    let plan = solve(&raw, &array::from_fn(e4m3), true).unwrap();
    let coordinate_mse = (20. / 9.) / (1024. * 1024. * D as f64);
    assert!((plan.coordinate_mse - coordinate_mse).abs() < 1e-18);
    assert!((plan.lower_bound - coordinate_mse).abs() < 1e-18);
}
