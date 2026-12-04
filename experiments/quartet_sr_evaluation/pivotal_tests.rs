use super::*;

fn two_lanes() -> Brackets {
    let mut lanes = [Interval::default(); N];
    lanes[0] = Interval { lo: 0.5, hi: 1. };
    lanes[1] = lanes[0];
    Brackets { lanes }
}

#[test]
fn equal_scalar_lanes_reach_opposite_legal_endpoints_on_every_draw() {
    let b = two_lanes();
    let row = array::from_fn(|j| if j < 2 { 0.75 } else { 0. });
    let reference = array::from_fn(|j| if j < 2 { 1. } else { 0. });
    let guide = Guide::new(&[reference], 1, 8);
    let mut rng = Rng(7881);
    let mut seen = [false; 2];
    for _ in 0..64 {
        let out = guide.draw(&b, &row, &mut rng, 8, true);
        assert!(out[0] == 0.5 || out[0] == 1.);
        seen[usize::from(out[0] == 1.)] = true;
        assert_eq!(out[0] + out[1], 1.5);
        assert!(out[2..].iter().all(|&v| v == 0.));
    }
    assert_eq!(seen, [true, true]);
}

#[test]
fn adaptive_multilane_draw_tracks_each_mean_and_the_independent_risk_bound() {
    // Integer reference columns of both signs and a zero-norm column.
    let inputs = [0.61, 0.74, 0.81, 0.93, 0.56, 0.68];
    let row = array::from_fn(|j| inputs.get(j).copied().unwrap_or(0.));
    let brackets = Brackets {
        lanes: array::from_fn(|j| {
            if j < inputs.len() {
                Interval { lo: 0.5, hi: 1. }
            } else {
                Interval::default()
            }
        }),
    };
    let refs: Vec<Row> = [[1., -2., 3., 1., 0., -1.], [2., 1., -2., 3., 0., 1.]]
        .map(|x| array::from_fn(|j| x.get(j).copied().unwrap_or(0.)))
        .to_vec();
    let independent: f64 = (0..inputs.len())
        .map(|j| (row[j] - 0.5) * (1. - row[j]) * refs.iter().map(|r| r[j] * r[j]).sum::<f64>())
        .sum();
    for rows in [1, 64] {
        // direct and cached column inner products
        let guide = Guide::new(&refs, rows, 4);
        let mut rng = Rng(74091);
        let mut means = [0.; 6];
        let mut risk = 0.;
        const TRIALS: usize = 16384;
        for _ in 0..TRIALS {
            let out = guide.draw(&brackets, &row, &mut rng, 4, false);
            for (j, m) in means.iter_mut().enumerate() {
                assert!(out[j] == 0.5 || out[j] == 1.);
                *m += out[j] / TRIALS as f64;
            }
            risk += refs
                .iter()
                .map(|r| (inner(r, &out) - inner(r, &row)).powi(2))
                .sum::<f64>()
                / TRIALS as f64;
        }
        assert!(risk < independent * 0.7);
        assert!(means.iter().zip(inputs).all(|(a, b)| (a - b).abs() < 0.008));
    }
}

#[test]
fn fixed_scale_tiles_decode_at_one_scale_per_physical_group() {
    let grids = Grids::new();
    let row: Row = array::from_fn(|j| ((j * 7) % 29) as f64 / 12. - 1.);
    let peak = row.iter().map(|x| x.abs()).fold(0., f64::max);
    let brackets = Brackets::new(&row, peak, 8, &grids);
    for group in brackets.lanes.chunks_exact(WIDTH) {
        assert!(grids.scales[1..].iter().any(|&scale| {
            let levels = super::super::FP4.map(|v| v * scale * (peak / (6. * 128.)));
            group
                .iter()
                .all(|b| levels.contains(&b.lo.abs()) && levels.contains(&b.hi.abs()))
        }));
    }
    for (j, b) in brackets.lanes.iter().enumerate() {
        assert!(b.lo - 1e-14 <= row[j] && row[j] <= b.hi + 1e-14);
    }
}
