use super::*;

#[test]
fn dense_assignment_matches_exact_subset_solver() {
    // The static encoder's independent subset solver is exhaustively tested.
    let mut rng = super::super::Rng(250901);
    for ties in [1, 3, 19, 257] {
        for _ in 0..16 {
            let cost: [[f64; 8]; 8] =
                array::from_fn(|_| array::from_fn(|_| (rng.next_word() % ties) as f64 - 10.));
            let pick = assignment(&cost);
            let value = |perm: [usize; 8]| (0..8).map(|i| cost[i][perm[i]]).sum::<f64>();
            assert_eq!(value(pick), value(super::super::coupling::matching(&cost)));
            let mut sorted = pick;
            sorted.sort();
            assert_eq!(sorted, array::from_fn(|i| i));
        }
    }
}

#[test]
fn right_fit_cancels_for_every_left_draw_and_keeps_both_block_laws() {
    const S: usize = 16;
    let raw: Row = array::from_fn(|j| {
        if j < 2 * WIDTH && j % WIDTH < 2 {
            0.75
        } else {
            0.
        }
    });
    let b: [Row; S] = array::from_fn(|s| {
        array::from_fn(|j| {
            if raw[j] == 0. {
                0.
            } else if j % WIDTH == s % 2 {
                1.
            } else {
                0.5
            }
        })
    });
    let mut a = b;
    for row in &mut a {
        row[..WIDTH].copy_from_slice(&b[0][..WIDTH]);
    }
    let digits = |i: usize| array::from_fn(|g| (i >> (3 * g)) % 8);
    for i in 0..S {
        let draw = round(&[a, b], &[raw], &[digits(i), digits(0)]);
        assert_eq!(mean(&draw.left_panels[0]), mean(&a));
        assert_eq!(mean(&draw.right_panels[0]), raw);
        for j in 0..S {
            let right = &draw.right_panels[0][slot::<S>(&digits(j))];
            assert_eq!(inner(&draw.left[0], right), 2.25);
        }
        // The first fit may read the right input, but never right randomness.
        let other = round(&[a, [[0.; N]; S]], &[raw], &[digits(i), digits(15)]);
        assert_eq!(draw.left, other.left);
    }
}

#[test]
fn rectangular_draw_preserves_each_groups_entire_multiset() {
    const S: usize = 16;
    let panels: Vec<[Row; S]> = (0..5)
        .map(|r| {
            array::from_fn(|s| array::from_fn(|j| ((31 * r + 17 * s + j * s + j) % 13) as f64 - 6.))
        })
        .collect();
    let right_input: Vec<_> = panels[2..].iter().map(mean).collect();
    let fitted = round(&panels, &right_input, &[[7; G]; 5]);
    assert_eq!((fitted.left.len(), fitted.right.len()), (2, 3));
    for (before, after) in panels
        .iter()
        .zip(fitted.left_panels.iter().chain(&fitted.right_panels))
    {
        let blocks = |pool: &[Row; S], start: usize| {
            let mut words =
                pool.map(|row| array::from_fn::<_, WIDTH, _>(|j| row[start + j].to_bits()));
            words.sort();
            words
        };
        for g in 0..G {
            assert_eq!(blocks(before, g * WIDTH), blocks(after, g * WIDTH));
        }
    }
}

#[test]
fn two_reserved_digits_give_equal_slot_counts() {
    let mut counts = [0; 16];
    for low in 0..64 {
        let mut digits = [0; G];
        digits[0] = low % 8;
        digits[1] = low / 8;
        counts[slot::<16>(&digits)] += 1;
        assert_eq!(slot::<8>(&digits), digits[0]);
    }
    assert_eq!(counts, [4; 16]);
}
