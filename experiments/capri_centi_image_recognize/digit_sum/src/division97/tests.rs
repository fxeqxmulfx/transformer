use super::*;
use std::collections::HashSet;
use std::fs;

#[test]
fn changing_batch_sizes_preserves_reference_epochs_and_style_balance() {
    let seed = 11;
    let mut all_pairs = HashSet::new();
    let mut label_counts = [0; 97];
    for split in [Split::Train, Split::Test] {
        let mut data = Equations::new(split, seed);
        let mut reference = reference::Sampler::new(seed, data.rows.len());
        let mut rng = Rng(71);
        assert_eq!(data.rows.len(), 4656);
        assert_eq!(
            data.rows.iter().map(|r| r[2]).collect::<HashSet<_>>().len(),
            97
        );
        for &[a, b, q] in &data.rows {
            assert!(a < 97 && (1..97).contains(&b) && q < 97);
            assert_eq!(b * q % 97, a);
            assert!(all_pairs.insert((a, b)));
            label_counts[q as usize] += 1;
        }
        for _ in 0..2 {
            let expected: Vec<_> = (0..10).flat_map(|_| reference.next().to_vec()).collect();
            let mut actual = Vec::new();
            let mut hands = [0; 3];
            for size in [1, 64, 13, 512, 7, usize::MAX] {
                let window = data.window(size).unwrap();
                actual.extend_from_slice(&data.order[window.clone()]);
                for (role, total) in hands.iter_mut().enumerate() {
                    let n = styles(window.len(), window.start, role, &mut rng)
                        .into_iter()
                        .filter(|&hand| hand)
                        .count();
                    assert!(n.abs_diff(window.len() - n) <= 1);
                    *total += n;
                }
                data.position = window.end;
            }
            assert_eq!(actual, expected);
            assert_eq!(hands, [2328; 3]);
        }
    }
    assert_eq!(all_pairs.len(), 9312);
    assert_eq!(label_counts, [96; 97]);
}

#[test]
fn replay_and_rendering_are_independent_of_equation_selection() -> Result<(), Error> {
    let root = std::env::temp_dir().join(format!("centi-division97-test-{}", std::process::id()));
    fs::create_dir(&root)?;
    let result = check_stream(&root);
    fs::remove_dir_all(root)?;
    result
}

fn check_stream(root: &Path) -> Result<(), Error> {
    let side = 16;
    for digit in 0..10 {
        let dir = root.join(format!("by_class/3{digit}/hsf_4"));
        fs::create_dir_all(&dir)?;
        for variant in [0, 1] {
            let pixels = Panel::printed(digit, &mut Rng(variant)).fit(side);
            crate::images::save_gray(&dir.join(format!("{variant}.png")), side, &pixels)?;
        }
    }
    let open = |seed| Batches::open(root, Split::Test, side, 11, seed);
    let mut live = open(17)?;
    assert!(live.next_batch(0).is_err());
    let first = live.next_batch(7)?;
    let second = live.next_batch(2)?;
    let mut replay = open(17)?;
    replay.skip(1, 7)?;
    for (e, again) in second.iter().zip(replay.next_batch(2)?) {
        assert_eq!(e.equation, again.equation);
        assert_eq!(e.source_rgb(), again.source_rgb());
        assert_eq!(e.target_rgb(), again.target_rgb());
        assert_eq!(e.answer.scans, again.answer.scans);
        assert_eq!(e.answer_text(), format!("result {}", e.equation[2]));
    }
    let different = open(81)?.next_batch(9)?;
    for (e, changed) in first.iter().chain(&second).zip(&different) {
        assert_eq!(e.equation, changed.equation);
    }
    assert_ne!(first[0].slash_seed, different[0].slash_seed);
    assert!(first
        .iter()
        .zip(&different)
        .any(|(e, changed)| e.source_rgb() != changed.source_rgb()));
    assert!(first
        .iter()
        .zip(&different)
        .any(|(e, changed)| e.target_rgb() != changed.target_rgb()));
    Ok(())
}
