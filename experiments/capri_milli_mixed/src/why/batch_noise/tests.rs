use super::*;
use std::collections::HashSet;

/// The draws of the recipe are those of `data::drawn`, a repeated batch comes so many times in a row, and a cycle comes
/// back after its period, covers every triple and draws few twice.
#[test]
fn the_draws_are_what_they_are_called() {
    let (count, windows) = (451_632, 2048);
    let fresh = Order::new(Draws::Fresh(1), 7, windows, count);
    assert!((0..50).all(|window| fresh.triple(300, window) == data::drawn(7, 300, windows, window, count)));
    let repeated = Order::new(Draws::Fresh(4), 7, windows, count);
    assert!((4..8).all(|step| repeated.triple(step, 9) == fresh.triple(1, 9)));
    let cycle = Order::new(Draws::Cycle, 7, windows, count);
    assert_eq!(cycle.period(), 221);
    let all = |updates: std::ops::Range<usize>| -> Vec<usize> {
        updates
            .flat_map(|step| (0..windows).map(move |window| (step, window)))
            .map(|(step, window)| cycle.triple(step, window))
            .collect()
    };
    assert_eq!(all(221..223), all(0..2));
    let pass = all(0..221);
    assert_eq!(pass.iter().collect::<HashSet<_>>().len(), count);
    assert_eq!(pass.len() - count, 221 * windows - count);
    // Of the lists shuffled anew the first pass is the cycle's, and the second covers every triple too, by other batches.
    let epochs = Order::new(Draws::Epochs, 7, windows, count);
    let of = |updates: std::ops::Range<usize>| -> Vec<usize> {
        updates
            .flat_map(|step| (0..windows).map(move |window| (step, window)))
            .map(|(step, window)| epochs.triple(step, window))
            .collect()
    };
    assert_eq!(of(0..221), pass);
    let second = of(221..442);
    assert_eq!(second.iter().collect::<HashSet<_>>().len(), count);
    assert_ne!(second[..windows], pass[..windows]);
    // Eight passes of 56,454 windows are the whole of the triples trained on, at every update.
    let whole = Order::new(Draws::Cycle, 7, 8 * 56_454, count);
    assert_eq!((whole.period(), whole.windows), (1, count));
}

/// The lines of the logs of `recipe` and of `train` are read alike.
#[test]
fn the_first_reports_are_read_off_a_log() {
    let line = |update: usize, held: f64, pairs: f64| {
        format!(
            "{update:6}  train 0.5  seen 0.4 acc 0.9  held-out 0.45 acc {held:.4}  pairs 9.1 acc {pairs:.4}    1.0 s"
        )
    };
    let lines = [line(250, 0.02, 0.01), line(500, 0.04, 0.01), line(750, 0.95, 0.2), line(1000, 0.99, 0.5)];
    let reports: Vec<Report> = lines.iter().filter_map(|line| Report::read(line)).collect();
    assert_eq!(reports[2], Report { update: 750, loss: 0.5, held: 0.95, pairs: 0.2, one: 0.0, filled: [0.0; 2] });
    assert_eq!(ends(&reports), [Some(500), Some(750), Some(750), Some(750), Some(1000), None]);
    assert_eq!(Report::read("# Kernite BF16 fused trainer"), None);
}

/// The mean gradient over four passes of 512 windows is that of one pass of the same 2,048, up to the rounding of the
/// passes' own sums, and so is the update.
#[test]
#[ignore = "requires NVIDIA CUDA"]
fn four_passes_are_one_of_all_their_windows() -> Result<()> {
    let (cuda, shape) = (Cuda::new()?, shape());
    let data = Divide::hiding(0, HIDDEN);
    let weights = data::initial(0, shape);
    let order = Order::new(Draws::Fresh(1), 0, 2048, data.seen.len());
    let apart = |one: &[f32], other: &[f32]| {
        let gap: Vec<f32> = one.iter().zip(other).map(|(a, b)| a - b).collect();
        size(&gap) / size(other)
    };
    let mut read = Vec::new();
    for passes in [1, 4] {
        let mut model = Recipe::new(&cuda, shape, &weights, 2048 / passes, 64, passes)?.with_trainer(Trainer::Fused);
        let mut total = Total::new(&cuda, &model)?;
        let (tokens, targets) = windows_of(&order, &data.seen, 0, 1, passes);
        model.load(&tokens, &targets, &scalars(1, 1.0, RATE, DECAY))?;
        let gradient = model.loss_gradient_over(0..passes, &mut total)?;
        model.update_over(0..passes, 0, &mut total)?;
        if passes == 1 {
            // One pass is the update of the recipe, bit for bit.
            let mut other = Recipe::new(&cuda, shape, &weights, 2048, 64, 1)?.with_trainer(Trainer::Fused);
            other.load(&tokens, &targets, &scalars(1, 1.0, RATE, DECAY))?;
            assert_eq!(other.loss_gradient(0)?, gradient);
            other.update(0)?;
            assert_eq!(other.weights()?, model.weights()?);
        }
        read.push((gradient, model.weights()?));
    }
    let [(one, after_one), (four, after_four)] = &read[..] else { unreachable!() };
    for (name, range) in crate::drift::groups(shape) {
        let gap = apart(&four[range.clone()], &one[range]);
        println!("{name}: {gap:.2e}");
        assert!(gap < 1e-3, "{name}: {gap}");
    }
    assert!(apart(after_four, after_one) < 1e-3);
    Ok(())
}

/// The start of a run is read off its first line.
#[test]
fn a_run_says_where_it_starts() {
    assert_eq!(number_after("# batch-noise: seed 100, from update 35000, 2048 windows", "from update"), Some(35_000));
    assert_eq!(number_after("# Kernite BF16 fused trainer", "from update"), None);
}

/// The triples of `--only` are so many different ones of the training half, the same at every call, and a cycle of as many windows holds each
/// once at every update: the gradient has no noise.
#[test]
fn a_whole_batch_of_some_triples_has_no_draw() {
    let data = Divide::hiding(3, HIDDEN);
    let some = some_of(&data.seen, 8192, 3);
    let of = |rows: &[data::Row]| rows.iter().copied().collect::<HashSet<_>>();
    assert_eq!((some.len(), of(&some).len()), (8192, 8192));
    assert!(of(&some).is_subset(&of(&data.seen)));
    assert_eq!(some, some_of(&data.seen, 8192, 3));
    let whole = Order::new(Draws::Cycle, 1, 8192, some.len());
    assert_eq!(whole.period(), 1);
    let update = |step: usize| -> Vec<usize> { (0..8192).map(|window| whole.triple(step, window)).collect() };
    assert_eq!(update(0).into_iter().collect::<HashSet<_>>().len(), 8192);
    assert_eq!(update(0), update(77));
}
