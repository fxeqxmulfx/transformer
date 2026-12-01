use super::*;

fn progress(cells: &[(f64, usize, usize)], cap: u32) -> Progress {
    let cells = cells.iter().enumerate().map(|(at, &(cost, masks, finished))| Cell {
        name: format!("cell{at}"),
        cost,
        masks,
        finished,
    });
    Progress::new(cells.collect(), cap)
}

/// The time left, to the microsecond.
fn left(progress: &Progress) -> f64 {
    (progress.left().unwrap() * 1e6).round() / 1e6
}

#[test]
fn the_rate_leaves_out_the_set_up_and_the_cases_of_an_earlier_run() {
    // Of 8 masks of 100 updates, 4 are finished, and 2 train at a time.
    let mut progress = progress(&[(1.0, 8, 4)], 100);
    progress.mark_begin(4, 10.0);
    // Set up in 5 seconds, and 2 seconds for 2 masks times 20 updates.
    progress.advance(15.0, 0, 4, std::iter::empty());
    assert_eq!(progress.left(), None);
    assert_eq!(
        progress.line(),
        "[███████████████░░░░░░░░░░░░░░░] 50.0%, estimating the time left, 15s elapsed, 4/8 masks"
    );
    progress.advance(17.0, 20, 4, [20, 20].into_iter());
    assert_eq!(left(&progress), 360.0 * 2.0 / 40.0);
    progress.advance(19.0, 20, 4, [40, 40].into_iter());
    assert_eq!(left(&progress), 320.0 * 2.0 / 40.0);
    assert_eq!(
        progress.line(),
        "[██████████████████░░░░░░░░░░░░] 60.0%, about 16s left, 19s elapsed, 4/8 masks"
    );
}

#[test]
fn a_mask_that_stops_early_has_nothing_left() {
    let mut progress = progress(&[(1.0, 18, 0)], 100);
    progress.mark_begin(0, 0.0);
    progress.advance(1.0, 10, 0, [10, 10].into_iter());
    // One stops at update 20, which is 90 updates of work for it and 10 for the other.
    progress.advance(2.0, 10, 1, [20].into_iter());
    assert_eq!(progress.work(), (120.0, 1800.0));
    assert_eq!(left(&progress), 1680.0 / 60.0);
}

#[test]
fn the_longest_mask_has_to_finish_however_few_train_with_it() {
    let mut progress = progress(&[(1.0, 100, 0)], 100);
    progress.mark_begin(0, 0.0);
    progress.advance(1.0, 10, 0, std::iter::repeat_n(10, 100));
    // All but one stop: 90 updates of it are left, at a second for 10.
    progress.advance(2.0, 10, 99, [20].into_iter());
    assert_eq!(left(&progress), 8.0);
}

#[test]
fn the_cells_after_it_take_the_rate_of_a_cell_by_their_cost() {
    // Costs 1, 3 and 2, of which 1 of 2 masks of the third is finished.
    let mut progress = progress(&[(1.0, 2, 0), (3.0, 2, 0), (2.0, 2, 1)], 100);
    progress.mark_begin(0, 0.0);
    progress.advance(1.0, 10, 0, [10, 10].into_iter());
    progress.advance(2.0, 10, 0, [20, 20].into_iter());
    // A second for 20 units of work, of which 160 are left here, 600 and 200 in the others.
    assert_eq!(left(&progress), 960.0 / 20.0);
    assert_eq!(progress.work(), (240.0, 1200.0));
    progress.advance(10.0, 80, 2, std::iter::empty());
    assert_eq!(left(&progress), 800.0 / 20.0);

    // The next cell is at that rate until it has its own.
    progress.enter(1);
    progress.mark_begin(0, 10.0);
    progress.advance(15.0, 0, 0, std::iter::empty());
    assert_eq!(left(&progress), 800.0 / 20.0);
    progress.advance(21.0, 10, 0, [10, 10].into_iter());
    assert_eq!(left(&progress), 740.0 / 10.0);
    let line = progress.line();
    assert!(line.contains("about 1m 14s left, 21s elapsed, 0/2 masks of cell1 (cell 2/3)"), "{line}");
}

#[test]
fn the_whole_is_shown_only_when_nothing_is_left() {
    let mut progress = progress(&[(1.0, 4096, 0)], 1000);
    progress.mark_begin(0, 0.0);
    progress.advance(1.0, 10, 4095, [999].into_iter());
    assert!(progress.line().contains("] 99.9%, about"), "{}", progress.line());
    progress.advance(3725.0, 1, 4096, std::iter::empty());
    let bar = "█".repeat(WIDTH);
    assert_eq!(progress.line(), format!("[{bar}] 100.0%, done in 1h 02m, 4096/4096 masks"));
    assert_eq!(clock(59.6), "1m 00s");
}
