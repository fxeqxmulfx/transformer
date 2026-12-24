//! S16 of `task.md`: how much of the choice of the winners a number table carries into another network
//! (`waves/swap.md`). `causes train swap OUT` trains the networks, `causes swap FILE.csv` compares them.

use super::*;

/// The starts of the design, in a ring: each table also meets the matrices of the start after it.
const RING: std::ops::RangeInclusive<u32> = 1001..=1024;

fn after(start: u32) -> u32 {
    if start == *RING.end() { *RING.start() } else { start + 1 }
}

/// Every start whole, and every table with the matrices of the next start; on a half and on the whole table.
pub fn jobs() -> Vec<Job> {
    let mut jobs = Vec::new();
    for (cells, sample) in [("half", Sample::Half), ("all", Sample::Table)] {
        for start in RING {
            for mixed in [false, true] {
                let label = format!("{cells}-{}", if mixed { "mixed" } else { "plain" });
                let mut job = Job::plain(&label, start, *HALVES.start(), ORDERS[0]);
                (job.parts[1], job.parts[2]) = if mixed { (after(start), after(start)) } else { (start, start) };
                job.sample = sample;
                jobs.push(job);
            }
        }
    }
    jobs
}

/// The power of each frequency in the random table of a start, 48 counted twice, since it has one pattern
/// where the others have two.
fn lengths(start: u32) -> Vec<f64> {
    let shape = Shape { bound: Some(BOUND), ..Shape::new(128, 1, 128) };
    let mut lengths: Vec<f64> = waves::strengths(&data::initial(start, 128, 1, 128), shape)
        .iter()
        .map(|strength| strength.table)
        .collect();
    lengths[FREQUENCIES - 1] *= 2.0;
    lengths
}

/// The correlation with the winners of as many frequencies of the greatest length as there are winners.
fn foretold(lengths: &[f64], outcome: &Outcome) -> f64 {
    let winners = outcome.wins.iter().filter(|&&win| win > 0.0).count();
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by(|&first, &second| lengths[second].total_cmp(&lengths[first]));
    let mut picks = vec![0.0; lengths.len()];
    order[..winners].iter().for_each(|&place| picks[place] = 1.0);
    correlation(&picks, &outcome.wins)
}

/// The mean and its standard error.
fn estimate(values: &[f64]) -> (f64, f64) {
    let (count, center) = (values.len() as f64, mean(values));
    let variance = values.iter().map(|value| (value - center).powi(2)).sum::<f64>() / (count - 1.0);
    (center, (variance / count).sqrt())
}

/// `causes swap FILE.csv`: the tables of `waves/swap.md`.
pub fn compare(file: &Path) -> Result<()> {
    let all = outcomes(&std::fs::read_to_string(file)?)?;
    let lengths: BTreeMap<u32, Vec<f64>> = RING.map(|start| (start, lengths(start))).collect();
    println!("cells,compared,networks,value,standard error,least,most,other starts,chance");
    for cells in ["half", "all"] {
        // Sorted by the seed of the table.
        let runs = |kind: &str| -> Result<Vec<&Outcome>> {
            let runs = all.get(&(format!("{cells}-{kind}"), 3)).ok_or("a label is missing")?;
            if runs.keys().map(|causes| causes[0]).ne(RING) {
                return Err("the ring of starts is not complete".into());
            }
            Ok(runs.values().collect())
        };
        let (plain, mixed) = (runs("plain")?, runs("mixed")?);
        let mut next = plain.clone();
        next.rotate_left(1);
        for (name, side) in [("the table alone", &plain), ("the matrices alone", &next)] {
            let own: Vec<f64> = mixed.iter().zip(side).map(|(run, other)| overlap(run, other)).collect();
            let [value, low, high, others, chance] = matched(&mixed, side, overlap);
            let error = estimate(&own).1;
            println!("{cells},{name},{},{value:.3},{error:.3},{low:.3},{high:.3},{others:.3},{chance:.4}", own.len());
        }
        for (name, side, shift) in [
            ("lengths, plain", &plain, 0),
            ("lengths, mixed, its table's", &mixed, 0),
            ("lengths, mixed, its matrices' start's", &mixed, 1),
        ] {
            let values: Vec<f64> = RING
                .zip(side)
                .map(|(start, run)| foretold(&lengths[&if shift == 1 { after(start) } else { start }], run))
                .collect();
            let ((value, error), (low, high)) = (estimate(&values), range(&values));
            let squared = value * value;
            println!("{cells},{name},{},{value:.3},{error:.3},{low:.3},{high:.3},squared {squared:.3},", values.len());
        }
        let winners = |runs: &[&Outcome]| mean(&runs.iter().map(|run| run.wins.iter().sum()).collect::<Vec<f64>>());
        println!("{cells},winners a network,,{:.2} plain,{:.2} mixed,,,,", winners(&plain), winners(&mixed));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_table_meets_its_own_matrices_and_the_next() {
        let jobs = jobs();
        let folders: BTreeSet<PathBuf> = jobs.iter().map(|job| job.folder(Path::new("out"))).collect();
        assert_eq!((jobs.len(), folders.len()), (96, 96));
        for start in RING {
            let mixed: Vec<&Job> =
                jobs.iter().filter(|job| job.label == "all-mixed" && job.parts[0] == start).collect();
            assert_eq!((mixed.len(), mixed[0].parts), (1, [start, after(start), after(start)]));
        }
    }

    /// Lengths that rank the winners first foretell them fully, those that rank them last not at all.
    #[test]
    fn the_longest_waves_are_picked() {
        let wins: Vec<f64> = (0..FREQUENCIES).map(|place| f64::from(u8::from(place < 6))).collect();
        let outcome = Outcome { shares: wins.clone(), wins };
        let falling: Vec<f64> = (0..FREQUENCIES).map(|place| -(place as f64)).collect();
        let rising: Vec<f64> = (0..FREQUENCIES).map(|place| place as f64).collect();
        assert!((foretold(&falling, &outcome) - 1.0).abs() < 1e-12);
        assert!((foretold(&rising, &outcome) + 1.0 / 7.0).abs() < 1e-12);
    }
}
