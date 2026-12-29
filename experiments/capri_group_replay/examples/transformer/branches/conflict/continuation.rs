//! Change the score at round 64 while preserving the learned weights and random stream.
use super::{
    Answers, CHECKPOINTS, Method, Network, PROMPTS, Parameters, Stream, TaskFamily, map_seeds,
    reward,
};
use crate::report::{mean, paired, write_row};
use Method::{Capri, Negative, Reinforce};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

const SCHEDULES: [(Method, Method); 7] = [
    (Negative, Negative),
    (Negative, Reinforce),
    (Negative, Capri),
    (Reinforce, Negative),
    (Reinforce, Reinforce),
    (Capri, Negative),
    (Capri, Capri),
];
type Rewards = [f64; 3];

pub(super) fn schedules(seed: u64, tasks: &[Answers; PROMPTS]) -> [Rewards; SCHEDULES.len()] {
    let mut rows = [[0.0; 3]; SCHEDULES.len()];
    let mut start = None;
    for (index, (first, second)) in SCHEDULES.iter().copied().enumerate() {
        if index == 0 || first != SCHEDULES[index - 1].0 {
            let mut network = Network::new(Parameters::new(seed));
            let mut stream = Stream(seed);
            for _ in 0..CHECKPOINTS[1] {
                let draws = network.draw(tasks, &mut stream);
                network.replay(&draws, first, 8);
            }
            start = Some((network.parameters, stream.0));
        }
        let (weights, stream_state) = start.as_ref().unwrap();
        let mut network = Network::new(weights.clone());
        let mut stream = Stream(*stream_state);
        rows[index][0] = reward(&network, tasks);
        for checkpoint in 2..CHECKPOINTS.len() {
            for _ in CHECKPOINTS[checkpoint - 1]..CHECKPOINTS[checkpoint] {
                let draws = network.draw(tasks, &mut stream);
                network.replay(&draws, second, 8);
            }
            rows[index][checkpoint - 1] = reward(&network, tasks);
        }
        assert!(rows[index].iter().all(|value| value.is_finite()));
    }
    rows
}

pub fn run(directory: PathBuf, seeds: Range<u64>) -> Result<()> {
    create_dir_all(&directory)?;
    let mut records = BufWriter::new(File::create(directory.join("continuation_seeds.csv"))?);
    let mut summary = BufWriter::new(File::create(directory.join("continuation.csv"))?);
    writeln!(
        records,
        "family,first,second,seed,round_64,round_128,round_256"
    )?;
    writeln!(
        summary,
        "family,first,second,contrast,round_64,round_128,round_256"
    )?;
    for family in [
        TaskFamily::Suffix,
        TaskFamily::Fork,
        TaskFamily::Uneven,
        TaskFamily::Copy,
    ] {
        let tasks = std::array::from_fn(|prompt| Answers::new(family, prompt));
        let results = map_seeds(seeds.clone(), |seed| schedules(seed, &tasks));
        let series: Vec<Vec<Rewards>> = SCHEDULES
            .iter()
            .enumerate()
            .map(|(index, _)| results.iter().map(|rows| rows[index]).collect())
            .collect();
        for (index, (first, second)) in SCHEDULES.iter().enumerate() {
            let label = format!("{family:?},{first:?},{second:?}");
            for (seed, values) in seeds.clone().zip(&series[index]) {
                write_row(&mut records, &format!("{label},{seed}"), values)?;
            }
            write_row(
                &mut summary,
                &format!("{label},Mean"),
                &mean(&series[index]),
            )?;
            // Each mixed schedule differs from two constant ones by a single phase.
            if first != second {
                for baseline in [*first, *second] {
                    let reference = SCHEDULES
                        .iter()
                        .position(|schedule| *schedule == (baseline, baseline))
                        .unwrap();
                    let (difference, error) = paired(&series[index], &series[reference]);
                    write_row(
                        &mut summary,
                        &format!("{label},Minus{baseline:?}"),
                        &difference,
                    )?;
                    write_row(
                        &mut summary,
                        &format!("{label},ErrorAgainst{baseline:?}"),
                        &error,
                    )?;
                }
            }
        }
        records.flush()?;
        summary.flush()?;
        eprintln!("Completed {family:?} continuation");
    }
    Ok(())
}
