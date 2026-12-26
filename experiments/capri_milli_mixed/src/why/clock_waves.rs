//! The track `clock-waves` of `experiments/capri_milli_convergence`: which additive waves the clock
//! `F(q − s)` of a trained model is made of, when they are chosen and by what. Its notes are
//! `experiments/capri_milli_convergence/tracks/clock-waves.md`.
//!
//! - `read OUT.jsonl DIR[:UPDATE,...]...` reads the waves of the models that `recipe --save` wrote to each
//!   `DIR`, all of them or those of the updates given: see [`read`].
//! - `census READINGS.jsonl...` counts the winners over the seeds: see [`census`].
//! - `course READINGS.jsonl...` follows the waves of each run: see [`course`](census::course).
//! - `memory READINGS.jsonl...` compares the rows with the first ones: see [`memory`](census::memory).
//! - `company READINGS.jsonl...` asks whether the waves that lose at the switch stand in more sums: see [`company`].
//! - `race FACTORS DECAY READINGS.jsonl...` runs a model of the waves alone through the switch: see [`race`].
//! - `plant DIR:UPDATE OUT ...` changes the waves of the rows of a model, for `recipe --from`: see [`plant`].
//! - `outcome STARTS READINGS.jsonl...` says what became of the changed waves: see [`outcome`](census::outcome).
//! - `forks STARTS CONTROL READINGS.jsonl...` compares runs that go on from one model: see [`forks`].

use crate::Result;

mod census;
mod company;
mod forks;
mod forward;
mod plant;
mod race;
mod read;

pub fn run(args: &[String]) -> Result<()> {
    let [program, rest @ ..] = args else { return Err("usage: why clock-waves PROGRAM ...".into()) };
    match program.as_str() {
        "read" => read::read(rest),
        "census" => census::census(rest),
        "memory" => census::memory(rest),
        "company" => company::company(rest),
        "race" => race::race(rest),
        "outcome" => census::outcome(rest),
        "forks" => forks::forks(rest),
        "course" => census::course(rest),
        "plant" => plant::plant(rest),
        other => Err(format!("why clock-waves: no program {other}").into()),
    }
}
