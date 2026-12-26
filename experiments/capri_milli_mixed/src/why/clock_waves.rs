//! The track `clock-waves` of `experiments/capri_milli_convergence`: which additive waves the clock
//! `F(q − s)` of a trained model is made of, when they are chosen and by what. Its notes are
//! `experiments/capri_milli_convergence/tracks/clock-waves.md`.
//!
//! - `read OUT.jsonl DIR[:UPDATE,...]...` reads the waves of the models that `recipe --save` wrote to each
//!   `DIR`, all of them or those of the updates given: see [`read`].

use crate::Result;

mod read;

pub fn run(args: &[String]) -> Result<()> {
    let [program, rest @ ..] = args else { return Err("usage: why clock-waves PROGRAM ...".into()) };
    match program.as_str() {
        "read" => read::read(rest),
        other => Err(format!("why clock-waves: no program {other}").into()),
    }
}
