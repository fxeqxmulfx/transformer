//! The track `characters` of `experiments/capri_milli_convergence`: which Dirichlet characters of the quotient
//! `x = a / b` win at the position of `b`, and what chooses them.
//!
//! - `why characters read OUT.jsonl DIR [UPDATE...]` reads saved models at the position of `b`, see [`reading`];
//! - `why characters plant FROM:UPDATE INTO FACTOR CHARACTER,... [noise SEED]` changes characters of a table, see
//!   [`planting`];
//! - `why characters story READINGS.jsonl...` prints which characters came when, `why characters compare
//!   UPDATE READINGS READINGS` how far two sets of runs have the same ones, see [`winners`].

mod passes;
mod planting;
mod reading;
mod winners;

use crate::Result;

pub fn run(args: &[String]) -> Result<()> {
    let [command, rest @ ..] = args else { return Err("usage: why characters read|plant|story|compare ...".into()) };
    match command.as_str() {
        "read" => reading::read(rest),
        "plant" => planting::plant(rest),
        "story" => winners::story(rest),
        "compare" => winners::compare(rest),
        other => Err(format!("why characters: no command {other}").into()),
    }
}
