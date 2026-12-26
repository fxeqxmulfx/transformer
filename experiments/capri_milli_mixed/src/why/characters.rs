//! The track `characters` of `experiments/capri_milli_convergence`: which Dirichlet characters of the quotient
//! `x = a / b` win, at the position of `b` and at that of `c`, and what chooses them.
//!
//! - `why characters read OUT.jsonl DIR [UPDATE...]` reads saved models, see [`reading`];
//! - `why characters plant FROM:UPDATE INTO FACTOR CHARACTER,... [noise|shuffled SEED]` changes characters of a table, see
//!   [`planting`];
//! - `why characters story|census|roads|compare ...` prints which characters came when, what the first ones of an arm have in
//!   common, which part of the network holds `x`, and how far two arms have the same characters, see [`winners`];
//! - `why characters needs first|UPDATE DIR...` says which of the answers need what `b` knows of the quotient, see [`needs`].

mod needs;
mod passes;
mod planting;
mod reading;
mod winners;

use crate::Result;

pub fn run(args: &[String]) -> Result<()> {
    let [command, rest @ ..] = args else {
        return Err("usage: why characters read|plant|needs|story|census|roads|compare ...".into());
    };
    match command.as_str() {
        "read" => reading::read(rest),
        "plant" => planting::plant(rest),
        "needs" => needs::print(rest),
        "story" => winners::story(rest),
        "census" => winners::census(rest),
        "roads" => winners::roads(rest),
        "compare" => winners::compare(rest),
        other => Err(format!("why characters: no command {other}").into()),
    }
}
