//! The track `division-first` of `experiments/capri_milli_convergence`: does the network divide before it can add, and is the
//! division what holds it up?
//!
//! - `read` asks saved models whether `a / b` is in their states, see `reading.rs`;
//! - `train` runs the recipe with other windows, in which the quotient is given, asked for, withheld or wrong, see
//!   `training.rs`.

mod network;
mod reading;
mod shares;
mod training;

use crate::Result;

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [command, rest @ ..] if command == "read" => reading::run(rest),
        [command, rest @ ..] if command == "train" => training::run(rest),
        _ => Err("usage: why division-first read|train ...".into()),
    }
}
