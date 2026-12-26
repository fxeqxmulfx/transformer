//! The track `division-first` of `experiments/capri_milli_convergence`: does the network divide before it can add, and is the
//! division what holds it up?
//!
//! - `read` asks saved models whether `a / b` is in their states, see `reading.rs`;
//! - `train` runs the recipe with other windows, in which the quotient is given, asked for, withheld or wrong, or with the table
//!   changed, see `training.rs` and `arms.rs`;
//! - `letters` reads the characters in the rows of the table, see `letters.rs`;
//! - `exits`, `order` and `roads` make the tables of the notes from the logs and the readings, see `tables.rs`.

mod arms;
mod letters;
mod network;
mod reading;
mod readout;
mod tables;
mod training;

use crate::Result;

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [command, rest @ ..] if command == "read" => reading::run(rest),
        [command, rest @ ..] if command == "train" => training::run(rest),
        [command, rest @ ..] if command == "letters" => letters::run(rest),
        [command, rest @ ..] if command == "exits" => tables::run_exits(rest),
        [command, rest @ ..] if command == "order" => tables::run_order(rest),
        [command, rest @ ..] if command == "roads" => tables::run_roads(rest),
        _ => Err("usage: why division-first read|train|letters|exits|order|roads ...".into()),
    }
}
