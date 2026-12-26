//! The track `roads` of `experiments/capri_milli_convergence`: why have some seeds no table stage?
//!
//! `why roads classify LOG...` reads the reports of runs of `recipe --hide-pairs` and says of each by which road it
//! went, by the two rules of [`reports`], and whether the runs fall in two groups; see [`classify`].
//!
//! `why roads train PLAN OUT SECONDS` trains the runs of a plan, each to the report where it leaves the standstill,
//! from first weights put together of several seeds, on the halves of one and the batches of others; see [`train`].
//!
//! `why roads crossed PLAN OUT` tests what the first weights, the halves and the batches do to the road, by the
//! runs of a plan that differ in one of them alone; see [`crossed`].
//!
//! `why roads apart DIR DIR UPDATE...` says how far two runs stand apart; see [`apart`].
//!
//! `why roads bases DIR@N...` says whether the rows of the numbers are in waves or in characters; see [`bases`].

mod apart;
mod bases;
mod classify;
mod crossed;
mod reports;
mod statistics;
mod train;

use crate::Result;

/// Runs the program of the track that the first argument names.
pub fn run(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("apart") => apart::run(&args[1..]),
        Some("bases") => bases::run(&args[1..]),
        Some("classify") => classify::run(&args[1..]),
        Some("train") => train::run(&args[1..]),
        Some("crossed") => crossed::run(&args[1..]),
        _ => Err(
            "usage: why roads classify LOG... | train PLAN OUT SECONDS | crossed PLAN OUT | apart DIR DIR UPDATE... | bases DIR@N..."
                .into(),
        ),
    }
}
