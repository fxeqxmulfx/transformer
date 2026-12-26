//! The track `roads` of `experiments/capri_milli_convergence`: why have some seeds no table stage?
//!
//! `why roads classify LOG...` reads the reports of runs of `recipe --hide-pairs` and says of each by which road it
//! went, by the two rules of [`reports`], and whether the runs fall in two groups; see [`classify`].
//!
//! `why roads repeats FILE.jsonl...` says the same of the repeats of the track `foretelling`; see [`repeats`].
//!
//! `why roads train PLAN OUT SECONDS` trains the runs of a plan, each to the report where it leaves the standstill,
//! from first weights put together of several seeds, on the halves of one and the batches of others; see [`train`].
//!
//! `why roads bases DIR@N...` says whether the rows of the numbers are in waves or in characters; see [`bases`].
//!
//! `why roads losses SPLIT START...` gives the losses of weights before any update; see [`losses`].
//!
//! `why roads chance A/N B/M` is Fisher's exact test, one-sided, of `A` of `N` against `B` of `M`, and `why roads chance A B` the
//! sign test of `A` against `B`.

mod bases;
mod classify;
mod losses;
mod repeats;
mod reports;
mod statistics;
mod train;

use crate::Result;

/// Runs the program of the track that the first argument names.
pub fn run(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("bases") => bases::run(&args[1..]),
        Some("chance") => chance(&args[1..]),
        Some("classify") => classify::run(&args[1..]),
        Some("losses") => losses::run(&args[1..]),
        Some("repeats") => repeats::run(&args[1..]),
        Some("train") => train::run(&args[1..]),
        _ => {
            Err("usage: why roads classify LOG... | repeats FILE.jsonl... | train PLAN OUT SECONDS | bases DIR@N... | \
                  losses SPLIT START... | chance A/N B/M | chance A B"
                .into())
        }
    }
}

/// See the module.
fn chance(args: &[String]) -> Result<()> {
    let [first, second] = args else { return Err("usage: why roads chance A/N B/M | A B".into()) };
    let chance = match (first.split_once('/'), second.split_once('/')) {
        (Some((a, n)), Some((b, m))) => statistics::fisher(a.parse()?, n.parse()?, b.parse()?, m.parse()?),
        _ => statistics::signs(first.parse()?, second.parse()?),
    };
    println!("{chance:.5}");
    Ok(())
}
