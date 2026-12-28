//! Capri-Milli v5: Capri-Milli v2 with the bounded SiLU of Capri-Milli v3 between Up and Down. Each of
//! the `layers` blocks runs once, with `γ = 1/√(2 · layers)`:
//!
//! ```text
//! x ← x + γ · RMSNorm(Out · attention(x))
//! x ← x + γ · RMSNorm(Down · f(Up · x)),      f(u) = 6 tanh(u / 6) σ(u)
//! ```
//!
//! Everything else is v2's: the attention, LeRoPE, SSMax, the tied table, the first weights, AdamW and
//! the schedule. The kernels are those of `capri_milli_mixed`. The task is `q = (a / b + c) mod 97`.
//!
//! `train [--width D] [--heads H] [--feed-forward F] [--layers L] [--windows B] [--updates N]
//! [--stop-at N] [--rate R] [--decay W] [--hide-pairs K] [--seed S] [--save DIRECTORY [--save-every N]]`
//! trains on half of the 903,264 triples and scores the first 16,384 of every set each 250 updates, and
//! whole sets at the end. `--updates` is the length of the schedule, `--stop-at` ends the run inside it.
//! `--hide-pairs K` holds out every triple of `K` pairs `(a / b, c)`.
//!
//! `evaluate DIRECTORY UPDATE` scores whole sets with the weights that `--save` wrote at `UPDATE`.

use capri_milli_mixed::division::{self, Residual};

fn main() -> capri_milli_mixed::Result<()> {
    division::run(Residual::Addition)
}

#[cfg(test)]
mod tests;
