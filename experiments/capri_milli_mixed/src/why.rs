//! Why training on `(a / b + c) mod 97` ends at right answers: `why TRACK ...`, the programs of the tracks of
//! `experiments/capri_milli_convergence`, one module each.

mod basis_change;
mod batch_noise;
mod characters;
mod clock_waves;
mod composition;
mod data_size;
mod depth;
mod division_first;
mod feedback_loop;
mod foretelling;
mod roads;
mod small_model;
mod solution_price;
mod standstill;
mod symmetry;
mod table_ripening;
mod warmup;

use crate::Result;

/// Runs the program of the track that the first argument names.
pub fn why(args: &[String]) -> Result<()> {
    let [track, rest @ ..] = args else { return Err("usage: why TRACK ...".into()) };
    match track.as_str() {
        "standstill" => standstill::run(rest),
        "warmup" => warmup::run(rest),
        "division-first" => division_first::run(rest),
        "characters" => characters::run(rest),
        "table-ripening" => table_ripening::run(rest),
        "feedback-loop" => feedback_loop::run(rest),
        "roads" => roads::run(rest),
        "clock-waves" => clock_waves::run(rest),
        "composition" => composition::run(rest),
        "basis-change" => basis_change::run(rest),
        "symmetry" => symmetry::run(rest),
        "data-size" => data_size::run(rest),
        "solution-price" => solution_price::run(rest),
        "batch-noise" => batch_noise::run(rest),
        "depth" => depth::run(rest),
        "small-model" => small_model::run(rest),
        "foretelling" => foretelling::run(rest),
        other => Err(format!("why: no track {other}").into()),
    }
}
