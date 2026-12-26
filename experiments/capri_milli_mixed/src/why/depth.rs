//! The track `depth` of `experiments/capri_milli_convergence`: which parts of the network does the convergence need?
//!
//! `why depth train LABEL [OPTION VALUE]...` trains one network by the plain recipe, of any shape or with parts held at 0,
//! and writes `runs/why/depth/LABEL`; `why depth batch LIST [SECONDS]` does so for each line of a file; see `train`.
//! `why depth stages LOG...` gives the stages of recorded runs; see `stages`.
//! `why depth probe DIR UPDATE` asks where in a saved network the quotient is; see `probe`.
//! `why depth hand two|three` asks a network whose weights are written by hand; see `hand`.

mod hand;
mod parts;
mod probe;
mod stages;
mod train;

use crate::Result;

pub fn run(args: &[String]) -> Result<()> {
    let [program, rest @ ..] = args else { return Err("usage: why depth train|batch|stages|probe|hand ...".into()) };
    match program.as_str() {
        "train" => train::train(rest),
        "batch" => train::batch(rest),
        "stages" => stages::stages(rest),
        "probe" => probe::probe(rest),
        "hand" => hand::hand(rest),
        other => Err(format!("why depth: no program {other}").into()),
    }
}
