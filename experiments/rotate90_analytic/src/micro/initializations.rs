//! Paired initialization trials on square Capri-norm FFNs.

use super::{CAPRI_NORM, HEADER, Lab, Trial};
use crate::Result;
use crate::data::P;
use crate::initialization::Initialization;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::num::NonZeroU16;
use std::path::Path;

/// The seeds of the paired comparison, unless the command names others.
pub(crate) const SEEDS: [u32; 3] = [11, 17, 23];

pub(crate) fn run_initializations(
    width: usize,
    depth: NonZeroU16,
    table: &Path,
    trial: &Trial,
    seeds: &[u32],
    names: &[String],
) -> Result<()> {
    let initializations = if names.is_empty() {
        Initialization::DEFAULTS.to_vec()
    } else {
        names
            .iter()
            .map(|name| Initialization::parse(name))
            .collect::<Result<_>>()?
    };
    let mut lab = Lab::new(width, depth, width, P)?;
    if let Some(directory) = table.parent().filter(|path| !path.as_os_str().is_empty()) {
        std::fs::create_dir_all(directory)?;
    }
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(table)?,
    );
    writeln!(
        out,
        "width,depth,mask,initialization,initial_loss,nonfinite_at,{HEADER}"
    )?;
    out.flush()?;
    for init in initializations {
        for &seed in seeds {
            let weights = init.projected_weights(seed, width, usize::from(depth.get()))?;
            lab.gpu.restart(&weights)?;
            let outcome = lab.train_restarted(trial, seed, false, None)?;
            let nonfinite = outcome
                .nonfinite_at
                .map_or(String::new(), |epoch| epoch.to_string());
            writeln!(
                out,
                "{width},{depth},{},{},{:.9},{nonfinite},{},{seed},{}",
                CAPRI_NORM.0,
                init.0,
                outcome.initial_loss,
                trial.fields(),
                outcome.fields()
            )?;
            out.flush()?;
            println!(
                "{} seed {seed}: 100% at {:?}, best {}, {:.2}s",
                init.0,
                outcome.first100(),
                outcome.best().1,
                outcome.seconds
            );
        }
    }
    Ok(())
}
