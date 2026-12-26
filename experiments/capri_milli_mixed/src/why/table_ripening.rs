//! The track `table-ripening` of `experiments/capri_milli_convergence`: what about the table of the pairs trained on changes
//! with its age, and does it set the time of the switch?
//!
//! `why table-ripening read DIR OUT.jsonl UPDATE...`: what the table of the pairs `(x, c)` is made of at each update
//! that `recipe --save DIR` wrote, a line of JSON each (`readings.rs`).
//!
//! `why table-ripening forge DIR UPDATE OUT KEYS [take BLOCKS DIR:UPDATE | powers BLOCKS DIR:UPDATE | times BLOCKS
//! FACTOR]...`: the model at `UPDATE` trained as `cause refit` does to give its own scores with its table changed, block by
//! block of its waves, `KEYS` the clock's own frequencies with commas between (`forge.rs`). Without a change it is the control.
//!
//! `why table-ripening compare KEYS DIR:UPDATE...`: the cosines of the tables of these models with each other, whole and block by
//! block, and the root mean square of each block.

mod forge;
mod readings;
mod waves;

use crate::Result;
use crate::drift::opened;
use forge::{BLOCKS, Work, block, blocks, forge, powers_of, table_of};
use kernite_cuda::Cuda;
use std::path::Path;
use waves::{CELLS, Waves, cosine};

/// The numbers of a list with commas between.
fn numbers(text: &str) -> Result<Vec<usize>> {
    Ok(text.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?)
}

fn compare(cuda: &Cuda, keys: &[usize], names: &[String]) -> Result<()> {
    let mut tables = Vec::new();
    for name in names {
        let dir = Path::new(name.rsplit_once(':').ok_or(format!("table-ripening: {name} is not DIR:UPDATE"))?.0);
        tables.push(table_of(&opened(cuda, dir, 0.0, 0.0)?.0, name)?);
    }
    let waves: Vec<Waves> = tables.iter().map(|table| Waves::of(table)).collect();
    println!("root mean squares by block: {}", BLOCKS.join(" "));
    for (name, waves) in names.iter().zip(&waves) {
        let sizes: String = powers_of(waves, keys).iter().map(|power| format!(" {:.3}", (power / CELLS as f64).sqrt())).collect();
        println!("{sizes}  {name}");
    }
    let mut parts = vec![("all", tables)];
    for (at, name) in BLOCKS.iter().enumerate() {
        let of = |waves: &Waves| waves.scaled(|j, k, l| f64::from(u8::from(block(keys, j, k, l) == at))).field();
        parts.push((name, waves.iter().map(of).collect()));
    }
    for (name, tables) in &parts {
        println!("cosines of {name}");
        for one in tables {
            println!("{}", tables.iter().map(|other| format!(" {:6.3}", cosine(one, other))).collect::<String>());
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let usage = "usage: why table-ripening read DIR OUT.jsonl UPDATE... | compare KEYS DIR:UPDATE... | \
                 forge DIR UPDATE OUT KEYS [take BLOCKS DIR:UPDATE | powers BLOCKS DIR:UPDATE | times BLOCKS FACTOR]...";
    let [mode, rest @ ..] = args else { return Err(usage.into()) };
    match (mode.as_str(), rest) {
        ("read", [dir, out, updates @ ..]) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, Path::new(dir), 0.0, 0.0)?;
            let updates = updates.iter().map(|text| text.parse()).collect::<std::result::Result<Vec<usize>, _>>()?;
            readings::read(&on, &with, &updates, Path::new(out))
        }
        ("compare", [keys, names @ ..]) if !names.is_empty() => compare(&Cuda::new()?, &numbers(keys)?, names),
        ("forge", [dir, update, out, keys, changes @ ..]) if changes.len().is_multiple_of(3) => {
            let cuda = Cuda::new()?;
            let (on, with) = opened(&cuda, Path::new(dir), 0.0, 0.0)?;
            let mut work = Vec::new();
            for change in changes.chunks(3) {
                let chosen = blocks(&change[1])?;
                work.push(match change[0].as_str() {
                    "take" => Work::Take(chosen, table_of(&on, &change[2])?),
                    "powers" => Work::Powers(chosen, table_of(&on, &change[2])?),
                    "times" => Work::Times(chosen, change[2].parse()?),
                    other => return Err(format!("table-ripening: no change {other}").into()),
                });
            }
            forge(&on, &with, update.parse()?, Path::new(out), &numbers(keys)?, &work)
        }
        _ => Err(usage.into()),
    }
}
