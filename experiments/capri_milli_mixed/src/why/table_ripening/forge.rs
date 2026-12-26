//! Tables made by hand from those of saved models, and models trained to have them.
//!
//! A table is cut by its waves `(j, k, l)`, the frequencies along `x`, `c` and `q`, in eight blocks: which of the three are among
//! the clock's own. A block is named by those that are, `x`, `c`, `q`, `xc`, `xq`, `cq`, `xcq`, or `none`.

use super::readings::Parts;
use super::waves::{Waves, folded};
use crate::Result;
use crate::cause::{Edit, refit};
use crate::drift::{Readings, Training, saved};
use crate::model::P;
use std::path::Path;

/// The names of the blocks: bit 0 is `x`, bit 1 `c`, bit 2 `q`.
pub(super) const BLOCKS: [&str; 8] = ["none", "x", "c", "xc", "q", "xq", "cq", "xcq"];

/// The block of the wave `(j, k, l)` when the clock's own frequencies are `keys`.
pub(super) fn block(keys: &[usize], j: usize, k: usize, l: usize) -> usize {
    let own = |frequency: usize| usize::from(keys.contains(&folded(frequency)));
    own(j) | own(k) << 1 | own(l) << 2
}

/// The blocks of a list such as `x,xc,xcq`, `any-x` for all with `x` among them, or `all`.
pub(super) fn blocks(text: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for name in text.split(',') {
        let axis = |letter: &str| ["x", "c", "q"].iter().position(|&one| one == letter);
        match name.strip_prefix("any-").map(axis) {
            Some(Some(bit)) => out.extend((0..BLOCKS.len()).filter(|block| block >> bit & 1 == 1)),
            Some(None) => return Err(format!("table-ripening: no axis in {name}").into()),
            None if name == "all" => out.extend(0..BLOCKS.len()),
            None => out.push(BLOCKS.iter().position(|&one| one == name).ok_or(format!("table-ripening: no block {name}"))?),
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// The power of each block.
pub(super) fn powers_of(waves: &Waves, keys: &[usize]) -> [f64; 8] {
    let mut sums = [0.0; 8];
    for (at, power) in waves.powers().into_iter().enumerate() {
        sums[block(keys, at / (P * P), at / P % P, at % P)] += power;
    }
    sums
}

/// What is done to a table.
pub(super) enum Work {
    /// These blocks are taken from another table.
    Take(Vec<usize>, Vec<f32>),
    /// These blocks, each scaled to the power that it has in another table.
    Powers(Vec<usize>, Vec<f32>),
    /// These blocks times a number.
    Times(Vec<usize>, f64),
}

/// `table` after `work`, one after another.
pub(super) fn worked(table: &[f32], keys: &[usize], work: &[Work]) -> Vec<f32> {
    let mut waves = Waves::of(table);
    for one in work {
        waves = match one {
            Work::Take(chosen, other) => {
                let of = |taken: bool| move |j, k, l| f64::from(u8::from(chosen.contains(&block(keys, j, k, l)) == taken));
                let (mut own, other) = (waves.scaled(of(false)), Waves::of(other).scaled(of(true)));
                own.real.iter_mut().zip(other.real).for_each(|(own, other)| *own += other);
                own.imaginary.iter_mut().zip(other.imaginary).for_each(|(own, other)| *own += other);
                own
            }
            Work::Powers(chosen, other) => {
                let (own, other) = (powers_of(&waves, keys), powers_of(&Waves::of(other), keys));
                waves.scaled(|j, k, l| {
                    let block = block(keys, j, k, l);
                    if chosen.contains(&block) && own[block] > 0.0 { (other[block] / own[block]).sqrt() } else { 1.0 }
                })
            }
            Work::Times(chosen, factor) => {
                waves.scaled(|j, k, l| if chosen.contains(&block(keys, j, k, l)) { *factor } else { 1.0 })
            }
        };
    }
    waves.field()
}

/// The table of the model saved at `DIR:UPDATE`.
pub(super) fn table_of(on: &Readings, name: &str) -> Result<Vec<f32>> {
    let (dir, update) = name.rsplit_once(':').ok_or(format!("table-ripening: {name} is not DIR:UPDATE"))?;
    Ok(Parts::new(&on.spectrum(&saved(Path::new(dir), on.shape, update.parse()?)?)?.1).table)
}

/// `why table-ripening forge`: the model at `update` trained to have its own scores with the table after `work`.
pub(super) fn forge(on: &Readings, with: &Training, update: usize, out: &Path, keys: &[usize], work: &[Work]) -> Result<()> {
    let own = Parts::new(&on.spectrum(&saved(on.dir, on.shape, update)?)?.1).table;
    let given = worked(&own, keys, work);
    refit(on, with, update, out, &[(0, Edit::Given(given))], 0.0, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;
    use crate::why::table_ripening::waves::CELLS;

    #[test]
    fn a_table_takes_the_blocks_it_is_told_to() -> Result<()> {
        let keys = [3, 10, 20, 30, 40];
        let [own, other] = [1, 2].map(|seed| Random(seed).normals(CELLS, seed as f64));
        assert_eq!(blocks("any-x")?, [1, 3, 5, 7]);
        assert_eq!(blocks("xc,none")?, [0, 3]);
        assert!(blocks("y").is_err());
        let after = |work: Work| powers_of(&Waves::of(&worked(&own, &keys, &[work])), &keys);
        let [first, second] = [&own, &other].map(|table| powers_of(&Waves::of(table), &keys));
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-5;
        let taken = after(Work::Take(blocks("any-x")?, other.clone()));
        let scaled = after(Work::Powers(blocks("any-x")?, other.clone()));
        let times = after(Work::Times(blocks("any-x")?, 0.5));
        for block in 0..8 {
            let own = block & 1 == 1;
            assert!(close(taken[block], if own { second[block] } else { first[block] }));
            assert!(close(scaled[block], if own { second[block] } else { first[block] }));
            assert!(close(times[block], first[block] * if own { 0.25 } else { 1.0 }));
        }
        // All of another table is that table.
        let all = worked(&own, &keys, &[Work::Take(blocks("all")?, other.clone())]);
        assert!(all.iter().zip(&other).all(|(a, b)| (a - b).abs() < 1e-5));
        Ok(())
    }
}
