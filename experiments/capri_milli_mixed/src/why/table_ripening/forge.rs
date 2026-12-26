//! Tables made by hand from those of saved models, and models trained to have them.
//!
//! A table is cut by its waves `(j, k, l)`, the frequencies along `x`, `c` and `q`, in eight blocks: which of the three are among
//! the clock's own. A block is named by those that are, `x`, `c`, `q`, `xc`, `xq`, `cq`, `xcq`, or `none`.

use super::readings::{Parts, means_of};
use super::waves::{
    CELLS, Waves, by_characters, cosine, folded, of_table, participation, rank, root_mean_square, with_characters,
};
use crate::Result;
use crate::analysis::logs;
use crate::data::Random;
use crate::drift::{CHUNK, Readings, WINDOWS, saved};
use crate::model::P;
use crate::recipe::NONE;
use crate::spectral::{TRIPLES, scored};
use std::f64::consts::TAU;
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
            None => {
                out.push(BLOCKS.iter().position(|&one| one == name).ok_or(format!("table-ripening: no block {name}"))?)
            }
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
    /// The rows of another table, each moved from the pair `(x, c)` and the candidate `q` to `(x, c + d)` and `q + d`, for the pairs trained on
    /// whose row comes from one trained on; the other pairs keep theirs. The move keeps every clock, every character of `x` and the power of every wave.
    Shift(usize, Vec<f32>, Vec<bool>),
    /// The clock's shape of the second scores is added and that of the first taken away.
    Clock(Vec<f64>, Vec<f64>),
    /// `cos (2π (w x − v q) / 97)` is added for each pair `(w, v)`, a function of `x` and `q` alone, all of them together of this root mean square.
    Quotient(Vec<(usize, usize)>, f64),
    /// The power of each character of `x` to the power `1 − strength`: with 1 all characters are alike, below 0 the strong ones gain.
    /// With a seed the characters change their gains by a draw, the control. The table keeps its size.
    Even { strength: f64, drawn: Option<u64> },
}

/// `waves` and those of `function` of `x`, `c` and `q`.
fn with(waves: &Waves, function: &dyn Fn(usize, usize, usize) -> f64) -> Waves {
    let mut field = waves.field();
    field.iter_mut().enumerate().for_each(|(at, value)| *value += function(at / (P * P), at / P % P, at % P) as f32);
    Waves::of(&field)
}

/// [`Work::Even`]. What the characters mix into the other terms of the scores is taken out.
fn evened(waves: &Waves, strength: f64, drawn: Option<u64>) -> Waves {
    let (table, log) = (waves.field(), logs());
    let powers = by_characters(&table, &log);
    // The mirror of 0 and of the character of order 2 is itself.
    let mirrors = |frequency: usize| if frequency == 0 || frequency + 1 == powers.len() { 1.0 } else { 2.0 };
    let mut gains: Vec<f64> = powers
        .iter()
        .enumerate()
        .map(|(frequency, power)| (power / mirrors(frequency)).max(1e-9).powf(-strength / 2.0))
        .collect();
    if let Some(seed) = drawn {
        Random(seed).shuffle(&mut gains);
    }
    let changed =
        Waves::of(&with_characters(&table, &gains, &log)).scaled(|j, k, l| f64::from(u8::from(of_table(j, k, l))));
    let size = |waves: &Waves| waves.powers().iter().sum::<f64>();
    let scale = (size(waves) / size(&changed)).sqrt();
    changed.scaled(|_, _, _| scale)
}

/// `table` after `work`, one after another.
pub(super) fn worked(table: &[f32], keys: &[usize], work: &[Work]) -> Vec<f32> {
    let mut waves = Waves::of(table);
    for one in work {
        waves = match one {
            Work::Take(chosen, other) => {
                let of =
                    |taken: bool| move |j, k, l| f64::from(u8::from(chosen.contains(&block(keys, j, k, l)) == taken));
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
            Work::Clock(first, second) => with(&waves, &|x, c, q| {
                let distance = (q + 2 * P - x - c) % P;
                second[distance] - first[distance]
            }),
            Work::Quotient(pairs, size) => {
                let each = size * (2.0 / pairs.len() as f64).sqrt();
                let wave = |x: usize, q: usize, &(w, v): &(usize, usize)| {
                    (TAU * ((w * x + (P - v) * q) % P) as f64 / P as f64).cos()
                };
                with(&waves, &|x, _, q| each * pairs.iter().map(|pair| wave(x, q, pair)).sum::<f64>())
            }
            Work::Shift(by, other, seen) => {
                let own = waves.field();
                let row = |pair: usize| -> Vec<f32> {
                    let (x, c) = (pair / P, pair % P);
                    let from = x * P + (c + P - by) % P;
                    let shifted = |q: usize| other[from * P + (q + P - by) % P];
                    if seen[pair] && seen[from] { (0..P).map(shifted).collect() } else { own[pair * P..][..P].to_vec() }
                };
                let moved: Vec<f32> = (0..P * P).flat_map(row).collect();
                Waves::of(&moved).scaled(|j, k, l| f64::from(u8::from(of_table(j, k, l))))
            }
            Work::Even { strength, drawn } => evened(&waves, *strength, *drawn),
        };
    }
    waves.field()
}

/// The directory and the update of `DIR:UPDATE`.
pub(super) fn model_named(name: &str) -> Result<(&Path, usize)> {
    let (dir, update) = name.rsplit_once(':').ok_or(format!("table-ripening: {name} is not DIR:UPDATE"))?;
    Ok((Path::new(dir), update.parse()?))
}

/// The table of the model saved at `DIR:UPDATE`, or of a file that `forge` wrote.
pub(super) fn table_of(name: &str) -> Result<Vec<f32>> {
    if name.ends_with(".f32") {
        return read(Path::new(name));
    }
    let (dir, update) = model_named(name)?;
    Ok(Parts::new(&means_of(dir, update, 1)?.0.scores).table)
}

fn read(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    let table: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect();
    if table.len() != CELLS {
        return Err(format!("{} holds {} numbers", path.display(), table.len()).into());
    }
    Ok(table)
}

/// `why table-ripening forge`: writes the table of `name` after `work`.
pub(super) fn forge(out: &Path, keys: &[usize], name: &str, work: &[Work]) -> Result<()> {
    let own = table_of(name)?;
    let made = worked(&own, keys, work);
    let read = |table: &[f32]| {
        (
            root_mean_square(table),
            participation(&by_characters(table, &logs())),
            [0, 1, 2].map(|axis| rank(table, axis)),
        )
    };
    println!(
        "size, characters and ranks {:.2?} from {:.2?}, cosine {:.3}",
        read(&made),
        read(&own),
        cosine(&own, &made)
    );
    let bytes: Vec<u8> = made.iter().flat_map(|value| value.to_le_bytes()).collect();
    Ok(std::fs::write(out, bytes)?)
}

/// How much of the change from the table `own` to the table `given` the table `got` has: the inner product of the two changes over the square of the one
/// asked for, their cosine, and the share of the power in the three tables, and the square asked for over that of `own`, of the waves for which `chosen` holds.
fn share_taken([own, given, got]: [&Waves; 3], chosen: &dyn Fn(usize, usize, usize) -> bool) -> [f64; 6] {
    let (mut both, mut asked, mut moved, mut powers, mut all) = (0.0, 0.0, 0.0, [0.0; 3], [0.0; 3]);
    for at in 0..CELLS {
        let of = |waves: &Waves| (waves.real[at], waves.imaginary[at]);
        let inside = chosen(at / (P * P), at / P % P, at % P);
        let three = [of(own), of(given), of(got)];
        for (which, (real, imaginary)) in three.into_iter().enumerate() {
            let power = real * real + imaginary * imaginary;
            all[which] += power;
            powers[which] += if inside { power } else { 0.0 };
        }
        if inside {
            let [first, second] = [1, 2].map(|which| (three[which].0 - three[0].0, three[which].1 - three[0].1));
            both += first.0 * second.0 + first.1 * second.1;
            asked += first.0 * first.0 + first.1 * first.1;
            moved += second.0 * second.0 + second.1 * second.1;
        }
    }
    [
        both / asked,
        both / (asked * moved).sqrt(),
        powers[0] / all[0],
        powers[1] / all[1],
        powers[2] / all[2],
        asked / all[0],
    ]
}

/// `why table-ripening taken`: [`share_taken`] by the tables of `tables` in pairs, what a refit was asked for and the model that came of it, for all waves
/// and for those at `keys` along each axis and off them.
pub(super) fn taken(keys: &[usize], own: &str, tables: &[String]) -> Result<()> {
    let own = Waves::of(&table_of(own)?);
    for pair in tables.chunks(2) {
        let (given, got) = (Waves::of(&table_of(&pair[0])?), Waves::of(&table_of(&pair[1])?));
        println!("{}: share taken, cosine of the changes, share of the power own, asked, got", pair[1]);
        let show = |name: &str, chosen: &dyn Fn(usize, usize, usize) -> bool| {
            let [taken, cosine, own, asked, got, asked_for] = share_taken([&own, &given, &got], chosen);
            // Rounding is all of a change where none was asked for.
            let taken =
                if asked_for > 1e-4 { format!("{taken:6.2} {cosine:6.2}") } else { "     -      -".to_string() };
            println!("  {name:9} {taken}  {own:.3} {asked:.3} {got:.3}");
        };
        show("all", &|_, _, _| true);
        for (axis, name) in ["x", "c", "q"].iter().enumerate() {
            show(&format!("keys of {name}"), &|j, k, l| block(keys, j, k, l) >> axis & 1 == 1);
            show(&format!("others {name}"), &|j, k, l| block(keys, j, k, l) >> axis & 1 == 0);
        }
    }
    Ok(())
}

/// Updates of a refit, and the rate of its first, which falls to 0 on a line, as in `cause refit`.
const FITTING: usize = 10_000;
const FIT_RATE: f64 = 1e-2;

/// `why table-ripening refit`: what `cause refit` does, with the table `tables[1]` in the place of the model's own, `tables[0]`; without
/// them the control, which is trained as long to give its own scores.
pub(super) fn refit(on: &Readings, update: usize, out: &Path, tables: Option<[&Path; 2]>) -> Result<()> {
    let weights = saved(on.dir, on.shape, update)?;
    let mut wanted = scored(on.cuda, &weights, on.shape, &on.table)?;
    if let Some([own, given]) = tables {
        let (own, given) = (read(own)?, read(given)?);
        for (row, &[a, b, c, _]) in wanted.chunks_mut(P).zip(&on.table) {
            let at = ((a * on.inverse[b as usize]) as usize % P * P + c as usize) * P;
            row.iter_mut()
                .zip(own[at..at + P].iter().zip(&given[at..at + P]))
                .for_each(|(sum, (own, given))| *sum += given - own);
        }
    }
    let mut recipe = on.reader_of(&weights)?.recipe;
    let mut random = Random(0x7265666974);
    let mut lacking = 0.0;
    for start in (0..FITTING).step_by(CHUNK) {
        let rows: Vec<usize> = (0..CHUNK * WINDOWS).map(|_| random.below(TRIPLES)).collect();
        let mut tokens = vec![0; 3 * rows.len()];
        for (at, &row) in rows.iter().enumerate() {
            let (slot, window) = (at / WINDOWS, at % WINDOWS);
            (0..3).for_each(|t| tokens[(3 * slot + t) * WINDOWS + window] = on.table[row][t]);
        }
        let hyper: Vec<f32> = (start + 1..=start + CHUNK)
            .flat_map(|step| {
                let (first, second) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.98f64.powi(step as i32));
                let rate = FIT_RATE * (1.0 - step as f64 / FITTING as f64);
                [1.0, (rate / first) as f32, second.sqrt() as f32]
            })
            .collect();
        recipe.load(&tokens, &vec![NONE; tokens.len()], &hyper)?;
        lacking = 0.0;
        for (slot, rows) in rows.chunks(WINDOWS).enumerate() {
            recipe.update_by(slot, |logits| {
                let mut cotangents = Vec::with_capacity(logits.len());
                for (scores, &row) in logits.chunks(P).zip(rows) {
                    let mean = scores.iter().sum::<f32>() / P as f32;
                    cotangents.extend(scores.iter().zip(&wanted[row * P..][..P]).map(|(z, want)| z - mean - want));
                }
                lacking += cotangents.iter().map(|&one| f64::from(one).powi(2)).sum::<f64>();
                cotangents.iter_mut().for_each(|one| *one /= WINDOWS as f32);
                cotangents
            })?;
        }
    }
    println!("lacking {:.3} at the end", (lacking / (CHUNK * WINDOWS * P) as f64).sqrt());
    std::fs::create_dir_all(out)?;
    std::fs::copy(on.dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = recipe.weights()?.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    Ok(std::fs::write(out.join(format!("weights-{update}.f32")), bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // The functions of `x` and `q` alone have the size asked for and are none of the table's.
        let added = worked(&own, &keys, &[Work::Quotient(vec![(3, 3), (10, 20)], 0.5)]);
        let change: Vec<f32> = added.iter().zip(&own).map(|(a, b)| a - b).collect();
        assert!((root_mean_square(&change) - 0.5).abs() < 1e-3);
        assert!((0..P).all(|c| (change[(4 * P + c) * P + 7] - change[4 * P * P + 7]).abs() < 1e-4));
        // Moved with all pairs trained on, the table keeps the power of every wave; with none it stays.
        let table = Waves::of(&own).scaled(|j, k, l| f64::from(u8::from(of_table(j, k, l)))).field();
        let moved = worked(&own, &keys, &[Work::Shift(5, table.clone(), vec![true; P * P])]);
        assert!((moved[(3 * P + 7) * P + 11] - table[(3 * P + 2) * P + 6]).abs() < 1e-5);
        let powers = [&table, &moved].map(|one| Waves::of(one).powers());
        assert!(powers[0].iter().zip(&powers[1]).all(|(a, b)| (a - b).abs() < 1e-3 * (1.0 + a)));
        let stays = worked(&table, &keys, &[Work::Shift(5, other.clone(), vec![false; P * P])]);
        assert!(stays.iter().zip(&table).all(|(a, b)| (a - b).abs() < 1e-5));
        // Evened, the characters are alike but for what goes into the other terms; drawn anew they are not.
        let log = logs();
        let peaked =
            with_characters(&own, &(0..49).map(|at| if at < 10 { 5.0 } else { 1.0 }).collect::<Vec<_>>(), &log);
        let of = |table: &[f32]| participation(&by_characters(table, &log));
        let [even, control] =
            [None, Some(3)].map(|drawn| worked(&peaked, &keys, &[Work::Even { strength: 1.0, drawn }]));
        assert!(
            of(&peaked) < 20.0 && of(&even) > 46.0 && of(&control) < 20.0,
            "{} {} {}",
            of(&peaked),
            of(&even),
            of(&control)
        );
        assert!((root_mean_square(&even) / root_mean_square(&peaked) - 1.0).abs() < 1e-3);
        // A table half way from one to another took a half everywhere, and one that went a third of the way at the keys along `q` alone took that there and nothing else.
        let waves = [&own, &other].map(|table| Waves::of(table));
        let between = |share: &dyn Fn(usize) -> f64| {
            let mut out = waves[0].clone();
            for at in 0..CELLS {
                let share = share(block(&keys, at / (P * P), at / P % P, at % P));
                out.real[at] += share * (waves[1].real[at] - waves[0].real[at]);
                out.imaginary[at] += share * (waves[1].imaginary[at] - waves[0].imaginary[at]);
            }
            out
        };
        let half = share_taken([&waves[0], &waves[1], &between(&|_| 0.5)], &|_, _, _| true);
        assert!((half[0] - 0.5).abs() < 1e-9 && (half[1] - 1.0).abs() < 1e-9 && half[2..5] == [1.0; 3]);
        let third = between(&|block| if block >> 2 & 1 == 1 { 1.0 / 3.0 } else { 0.0 });
        let of =
            |bit: usize| share_taken([&waves[0], &waves[1], &third], &|j, k, l| block(&keys, j, k, l) >> 2 & 1 == bit);
        assert!((of(1)[0] - 1.0 / 3.0).abs() < 1e-9 && of(0)[0] == 0.0 && (of(1)[2] + of(0)[2] - 1.0).abs() < 1e-9);
        // All of another table is that table.
        let all = worked(&own, &keys, &[Work::Take(blocks("all")?, other.clone())]);
        assert!(all.iter().zip(&other).all(|(a, b)| (a - b).abs() < 1e-5));
        Ok(())
    }
}
