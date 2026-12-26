//! The track `table-ripening` of `experiments/capri_milli_convergence`: what about the table of the pairs trained on changes
//! with its age, and does it set the time of the switch? All but `refit` runs on the processor.
//!
//! `why table-ripening read DIR OUT.jsonl STEP UPDATE...`: what the table of the pairs `(x, c)` is made of at each update
//! that `recipe --save DIR` wrote, and the units and the stream at `c` beside it, a line of JSON each (`readings.rs`). The
//! means are over every `STEP`-th denominator.
//!
//! `why table-ripening compare KEYS TABLE...`: the cosines of these tables with each other, whole and block by block of their waves
//! (`forge.rs`), and the root mean square of each block. `KEYS` are the clock's own frequencies, with commas between, and a `TABLE` is
//! `DIR:UPDATE` or a file that `forge` wrote.
//!
//! `why table-ripening forge OUT.f32 KEYS TABLE [take BLOCKS TABLE | powers BLOCKS TABLE | times BLOCKS FACTOR |
//! even STRENGTH SEED | clock DIR:UPDATE DIR:UPDATE | quotient W:V,W:V... SIZE | shift D@DIR TABLE]...`: writes the first table after these changes,
//! one after another. `clock` adds the second model's shape of the clock and takes the first's away, and `quotient` adds waves of `x` and `q` alone:
//! what `refit` then asks for beside the table.
//! `shift` takes the rows of the second table, moved from `(x, c, q)` to `(x, c + D, q + D)`, on the pairs that the run in `DIR` trains on.
//!
//! `why table-ripening refit DIR UPDATE OUT [OWN.f32 GIVEN.f32]`: the model at `UPDATE` trained as `cause refit` does to give its own scores
//! with the table of the second file in the place of that of the first, its own; without files, the control.
//!
//! `why table-ripening graft OUT DIR:UPDATE DIR:UPDATE GROUP,GROUP...`: the first model with these groups of weights of the second, in the
//! directory `OUT` under the first's update.
//!
//! `why table-ripening weights DIR:UPDATE...`: the cosines of the weights of these models, group by group, the way from the first to
//! each other one, and the cosines of the units of the first two.
//!
//! `why table-ripening foretell UPDATE KNOWN [READ.jsonl TRAIN.log]...`: the rank correlation of each reading at `UPDATE` with the wait from there to
//! the switch, over the runs with `KNOWN` of the pairs trained on right by then (`foretell.rs`).
//!
//! `why table-ripening course SPAN [READ.jsonl TRAIN.log]...`: how the readings of the table move over `SPAN` updates, in the runs that switch and in those that
//! keep a table and do not (`course.rs`).
//!
//! `why table-ripening settled READ.jsonl TRAIN.log EARLY [AFTER.jsonl RUN.log START]...`: of models of one seed changed by hand at `START` and read some updates on, the wait that the clock's
//! share there foretells by the pace of the untouched run, and the true one.
//!
//! `why table-ripening taken KEYS OWN [GIVEN MODEL]...`: of the change from the table `OWN` to `GIVEN` how much the table of `MODEL` has, whole and at `KEYS`: whether a
//! refit did what it was asked for.
//!
//! `why table-ripening sway OUT DIR:UPDATE STATE FACTOR W,W... GROUP,GROUP...`: the model with what these groups write along the directions of the waves
//! `W` of `x` in the state `STATE` of the stream at `c`, 0 to 8, times `FACTOR` (`sway.rs`).
//!
//! `why table-ripening rows OUT DIR:UPDATE FACTOR W,W...`: the model with the waves `W` along the number of its table of 97 rows times `FACTOR`.
//!
//! `why table-ripening voice OUT DIR:UPDATE LAYER GAIN W,W...`: the model whose FFN of block `LAYER` writes the waves `W` of `x` at `c` larger by `GAIN` times what it writes,
//! by a change of Down alone; −1 takes them away.
//!
//! `why table-ripening sizes DIR:UPDATE...`: the root mean square of the rows and of Q, K, V, Out, Up and Down of each block.
//!
//! `why table-ripening blend OUT BASE FACTOR TO FROM PART,PART...`: the model `BASE` with `FACTOR` times the way from the model `FROM` to `TO` added in these parts, each a group,
//! `upL` or `downL`, behind `half0-` or `half1-` one half of the units (`blend.rs`). `average OUT DIR:UPDATE...`: the mean of the weights of these models.
//!
//! `why table-ripening roads DIR UPDATE UPDATE UPDATE KEYS`: of the two steps between these models of a run how much lies in, and how steady it is in, the directions of the stream that hold `c` at the
//! clock's frequencies, `x`, the rest of `c`, and nothing of these (`roads.rs`).

mod blend;
mod course;
mod decode;
mod foretell;
mod forge;
mod forward;
mod holders;
mod readings;
mod roads;
mod sway;
mod waves;
mod weights;

use crate::Result;
use crate::drift::opened;
use crate::model::P;
use forge::{BLOCKS, Work, block, blocks, forge, model_named, powers_of, refit, table_of, taken};
use kernite_cuda::Cuda;
use readings::{Parts, means_of};
use std::path::Path;
use waves::{CELLS, Waves, cosine};

/// The numbers of a list.
fn numbers<'a>(texts: impl Iterator<Item = &'a str>) -> Result<Vec<usize>> {
    Ok(texts.map(str::parse).collect::<std::result::Result<_, _>>()?)
}

fn compare(keys: &[usize], names: &[String]) -> Result<()> {
    let tables = names.iter().map(|name| table_of(name)).collect::<Result<Vec<_>>>()?;
    let waves: Vec<Waves> = tables.iter().map(|table| Waves::of(table)).collect();
    println!("root mean squares by block: {}", BLOCKS.join(" "));
    for (name, waves) in names.iter().zip(&waves) {
        let sizes: String =
            powers_of(waves, keys).iter().map(|power| format!(" {:.3}", (power / CELLS as f64).sqrt())).collect();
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
    let usage = "usage: why table-ripening read DIR OUT.jsonl STEP UPDATE... | compare KEYS TABLE... | \
                 forge OUT.f32 KEYS TABLE [take BLOCKS TABLE | powers BLOCKS TABLE | times BLOCKS FACTOR | even STRENGTH SEED | clock MODEL MODEL | \
                 quotient W:V,W:V... SIZE | shift D@DIR TABLE]... | \
                 refit DIR UPDATE OUT [OWN.f32 GIVEN.f32] | weights DIR:UPDATE... | \
                 graft OUT DIR:UPDATE DIR:UPDATE GROUP,GROUP... | \
                 foretell UPDATE KNOWN [READ.jsonl TRAIN.log]... | \
                 course SPAN [READ.jsonl TRAIN.log]... | settled READ.jsonl TRAIN.log EARLY [AFTER.jsonl RUN.log START]... | taken KEYS OWN [GIVEN MODEL]... | \
                 sway OUT DIR:UPDATE STATE FACTOR W,W... GROUP,GROUP... | rows OUT DIR:UPDATE FACTOR W,W... | \
                 voice OUT DIR:UPDATE LAYER GAIN W,W... | sizes DIR:UPDATE... | \
                 blend OUT BASE FACTOR TO FROM PART,PART... | average OUT DIR:UPDATE... | \
                 roads DIR UPDATE UPDATE UPDATE KEYS";
    let [mode, rest @ ..] = args else { return Err(usage.into()) };
    match (mode.as_str(), rest) {
        ("read", [dir, out, step, updates @ ..]) => {
            readings::read(Path::new(dir), step.parse()?, &numbers(updates.iter().map(String::as_str))?, Path::new(out))
        }
        ("compare", [keys, names @ ..]) if !names.is_empty() => compare(&numbers(keys.split(','))?, names),
        ("forge", [out, keys, name, changes @ ..]) if changes.len().is_multiple_of(3) => {
            let mut work = Vec::new();
            for change in changes.chunks(3) {
                work.push(match change[0].as_str() {
                    "take" => Work::Take(blocks(&change[1])?, table_of(&change[2])?),
                    "powers" => Work::Powers(blocks(&change[1])?, table_of(&change[2])?),
                    "times" => Work::Times(blocks(&change[1])?, change[2].parse()?),
                    "clock" => {
                        let shape = |name: &str| -> Result<Vec<f64>> {
                            let (dir, update) = model_named(name)?;
                            Ok(Parts::new(&means_of(dir, update, 1)?.0.scores).shape)
                        };
                        Work::Clock(shape(&change[1])?, shape(&change[2])?)
                    }
                    "shift" => {
                        // D: the pairs trained on are those of the run in DIR.
                        let (by, run) = change[1].split_once('@').ok_or("table-ripening: shift takes D@DIR")?;
                        Work::Shift(
                            by.parse::<usize>()? % P,
                            table_of(&change[2])?,
                            readings::trained_pairs(Path::new(run))?,
                        )
                    }
                    "quotient" => {
                        let pair = |text: &str| -> Result<(usize, usize)> {
                            let (one, other) =
                                text.split_once(':').ok_or("table-ripening: quotient takes W:V,W:V...")?;
                            Ok((one.parse()?, other.parse()?))
                        };
                        Work::Quotient(change[1].split(',').map(pair).collect::<Result<_>>()?, change[2].parse()?)
                    }
                    "even" => Work::Even {
                        strength: change[1].parse()?,
                        drawn: Some(change[2].parse()?).filter(|&seed| seed > 0),
                    },
                    other => return Err(format!("table-ripening: no change {other}").into()),
                });
            }
            forge(Path::new(out), &numbers(keys.split(','))?, name, &work)
        }
        ("refit", [dir, update, out, tables @ ..]) => {
            let tables = match tables {
                [] => None,
                [own, given] => Some([Path::new(own), Path::new(given)]),
                _ => return Err(usage.into()),
            };
            let cuda = Cuda::new()?;
            let on = opened(&cuda, Path::new(dir), 0.0, 0.0)?.0;
            refit(&on, update.parse()?, Path::new(out), tables)
        }
        ("graft", [out, stock, scion, names]) => weights::graft(Path::new(out), stock, scion, names),
        ("sway", [out, model, state, factor, frequencies, groups]) => sway::sway(
            Path::new(out),
            model,
            state.parse()?,
            factor.parse()?,
            &numbers(frequencies.split(','))?,
            groups,
        ),
        ("rows", [out, model, factor, frequencies]) => {
            sway::rows(Path::new(out), model, factor.parse()?, &numbers(frequencies.split(','))?)
        }
        ("voice", [out, model, layer, gain, frequencies]) => {
            sway::voice(Path::new(out), model, layer.parse()?, gain.parse()?, &numbers(frequencies.split(','))?)
        }
        ("sizes", names) => weights::sizes(names),
        ("blend", [out, base, factor, to, from, parts]) => {
            blend::blend(Path::new(out), base, factor.parse()?, to, from, parts)
        }
        ("average", [out, names @ ..]) if !names.is_empty() => blend::average(Path::new(out), names),
        ("roads", [dir, first, second, third, keys]) => {
            roads::roads(Path::new(dir), [first.parse()?, second.parse()?, third.parse()?], &numbers(keys.split(','))?)
        }
        ("foretell", [update, known, pairs @ ..]) if pairs.len().is_multiple_of(2) => {
            foretell::foretell(update.parse()?, known.parse()?, pairs)
        }
        ("course", [span, pairs @ ..]) if !pairs.is_empty() && pairs.len().is_multiple_of(2) => {
            course::course(span.parse()?, pairs)
        }
        ("settled", [readings, log, early, changed @ ..]) if !changed.is_empty() && changed.len().is_multiple_of(3) => {
            course::settled(readings, log, early.parse()?, changed)
        }
        ("taken", [keys, own, tables @ ..]) if !tables.is_empty() && tables.len().is_multiple_of(2) => {
            taken(&numbers(keys.split(','))?, own, tables)
        }
        ("weights", names) if names.len() > 1 => weights::weights(names),
        _ => Err(usage.into()),
    }
}
