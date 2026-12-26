//! Runs whose rows' waves are changed again after every report, so that the change lasts: a change made once is gone in a
//! few thousand updates.

use super::plant::{gains, scaled};
use super::read::{FREQUENCIES, INVERSES, clock_of, row_powers, windows};
use crate::analysis::shape_of;
use crate::data::{Divide, HALF, inverses};
use crate::drift::saved;
use crate::model::P;
use crate::recipe::{Recipe, Trainer};
use crate::{EVERY, Phases, Result, Run, SAMPLE, SCORE_WINDOWS, Then, asked};
use kernite_cuda::Cuda;
use std::path::Path;

/// Windows an update and passes over the seen half of the plain recipe.
const BATCH: usize = 2048;
const EPOCHS: usize = 2000;
/// The pairs `(x, c)` held out whole, and the share of them answered that ends a run.
const HIDDEN: usize = 500;
const SWITCHED: f64 = 0.5;

/// `hold CHANGE AGAIN SEED DIR:UPDATE CAP SAVED OUT`: the plain recipe of `SEED` goes on from the weights of `UPDATE`, the moments at 0, as
/// `recipe --from` does, with its rows changed by `CHANGE` (`none` or one of [`gains`]) at the start, and by the same waves times or over `AGAIN` after every
/// 250 updates, the moments kept. It ends at half of the hidden pairs or at `CAP`, saves its weights every `SAVED` updates, before
/// the change that is due there, and writes the gains to `OUT/plan.txt`. With `none` it is `recipe --from` bit for bit. With `inverse` the rows stay as they are and every denominator is
/// called by its inverse, in the same triples with the same answers, halves, hidden pairs and batches: `x` is then a product of the first two
/// tokens. Such a run ends at `CAP` alone.
pub fn hold(args: &[String]) -> Result<()> {
    let [change, again, seed, from, cap, saves, out] = args else {
        return Err("usage: hold CHANGE AGAIN SEED DIR:UPDATE CAP SAVED OUT".into());
    };
    let (dir, update) = from.rsplit_once(':').ok_or("hold: DIR:UPDATE")?;
    let (dir, update, out): (_, usize, _) = (Path::new(dir), update.parse()?, Path::new(out));
    let (again, seed, cap, saves): (f64, u64, usize, usize) =
        (again.parse()?, seed.parse()?, cap.parse()?, saves.parse()?);
    let shape = shape_of(dir)?.0;
    let mut weights = saved(dir, shape, update)?;
    let table = P * shape.width;
    let by = match change.as_str() {
        "none" | "inverse" => vec![1.0; FREQUENCIES],
        _ => gains(change, &row_powers(&weights, shape), &|| clock_of(&weights, shape, &windows()).waves())?,
    };
    let later: Vec<f64> = by.iter().map(|gain| again.powf(gain.ln().signum() * f64::from(*gain != 1.0))).collect();
    let changes = by.iter().any(|gain| *gain != 1.0);
    if changes {
        let changed = scaled(&weights[..table], shape.width, &by).0;
        weights[..table].copy_from_slice(&changed);
    }
    std::fs::create_dir_all(out)?;
    let list = |gains: &[f64]| gains.iter().map(|gain| format!("{gain:.4}")).collect::<Vec<_>>().join(" ");
    std::fs::write(out.join("plan.txt"), format!("{from} {change}, again {again}\n{}\n{}\n", list(&by), list(&later)))?;
    println!("{from} {change}, after every {EVERY} updates again {again}");
    let run = Run {
        seed,
        batch: BATCH,
        updates: (EPOCHS * HALF).div_ceil(BATCH),
        longer: 0,
        warmup: None,
        rate: 1e-2,
        decay: 1e-2,
        decay_until: usize::MAX,
        then: Then::Nothing,
        fewer: None,
        order: seed,
        from: update,
        trainer: Trainer::Fused,
    };
    let mut data = Divide::hiding(seed, HIDDEN);
    let renamed = change == "inverse";
    if renamed {
        let inverse = inverses();
        data.seen
            .iter_mut()
            .chain(&mut data.held)
            .chain(&mut data.hidden)
            .for_each(|row| row[1] = inverse[row[1] as usize]);
        assert!(data.seen.iter().chain(&data.held).all(|[a, b, c, q]| (a * b + c) % P as u32 == *q));
        std::fs::write(out.join(INVERSES), "the token at b is 1 / b\n")?;
    }
    let mut phases = Phases { first: false, learned: 1.0, switched: 0 };
    let cuda = Cuda::new()?;
    let mut model = Recipe::new(&cuda, shape, &weights, BATCH, SCORE_WINDOWS, EVERY)?.with_trainer(run.trainer);
    crate::saved_with_hidden_pairs(out, shape, seed, HIDDEN, update, &model)?;
    let mut step = update;
    while step < cap {
        let (tokens, targets, hyper) = run.windows(data.seen.len(), |i| asked(data.seen[i], false), step, EVERY);
        model.load(&tokens, &targets, &hyper)?;
        (0..EVERY).try_for_each(|j| model.update(j))?;
        step += EVERY;
        let train = model.train_loss()? / (EVERY * BATCH) as f64;
        let line = phases.scores(&mut model, &data, SAMPLE, step)?.0;
        println!("{step:6}  train {train:.4}  {line}");
        let pairs: f64 = line.split_whitespace().next_back().ok_or("hold: no report")?.parse()?;
        let done = (pairs >= SWITCHED && !renamed) || step >= cap;
        if done || (step - update).is_multiple_of(saves) {
            crate::saved_with_hidden_pairs(out, shape, seed, HIDDEN, step, &model)?;
        }
        if done {
            break;
        }
        if changes {
            let mut weights = model.weights()?;
            let changed = scaled(&weights[..table], shape.width, &later).0;
            weights[..table].copy_from_slice(&changed);
            let (first, second) = model.moments()?;
            model.resume(&weights, &first, &second)?;
        }
    }
    Ok(())
}
