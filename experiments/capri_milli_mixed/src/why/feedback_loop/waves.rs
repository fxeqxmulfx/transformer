//! `why feedback-loop waves DIR:UPDATE...`: every frequency of the clock of saved models, on the processor alone, to see
//! whether a clock grew at frequencies that a cut did not hold.

use super::cut::{FREQUENCIES, amplitudes, profile, turned};
use crate::Result;
use crate::analysis::{hidden_of, shape_of, weights_of};
use crate::data::{Divide, Row};
use crate::model::{Shape, rows, scores as scored, trace};
use std::path::Path;

/// Triples of a set that are read, and the threads that read them.
const SAMPLE: usize = 8192;
const THREADS: usize = 6;

/// The rows of scores of `triples`, from their answers on, in binary64 but for the last rounding.
fn scores(weights: &[f64], shape: Shape, triples: &[Row]) -> Vec<f32> {
    let table = rows(weights, shape);
    let of = |some: &[Row]| -> Vec<f32> {
        let one = |row: &Row| {
            scored(&table, &trace(weights, shape, &row[..3]).states[2 * shape.layers][2])
                .into_iter()
                .map(|value| value as f32)
                .collect::<Vec<_>>()
        };
        let answers: Vec<u32> = some.iter().map(|row| row[3]).collect();
        turned(&some.iter().flat_map(one).collect::<Vec<_>>(), &answers)
    };
    std::thread::scope(|scope| {
        let of = &of;
        let parts: Vec<_> =
            triples.chunks(triples.len().div_ceil(THREADS)).map(|some| scope.spawn(move || of(some))).collect();
        parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
    })
}

pub fn waves(models: &[String]) -> Result<()> {
    for model in models {
        let (dir, update) = model.rsplit_once(':').ok_or("why feedback-loop waves: DIR:UPDATE...")?;
        let dir = Path::new(dir);
        let (shape, seed) = shape_of(dir)?;
        let data = Divide::hiding(seed, hidden_of(dir)?);
        let weights = weights_of(dir, update.parse()?, shape)?;
        let seen = profile(&scores(&weights, shape, &data.seen[..SAMPLE]));
        let hidden = profile(&scores(&weights, shape, &data.hidden[..SAMPLE.min(data.hidden.len())]));
        let cosines: Vec<f64> = amplitudes(&seen).iter().map(|both| both[0]).collect();
        let mut order: Vec<usize> = (0..FREQUENCIES).collect();
        order.sort_by(|&a, &b| cosines[b].total_cmp(&cosines[a]));
        let middle = (cosines[order[FREQUENCIES / 2]] + cosines[order[FREQUENCIES / 2 - 1]]) / 2.0;
        let show = |at: &usize| format!("{}:{:.2} ", at + 1, cosines[*at] - middle);
        println!(
            "{model}  leads {:.2} {:.2}  middle {middle:.3}  first {} last {}",
            seen[0],
            hidden[0],
            order[..12].iter().map(show).collect::<String>(),
            order[FREQUENCIES - 3..].iter().map(show).collect::<String>()
        );
    }
    Ok(())
}
