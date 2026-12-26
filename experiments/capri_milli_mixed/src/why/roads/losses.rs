//! `why roads losses SPLIT START...`: the mean loss and the share right of weights on 2,048 triples each of the seen half
//! of `SPLIT`, of the held-out ones of the pairs `(x, c)` that training sees and of the hidden pairs, before any update.
//! `START` is as in a plan of [`super::train`]. On the processor, by the reference forward pass, so that the size of a
//! shake can be chosen before a run.

use crate::Result;
use crate::data::{Divide, Row};
use crate::model::{Shape, rows, scores, trace};

const COUNT: usize = 2048;
const HIDDEN: usize = 500;

/// The mean cross-entropy and the share right of `asked`.
fn answered(weights: &[f64], shape: Shape, asked: &[Row]) -> (f64, f64) {
    let table = rows(weights, shape);
    let one = |&[a, b, c, answer]: &Row| -> (f64, f64) {
        let state = trace(weights, shape, &[a, b, c]).states[2 * shape.layers][2].clone();
        let scores = scores(&table, &state);
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mine = scores[answer as usize];
        (
            top - mine + scores.iter().map(|score| (score - top).exp()).sum::<f64>().ln(),
            f64::from(u8::from(mine == top)),
        )
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(6);
    let parts: Vec<(f64, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = asked
            .chunks(asked.len().div_ceil(threads))
            .map(|part| {
                scope.spawn(move || part.iter().map(one).fold((0.0, 0.0), |sum, one| (sum.0 + one.0, sum.1 + one.1)))
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("a thread of the losses")).collect()
    });
    let count = asked.len() as f64;
    (parts.iter().map(|part| part.0).sum::<f64>() / count, parts.iter().map(|part| part.1).sum::<f64>() / count)
}

pub fn run(args: &[String]) -> Result<()> {
    let [split, starts @ ..] = args else { return Err("usage: why roads losses SPLIT START...".into()) };
    let (shape, data) = (Shape::new(128, 4, 128, 4).check()?, Divide::hiding(split.parse()?, HIDDEN));
    println!("| weights | seen: loss, right | held out: loss, right | hidden pairs: loss, right |");
    println!("| --- | ---: | ---: | ---: |");
    for start in starts {
        let weights: Vec<f64> = super::train::start(start, shape)?.0.into_iter().map(f64::from).collect();
        let cells = [&data.seen, &data.held, &data.hidden].map(|asked| {
            let (loss, right) = answered(&weights, shape, &asked[..COUNT]);
            format!("{loss:.3}, {:.1}%", 100.0 * right)
        });
        println!("| {start} | {} |", cells.join(" | "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial;

    /// The loss is that of the reference, and first weights know nothing.
    #[test]
    fn the_losses_are_those_of_the_reference() {
        let shape = Shape::new(128, 4, 128, 4);
        let weights: Vec<f64> = initial(3, shape).into_iter().map(f64::from).collect();
        let asked = &Divide::hiding(3, HIDDEN).seen[..64];
        let (loss, right) = answered(&weights, shape, asked);
        assert!((loss - crate::model::loss(&weights, shape, asked)).abs() < 1e-9 && right < 0.2);
    }
}
