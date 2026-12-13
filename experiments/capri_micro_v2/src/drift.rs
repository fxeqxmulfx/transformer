//! S7a of `task.md`: is the drift of the held-out margins first order along Adam's step? From the
//! checkpoint of epoch `e`, the weights move along the step Adam takes there, held fixed for the
//! `K` updates to the next checkpoint: `θ' = (1 − lr·wd)^K θ − K·lr·m̂/(√v̂ + ε)`, with `m̂` and
//! `v̂` bias-corrected at the checkpoint's step. The held-out margins at `θ'` are compared with
//! those of the next checkpoint.

use crate::Result;
use crate::data::{Row, Split};
use crate::engine::{AdamW, Engine, State};
use crate::probe::margins;

pub const HEADER: &str = "epoch,next,heldout_min,min_cell,min_actual,min_predicted,corr_all,corr_low50,\
sign_low50,faller,faller_margin,faller_predicted,faller_actual,epochs_to_zero";

/// Pearson's correlation of `x` and `y` over `cells`.
fn correlation(x: &[f64], y: &[f64], cells: &[usize]) -> f64 {
    let n = cells.len() as f64;
    let (mx, my) = (cells.iter().map(|&c| x[c]).sum::<f64>() / n, cells.iter().map(|&c| y[c]).sum::<f64>() / n);
    let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
    for &c in cells {
        let (dx, dy) = (x[c] - mx, y[c] - my);
        (xy, xx, yy) = (xy + dx * dy, xx + dx * dx, yy + dy * dy);
    }
    xy / (xx * yy).sqrt()
}

/// For each of `cells`, `a:b:label:rival:margin`, the rival being the class of the second largest
/// logit when the label leads, else of the largest.
pub fn rivals(engine: &mut Engine, cells: &[Row]) -> Result<String> {
    engine.forward(cells)?;
    let logits = engine.read_logits(cells.len())?;
    let fields: Vec<String> = cells
        .iter()
        .zip(logits.chunks(crate::data::P))
        .map(|(row, z)| {
            let label = row[2] as usize;
            let (rival, top) = z
                .iter()
                .enumerate()
                .filter(|&(q, _)| q != label)
                .fold((0, f32::NEG_INFINITY), |b, (q, &x)| if x > b.1 { (q, x) } else { b });
            format!("{}:{}:{label}:{rival}:{:.4}", row[0], row[1], z[label] - top)
        })
        .collect();
    Ok(fields.join(" "))
}

/// S7b: which weights carry the change of a cell's margin from `early` to `late`. Each group (the
/// table rows of `a`, `b`, the label and the rival, the other table rows, and `Up`, `Down` of each
/// layer) is put back alone to its `early` value in `late`, and alone moved to its `late` value in
/// `early`. Returns `group:back:forward` with the margin changes against `late` and `early`.
pub fn attribute(
    engine: &mut Engine,
    shape: crate::model::Shape,
    early: &[f32],
    late: &[f32],
    row: Row,
    rival: usize,
) -> Result<String> {
    let w = shape.width;
    let rows_of = |qs: &[usize]| qs.iter().map(|&q| q * w..(q + 1) * w).collect::<Vec<_>>();
    let (a, b, t) = (row[0] as usize, row[1] as usize, row[2] as usize);
    let named: Vec<usize> = vec![a, b, t, rival];
    let others: Vec<usize> = (0..crate::data::P).filter(|q| !named.contains(q)).collect();
    let mut groups: Vec<(String, Vec<std::ops::Range<usize>>)> = vec![
        (format!("E{a}"), rows_of(&[a])),
        (format!("E{b}"), rows_of(&[b])),
        (format!("E{t}"), rows_of(&[t])),
        (format!("E{rival}"), rows_of(&[rival])),
        ("Erest".into(), rows_of(&others)),
    ];
    for l in 0..shape.depth {
        let (up, down) = (shape.up(l)..shape.down(l), shape.down(l)..shape.down(l) + shape.hidden * w);
        groups.push((format!("up{l}"), vec![up]));
        groups.push((format!("down{l}"), vec![down]));
    }
    let mut margin = |weights: &[f32]| -> Result<f64> {
        engine.set_weights(weights)?;
        engine.forward(&[row])?;
        let z = engine.read_logits(1)?;
        Ok(f64::from(z[t] - z[rival]))
    };
    let (m_early, m_late) = (margin(early)?, margin(late)?);
    let mut fields = vec![format!("early:{m_early:.4}"), format!("late:{m_late:.4}")];
    for (name, ranges) in groups {
        let (mut back, mut forward) = (late.to_vec(), early.to_vec());
        for r in ranges {
            back[r.clone()].copy_from_slice(&early[r.clone()]);
            forward[r.clone()].copy_from_slice(&late[r]);
        }
        fields.push(format!("{name}:{:.4}:{:.4}", margin(&back)? - m_late, margin(&forward)? - m_early));
    }
    Ok(fields.join(" "))
}

fn cell(row: &Row) -> String {
    format!("{}:{}", row[0], row[1])
}

/// One row of `HEADER` for the checkpoints `state` of epoch `epoch` and `next` of `next_epoch`.
/// `min_*`: the held-out cell of least margin, its margin's change to `next` and the predicted
/// change. `corr_*`: the correlation of predicted and actual changes over all held-out cells and
/// over the 50 of least margin, and the share of those 50 where the signs agree. `faller`: the
/// held-out cell whose margin the prediction takes to zero first, at the predicted rate, in
/// `epochs_to_zero` epochs.
pub fn row(
    engine: &mut Engine,
    split: &Split,
    adamw: AdamW,
    (epoch, state): (usize, &State),
    (next_epoch, next): (usize, &State),
) -> Result<String> {
    engine.restore(state)?;
    let (_, _, before) = margins(engine, &split.heldout)?;
    let t = state.step as i32;
    let k = f64::from(next.step - state.step);
    let (bc1, bc2) = (1.0 - adamw.beta1.powi(t), 1.0 - adamw.beta2.powi(t));
    let shrink = (1.0 - adamw.rate * adamw.decay).powf(k);
    let moved: Vec<f32> = state
        .params
        .iter()
        .zip(state.moments.iter().zip(&state.variances))
        .map(|(&x, (&m, &v))| {
            let step = f64::from(m) / bc1 / ((f64::from(v) / bc2).sqrt() + adamw.epsilon);
            (shrink * f64::from(x) - k * adamw.rate * step) as f32
        })
        .collect();
    engine.set_weights(&moved)?;
    let (_, _, predicted) = margins(engine, &split.heldout)?;
    engine.set_weights(&next.params)?;
    let (_, _, after) = margins(engine, &split.heldout)?;
    let predicted: Vec<f64> = predicted.iter().zip(&before).map(|(p, b)| p - b).collect();
    let actual: Vec<f64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
    let mut order: Vec<usize> = (0..before.len()).collect();
    order.sort_by(|&i, &j| before[i].total_cmp(&before[j]));
    let low = &order[..50];
    let signs = low.iter().filter(|&&c| (predicted[c] > 0.0) == (actual[c] > 0.0)).count() as f64 / 50.0;
    let span = (next_epoch - epoch) as f64;
    let faller = (0..before.len())
        .filter(|&c| before[c] > 0.0 && predicted[c] < 0.0)
        .min_by(|&i, &j| (before[i] / -predicted[i]).total_cmp(&(before[j] / -predicted[j])));
    let faller = match faller {
        Some(c) => format!(
            "{},{:.4},{:.4},{:.4},{:.0}",
            cell(&split.heldout[c]),
            before[c],
            predicted[c],
            actual[c],
            span * before[c] / -predicted[c]
        ),
        None => "none,,,,".into(),
    };
    let m = order[0];
    Ok(format!(
        "{epoch},{next_epoch},{:.4},{},{:.4},{:.4},{:.4},{:.4},{signs:.2},{faller}",
        before[m],
        cell(&split.heldout[m]),
        actual[m],
        predicted[m],
        correlation(&predicted, &actual, &order),
        correlation(&predicted, &actual, low)
    ))
}
