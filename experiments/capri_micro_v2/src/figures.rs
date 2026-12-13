//! The data of the Field Notes article “Capri-Micro divides with Dirichlet clocks”, read from a
//! `--hold` cohort directory (`runs/hold` of S13): for each seed, its hold summary, the clock, the
//! weakest held-out cell and the units at the stop checkpoint, row 0 and candidate 0 at epoch 0 and
//! at the stop (`row_zero`), and its held-out loss curve; for the first seed, four units through
//! training and its held-out cells. One JSON object, written by
//! hand: the crate has no serializer.

use crate::Result;
use crate::data::{HALF, P, Split};
use crate::decompose::{self, Parts};
use crate::engine::State;
use crate::model::Shape;
use crate::neurons;
use crate::row_zero::{self, RowZero};
use std::path::Path;

/// `log 2 / 4656`: below this mean held-out loss, every held-out cell has its label above 1/2.
pub fn certificate() -> f64 {
    std::f64::consts::LN_2 / HALF as f64
}

/// Consecutive epochs merged into inclusive runs `(first, last)`.
pub fn intervals(epochs: &[usize]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &e in epochs {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == e => *last = e,
            _ => runs.push((e, e)),
        }
    }
    runs
}

/// The most wrong answers `(epoch, wrong)` reaches within each run of epochs, inclusive.
pub fn worst(points: &[(usize, usize)], runs: &[(usize, usize)]) -> Vec<usize> {
    runs.iter()
        .map(|&(a, b)| points.iter().filter(|p| (a..=b).contains(&p.0)).map(|p| p.1).max().unwrap_or(0))
        .collect()
}

/// The first epoch with a loss below `threshold`, and the first from which every later loss is.
pub fn crossings(curve: &[(usize, f64)], threshold: f64) -> (Option<usize>, Option<usize>) {
    let first = curve.iter().find(|p| p.1 < threshold).map(|p| p.0);
    let from = curve
        .iter()
        .rposition(|p| p.1 >= threshold)
        .map_or(curve.first().map(|p| p.0), |i| curve.get(i + 1).map(|p| p.0));
    (first, from)
}

/// One row of a training curve: epoch, training and held-out answers right, held-out loss.
struct Point {
    epoch: usize,
    train: usize,
    held: usize,
    loss: f64,
}

fn read_curve(path: &Path, seed: Option<&str>) -> Result<Vec<Point>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().ok_or("empty curve")?.split(',').collect();
    let column = |name: &str| header.iter().position(|h| *h == name).ok_or(format!("no column {name}"));
    let (e, t, h, l) =
        (column("epoch")?, column("train_correct")?, column("heldout_correct")?, column("heldout_loss")?);
    let s = header.iter().position(|h| *h == "seed");
    let mut points = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        if let (Some(seed), Some(s)) = (seed, s)
            && f[s] != seed
        {
            continue;
        }
        points.push(Point { epoch: f[e].parse()?, train: f[t].parse()?, held: f[h].parse()?, loss: f[l].parse()? });
    }
    Ok(points)
}

fn list<T>(items: impl IntoIterator<Item = T>, f: impl Fn(T) -> String) -> String {
    format!("[{}]", items.into_iter().map(f).collect::<Vec<_>>().join(","))
}

/// Four decimals; adding 0 turns a −0 (an empty sum) into 0.
fn number(x: f64) -> String {
    format!("{:.4}", x + 0.0)
}

fn optional(x: Option<usize>) -> String {
    x.map_or("null".into(), |e| e.to_string())
}

/// The clock, the weakest held-out unit cell and the margins of a checkpoint, as JSON fields.
fn logits_fields(params: &[f32], shape: Shape, held: &[bool]) -> String {
    let reading = decompose::read(decompose::model_logits(params, shape), held);
    let parts = Parts::of(&reading.z);
    let amplitudes = parts.amplitudes();
    let (margin, rival) = parts.task_margin();
    let ((a, b, label, rival_class), _, _, (weakest, by)) = decompose::attribute(&reading, &reading, held);
    let (train_min, held_min) = decompose::min_margins(&reading, held);
    let lift = decompose::label_lift(&reading.z, &parts, held);
    format!(
        "\"clock\":{{\"amplitude\":{},\"phase\":{},\"margin\":{},\"rival\":{rival}}},\
         \"weakest\":{{\"a\":{a},\"b\":{b},\"label\":{label},\"rival\":{rival_class},\"margin\":{},\"parts\":{}}},\
         \"minMargin\":{{\"train\":{},\"held\":{}}},\"lift\":{{\"train\":{},\"held\":{}}}",
        list(&amplitudes, |p| number(p.0)),
        list(&amplitudes, |p| number(p.1)),
        number(margin),
        number(weakest),
        list(by, number),
        number(train_min),
        number(held_min),
        list(lift[0], number),
        list(lift[1], number),
    )
}

fn units_fields(params: &[f32], shape: Shape) -> String {
    format!("\"units\":{}", units_summary(params, shape))
}

fn units_summary(params: &[f32], shape: Shape) -> String {
    let s = neurons::summarize(&neurons::units(params, shape));
    format!(
        "{{\"conc\":{},\"sameK\":{},\"alignMedian\":{},\"alignWeighted\":{},\"frequencies\":{}}}",
        list(s.conc, number),
        number(s.same_k),
        number(s.align_median),
        number(s.align_weighted),
        list(&s.frequencies, |(k, x)| format!("[{k},{}]", number(*x))),
    )
}

fn row_zero_summary(r: &RowZero) -> String {
    format!(
        "{{\"margin\":{},\"lead\":{},\"vote\":{},\"axis\":{},\"cosine\":{},\"zeroCos\":{},\"frequencies\":{},\
         \"dimension\":{},\"share\":{},\"below\":{},\"zeroRival\":{}}}",
        number(r.margin),
        list(r.lead, number),
        list(r.vote, number),
        number(r.axis),
        number(r.cosine),
        number(r.zero_cos),
        list(&r.frequencies, |k| k.to_string()),
        r.dimension,
        number(r.share),
        number(r.below),
        r.zero_rival,
    )
}

/// Row 0 and candidate 0 at epoch 0 and at the stop.
fn row_zero_fields(start: &[f32], stop: &[f32], shape: Shape) -> String {
    format!(
        "\"rowZero\":{{\"start\":{},\"stop\":{}}}",
        row_zero_summary(&row_zero::read(start, shape)),
        row_zero_summary(&row_zero::read(stop, shape)),
    )
}

/// The held-out loss every tenth epoch and at the ends, the epochs with a wrong answer as runs,
/// and the certificate crossings, over the cohort's run and its continuation if there is one.
fn curve_fields(points: &[Point]) -> String {
    let last = points.last().map_or(0, |p| p.epoch);
    let shown: Vec<&Point> = points.iter().filter(|p| p.epoch % 10 == 0 || p.epoch == 1 || p.epoch == last).collect();
    let misses: Vec<usize> = points.iter().filter(|p| p.train < HALF || p.held < HALF).map(|p| p.epoch).collect();
    let runs = intervals(&misses);
    let wrong: Vec<(usize, usize)> = points.iter().map(|p| (p.epoch, 2 * HALF - p.train - p.held)).collect();
    let (below, stays) = crossings(&points.iter().map(|p| (p.epoch, p.loss)).collect::<Vec<_>>(), certificate());
    format!(
        "\"curve\":{{\"epochs\":{},\"heldLoss\":{},\"misses\":{},\"missWrong\":{},\"firstBelow\":{},\"belowFrom\":{}}}",
        list(&shown, |p| p.epoch.to_string()),
        list(&shown, |p| format!("{:.4e}", p.loss)),
        list(&runs, |(a, b)| format!("[{a},{b}]")),
        list(worst(&wrong, &runs), |n| n.to_string()),
        optional(below),
        optional(stays),
    )
}

/// The signals `u`, `v`, `w` of four units of the first seed at four epochs, with their readings.
fn traced_units(dir: &Path, shape: Shape, epochs: &[usize]) -> Result<String> {
    let load = |e: usize| State::load(&dir.join(format!("e{e:06}.bin")));
    let last = load(*epochs.last().ok_or("no epochs")?)?;
    let w: Vec<f64> = last.params.iter().copied().map(f64::from).collect();
    let mut strongest: Vec<(usize, f64)> =
        neurons::signals(&w, shape).iter().map(|[u, v, o]| neurons::read(u, v, o).strength).enumerate().collect();
    strongest.sort_by(|x, y| y.1.total_cmp(&x.1));
    let chosen: Vec<usize> = strongest.iter().take(4).map(|p| p.0).collect();
    let (mut signals, mut summaries) = (Vec::new(), Vec::new());
    for &e in epochs {
        let params = load(e)?.params;
        let w: Vec<f64> = params.iter().copied().map(f64::from).collect();
        signals.push(neurons::signals(&w, shape));
        summaries.push(units_summary(&params, shape));
    }
    let unit = |k: usize| {
        let readings = list(&signals, |s| {
            let [u, v, o] = &s[k];
            let n = neurons::read(u, v, o);
            format!(
                "{{\"k\":{},\"conc\":{},\"align\":{}}}",
                list(n.k, |x| x.to_string()),
                list(n.conc, number),
                number(n.align)
            )
        });
        let values = list(&signals, |s| list(&s[k], |x| list(x, |v| number(*v))));
        format!("{{\"unit\":{k},\"readings\":{readings},\"signals\":{values}}}")
    };
    Ok(format!(
        "{{\"epochs\":{},\"summaries\":[{}],\"units\":{}}}",
        list(epochs, |e| e.to_string()),
        summaries.join(","),
        list(chosen, unit)
    ))
}

/// The one checkpoint directory whose name starts with `prefix`: the trial in its name is spelled as
/// on the command line, which the summary does not keep.
fn checkpoints(dir: &Path, prefix: &str) -> Result<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)) {
            found.push(path);
        }
    }
    match found.as_slice() {
        [one] => Ok(one.clone()),
        _ => Err(format!("{} directories {prefix}* in {}", found.len(), dir.display()).into()),
    }
}

/// `figures WIDTH DEPTH HIDDEN DIR OUT.json`: the article's data from the hold cohort in `DIR`.
pub fn export(shape: Shape, dir: &Path) -> Result<String> {
    let name = format!("w{}-d{}-h{}", shape.width, shape.depth, shape.hidden);
    let summary = std::fs::read_to_string(dir.join(format!("{name}-summary.csv")))?;
    let curves = dir.join(format!("{name}-curves.csv"));
    let mut seeds = Vec::new();
    let mut first: Option<(u32, String, usize)> = None;
    for line in summary.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let seed = f[3];
        let stop: usize = f[7].parse()?;
        let ckpt = checkpoints(&dir.join("ckpt"), &format!("{name}-s{seed}-"))?;
        let split = Split::new(seed.parse()?);
        let held = decompose::held_mask(&split);
        let params = State::load(&ckpt.join(format!("e{stop:06}.bin")))?.params;
        let initial = State::load(&ckpt.join("e000000.bin"))?.params;
        let mut points = read_curve(&curves, Some(seed))?;
        let continuation = dir.join(format!("cont-s{seed}")).join("curve.csv");
        if continuation.exists() {
            points.extend(read_curve(&continuation, None)?);
        }
        seeds.push(format!(
            "{{\"seed\":{seed},\"stop\":{stop},\"firstFull\":{},\"lapsesAfter\":{},\"lastMiss\":{},\"continued\":{},{},{},{},{}}}",
            f[8],
            f[9],
            f[10],
            points.last().map_or(stop, |p| p.epoch),
            logits_fields(&params, shape, &held),
            units_fields(&params, shape),
            row_zero_fields(&initial, &params, shape),
            curve_fields(&points),
        ));
        if first.is_none() {
            first = Some((seed.parse()?, ckpt.to_string_lossy().into_owned(), stop));
        }
    }
    let (seed, ckpt, stop) = first.ok_or("no seeds in the summary")?;
    let held: String = decompose::held_mask(&Split::new(seed)).iter().map(|&h| if h { '1' } else { '0' }).collect();
    let traced = traced_units(Path::new(&ckpt), shape, &[0, 250, 2750, stop])?;
    Ok(format!(
        "{{\"modulus\":{P},\"half\":{HALF},\"certificate\":{:.6e},\"seeds\":[{}],\"traced\":{{\"seed\":{seed},{}}},\"held\":\"{held}\"}}\n",
        certificate(),
        seeds.join(","),
        &traced[1..traced.len() - 1],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misses_merge_into_runs() {
        assert_eq!(intervals(&[3, 4, 5, 9, 11, 12]), vec![(3, 5), (9, 9), (11, 12)]);
        assert!(intervals(&[]).is_empty());
        let wrong = [(3, 2), (4, 7), (5, 1), (9, 1), (11, 1), (12, 3)];
        assert_eq!(worst(&wrong, &[(3, 5), (9, 9), (11, 12)]), vec![7, 1, 3]);
    }

    #[test]
    fn crossings_find_the_first_dip_and_the_last_entry() {
        let curve = [(1, 5.0), (2, 0.5), (3, 2.0), (4, 0.4), (5, 0.3)];
        assert_eq!(crossings(&curve, 1.0), (Some(2), Some(4)));
        assert_eq!(crossings(&curve[..3], 1.0), (Some(2), None));
        assert_eq!(crossings(&[(1, 0.1)], 1.0), (Some(1), Some(1)));
        assert!((certificate() - 1.488_718e-4).abs() < 1e-9);
    }
}
