//! Two autoregressive readouts on sparse 2D frames or 3D volumes over time.
use crate::{
    Result,
    engine::{AxialYarn, Engine, Point, Position, Shape},
    random::Random,
};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, path::Path};

const SYMBOLS: u32 = 9;
const QUERY: u32 = SYMBOLS;
const MASK: u32 = u32::MAX;
const BATCH: usize = 64;
const EXTENT: usize = 5;

fn partition(candidates: usize) -> [Vec<Vec<u32>>; 3] {
    let mut splits: [Vec<Vec<u32>>; 3] = std::array::from_fn(|_| Vec::new());
    for mask in 0..1_u32 << SYMBOLS {
        if mask.count_ones() as usize != candidates {
            continue;
        }
        let symbols: Vec<_> = (0..SYMBOLS).filter(|&i| mask & (1 << i) != 0).collect();
        let split = match symbols.iter().sum::<u32>() % 8 {
            0..=4 => 0,
            5 => 1,
            _ => 2,
        };
        splits[split].push(symbols);
    }
    splits
}

fn permutations(candidates: usize) -> Vec<Vec<usize>> {
    fn collect(at: usize, order: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if at == order.len() {
            out.push(order.to_vec());
        } else {
            for i in at..order.len() {
                order.swap(at, i);
                collect(at + 1, order, out);
                order.swap(at, i);
            }
        }
    }
    let mut out = Vec::new();
    collect(0, &mut (0..candidates).collect::<Vec<_>>(), &mut out);
    out
}

/// The first site is the origin. The next is displaced in time only.
/// The first output is inserted at its original site before the second query.
fn layout<const D: usize>(
    origin: Point<D>,
    delta: Point<D>,
    order: &[usize],
) -> (Vec<Point<D>>, [usize; 2]) {
    let mut roles = vec![origin; D + 1];
    for axis in 0..D {
        roles[axis + 1][axis] += delta[axis];
    }
    let points = order
        .iter()
        .map(|&i| roles[i])
        .chain([origin, origin, roles[1]])
        .collect();
    let targets = [0, 1].map(|target| order.iter().position(|&i| i == target).unwrap());
    (points, targets)
}

#[derive(Clone, Copy)]
enum Geometry<const D: usize> {
    Linear,
    Axial(AxialYarn<D>),
    Unscaled,
    Collapsed(usize, AxialYarn<D>),
}

impl<const D: usize> Geometry<D> {
    fn eval(
        self,
        engine: &mut Engine,
        tokens: &[u32],
        labels: &[u32],
        batch: usize,
        points: &[Point<D>],
    ) -> Result<Vec<u32>> {
        match self {
            Self::Linear => engine.forward(tokens, labels, batch, points.len())?,
            Self::Axial(yarn) => engine.forward_axial_yarn(tokens, labels, batch, points, yarn)?,
            Self::Unscaled => engine.forward_axial(tokens, labels, batch, points)?,
            Self::Collapsed(axis, yarn) => {
                let collapsed: Vec<_> = points
                    .iter()
                    .map(|p| {
                        let mut p = *p;
                        p[axis] = 0;
                        p
                    })
                    .collect();
                engine.forward_axial_yarn(tokens, labels, batch, &collapsed, yarn)?;
            }
        }
        let length = points.len();
        let all = engine.predictions.part(..batch * length).unwrap().read()?;
        Ok(all
            .chunks_exact(length)
            .map(|row| row[length - 1])
            .collect())
    }
}

fn yarn<const D: usize>(extension: [usize; D], coefficient: f64) -> AxialYarn<D> {
    let extent = NonZeroUsize::new(EXTENT).unwrap();
    AxialYarn {
        training_extent: [extent; D],
        document_extent: extension.map(|n| NonZeroUsize::new(n * EXTENT).unwrap()),
        temperature_coefficient: coefficient,
    }
}

#[derive(Default)]
struct Score {
    first: usize,
    second: usize,
    both: usize,
    cases: usize,
}

impl Score {
    fn record(&mut self, first: bool, second: bool) {
        self.first += usize::from(first);
        self.second += usize::from(second);
        self.both += usize::from(first && second);
        self.cases += 1;
    }

    fn json(&self) -> Value {
        json!({"first": self.first, "second": self.second, "both": self.both, "cases": self.cases})
    }
}

fn evaluate<const D: usize>(
    model: &mut Engine,
    geometry: Geometry<D>,
    examples: &[Vec<u32>],
    orders: &[Vec<usize>],
    extension: [usize; D],
) -> Result<Score> {
    let mut score = Score::default();
    let (mut tokens, mut labels) = (Vec::new(), Vec::new());
    for translation in [-13, 17] {
        let origin = std::array::from_fn(|i| translation + 2 * i as i32);
        let delta = std::array::from_fn(|i| {
            let span = [3, 4][i % 2] * extension[i] as i32;
            if i > 0 && translation < 0 {
                -span
            } else {
                span
            }
        });
        for order in orders {
            let (points, target) = layout(origin, delta, order);
            for chunk in examples.chunks(BATCH) {
                tokens.clear();
                for symbols in chunk {
                    tokens.extend(symbols);
                    tokens.push(QUERY);
                }
                labels.resize(tokens.len(), MASK);
                let first =
                    geometry.eval(model, &tokens, &labels, chunk.len(), &points[..D + 2])?;
                tokens.clear();
                for (symbols, &answer) in chunk.iter().zip(&first) {
                    tokens.extend(symbols);
                    tokens.extend([QUERY, answer, QUERY]);
                }
                labels.resize(tokens.len(), MASK);
                let second = geometry.eval(model, &tokens, &labels, chunk.len(), &points)?;
                for ((symbols, a), b) in chunk.iter().zip(first).zip(second) {
                    score.record(a == symbols[target[0]], b == symbols[target[1]]);
                }
            }
        }
    }
    Ok(score)
}

fn train<const D: usize>(
    model: &mut Engine,
    axial: bool,
    seed: u32,
    steps: u32,
    examples: &[Vec<u32>],
    validation: &[Vec<u32>],
    orders: &[Vec<usize>],
) -> Result<()> {
    let geometry = if axial {
        Geometry::Axial(yarn([1; D], 0.1))
    } else {
        Geometry::Linear
    };
    let mut rng = Random::words(&[seed, 0x56494445]);
    let (mut tokens, mut labels) = (Vec::new(), Vec::new());
    let mut symbols = vec![0; D + 1];
    let mut order: Vec<_> = (0..=D).collect();
    let (mut loss, mut count) = (0.0, 0);
    for step in 1..=steps {
        let origin: Point<D> = std::array::from_fn(|_| rng.below(13) as i32 - 6);
        let delta = std::array::from_fn(|i| {
            if i == 0 {
                3 + rng.below(2) as i32
            } else {
                [-4, -3, 3, 4][rng.below(4) as usize]
            }
        });
        rng.shuffle(&mut order);
        let (points, target) = layout(origin, delta, &order);
        tokens.clear();
        labels.clear();
        for _ in 0..BATCH {
            symbols.copy_from_slice(&examples[rng.below(examples.len() as u32) as usize]);
            rng.shuffle(&mut symbols);
            tokens.extend(&symbols);
            tokens.extend([QUERY, symbols[target[0]], QUERY]);
            labels.extend(std::iter::repeat_n(MASK, D + 1));
            labels.extend([symbols[target[0]], MASK, symbols[target[1]]]);
        }
        loss += if axial {
            model.update_axial(&tokens, &labels, BATCH, &points, step, steps)?
        } else {
            model.update(&tokens, &labels, BATCH, points.len(), step, steps)?
        };
        count += 1;
        if step.is_multiple_of(500) || step == steps {
            let score = evaluate(model, geometry, validation, orders, [1; D])?;
            eprintln!(
                "{}",
                json!({
                    "geometry": if axial {"axial"} else {"linear"},
                    "step": step, "train_nll": loss / f64::from(count), "validation": score.json(),
                })
            );
            (loss, count) = (0.0, 0);
        }
    }
    Ok(())
}

pub fn run<const D: usize>(seed: u32, steps: u32, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected positive video training updates".into());
    }
    let shape = Shape {
        vocab: SYMBOLS as usize + 1,
        width: 64,
        heads: 2,
        layers: 2,
        max_batch: BATCH,
        max_length: D + 4,
        ffn_width: None,
        middle_passes: 1,
    };
    let [training, validation, test] = partition(D + 1);
    let orders = permutations(D + 1);
    fs::create_dir(out)?;
    let mut linear = Engine::with_position(shape, seed, Position::LeRope)?;
    train::<D>(
        &mut linear,
        false,
        seed,
        steps,
        &training,
        &validation,
        &orders,
    )?;
    let linear = evaluate(&mut linear, Geometry::Linear, &test, &orders, [1; D])?;
    let mut model = Engine::with_position(shape, seed, Position::LeRope)?;
    train::<D>(
        &mut model,
        true,
        seed,
        steps,
        &training,
        &validation,
        &orders,
    )?;
    let local = yarn([1; D], 0.1);
    let axial = evaluate(&mut model, Geometry::Axial(local), &test, &orders, [1; D])?;
    let mut collapsed = Vec::new();
    for axis in 0..D {
        let score = evaluate(
            &mut model,
            Geometry::Collapsed(axis, local),
            &test,
            &orders,
            [1; D],
        )?;
        collapsed.push(score.json());
    }
    let extension: [usize; D] = std::array::from_fn(|i| [4, 2][i % 2]);
    let naive = evaluate(&mut model, Geometry::Unscaled, &test, &orders, extension)?;
    let ntk = evaluate(
        &mut model,
        Geometry::Axial(yarn(extension, 0.0)),
        &test,
        &orders,
        extension,
    )?;
    let extended = evaluate(
        &mut model,
        Geometry::Axial(yarn(extension, 0.1)),
        &test,
        &orders,
        extension,
    )?;
    let result = json!({
        "axes": D, "seed": seed, "steps": steps, "gpu": model.gpu(), "layers": shape.layers,
        "width": shape.width, "training_sets": training.len(), "validation_sets": validation.len(),
        "test_sets": test.len(), "test_orders": orders.len(), "extension": extension.to_vec(),
        "linear": linear.json(), "axial": axial.json(), "dropped_axis": collapsed,
        "stretched_naive": naive.json(), "stretched_ntk": ntk.json(), "stretched_yarn": extended.json(),
    });
    eprintln!("{result}");
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn check_video<const D: usize>(permutation_count: usize) {
        let splits = partition(D + 1);
        assert_eq!(splits.iter().flatten().collect::<BTreeSet<_>>().len(), 126);
        let orders = permutations(D + 1);
        assert_eq!(orders.len(), permutation_count);
        assert_eq!(
            orders.iter().collect::<BTreeSet<_>>().len(),
            permutation_count
        );
        let origin = [0; D];
        let delta = [3; D];
        for order in orders {
            let (points, targets) = layout(origin, delta, &order);
            assert_eq!(points[targets[0]], points[D + 1]);
            assert_eq!(points[targets[1]], points[D + 3]);
            assert_eq!(points[D + 2], points[D + 1]);
            assert!(points[D + 3][0] > points[D + 1][0]);
            assert_eq!(points[D + 3][1..], points[D + 1][1..]);
            for axis in 0..D {
                let swapped = order
                    .iter()
                    .map(|&role| {
                        if role == 0 {
                            axis + 1
                        } else if role == axis + 1 {
                            0
                        } else {
                            role
                        }
                    })
                    .collect::<Vec<_>>();
                let (alternative, target) = layout(origin, delta, &swapped);
                assert_ne!(targets[0], target[0]);
                for (mut a, mut b) in points.iter().copied().zip(alternative) {
                    a[axis] = 0;
                    b[axis] = 0;
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn both_video_tasks_advance_time_and_require_every_coordinate() {
        check_video::<3>(24);
        check_video::<4>(120);
    }
}
