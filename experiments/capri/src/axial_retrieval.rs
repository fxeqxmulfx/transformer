//! Sparse-grid value retrieval with paired coordinate permutations.
use crate::{
    Result,
    engine::{Engine, Point, Position, Shape},
    random::Random,
};
use serde_json::{Value, json};
use std::{fs, ops::Range, path::Path};

const SYMBOLS: u32 = 12;
const QUERY: u32 = SYMBOLS;
const LENGTH: usize = 4;
const BATCH: usize = 32;
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [2, 0, 1],
    [1, 2, 0],
    [2, 1, 0],
];
const VALIDATION: [(Point, Point); 2] = [([10, -12], [3, -4]), ([-10, 12], [-4, 3])];
const TEST: [(Point, Point); 4] = [
    ([13, 15], [3, 4]),
    ([15, -13], [-4, 3]),
    ([-15, 13], [4, -3]),
    ([-13, -15], [-3, -4]),
];

fn triples(residues: Range<u32>) -> Vec<[u32; 3]> {
    (0..SYMBOLS)
        .flat_map(|a| (a + 1..SYMBOLS).flat_map(move |b| (b + 1..SYMBOLS).map(move |c| [a, b, c])))
        .filter(|[a, b, c]| residues.contains(&((a + b + c) % 8)))
        .collect()
}

fn layout(query: Point, offset: Point, order: [usize; 3]) -> ([Point; LENGTH], usize) {
    let roles = [
        query,
        [query[0] + offset[0], query[1]],
        [query[0], query[1] + offset[1]],
    ];
    let [a, b, c] = order.map(|i| roles[i]);
    (
        [a, b, c, query],
        order.iter().position(|&role| role == 0).unwrap(),
    )
}

#[derive(Clone, Copy)]
enum Geometry {
    Linear,
    Axial,
    RowOnly,
    ColumnOnly,
}

impl Geometry {
    fn name(self) -> &'static str {
        match self {
            Self::Linear => "lerope",
            Self::Axial => "lerope_2d",
            Self::RowOnly => "row_only",
            Self::ColumnOnly => "column_only",
        }
    }

    fn forward(
        self,
        engine: &mut Engine,
        prompts: &Prompts,
        mut points: [Point; LENGTH],
    ) -> Result<()> {
        let batch = prompts.tokens.len() / LENGTH;
        let origin = points[LENGTH - 1];
        match self {
            Self::Linear => return engine.forward(&prompts.tokens, &prompts.labels, batch, LENGTH),
            Self::Axial => {}
            Self::RowOnly => points.iter_mut().for_each(|p| p[1] = origin[1]),
            Self::ColumnOnly => points.iter_mut().for_each(|p| p[0] = origin[0]),
        }
        engine.forward_axial(&prompts.tokens, &prompts.labels, batch, &points)
    }
}

#[derive(Default)]
struct Prompts {
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

impl Prompts {
    fn clear(&mut self) {
        self.tokens.clear();
        self.labels.clear();
    }

    fn append(&mut self, candidates: [u32; 3], target: usize) {
        self.tokens.extend(candidates);
        self.tokens.push(QUERY);
        self.labels
            .extend([u32::MAX, u32::MAX, u32::MAX, candidates[target]]);
    }
}

fn evaluate(
    engine: &mut Engine,
    geometry: Geometry,
    triples: &[[u32; 3]],
    layouts: &[(Point, Point)],
) -> Result<Value> {
    let mut prompts = Prompts::default();
    let mut correct = 0;
    let mut complete = 0;
    let mut loss = 0.0;
    for &(query, offset) in layouts {
        for chunk in triples.chunks(BATCH) {
            let mut group_correct = [0; BATCH];
            for order in ORDERS {
                let (points, target) = layout(query, offset, order);
                prompts.clear();
                for &candidates in chunk {
                    prompts.append(candidates, target);
                }
                geometry.forward(engine, &prompts, points)?;
                let rows = prompts.tokens.len();
                let predictions = engine.predictions.part(..rows).unwrap().read()?;
                let losses = engine.losses(rows)?;
                for (example, row) in (LENGTH - 1..rows).step_by(LENGTH).enumerate() {
                    group_correct[example] += usize::from(predictions[row] == prompts.labels[row]);
                    loss += f64::from(losses[row]);
                }
            }
            correct += group_correct.iter().sum::<usize>();
            complete += group_correct.iter().filter(|&&n| n == ORDERS.len()).count();
        }
    }
    let groups = triples.len() * layouts.len();
    let count = groups * ORDERS.len();
    if !loss.is_finite() {
        return Err("nonfinite axial retrieval loss".into());
    }
    Ok(json!({
        "correct": correct, "prompts": count, "complete": complete, "groups": groups,
        "mean_nll": loss / count as f64,
    }))
}

fn train(
    engine: &mut Engine,
    geometry: Geometry,
    seed: u32,
    steps: u32,
    training: &[[u32; 3]],
    validation: &[[u32; 3]],
) -> Result<()> {
    let mut rng = Random::words(&[seed, 0x41584941]);
    let mut prompts = Prompts::default();
    let mut loss = 0.0;
    let mut count = 0;
    for step in 1..=steps {
        let query = std::array::from_fn(|_| rng.below(13) as i32 - 6);
        let offset = std::array::from_fn(|_| [-4, -3, 3, 4][rng.below(4) as usize]);
        let order = ORDERS[rng.below(ORDERS.len() as u32) as usize];
        let (points, target) = layout(query, offset, order);
        prompts.clear();
        for _ in 0..BATCH {
            let mut candidates = training[rng.below(training.len() as u32) as usize];
            rng.shuffle(&mut candidates);
            prompts.append(candidates, target);
        }
        loss += if matches!(geometry, Geometry::Axial) {
            engine.update_axial(
                &prompts.tokens,
                &prompts.labels,
                BATCH,
                &points,
                step,
                steps,
            )?
        } else {
            engine.update(&prompts.tokens, &prompts.labels, BATCH, LENGTH, step, steps)?
        };
        count += 1;
        if step.is_multiple_of(250) || step == steps {
            let validation = evaluate(engine, geometry, validation, &VALIDATION)?;
            eprintln!(
                "{}",
                json!({
                    "geometry": geometry.name(), "step": step, "train_nll": loss / f64::from(count),
                    "validation": validation,
                })
            );
            loss = 0.0;
            count = 0;
        }
    }
    Ok(())
}

pub fn run(seed: u32, steps: u32, out: &Path) -> Result<()> {
    if steps == 0 {
        return Err("expected positive training updates".into());
    }
    let training = triples(0..5);
    let validation = triples(5..6);
    let test = triples(6..8);
    let shape = Shape {
        vocab: SYMBOLS as usize + 1,
        width: 32,
        heads: 1,
        layers: 1,
        max_batch: BATCH,
        max_length: LENGTH,
        ffn_width: None,
        middle_passes: 1,
    };
    fs::create_dir(out)?;
    let mut results = serde_json::Map::new();
    for geometry in [Geometry::Linear, Geometry::Axial] {
        let mut engine = Engine::with_position(shape, seed, Position::LeRope)?;
        train(&mut engine, geometry, seed, steps, &training, &validation)?;
        let score = evaluate(&mut engine, geometry, &test, &TEST)?;
        results.insert(
            geometry.name().into(),
            json!({
                "test": score, "log_frequency_offsets": engine.log_frequencies()?,
            }),
        );
        if matches!(geometry, Geometry::Axial) {
            for ablation in [Geometry::RowOnly, Geometry::ColumnOnly] {
                let score = evaluate(&mut engine, ablation, &test, &TEST)?;
                results.insert(ablation.name().into(), json!({"test": score}));
            }
        }
    }
    let result = json!({
        "seed": seed, "steps": steps, "width": shape.width, "batch": BATCH, "heads": shape.heads,
        "training_triples": training.len(), "validation_triples": validation.len(),
        "test_triples": test.len(), "test_layouts": TEST, "variants": results,
    });
    eprintln!("{result}");
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn held_out_triples_and_order_matched_targets() {
        let splits = [triples(0..5), triples(5..6), triples(6..8)];
        assert_eq!(splits.each_ref().map(Vec::len), [137, 28, 55]);
        let all = splits.iter().flatten().copied().collect::<BTreeSet<_>>();
        assert_eq!(all.len(), 220);
        let [a, b, c] = splits[2][0];
        for &(query, offset) in &TEST {
            let mut prompts = Prompts::default();
            let mut row_only = BTreeMap::<_, BTreeSet<_>>::new();
            let mut column_only = BTreeMap::<_, BTreeSet<_>>::new();
            for order in ORDERS {
                let (points, target) = layout(query, offset, order);
                assert_eq!(points[target], query);
                prompts.clear();
                prompts.append([a, b, c], target);
                assert_eq!(prompts.tokens, [a, b, c, QUERY]);
                row_only
                    .entry(points.map(|p| p[0]))
                    .or_default()
                    .insert(target);
                column_only
                    .entry(points.map(|p| p[1]))
                    .or_default()
                    .insert(target);
            }
            for collapsed in [row_only, column_only] {
                assert_eq!(collapsed.len(), 3);
                assert!(collapsed.values().all(|targets| targets.len() == 2));
            }
        }
    }
}
