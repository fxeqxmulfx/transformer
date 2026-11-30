//! Encode, plan and draw with the same Capri weights.
use super::{
    Geometry, TRAIN_SIDE,
    data::{Book, CELLS, DATA_VOCAB, PATTERNS, SIDE, Series, Strip, Tile},
};
use crate::engine::{AxialYarn, Engine, Point, Result, RotaryContext, Yarn, conditioned::Call};
use std::num::NonZeroUsize;

const SUMMARY: u32 = DATA_VOCAB as u32;
const PAST: u32 = SUMMARY + 1;
const NEXT: u32 = SUMMARY + 2;
const LATENT: u32 = SUMMARY + 3;
const START: u32 = SUMMARY + 4;
const PADDING: u32 = SUMMARY + 5;
const MASK: u32 = u32::MAX;
pub const VOCAB: usize = PADDING as usize + 1;

pub fn encode_points() -> Vec<Point> {
    (0..CELLS)
        .map(|i| [(i / SIDE) as i32, (i % SIDE) as i32])
        .chain([[0, 0]])
        .collect()
}

pub fn draw_points() -> Vec<Point> {
    [[0, 0]]
        .into_iter()
        .chain((0..SIDE).map(|i| [0, i as i32]))
        .collect()
}

pub fn plan_points(side: usize, stage: usize) -> Vec<Point> {
    let tiles = side / SIDE;
    (0..tiles * tiles + stage + 1)
        .map(|i| [(i / tiles) as i32, (i % tiles) as i32])
        .collect()
}

fn pad(strip: Strip) -> Tile {
    let mut tile = [PADDING; CELLS];
    tile[..SIDE].copy_from_slice(&strip);
    tile
}

fn encoding<'a>(tiles: &[Tile], points: &'a [Point]) -> Call<'a> {
    let mut call = Call::new(points.len(), RotaryContext::Axial(points));
    for tile in tiles {
        call.tokens.extend(tile);
        call.tokens.push(SUMMARY);
    }
    call.labels.resize(call.tokens.len(), MASK);
    call
}

pub fn history(model: &mut Engine, book: &Book, points: &[Point]) -> Result<Vec<f32>> {
    encoding(&book.history_bank(), points).summary(model)
}

pub fn verify_history(model: &mut Engine, book: &Book, series: &Series) -> Result<f32> {
    let points = encode_points();
    let bank = book.history_bank();
    let dictionary = encoding(&bank, &points).summary(model)?;
    let width = model.config.width;
    let side = series.columns.len();
    let ids: Vec<_> = series
        .columns
        .iter()
        .copied()
        .cycle()
        .take(side * side)
        .collect();
    let mut error = 0.0_f32;
    for chunk in ids.chunks(model.config.max_batch) {
        let patches: Vec<_> = chunk.iter().map(|&id| bank[id]).collect();
        let encoded = encoding(&patches, &points).summary(model)?;
        for (&id, row) in chunk.iter().zip(encoded.chunks_exact(width)) {
            for (&actual, &expected) in row.iter().zip(&dictionary[id * width..(id + 1) * width]) {
                let delta = (actual - expected).abs();
                if !delta.is_finite() {
                    return Err("nonfinite summary in the history comparison".into());
                }
                error = error.max(delta);
            }
        }
    }
    if error > 1e-5 {
        return Err(format!("cached and separate patch encodings differ by {error}").into());
    }
    Ok(error)
}

fn rotary(geometry: Geometry, side: usize, points: &[Point]) -> RotaryContext<'_> {
    if side == TRAIN_SIDE {
        return match geometry {
            Geometry::Linear => RotaryContext::Linear,
            Geometry::Axial => RotaryContext::Axial(points),
        };
    }
    let positive = |n| NonZeroUsize::new(n).unwrap();
    let train = TRAIN_SIDE / SIDE;
    let tiles = side / SIDE;
    match geometry {
        Geometry::Linear => RotaryContext::Yarn(Yarn {
            training_length: positive(train * train + 2),
            temperature_coefficient: 0.1,
        }),
        Geometry::Axial => RotaryContext::AxialYarn(
            points,
            AxialYarn {
                training_extent: [positive(train + 1), positive(train)],
                document_extent: [positive(tiles + 1), positive(tiles)],
                temperature_coefficient: 0.1,
            },
        ),
    }
}

fn planning<'a>(
    geometry: Geometry,
    side: usize,
    points: &'a [Point],
    count: usize,
    latents: &[f32],
    width: usize,
) -> (Call<'a>, Vec<usize>) {
    let length = points.len();
    let slots: Vec<_> = (0..length - 1).collect();
    let mut call = Call::new(length, rotary(geometry, side, points));
    for _ in 0..count {
        call.tokens.extend(std::iter::repeat_n(PAST, length - 1));
        call.tokens.push(NEXT);
    }
    call.labels.resize(call.tokens.len(), MASK);
    call.additions = Some(call.latent_plane(&slots, latents, width));
    (call, slots)
}

fn drawing<'a>(
    strips: &[Strip],
    depth: usize,
    latent: &[f32],
    points: &'a [Point],
    width: usize,
    supervised: bool,
) -> Call<'a> {
    let length = depth + 2;
    let mut call = Call::new(length, RotaryContext::Axial(&points[..length]));
    for strip in strips {
        call.tokens.extend([LATENT, START]);
        call.tokens.extend(&strip[..depth]);
        call.labels.push(MASK);
        if supervised {
            call.labels.extend(&strip[..=depth]);
        } else {
            call.labels.extend(std::iter::repeat_n(MASK, depth + 1));
        }
    }
    call.additions = Some(call.latent_plane(&[0], latent, width));
    call
}

fn add_grad(total: &mut [f32], part: Vec<f32>) {
    for (a, b) in total.iter_mut().zip(part) {
        *a += b;
    }
}

pub fn loss_and_gradient(
    model: &mut Engine,
    book: &Book,
    cases: &[&Series],
    geometry: Geometry,
    stage: usize,
) -> Result<f64> {
    let width = model.config.width;
    let points = encode_points();
    let mut tiles = book.history_bank().to_vec();
    if stage > 0 {
        tiles.extend(book.strips.map(pad));
    }
    let enc = encoding(&tiles, &points);
    let dictionary = enc.summary(model)?;
    let ids: Vec<_> = cases
        .iter()
        .flat_map(|case| {
            let n = case.columns.len();
            case.columns
                .iter()
                .copied()
                .cycle()
                .take(n * n)
                .chain((stage > 0).then_some(PATTERNS + case.columns[0]))
        })
        .collect();
    let latents: Vec<_> = ids
        .iter()
        .flat_map(|&id| &dictionary[id * width..(id + 1) * width])
        .copied()
        .collect();
    let points = plan_points(TRAIN_SIDE, stage);
    let (planner, slots) = planning(geometry, TRAIN_SIDE, &points, cases.len(), &latents, width);
    let h = planner.summary(model)?;
    let expected: Vec<_> = cases.iter().map(|case| book.target(case, stage)).collect();
    let points = draw_points();
    let draw = drawing(&expected, SIDE - 1, &h, &points, width, true);
    let batch = draw.run(model)?;
    let loss = model.mean_loss(&draw.labels)?;
    model.backward(batch)?;
    let dh = draw.vectors(&model.work.upstream, &[0], width)?;
    let mut gradient = model.parameters.gradient.read()?;
    planner.pullback(model, &dh)?;
    let dpast = planner.vectors(&model.work.upstream, &slots, width)?;
    add_grad(&mut gradient, model.parameters.gradient.read()?);
    let mut deduplicated = vec![0.0; dictionary.len()];
    for (&id, cotangent) in ids.iter().zip(dpast.chunks_exact(width)) {
        for (a, b) in deduplicated[id * width..(id + 1) * width]
            .iter_mut()
            .zip(cotangent)
        {
            *a += b;
        }
    }
    enc.pullback(model, &deduplicated)?;
    add_grad(&mut gradient, model.parameters.gradient.read()?);
    model.parameters.gradient.write(&gradient)?;
    Ok(loss)
}

pub fn plan_latent(
    model: &mut Engine,
    geometry: Geometry,
    side: usize,
    cases: &[Series],
    stage: usize,
    dictionary: &[f32],
    feedback: &[f32],
) -> Result<Vec<f32>> {
    let width = model.config.width;
    let points = plan_points(side, stage);
    let mut latents = Vec::with_capacity(cases.len() * (points.len() - 1) * width);
    for (i, case) in cases.iter().enumerate() {
        let n = case.columns.len();
        for &id in case.columns.iter().cycle().take(n * n) {
            latents.extend_from_slice(&dictionary[id * width..(id + 1) * width]);
        }
        if stage > 0 {
            latents.extend_from_slice(&feedback[i * width..(i + 1) * width]);
        }
    }
    planning(geometry, side, &points, cases.len(), &latents, width)
        .0
        .summary(model)
}

pub fn feedback(model: &mut Engine, strips: &[Strip], points: &[Point]) -> Result<Vec<f32>> {
    let tiles: Vec<_> = strips.iter().copied().map(pad).collect();
    encoding(&tiles, points).summary(model)
}

pub fn draw(model: &mut Engine, latent: &[f32], points: &[Point]) -> Result<Vec<Strip>> {
    let width = model.config.width;
    let mut forecasts = vec![[0; SIDE]; latent.len() / width];
    for depth in 0..SIDE {
        let call = drawing(&forecasts, depth, latent, points, width, false);
        call.run(model)?;
        let logits = call.vectors(&model.logits, &[depth + 1], VOCAB)?;
        for (strip, row) in forecasts.iter_mut().zip(logits.chunks_exact(VOCAB)) {
            let best = (1..DATA_VOCAB).fold(0, |best, i| if row[i] > row[best] { i } else { best });
            strip[depth] = best as u32;
        }
    }
    Ok(forecasts)
}
