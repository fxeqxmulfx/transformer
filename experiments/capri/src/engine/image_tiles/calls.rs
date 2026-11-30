//! Recompute the three shared-weight calls during their reverse pass.
use super::{BATCH, Image, Tile};
use crate::engine::{Engine, Point, Result, RotaryContext, conditioned::Call};

const SUMMARY: u32 = 5;
const PAST_TILE: u32 = 6;
const NEXT_TILE: u32 = 7;
const DRAW_LATENT: u32 = 8;
const PIXEL_START: u32 = 9;
pub const VOCAB: usize = 10;
const MASK: u32 = u32::MAX;

const ENCODE_POINTS: [Point; 5] = [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0]];
const DRAW_POINTS: [Point; 5] = [[0, 0], [0, 0], [0, 1], [1, 0], [1, 1]];

fn encoding(previous: &[Tile]) -> Call<'static> {
    let mut call = Call::new(ENCODE_POINTS.len(), RotaryContext::Axial(&ENCODE_POINTS));
    for square in previous {
        call.tokens.extend(square);
        call.tokens.push(SUMMARY);
    }
    call.labels.resize(call.tokens.len(), MASK);
    call
}

fn stream(
    images: &[Image],
    stage: usize,
    previous: &[f32],
    width: usize,
) -> (Call<'static>, Vec<usize>) {
    let mut call = Call::new(2 * stage + 1, RotaryContext::Linear);
    let slots: Vec<_> = (0..stage).map(|i| 2 * i).collect();
    for image in images {
        for &instruction in &image.instructions[..stage] {
            call.tokens.extend([PAST_TILE, instruction]);
        }
        call.tokens.push(NEXT_TILE);
    }
    call.labels.resize(call.tokens.len(), MASK);
    call.additions = Some(call.latent_plane(&slots, previous, width));
    (call, slots)
}

fn drawing(
    squares: &[Tile],
    depth: usize,
    latent: &[f32],
    width: usize,
    supervised: bool,
) -> Call<'static> {
    let length = depth + 2;
    let mut call = Call::new(length, RotaryContext::Axial(&DRAW_POINTS[..length]));
    for square in squares {
        call.tokens.extend([DRAW_LATENT, PIXEL_START]);
        call.tokens.extend(&square[..depth]);
        call.labels.push(MASK);
        if supervised {
            call.labels.extend(&square[..=depth]);
        } else {
            call.labels.extend(std::iter::repeat_n(MASK, depth + 1));
        }
    }
    call.additions = Some(call.latent_plane(&[0], latent, width));
    call
}

pub fn encode(model: &mut Engine, squares: &[Tile]) -> Result<Vec<f32>> {
    encoding(squares).summary(model)
}

pub fn plan(
    model: &mut Engine,
    images: &[Image],
    stage: usize,
    vectors: &[f32],
) -> Result<Vec<f32>> {
    let width = model.config.width;
    stream(images, stage, vectors, width).0.summary(model)
}

pub fn draw(model: &mut Engine, latent: &[f32]) -> Result<Vec<Tile>> {
    let width = model.config.width;
    let mut squares = vec![[0; 4]; latent.len() / width];
    for pixel in 0..4 {
        let draw = drawing(&squares, pixel, latent, width, false);
        draw.run(model)?;
        let logits = draw.vectors(&model.logits, &[draw.length - 1], VOCAB)?;
        for (square, row) in squares.iter_mut().zip(logits.chunks_exact(VOCAB)) {
            square[pixel] = u32::from(row[1] > row[0]);
        }
    }
    Ok(squares)
}

pub fn loss_and_gradient(
    model: &mut Engine,
    images: &[Image],
    stage: usize,
    reverse: bool,
) -> Result<f64> {
    debug_assert!(images.len() <= BATCH);
    let width = model.config.width;
    let past: Vec<_> = images
        .iter()
        .flat_map(|im| im.squares[..stage].iter().copied())
        .collect();
    let expected: Vec<_> = images.iter().map(|im| im.squares[stage]).collect();
    let enc = encoding(&past);
    let history = enc.summary(model)?;
    let (stream, slots) = stream(images, stage, &history, width);
    let h = stream.summary(model)?;
    let draw = drawing(&expected, 3, &h, width, true);
    let batch = draw.run(model)?;
    let loss = model.mean_loss(&draw.labels)?;
    if !reverse {
        return Ok(loss);
    }
    model.backward(batch)?;
    let dh = draw.vectors(&model.work.upstream, &[0], width)?;
    let mut gradient = model.parameters.gradient.read()?;
    stream.pullback(model, &dh)?;
    let dpast = stream.vectors(&model.work.upstream, &slots, width)?;
    for (total, part) in gradient.iter_mut().zip(model.parameters.gradient.read()?) {
        *total += part;
    }
    enc.pullback(model, &dpast)?;
    for (total, part) in gradient.iter_mut().zip(model.parameters.gradient.read()?) {
        *total += part;
    }
    model.parameters.gradient.write(&gradient)?;
    Ok(loss)
}
