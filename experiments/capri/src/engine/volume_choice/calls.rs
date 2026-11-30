//! Share Capri parameters between the local PCM encoder and the 4D choice query.
use super::{
    Geometry,
    data::{AUDIO, DECIDE, EXTENT, LENGTH, Layout, SCENE, SUMMARY, Scene, VOCAB, VOXELS, WORDS},
};
use crate::engine::{AxialYarn, Engine, Point, Result, RotaryContext, conditioned::Call};
use std::num::NonZeroUsize;

const PCM_POINTS: [Point<3>; 3] = [[0, 0, 0], [0, 0, 1], [0, 0, 0]];
const MASK: u32 = u32::MAX;

fn encode(words: &[[u32; 2]; WORDS]) -> Call<'static, 3> {
    let mut call = Call::new(PCM_POINTS.len(), RotaryContext::Axial(&PCM_POINTS));
    for word in words {
        call.tokens.extend(word);
        call.tokens.push(SUMMARY);
    }
    call.labels.resize(call.tokens.len(), MASK);
    call
}

pub fn audio_book(model: &mut Engine, words: &[[u32; 2]; WORDS]) -> Result<Vec<f32>> {
    encode(words).summary(model)
}

fn plan<'a>(
    cases: &[Scene],
    layout: &Layout,
    points: &'a [Point<4>],
    geometry: Geometry,
    training: bool,
    dictionary: &[f32],
    width: usize,
) -> (Call<'a, 4>, Vec<usize>, Vec<usize>) {
    let rotary = match geometry {
        Geometry::Linear => RotaryContext::Linear,
        _ if training => RotaryContext::Axial(points),
        _ => {
            let extent = EXTENT.map(|n| NonZeroUsize::new(n).unwrap());
            RotaryContext::AxialYarn(
                points,
                AxialYarn {
                    training_extent: extent,
                    document_extent: extent,
                    temperature_coefficient: 0.1,
                },
            )
        }
    };
    let slots: Vec<_> = layout
        .order
        .iter()
        .enumerate()
        .filter_map(|(position, &role)| (role >= VOXELS).then_some(position))
        .collect();
    let mut latents = Vec::new();
    let mut ids = Vec::new();
    let mut call = Call::new(LENGTH, rotary);
    for &scene in cases {
        for &role in &layout.order {
            if role < VOXELS {
                call.tokens.push(scene.voxels[role]);
            } else {
                let id = scene.words[role - VOXELS];
                ids.push(id);
                latents.extend_from_slice(&dictionary[id * width..(id + 1) * width]);
                call.tokens.push(AUDIO);
            }
        }
        call.tokens.push(DECIDE);
        call.labels.extend([MASK; SCENE]);
        call.labels.push(scene.answer(layout.choice));
    }
    call.additions = Some(call.latent_plane(&slots, &latents, width));
    (call, slots, ids)
}

fn geometry_points(layout: &Layout, geometry: Geometry) -> [Point<4>; LENGTH] {
    let mut points = layout.points;
    if matches!(geometry, Geometry::NoLane) {
        for point in &mut points {
            point[3] = 0;
        }
    }
    points
}

pub fn loss_and_gradient(
    model: &mut Engine,
    words: &[[u32; 2]; WORDS],
    cases: &[Scene],
    layout: &Layout,
    geometry: Geometry,
) -> Result<f64> {
    let width = model.config.width;
    let enc = encode(words);
    let book = enc.summary(model)?;
    let points = geometry_points(layout, geometry);
    let (call, slots, ids) = plan(cases, layout, &points, geometry, true, &book, width);
    let batch = call.run(model)?;
    let loss = model.mean_loss(&call.labels)?;
    model.backward(batch)?;
    let mut gradient = model.parameters.gradient.read()?;
    let d_audio = call.vectors(&model.work.upstream, &slots, width)?;
    let mut grouped = vec![0.0; book.len()];
    for (&id, row) in ids.iter().zip(d_audio.chunks_exact(width)) {
        for (total, add) in grouped[id * width..(id + 1) * width].iter_mut().zip(row) {
            *total += add;
        }
    }
    enc.pullback(model, &grouped)?;
    for (total, add) in gradient.iter_mut().zip(model.parameters.gradient.read()?) {
        *total += add;
    }
    model.parameters.gradient.write(&gradient)?;
    Ok(loss)
}

pub fn logits(
    model: &mut Engine,
    book: &[f32],
    cases: &[Scene],
    layout: &Layout,
    geometry: Geometry,
) -> Result<Vec<f32>> {
    let points = geometry_points(layout, geometry);
    let width = model.config.width;
    let (call, _, _) = plan(cases, layout, &points, geometry, false, book, width);
    call.run(model)?;
    call.vectors(&model.logits, &[SCENE], VOCAB)
}
