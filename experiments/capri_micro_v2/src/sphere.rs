//! S7f of `task.md`: the normalized groups on their spheres. The table sees each row of `E` and
//! each `Down_l` only through its direction, by `RMSNorm` of the row and of the block's output (up
//! to `RMS_EPS = 1e-5` against mean squares near `1/width`). So each is a point on a sphere whose
//! radius the table ignores: a unit. Each `Up_l` is a unit too, as a control the table does see
//! whole. Per window the replay follows each unit's radius `ρ_t = ‖θ_t‖` and its updates `s_t`,
//! with `s_⊥` the part of `s_t` across `θ_t`:
//! - the growth `ρ_N − ρ_0`, its first-order part `Σ s_t·θ_t/ρ_t` and the centrifugal estimate
//!   `Σ ‖s_⊥‖²/(2ρ_t)` of the rest;
//! - the angular path `Σ ‖s_⊥‖/ρ_t` and the angular swing about the center,
//!   `√((mean ρ)² − ‖θ̄‖²)/mean ρ`.
//!
//! Between consecutive centers it gives the angle the center's direction turns, `‖Δθ̄_⊥‖/‖θ̄‖`,
//! the angle the center model's step would turn it, and the cosine of the two steps across `θ̄`.
//! A group's line takes means of the scalars over its units, root mean squares of the angles, and
//! the cosine pooled over its units.

use crate::model::Shape;
use std::ops::Range;

/// The units and the group of each: the rows of `E` form group `E`, each matrix its own.
pub struct Units {
    ranges: Vec<Range<usize>>,
    group: Vec<usize>,
    names: Vec<String>,
}

impl Units {
    pub fn new(shape: Shape) -> Self {
        let w = shape.width;
        let mut units = Units { ranges: Vec::new(), group: Vec::new(), names: vec!["E".into()] };
        for q in 0..crate::data::P {
            units.ranges.push(q * w..(q + 1) * w);
            units.group.push(0);
        }
        for l in 0..shape.depth {
            let down = shape.down(l);
            for (name, range) in
                [(format!("up{l}"), shape.up(l)..down), (format!("down{l}"), down..down + shape.hidden * w)]
            {
                units.group.push(units.names.len());
                units.names.push(name);
                units.ranges.push(range);
            }
        }
        units
    }

    pub fn header(&self) -> String {
        let fields = ["rho", "growth", "first", "centrifugal", "swing", "path", "net", "predicted", "cos"];
        let names: Vec<String> =
            self.names.iter().flat_map(|g| fields.iter().map(move |f| format!("{g}_{f}"))).collect();
        format!("epoch,{}", names.join(","))
    }
}

/// One unit over one window.
#[derive(Clone, Default)]
struct Track {
    start: f64,
    end: f64,
    radii: f64,
    first: f64,
    centrifugal: f64,
    path: f64,
}

/// The units over one window.
pub struct Tracker {
    tracks: Vec<Track>,
    steps: usize,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Tracker {
    pub fn new(units: &Units) -> Self {
        Self { tracks: vec![Track::default(); units.ranges.len()], steps: 0 }
    }

    /// One update, from the weights `before` to `after`.
    pub fn step(&mut self, units: &Units, before: &[f32], after: &[f32]) {
        for (track, range) in self.tracks.iter_mut().zip(&units.ranges) {
            let (mut xx, mut ss, mut sx, mut yy) = (0.0, 0.0, 0.0, 0.0);
            for j in range.clone() {
                let (x, y) = (f64::from(before[j]), f64::from(after[j]));
                (xx, ss, sx, yy) = (xx + x * x, ss + (y - x) * (y - x), sx + (y - x) * x, yy + y * y);
            }
            let rho = xx.sqrt();
            let radial = sx / rho;
            let across = (ss - radial * radial).max(0.0);
            if self.steps == 0 {
                track.start = rho;
            }
            track.end = yy.sqrt();
            track.radii += rho;
            track.first += radial;
            track.centrifugal += across / (2.0 * rho);
            track.path += across.sqrt() / rho;
        }
        self.steps += 1;
    }

    /// The fields of one line, after `epoch`: this window's tracks with its `center`, the next
    /// window's center and the center model's step `predicted`.
    pub fn fields(&self, units: &Units, epoch: usize, center: &[f64], next: &[f64], predicted: &[f64]) -> String {
        let groups = units.names.len();
        let (mut sums, mut cosines) = (vec![[0.0f64; 9]; groups], vec![[0.0f64; 3]; groups]);
        for ((track, range), &g) in self.tracks.iter().zip(&units.ranges).zip(&units.group) {
            let mean_rho = track.radii / self.steps as f64;
            let c = &center[range.clone()];
            let norm = dot(c, c).sqrt();
            let across = |v: Vec<f64>| -> Vec<f64> {
                let d = dot(&v, c) / (norm * norm);
                v.iter().zip(c).map(|(x, y)| x - d * y).collect()
            };
            let actual = across(range.clone().map(|j| next[j] - center[j]).collect());
            let model = across(predicted[range.clone()].to_vec());
            let swing = (mean_rho * mean_rho - norm * norm).max(0.0).sqrt() / mean_rho;
            let (aa, mm) = (dot(&actual, &actual), dot(&model, &model));
            let s = &mut sums[g];
            for (k, x) in [
                mean_rho,
                track.end - track.start,
                track.first,
                track.centrifugal,
                swing * swing,
                track.path * track.path,
                aa / (norm * norm),
                mm / (norm * norm),
                1.0,
            ]
            .into_iter()
            .enumerate()
            {
                s[k] += x;
            }
            let cs = &mut cosines[g];
            (cs[0], cs[1], cs[2]) = (cs[0] + dot(&actual, &model), cs[1] + aa, cs[2] + mm);
        }
        let mut fields = vec![epoch.to_string()];
        for (s, cs) in sums.iter().zip(&cosines) {
            let n = s[8];
            for x in [s[0] / n, s[1] / n, s[2] / n, s[3] / n] {
                fields.push(format!("{x:.4e}"));
            }
            for x in [s[4], s[5], s[6], s[7]] {
                fields.push(format!("{:.4e}", (x / n).sqrt()));
            }
            fields.push(format!("{:.4}", cs[0] / (cs[1] * cs[2]).sqrt()));
        }
        fields.join(",")
    }
}
