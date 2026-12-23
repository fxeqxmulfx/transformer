//! The shape of Capri-Centi v5, its parameters in the order of `centi-v5` (C++), and their first values: §3 to §7 of
//! `model_v5.md`, and `Transformer.CapriCenti.V5` in Lean.

use crate::layout::{Canvas, END_TEXT, Order, PIXELS, VOCABULARY};
use crate::random::{MersenneTwister, Normal};

/// ε of every RMS: of Emb's rows, of q and k, of the residual branches and of the tile rows.
pub const EPSILON: f64 = 1e-5;
/// c of bounded-silu, `c tanh(u / c) σ(u)`.
pub const BOUND: f64 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub width: usize,
    pub heads: usize,
    pub depth: usize,
    pub inner: usize,
    pub image_height: usize,
    pub image_width: usize,
    /// Tokens of Emb: VOCABULARY of the digits of SD19.
    pub vocabulary: usize,
}

impl Config {
    pub const fn digits(width: usize, heads: usize, depth: usize, inner: usize) -> Self {
        Self { width, heads, depth, inner, image_height: 128, image_width: 128, vocabulary: VOCABULARY }
    }

    pub fn check(&self) -> Result<(), String> {
        if self.heads == 0 || self.width % self.heads != 0 || self.width / self.heads != 16 {
            return Err(format!(
                "the kernels take heads of 16 channels: width {} and {} heads",
                self.width, self.heads
            ));
        }
        if self.depth == 0 || self.inner == 0 {
            return Err("depth and inner width are at least 1".to_string());
        }
        // The cross-entropy's sums tell the digit tokens 1 to 10 from the rest.
        if self.vocabulary <= END_TEXT as usize {
            return Err(format!("a vocabulary of {} tokens has no END_TEXT", self.vocabulary));
        }
        Ok(())
    }

    pub fn head_width(&self) -> usize {
        self.width / self.heads
    }

    pub fn bands(&self) -> usize {
        self.head_width() / 2
    }

    /// The blocks the stream visits in turn: each once, in order, as v4 and v5 run them.
    pub fn visits(&self) -> Vec<usize> {
        (0..self.depth).collect()
    }

    /// γ = 1/√(2E) of E visits.
    pub fn gamma(&self) -> f64 {
        1.0 / (2.0 * self.visits().len() as f64).sqrt()
    }

    pub fn layout(&self) -> Layout {
        Layout::new(self)
    }
}

/// Where each parameter starts in one flat array: Emb, δ, then for each block W_qkv `[width][3 width]`, W_O `[width]
/// [width]`, W_up `[width][inner]`, W_down `[inner][width]` and κ `[heads]`.
#[derive(Clone, Debug)]
pub struct Layout {
    pub embedding: usize,
    pub delta: usize,
    pub query_key_value: Vec<usize>,
    pub output: Vec<usize>,
    pub up: Vec<usize>,
    pub down: Vec<usize>,
    pub gain: Vec<usize>,
    pub total: usize,
}

impl Layout {
    fn new(config: &Config) -> Self {
        let (width, inner, heads) = (config.width, config.inner, config.heads);
        let mut at = 0;
        let mut take = |count: usize| {
            let start = at;
            at += count;
            start
        };
        let embedding = take(config.vocabulary * width);
        let delta = take(config.bands());
        let mut layout = Self {
            embedding,
            delta,
            query_key_value: Vec::new(),
            output: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            gain: Vec::new(),
            total: 0,
        };
        for _ in 0..config.depth {
            layout.query_key_value.push(take(3 * width * width));
            layout.output.push(take(width * width));
            layout.up.push(take(width * inner));
            layout.down.push(take(inner * width));
            layout.gain.push(take(heads));
        }
        layout.total = at;
        layout
    }

    /// The named sizes, in order, as `parameter_sizes` of `centi-v5` names them.
    pub fn sizes(&self, config: &Config) -> Vec<(String, usize)> {
        let (width, inner) = (config.width, config.inner);
        let mut sizes = vec![("emb".to_string(), config.vocabulary * width), ("delta".to_string(), config.bands())];
        for block in 0..config.depth {
            sizes.push((format!("wqkv_{block}"), 3 * width * width));
            sizes.push((format!("wo_{block}"), width * width));
            sizes.push((format!("wup_{block}"), width * inner));
            sizes.push((format!("wdown_{block}"), inner * width));
            sizes.push((format!("gain_{block}"), config.heads));
        }
        sizes
    }

    /// Whether AdamW decays each parameter: all but δ and κ.
    pub fn decays(&self, config: &Config) -> Vec<bool> {
        let mut decays = vec![true; self.total];
        decays[self.delta..self.delta + config.bands()].fill(false);
        for &gain in &self.gain {
            decays[gain..gain + config.heads].fill(false);
        }
        decays
    }
}

/// The first parameters, drawn as `centi-v5` draws them from `std::mt19937(seed)`: Emb, W_qkv, W_O, W_up ~ N(0, 1/d) and
/// W_down ~ N(0, 1/inner), block by block in that order, δ = 0 and κ = 1.
pub fn initial_parameters(config: &Config, seed: u32) -> Vec<f32> {
    let layout = config.layout();
    let (width, inner) = (config.width, config.inner);
    let mut values = vec![0.0f32; layout.total];
    let mut generator = MersenneTwister::new(seed);
    let mut fill = |values: &mut [f32], deviation: f64| {
        let mut normal = Normal::new(deviation as f32);
        for value in values {
            *value = normal.draw(&mut generator);
        }
    };
    let narrow = 1.0 / (width as f64).sqrt();
    fill(&mut values[layout.embedding..layout.embedding + config.vocabulary * width], narrow);
    for block in 0..config.depth {
        let at = layout.query_key_value[block];
        fill(&mut values[at..at + 3 * width * width], narrow);
        let at = layout.output[block];
        fill(&mut values[at..at + width * width], narrow);
        let at = layout.up[block];
        fill(&mut values[at..at + width * inner], narrow);
        let at = layout.down[block];
        fill(&mut values[at..at + inner * width], 1.0 / (inner as f64).sqrt());
        values[layout.gain[block]..layout.gain[block] + config.heads].fill(1.0);
    }
    values
}

/// The positions and causal indices of each kind of rows.
pub struct Rows {
    /// `[2][rows]` of the main stream of each order: `(y, x)`.
    pub main_positions: [Vec<(u32, u32)>; 2],
    /// `[2][tiles · PIXELS]`: the forks of each order.
    pub fork_positions: [Vec<(u32, u32)>; 2],
    /// `[2][tiles · PIXELS]`: the causal index `t` of each fork row, `size_row + 1 + tile + pixel`.
    pub fork_causal: [Vec<u32>; 2],
    /// `[4][PIXELS]`: pass 1's rows, by walk, at their place in the tile.
    pub tile_positions: [Vec<(u32, u32)>; 4],
}

impl Rows {
    pub fn new(canvas: &Canvas, orders: &[Order; 2]) -> Self {
        let tiles = canvas.tiles;
        let fork_causal = |order: &Order| {
            (0..tiles)
                .flat_map(|tile| (0..PIXELS).map(move |pixel| (order.size_row + 1 + tile + pixel) as u32))
                .collect::<Vec<_>>()
        };
        let tile_positions = |walk: usize| {
            canvas.local[walk * PIXELS..(walk + 1) * PIXELS].iter().map(|&(y, x)| (y as u32, x as u32)).collect()
        };
        Self {
            main_positions: [orders[0].position.clone(), orders[1].position.clone()],
            fork_positions: [orders[0].pixel_position.clone(), orders[1].pixel_position.clone()],
            fork_causal: [fork_causal(&orders[0]), fork_causal(&orders[1])],
            tile_positions: [tile_positions(0), tile_positions(1), tile_positions(2), tile_positions(3)],
        }
    }
}

/// θ of a row at `(y, x)`, band `j`: the coordinate `j mod 2` times `exp(δ_j + base_j)`, `base_j = −(4/dh) ln(10000)
/// ⌊j/2⌋`, the base worked out in f64 and rounded to f32 as `centi-v5` has it.
pub fn angle_base(head_width: usize, band: usize) -> f32 {
    (-(4.0 / head_width as f64) * 10000f64.ln()) as f32 * (band / 2) as f32
}

/// The learning rate of update `step`, 1 to `updates`: linear warmup over ⌊K p/100⌋ updates, at least one, with p
/// `warmup_percent` (1 in `centi-v5`), then the peak, and a cosine over the last ⌊K/10⌋ that would reach 0 at update
/// K + 1.
pub fn rate(peak: f64, updates: u64, warmup_percent: u64, step: u64) -> f64 {
    let warm = (updates * warmup_percent / 100).max(1);
    let cool = updates / 10;
    let start = updates - cool;
    if step <= start {
        return peak * (step as f64 / warm as f64).min(1.0);
    }
    peak / 2.0 * (1.0 + (std::f64::consts::PI * (step - start) as f64 / (cool + 1) as f64).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 33,833,224 parameters at width 1024, as the README of `capri_centi_image_recognize` counts them.
    #[test]
    fn parameter_count() {
        let config = Config::digits(1024, 64, 4, 2048);
        assert_eq!(config.layout().total, 33_833_224);
        let small = Config::digits(64, 4, 4, 128);
        assert_eq!(small.layout().total, 148_504);
    }

    #[test]
    fn schedule() {
        assert_eq!(rate(0.003, 1700, 1, 1), 0.003 / 17.0);
        assert_eq!(rate(0.003, 1700, 1, 17), 0.003);
        assert_eq!(rate(0.003, 1700, 1, 1530), 0.003);
        assert!(rate(0.003, 1700, 1, 1700) > 0.0 && rate(0.003, 1700, 1, 1700) < 1e-6);
        // 2% of 750 updates: the peak at update 15.
        assert_eq!(rate(0.0001, 750, 2, 1), 0.0001 / 15.0);
        assert!(rate(0.0001, 750, 2, 14) < 0.0001);
        assert_eq!(rate(0.0001, 750, 2, 15), 0.0001);
    }
}
