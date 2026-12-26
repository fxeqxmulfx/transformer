//! The time that one mode of the loss needs to grow out of the noise of the batches under AdamW, in the model of
//! `src/Transformer/TwoBases/AdaptiveStandstill`.
//!
//!     adaptive-standstill CLEARNESS RATE DECAY BATCH WARMUP UPDATES [NAME=NUMBER ...]
//!
//! `CLEARNESS` is the pull of the mode over the noise of one batch of 2,048 windows, for weights of the size 1. The mode is
//! left when the weights along it reach half of the length of all the weights that carry it. An update multiplies the weights
//! by `1 - rate * decay` and adds a step whose mean square for each weight is `rate²`; along the mode it is the pull and a
//! normal draw, over their root mean square. The schedule is that of the program: a linear warmup, and a cosine to 0 over the
//! last tenth. The names, with what holds without them:
//!
//! - `order=2`: 2 for a pull in proportion to the mode, 3 for one in proportion to its square.
//! - `walk=0`: the experiment `walk` of the track `standstill`. From update 7,500 on every weight also gets a random walk of
//!   `walk` times the variance of independent steps of the rate, and the weights are scaled back to their size.
//! - `weights=16384`: how many weights carry the mode.
//! - `fading=0`: 1 for the signal of `modeLoss`, which falls with the square of the cosine between the weights and the mode.
//! - `wear=1`: the share loses `wear` times what the law of the size takes from it.
//! - `rest=0`: 1 for the case of the closed theorems: a constant rate, the size of the weights at rest, a start at the share 1.
//! - `by=0`: an update; the share of the runs that have left by it is printed too.
//!
//! With `scan` in the place of `CLEARNESS` it finds the clearness at which the mean time of the recipe is that of the ten
//! recorded seeds.

struct Draws {
    state: u64,
    kept: Option<f64>,
}

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((value ^ (value >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A normal number of mean 0 and variance 1.
    fn normal(&mut self) -> f64 {
        if let Some(kept) = self.kept.take() {
            return kept;
        }
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * self.uniform();
        self.kept = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

/// The variance of a weight at the start.
const START: f64 = 1.0 / 128.0;
const RUNS: u64 = 1_000;
/// The update from which the added walk runs.
const WALK_FROM: usize = 7_500;

#[derive(Clone, Copy)]
struct Recipe {
    clearness: f64,
    rate: f64,
    decay: f64,
    batch: f64,
    warmup: usize,
    updates: usize,
    order: i32,
    walk: f64,
    weights: f64,
    fading: bool,
    wear: f64,
    rest: bool,
    by: usize,
}

impl Recipe {
    fn read(arguments: &[String]) -> Self {
        let number = |index: usize| arguments[index].parse::<f64>().expect("a number");
        let mut recipe = Recipe {
            clearness: if arguments[0] == "scan" { 0.0 } else { number(0) },
            rate: number(1),
            decay: number(2),
            batch: number(3),
            warmup: number(4) as usize,
            updates: number(5) as usize,
            order: 2,
            walk: 0.0,
            weights: 16_384.0,
            fading: false,
            wear: 1.0,
            rest: false,
            by: 0,
        };
        for argument in &arguments[6..] {
            let (name, value) = argument.split_once('=').expect("NAME=NUMBER");
            let value: f64 = value.parse().expect("a number");
            match name {
                "order" => recipe.order = value as i32,
                "walk" => recipe.walk = value,
                "weights" => recipe.weights = value,
                "fading" => recipe.fading = value != 0.0,
                "wear" => recipe.wear = value,
                "rest" => recipe.rest = value != 0.0,
                "by" => recipe.by = value as usize,
                _ => panic!("no such name: {name}"),
            }
        }
        recipe
    }

    fn rate_at(&self, step: usize) -> f64 {
        let cooldown = self.updates / 10;
        if self.rest {
            self.rate
        } else if step < self.warmup {
            self.rate * step as f64 / self.warmup as f64
        } else if step + cooldown > self.updates {
            let part = (step + cooldown - self.updates) as f64 / cooldown as f64;
            self.rate * 0.5 * (1.0 + (std::f64::consts::PI * part).cos())
        } else {
            self.rate
        }
    }
}

/// The update at which the mode is left, if it is before the end.
fn time_to_leave(recipe: &Recipe, seed: u64) -> Option<usize> {
    let mut draws = Draws { state: seed.wrapping_mul(0xD1342543DE82EF95), kept: None };
    let pull = recipe.clearness * (recipe.batch / 2048.0).sqrt();
    let shrink_at_rest = 1.0 - recipe.rate * recipe.decay;
    let (mut size_squared, mut mode) = if recipe.rest {
        let size_squared = recipe.rate * recipe.rate / (1.0 - shrink_at_rest * shrink_at_rest);
        (size_squared, size_squared.sqrt())
    } else {
        (START, START.sqrt() * draws.normal())
    };
    for step in 1..=recipe.updates {
        let rate = recipe.rate_at(step);
        let shrink = 1.0 - rate * recipe.decay;
        let share = mode / (recipe.weights * size_squared).sqrt();
        let left = if recipe.fading { 1.0 - share * share } else { 1.0 };
        let signal = pull * left * share * recipe.weights.sqrt() * share.abs().powi(recipe.order - 2);
        let root_mean_square = (1.0 + signal * signal / recipe.weights).sqrt();
        mode = shrink * mode + rate * (signal + draws.normal()) / root_mean_square;
        // What the law of the size takes from the share is half of the square of the step beside the weights.
        mode *= 1.0 - (recipe.wear - 1.0) * rate * rate / (2.0 * size_squared);
        size_squared = shrink * shrink * size_squared + rate * rate;
        if recipe.walk > 0.0 && step > WALK_FROM {
            let added = recipe.walk * rate * rate;
            mode = (mode + added.sqrt() * draws.normal()) * (size_squared / (size_squared + added)).sqrt();
        }
        if mode * mode >= recipe.weights * size_squared / 4.0 {
            return Some(step);
        }
    }
    None
}

fn times(recipe: &Recipe) -> Vec<usize> {
    let mut times: Vec<usize> = (1..=RUNS).filter_map(|seed| time_to_leave(recipe, seed)).collect();
    times.sort_unstable();
    times
}

fn mean(times: &[usize]) -> f64 {
    times.iter().sum::<usize>() as f64 / times.len() as f64
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut recipe = Recipe::read(&arguments);
    if arguments[0] == "scan" {
        // The mean of the ten first reports above 4% in `task.md`.
        let recorded = 20_850.0;
        let (mut low, mut high) = (0.005, 5.0);
        for _ in 0..30 {
            recipe.clearness = f64::sqrt(low * high);
            let times = times(&recipe);
            if (times.len() as u64) < RUNS || mean(&times) > recorded {
                low = recipe.clearness;
            } else {
                high = recipe.clearness;
            }
        }
        println!("clearness {:.5}", recipe.clearness);
    }
    let times = times(&recipe);
    let place = |share: f64| {
        let index = (share * RUNS as f64) as usize;
        times.get(index).map_or("-".into(), |time| time.to_string())
    };
    let spread =
        (times.iter().map(|&time| (time as f64 - mean(&times)).powi(2)).sum::<f64>() / times.len() as f64).sqrt();
    let peak = recipe.updates - recipe.updates / 10;
    let before = |update: usize| times.iter().filter(|&&time| time <= update).count();
    println!(
        "left {} of {RUNS}, {} of them before the cooldown; at 10% {}, 50% {}, 90% {}; mean {:.0}, spread {:.0}",
        times.len(),
        before(peak),
        place(0.1),
        place(0.5),
        place(0.9),
        mean(&times),
        spread
    );
    if recipe.by > 0 {
        println!("left by update {}: {} of {RUNS}", recipe.by, before(recipe.by));
    }
}
