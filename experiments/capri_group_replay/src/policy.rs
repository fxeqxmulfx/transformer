//! Prefixes are binary integers with a leading sentinel bit. The root is 1,
//! appending a token doubles the index and adds the token.
pub const ROOT: usize = 1;
pub const GROUP_SIZE: usize = 8;
pub const PREFIX_LIMIT: usize = 16;
pub type PrefixValues = [f64; PREFIX_LIMIT];
pub type Group = [usize; GROUP_SIZE];

#[derive(Clone, Copy, Debug)]
pub enum Task {
    Separate,
    Shared,
    Answer([bool; 4]),
    Suffix([bool; 3]),
}

impl Task {
    /// First accepted leaf, with a leading zero token for suffix tasks.
    pub fn target(self) -> usize {
        match self {
            Self::Separate => 0b111,
            Self::Shared => 0b11010,
            Self::Answer(tokens) => tokens
                .into_iter()
                .fold(ROOT, |prefix, token| 2 * prefix + usize::from(token)),
            Self::Suffix(tokens) => tokens
                .into_iter()
                .fold(2 * ROOT, |prefix, token| 2 * prefix + usize::from(token)),
        }
    }

    pub fn limit(self) -> usize {
        1 << self.target().ilog2()
    }

    pub fn winners(self) -> impl Iterator<Item = usize> {
        let first = self.target();
        std::iter::once(first).chain(matches!(self, Self::Suffix(_)).then_some(first + 8))
    }

    pub fn viable(self, prefix: usize) -> bool {
        self.winners()
            .any(|leaf| leaf >> (leaf.ilog2() - prefix.ilog2()) == prefix)
    }

    pub fn reward(self, logits: &PrefixValues) -> f64 {
        self.winners()
            .map(|path| path_probability(path, logits))
            .sum()
    }
}

pub fn path_probability(mut path: usize, logits: &PrefixValues) -> f64 {
    let mut reward = 1.0;
    while path > ROOT {
        let logit = logits[path / 2];
        reward *= sigmoid(if path % 2 == 1 { logit } else { -logit });
        path /= 2;
    }
    reward
}

// SplitMix64. One stream supplies the draws, a distinct one initializes the network.
pub struct Stream(pub u64);

impl Stream {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((value ^ (value >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn draw(&mut self, task: Task, logits: &PrefixValues) -> Group {
        std::array::from_fn(|_| {
            let mut prefix = ROOT;
            while prefix < task.limit() {
                prefix = 2 * prefix + usize::from(self.uniform() < sigmoid(logits[prefix]));
            }
            prefix
        })
    }
}

pub fn sigmoid(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

pub trait Policy {
    fn logits(&self) -> PrefixValues;
    fn ascend(&mut self, gradient: &PrefixValues, rate: f64);
}

#[derive(Default)]
pub struct Separate {
    pub logits: [f64; 3],
}

impl Policy for Separate {
    fn logits(&self) -> PrefixValues {
        let mut logits = [0.0; PREFIX_LIMIT];
        logits[ROOT..4].copy_from_slice(&self.logits);
        logits
    }

    fn ascend(&mut self, gradient: &PrefixValues, rate: f64) {
        for (logit, change) in self.logits.iter_mut().zip(&gradient[ROOT..4]) {
            *logit += rate * change;
        }
    }
}

const WIDTH: usize = 8;
const FEATURES: usize = 7;
type Features = [f64; FEATURES];

fn features(prefix: usize) -> Features {
    let depth = prefix.ilog2() as usize;
    let scale = 1.0 / ((depth + 1) as f64).sqrt();
    let mut features = [0.0; FEATURES];
    features[depth] = scale;
    for position in 0..depth {
        let token = (prefix >> (depth - position - 1)) & 1;
        features[4 + position] = if token == 1 { scale } else { -scale };
    }
    features
}

pub struct Shared {
    pub inputs: [Features; WIDTH],
    pub outputs: [f64; WIDTH],
    hidden: [[f64; WIDTH]; PREFIX_LIMIT],
}

impl Shared {
    pub fn new(seed: u64) -> Self {
        let mut stream = Stream(seed ^ 0x91a82337004ddab9);
        let mut network = Self {
            inputs: std::array::from_fn(|_| std::array::from_fn(|_| 2.0 * stream.uniform() - 1.0)),
            outputs: [0.0; WIDTH],
            hidden: [[0.0; WIDTH]; PREFIX_LIMIT],
        };
        network.refresh();
        network
    }

    pub fn refresh(&mut self) {
        for prefix in ROOT..PREFIX_LIMIT {
            let features = features(prefix);
            for (activation, weights) in self.hidden[prefix].iter_mut().zip(&self.inputs) {
                *activation = dot(weights, &features).tanh();
            }
        }
    }
}

fn dot<const LENGTH: usize>(left: &[f64; LENGTH], right: &[f64; LENGTH]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(first, second)| first * second)
        .sum()
}

impl Policy for Shared {
    fn logits(&self) -> PrefixValues {
        self.hidden.map(|hidden| 0.5 * dot(&hidden, &self.outputs))
    }

    fn ascend(&mut self, gradient: &PrefixValues, rate: f64) {
        // Use the same pre-step readout and cached activations for all prefixes.
        let previous = self.outputs;
        for (prefix, &change) in gradient.iter().enumerate().skip(ROOT) {
            if change == 0.0 {
                continue;
            }
            let features = features(prefix);
            let step = rate * change * 0.5;
            for (unit, &weight) in previous.iter().enumerate() {
                let activation = self.hidden[prefix][unit];
                self.outputs[unit] += step * activation;
                let derivative = step * weight * (1.0 - activation * activation);
                for (input, feature) in self.inputs[unit].iter_mut().zip(features) {
                    *input += derivative * feature;
                }
            }
        }
        self.refresh();
    }
}
