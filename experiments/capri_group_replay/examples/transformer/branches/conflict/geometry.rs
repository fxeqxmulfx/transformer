use super::{Draw, METHODS, Network};
use crate::layers::{PROMPTS, Parameters, Vector, WIDTH};
use capri_group_replay::policy::{PREFIX_LIMIT, ROOT};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    Opposite,
    DisjointOpposite,
    Positive,
    Negative,
    ZeroMass,
    AcrossPrompts,
}

pub(super) const KINDS: [Kind; 6] = [
    Kind::Opposite,
    Kind::DisjointOpposite,
    Kind::Positive,
    Kind::Negative,
    Kind::ZeroMass,
    Kind::AcrossPrompts,
];

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(super) struct Totals {
    pub count: usize,
    pub comparable: usize,
    pub product: f64,
    pub conflict: f64,
    pub magnitude: f64,
    pub negative: usize,
    pub cosine: f64,
    pub flips: usize,
}

#[derive(Default)]
pub(super) struct Pairs(pub [[Totals; METHODS.len()]; KINDS.len()]);

// Token and position embeddings, attention, feed-forward weights and readout.
const ROWS: usize = 600 / WIDTH;
type Derivative = [Vector; ROWS];

fn flatten(mut gradient: Parameters) -> Derivative {
    let mut rows = [[0.0; WIDTH]; ROWS];
    let mut offset = 0;
    for block in gradient.blocks() {
        rows[offset..offset + block.len()].copy_from_slice(block);
        offset += block.len();
    }
    assert_eq!(offset, ROWS);
    rows
}

fn product(left: &Derivative, right: &Derivative) -> f64 {
    let mut partial = [0.0; WIDTH];
    for (first, second) in left.iter().zip(right) {
        for column in 0..WIDTH {
            partial[column] += first[column] * second[column];
        }
    }
    partial.into_iter().sum()
}

struct Prefix {
    prompt: usize,
    index: usize,
    mass: f64,
    slopes: [f64; METHODS.len()],
    derivative: Derivative,
    norm: f64,
}

impl Prefix {
    fn new(
        network: &Network,
        prompt: usize,
        index: usize,
        mass: f64,
        slopes: [f64; METHODS.len()],
    ) -> Self {
        let mut unit = [0.0; PREFIX_LIMIT];
        unit[index] = 1.0;
        let mut gradient = Parameters::default();
        network.trees[prompt].backward(&network.parameters, prompt, &unit, &mut gradient);
        let derivative = flatten(gradient);
        let norm = product(&derivative, &derivative).sqrt();
        Self {
            prompt,
            index,
            mass,
            slopes,
            derivative,
            norm,
        }
    }
}

impl Pairs {
    pub fn measure(&mut self, network: &Network, draws: &[Draw; PROMPTS]) {
        let mut branches = Vec::with_capacity(PROMPTS * PREFIX_LIMIT);
        for (prompt, draw) in draws.iter().enumerate() {
            if !draw.active {
                continue;
            }
            let coefficients =
                METHODS.map(|method| draw.gradient(&network.trees[prompt].logits, method));
            for index in ROOT..PREFIX_LIMIT {
                // Omit only terms identically zero for every score, including unvisited nodes.
                if draw.batch.mass[index] == 0.0 && draw.batch.chosen[index] == 0.0 {
                    continue;
                }
                let branch = Prefix::new(
                    network,
                    prompt,
                    index,
                    draw.batch.mass[index],
                    std::array::from_fn(|method| coefficients[method][index]),
                );
                for earlier in &branches {
                    self.add(earlier, &branch);
                }
                branches.push(branch);
            }
        }
    }

    fn add(&mut self, first: &Prefix, second: &Prefix) {
        let opposite = first.mass * second.mass < 0.0;
        let kind = if first.prompt != second.prompt {
            if !opposite {
                return;
            }
            Kind::AcrossPrompts
        } else if opposite {
            Kind::Opposite
        } else if first.mass == 0.0 || second.mass == 0.0 {
            Kind::ZeroMass
        } else if first.mass > 0.0 {
            Kind::Positive
        } else {
            Kind::Negative
        };
        let kernel = product(&first.derivative, &second.derivative);
        let magnitude = first.norm * second.norm;
        let factors: [f64; METHODS.len()] =
            std::array::from_fn(|method| first.slopes[method] * second.slopes[method]);
        let comparable = magnitude > 0.0 && factors.iter().all(|&factor| factor != 0.0);
        let mut record = |kind: Kind| {
            for (total, factor) in self.0[kind as usize].iter_mut().zip(factors) {
                let signed = factor * kernel;
                total.count += 1;
                total.product += signed;
                total.conflict += (-signed).max(0.0);
                total.magnitude += factor.abs() * magnitude;
                if comparable {
                    total.comparable += 1;
                    total.negative += usize::from(signed < 0.0);
                    total.cosine += factor.signum() * kernel / magnitude;
                    total.flips +=
                        usize::from(kernel != 0.0 && factor.signum() != factors[0].signum());
                }
            }
        };
        record(kind);
        if kind == Kind::Opposite {
            // Same prompt, increasing heap indices. Only the first can be an ancestor.
            let distance = second.index.ilog2() - first.index.ilog2();
            if second.index >> distance != first.index {
                record(Kind::DisjointOpposite);
            }
        }
    }
}
