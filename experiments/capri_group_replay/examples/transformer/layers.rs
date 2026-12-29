//! Small dense layers. The two feed-forward matrices are stored with one row per hidden unit.
use capri_group_replay::policy::Stream;

pub const WIDTH: usize = 8;
pub const HIDDEN: usize = 16;
pub const LENGTH: usize = 4;
pub const PROMPTS: usize = 4;
pub type Vector = [f64; WIDTH];
pub type Matrix<const ROWS: usize> = [Vector; ROWS];

pub fn dot(first: &Vector, second: &Vector) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(left, right)| left * right)
        .sum()
}

pub fn accumulate(destination: &mut Vector, source: &Vector, scale: f64) {
    for (output, value) in destination.iter_mut().zip(source) {
        *output += scale * value;
    }
}

pub fn project<const ROWS: usize>(matrix: &Matrix<ROWS>, input: &Vector) -> [f64; ROWS] {
    matrix.map(|row| dot(&row, input))
}

pub fn transpose<const ROWS: usize>(matrix: &Matrix<ROWS>, input: &[f64; ROWS]) -> Vector {
    let mut output = [0.0; WIDTH];
    for (row, &weight) in matrix.iter().zip(input) {
        accumulate(&mut output, row, weight);
    }
    output
}

pub fn outer<const ROWS: usize>(matrix: &mut Matrix<ROWS>, left: &[f64; ROWS], right: &Vector) {
    for (row, &weight) in matrix.iter_mut().zip(left) {
        accumulate(row, right, weight);
    }
}

#[derive(Default, Clone, Copy)]
pub struct Normalized {
    pub values: Vector,
    inverse: f64,
}

impl Normalized {
    pub fn new(input: Vector) -> Self {
        let inverse = (dot(&input, &input) / WIDTH as f64 + 1e-5).sqrt().recip();
        Self {
            values: input.map(|value| value * inverse),
            inverse,
        }
    }

    pub fn backward(self, gradient: Vector) -> Vector {
        let coupling = dot(&self.values, &gradient) / WIDTH as f64;
        std::array::from_fn(|index| {
            self.inverse * (gradient[index] - self.values[index] * coupling)
        })
    }
}

pub type Parameters = Weights<LENGTH>;

#[derive(Clone)]
pub struct Weights<const POSITIONS: usize> {
    pub tokens: Matrix<{ PROMPTS + 2 }>,
    pub positions: Matrix<POSITIONS>,
    pub queries: Matrix<WIDTH>,
    pub keys: Matrix<WIDTH>,
    pub values: Matrix<WIDTH>,
    pub attention_output: Matrix<WIDTH>,
    pub expand: Matrix<HIDDEN>,
    pub contract: Matrix<HIDDEN>,
    pub readout: Vector,
}

fn random<const ROWS: usize>(stream: &mut Stream, scale: f64) -> Matrix<ROWS> {
    std::array::from_fn(|_| std::array::from_fn(|_| scale * (2.0 * stream.uniform() - 1.0)))
}

impl<const POSITIONS: usize> Default for Weights<POSITIONS> {
    fn default() -> Self {
        Self {
            tokens: [[0.0; WIDTH]; PROMPTS + 2],
            positions: [[0.0; WIDTH]; POSITIONS],
            queries: [[0.0; WIDTH]; WIDTH],
            keys: [[0.0; WIDTH]; WIDTH],
            values: [[0.0; WIDTH]; WIDTH],
            attention_output: [[0.0; WIDTH]; WIDTH],
            expand: [[0.0; WIDTH]; HIDDEN],
            contract: [[0.0; WIDTH]; HIDDEN],
            readout: [0.0; WIDTH],
        }
    }
}

impl<const POSITIONS: usize> Weights<POSITIONS> {
    pub fn new(seed: u64) -> Self {
        let mut stream = Stream(seed ^ 0x91a82337004ddab9);
        let scale = (3.0 / WIDTH as f64).sqrt();
        Self {
            tokens: random(&mut stream, 1.0),
            positions: random(&mut stream, 1.0),
            queries: random(&mut stream, scale),
            keys: random(&mut stream, scale),
            values: random(&mut stream, scale),
            attention_output: random(&mut stream, scale),
            expand: random(&mut stream, scale),
            contract: random(&mut stream, (3.0 / HIDDEN as f64).sqrt()),
            readout: [0.0; WIDTH],
        }
    }

    pub fn blocks(&mut self) -> [&mut [Vector]; 9] {
        [
            &mut self.tokens,
            &mut self.positions,
            &mut self.queries,
            &mut self.keys,
            &mut self.values,
            &mut self.attention_output,
            &mut self.expand,
            &mut self.contract,
            std::slice::from_mut(&mut self.readout),
        ]
    }

    pub fn ascend(&mut self, gradient: &mut Self, rate: f64) {
        for (weights, changes) in self.blocks().into_iter().zip(gradient.blocks()) {
            for (row, change) in weights.iter_mut().zip(changes) {
                accumulate(row, change, rate);
            }
        }
    }
}
