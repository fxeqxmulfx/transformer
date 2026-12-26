//! A layer of product units on the residues modulo `order`, its scores, and the slope of a sum of scores in its weights.

/// The weights of a layer. A unit reads `x`, reads `c` and writes for the candidate. Its weights lie one role after another,
/// in each role one unit after another; the real parts of all of them come first, then the imaginary parts.
#[derive(Clone)]
pub struct Layer {
    pub order: usize,
    pub width: usize,
    pub complex: bool,
    pub weights: Vec<f64>,
}

impl Layer {
    pub fn parts(complex: bool) -> usize {
        if complex { 2 } else { 1 }
    }

    pub fn length(order: usize, width: usize, complex: bool) -> usize {
        3 * order * width * Layer::parts(complex)
    }

    /// One function of one unit: its real or its imaginary part.
    pub fn function(&self, part: usize, role: usize, unit: usize) -> &[f64] {
        let start = ((part * 3 + role) * self.width + unit) * self.order;
        &self.weights[start..start + self.order]
    }

    pub fn size_squared(&self, role: usize, unit: usize) -> f64 {
        (0..Layer::parts(self.complex)).map(|part| square_sum(self.function(part, role, unit))).sum()
    }

    pub fn decay(&self) -> f64 {
        square_sum(&self.weights)
    }

    /// The least weight decay of layers with the same units up to factors: three times the sum of the roots.
    pub fn least_decay(&self) -> f64 {
        (0..self.width).map(|unit| 3.0 * self.unit_root(unit)).sum()
    }

    /// The product of the three sizes of a unit, to the power 2/3.
    pub fn unit_root(&self, unit: usize) -> f64 {
        (0..3).map(|role| self.size_squared(role, unit)).product::<f64>().cbrt()
    }

    /// The real parts of the scores, for `x`, `c` and the candidate.
    pub fn scores(&self, scores: &mut [f64]) {
        let order = self.order;
        scores.fill(0.0);
        for unit in 0..self.width {
            for first in 0..order {
                for second in 0..order {
                    let row = &mut scores[(first * order + second) * order..][..order];
                    let (real, imaginary) = self.read(unit, first, second);
                    for (score, value) in row.iter_mut().zip(self.function(0, 2, unit)) {
                        *score += real * value;
                    }
                    if self.complex {
                        for (score, value) in row.iter_mut().zip(self.function(1, 2, unit)) {
                            *score -= imaginary * value;
                        }
                    }
                }
            }
        }
    }

    fn read(&self, unit: usize, first: usize, second: usize) -> (f64, f64) {
        let (left, right) = (self.function(0, 0, unit)[first], self.function(0, 1, unit)[second]);
        if !self.complex {
            return (left * right, 0.0);
        }
        let (left_turned, right_turned) = (self.function(1, 0, unit)[first], self.function(1, 1, unit)[second]);
        (left * right - left_turned * right_turned, left * right_turned + left_turned * right)
    }

    /// Adds to `slope` the slope in the weights of the sum of the scores, each times its number in `weighing`.
    pub fn add_slope(&self, weighing: &[f64], slope: &mut [f64]) {
        let (order, width) = (self.order, self.width);
        let place = |part: usize, role: usize, unit: usize| ((part * 3 + role) * width + unit) * order;
        for unit in 0..width {
            for first in 0..order {
                for second in 0..order {
                    let row = &weighing[(first * order + second) * order..][..order];
                    let (real, imaginary) = self.read(unit, first, second);
                    let mut written = 0.0;
                    let start = place(0, 2, unit);
                    for ((weight, value), slot) in
                        row.iter().zip(self.function(0, 2, unit)).zip(&mut slope[start..start + order])
                    {
                        written += weight * value;
                        *slot += weight * real;
                    }
                    let (left, right) = (self.function(0, 0, unit)[first], self.function(0, 1, unit)[second]);
                    if !self.complex {
                        slope[place(0, 0, unit) + first] += written * right;
                        slope[place(0, 1, unit) + second] += written * left;
                        continue;
                    }
                    let mut written_turned = 0.0;
                    let start = place(1, 2, unit);
                    for ((weight, value), slot) in
                        row.iter().zip(self.function(1, 2, unit)).zip(&mut slope[start..start + order])
                    {
                        written_turned += weight * value;
                        *slot -= weight * imaginary;
                    }
                    let left_turned = self.function(1, 0, unit)[first];
                    let right_turned = self.function(1, 1, unit)[second];
                    slope[place(0, 0, unit) + first] += written * right - written_turned * right_turned;
                    slope[place(1, 0, unit) + first] -= written * right_turned + written_turned * right;
                    slope[place(0, 1, unit) + second] += written * left - written_turned * left_turned;
                    slope[place(1, 1, unit) + second] -= written * left_turned + written_turned * left;
                }
            }
        }
    }

    pub fn scaled(&self, factor: f64) -> Layer {
        Layer { weights: self.weights.iter().map(|weight| weight * factor).collect(), ..self.clone() }
    }

    /// The shares of the squares of one function of a unit at the frequencies `0` to `order - 1`.
    pub fn shares(&self, role: usize, unit: usize) -> Vec<f64> {
        let order = self.order;
        let total = self.size_squared(role, unit).max(1e-300) * order as f64;
        (0..order)
            .map(|frequency| {
                let (mut real, mut imaginary) = (0.0, 0.0);
                for value in 0..order {
                    let angle = -std::f64::consts::TAU * ((frequency * value) % order) as f64 / order as f64;
                    let own = self.function(0, role, unit)[value];
                    let turned = if self.complex { self.function(1, role, unit)[value] } else { 0.0 };
                    real += own * angle.cos() - turned * angle.sin();
                    imaginary += own * angle.sin() + turned * angle.cos();
                }
                (real * real + imaginary * imaginary) / total
            })
            .collect()
    }
}

pub fn square_sum(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum()
}
