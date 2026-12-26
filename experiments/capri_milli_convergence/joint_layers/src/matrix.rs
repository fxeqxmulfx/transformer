//! Complex matrices with the real and the imaginary parts apart, so that the inner loops are plain sums.

#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub columns: usize,
    pub real: Vec<f64>,
    pub imaginary: Vec<f64>,
}

impl Matrix {
    pub fn zero(rows: usize, columns: usize) -> Matrix {
        Matrix { rows, columns, real: vec![0.0; rows * columns], imaginary: vec![0.0; rows * columns] }
    }

    pub fn from(rows: usize, columns: usize, mut entry: impl FnMut(usize, usize) -> (f64, f64)) -> Matrix {
        let mut result = Matrix::zero(rows, columns);
        for row in 0..rows {
            for column in 0..columns {
                (result.real[row * columns + column], result.imaginary[row * columns + column]) = entry(row, column);
            }
        }
        result
    }

    pub fn at(&self, row: usize, column: usize) -> (f64, f64) {
        (self.real[row * self.columns + column], self.imaginary[row * self.columns + column])
    }

    pub fn row(&self, row: usize) -> (&[f64], &[f64]) {
        let range = row * self.columns..(row + 1) * self.columns;
        (&self.real[range.clone()], &self.imaginary[range])
    }

    /// The transposed matrix, with conjugate entries if `conjugate`.
    pub fn turned(&self, conjugate: bool) -> Matrix {
        let sign = if conjugate { -1.0 } else { 1.0 };
        Matrix::from(self.columns, self.rows, |row, column| {
            let (real, imaginary) = self.at(column, row);
            (real, sign * imaginary)
        })
    }

    pub fn conjugate(mut self) -> Matrix {
        self.imaginary.iter_mut().for_each(|value| *value = -*value);
        self
    }

    pub fn times(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.columns, other.rows);
        let mut result = Matrix::zero(self.rows, other.columns);
        let width = other.columns;
        for row in 0..self.rows {
            let real = &mut result.real[row * width..(row + 1) * width];
            let imaginary = &mut result.imaginary[row * width..(row + 1) * width];
            for middle in 0..self.columns {
                let (first, second) = self.at(row, middle);
                let (other_real, other_imaginary) = other.row(middle);
                for column in 0..width {
                    real[column] += first * other_real[column] - second * other_imaginary[column];
                    imaginary[column] += first * other_imaginary[column] + second * other_real[column];
                }
            }
        }
        result
    }

    /// The product entry by entry.
    pub fn entrywise(&self, other: &Matrix) -> Matrix {
        let mut result = self.clone();
        for index in 0..self.real.len() {
            result.real[index] = self.real[index] * other.real[index] - self.imaginary[index] * other.imaginary[index];
            result.imaginary[index] =
                self.real[index] * other.imaginary[index] + self.imaginary[index] * other.real[index];
        }
        result
    }

    /// `self += factor * other`
    pub fn add(&mut self, factor: f64, other: &Matrix) {
        for (value, change) in self.real.iter_mut().zip(&other.real) {
            *value += factor * change;
        }
        for (value, change) in self.imaginary.iter_mut().zip(&other.imaginary) {
            *value += factor * change;
        }
    }

    pub fn square(&self) -> f64 {
        self.real.iter().chain(&self.imaginary).map(|value| value * value).sum()
    }

    pub fn row_square(&self, row: usize) -> f64 {
        let (real, imaginary) = self.row(row);
        real.iter().chain(imaginary).map(|value| value * value).sum()
    }
}

/// The sum of the products of two complex vectors, without a conjugate.
pub fn pairing(first: (&[f64], &[f64]), second: (&[f64], &[f64])) -> (f64, f64) {
    let length = first.0.len();
    let (first_real, first_imaginary) = (&first.0[..length], &first.1[..length]);
    let (second_real, second_imaginary) = (&second.0[..length], &second.1[..length]);
    let mut lanes = [[0.0; 8]; 2];
    let whole = length / 8 * 8;
    for start in (0..whole).step_by(8) {
        for lane in 0..8 {
            let index = start + lane;
            lanes[0][lane] += first_real[index] * second_real[index] - first_imaginary[index] * second_imaginary[index];
            lanes[1][lane] += first_real[index] * second_imaginary[index] + first_imaginary[index] * second_real[index];
        }
    }
    let mut real: f64 = lanes[0].iter().sum();
    let mut imaginary: f64 = lanes[1].iter().sum();
    for index in whole..length {
        real += first_real[index] * second_real[index] - first_imaginary[index] * second_imaginary[index];
        imaginary += first_real[index] * second_imaginary[index] + first_imaginary[index] * second_real[index];
    }
    (real, imaginary)
}
