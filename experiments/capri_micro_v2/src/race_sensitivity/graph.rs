//! A tape of small matrices, for the slopes of a formula in one wave of the number table and in the units'
//! weights. A complex row is two real ones, its real and its imaginary part.

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, columns: usize, values: Vec<f64>) -> Self {
        assert_eq!(rows * columns, values.len());
        Self { rows, columns, values }
    }

    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self::new(rows, columns, vec![0.0; rows * columns])
    }

    /// `self += factor · left · right`.
    pub fn add_product(&mut self, left: &Self, right: &Self) {
        assert!(left.columns == right.rows && self.rows == left.rows && self.columns == right.columns);
        for (row, out) in left.values.chunks_exact(left.columns).zip(self.values.chunks_exact_mut(right.columns)) {
            for (&factor, right) in row.iter().zip(right.values.chunks_exact(right.columns)) {
                if factor != 0.0 {
                    out.iter_mut().zip(right).for_each(|(out, value)| *out += factor * value);
                }
            }
        }
    }

    /// `self += left · rightᵀ`.
    pub fn add_product_back(&mut self, left: &Self, right: &Self) {
        assert!(left.columns == right.columns && self.rows == left.rows && self.columns == right.rows);
        for (row, out) in left.values.chunks_exact(left.columns).zip(self.values.chunks_exact_mut(right.rows)) {
            for (out, right) in out.iter_mut().zip(right.values.chunks_exact(right.columns)) {
                *out += row.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
            }
        }
    }

    /// `self += leftᵀ · right`.
    pub fn add_front_product(&mut self, left: &Self, right: &Self) {
        assert!(left.rows == right.rows && self.rows == left.columns && self.columns == right.columns);
        for (left, right) in left.values.chunks_exact(left.columns).zip(right.values.chunks_exact(right.columns)) {
            for (&factor, out) in left.iter().zip(self.values.chunks_exact_mut(right.len())) {
                if factor != 0.0 {
                    out.iter_mut().zip(right).for_each(|(out, value)| *out += factor * value);
                }
            }
        }
    }

    pub fn add(&mut self, other: &Self, factor: f64) {
        self.values.iter_mut().zip(&other.values).for_each(|(own, value)| *own += factor * value);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Place(pub usize);

#[derive(Clone, Copy, Debug)]
enum Step {
    Leaf,
    /// `left · right` and `left · rightᵀ`.
    Product(usize, usize),
    ProductBack(usize, usize),
    /// `x ↦ J x` on every row, `(u, v) ↦ (−v, u)` on each pair of channels, times the sign.
    Turn(usize, f64),
    /// `x · conj(y)` or `x · y`, column by column, of complex rows.
    Complex(usize, usize, bool),
    /// `|x|` of a complex row, column by column, and `|x|²`.
    Modulus(usize),
    Square(usize),
    Times(usize, usize),
    Sum(usize, f64, usize, f64),
    /// The sum of the products of the entries.
    Dot(usize, usize),
    Total(usize),
    Logarithm(usize),
}

#[derive(Default)]
pub struct Graph {
    steps: Vec<(Step, Matrix)>,
}

impl Graph {
    fn push(&mut self, step: Step, value: Matrix) -> Place {
        self.steps.push((step, value));
        Place(self.steps.len() - 1)
    }

    fn at(&self, place: usize) -> &Matrix {
        &self.steps[place].1
    }

    pub fn value(&self, place: Place) -> f64 {
        self.at(place.0).values[0]
    }

    pub fn leaf(&mut self, value: Matrix) -> Place {
        self.push(Step::Leaf, value)
    }

    pub fn product(&mut self, left: Place, right: Place) -> Place {
        let mut out = Matrix::zeros(self.at(left.0).rows, self.at(right.0).columns);
        out.add_product(self.at(left.0), self.at(right.0));
        self.push(Step::Product(left.0, right.0), out)
    }

    pub fn product_back(&mut self, left: Place, right: Place) -> Place {
        let mut out = Matrix::zeros(self.at(left.0).rows, self.at(right.0).rows);
        out.add_product_back(self.at(left.0), self.at(right.0));
        self.push(Step::ProductBack(left.0, right.0), out)
    }

    fn turned(matrix: &Matrix, sign: f64) -> Matrix {
        let values = matrix.values.chunks_exact(2).flat_map(|pair| [-sign * pair[1], sign * pair[0]]).collect();
        Matrix::new(matrix.rows, matrix.columns, values)
    }

    /// `J x`, or `Jᵀ x = −J x` when `sign` is −1.
    pub fn turn(&mut self, from: Place, sign: f64) -> Place {
        let out = Self::turned(self.at(from.0), sign);
        self.push(Step::Turn(from.0, sign), out)
    }

    fn multiplied(left: &Matrix, right: &Matrix, conjugate: bool) -> Matrix {
        let (columns, sign) = (left.columns, if conjugate { -1.0 } else { 1.0 });
        let mut out = Matrix::zeros(2, columns);
        for column in 0..columns {
            let (a, b) = (left.values[column], left.values[columns + column]);
            let (c, d) = (right.values[column], sign * right.values[columns + column]);
            out.values[column] = a * c - b * d;
            out.values[columns + column] = a * d + b * c;
        }
        out
    }

    pub fn complex(&mut self, left: Place, right: Place, conjugate: bool) -> Place {
        let out = Self::multiplied(self.at(left.0), self.at(right.0), conjugate);
        self.push(Step::Complex(left.0, right.0, conjugate), out)
    }

    pub fn square(&mut self, from: Place) -> Place {
        let (value, columns) = (self.at(from.0), self.at(from.0).columns);
        let squares = (0..columns).map(|at| value.values[at].powi(2) + value.values[columns + at].powi(2)).collect();
        self.push(Step::Square(from.0), Matrix::new(1, columns, squares))
    }

    pub fn modulus(&mut self, from: Place) -> Place {
        let (value, columns) = (self.at(from.0), self.at(from.0).columns);
        let sizes = (0..columns).map(|at| value.values[at].hypot(value.values[columns + at])).collect();
        self.push(Step::Modulus(from.0), Matrix::new(1, columns, sizes))
    }

    pub fn times(&mut self, left: Place, right: Place) -> Place {
        let (left_value, right_value) = (self.at(left.0), self.at(right.0));
        let values = left_value.values.iter().zip(&right_value.values).map(|(left, right)| left * right).collect();
        let out = Matrix::new(left_value.rows, left_value.columns, values);
        self.push(Step::Times(left.0, right.0), out)
    }

    pub fn sum(&mut self, left: Place, first: f64, right: Place, second: f64) -> Place {
        let mut out = Matrix::zeros(self.at(left.0).rows, self.at(left.0).columns);
        out.add(self.at(left.0), first);
        out.add(self.at(right.0), second);
        self.push(Step::Sum(left.0, first, right.0, second), out)
    }

    pub fn dot(&mut self, left: Place, right: Place) -> Place {
        let value = self.at(left.0).values.iter().zip(&self.at(right.0).values).map(|(l, r)| l * r).sum();
        self.push(Step::Dot(left.0, right.0), Matrix::new(1, 1, vec![value]))
    }

    pub fn total(&mut self, from: Place) -> Place {
        let value = self.at(from.0).values.iter().sum();
        self.push(Step::Total(from.0), Matrix::new(1, 1, vec![value]))
    }

    pub fn logarithm(&mut self, from: Place) -> Place {
        let value = self.value(from).ln();
        self.push(Step::Logarithm(from.0), Matrix::new(1, 1, vec![value]))
    }

    /// The slopes of the number at `outcome` in every leaf asked for.
    pub fn slopes(&self, outcome: Place, leaves: &[Place]) -> Vec<Matrix> {
        let mut slopes: Vec<Option<Matrix>> = vec![None; outcome.0 + 1];
        slopes[outcome.0] = Some(Matrix::new(1, 1, vec![1.0]));
        for place in (0..=outcome.0).rev() {
            let (step, value) = &self.steps[place];
            if matches!(step, Step::Leaf) {
                continue;
            }
            let Some(slope) = slopes[place].take() else { continue };
            let mut reach = |target: usize, change: &dyn Fn(&mut Matrix)| {
                let shape = self.at(target);
                change(slopes[target].get_or_insert_with(|| Matrix::zeros(shape.rows, shape.columns)));
            };
            match *step {
                Step::Leaf => {}
                Step::Product(left, right) => {
                    reach(left, &|out| out.add_product_back(&slope, self.at(right)));
                    reach(right, &|out| out.add_front_product(self.at(left), &slope));
                }
                Step::ProductBack(left, right) => {
                    reach(left, &|out| out.add_product(&slope, self.at(right)));
                    reach(right, &|out| out.add_front_product(&slope, self.at(left)));
                }
                Step::Turn(from, sign) => reach(from, &|out| out.add(&Self::turned(&slope, -sign), 1.0)),
                Step::Complex(left, right, conjugate) => {
                    reach(left, &|out| out.add(&Self::multiplied(&slope, self.at(right), !conjugate), 1.0));
                    if conjugate {
                        // Re⟨s, x ȳ⟩ = Re⟨y, s̄ x⟩.
                        reach(right, &|out| out.add(&Self::multiplied(self.at(left), &slope, true), 1.0));
                    } else {
                        reach(right, &|out| out.add(&Self::multiplied(&slope, self.at(left), true), 1.0));
                    }
                }
                Step::Square(from) => reach(from, &|out| {
                    let columns = slope.columns;
                    for (at, own) in self.at(from).values.iter().enumerate() {
                        out.values[at] += 2.0 * own * slope.values[at % columns];
                    }
                }),
                Step::Modulus(from) => reach(from, &|out| {
                    let columns = slope.columns;
                    for (at, own) in self.at(from).values.iter().enumerate() {
                        let size = value.values[at % columns];
                        out.values[at] += if size > 0.0 { own / size * slope.values[at % columns] } else { 0.0 };
                    }
                }),
                Step::Times(left, right) => {
                    for (target, other) in [(left, right), (right, left)] {
                        reach(target, &|out| {
                            for ((out, slope), other) in
                                out.values.iter_mut().zip(&slope.values).zip(&self.at(other).values)
                            {
                                *out += slope * other;
                            }
                        });
                    }
                }
                Step::Sum(left, first, right, second) => {
                    reach(left, &|out| out.add(&slope, first));
                    reach(right, &|out| out.add(&slope, second));
                }
                Step::Dot(left, right) => {
                    reach(left, &|out| out.add(self.at(right), slope.values[0]));
                    reach(right, &|out| out.add(self.at(left), slope.values[0]));
                }
                Step::Total(from) => reach(from, &|out| out.values.iter_mut().for_each(|own| *own += slope.values[0])),
                Step::Logarithm(from) => reach(from, &|out| out.values[0] += slope.values[0] / self.at(from).values[0]),
            }
        }
        leaves
            .iter()
            .map(|leaf| {
                let shape = self.at(leaf.0);
                slopes
                    .get_mut(leaf.0)
                    .and_then(Option::take)
                    .unwrap_or_else(|| Matrix::zeros(shape.rows, shape.columns))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn waving(rows: usize, columns: usize, seed: usize) -> Matrix {
        Matrix::new(
            rows,
            columns,
            (0..rows * columns).map(|at| ((at * 7 + seed * 5) % 13) as f64 / 6.0 - 0.9).collect(),
        )
    }

    /// Every step in one formula, against central differences.
    #[test]
    fn slopes_are_differences() {
        let formula = |leaves: &[Matrix; 3]| {
            let mut graph = Graph::default();
            let places = leaves.clone().map(|leaf| graph.leaf(leaf));
            let [wave, up, down] = places;
            let first = graph.product(wave, up);
            let turned = graph.turn(wave, 1.0);
            let second = graph.product(turned, up);
            let third = graph.product_back(wave, down);
            let (inner, outer) = (graph.complex(second, third, false), graph.complex(first, third, true));
            let (drive, sizes) = (graph.dot(first, inner), graph.modulus(outer));
            let squares = graph.square(second);
            let mixed = graph.times(sizes, squares);
            let total = graph.total(mixed);
            let logarithm = graph.logarithm(total);
            let outcome = graph.sum(logarithm, 0.7, drive, -1.3);
            (graph.value(outcome), graph.slopes(outcome, &places))
        };
        let leaves = [waving(2, 6, 1), waving(6, 5, 2), waving(5, 6, 3)];
        let (_, slopes) = formula(&leaves);
        for which in 0..3 {
            for at in 0..leaves[which].values.len() {
                let moved = |step: f64| {
                    let mut leaves = leaves.clone();
                    leaves[which].values[at] += step;
                    formula(&leaves).0
                };
                let numerical = (moved(1e-5) - moved(-1e-5)) / 2e-5;
                assert!((slopes[which].values[at] - numerical).abs() < 1e-6 * numerical.abs().max(1.0), "{which} {at}");
            }
        }
    }
}
