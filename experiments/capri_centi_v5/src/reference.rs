//! Capri-Centi v5 in f64 on the CPU, forward and back, written out as plainly as it goes: what the GPU's kernels are
//! held to. Small shapes only.

use crate::layout::{Canvas, Order, PIXELS, Slot, digit_token, is_text, pixel_token};
use crate::model::{BOUND, Config, EPSILON, Layout, Rows, angle_base};

/// A matrix of `rows` rows of `columns` values.
#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self { rows, columns, values: vec![0.0; rows * columns] }
    }

    pub fn row(&self, row: usize) -> &[f64] {
        &self.values[row * self.columns..(row + 1) * self.columns]
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.values[row * self.columns..(row + 1) * self.columns]
    }

    /// `self · weight`, the weight `[columns][outputs]` at `at` of `parameters`.
    fn times(&self, parameters: &[f64], at: usize, outputs: usize) -> Matrix {
        let mut product = Matrix::zeros(self.rows, outputs);
        for row in 0..self.rows {
            let input = self.row(row);
            let output = product.row_mut(row);
            for (index, &value) in input.iter().enumerate() {
                let weights = &parameters[at + index * outputs..at + (index + 1) * outputs];
                for (sum, &weight) in output.iter_mut().zip(weights) {
                    *sum += value * weight;
                }
            }
        }
        product
    }

    /// `self · weightᵀ`, the weight `[outputs][columns]` at `at`.
    fn times_transposed(&self, parameters: &[f64], at: usize, outputs: usize) -> Matrix {
        let mut product = Matrix::zeros(self.rows, outputs);
        for row in 0..self.rows {
            let input = self.row(row);
            for output in 0..outputs {
                let weights = &parameters[at + output * self.columns..at + (output + 1) * self.columns];
                product.values[row * outputs + output] = input.iter().zip(weights).map(|(a, b)| a * b).sum();
            }
        }
        product
    }
}

/// `gradient[at..] += inputᵀ · output_gradient`, of a weight `[input.columns][output_gradient.columns]`.
fn add_weight_gradient(gradient: &mut [f64], at: usize, input: &Matrix, output_gradient: &Matrix) {
    let outputs = output_gradient.columns;
    for row in 0..input.rows {
        let out = output_gradient.row(row);
        for (index, &value) in input.row(row).iter().enumerate() {
            let target = &mut gradient[at + index * outputs..at + (index + 1) * outputs];
            for (sum, &delta) in target.iter_mut().zip(out) {
                *sum += value * delta;
            }
        }
    }
}

/// `x / rms(x)` and `1 / rms(x)`, the RMS with ε.
fn normalize(row: &[f64]) -> (Vec<f64>, f64) {
    let inverse = 1.0 / (row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64 + EPSILON).sqrt();
    (row.iter().map(|x| x * inverse).collect(), inverse)
}

/// The gradient of `x` from that of `x / rms(x)`: `inverse dy − x inverse³ (dy·x) / n`.
fn normalize_back(row: &[f64], inverse: f64, gradient: &[f64]) -> Vec<f64> {
    let dot: f64 = row.iter().zip(gradient).map(|(x, g)| x * g).sum();
    let correction = inverse * inverse * inverse * dot / row.len() as f64;
    row.iter().zip(gradient).map(|(x, g)| inverse * g - x * correction).collect()
}

pub fn bounded_silu(u: f64) -> f64 {
    BOUND * (u / BOUND).tanh() / (1.0 + (-u).exp())
}

pub fn bounded_silu_derivative(u: f64) -> f64 {
    let sigma = 1.0 / (1.0 + (-u).exp());
    let tangent = (u / BOUND).tanh();
    sigma * ((1.0 - tangent * tangent) + BOUND * tangent * (1.0 - sigma))
}

/// The rows of one sequence: their positions and the causal index of each, which sets ln(t + e).
pub struct Sequence<'a> {
    pub positions: &'a [(u32, u32)],
    pub causal: &'a [u32],
}

/// A visit's keys and values of the rows another sequence reads first, heads first: `[heads][rows][16]`, and how many
/// of them it reads.
#[derive(Clone)]
pub struct Prefix {
    pub keys: Vec<f64>,
    pub values: Vec<f64>,
    pub rows: usize,
    pub visible: usize,
}

/// What one visit keeps for its backward pass.
pub struct Visit {
    input: Matrix,
    /// W_qkv's output before the RMS and the rotation.
    projected: Matrix,
    /// q, k, v heads first, `[heads][rows][16]`, q and k normalized and rotated.
    queries: Vec<f64>,
    keys: Vec<f64>,
    values: Vec<f64>,
    angles: Vec<f64>,
    /// `[heads][rows][keys seen]`: the attention's weights.
    weights: Vec<Vec<f64>>,
    scales: Vec<f64>,
    attended: Matrix,
    output: Matrix,
    output_inverse: Vec<f64>,
    middle: Matrix,
    up: Matrix,
    activated: Matrix,
    down: Matrix,
    down_inverse: Vec<f64>,
}

pub struct Model<'a> {
    pub config: Config,
    pub layout: Layout,
    pub parameters: &'a [f64],
    /// Ê = rms(Emb), `[vocabulary][width]`, and the inverse RMS of each row.
    pub table: Matrix,
    table_inverse: Vec<f64>,
}

/// The gradient of a stack of visits: of its input rows, and of the prefixes it read.
pub struct StackGradient {
    pub input: Matrix,
    prefix_keys: Vec<Vec<f64>>,
    prefix_values: Vec<Vec<f64>>,
}

impl<'a> Model<'a> {
    pub fn new(config: Config, parameters: &'a [f64]) -> Self {
        let layout = config.layout();
        let width = config.width;
        let vocabulary = config.vocabulary;
        let mut table = Matrix::zeros(vocabulary, width);
        let mut table_inverse = vec![0.0; vocabulary];
        for token in 0..vocabulary {
            let row = &parameters[layout.embedding + token * width..layout.embedding + (token + 1) * width];
            let (normalized, inverse) = normalize(row);
            table.row_mut(token).copy_from_slice(&normalized);
            table_inverse[token] = inverse;
        }
        Self { config, layout, parameters, table, table_inverse }
    }

    /// Adds Emb's gradient to `gradient` from Ê's, `table_gradient`, through Ê = rms(Emb).
    pub fn embedding_gradient(&self, table_gradient: &Matrix, gradient: &mut [f64]) {
        let width = self.config.width;
        for token in 0..self.config.vocabulary {
            let at = self.layout.embedding + token * width;
            let row = &self.parameters[at..at + width];
            let back = normalize_back(row, self.table_inverse[token], table_gradient.row(token));
            for (target, value) in gradient[at..at + width].iter_mut().zip(back) {
                *target += value;
            }
        }
    }

    fn angles(&self, sequence: &Sequence) -> Vec<f64> {
        let bands = self.config.bands();
        let delta = &self.parameters[self.layout.delta..self.layout.delta + bands];
        let mut angles = Vec::with_capacity(sequence.positions.len() * bands);
        for &(y, x) in sequence.positions {
            for band in 0..bands {
                let coordinate = if band % 2 == 0 { y } else { x };
                let base = f64::from(angle_base(self.config.head_width(), band));
                angles.push(f64::from(coordinate) * (delta[band] + base).exp());
            }
        }
        angles
    }

    /// Visits `visit` of the block it names over `input`, reading `prefix` before the rows' own keys.
    fn visit_forward(&self, visit: usize, input: Matrix, sequence: &Sequence, prefix: Option<&Prefix>) -> Visit {
        let config = &self.config;
        let (width, heads, inner) = (config.width, config.heads, config.inner);
        let head_width = config.head_width();
        let bands = config.bands();
        let block = config.visits()[visit];
        let gamma = config.gamma();
        let rows = input.rows;
        let projected = input.times(self.parameters, self.layout.query_key_value[block], 3 * width);
        let angles = self.angles(sequence);
        let mut queries = vec![0.0; heads * rows * head_width];
        let mut keys = vec![0.0; heads * rows * head_width];
        let mut values = vec![0.0; heads * rows * head_width];
        for row in 0..rows {
            for head in 0..heads {
                let source = projected.row(row);
                let at = (head * rows + row) * head_width;
                for (part, target) in [(0, &mut queries), (1, &mut keys)] {
                    let raw = &source[part * width + head * head_width..part * width + (head + 1) * head_width];
                    let (normalized, _) = normalize(raw);
                    for band in 0..bands {
                        let angle = angles[row * bands + band];
                        let (sine, cosine) = angle.sin_cos();
                        let (low, high) = (normalized[band], normalized[band + bands]);
                        target[at + band] = cosine * low - sine * high;
                        target[at + band + bands] = sine * low + cosine * high;
                    }
                }
                values[at..at + head_width]
                    .copy_from_slice(&source[2 * width + head * head_width..2 * width + (head + 1) * head_width]);
            }
        }
        let gain = &self.parameters[self.layout.gain[block]..self.layout.gain[block] + heads];
        let mut weights = vec![Vec::new(); heads * rows];
        let mut scales = vec![0.0; heads * rows];
        let mut attended = Matrix::zeros(rows, width);
        let visible = prefix.map_or(0, |prefix| prefix.visible);
        for head in 0..heads {
            for row in 0..rows {
                let scale = gain[head] * (f64::from(sequence.causal[row]) + std::f64::consts::E).ln()
                    / (head_width as f64).sqrt();
                let query = &queries[(head * rows + row) * head_width..(head * rows + row + 1) * head_width];
                let key_of = |index: usize| -> &[f64] {
                    if index < visible {
                        let prefix = prefix.expect("a prefix key");
                        &prefix.keys
                            [(head * prefix.rows + index) * head_width..(head * prefix.rows + index + 1) * head_width]
                    } else {
                        let own = index - visible;
                        &keys[(head * rows + own) * head_width..(head * rows + own + 1) * head_width]
                    }
                };
                let count = visible + row + 1;
                let scores: Vec<f64> = (0..count)
                    .map(|index| scale * query.iter().zip(key_of(index)).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exponentials: Vec<f64> = scores.iter().map(|score| (score - most).exp()).collect();
                let total: f64 = exponentials.iter().sum();
                let probabilities: Vec<f64> = exponentials.iter().map(|value| value / total).collect();
                let out = &mut attended.row_mut(row)[head * head_width..(head + 1) * head_width];
                for (index, &probability) in probabilities.iter().enumerate() {
                    let value = if index < visible {
                        let prefix = prefix.expect("a prefix value");
                        &prefix.values
                            [(head * prefix.rows + index) * head_width..(head * prefix.rows + index + 1) * head_width]
                    } else {
                        let own = index - visible;
                        &values[(head * rows + own) * head_width..(head * rows + own + 1) * head_width]
                    };
                    for (sum, &component) in out.iter_mut().zip(value) {
                        *sum += probability * component;
                    }
                }
                weights[head * rows + row] = probabilities;
                scales[head * rows + row] = scale;
            }
        }
        let output = attended.times(self.parameters, self.layout.output[block], width);
        let mut middle = input.clone();
        let mut output_inverse = vec![0.0; rows];
        for row in 0..rows {
            let (normalized, inverse) = normalize(output.row(row));
            output_inverse[row] = inverse;
            for (target, value) in middle.row_mut(row).iter_mut().zip(normalized) {
                *target += gamma * value;
            }
        }
        let up = middle.times(self.parameters, self.layout.up[block], inner);
        let activated = Matrix { rows, columns: inner, values: up.values.iter().map(|&u| bounded_silu(u)).collect() };
        let down = activated.times(self.parameters, self.layout.down[block], width);
        let mut down_inverse = vec![0.0; rows];
        for row in 0..rows {
            down_inverse[row] = normalize(down.row(row)).1;
        }
        Visit {
            input,
            projected,
            queries,
            keys,
            values,
            angles,
            weights,
            scales,
            attended,
            output,
            output_inverse,
            middle,
            up,
            activated,
            down,
            down_inverse,
        }
    }

    fn visit_output(&self, visit: &Visit) -> Matrix {
        let gamma = self.config.gamma();
        let mut next = visit.middle.clone();
        for row in 0..next.rows {
            let inverse = visit.down_inverse[row];
            for (target, &value) in next.row_mut(row).iter_mut().zip(visit.down.row(row)) {
                *target += gamma * value * inverse;
            }
        }
        next
    }

    /// The visits in turn; `prefixes[visit]` is what each reads first.
    pub fn stack_forward(
        &self,
        input: Matrix,
        sequence: &Sequence,
        prefixes: Option<&[Prefix]>,
    ) -> (Vec<Visit>, Matrix) {
        let mut visits = Vec::new();
        let mut current = input;
        for visit in 0..self.config.visits().len() {
            let state = self.visit_forward(visit, current, sequence, prefixes.map(|all| &all[visit]));
            current = self.visit_output(&state);
            visits.push(state);
        }
        (visits, current)
    }

    /// The keys and values of each visit of a stack, as a prefix of `visible` rows.
    fn prefixes_of(&self, visits: &[Visit], visible: usize) -> Vec<Prefix> {
        visits
            .iter()
            .map(|visit| Prefix {
                keys: visit.keys.clone(),
                values: visit.values.clone(),
                rows: visit.input.rows,
                visible,
            })
            .collect()
    }

    /// The backward pass of one visit from `next_gradient`, ∂L/∂X_{e+1}: gives ∂L/∂X_e, adds the parameters' gradients
    /// to `gradient`, and the prefix's to `prefix_keys` and `prefix_values`. `extra_keys`, `extra_values` join the
    /// gradients of the rows' own keys and values: what readers of them as a prefix gave.
    #[allow(clippy::too_many_arguments)]
    fn visit_backward(
        &self,
        visit_index: usize,
        visit: &Visit,
        next_gradient: &Matrix,
        sequence: &Sequence,
        prefix: Option<&Prefix>,
        gradient: &mut [f64],
        prefix_gradient: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
        extra: Option<(&[f64], &[f64])>,
    ) -> Matrix {
        let config = &self.config;
        let (width, heads, inner) = (config.width, config.heads, config.inner);
        let head_width = config.head_width();
        let bands = config.bands();
        let block = config.visits()[visit_index];
        let gamma = config.gamma();
        let rows = visit.input.rows;
        let layout = &self.layout;
        // X' = Y + γ rms(f(Y W_up) W_down)
        let mut down_gradient = Matrix::zeros(rows, width);
        for row in 0..rows {
            let back = normalize_back(visit.down.row(row), visit.down_inverse[row], next_gradient.row(row));
            for (target, value) in down_gradient.row_mut(row).iter_mut().zip(back) {
                *target = gamma * value;
            }
        }
        add_weight_gradient(gradient, layout.down[block], &visit.activated, &down_gradient);
        let mut up_gradient = down_gradient.times_transposed(self.parameters, layout.down[block], inner);
        for (value, &u) in up_gradient.values.iter_mut().zip(&visit.up.values) {
            *value *= bounded_silu_derivative(u);
        }
        add_weight_gradient(gradient, layout.up[block], &visit.middle, &up_gradient);
        let mut middle_gradient = up_gradient.times_transposed(self.parameters, layout.up[block], width);
        for (value, &direct) in middle_gradient.values.iter_mut().zip(&next_gradient.values) {
            *value += direct;
        }
        // Y = X + γ rms(att W_O)
        let mut output_gradient = Matrix::zeros(rows, width);
        for row in 0..rows {
            let back = normalize_back(visit.output.row(row), visit.output_inverse[row], middle_gradient.row(row));
            for (target, value) in output_gradient.row_mut(row).iter_mut().zip(back) {
                *target = gamma * value;
            }
        }
        add_weight_gradient(gradient, layout.output[block], &visit.attended, &output_gradient);
        let attended_gradient = output_gradient.times_transposed(self.parameters, layout.output[block], width);
        // att = attention(q, k, v, prefix)
        let visible = prefix.map_or(0, |prefix| prefix.visible);
        let mut query_gradient = vec![0.0; heads * rows * head_width];
        let mut key_gradient = vec![0.0; heads * rows * head_width];
        let mut value_gradient = vec![0.0; heads * rows * head_width];
        if let Some((keys, values)) = extra {
            for (target, value) in key_gradient.iter_mut().zip(keys) {
                *target += value;
            }
            for (target, value) in value_gradient.iter_mut().zip(values) {
                *target += value;
            }
        }
        let mut prefix_gradient = prefix_gradient;
        for head in 0..heads {
            let mut gain_gradient = 0.0;
            for row in 0..rows {
                let probabilities = &visit.weights[head * rows + row];
                let scale = visit.scales[head * rows + row];
                let at = (head * rows + row) * head_width;
                let query = &visit.queries[at..at + head_width];
                let output_row = &attended_gradient.row(row)[head * head_width..(head + 1) * head_width];
                let attended_row = &visit.attended.row(row)[head * head_width..(head + 1) * head_width];
                let diagonal: f64 = output_row.iter().zip(attended_row).map(|(a, b)| a * b).sum();
                let mut scale_gradient = 0.0;
                for (index, &probability) in probabilities.iter().enumerate() {
                    let (key, value) = if index < visible {
                        let prefix = prefix.expect("a prefix");
                        let at = (head * prefix.rows + index) * head_width;
                        (&prefix.keys[at..at + head_width], &prefix.values[at..at + head_width])
                    } else {
                        let at = (head * rows + index - visible) * head_width;
                        (&visit.keys[at..at + head_width], &visit.values[at..at + head_width])
                    };
                    let value_dot: f64 = output_row.iter().zip(value).map(|(a, b)| a * b).sum();
                    let score_gradient = probability * (value_dot - diagonal);
                    let dot: f64 = query.iter().zip(key).map(|(a, b)| a * b).sum();
                    scale_gradient += score_gradient * dot;
                    for channel in 0..head_width {
                        query_gradient[at + channel] += scale * score_gradient * key[channel];
                    }
                    let (key_target, value_target, key_at) = if index < visible {
                        let prefix = prefix.expect("a prefix");
                        let (keys, values) = prefix_gradient.as_mut().expect("a prefix's gradient");
                        (&mut **keys, &mut **values, (head * prefix.rows + index) * head_width)
                    } else {
                        (&mut key_gradient, &mut value_gradient, (head * rows + index - visible) * head_width)
                    };
                    for channel in 0..head_width {
                        key_target[key_at + channel] += scale * score_gradient * query[channel];
                        value_target[key_at + channel] += probability * output_row[channel];
                    }
                }
                let lambda = (f64::from(sequence.causal[row]) + std::f64::consts::E).ln();
                gain_gradient += scale_gradient * lambda / (head_width as f64).sqrt();
            }
            gradient[layout.gain[block] + head] += gain_gradient;
        }
        // q, k, v = rotate(rms(X W_qkv), θ)
        let mut projected_gradient = Matrix::zeros(rows, 3 * width);
        for row in 0..rows {
            for head in 0..heads {
                let at = (head * rows + row) * head_width;
                for (part, rotated, rotated_gradient) in
                    [(0, &visit.queries, &query_gradient), (1, &visit.keys, &key_gradient)]
                {
                    let raw = &visit.projected.row(row)
                        [part * width + head * head_width..part * width + (head + 1) * head_width];
                    let (_, inverse) = normalize(raw);
                    let mut normalized_gradient = vec![0.0; head_width];
                    for band in 0..bands {
                        let angle = visit.angles[row * bands + band];
                        let (sine, cosine) = angle.sin_cos();
                        let (low, high) = (rotated_gradient[at + band], rotated_gradient[at + band + bands]);
                        normalized_gradient[band] = cosine * low + sine * high;
                        normalized_gradient[band + bands] = cosine * high - sine * low;
                        let angle_gradient = high * rotated[at + band] - low * rotated[at + band + bands];
                        gradient[layout.delta + band] += angle_gradient * angle;
                    }
                    let back = normalize_back(raw, inverse, &normalized_gradient);
                    projected_gradient.row_mut(row)
                        [part * width + head * head_width..part * width + (head + 1) * head_width]
                        .copy_from_slice(&back);
                }
                projected_gradient.row_mut(row)[2 * width + head * head_width..2 * width + (head + 1) * head_width]
                    .copy_from_slice(&value_gradient[at..at + head_width]);
            }
        }
        add_weight_gradient(gradient, layout.query_key_value[block], &visit.input, &projected_gradient);
        let mut input_gradient =
            projected_gradient.times_transposed(self.parameters, layout.query_key_value[block], width);
        for (value, &direct) in input_gradient.values.iter_mut().zip(&middle_gradient.values) {
            *value += direct;
        }
        input_gradient
    }

    /// The backward pass of a stack, from ∂L/∂X_E; `extras[visit]` join its keys' and values' gradients.
    pub fn stack_backward(
        &self,
        visits: &[Visit],
        output_gradient: Matrix,
        sequence: &Sequence,
        prefixes: Option<&[Prefix]>,
        extras: Option<&[(Vec<f64>, Vec<f64>)]>,
        gradient: &mut [f64],
    ) -> StackGradient {
        let mut current = output_gradient;
        let count = visits.len();
        let mut prefix_keys = vec![Vec::new(); count];
        let mut prefix_values = vec![Vec::new(); count];
        for visit in (0..count).rev() {
            let prefix = prefixes.map(|all| &all[visit]);
            let mut keys = vec![0.0; prefix.map_or(0, |prefix| prefix.keys.len())];
            let mut values = vec![0.0; keys.len()];
            let extra = extras.map(|all| (all[visit].0.as_slice(), all[visit].1.as_slice()));
            current = self.visit_backward(
                visit,
                &visits[visit],
                &current,
                sequence,
                prefix,
                gradient,
                prefix.map(|_| (&mut keys, &mut values)),
                extra,
            );
            prefix_keys[visit] = keys;
            prefix_values[visit] = values;
        }
        StackGradient { input: current, prefix_keys, prefix_values }
    }

    /// Logits `X Êᵀ` of rows, their cross-entropies against `targets` weighted by `weight`, and their gradient into
    /// `rows_gradient` and the table's; the unweighted sums of the text's and of the image's go to `sums`.
    pub fn cross_entropy(
        &self,
        rows: &Matrix,
        targets: &[u32],
        weight: f64,
        sums: &mut [f64; 2],
        table_gradient: &mut Matrix,
    ) -> Matrix {
        let width = self.config.width;
        let mut rows_gradient = Matrix::zeros(rows.rows, width);
        for row in 0..rows.rows {
            let input = rows.row(row);
            let logits: Vec<f64> = (0..self.config.vocabulary)
                .map(|token| input.iter().zip(self.table.row(token)).map(|(a, b)| a * b).sum())
                .collect();
            let most = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logits.iter().map(|logit| (logit - most).exp()).sum();
            let log_sum = most + total.ln();
            let target = targets[row] as usize;
            sums[if is_text(targets[row]) { 0 } else { 1 }] += log_sum - logits[target];
            for token in 0..self.config.vocabulary {
                let delta = weight * ((logits[token] - log_sum).exp() - if token == target { 1.0 } else { 0.0 });
                for channel in 0..width {
                    rows_gradient.values[row * width + channel] += delta * self.table.values[token * width + channel];
                    table_gradient.values[token * width + channel] += delta * input[channel];
                }
            }
        }
        rows_gradient
    }
}

/// What a batch gives: the sums of the cross-entropies, recognition L_text and L_img, drawing L_text and L_img, and the
/// gradient of `Σ CE / B`.
pub struct Result {
    pub sums: [f64; 4],
    pub gradient: Vec<f64>,
}

/// The gradient of `(L_text + L_img) / B` over images `[B][height · width]` of digits `labels`: the even examples
/// recognize, the odd ones draw.
pub fn gradient(config: &Config, parameters: &[f64], images: &[Vec<u8>], labels: &[u32]) -> Result {
    let model = Model::new(*config, parameters);
    let canvas = Canvas::new(config.image_height, config.image_width);
    let orders = [Order::new(&canvas, false), Order::new(&canvas, true)];
    let rows_of = Rows::new(&canvas, &orders);
    let tiles = canvas.tiles;
    let width = config.width;
    let batch = images.len();
    let weight = 1.0 / batch as f64;
    let mut gradient = vec![0.0; model.layout.total];
    let mut table_gradient = Matrix::zeros(config.vocabulary, width);
    let mut sums = [0.0; 4];
    let tile_causal: Vec<u32> = (0..PIXELS as u32).collect();
    for (example, image) in images.iter().enumerate() {
        let drawing = example % 2 == 1;
        let order = &orders[usize::from(drawing)];
        let digit = labels[example];
        let mut bytes = vec![0u8; tiles * PIXELS];
        canvas.tiles_of(image, &mut bytes);
        // Pass 1: each tile alone.
        let mut encoded = Vec::new();
        let mut tile_rows = Matrix::zeros(tiles, width);
        let mut tile_inverse = vec![0.0; tiles];
        for tile in 0..tiles {
            let walk = canvas.walk[tile];
            let sequence = Sequence { positions: &rows_of.tile_positions[walk], causal: &tile_causal };
            let input = pixel_rows(&model, &bytes[tile * PIXELS..(tile + 1) * PIXELS]);
            let (visits, output) = model.stack_forward(input, &sequence, None);
            let (normalized, inverse) = normalize(output.row(PIXELS - 1));
            tile_rows.row_mut(tile).copy_from_slice(&normalized);
            tile_inverse[tile] = inverse;
            encoded.push((visits, output));
        }
        // Pass 2: the main stream, then each fork over the main stream's rows before its tile.
        let main_causal: Vec<u32> = (0..order.rows() as u32).collect();
        let main_sequence = Sequence { positions: &rows_of.main_positions[usize::from(drawing)], causal: &main_causal };
        let mut main_input = Matrix::zeros(order.rows(), width);
        for (row, slot) in order.slots.iter().enumerate() {
            let source = match *slot {
                Slot::Token(token) => model.table.row(token as usize),
                Slot::Digit => model.table.row(digit_token(digit) as usize),
                Slot::Tile(tile) => tile_rows.row(tile),
            };
            main_input.row_mut(row).copy_from_slice(source);
        }
        let (main_visits, main_output) = model.stack_forward(main_input, &main_sequence, None);
        let mut extras: Vec<(Vec<f64>, Vec<f64>)> =
            main_visits.iter().map(|visit| (vec![0.0; visit.keys.len()], vec![0.0; visit.values.len()])).collect();
        let mut part = [0.0; 2];
        let order_index = usize::from(drawing);
        for tile in 0..tiles {
            let positions = &rows_of.fork_positions[order_index][tile * PIXELS..(tile + 1) * PIXELS];
            let causal = &rows_of.fork_causal[order_index][tile * PIXELS..(tile + 1) * PIXELS];
            let sequence = Sequence { positions, causal };
            let prefixes = model.prefixes_of(&main_visits, order.visible(tile));
            let input = pixel_rows(&model, &bytes[tile * PIXELS..(tile + 1) * PIXELS]);
            let (visits, output) = model.stack_forward(input, &sequence, Some(&prefixes));
            let targets: Vec<u32> = (0..PIXELS).map(|pixel| order.fork_target(tiles, tile, pixel, &bytes)).collect();
            let output_gradient = model.cross_entropy(&output, &targets, weight, &mut part, &mut table_gradient);
            let back = model.stack_backward(&visits, output_gradient, &sequence, Some(&prefixes), None, &mut gradient);
            for visit in 0..extras.len() {
                for (target, value) in extras[visit].0.iter_mut().zip(&back.prefix_keys[visit]) {
                    *target += value;
                }
                for (target, value) in extras[visit].1.iter_mut().zip(&back.prefix_values[visit]) {
                    *target += value;
                }
            }
            add_pixel_gradient(&mut table_gradient, &bytes[tile * PIXELS..(tile + 1) * PIXELS], &back.input);
        }
        let main_targets: Vec<u32> = (0..order.rows()).map(|row| order.target_token(row, digit, &bytes)).collect();
        let main_gradient = model.cross_entropy(&main_output, &main_targets, weight, &mut part, &mut table_gradient);
        let back =
            model.stack_backward(&main_visits, main_gradient, &main_sequence, None, Some(&extras), &mut gradient);
        let mut tile_gradient = Matrix::zeros(tiles, width);
        for (row, slot) in order.slots.iter().enumerate() {
            let source = back.input.row(row);
            let target = match *slot {
                Slot::Token(token) => table_gradient.row_mut(token as usize),
                Slot::Digit => table_gradient.row_mut(digit_token(digit) as usize),
                Slot::Tile(tile) => tile_gradient.row_mut(tile),
            };
            for (sum, value) in target.iter_mut().zip(source) {
                *sum += value;
            }
        }
        // Pass 1 back, from the tile rows' gradients.
        for (tile, (visits, output)) in encoded.iter().enumerate() {
            let walk = canvas.walk[tile];
            let sequence = Sequence { positions: &rows_of.tile_positions[walk], causal: &tile_causal };
            let mut output_gradient = Matrix::zeros(PIXELS, width);
            let back = normalize_back(output.row(PIXELS - 1), tile_inverse[tile], tile_gradient.row(tile));
            output_gradient.row_mut(PIXELS - 1).copy_from_slice(&back);
            let back = model.stack_backward(visits, output_gradient, &sequence, None, None, &mut gradient);
            add_pixel_gradient(&mut table_gradient, &bytes[tile * PIXELS..(tile + 1) * PIXELS], &back.input);
        }
        sums[2 * order_index] += part[0];
        sums[2 * order_index + 1] += part[1];
    }
    model.embedding_gradient(&table_gradient, &mut gradient);
    Result { sums, gradient }
}

fn pixel_rows(model: &Model, bytes: &[u8]) -> Matrix {
    let mut input = Matrix::zeros(bytes.len(), model.config.width);
    for (row, &byte) in bytes.iter().enumerate() {
        input.row_mut(row).copy_from_slice(model.table.row(pixel_token(byte) as usize));
    }
    input
}

fn add_pixel_gradient(table_gradient: &mut Matrix, bytes: &[u8], input_gradient: &Matrix) {
    for (row, &byte) in bytes.iter().enumerate() {
        for (sum, value) in table_gradient.row_mut(pixel_token(byte) as usize).iter_mut().zip(input_gradient.row(row)) {
            *sum += value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::VOCABULARY;
    use crate::model::initial_parameters;
    use crate::random::MersenneTwister;

    fn images(config: &Config, count: usize, seed: u32) -> (Vec<Vec<u8>>, Vec<u32>) {
        let mut generator = MersenneTwister::new(seed);
        let pixels = config.image_height * config.image_width;
        let images = (0..count)
            .map(|_| {
                (0..pixels)
                    .map(|_| {
                        let draw = generator.next();
                        if draw % 3 == 0 { (draw >> 8) as u8 } else { 255 }
                    })
                    .collect()
            })
            .collect();
        let labels = (0..count).map(|_| generator.next() % 10).collect();
        (images, labels)
    }

    /// The loss of a batch, `Σ CE / B`.
    fn loss(config: &Config, parameters: &[f64], images: &[Vec<u8>], labels: &[u32]) -> f64 {
        let result = gradient(config, parameters, images, labels);
        result.sums.iter().sum::<f64>() / images.len() as f64
    }

    /// The gradient against central differences, at entries of every parameter, on a model of width 32, two heads,
    /// depth 2, and two 10 by 9 images: one recognized, one drawn.
    #[test]
    fn gradient_matches_differences() {
        let config = Config {
            width: 32,
            heads: 2,
            depth: 2,
            inner: 48,
            image_height: 10,
            image_width: 9,
            vocabulary: VOCABULARY,
        };
        let mut parameters: Vec<f64> = initial_parameters(&config, 5).iter().map(|&value| f64::from(value)).collect();
        let layout = config.layout();
        // δ and κ off their first values, so that their gradients are not special.
        for band in 0..config.bands() {
            parameters[layout.delta + band] = 0.1 * band as f64 - 0.15;
        }
        for (block, &gain) in layout.gain.iter().enumerate() {
            for head in 0..config.heads {
                parameters[gain + head] = 1.0 + 0.3 * head as f64 - 0.2 * block as f64;
            }
        }
        let (images, labels) = images(&config, 2, 9);
        let result = gradient(&config, &parameters, &images, &labels);
        let mut checked = Vec::new();
        for (name, size) in layout.sizes(&config) {
            checked.push((name, size));
        }
        let mut offset = 0;
        let step = 1e-5;
        let mut worst: f64 = 0.0;
        for (name, size) in checked {
            for index in [0, size / 3, size - 1] {
                let at = offset + index;
                let mut plus = parameters.clone();
                plus[at] += step;
                let mut minus = parameters.clone();
                minus[at] -= step;
                let difference =
                    (loss(&config, &plus, &images, &labels) - loss(&config, &minus, &images, &labels)) / (2.0 * step);
                let analytic = result.gradient[at];
                let error = (difference - analytic).abs() / difference.abs().max(analytic.abs()).max(1e-3);
                worst = worst.max(error);
                assert!(error < 1e-5, "{name}[{index}]: differences {difference}, gradient {analytic}");
            }
            offset += size;
        }
        assert!(worst < 1e-5);
    }
}

/// The reference against `centi-v5` (C++) itself: `CENTI_V5_DRIVER` names a program that takes width, heads, depth,
/// inner width, image height and width, seed, precision and the paths of the images, the labels and its output, and
/// writes the four loss sums, the first parameters and the gradient of `centi_v5::gradient`.
#[cfg(test)]
mod against_cpp {
    use super::*;
    use crate::layout::VOCABULARY;
    use crate::model::initial_parameters;
    use crate::random::MersenneTwister;

    #[test]
    #[ignore]
    fn matches_cpp() {
        let driver = std::env::var("CENTI_V5_DRIVER").expect("CENTI_V5_DRIVER");
        let directory = std::env::temp_dir().join(format!("centi-v5-against-cpp-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a directory");
        for (config, seed, count) in [
            (
                Config {
                    width: 32,
                    heads: 2,
                    depth: 2,
                    inner: 48,
                    image_height: 10,
                    image_width: 9,
                    vocabulary: VOCABULARY,
                },
                5u32,
                2usize,
            ),
            (
                Config {
                    width: 64,
                    heads: 4,
                    depth: 4,
                    inner: 128,
                    image_height: 20,
                    image_width: 27,
                    vocabulary: VOCABULARY,
                },
                17,
                3,
            ),
        ] {
            let mut generator = MersenneTwister::new(seed + 100);
            let pixels = config.image_height * config.image_width;
            let images: Vec<Vec<u8>> = (0..count)
                .map(|_| {
                    (0..pixels)
                        .map(|_| {
                            let draw = generator.next();
                            if draw % 3 == 0 { (draw >> 8) as u8 } else { 255 }
                        })
                        .collect()
                })
                .collect();
            let labels: Vec<u32> = (0..count).map(|_| generator.next() % 10).collect();
            let image_path = directory.join("images.bin");
            let label_path = directory.join("labels.bin");
            let output_path = directory.join("output.bin");
            std::fs::write(&image_path, images.concat()).expect("images");
            std::fs::write(&label_path, labels.iter().flat_map(|label| label.to_le_bytes()).collect::<Vec<u8>>())
                .expect("labels");
            let status = std::process::Command::new(&driver)
                .args([
                    config.width.to_string(),
                    config.heads.to_string(),
                    config.depth.to_string(),
                    config.inner.to_string(),
                    config.image_height.to_string(),
                    config.image_width.to_string(),
                    seed.to_string(),
                    "fp32".to_string(),
                ])
                .arg(&image_path)
                .arg(&label_path)
                .arg(&output_path)
                .status()
                .expect("the driver runs");
            assert!(status.success());
            let bytes = std::fs::read(&output_path).expect("output");
            let total = config.layout().total;
            assert_eq!(bytes.len(), 32 + 8 * total);
            let sums: Vec<f64> =
                bytes[..32].chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
            let floats: Vec<f32> =
                bytes[32..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let (theirs, their_gradient) = floats.split_at(total);
            let ours = initial_parameters(&config, seed);
            assert!(ours.iter().zip(theirs).all(|(a, b)| a.to_bits() == b.to_bits()), "the first parameters differ");
            let parameters: Vec<f64> = ours.iter().map(|&value| f64::from(value)).collect();
            let result = gradient(&config, &parameters, &images, &labels);
            println!("{config:?}\n  sums ours {:?}\n  sums theirs {sums:?}", result.sums);
            for (ours, theirs) in result.sums.iter().zip(&sums) {
                assert!((ours - theirs).abs() < 1e-4 * theirs.abs().max(1.0), "sums {ours} against {theirs}");
            }
            let mut offset = 0;
            for (name, size) in config.layout().sizes(&config) {
                let ours = &result.gradient[offset..offset + size];
                let theirs = &their_gradient[offset..offset + size];
                let norm = ours.iter().map(|x| x * x).sum::<f64>().sqrt();
                let error = ours.iter().zip(theirs).map(|(a, &b)| (a - f64::from(b)).powi(2)).sum::<f64>().sqrt();
                println!("  {name}: norm {norm:.4e}, relative error {:.2e}", error / norm.max(1e-30));
                assert!(error <= 1e-4 * norm.max(1e-12), "{name}: error {error} of norm {norm}");
                offset += size;
            }
        }
    }
}
