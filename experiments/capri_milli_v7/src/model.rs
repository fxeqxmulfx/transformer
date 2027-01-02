//! Fixed four-layer model. A plan records a forward operation and its adjoints
//! together. Reversing the adjoints differentiates through all passes, including
//! every use of the shared prelude, the tied table and the previous core.
use crate::device::{Command, GRADIENT, kernel};
use crate::dimensions::{POSITIONS, ROWS, SAMPLES, VOCABULARY, WINDOWS};
use crate::ordered;
use capri_milli_mixed::{
    data,
    model::{Activation, Shape},
};

#[cfg(test)]
#[path = "bounded_controls.rs"]
mod bounded_controls;
#[cfg(test)]
#[path = "stabilized_columns.rs"]
mod stabilized_columns;

pub const WIDTH: usize = 128;
pub const MAXIMUM_PASSES: usize = 10;
pub const BOUNDED_ARCHITECTURE: &str = "v8-bounded-controls";
const RANK: usize = 64;
const ELEMENTS: usize = ROWS * WIDTH;
const GATE_MATRIX: usize = 2 * WIDTH * RANK;
pub const INPUT: usize = 2_100_000;
pub const PROBABILITIES: usize = INPUT - 5 * SAMPLES;
pub const SCHEDULE: usize = INPUT + ROWS + 2 * SAMPLES;
pub const LOGITS: usize = SCHEDULE + 16;
pub const SCRATCH: usize = LOGITS + 5 * SAMPLES;

pub fn shape() -> Shape {
    Shape::new(WIDTH, 4, WIDTH, 4).with_activation(Activation::BoundedSilu).window(VOCABULARY, POSITIONS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Baseline,
    Feedback { mode: usize, preserve: bool },
    UnnormalizedController,
    NormalizedValues,
    NormalizedProjections,
    StabilizedProjections,
    BoundedControls,
}

pub const ORIGINAL: Variant = Variant::UnnormalizedController;
/// Both N-Hop and modular division resolve the v7 name here.
pub const ARCHITECTURE: Variant = Variant::NormalizedProjections;

impl Variant {
    pub fn parameters(self) -> usize {
        if self == Self::Baseline {
            shape().parameters() + 8 * WIDTH
        } else {
            self.controller_start() + 16 * GATE_MATRIX
        }
    }

    // Eight additional gains sit beside the other controls, outside AdamW decay.
    pub fn controller_start(self) -> usize {
        matrices() + if self.normalizes_projections() { 8 } else { 0 }
    }

    pub fn normalizes_projections(self) -> bool {
        self == Self::NormalizedProjections || self.stabilizes_projections()
    }

    pub fn stabilizes_projections(self) -> bool {
        matches!(self, Self::StabilizedProjections | Self::BoundedControls)
    }

    pub fn normalizes_values(self) -> bool {
        self == Self::NormalizedValues || self.normalizes_projections()
    }

    pub fn from_index(index: usize) -> Self {
        assert!(index <= 6);
        if index == 0 { Self::Baseline } else { Self::Feedback { mode: (index - 1) % 3, preserve: index > 3 } }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "v6",
            Self::UnnormalizedController => "v7-B3",
            Self::NormalizedValues => "v7-normalized-values",
            Self::NormalizedProjections => "v7-norm-e",
            Self::StabilizedProjections => "v8-norm-e",
            Self::BoundedControls => BOUNDED_ARCHITECTURE,
            Self::Feedback { mode, preserve } => {
                ["v7-A", "v7-B", "v7-C", "v7-D", "v7-E", "v7-F"][mode + 3 * usize::from(preserve)]
            }
        }
    }

    pub fn initial(self, seed: u64) -> Vec<f32> {
        let mut weights = data::initial(seed as u32, shape());
        weights.resize(shape().parameters() + 8 * WIDTH, 0.0);
        if self != Self::Baseline {
            weights.resize(self.controller_start(), 0.0);
            let mut random = data::Random(seed ^ 0x6761746573);
            let mut directions = data::Random(seed ^ 0x646972656374);
            for _ in 0..8 {
                weights.extend(random.normals(GATE_MATRIX, 1.0 / 16.0));
                if self.normalizes_projections() {
                    weights.extend(directions.normals(GATE_MATRIX, 1.0 / 8.0));
                } else {
                    weights.resize(weights.len() + GATE_MATRIX, 0.0);
                }
            }
        }
        assert_eq!(weights.len(), self.parameters());
        assert!(3 * weights.len() <= PROBABILITIES);
        weights
    }
}

pub fn matrices() -> usize {
    shape().parameters() + 16 * WIDTH
}

struct Planner {
    variant: Variant,
    projections: usize,
    ordered: bool,
    cursor: usize,
    reservations: Vec<std::ops::Range<usize>>,
    forward: Vec<Command>,
    backward: Vec<Command>,
}

impl Planner {
    fn reserve(&mut self, elements: usize) -> usize {
        let start = self.cursor;
        self.cursor += elements;
        assert!(self.cursor <= GRADIENT);
        self.reservations.push(start..self.cursor);
        start
    }

    fn shared(&mut self, start: usize, count: usize) {
        self.forward.push(Command::Clear(GRADIENT + start, count));
    }

    fn pair(&mut self, name: &str, instance: &[usize], blocks: usize, addresses: &[usize], scalars: &[u32]) {
        let mut parameters = vec![0];
        parameters.extend_from_slice(instance);
        self.forward.push(kernel(name, &parameters, blocks, addresses, scalars));
        if self.ordered
            && let Some(commands) = ordered::adjoint(name, instance, blocks, addresses, scalars)
        {
            self.backward.extend(commands.into_iter().rev());
            return;
        }
        parameters[0] = 1;
        self.backward.push(kernel(name, &parameters, blocks, addresses, scalars));
    }

    fn product(&mut self, left: usize, right: usize, dimensions: [usize; 4], transpose: bool, add: [bool; 2]) -> usize {
        let [batch, rows, inner, columns] = dimensions;
        let output = self.reserve(batch * rows * columns);
        self.forward.push(Command::Product {
            left,
            right,
            output,
            dimensions,
            transpose: [false, transpose],
            decoded: false,
            add: false,
        });
        self.backward.push(Command::Product {
            left: output + GRADIENT,
            right,
            output: left + GRADIENT,
            dimensions: [batch, rows, columns, inner],
            transpose: [false, !transpose],
            decoded: false,
            add: add[0],
        });
        let (first, second, shape) = if transpose {
            (output + GRADIENT, left, [batch, columns, rows, inner])
        } else {
            (left, output + GRADIENT, [batch, inner, rows, columns])
        };
        self.backward.push(Command::Product {
            left: first,
            right: second,
            output: right + GRADIENT,
            dimensions: shape,
            transpose: [true, false],
            decoded: false,
            add: add[1],
        });
        output
    }

    fn linear(&mut self, input: usize, weights: usize, inner: usize, columns: usize, shared: bool) -> usize {
        self.product(input, self.projections + weights, [1, ROWS, inner, columns], true, [shared, true])
    }

    // Queries and gains use the unused slots of the effective matrix allocation.
    // Rotary offsets always point directly into the original parameter array.
    fn control(&self, parameter: usize) -> usize {
        if self.variant == Variant::BoundedControls { self.projections + parameter } else { parameter }
    }

    // Materialize the effective projection matrices once, shared across passes.
    // Reverse mode first collects all uses, then differentiates each column once.
    fn prepare_projections(&mut self) {
        let count = self.variant.parameters();
        self.projections = self.reserve(count);
        self.shared(self.projections, count);
        if self.variant == Variant::BoundedControls {
            // Register this pair first so the reverse pass receives the sum of
            // every use, including the controller column reductions below.
            self.pair(
                "bound_controls",
                &[],
                4,
                &[0, self.projections, GRADIENT, GRADIENT + self.projections],
                &[shape().gains() as u32, shape().parameters() as u32, matrices() as u32],
            );
        }
        let gains = self.control(matrices());
        let partials = self.reserve(8 * RANK);
        self.backward.push(kernel("sum_groups", &[], 2, &[partials, GRADIENT + gains], &[8, RANK as u32]));
        let controller = self.variant.controller_start();
        // The offset belongs to the whole column, before the square root.
        let epsilon = if self.variant.stabilizes_projections() { 1.0e-5_f32 } else { 0.0_f32 };
        for (start, inputs, copies, spacing, gated) in [
            (shape().q(0), WIDTH, 24, GATE_MATRIX, 0),
            (controller, 2 * WIDTH, 8, 2 * GATE_MATRIX, 0),
            (controller + GATE_MATRIX, RANK, 8, 2 * GATE_MATRIX, 1),
        ] {
            let outputs = GATE_MATRIX / inputs;
            let scale = (outputs as f32 / inputs as f32).sqrt();
            let effective = self.projections + start;
            self.pair(
                "directions",
                &[gated],
                copies * inputs / 4,
                &[start, effective, GRADIENT + start, GRADIENT + effective, gains, partials],
                &[inputs as u32, spacing as u32, scale.to_bits(), epsilon.to_bits()],
            );
        }
    }

    fn normalize(&mut self, input: usize, output: usize, rows: usize) {
        self.pair(
            "normalize",
            &[1],
            rows.div_ceil(4),
            &[input, input, output, GRADIENT + input, GRADIENT + input, GRADIENT + output],
            &[rows as u32],
        );
    }

    fn read(&mut self, saved: usize, core: usize, query: usize, count: usize, memory: bool) -> usize {
        let query = self.control(query);
        let output = self.reserve(ELEMENTS);
        let gamma = shape().gamma() as f32;
        let (prior, mass) = if memory { (0.0, 1.0) } else { (gamma.ln(), 1.0 + (count - 1) as f32 * gamma) };
        self.pair(
            "read",
            &[count],
            ROWS / 4,
            &[saved, core, query, output, GRADIENT + saved, GRADIENT + core, GRADIENT + query, GRADIENT + output],
            &[prior.to_bits(), mass.to_bits(), ELEMENTS as u32],
        );
        output
    }

    fn merge(&mut self, input: usize, previous: Option<usize>, layer: usize, role: usize) -> usize {
        let Some(memory) = previous else { return input };
        let (mode, preserve, normalize_controller) = match self.variant {
            Variant::Feedback { mode, preserve } => (mode, preserve, true),
            Variant::UnnormalizedController
            | Variant::NormalizedValues
            | Variant::NormalizedProjections
            | Variant::StabilizedProjections
            | Variant::BoundedControls => (1, false, false),
            Variant::Baseline => unreachable!(),
        };
        let gate = 4 * (layer - 1) + role;
        let query = shape().parameters() + (8 + gate) * WIDTH;
        let message = self.read(memory, memory + 3 * ELEMENTS, query, 4, true);
        let joined = self.reserve(2 * ELEMENTS);
        // The memory read returns the unit-mass mean. B3 uses twice that mean
        // independently in the controller and in the same direct merge as B.
        let (operation, instances, blocks) =
            if normalize_controller { ("normalize", &[2][..], ROWS / 2) } else { ("join", &[][..], ROWS) };
        self.pair(
            operation,
            instances,
            blocks,
            &[input, message, joined, GRADIENT + input, GRADIENT + message, GRADIENT + joined],
            if normalize_controller { &[ROWS as u32] } else { &[] },
        );
        let start = self.variant.controller_start() + 2 * gate * GATE_MATRIX;
        let hidden = self.linear(joined, start, 2 * WIDTH, RANK, false);
        let controller = self.linear(hidden, start + GATE_MATRIX, RANK, 2 * WIDTH, false);
        let output = self.reserve(ELEMENTS);
        self.pair(
            "merge",
            &[],
            ROWS / 4,
            &[
                input,
                message,
                controller,
                output,
                GRADIENT + input,
                GRADIENT + message,
                GRADIENT + controller,
                GRADIENT + output,
            ],
            &[mode as u32, preserve as u32],
        );
        output
    }

    fn heads(&mut self, input: usize, layer: usize, role: usize) -> usize {
        let output = self.reserve(ELEMENTS);
        let gains = self.control(shape().gains() + 4 * layer);
        let offsets = shape().offsets();
        self.pair(
            "heads",
            &[role],
            ROWS,
            &[input, output, GRADIENT + input, GRADIENT + output, gains, offsets, GRADIENT + gains, GRADIENT + offsets],
            &[POSITIONS as u32],
        );
        output
    }

    fn attention(&mut self, input: usize, previous: Option<usize>, layer: usize) -> usize {
        let mut projected = [0; 3];
        for (role, weights) in [shape().q(layer), shape().k(layer), shape().v(layer)].into_iter().enumerate() {
            let signal = self.merge(input, previous, layer, role);
            let channels = self.linear(signal, weights, WIDTH, WIDTH, previous.is_none());
            // Role 4 replaces only the projected value's layout conversion.
            // The feedback controller still uses its original value role.
            let head_role = if role == 2 && self.variant.normalizes_values() { 4 } else { role };
            projected[role] = self.heads(channels, layer, head_role);
        }
        let [queries, keys, values] = projected;
        if POSITIONS == 3 {
            let mixed = self.reserve(ELEMENTS);
            self.pair(
                "triple_attention",
                &[],
                WINDOWS,
                &[
                    queries,
                    keys,
                    values,
                    mixed,
                    GRADIENT + queries,
                    GRADIENT + keys,
                    GRADIENT + values,
                    GRADIENT + mixed,
                ],
                &[],
            );
            let joined = self.heads(mixed, layer, 3);
            return self.linear(joined, shape().out(layer), WIDTH, WIDTH, false);
        }
        let scores = self.product(queries, keys, [WINDOWS * 4, POSITIONS, 32, POSITIONS], true, [false, false]);
        let probabilities = self.reserve(ROWS * 4 * POSITIONS);
        self.pair("causal", &[], ROWS, &[scores, probabilities, GRADIENT + scores, GRADIENT + probabilities], &[]);
        let mixed = self.product(probabilities, values, [WINDOWS * 4, POSITIONS, POSITIONS, 32], false, [false, false]);
        let joined = self.heads(mixed, layer, 3);
        self.linear(joined, shape().out(layer), WIDTH, WIDTH, false)
    }

    fn layer(&mut self, layer: usize, saved: usize, core: usize, previous: Option<usize>) {
        let count = 1 + 2 * layer;
        let query = shape().parameters() + 2 * layer * WIDTH;
        let input = if layer == 0 { saved } else { self.read(saved, core, query - WIDTH, count, false) };
        if layer != 0 {
            self.shared(input, ELEMENTS);
        }
        let write = self.attention(input, previous, layer);
        let destination = if layer == 0 { saved + ELEMENTS } else { core + (count - 3) * ELEMENTS };
        self.normalize(write, destination, ROWS);
        let input = self.read(saved, core, query, count + 1, false);
        if previous.is_some() {
            self.shared(input, ELEMENTS);
        }
        let signal = self.merge(input, previous, layer, 3);
        let raised = self.linear(signal, shape().up(layer), WIDTH, WIDTH, false);
        let activated = self.reserve(ELEMENTS);
        self.pair(
            "activation",
            &[],
            ELEMENTS / 128,
            &[raised, activated, GRADIENT + raised, GRADIENT + activated],
            &[],
        );
        let write = self.linear(activated, shape().down(layer), WIDTH, WIDTH, false);
        self.normalize(write, destination + ELEMENTS, ROWS);
    }
}

pub fn plan(variant: Variant, passes: usize, training: bool) -> Vec<Command> {
    record(variant, passes, training, false).0
}

#[cfg(test)]
pub fn ordered_training(variant: Variant, passes: usize) -> Vec<Command> {
    record(variant, passes, true, true).0
}

/// Return the allocation boundaries as well as the virtual command stream.
/// A read can access several adjacent writes within one reservation.
pub fn record(
    variant: Variant,
    passes: usize,
    training: bool,
    ordered: bool,
) -> (Vec<Command>, Vec<std::ops::Range<usize>>) {
    assert!((1..=MAXIMUM_PASSES).contains(&passes));
    assert!(variant != Variant::Baseline || passes == 1);
    let parameters = variant.parameters();
    let cursor = if ordered { ordered::END } else { SCRATCH };
    let mut planner = Planner {
        variant,
        projections: 0,
        ordered,
        cursor,
        reservations: std::iter::once(0..parameters).collect(),
        forward: vec![],
        backward: vec![],
    };
    planner.shared(0, parameters);
    if variant.normalizes_projections() {
        planner.prepare_projections();
    }
    let table = planner.reserve(VOCABULARY * WIDTH);
    planner.shared(table, VOCABULARY * WIDTH);
    planner.normalize(0, table, VOCABULARY);
    let saved = planner.reserve(3 * ELEMENTS);
    planner.shared(saved, 3 * ELEMENTS);
    planner.pair("embedding", &[], ROWS, &[INPUT, table, saved, GRADIENT + table, GRADIENT + saved], &[]);
    planner.layer(0, saved, saved, None);
    let mut previous = None;
    for pass in 1..=passes {
        let count = if pass == passes { 6 } else { 4 };
        let core = planner.reserve(count * ELEMENTS);
        planner.shared(core, count * ELEMENTS);
        planner.layer(1, saved, core, previous);
        planner.layer(2, saved, core, previous);
        previous = Some(core);
    }
    let last = previous.unwrap();
    planner.layer(3, saved, last, None);
    let output = planner.read(saved, last, shape().parameters() + 7 * WIDTH, 9, false);
    planner.shared(output, ELEMENTS);
    let positions = INPUT + ROWS;
    if POSITIONS == 3 {
        let selected = planner.reserve(WINDOWS * WIDTH);
        planner.pair("last_token", &[], WINDOWS, &[output, selected, GRADIENT + output, GRADIENT + selected], &[]);
        let scores = planner.product(selected, table, [1, WINDOWS, WIDTH, VOCABULARY], true, [false, true]);
        planner.forward.push(kernel(
            "division_loss",
            &[usize::from(training)],
            WINDOWS / 4,
            &[scores, positions + SAMPLES, LOGITS, GRADIENT + scores],
            &[],
        ));
    } else {
        let table_gradient = if ordered { ordered::VALUES } else { table + GRADIENT };
        planner.forward.push(kernel(
            "classify",
            &[if ordered { 2 } else { usize::from(training) }],
            if training { SAMPLES / 4 } else { WINDOWS / 4 },
            &[positions, positions + SAMPLES, table, output, LOGITS, table_gradient, output + GRADIENT, PROBABILITIES],
            &[],
        ));
        if ordered {
            planner.forward.extend(ordered::classifier(table + GRADIENT));
        }
    }
    if training {
        planner.forward.extend(planner.backward.into_iter().rev());
        planner.forward.push(kernel("limit_offsets", &[], 1, &[GRADIENT + shape().offsets()], &[]));
        planner.forward.push(kernel(
            "optimize",
            &[],
            parameters.div_ceil(128),
            &[0, GRADIENT, parameters, 2 * parameters, SCHEDULE],
            &[parameters as u32, shape().gains() as u32, variant.controller_start() as u32],
        ));
    } else {
        planner.forward.retain(|command| !matches!(command, Command::Clear(..)));
    }
    (planner.forward, planner.reservations)
}
