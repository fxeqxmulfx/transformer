//! Fixed four-layer model. A plan records a forward operation and its adjoints
//! together. Reversing the adjoints differentiates through all passes, including
//! every use of the shared prelude, the tied table and the previous core.
use crate::device::{Command, GRADIENT, kernel};
use crate::lookup::{POSITIONS, ROWS, SAMPLES, VOCABULARY, WINDOWS};
use crate::ordered;
use capri_milli_mixed::{
    data,
    model::{Activation, Shape},
};

pub const WIDTH: usize = 128;
pub const MAXIMUM_PASSES: usize = 10;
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
}

impl Variant {
    pub fn parameters(self) -> usize {
        if self == Self::Baseline { shape().parameters() + 8 * WIDTH } else { matrices() + 16 * GATE_MATRIX }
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
            Self::Feedback { mode, preserve } => {
                ["v7-A", "v7-B", "v7-C", "v7-D", "v7-E", "v7-F"][mode + 3 * usize::from(preserve)]
            }
        }
    }

    pub fn initial(self, seed: u64) -> Vec<f32> {
        let mut weights = data::initial(seed as u32, shape());
        weights.resize(shape().parameters() + 8 * WIDTH, 0.0);
        if self != Self::Baseline {
            weights.resize(matrices(), 0.0);
            let mut random = data::Random(seed ^ 0x6761746573);
            for _ in 0..8 {
                weights.extend(random.normals(GATE_MATRIX, 1.0 / 16.0));
                weights.resize(weights.len() + GATE_MATRIX, 0.0);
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
    ordered: bool,
    cursor: usize,
    forward: Vec<Command>,
    backward: Vec<Command>,
}

impl Planner {
    fn reserve(&mut self, elements: usize) -> usize {
        let start = self.cursor;
        self.cursor += elements;
        assert!(self.cursor <= GRADIENT);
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
            add: false,
        });
        self.backward.push(Command::Product {
            left: output + GRADIENT,
            right,
            output: left + GRADIENT,
            dimensions: [batch, rows, columns, inner],
            transpose: [false, !transpose],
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
            add: add[1],
        });
        output
    }

    fn linear(&mut self, input: usize, weights: usize, inner: usize, columns: usize, shared: bool) -> usize {
        self.product(input, weights, [1, ROWS, inner, columns], true, [shared, true])
    }

    fn normalize(&mut self, input: usize, output: usize, rows: usize) {
        assert_eq!(rows % 4, 0);
        self.pair(
            "normalize",
            &[1],
            rows / 4,
            &[input, input, output, GRADIENT + input, GRADIENT + input, GRADIENT + output],
            &[],
        );
    }

    fn read(&mut self, saved: usize, core: usize, query: usize, count: usize, memory: bool) -> usize {
        let output = self.reserve(ELEMENTS);
        let gamma = shape().gamma() as f32;
        let (prior, mass) = if memory { (0.0, 1.0) } else { (gamma.ln(), 1.0 + (count - 1) as f32 * gamma) };
        self.pair(
            "read",
            &[],
            ROWS / 4,
            &[saved, core, query, output, GRADIENT + saved, GRADIENT + core, GRADIENT + query, GRADIENT + output],
            &[count as u32, prior.to_bits(), mass.to_bits()],
        );
        output
    }

    fn merge(&mut self, input: usize, previous: Option<usize>, layer: usize, role: usize) -> usize {
        let Some(memory) = previous else { return input };
        let (mode, preserve, normalize_controller) = match self.variant {
            Variant::Feedback { mode, preserve } => (mode, preserve, true),
            Variant::UnnormalizedController | Variant::NormalizedValues => (1, false, false),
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
            &[],
        );
        let start = matrices() + 2 * gate * GATE_MATRIX;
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
        let gains = shape().gains() + 4 * layer;
        let offsets = shape().offsets();
        self.pair(
            "heads",
            &[role],
            ROWS,
            &[input, output, GRADIENT + input, GRADIENT + output, gains, offsets, GRADIENT + gains, GRADIENT + offsets],
            &[],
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
            let head_role = if role == 2 && self.variant == Variant::NormalizedValues { 4 } else { role };
            projected[role] = self.heads(channels, layer, head_role);
        }
        let [queries, keys, values] = projected;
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
    build_plan(variant, passes, training, false)
}

pub fn ordered_training(variant: Variant, passes: usize) -> Vec<Command> {
    build_plan(variant, passes, true, true)
}

fn build_plan(variant: Variant, passes: usize, training: bool, ordered: bool) -> Vec<Command> {
    assert!((1..=MAXIMUM_PASSES).contains(&passes));
    assert!(variant != Variant::Baseline || passes == 1);
    let parameters = variant.parameters();
    let cursor = if ordered { ordered::END } else { SCRATCH };
    let mut planner = Planner { variant, ordered, cursor, forward: vec![], backward: vec![] };
    planner.shared(0, parameters);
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
    if training {
        planner.forward.extend(planner.backward.into_iter().rev());
        planner.forward.push(kernel("limit_offsets", &[], 1, &[GRADIENT + shape().offsets()], &[]));
        planner.forward.push(kernel(
            "optimize",
            &[],
            parameters.div_ceil(128),
            &[0, GRADIENT, parameters, 2 * parameters, SCHEDULE],
            &[parameters as u32, shape().gains() as u32, matrices() as u32],
        ));
    } else {
        planner.forward.retain(|command| !matches!(command, Command::Clear(..)));
    }
    planner.forward
}
