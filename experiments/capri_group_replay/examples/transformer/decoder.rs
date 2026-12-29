//! A single causal decoder block. Each prefix reads only itself and its ancestors.
//! Sharing the tree's cached states is equivalent to repeating them in each sequence.
use super::layers::*;
use capri_group_replay::policy::{PREFIX_LIMIT, PrefixValues, ROOT};

#[derive(Default, Clone, Copy)]
pub struct Node<const POSITIONS: usize>
where
    [f64; POSITIONS]: Default,
{
    input: Normalized,
    query: Vector,
    key: Vector,
    value: Vector,
    probabilities: [f64; POSITIONS],
    context: Vector,
    middle: Normalized,
    hidden: [f64; HIDDEN],
    output: Normalized,
}

#[derive(Default, Clone, Copy)]
pub struct SourceGradient {
    keys: Vector,
    values: Vector,
}

// Map logical prefixes to cache slots. A dense tree uses its prefix
// numbers directly. A compact tree stores only the requested paths.
#[derive(Clone, Copy)]
pub struct Path<const POSITIONS: usize> {
    pub prompt: usize,
    pub prefix: usize,
    pub slots: [usize; POSITIONS],
}

#[derive(Default)]
pub struct Tree {
    nodes: [Node<LENGTH>; PREFIX_LIMIT],
    present: [bool; PREFIX_LIMIT],
    pub logits: PrefixValues,
}

fn token(prompt: usize, prefix: usize) -> usize {
    if prefix == ROOT {
        prompt
    } else {
        PROMPTS + prefix % 2
    }
}

fn scaling() -> f64 {
    (WIDTH as f64).sqrt().recip()
}

impl<const POSITIONS: usize> Path<POSITIONS>
where
    [f64; POSITIONS]: Default,
{
    fn ancestors(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.slots[..=self.prefix.ilog2() as usize]
            .iter()
            .copied()
            .enumerate()
    }

    pub fn forward(&self, parameters: &Weights<POSITIONS>, nodes: &mut [Node<POSITIONS>]) -> f64 {
        let prompt = self.prompt;
        let prefix = self.prefix;
        let index = self.slots[0];
        let mut residual = parameters.tokens[token(prompt, prefix)];
        accumulate(
            &mut residual,
            &parameters.positions[prefix.ilog2() as usize],
            1.0,
        );
        let input = Normalized::new(residual);
        let query = project(&parameters.queries, &input.values);
        let node = &mut nodes[index];
        node.input = input;
        node.query = query;
        node.key = project(&parameters.keys, &input.values);
        node.value = project(&parameters.values, &input.values);

        let mut weights = [0.0; POSITIONS];
        let mut maximum = f64::NEG_INFINITY;
        for (distance, ancestor) in self.ancestors() {
            weights[distance] = scaling() * dot(&query, &nodes[ancestor].key);
            maximum = maximum.max(weights[distance]);
        }
        let mut total = 0.0;
        for (distance, _) in self.ancestors() {
            weights[distance] = (weights[distance] - maximum).exp();
            total += weights[distance];
        }
        let mut context = [0.0; WIDTH];
        for (distance, ancestor) in self.ancestors() {
            weights[distance] /= total;
            accumulate(&mut context, &nodes[ancestor].value, weights[distance]);
        }
        let node = &mut nodes[index];
        node.probabilities = weights;
        node.context = context;
        accumulate(
            &mut residual,
            &project(&parameters.attention_output, &context),
            1.0,
        );
        node.middle = Normalized::new(residual);
        node.hidden = project(&parameters.expand, &node.middle.values).map(f64::tanh);
        accumulate(
            &mut residual,
            &transpose(&parameters.contract, &node.hidden),
            1.0,
        );
        node.output = Normalized::new(residual);
        scaling() * dot(&parameters.readout, &node.output.values)
    }

    pub fn backward(
        &self,
        parameters: &Weights<POSITIONS>,
        nodes: &[Node<POSITIONS>],
        derivative: f64,
        sources: &mut [SourceGradient],
        gradient: &mut Weights<POSITIONS>,
    ) {
        let prompt = self.prompt;
        let prefix = self.prefix;
        let index = self.slots[0];
        let node = &nodes[index];
        let mut residual = [0.0; WIDTH];
        let mut query = [0.0; WIDTH];
        let change = scaling() * derivative;
        if change != 0.0 {
            accumulate(&mut gradient.readout, &node.output.values, change);
            residual = node
                .output
                .backward(parameters.readout.map(|weight| weight * change));
            outer(&mut gradient.contract, &node.hidden, &residual);
            let mut hidden = project(&parameters.contract, &residual);
            for (derivative, activation) in hidden.iter_mut().zip(node.hidden) {
                *derivative *= 1.0 - activation * activation;
            }
            outer(&mut gradient.expand, &hidden, &node.middle.values);
            let middle = node.middle.backward(transpose(&parameters.expand, &hidden));
            accumulate(&mut residual, &middle, 1.0);
            outer(&mut gradient.attention_output, &residual, &node.context);
            let context = transpose(&parameters.attention_output, &residual);
            let average = dot(&context, &node.context);
            for (distance, ancestor) in self.ancestors() {
                let source = &nodes[ancestor];
                let probability = node.probabilities[distance];
                let score = scaling() * probability * (dot(&context, &source.value) - average);
                accumulate(&mut sources[ancestor].values, &context, probability);
                accumulate(&mut sources[ancestor].keys, &node.query, score);
                accumulate(&mut query, &source.key, score);
            }
        }
        outer(&mut gradient.queries, &query, &node.input.values);
        outer(&mut gradient.keys, &sources[index].keys, &node.input.values);
        outer(
            &mut gradient.values,
            &sources[index].values,
            &node.input.values,
        );
        let mut input = transpose(&parameters.queries, &query);
        accumulate(
            &mut input,
            &transpose(&parameters.keys, &sources[index].keys),
            1.0,
        );
        accumulate(
            &mut input,
            &transpose(&parameters.values, &sources[index].values),
            1.0,
        );
        accumulate(&mut residual, &node.input.backward(input), 1.0);
        accumulate(&mut gradient.tokens[token(prompt, prefix)], &residual, 1.0);
        accumulate(
            &mut gradient.positions[prefix.ilog2() as usize],
            &residual,
            1.0,
        );
    }
}

fn dense(prompt: usize, prefix: usize) -> Path<LENGTH> {
    Path {
        prompt,
        prefix,
        slots: std::array::from_fn(|distance| prefix >> distance),
    }
}

impl Tree {
    pub fn new(parameters: &Parameters, prompt: usize) -> Self {
        let mut tree = Self::default();
        for prefix in ROOT..PREFIX_LIMIT {
            tree.evaluate(parameters, prompt, prefix);
        }
        tree
    }

    pub fn count(&self) -> usize {
        self.present.iter().filter(|&&present| present).count()
    }

    // Each cache belongs to one prompt at one set of weights. A requested
    // prefix needs only its ancestors, even when it was absent at sampling.
    pub fn evaluate(&mut self, parameters: &Parameters, prompt: usize, prefix: usize) -> f64 {
        if self.present[prefix] {
            return self.logits[prefix];
        }
        if prefix != ROOT && !self.present[prefix / 2] {
            self.evaluate(parameters, prompt, prefix / 2);
        }
        self.present[prefix] = true;
        self.logits[prefix] = dense(prompt, prefix).forward(parameters, &mut self.nodes);
        self.logits[prefix]
    }

    pub fn backward(
        &self,
        parameters: &Parameters,
        prompt: usize,
        changes: &PrefixValues,
        gradient: &mut Parameters,
    ) {
        let mut sources = [SourceGradient::default(); PREFIX_LIMIT];
        for prefix in (ROOT..PREFIX_LIMIT).rev() {
            if !self.present[prefix] {
                debug_assert_eq!(changes[prefix], 0.0);
                continue;
            }
            dense(prompt, prefix).backward(
                parameters,
                &self.nodes,
                changes[prefix],
                &mut sources,
                gradient,
            );
        }
    }
}
