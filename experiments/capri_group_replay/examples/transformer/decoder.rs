//! A single causal decoder block. Each prefix reads only itself and its ancestors.
//! Sharing the tree's cached states is equivalent to repeating them in each sequence.
use super::layers::*;
use capri_group_replay::policy::{PREFIX_LIMIT, PrefixValues, ROOT};

#[derive(Default, Clone, Copy)]
struct Node {
    input: Normalized,
    query: Vector,
    key: Vector,
    value: Vector,
    probabilities: [f64; LENGTH],
    context: Vector,
    middle: Normalized,
    hidden: [f64; HIDDEN],
    output: Normalized,
}

#[derive(Default)]
pub struct Tree {
    nodes: [Node; PREFIX_LIMIT],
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

fn ancestors(prefix: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..=prefix.ilog2() as usize).map(move |distance| (distance, prefix >> distance))
}

fn scaling() -> f64 {
    (WIDTH as f64).sqrt().recip()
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
        let mut residual = parameters.tokens[token(prompt, prefix)];
        accumulate(
            &mut residual,
            &parameters.positions[prefix.ilog2() as usize],
            1.0,
        );
        let input = Normalized::new(residual);
        let query = project(&parameters.queries, &input.values);
        let node = &mut self.nodes[prefix];
        node.input = input;
        node.query = query;
        node.key = project(&parameters.keys, &input.values);
        node.value = project(&parameters.values, &input.values);

        let mut weights = [0.0; LENGTH];
        let mut maximum = f64::NEG_INFINITY;
        for (distance, ancestor) in ancestors(prefix) {
            weights[distance] = scaling() * dot(&query, &self.nodes[ancestor].key);
            maximum = maximum.max(weights[distance]);
        }
        let mut total = 0.0;
        for (distance, _) in ancestors(prefix) {
            weights[distance] = (weights[distance] - maximum).exp();
            total += weights[distance];
        }
        let mut context = [0.0; WIDTH];
        for (distance, ancestor) in ancestors(prefix) {
            weights[distance] /= total;
            accumulate(&mut context, &self.nodes[ancestor].value, weights[distance]);
        }
        let node = &mut self.nodes[prefix];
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
        self.logits[prefix] = scaling() * dot(&parameters.readout, &node.output.values);
        self.logits[prefix]
    }

    pub fn backward(
        &self,
        parameters: &Parameters,
        prompt: usize,
        changes: &PrefixValues,
        gradient: &mut Parameters,
    ) {
        let mut keys = [[0.0; WIDTH]; PREFIX_LIMIT];
        let mut values = [[0.0; WIDTH]; PREFIX_LIMIT];
        // Reverse prefix order gathers all descendants' key and value changes
        // before propagating through the input at a shared ancestor.
        for prefix in (ROOT..PREFIX_LIMIT).rev() {
            if !self.present[prefix] {
                debug_assert_eq!(changes[prefix], 0.0);
                continue;
            }
            let node = &self.nodes[prefix];
            let mut residual = [0.0; WIDTH];
            let mut query = [0.0; WIDTH];
            let change = scaling() * changes[prefix];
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
                for (distance, ancestor) in ancestors(prefix) {
                    let source = &self.nodes[ancestor];
                    let probability = node.probabilities[distance];
                    let score = scaling() * probability * (dot(&context, &source.value) - average);
                    accumulate(&mut values[ancestor], &context, probability);
                    accumulate(&mut keys[ancestor], &node.query, score);
                    accumulate(&mut query, &source.key, score);
                }
            }
            outer(&mut gradient.queries, &query, &node.input.values);
            outer(&mut gradient.keys, &keys[prefix], &node.input.values);
            outer(&mut gradient.values, &values[prefix], &node.input.values);
            let mut input = transpose(&parameters.queries, &query);
            accumulate(&mut input, &transpose(&parameters.keys, &keys[prefix]), 1.0);
            accumulate(
                &mut input,
                &transpose(&parameters.values, &values[prefix]),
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
}
