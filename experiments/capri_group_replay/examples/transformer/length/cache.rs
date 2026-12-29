//! Activation storage grows with the number of visited prefixes.
use crate::decoder::{Node, Path, SourceGradient};
use crate::layers::Weights;
use capri_group_replay::policy::{ROOT, sigmoid};

pub(super) fn chain<const LENGTH: usize>(
    prompt: usize,
    leaf: usize,
) -> impl ExactSizeIterator<Item = Path<LENGTH>> + DoubleEndedIterator + Clone {
    (0..LENGTH).map(move |depth| Path {
        prompt,
        prefix: leaf >> (LENGTH - depth),
        slots: std::array::from_fn(|distance| depth.saturating_sub(distance)),
    })
}

pub(super) struct Cache<const LENGTH: usize>
where
    [f64; LENGTH]: Default,
{
    nodes: Vec<Node<LENGTH>>,
    sources: Vec<SourceGradient>,
    derivatives: Vec<f64>,
}

impl<const LENGTH: usize> Cache<LENGTH>
where
    [f64; LENGTH]: Default,
{
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            sources: Vec::new(),
            derivatives: Vec::new(),
        }
    }

    pub fn bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<Node<LENGTH>>()
            + self.sources.capacity() * size_of::<SourceGradient>()
            + self.derivatives.capacity() * size_of::<f64>()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.sources.clear();
        self.derivatives.clear();
    }

    pub fn append(&mut self, parameters: &Weights<LENGTH>, path: &Path<LENGTH>) -> f64 {
        debug_assert_eq!(path.slots[0], self.nodes.len());
        self.nodes.push(Node::default());
        path.forward(parameters, &mut self.nodes)
    }

    pub fn reward(&mut self, parameters: &Weights<LENGTH>, prompt: usize, leaf: usize) -> f64 {
        self.clear();
        let mut probabilities = [0.0; LENGTH];
        let checked = leaf.ilog2() as usize;
        let padded = leaf << (LENGTH - checked);
        for (depth, path) in chain(prompt, padded).take(checked).enumerate() {
            let logit = self.append(parameters, &path);
            let one = leaf >> (checked - depth - 1) & 1 == 1;
            probabilities[depth] = sigmoid(if one { logit } else { -logit });
        }
        probabilities[..checked].iter().rev().product()
    }

    // Forward order assigns compact slots. Backward order gathers all
    // descendants' key and value derivatives before visiting their parent.
    pub fn accumulate(
        &mut self,
        parameters: &Weights<LENGTH>,
        gradient: &mut Weights<LENGTH>,
        paths: impl ExactSizeIterator<Item = Path<LENGTH>> + DoubleEndedIterator + Clone,
        derivative: impl Fn(&Path<LENGTH>, f64) -> f64,
    ) {
        self.clear();
        self.nodes.reserve_exact(paths.len());
        self.derivatives.reserve_exact(paths.len());
        self.sources.reserve_exact(paths.len());
        for path in paths.clone() {
            let logit = self.append(parameters, &path);
            self.derivatives.push(derivative(&path, logit));
        }
        self.sources.resize(paths.len(), SourceGradient::default());
        for path in paths.rev() {
            path.backward(
                parameters,
                &self.nodes,
                self.derivatives[path.slots[0]],
                &mut self.sources,
                gradient,
            );
        }
    }

    pub fn penalty(
        &mut self,
        parameters: &Weights<LENGTH>,
        gradient: &mut Weights<LENGTH>,
        prompt: usize,
        leaf: Option<usize>,
        strength: f64,
    ) {
        match leaf {
            Some(leaf) => self.accumulate(parameters, gradient, chain(prompt, leaf), |_, logit| {
                strength * (0.5 - sigmoid(logit))
            }),
            None => {
                let paths = (ROOT..(1 << LENGTH)).map(|prefix| Path {
                    prompt,
                    prefix,
                    slots: std::array::from_fn(|distance| (prefix >> distance).saturating_sub(1)),
                });
                self.accumulate(parameters, gradient, paths, |path, logit| {
                    let reach = 1.0 / (1_usize << path.prefix.ilog2()) as f64;
                    strength * reach * (0.5 - sigmoid(logit))
                });
            }
        }
    }
}
