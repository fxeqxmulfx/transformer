//! Three replays of the middle stack reuse the saved first-layer output.
use super::{Cuda, F, P, Result};

pub(super) const MIDDLE_PASSES: usize = 3;

pub(super) fn middle(layers: usize) -> usize {
    layers.saturating_sub(2)
}

pub(super) fn applications(layers: usize) -> Option<usize> {
    let fixed = layers.min(2);
    middle(layers)
        .checked_mul(MIDDLE_PASSES)?
        .checked_add(fixed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Application {
    pub layer: usize,
    pub input: Option<usize>,
    pub message: Option<usize>,
    /// A later application in the reverse pass has already written this layer's gradient.
    pub accumulate: bool,
}

fn plan(layers: usize) -> Vec<Application> {
    debug_assert!(layers > 0);
    let mut steps = vec![Application {
        layer: 0,
        input: None,
        message: None,
        accumulate: false,
    }];
    let mut previous = None;
    for pass in 0..MIDDLE_PASSES {
        for layer in 1..layers.saturating_sub(1) {
            let input = if layer == 1 { 0 } else { steps.len() - 1 };
            steps.push(Application {
                layer,
                input: Some(input),
                message: previous,
                accumulate: pass + 1 < MIDDLE_PASSES,
            });
        }
        previous = Some(steps.len() - 1);
    }
    if layers > 1 {
        steps.push(Application {
            layer: layers - 1,
            input: Some(steps.len() - 1),
            message: None,
            accumulate: false,
        });
    }
    steps
}

pub(super) struct Execution {
    pub steps: Vec<Application>,
    outputs: F,
    pub gradients: F,
    stride: usize,
}

impl Execution {
    pub fn new(cuda: &Cuda, layers: usize, stride: usize) -> Result<Self> {
        let count = applications(layers)
            .and_then(|n| n.checked_mul(stride))
            .filter(|n| *n <= u32::MAX as usize)
            .ok_or("unrolled residual tape exceeds the kernel address range")?;
        Ok(Self {
            steps: plan(layers),
            outputs: cuda.alloc(count)?,
            gradients: cuda.alloc(count)?,
            stride,
        })
    }

    pub fn output(&self, step: usize) -> P {
        self.outputs.at(step * self.stride).unwrap()
    }

    pub fn gradient(&self, step: usize) -> P {
        self.gradients.at(step * self.stride).unwrap()
    }

    #[cfg(test)]
    pub fn read_output(&self, step: usize, count: usize) -> Result<Vec<f32>> {
        let start = step * self.stride;
        Ok(self.outputs.part(start..start + count).unwrap().read()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_middle_layers_repeat_and_each_replay_restarts_from_the_prelude() {
        for (layers, expected) in [
            (1, vec![0]),
            (2, vec![0, 1]),
            (3, vec![0, 1, 1, 1, 2]),
            (4, vec![0, 1, 2, 1, 2, 1, 2, 3]),
        ] {
            let steps = plan(layers);
            assert_eq!(
                steps.iter().map(|step| step.layer).collect::<Vec<_>>(),
                expected
            );
            assert_eq!(Some(steps.len()), applications(layers));
        }
        let steps = plan(4);
        let dependencies: Vec<_> = steps
            .iter()
            .map(|step| (step.input, step.message))
            .collect();
        assert_eq!(
            dependencies,
            [
                (None, None),
                (Some(0), None),
                (Some(1), None),
                (Some(0), Some(2)),
                (Some(3), Some(2)),
                (Some(0), Some(4)),
                (Some(5), Some(4)),
                (Some(6), None),
            ]
        );
    }
}
