use super::{Method, PASSES, STRENGTH, cache::Cache, initial_odds};
use crate::{decoder::Path, layers::Weights};
use capri_group_replay::policy::{GROUP_SIZE, Group, ROOT, Stream, sigmoid};

struct Position<const LENGTH: usize> {
    path: Path<LENGTH>,
    sampling: f64,
    mass: f64,
    chosen: f64,
}

pub(super) struct Batch<const LENGTH: usize> {
    prompt: usize,
    group: Group,
    choices: [f64; PASSES],
    positions: Vec<Position<LENGTH>>,
    pub successes: usize,
}

impl<const LENGTH: usize> Batch<LENGTH>
where
    [f64; LENGTH]: Default,
{
    pub fn draw(
        parameters: &Weights<LENGTH>,
        cache: &mut Cache<LENGTH>,
        prompt: usize,
        target: usize,
        stream: &mut Stream,
        auxiliary: &mut Stream,
    ) -> Self {
        // Generate uniforms in trajectory order, then share states by depth.
        let draws: [[f64; LENGTH]; GROUP_SIZE] =
            std::array::from_fn(|_| std::array::from_fn(|_| stream.uniform()));
        let mut group = [ROOT; GROUP_SIZE];
        let mut last = [0; GROUP_SIZE];
        let mut positions: Vec<Position<LENGTH>> = Vec::with_capacity(LENGTH * GROUP_SIZE);
        cache.clear();
        for depth in 0..LENGTH {
            let mut order: [usize; GROUP_SIZE] = std::array::from_fn(|index| index);
            order.sort_unstable_by_key(|&index| group[index]);
            let mut previous = 0;
            for index in order {
                let prefix = group[index];
                if previous != prefix {
                    let mut slots = [0; LENGTH];
                    slots[0] = positions.len();
                    if depth > 0 {
                        slots[1..=depth]
                            .copy_from_slice(&positions[last[index]].path.slots[..depth]);
                    }
                    let path = Path {
                        prompt,
                        prefix,
                        slots,
                    };
                    let sampling = cache.append(parameters, &path);
                    positions.push(Position {
                        path,
                        sampling,
                        mass: 0.0,
                        chosen: 0.0,
                    });
                    previous = prefix;
                }
                last[index] = positions.len() - 1;
                let one = draws[index][depth] < sigmoid(positions[last[index]].sampling);
                group[index] = 2 * prefix + usize::from(one);
            }
        }

        let unchecked = LENGTH - target.ilog2() as usize;
        let wins = |leaf: usize| leaf >> unchecked == target;
        let successes = group.iter().filter(|&&leaf| wins(leaf)).count();
        if (1..GROUP_SIZE).contains(&successes) {
            for (index, &leaf) in group.iter().enumerate() {
                let signed = (GROUP_SIZE * usize::from(wins(leaf))) as f64 - successes as f64;
                let slots = positions[last[index]].path.slots;
                for (distance, slot) in slots.into_iter().enumerate() {
                    positions[slot].mass += signed;
                    if leaf >> distance & 1 == 1 {
                        positions[slot].chosen += signed;
                    }
                }
            }
            let scale = 2.0 / (GROUP_SIZE * (GROUP_SIZE - 1)) as f64;
            for position in &mut positions {
                position.mass *= scale;
                position.chosen *= scale;
            }
        }
        // Match the earlier four-bit study, which reserved four draws per pass.
        let choices = std::array::from_fn(|_| {
            let reserved: [f64; 4] = std::array::from_fn(|_| auxiliary.uniform());
            reserved[0]
        });
        Self {
            prompt,
            group,
            choices,
            positions,
            successes,
        }
    }

    fn fraction_matching(&self) -> f64 {
        let mut matches = 0;
        for (index, leaf) in self.group.iter().enumerate() {
            matches += self.group[..index]
                .iter()
                .filter(|other| *other == leaf)
                .count();
        }
        matches as f64 / (GROUP_SIZE * (GROUP_SIZE - 1) / 2) as f64
    }

    pub fn accumulate(
        &self,
        parameters: &Weights<LENGTH>,
        gradient: &mut Weights<LENGTH>,
        cache: &mut Cache<LENGTH>,
        method: Method,
        pass: usize,
        budget: f64,
    ) {
        if self.successes == 0 {
            let choice = self.choices[pass];
            let leaf = match method {
                Method::None => return,
                Method::Exact => None,
                Method::Fresh => {
                    let limit = 1_usize << LENGTH;
                    Some(limit + (choice * limit as f64) as usize)
                }
                Method::ObservedFresh
                | Method::InitialOdds
                | Method::MatchingPairs
                | Method::MixedBudget => Some(self.group[(choice * GROUP_SIZE as f64) as usize]),
            };
            let factor = match method {
                Method::InitialOdds => initial_odds(LENGTH) / initial_odds(4),
                Method::MatchingPairs => self.fraction_matching(),
                Method::MixedBudget => budget,
                _ => 1.0,
            };
            if factor > 0.0 {
                cache.penalty(parameters, gradient, self.prompt, leaf, STRENGTH * factor);
            }
        } else if self.successes < GROUP_SIZE {
            cache.accumulate(
                parameters,
                gradient,
                self.positions.iter().map(|position| position.path),
                |path, current| {
                    let position = &self.positions[path.slots[0]];
                    let reference = if position.mass < 0.0 {
                        position.sampling
                    } else {
                        current
                    };
                    position.chosen - position.mass * sigmoid(reference)
                },
            );
        }
    }
}
