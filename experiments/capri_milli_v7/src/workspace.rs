//! Lower virtual adjoints to disjoint live ranges in the single v7 CUDA stream.
//! Keep all forward addresses fixed. A reservation, including all of its
//! interior views, lives from its first mention through its last consumer.
use crate::{
    device::{Command, GRADIENT},
    model::{self, Variant},
};
use std::ops::Range;

pub(crate) struct Plan {
    pub commands: Vec<Command>,
    pub elements: usize,
    pub forward_end: usize,
}

fn visit(command: &mut Command, mut address: impl FnMut(&mut usize)) {
    match command {
        Command::Clear(start, _) => address(start),
        Command::Kernel { addresses, .. } => addresses.iter_mut().for_each(address),
        Command::Product { left, right, output, .. } => {
            address(left);
            address(right);
            address(output);
        }
    }
}

// A paired kernel has a common signature for both specializations. Before
// classify, the forward specialization never dereferences its reverse-only
// arguments. Keep a valid address there without extending the live interval.
// The training classifier itself writes the first actual adjoints.
fn discard_unused_adjoint_pointers(commands: &mut [Command], training: bool) {
    for command in commands {
        if let Command::Kernel { name, addresses, .. } = command {
            if training && name.contains("classify") {
                break;
            }
            for address in addresses {
                if *address >= GRADIENT {
                    *address = 0;
                }
            }
        }
    }
}

struct Lifetime {
    first: usize,
    last: usize,
    storage: Range<usize>,
}

/// A single allocation serves every training depth and the validation graph.
pub(crate) struct TrainingPlans {
    pub training: Vec<Vec<Command>>,
    pub inference: Vec<Vec<Command>>,
    pub elements: usize,
}

impl TrainingPlans {
    pub fn new(variant: Variant, ordered: bool, rounding: Option<crate::Nvfp4>) -> Self {
        let loops = if variant == Variant::Baseline { 1 } else { 5 };
        let mut training = Vec::new();
        let mut inference = Vec::new();
        let mut elements = 0;
        for passes in 1..=loops {
            let mut step = Plan::new(variant, passes, true, ordered);
            if let Some(policy) = rounding {
                assert!(variant.normalizes_projections());
                crate::nvfp4::apply(&mut step, policy, true, true);
            }
            let score = Plan::new(variant, passes, false, false);
            assert!(step.forward_end <= step.elements && score.forward_end <= score.elements);
            elements = elements.max(step.elements).max(score.elements);
            training.push(step.commands);
            inference.push(score.commands);
        }
        Self { training, inference, elements }
    }
}

impl Plan {
    /// Stop just after backpropagation, before offset clipping and AdamW.
    #[cfg(test)]
    pub fn gradient(variant: Variant, passes: usize, rounding: Option<(crate::Nvfp4, bool, bool)>) -> (Self, usize) {
        let mut plan = Self::new(variant, passes, true, true);
        if let Some((policy, inputs, weights)) = rounding {
            crate::nvfp4::apply(&mut plan, policy, inputs, weights);
        }
        let Some(Command::Kernel { name, addresses, .. }) = plan.commands.pop() else { unreachable!() };
        assert_eq!(name, "optimize");
        assert!(matches!(plan.commands.pop(), Some(Command::Kernel { name, .. }) if name == "limit_offsets"));
        (plan, addresses[1])
    }

    pub fn new(variant: Variant, passes: usize, training: bool, ordered: bool) -> Self {
        Self::lower(variant, passes, training, ordered, false)
    }

    pub fn audit(variant: Variant, passes: usize, ordered: bool) -> Self {
        Self::lower(variant, passes, true, ordered, true)
    }

    fn lower(variant: Variant, passes: usize, training: bool, ordered: bool, audit: bool) -> Self {
        let (mut commands, reservations) = model::record(variant, passes, training, ordered);
        if audit {
            let last = commands
                .iter()
                .position(|command| matches!(command, Command::Kernel { name, .. } if name.contains("classify")))
                .unwrap();
            commands.truncate(last + 1);
        }
        discard_unused_adjoint_pointers(&mut commands, training);
        let forward_end = reservations.last().unwrap().end;
        let owner = |offset: usize| {
            let index = reservations.partition_point(|region| region.end <= offset);
            assert!(reservations[index].contains(&offset));
            index
        };
        let mut lifetimes: Vec<_> =
            reservations.iter().map(|_| Lifetime { first: commands.len(), last: 0, storage: 0..0 }).collect();
        for (position, command) in commands.iter_mut().enumerate() {
            visit(command, |address| {
                if let Some(offset) = address.checked_sub(GRADIENT) {
                    let lifetime = &mut lifetimes[owner(offset)];
                    lifetime.first = lifetime.first.min(position);
                    lifetime.last = position;
                }
            });
        }
        let mut indices: Vec<_> = (0..reservations.len()).collect();
        indices.sort_by_key(|&index| lifetimes[index].first);
        let mut live: Vec<usize> = Vec::new();
        let mut elements = forward_end;
        for index in indices {
            let first = lifetimes[index].first;
            if first == commands.len() {
                break;
            }
            live.retain(|&earlier| lifetimes[earlier].last >= first);
            let count = reservations[index].len();
            let mut start = forward_end;
            for &earlier in &live {
                let occupied = &lifetimes[earlier].storage;
                if start + count <= occupied.start {
                    break;
                }
                start = occupied.end;
            }
            lifetimes[index].storage = start..start + count;
            elements = elements.max(start + count);
            let insertion = live.partition_point(|&earlier| lifetimes[earlier].storage.start < start);
            live.insert(insertion, index);
        }
        for command in &mut commands {
            visit(command, |address| {
                if let Some(offset) = address.checked_sub(GRADIENT) {
                    let index = owner(offset);
                    *address = lifetimes[index].storage.start + (offset - reservations[index].start);
                }
            });
        }
        Self { commands, elements, forward_end }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ARCHITECTURE;

    #[test]
    #[ignore = "uses CUDA"]
    fn compact_training_matches_unshared_adjoints() {
        use crate::{device::Device, lookup, model::INPUT};
        // At two passes the original two disjoint arenas fit even on 4 GiB
        // once their unused trailing capacity is removed.
        let mut separate = model::ordered_training(ARCHITECTURE, 2);
        let compact = Plan::new(ARCHITECTURE, 2, true, true);
        let stride = compact.forward_end;
        for command in &mut separate {
            visit(command, |address| {
                if let Some(offset) = address.checked_sub(GRADIENT) {
                    *address = stride + offset;
                }
            });
        }
        let mut device = Device::with_capacity(false, (2 * stride).max(compact.elements));
        let mut initial = ARCHITECTURE.initial(100);
        initial[model::matrices()..ARCHITECTURE.controller_start()].fill(0.25);
        let count = initial.len();
        initial.resize(count * 3, 0.);
        let mut batch = lookup::batch(100, 0, 5, true);
        batch.extend([1., 0.001, 1.]);
        let mut run = |commands: &[Command]| {
            let Command::Kernel { addresses, .. } = commands.last().unwrap() else { unreachable!() };
            device.upload(0, &initial);
            device.upload(INPUT, &batch);
            device.execute(commands);
            (device.download(addresses[1], count), device.download(0, 3 * count))
        };
        let reference = run(&separate);
        let observed = run(&compact.commands);
        assert!(observed.0 == reference.0 && observed.1 == reference.1);
    }

    #[test]
    fn live_adjoint_views_preserve_offsets_and_never_alias() {
        for passes in [1, 2, 3, 4, 5, 10] {
            for (training, ordered) in [(false, false), (true, false), (true, true)] {
                let (mut original, reservations) = model::record(ARCHITECTURE, passes, training, ordered);
                discard_unused_adjoint_pointers(&mut original, training);
                let mut compact = Plan::new(ARCHITECTURE, passes, training, ordered);
                assert_eq!(original.len(), compact.commands.len());
                let mut regions = std::collections::BTreeMap::new();
                for (position, (before, after)) in original.iter_mut().zip(&mut compact.commands).enumerate() {
                    let mut assigned = Vec::new();
                    visit(after, |address| assigned.push(*address));
                    let mut assigned = assigned.into_iter();
                    visit(before, |address| {
                        let lowered = assigned.next().unwrap();
                        if let Some(offset) = address.checked_sub(GRADIENT) {
                            let region = reservations.iter().find(|region| region.contains(&offset)).unwrap();
                            let start = lowered - (offset - region.start);
                            assert!(start >= compact.forward_end && start + region.len() <= compact.elements);
                            let (first, last, storage) = regions.entry(region.start).or_insert((
                                position,
                                position,
                                start..start + region.len(),
                            ));
                            assert!(*first <= position);
                            assert_eq!(storage.start, start);
                            *last = position;
                        } else {
                            assert_eq!(lowered, *address);
                        }
                        *address = lowered;
                    });
                    assert_eq!(before, after);
                }
                for (index, (first, last, storage)) in regions.values().enumerate() {
                    for (begin, end, other) in regions.values().skip(index + 1) {
                        assert!(
                            last < begin || end < first || storage.end <= other.start || other.end <= storage.start
                        );
                    }
                }
                println!("passes={passes} training={training} ordered={ordered} bytes={}", 4 * compact.elements);
            }
        }
    }
}
