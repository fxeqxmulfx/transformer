//! Reuse storage after the last consumer on the single CUDA stream.
//! Training keeps forward addresses fixed. A frozen checkpoint can also
//! recycle forward buffers, including all interior views of each reservation.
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

    /// A frozen model never replays the backward pass.
    pub fn inference(variant: Variant, passes: usize) -> Self {
        Self::lower(variant, passes, false, false, true)
    }

    pub fn audit(variant: Variant, passes: usize, ordered: bool) -> Self {
        Self::lower(variant, passes, true, ordered, true)
    }

    fn lower(variant: Variant, passes: usize, training: bool, ordered: bool, frozen: bool) -> Self {
        let (mut commands, reservations) = model::record(variant, passes, training, ordered);
        if frozen && training {
            let last = commands
                .iter()
                .position(|command| matches!(command, Command::Kernel { name, .. } if name.contains("classify")))
                .unwrap();
            commands.truncate(last + 1);
        }
        discard_unused_adjoint_pointers(&mut commands, training);
        // Leave parameters, inputs, logits and ordered reductions at their
        // fixed addresses. Only the first reservation holds raw parameters.
        let forward_end = if frozen { reservations[1].start } else { reservations.last().unwrap().end };
        let mut movable = if frozen { reservations[1..].to_vec() } else { Vec::new() };
        // A distribution audit still clears adjoints and runs the training
        // classifier. Treat these writes as distinct from their forward views.
        if training {
            movable.extend(reservations.iter().map(|region| GRADIENT + region.start..GRADIENT + region.end));
        }
        Self::allocate(commands, &movable, forward_end)
    }

    fn allocate(mut commands: Vec<Command>, reservations: &[Range<usize>], forward_end: usize) -> Self {
        let Some(first) = reservations.first() else {
            return Self { commands, elements: forward_end, forward_end };
        };
        let owner = |offset: usize| {
            let index = reservations.partition_point(|region| region.end <= offset);
            assert!(reservations[index].contains(&offset));
            index
        };
        let mut lifetimes: Vec<_> =
            reservations.iter().map(|_| Lifetime { first: commands.len(), last: 0, storage: 0..0 }).collect();
        for (position, command) in commands.iter_mut().enumerate() {
            visit(command, |address| {
                if *address >= first.start {
                    let lifetime = &mut lifetimes[owner(*address)];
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
                if *address >= first.start {
                    let index = owner(*address);
                    *address = lifetimes[index].storage.start + (*address - reservations[index].start);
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
                let compact = Plan::new(ARCHITECTURE, passes, training, ordered);
                println!("passes={passes} training={training} ordered={ordered} bytes={}", 4 * compact.elements);
                verify_layout(ARCHITECTURE, passes, training, ordered, false, compact);
            }
        }
    }

    #[test]
    fn frozen_plans_preserve_all_live_views_at_every_depth() {
        for variant in [
            model::ORIGINAL,
            Variant::NormalizedValues,
            ARCHITECTURE,
            Variant::StabilizedProjections,
            Variant::BoundedControls,
        ] {
            for passes in 1..=model::MAXIMUM_PASSES {
                let mut maximum = 0;
                for (training, ordered) in [(false, false), (true, false), (true, true)] {
                    let compact =
                        if training { Plan::audit(variant, passes, ordered) } else { Plan::inference(variant, passes) };
                    maximum = maximum.max(compact.elements);
                    verify_layout(variant, passes, training, ordered, true, compact);
                }
                assert!(maximum < Plan::new(variant, passes, false, false).elements);
                println!("{} passes={passes} frozen bytes={}", variant.name(), 4 * maximum);
            }
        }
    }

    fn verify_layout(variant: Variant, passes: usize, training: bool, ordered: bool, frozen: bool, mut compact: Plan) {
        let (mut original, reservations) = model::record(variant, passes, training, ordered);
        if frozen && training {
            let classifier = original
                .iter()
                .position(|command| matches!(command, Command::Kernel { name, .. } if name.contains("classify")))
                .unwrap();
            original.truncate(classifier + 1);
        }
        discard_unused_adjoint_pointers(&mut original, training);
        let fixed = if frozen { reservations[1].start } else { reservations.last().unwrap().end };
        assert_eq!(compact.forward_end, fixed);
        assert_eq!(original.len(), compact.commands.len());
        let mut regions = std::collections::BTreeMap::new();
        for (position, (before, after)) in original.iter_mut().zip(&mut compact.commands).enumerate() {
            let mut assigned = Vec::new();
            visit(after, |address| assigned.push(*address));
            let mut assigned = assigned.into_iter();
            visit(before, |address| {
                let lowered = assigned.next().unwrap();
                if *address >= fixed {
                    let offset = *address % GRADIENT;
                    let region = reservations.iter().find(|region| region.contains(&offset)).unwrap();
                    let displacement = offset - region.start;
                    let start = lowered - displacement;
                    assert!(start >= fixed && start + region.len() <= compact.elements);
                    let (first, last, storage) = regions.entry(*address - displacement).or_insert((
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
                assert!(last < begin || end < first || storage.end <= other.start || other.end <= storage.start);
            }
        }
    }

    #[test]
    #[ignore = "uses CUDA"]
    fn frozen_logits_and_probabilities_match_unshared_forward_storage() {
        use crate::{
            device::Device,
            lookup,
            model::{INPUT, LOGITS, PROBABILITIES},
        };
        let variant = Variant::BoundedControls;
        let mut weights = variant.initial(101);
        weights[model::matrices()..variant.controller_start()].fill(0.2);
        weights[model::shape().gains()..model::shape().offsets()].fill(1.3);
        weights[model::shape().parameters()..model::matrices()].fill(-0.2);
        let mut device = Device::with_capacity(false, Plan::new(variant, 5, true, true).elements);
        device.upload(0, &weights);
        for passes in [1, 5] {
            for (training, ordered) in [(false, false), (true, false), (true, true)] {
                let mut original = Plan::new(variant, passes, training, ordered);
                let compact =
                    if training { Plan::audit(variant, passes, ordered) } else { Plan::inference(variant, passes) };
                original.commands.truncate(compact.commands.len());
                let count = 5 * if training { lookup::SAMPLES } else { lookup::WINDOWS };
                for first in [0, 640] {
                    device.upload(INPUT, &lookup::batch(101, first, 10, training));
                    let run = |plan: &Plan| {
                        device.execute(&plan.commands);
                        [LOGITS, PROBABILITIES].map(|address| device.download(address, count))
                    };
                    let reference = run(&original);
                    let observed = run(&compact);
                    for (expected, actual) in reference.iter().flatten().zip(observed.iter().flatten()) {
                        assert!(actual.is_finite());
                        assert_eq!(expected.to_bits(), actual.to_bits());
                    }
                    assert!(device.download(0, weights.len()) == weights);
                }
            }
        }
    }
}
