mod device;
mod lookup;
mod model;

mod race;
#[cfg(test)]
#[path = "../../capri_milli_v6/src/reference.rs"]
mod reference;
#[cfg(test)]
mod tests;

fn main() {
    let mut arguments = std::env::args_os().skip(1);
    let directory = arguments.next().expect("supply a run directory");
    let root = std::path::Path::new(&directory);
    let arguments: Vec<_> = arguments.collect();
    if arguments == ["--explore"] {
        race::report::explore(root);
        return;
    }
    let mut replicate = false;
    let mut report = false;
    let mut extended = false;
    let mut unnormalized_controller = false;
    let mut controller_replication = false;
    let mut pass_sweep = false;
    for flag in arguments {
        match flag.to_str() {
            Some("--replicate") => replicate = true,
            Some("--report") => report = true,
            Some("--long-baseline") => extended = true,
            Some("--unnormalized-controller") => unnormalized_controller = true,
            Some("--controller-replication") => controller_replication = true,
            Some("--pass-sweep") => pass_sweep = true,
            _ => panic!("unknown option {flag:?} or incompatible use of --explore"),
        }
    }
    if unnormalized_controller || controller_replication || pass_sweep {
        assert!(!extended && !replicate, "controller studies use separate six-seed groups");
        assert!(!unnormalized_controller || !(controller_replication || pass_sweep));
        let seeds =
            if controller_replication { [106, 107, 108, 109, 110, 111] } else { [100, 101, 102, 103, 104, 105] };
        let pair = [model::Variant::from_index(2), model::Variant::UnnormalizedController];
        if pass_sweep {
            assert!(!report, "--pass-sweep prints its own report");
            race::sweep(root, seeds, pair);
        } else if report {
            race::report::compare(root, seeds, &pair.map(model::Variant::name));
        } else {
            race::run(root, seeds, if controller_replication { &pair } else { &pair[1..] }, false);
        }
        return;
    }
    let seeds = if replicate { [103, 104, 105] } else { [100, 101, 102] };
    if report {
        race::report::compare(root, seeds, &race::report::original_models());
    } else {
        let variants = (0..=if extended { 0 } else { 6 }).map(model::Variant::from_index).collect::<Vec<_>>();
        race::run(root, seeds, &variants, extended);
    }
}
