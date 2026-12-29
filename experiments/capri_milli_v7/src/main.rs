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
    let mut seeds = [100, 101, 102];
    let mut report = false;
    let mut extended = false;
    let mut unnormalized_controller = false;
    for flag in arguments {
        match flag.to_str() {
            Some("--replicate") => seeds = [103, 104, 105],
            Some("--report") => report = true,
            Some("--long-baseline") => extended = true,
            Some("--unnormalized-controller") => unnormalized_controller = true,
            _ => {
                panic!("expected --replicate, --report, --long-baseline, --unnormalized-controller or --explore alone")
            }
        }
    }
    if unnormalized_controller {
        assert!(
            !extended && seeds[0] == 100,
            "--unnormalized-controller covers all six seeds and accepts only --report"
        );
        let seeds = [100, 101, 102, 103, 104, 105];
        let variant = model::Variant::UnnormalizedController;
        if report {
            race::report::compare(root, seeds, &[model::Variant::from_index(2).name(), variant.name()]);
        } else {
            race::run(root, seeds, &[variant], false);
        }
    } else if report {
        race::report::compare(root, seeds, &race::report::original_models());
    } else {
        let variants = (0..=if extended { 0 } else { 6 }).map(model::Variant::from_index).collect::<Vec<_>>();
        race::run(root, seeds, &variants, extended);
    }
}
