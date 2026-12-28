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
    for flag in arguments {
        match flag.to_str() {
            Some("--replicate") => seeds = [103, 104, 105],
            Some("--report") => report = true,
            Some("--long-baseline") => extended = true,
            _ => panic!("expected --replicate, --report, --long-baseline or --explore alone"),
        }
    }
    if report { race::report::compare(root, seeds) } else { race::run(root, seeds, extended) }
}
