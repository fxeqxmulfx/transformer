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
    match arguments.next() {
        None => race::run(root),
        Some(flag) if flag == "--report" && arguments.next().is_none() => race::report::compare(root),
        _ => panic!("expected a directory and optional --report"),
    }
}
