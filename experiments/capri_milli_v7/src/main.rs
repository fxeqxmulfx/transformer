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
    let root = std::env::args_os().nth(1).expect("supply a run directory");
    race::run(std::path::Path::new(&root));
}
