//! Which characters the units at `b` mix, beside the waves of the clock.
//!
//!     units-and-waves read THREADS FOLDER WEIGHT_FILE...
//!     units-and-waves report READING...
//!     units-and-waves link READING... -- CLOCK...
//!     units-and-waves selection THREADS RUN_DIRECTORY...
//!     units-and-waves characters WEIGHT_FILE...
//!     units-and-waves ambiguity WEIGHT_FILE...
//!     units-and-waves swap WEIGHT_FILE...
//!     units-and-waves sweep WEIGHT_FILE...
//!     units-and-waves products WEIGHT_FILE...
//!     units-and-waves theorems FOLDER WEIGHT_FILE...
//!
//! `read` takes weights of `capri_milli_mixed` with four blocks, width 128, 4 heads and 128 units and leaves the
//! clock and the functions of the units of each in a file of the folder, named after the run. `report` prints for such
//! files the waves of the clock with the group that their ratios generate, and the readings of
//! `../tracks/units-and-waves.md`. The ranks of the clocks are among the files of the call. `link` prints these ranks for
//! the units of the first files and the clocks of the others. The first clock is the own one of the first network, and so
//! on; there may be more clocks than networks. `products` prints how much of a unit is a function of `a / b`, and how much
//! the best product `f(a) g(b)` has of it, see `products.rs`. `theorems` prints what `real_unit_of_service` says of these best products, for all waves and
//! for those of the clock that `read` left in the folder, see `theorems.rs`.

mod ambiguity;
#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/model.rs"]
mod model;
mod network;
mod products;
#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/spectrum.rs"]
mod spectrum;
#[allow(dead_code)]
#[path = "../../../capri_milli_bases/src/split.rs"]
mod split;
mod statistics;
mod swap;
#[cfg(test)]
mod tests;
mod theorems;

use network::Reading;
use spectrum::Random;
use statistics::*;
use std::path::Path;

type Outcome = Result<(), Box<dyn std::error::Error>>;

fn main() -> Outcome {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<&str>>().as_slice() {
        ["read", threads, folder, files @ ..] => read(threads.parse()?, Path::new(folder), files),
        ["report", files @ ..] if files.len() > 1 => report(files),
        ["link", files @ ..] => {
            let middle = files.iter().position(|file| *file == "--").ok_or("no -- before the clocks")?;
            link(&files[..middle], &files[middle + 1..])
        }
        ["selection", threads, folders @ ..] if !folders.is_empty() => selection(threads.parse()?, folders),
        ["characters", files @ ..] if !files.is_empty() => characters(files),
        ["ambiguity", files @ ..] if !files.is_empty() => ambiguity::run(files),
        ["swap", files @ ..] if !files.is_empty() => swap::run(files, false),
        ["sweep", files @ ..] if !files.is_empty() => swap::run(files, true),
        ["products", files @ ..] if !files.is_empty() => {
            println!("run | by what a unit writes: function of a / b, best product, the same beside sums, on products | all alike");
            files.iter().try_for_each(|file| Ok(products::report(file)?))
        }
        ["theorems", folder, files @ ..] if !files.is_empty() => {
            println!("run | all waves: service, above the blur, promised, found | blur of the clock | its waves: the same | promises broken");
            files.iter().try_for_each(|file| Ok(theorems::report(folder, file)?))
        }
        _ => Err("usage: units-and-waves read THREADS FOLDER WEIGHT_FILE... | report READING READING... | link READING... -- CLOCK... | characters WEIGHT_FILE... | ambiguity WEIGHT_FILE... | swap WEIGHT_FILE... | sweep WEIGHT_FILE... | products WEIGHT_FILE... | theorems FOLDER WEIGHT_FILE...".into()),
    }
}

fn read(threads: usize, folder: &Path, files: &[&str]) -> Outcome {
    for file in files {
        let run =
            Path::new(file).parent().and_then(Path::file_name).ok_or("a weight file stands in the folder of a run")?;
        network::read(Path::new(file), threads)?.save(&folder.join(run))?;
    }
    Ok(())
}

fn report(files: &[&str]) -> Outcome {
    let readings: Vec<Reading> = files.iter().map(|file| Reading::load(Path::new(file))).collect::<Result<_, _>>()?;
    let clocks: Vec<Waves> = readings.iter().map(Waves::of).collect();
    println!(
        "run | right | waves | index | blur | squares | service of the clock's waves, of the others; without a = 0"
    );
    for ((file, reading), clock) in files.iter().zip(&readings).zip(&clocks) {
        let sizes = Units::of(reading, false).sizes;
        let service = |own, zero| service(reading, &sizes, clock, own, zero);
        println!(
            "{} | {:.4} | {:?} | {} | {:.2} | {:.2} | {:.3}, {:.3}; {:.3}, {:.3}",
            Path::new(file).display(),
            reading.right,
            clock.frequencies,
            clock.index(),
            clock.blur(),
            clock.balance(),
            service(true, true),
            service(false, true),
            service(true, false),
            service(false, false),
        );
    }
    for equal in [false, true] {
        let networks: Vec<Units> = readings.iter().map(|reading| Units::of(reading, equal)).collect();
        println!("\nunits counted {}", if equal { "equally" } else { "by what they write" });
        println!("run | single | pair, random, rank | pair, random of its parity, rank | parity, random, rank");
        let mut means = [0.0; 3];
        for (file, units) in files.iter().zip(&networks) {
            let mut random = Random(1);
            let found = [
                units.legendre_pairs(false, &mut random),
                units.legendre_pairs(true, &mut random),
                units.parity(&mut random),
            ];
            means.iter_mut().zip(found).for_each(|(sum, found)| *sum += found[2] / files.len() as f64);
            let [pair, same, parity] = found.map(|[own, others, rank]| format!("{own:.3}, {others:.3}, {rank:.3}"));
            println!("{} | {:.3} | {pair} | {same} | {parity}", Path::new(file).display(), units.single());
        }
        println!("mean ranks: {means:.3?}");
        print_links(&networks, &clocks);
    }
    Ok(())
}

fn load(files: &[&str]) -> std::io::Result<Vec<Reading>> {
    files.iter().map(|file| Reading::load(Path::new(file))).collect()
}

fn link(networks: &[&str], clocks: &[&str]) -> Outcome {
    if networks.is_empty() || clocks.len() < networks.len() || clocks.len() < 2 {
        return Err("every network needs a clock of its own, and there have to be two clocks".into());
    }
    let clocks: Vec<Waves> = load(clocks)?.iter().map(Waves::of).collect();
    let networks = load(networks)?;
    for equal in [false, true] {
        println!("units counted {}", if equal { "equally" } else { "by what they write" });
        let units: Vec<Units> = networks.iter().map(|reading| Units::of(reading, equal)).collect();
        print_links(&units, &clocks);
    }
    Ok(())
}

fn print_links(networks: &[Units], clocks: &[Waves]) {
    for reward in [Reward::Mixtures, Reward::Characters, Reward::Waves] {
        let table = rewards(reward, networks, clocks);
        let rank =
            |(place, row): (usize, &Vec<f64>)| row.iter().filter(|value| **value < row[place]).count().to_string();
        let own: Vec<String> = table.iter().enumerate().map(rank).collect();
        let [mean, chance] = mean_rank(&table, &mut Random(1));
        let ratio = |(place, row): (usize, &Vec<f64>)| row[place] * row.len() as f64 / row.iter().sum::<f64>();
        let ratio = table.iter().enumerate().map(ratio).sum::<f64>() / table.len() as f64;
        println!(
            "{reward:?}: ranks {} of {}, mean {mean:.3}, by chance {chance:.4}; own over the mean of all {ratio:.3}",
            own.join(" "),
            clocks.len() - 1
        );
    }
}

/// Inspect the denominator before any shift is visible, even if the quotient has been renamed.
fn characters(files: &[&str]) -> Outcome {
    println!("weights\ttotal\tleading_character\tleading_share\tquotients_per_phase\tshare_with_four_per_phase");
    for file in files {
        let units = network::of_units(Path::new(file), network::unit_of_table)?;
        let powers = character_powers(&units);
        let total = powers.iter().sum::<f64>();
        if !total.is_finite() || total <= 0.0 {
            return Err(format!("no measurable quotient dependence in {file}").into());
        }
        let leading =
            (0..powers.len()).reduce(|best, next| if powers[next] > powers[best] { next } else { best }).unwrap();
        let character = leading + 1;
        let share = powers[leading] / total;
        let multiplicity = greatest_common_divisor(character, spectrum::ORDER);
        let four = powers
            .iter()
            .enumerate()
            .filter(|(index, _)| greatest_common_divisor(index + 1, spectrum::ORDER) == 4)
            .map(|(_, power)| power)
            .sum::<f64>()
            / total;
        println!("{file}\t{total:.9}\t{character}\t{share:.8}\t{multiplicity}\t{four:.8}");
    }
    Ok(())
}

/// Read the clock and the first three feed-forward layers independently of the training program.
fn selection(threads: usize, folders: &[&str]) -> Outcome {
    if threads == 0 {
        return Err("selection requires at least one thread".into());
    }
    println!("directory\taccuracy\timplanted_wave_power\tpair_excess\tcharacter_24_power\tsquare_imbalance");
    let logarithms = spectrum::logarithms();
    for folder in folders {
        let directory = Path::new(folder);
        let planted = std::fs::read_to_string(directory.join("frequencies.txt"))?
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if !(planted.len() == 4 || planted == [24]) || planted.iter().any(|number| !(1..=48).contains(number)) {
            return Err("unexpected planted frequencies".into());
        }
        let reading = network::read(&directory.join("weights-40000.f32"), threads)?;
        let units = Units::of(&reading, false);
        let [paired, random, _] = units.legendre_pairs(true, &mut Random(2026));
        let excess = paired - random;
        let character = units.sizes.iter().zip(&units.shares).map(|(weight, powers)| weight * powers[23]).sum::<f64>();
        let imbalance = reading
            .waves
            .iter()
            .enumerate()
            .map(|(index, &power)| if logarithms[index + 1] % 2 == 0 { power } else { -power })
            .sum::<f64>()
            .abs();
        let implanted = if planted.len() == 4 {
            format!("{:.8}", planted.iter().map(|frequency| reading.waves[frequency - 1]).sum::<f64>())
        } else {
            "NA".to_string()
        };
        println!("{folder}\t{:.8}\t{implanted}\t{excess:.8}\t{character:.8}\t{imbalance:.8}", reading.right);
    }
    Ok(())
}
