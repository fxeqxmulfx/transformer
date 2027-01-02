//! Which additive characters explain the tied Nano v2 scores?
//! The ranking uses the training split only. A projection changes no weights.
pub(crate) mod basis;
mod capacity;
mod characters;
mod completion;
#[cfg(test)]
mod construction;
mod forecast;
mod gradient;
mod levels;
mod mean_scores;
mod rectangles;
pub(crate) use rectangles::WinnerHistory;
mod rivals;
mod scores;
#[cfg(test)]
mod tests;

use crate::data::P;
use crate::{Outcome, list};
use characters::{Mode, margin, mean, mean_square, oscillation, parity_bound, ranked_modes};
use scores::Scores;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const PAIRS: usize = (P - 1) / 2;
pub(crate) const WIDTH: usize = 32;
type Profile = [f64; P];

#[derive(Clone, Copy)]
struct Projection {
    power: f64,
    retained: usize,
    removed: usize,
    margin: f64,
}

fn project(rows: &[Profile], modes: &[Mode]) -> Outcome<Vec<Projection>> {
    let mut results = vec![Projection { power: 0.0, retained: 0, removed: 0, margin: f64::INFINITY }; modes.len()];
    for row in rows {
        let mut projection = [0.0; P];
        for (mode, result) in modes.iter().zip(&mut results) {
            let coefficient = mode.wave.transform(row);
            result.power += coefficient.power();
            mode.wave.add(coefficient, &mut projection);
            let retained_margin = margin(&projection);
            result.margin = result.margin.min(retained_margin);
            result.retained += usize::from(retained_margin > 0.0);
            let competing = row[1..]
                .iter()
                .zip(&projection[1..])
                .map(|(original, kept)| original - kept)
                .fold(f64::NEG_INFINITY, f64::max);
            result.removed += usize::from(row[0] - projection[0] > competing);
        }
        if modes.len() == PAIRS
            && projection.iter().zip(row).any(|(reconstructed, value)| (reconstructed - value).abs() > 1e-10)
        {
            return Err("Fourier inversion failed".into());
        }
    }
    for result in &mut results {
        result.power /= rows.len() as f64;
    }
    Ok(results)
}

fn spectrum(directory: &Path, seed: u32, epoch: usize, scores: Scores, details: bool) -> Outcome {
    let training = mean(&scores.rows[..scores.training]);
    let full = mean(&scores.rows);
    let modes = ranked_modes(&training, &full, &scores.readout);
    let projections = project(&scores.rows, &modes)?;
    let correct = scores.rows.iter().filter(|row| margin(row) > 0.0).count();
    let minimum = scores.rows.iter().map(margin).fold(f64::INFINITY, f64::min);
    let profile_gap = margin(&training);
    let spread = scores.rows.iter().map(|row| oscillation(row, &training)).fold(0.0_f64, f64::max);
    let parity = parity_bound(&scores.rows);
    let total = scores.rows.iter().map(mean_square).sum::<f64>() / scores.rows.len() as f64;
    let coherent = mean_square(&full);
    let coherent_fraction = coherent / total;
    let mut powers: Vec<_> = modes.iter().map(|mode| mode.average.power()).collect();
    powers.sort_by(|left, right| right.total_cmp(left));
    let energy: f64 = powers.iter().sum();
    let recovered: f64 = projections.iter().map(|result| result.power).sum();
    let readout: f64 = modes.iter().map(|mode| mode.readout_power).sum();
    if !(total > 0.0 && coherent > 0.0 && readout > 0.0)
        || (energy - coherent).abs() > 1e-10 * total
        || (recovered - total).abs() > 1e-10 * total
    {
        return Err("zero energy or inconsistent Parseval sums".into());
    }
    let effective = energy.powi(2) / powers.iter().map(|value| value * value).sum::<f64>();
    let top_fraction = |count: usize| powers[..count].iter().sum::<f64>() / energy;
    let top_sixteen = top_fraction(WIDTH / 2);
    if coherent_fraction > top_sixteen + 1e-10 || parity > minimum + 1e-10 || profile_gap - spread > minimum + 1e-10 {
        return Err("an additive spectrum bound failed".into());
    }
    let ninety = (1..=PAIRS).find(|&count| top_fraction(count) >= 0.9).unwrap();
    let all_retained = projections
        .iter()
        .position(|result| result.retained == scores.rows.len())
        .map(|index| (index + 1).to_string())
        .unwrap_or_default();
    if details {
        let mut file = BufWriter::new(File::create(directory.join(format!("additive-spectrum-{epoch}.csv")))?);
        writeln!(
            file,
            "rank,frequency,training_real,training_imaginary,full_real,full_imaginary,profile_share,mode_coherence,readout_share,retained_correct,retained_margin,removed_correct"
        )?;
        for (index, (mode, result)) in modes.iter().zip(&projections).enumerate() {
            let removed = if index + 1 == PAIRS { String::new() } else { result.removed.to_string() };
            let coherent_power = mode.average.power();
            writeln!(
                file,
                "{},{},{},{},{},{},{},{},{},{},{},{}",
                index + 1,
                mode.wave.frequency,
                mode.fit.real,
                mode.fit.imaginary,
                mode.average.real,
                mode.average.imaginary,
                coherent_power / energy,
                if result.power == 0.0 { 0.0 } else { coherent_power / result.power },
                mode.readout_power / readout,
                result.retained,
                result.margin,
                removed
            )?;
        }
        file.flush()?;
    }
    println!(
        "{seed},{epoch},{correct},{minimum},{coherent_fraction},{effective},{ninety},{},{},{top_sixteen},{profile_gap},{},{parity},{},{},{},{},{},{},{},{},{all_retained}",
        top_fraction(4),
        top_fraction(8),
        profile_gap - spread,
        projections[3].retained,
        projections[3].removed,
        projections[7].retained,
        projections[7].removed,
        projections[11].retained,
        projections[11].removed,
        projections[15].retained,
        projections[15].removed
    );
    Ok(())
}

pub fn report(arguments: &[String]) -> Outcome {
    let directories = list::<String>(arguments, "directory", "runs/addition-unit-rate-first-solution-100000");
    let directory = Path::new(&directories[0]);
    let seeds = crate::comparison::selected_seeds(arguments, directory)?;
    let requested = list::<String>(arguments, "epochs", "terminal");
    let details = list::<bool>(arguments, "details", "false")[0];
    let quantities = list::<String>(arguments, "quantity", "scores");
    let quantity = quantities[0].as_str();
    match quantity {
        "scores" => println!(
            "seed,epoch,correct,minimum_margin,coherent_fraction,effective_pairs,pairs_for_ninety_percent,top_four,top_eight,top_sixteen,training_profile_gap,oscillation_bound,parity_bound,keep_four,remove_four,keep_eight,remove_eight,keep_twelve,remove_twelve,keep_sixteen,remove_sixteen,first_perfect_projection"
        ),
        "gradient" => println!("{}", gradient::HEADER),
        "basis" => println!("{}", basis::HEADER),
        "loss-levels" => println!("{}", levels::HEADER),
        "completion" => println!("{}", completion::HEADER),
        "rectangles" => println!("{}", rectangles::HEADER),
        "forecast" => return forecast::report(directory, &seeds, arguments),
        "basis-windows" => return basis::windows::report(directory, &seeds, arguments),
        "mean-scores" => return mean_scores::report(directory, &seeds, arguments),
        "capacity" => return capacity::report(&seeds),
        "rivals" => return rivals::report(directory, &seeds, &requested, arguments),
        _ => {
            return Err(
                "choose quantity=scores, mean-scores, basis, basis-windows, gradient, loss-levels, forecast, capacity, completion, rectangles or rivals"
                    .into(),
            );
        }
    };
    for seed in seeds {
        let folder = directory.join(format!("seed-{seed}"));
        for selection in &requested {
            let epoch = scores::epoch(&folder, seed, selection)?;
            match quantity {
                "gradient" => gradient::report(&folder, seed, epoch, details)?,
                "basis" => basis::report(&folder, seed, epoch)?,
                "loss-levels" => levels::report(&folder, seed, epoch)?,
                "completion" => completion::report(&folder, seed, epoch, details)?,
                "rectangles" => rectangles::report(&folder, seed, epoch, details)?,
                _ => spectrum(&folder, seed, epoch, scores::read(&folder, seed, epoch)?, details)?,
            }
        }
    }
    Ok(())
}
