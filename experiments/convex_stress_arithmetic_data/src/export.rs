//! Write each case's fixed half-table split as text for the native trainers. Besides the 54
//! catalog cases, it writes the four additional mod-97 polynomials of the capri-micro stress
//! tests, on the same SplitMix64(1) mask.
use crate::{Result, dataset, inventory, reference::SplitMix64};
use std::{fmt::Write as _, fs, path::Path};

/// A polynomial in two inputs, reduced mod 97 by the caller.
pub type Polynomial = fn(u64, u64) -> u64;

/// The additional polynomials `f(a, b) mod 97` and the names of their files.
pub const POLYNOMIALS: [(&str, Polynomial); 4] = [
    ("poly-a4-ab", |a, b| a.pow(4) + a * b),
    ("poly-a5-ab", |a, b| a.pow(5) + a * b),
    ("poly-a3-a2-ab", |a, b| a.pow(3) + a.pow(2) + a * b),
    ("poly-2-a-4a2-a4-ab", |a, b| {
        2 + a + 4 * a.pow(2) + a.pow(4) + a * b
    }),
];

/// The full mod-97 table of `f` in the catalog's order, split as the catalog splits it.
pub fn polynomial(f: Polynomial) -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let mut rows: Vec<_> = (0..97u32)
        .flat_map(|a| (0..97u32).map(move |b| [a, b, (f(a.into(), b.into()) % 97) as u32]))
        .collect();
    SplitMix64(1).shuffle(&mut rows);
    let heldout = rows.split_off(rows.len() / 2);
    (rows, heldout)
}

/// A line `vocabulary P`, then `train a b answer` or `heldout a b answer` for each row in order.
pub fn render(vocabulary: usize, train: &[[u32; 3]], heldout: &[[u32; 3]]) -> Result<String> {
    let mut text = format!("vocabulary {vocabulary}\n");
    for (split, rows) in [("train", train), ("heldout", heldout)] {
        for [a, b, answer] in rows {
            writeln!(text, "{split} {a} {b} {answer}")?;
        }
    }
    Ok(text)
}

/// Write `NAME.rows` for every case into a new directory.
pub fn export(directory: &Path) -> Result<()> {
    fs::create_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?;
    let mut files = Vec::new();
    for row in inventory::cases()? {
        let name = row["case"]["name"].as_str().ok_or("case name")?.to_string();
        let data = dataset::build_catalog(&row)?;
        let (train, heldout) = (&data.training.rows, &data.validation);
        files.push((name, render(data.training.vocabulary, train, heldout)?));
    }
    for (name, f) in POLYNOMIALS {
        let (train, heldout) = polynomial(f);
        files.push((name.to_string(), render(97, &train, &heldout)?));
    }
    for (name, text) in files {
        fs::write(directory.join(format!("{name}.rows")), text)?;
    }
    Ok(())
}
