//! Write each case's fixed half-table split as text for the native trainers. Besides the 54
//! catalog cases, it writes the four additional mod-97 polynomials of the capri-micro stress
//! tests, on the same SplitMix64(1) mask, and its four small tables with their own observed cells.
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

/// A small table of the capri-micro stress tests: every pair of `0..vocabulary` in row-major order,
/// trained where `observed` holds and held out elsewhere.
pub struct Small {
    pub name: &'static str,
    pub vocabulary: u32,
    pub answer: fn(u32, u32) -> u32,
    pub observed: fn(u32, u32) -> bool,
}

/// The two mod-4 sums on two diagonals `b - a mod 4`, the product mod 2 on its diagonal, and
/// `[a / 2 = b / 2]` on `{0,1,2,3}` observed on the diagonal and four more cells.
pub const SMALL: [Small; 4] = [
    Small {
        name: "sum-mod4-diagonals-0-1",
        vocabulary: 4,
        answer: |a, b| (a + b) % 4,
        observed: |a, b| matches!((b + 4 - a) % 4, 0 | 1),
    },
    Small {
        name: "sum-mod4-diagonals-0-2",
        vocabulary: 4,
        answer: |a, b| (a + b) % 4,
        observed: |a, b| matches!((b + 4 - a) % 4, 0 | 2),
    },
    Small {
        name: "arithmetic-mul-p2-nonunique",
        vocabulary: 2,
        answer: |a, b| a * b % 2,
        observed: |a, b| a == b,
    },
    Small {
        name: "two-block-equality",
        vocabulary: 4,
        answer: |a, b| u32::from(a / 2 == b / 2),
        observed: |a, b| a == b || matches!((a, b), (0, 1) | (2, 3) | (0, 2) | (1, 3)),
    },
];

/// The rows of a small table, split by its observed cells.
pub fn small(table: &Small) -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let n = table.vocabulary;
    (0..n)
        .flat_map(|a| (0..n).map(move |b| [a, b, (table.answer)(a, b)]))
        .partition(|&[a, b, _]| (table.observed)(a, b))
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
    for table in &SMALL {
        let (train, heldout) = small(table);
        files.push((
            table.name.to_string(),
            render(table.vocabulary as usize, &train, &heldout)?,
        ));
    }
    for (name, text) in files {
        fs::write(directory.join(format!("{name}.rows")), text)?;
    }
    Ok(())
}
