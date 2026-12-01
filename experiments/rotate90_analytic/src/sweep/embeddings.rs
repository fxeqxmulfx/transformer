//! The cells of a projected grid with the embedding rows raw and normalized, read back from their
//! `summary.csv`.
use super::Placement;
use crate::Result;
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::Path,
};

#[cfg(test)]
mod tests;

/// The first updates at which a mask reached 99% and 100%.
#[derive(Clone, Copy)]
struct Row {
    first99: Option<u32>,
    first100: Option<u32>,
}

/// A cell's rows of one setting of the switch, by the mask without the embedding bits.
type Mode = BTreeMap<u16, Row>;

/// Both modes of a cell. A row whose three embedding flags differ, or are not the ones of its mask,
/// is an error, and so is a mask without its partner in the other mode.
fn read_cell(path: &Path) -> Result<[Mode; 2]> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header: Vec<_> = lines.next().unwrap_or_default().split(',').collect();
    let column = |name: &str| {
        let at = header.iter().position(|&column| column == name);
        at.ok_or_else(|| format!("{} has no column {name}", path.display()))
    };
    let (mask, first99, first100) = (column("mask")?, column("first99")?, column("first100")?);
    let flags = [column("numerator")?, column("denominator")?, column("class")?];
    let sites = [Placement::NUMERATOR, Placement::DENOMINATOR, Placement::CLASS];
    let mut modes = [Mode::new(), Mode::new()];
    for line in lines {
        let fields: Vec<_> = line.split(',').collect();
        let wrong = |what: &str| format!("{}: {what} in the row {line}", path.display());
        if fields.len() != header.len() {
            return Err(wrong("a missing field").into());
        }
        let update = |at: usize| -> Result<Option<u32>> {
            Ok((!fields[at].is_empty()).then(|| fields[at].parse()).transpose()?)
        };
        let id: u16 = fields[mask].parse()?;
        if flags.iter().any(|&at| fields[at] != fields[flags[0]]) {
            return Err(wrong("embedding flags that differ").into());
        }
        for (&at, site) in flags.iter().zip(sites) {
            if fields[at] != u8::from(Placement(id).has(site)).to_string() {
                return Err(wrong("an embedding flag that its mask does not have").into());
            }
        }
        let mode = &mut modes[usize::from(id & Placement::EMBEDDINGS != 0)];
        let row = Row { first99: update(first99)?, first100: update(first100)? };
        if mode.insert(id & !Placement::EMBEDDINGS, row).is_some() {
            return Err(wrong("a mask twice").into());
        }
    }
    let [raw, normalized] = &modes;
    if raw.is_empty() || !raw.keys().eq(normalized.keys()) {
        return Err(format!(
            "{} has {} raw masks and {} normalized ones, which are not pairs",
            path.display(),
            raw.len(),
            normalized.len()
        )
        .into());
    }
    Ok(modes)
}

/// The masks that reach 100% at the earliest update, and that update.
fn first_perfect(mode: &Mode, switch: u16) -> String {
    let Some(update) = mode.values().filter_map(|row| row.first100).min() else {
        return "none".to_owned();
    };
    let masks: Vec<_> = mode
        .iter()
        .filter(|(_, row)| row.first100 == Some(update))
        .map(|(&mask, _)| {
            let mask = Placement(mask | switch);
            format!("{} ({})", mask.0, mask.names())
        })
        .collect();
    format!("{} at update {update}", masks.join("; "))
}

/// Both modes of every finished cell of the directory, as Markdown: how many masks reach 99% and
/// 100%, which is the first at 100%, and how the pairs of masks that differ in the switch only agree.
pub(crate) fn report(directory: &Path) -> Result<String> {
    let mut cells = Vec::new();
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        let depth = name.strip_prefix('d').and_then(|rest| rest.split_once('-'));
        if let Some(depth) = depth.and_then(|(depth, _)| depth.parse::<u16>().ok()) {
            cells.push((depth, name));
        }
    }
    cells.sort_unstable();
    if cells.is_empty() {
        return Err(format!("{} has no cells of a grid", directory.display()).into());
    }
    let mut text = String::from(
        "| Cell | Embeddings | Masks | Reached 99% | Reached 100% | First at 100% |\n\
         | --- | --- | ---: | ---: | ---: | --- |\n",
    );
    let mut pairs = String::from(
        "\n| Cell | Level | Pairs | Both | Only raw | Only normalized | Neither |\n\
         | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (_, name) in &cells {
        let modes = read_cell(&directory.join(name).join("summary.csv"))?;
        for (mode, (label, switch)) in
            modes.iter().zip([("raw", 0), ("RMSNorm", Placement::EMBEDDINGS)])
        {
            let near = mode.values().filter(|row| row.first99.is_some()).count();
            let perfect = mode.values().filter(|row| row.first100.is_some()).count();
            let first = first_perfect(mode, switch);
            writeln!(text, "| {name} | {label} | {} | {near} | {perfect} | {first} |", mode.len())?;
        }
        let [raw, normalized] = &modes;
        let levels: [(&str, fn(&Row) -> bool); 2] =
            [("99%", |row| row.first99.is_some()), ("100%", |row| row.first100.is_some())];
        for (level, reached) in levels {
            // Neither, only the raw one, only the normalized one, and both.
            let mut counts = [0; 4];
            for (a, b) in raw.values().zip(normalized.values()) {
                counts[usize::from(reached(a)) + 2 * usize::from(reached(b))] += 1;
            }
            let [neither, only_raw, only_normalized, both] = counts;
            writeln!(
                pairs,
                "| {name} | {level} | {} | {both} | {only_raw} | {only_normalized} | {neither} |",
                raw.len()
            )?;
        }
    }
    Ok(text + &pairs)
}
