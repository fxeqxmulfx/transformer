use super::*;

const HEADER: &str = "mask,numerator,denominator,ffn_input,skip,pre_relu,branch,hidden,class,logits,\
stop_step,stop_correct,best_step,best_correct,first99,first100,nonfinite_at,down_output";

/// A row with the flags of the mask, which reached 99% and 100% at the updates.
fn row(mask: u16, first99: &str, first100: &str) -> String {
    let flags: Vec<_> = (0..9).map(|bit| (mask >> bit & 1).to_string()).collect();
    format!("{mask},{},40,1,40,1,{first99},{first100},,{}\n", flags.join(","), mask >> 9 & 1)
}

fn directory(name: &str) -> Result<std::path::PathBuf> {
    let dir = std::env::temp_dir()
        .join(format!("rotate90-embeddings-test-{}-{name}", std::process::id()));
    fs::create_dir_all(dir.join("d32-relu-h32"))?;
    Ok(dir)
}

fn write(dir: &Path, rows: &[String]) -> Result<()> {
    let text = format!("{HEADER}\n{}", rows.concat());
    Ok(fs::write(dir.join("d32-relu-h32/summary.csv"), text)?)
}

#[test]
fn report_counts_both_modes_and_their_pairs() -> Result<()> {
    let dir = directory("counts")?;
    write(&dir, &[
        row(0, "20", ""),
        row(4, "30", "40"),
        row(8, "10", "40"),
        row(131, "", ""),
        row(135, "20", "30"),
        row(139, "", ""),
    ])?;
    let text = report(&dir)?;
    for line in [
        "| d32-relu-h32 | raw | 3 | 3 | 2 | 4 (FFN input); 8 (skip) at update 40 |",
        "| d32-relu-h32 | RMSNorm | 3 | 1 | 1 | 135 (E[a], E[b], FFN input, E[q]) at update 30 |",
        "| d32-relu-h32 | 99% | 3 | 1 | 2 | 0 | 0 |",
        "| d32-relu-h32 | 100% | 3 | 1 | 1 | 0 | 1 |",
    ] {
        assert!(text.lines().any(|got| got == line), "{line}\n{text}");
    }
    // Nobody at 100%.
    write(&dir, &[row(0, "", ""), row(131, "", "")])?;
    assert!(report(&dir)?.contains("| d32-relu-h32 | RMSNorm | 1 | 0 | 0 | none |"));
    Ok(fs::remove_dir_all(dir)?)
}

#[test]
fn report_refuses_flags_that_differ_and_masks_without_a_partner() -> Result<()> {
    let dir = directory("refuses")?;
    assert!(report(&dir).is_err(), "no summary");
    let mixed = row(128, "", "");
    let lie = row(0, "", "").replacen("0,0,0,", "0,1,1,", 1).replace(",0,0,40,", ",1,0,40,");
    let no_flags = row(131, "", "").replace(",40,", ",40");
    for (what, rows) in [
        ("a mixed mask", vec![row(0, "", ""), row(131, "", ""), mixed]),
        ("flags of another mask", vec![lie, row(131, "", "")]),
        ("a missing field", vec![row(0, "", ""), no_flags]),
        ("a mask twice", vec![row(0, "", ""), row(0, "", ""), row(131, "", "")]),
        ("no partner", vec![row(0, "", ""), row(4, "", ""), row(131, "", "")]),
        ("other partners", vec![row(0, "", ""), row(135, "", "")]),
        ("no rows", Vec::new()),
    ] {
        write(&dir, &rows)?;
        assert!(report(&dir).is_err(), "{what}");
    }
    write(&dir, &[row(0, "", ""), row(131, "", "")])?;
    report(&dir)?;
    Ok(fs::remove_dir_all(dir)?)
}
