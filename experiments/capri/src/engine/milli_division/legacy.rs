//! Collect completed cases from the original grid, which always normalized Q and K.
use super::{MILLI_ATTENTION_MASK_BITS, MODULUS, Result, grid_cases};
use crate::engine::{MILLI_KEY_NORM, MILLI_QUERY_NORM};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
};

const BOTH: u8 = MILLI_QUERY_NORM | MILLI_KEY_NORM;
const MANIFEST: &str = "legacy-reuse.json";

pub(super) fn covers(mask: u8) -> bool {
    mask & BOTH == BOTH
}

pub(super) fn prepare(out: &Path, source: &Path, budget: u32, peak_rate: f32) -> Result<()> {
    let source = source.canonicalize()?;
    if source == out.canonicalize()? || source.join(MANIFEST).exists() {
        return Err(
            "expected a separate source directory from the original eight-mask grid".into(),
        );
    }
    let checksum = fs::read_to_string(source.join("binary.sha256"))?;
    let sha = checksum
        .split_whitespace()
        .next()
        .filter(|hash| hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or("invalid binary.sha256 in the legacy grid")?;
    let manifest = json!({
        "source": source,
        "binary_sha256": sha,
        "budget": budget,
        "peak_rate": peak_rate,
    });
    let pending = out.join("legacy-reuse.tmp");
    fs::write(&pending, serde_json::to_vec_pretty(&manifest)?)?;
    fs::rename(pending, out.join(MANIFEST))?;
    Ok(())
}

/// Copy files only after the source has published its atomic result marker.
/// The lock allows collection while the new grid trains its other masks.
pub(crate) fn collect(out: &Path) -> Result<usize> {
    let manifest = File::open(out.join(MANIFEST))?;
    manifest.lock()?;
    let manifest_data: Value = serde_json::from_reader(&manifest)?;
    let source = Path::new(
        manifest_data["source"]
            .as_str()
            .ok_or("missing legacy source")?,
    );
    let mut pending = 0;
    let mut copied = 0;
    for case in grid_cases().filter(|case| covers(case.mask)) {
        let destination = out.join(case.name());
        if destination.join("result.json").is_file() {
            continue;
        }
        let mut original = case;
        original.mask &= !BOTH;
        let name = original.name();
        let original_dir = source.join(&name);
        let original_result = original_dir.join("result.json");
        let file = match File::open(&original_result) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                pending += 1;
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let mut record: Value = serde_json::from_reader(file)?;
        if record.get("mask_bits").is_some()
            || record["mask"] != original.mask
            || record["depth"] != original.depth
            || record["seed"] != original.seed
            || record["budget"] != manifest_data["budget"]
            || record["peak_rate"] != manifest_data["peak_rate"]
            || record["held_out"] != MODULUS * (MODULUS - 1) / 2
        {
            return Err(format!(
                "legacy case {} does not match this grid",
                original_result.display()
            )
            .into());
        }
        record["mask"] = json!(case.mask);
        record["mask_bits"] = json!(MILLI_ATTENTION_MASK_BITS);
        record["reused_from"] = json!({
            "case": original_dir,
            "mask": original.mask,
            "binary_sha256": manifest_data["binary_sha256"],
        });
        fs::create_dir_all(&destination)?;
        fs::copy(
            original_dir.join("curve.csv"),
            destination.join("curve.csv"),
        )?;
        fs::copy(
            source.join(format!("{name}.log")),
            out.join(format!("{}.log", case.name())),
        )?;
        let pending_result = destination.join("result.tmp");
        fs::write(&pending_result, serde_json::to_vec_pretty(&record)?)?;
        fs::rename(pending_result, destination.join("result.json"))?;
        copied += 1;
    }
    println!("Legacy cases: {copied} collected, {pending} pending");
    Ok(pending)
}

#[test]
fn collection_waits_for_the_result_and_keeps_the_legacy_case_intact() -> Result<()> {
    let root = std::env::temp_dir().join(format!("capri-legacy-reuse-{}", std::process::id()));
    fs::create_dir(&root)?;
    let source = root.join("source");
    let out = root.join("expanded");
    let original = source.join("d128-s11-m3");
    let expanded = out.join("d128-s11-m27");
    fs::create_dir_all(&original)?;
    fs::create_dir(&out)?;
    fs::write(
        source.join("binary.sha256"),
        format!("{}  target/release/capri\n", "a".repeat(64)),
    )?;
    fs::write(original.join("curve.csv"), "original curve\n")?;
    fs::write(source.join("d128-s11-m3.log"), "original log\n")?;
    prepare(&out, &source, 10_000, 0.01)?;
    assert_eq!(collect(&out)?, 72);
    assert!(!expanded.exists());

    let mut record = json!({
        "mask": 3, "depth": 128, "seed": 11, "held_out": 4656,
        "budget": 1000, "peak_rate": 0.01_f32,
    });
    let original_result = original.join("result.json");
    fs::write(&original_result, serde_json::to_vec(&record)?)?;
    assert!(collect(&out).is_err());
    assert!(!expanded.exists());

    record["budget"] = json!(10000);
    let original_bytes = serde_json::to_vec(&record)?;
    fs::write(&original_result, &original_bytes)?;
    assert_eq!(collect(&out)?, 71);
    assert_eq!(collect(&out)?, 71);
    assert_eq!(fs::read(&original_result)?, original_bytes);
    assert_eq!(fs::read(expanded.join("curve.csv"))?, b"original curve\n");
    assert_eq!(fs::read(out.join("d128-s11-m27.log"))?, b"original log\n");
    let imported: Value = serde_json::from_reader(File::open(expanded.join("result.json"))?)?;
    assert_eq!(imported["mask"], 27);
    assert_eq!(imported["mask_bits"], 5);
    assert_eq!(imported["reused_from"]["mask"], 3);
    fs::remove_dir_all(root)?;
    Ok(())
}
