//! Collect cases shared with earlier versions of the grid.
use super::{MILLI_ATTENTION_MASK_BITS, MODULUS, Result, grid_cases};
use crate::engine::{
    MILLI_KEY_NORM, MILLI_NO_ATTENTION_DEPTH_GAIN, MILLI_QUERY_NORM, ResidualGains,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
};

const BOTH: u16 = MILLI_QUERY_NORM | MILLI_KEY_NORM;
const MANIFEST: &str = "legacy-reuse.json";
pub(super) const MASK_BITS_FILE: &str = "mask-bits";

pub(super) fn covers(mask: u16, source_bits: u64) -> bool {
    match source_bits {
        3 => (BOTH..BOTH + 8).contains(&mask),
        5 => mask < 32,
        12 => mask < 4096,
        14 => mask < 1 << 14,
        bits if bits == u64::from(MILLI_ATTENTION_MASK_BITS) => true,
        _ => false,
    }
}

fn source_mask_bits(source: &Path) -> Result<u64> {
    match fs::read_to_string(source.join(MASK_BITS_FILE)) {
        Ok(bits) => return Ok(bits.trim().parse()?),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    match File::open(source.join(MANIFEST)) {
        Ok(file) => {
            let manifest: Value = serde_json::from_reader(file)?;
            return Ok(manifest["target_mask_bits"].as_u64().unwrap_or(5));
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    for case in grid_cases(5, false) {
        match File::open(source.join(case.name()).join("result.json")) {
            Ok(file) => {
                let record: Value = serde_json::from_reader(file)?;
                return Ok(record["mask_bits"].as_u64().unwrap_or(3));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(3)
}

/// The activation of the FFNs of a record or a manifest: ReLU unless it says otherwise, as before SiLU.
fn activation(record: &Value) -> &str {
    record["activation"].as_str().unwrap_or("relu")
}

pub(super) fn prepare(
    out: &Path,
    source: &Path,
    budget: u32,
    peak_rate: f32,
    silu: bool,
) -> Result<u64> {
    let source = source.canonicalize()?;
    if source == out.canonicalize()? {
        return Err("expected a separate source directory for reuse".into());
    }
    let source_bits = source_mask_bits(&source)?;
    if !matches!(source_bits, 3 | 5 | 12 | 14)
        && source_bits != u64::from(MILLI_ATTENTION_MASK_BITS)
    {
        return Err("reuse expects a source from a supported Capri-Milli division grid".into());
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
        "source_mask_bits": source_bits,
        "target_mask_bits": MILLI_ATTENTION_MASK_BITS,
        "target_tie_qk_inputs": true,
        "activation": if silu { "silu" } else { "relu" },
    });
    let pending = out.join("legacy-reuse.tmp");
    fs::write(&pending, serde_json::to_vec_pretty(&manifest)?)?;
    fs::rename(pending, out.join(MANIFEST))?;
    Ok(source_bits)
}

/// Copy files only after the source has published its atomic result marker.
/// The lock allows collection while the new grid trains its other masks.
pub(crate) fn collect(out: &Path) -> Result<usize> {
    let manifest = File::open(out.join(MANIFEST))?;
    manifest.lock()?;
    let manifest_data: Value = serde_json::from_reader(&manifest)?;
    let source_bits = manifest_data["source_mask_bits"].as_u64().unwrap_or(3);
    let target_bits = manifest_data["target_mask_bits"].as_u64().unwrap_or(5);
    let tie_qk_inputs = manifest_data["target_tie_qk_inputs"]
        .as_bool()
        .unwrap_or(false);
    if !matches!(target_bits, 5 | 12 | 14) && target_bits != u64::from(MILLI_ATTENTION_MASK_BITS) {
        return Err("unrecognized mask layout in the reuse manifest".into());
    }
    let source = Path::new(
        manifest_data["source"]
            .as_str()
            .ok_or("missing legacy source")?,
    );
    let mut pending = 0;
    let mut copied = 0;
    for case in grid_cases(target_bits, tie_qk_inputs).filter(|case| covers(case.mask, source_bits))
    {
        let destination = out.join(case.name());
        if destination.join("result.json").is_file() {
            continue;
        }
        let mut original = case;
        if source_bits == 3 {
            original.mask &= !BOTH;
        }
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
        if record["mask_bits"].as_u64().unwrap_or(3) != source_bits
            || record["mask"] != original.mask
            || record["depth"] != original.depth
            || record["seed"] != original.seed
            || record["budget"] != manifest_data["budget"]
            || record["peak_rate"] != manifest_data["peak_rate"]
            || record["held_out"] != MODULUS * (MODULUS - 1) / 2
            || activation(&record) != activation(&manifest_data)
        {
            return Err(format!(
                "legacy case {} does not match this grid",
                original_result.display()
            )
            .into());
        }
        if case.mask & MILLI_NO_ATTENTION_DEPTH_GAIN != 0
            && record["ffn_residual_gain"].as_f64().map(|gain| gain as f32)
                != Some(ResidualGains::new(case.mask, case.depth).depth)
        {
            return Err(format!(
                "{}: incompatible FFN gain for attention-only bit 16384",
                original_result.display()
            )
            .into());
        }
        record["mask"] = json!(case.mask);
        record["mask_bits"] = json!(target_bits);
        if record.get("reused_from").is_none() {
            record["reused_from"] = json!({
                "case": original_dir,
                "mask": original.mask,
                "binary_sha256": manifest_data["binary_sha256"],
            });
        }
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
    prepare(&out, &source, 10_000, 0.01, false)?;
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
    fs::write(&original_result, serde_json::to_vec(&record)?)?;
    // A SiLU grid takes no ReLU case.
    prepare(&out, &source, 10_000, 0.01, true)?;
    assert!(collect(&out).is_err());
    assert!(!expanded.exists());
    prepare(&out, &source, 10_000, 0.01, false)?;
    let original_bytes = serde_json::to_vec(&record)?;
    fs::write(&original_result, &original_bytes)?;
    assert_eq!(collect(&out)?, 71);
    assert_eq!(collect(&out)?, 71);
    assert_eq!(fs::read(&original_result)?, original_bytes);
    assert_eq!(fs::read(expanded.join("curve.csv"))?, b"original curve\n");
    assert_eq!(fs::read(out.join("d128-s11-m27.log"))?, b"original log\n");
    let imported: Value = serde_json::from_reader(File::open(expanded.join("result.json"))?)?;
    assert_eq!(imported["mask"], 27);
    assert_eq!(imported["mask_bits"], MILLI_ATTENTION_MASK_BITS);
    assert_eq!(imported["reused_from"]["mask"], 3);
    let next = root.join("next");
    fs::create_dir(&next)?;
    let mut earlier_manifest: Value = serde_json::from_slice(&fs::read(out.join(MANIFEST))?)?;
    earlier_manifest["target_mask_bits"] = json!(5);
    fs::write(out.join(MANIFEST), serde_json::to_vec(&earlier_manifest)?)?;
    fs::write(
        out.join("binary.sha256"),
        fs::read(source.join("binary.sha256"))?,
    )?;
    let mut earlier = imported;
    earlier["mask_bits"] = json!(5);
    fs::write(expanded.join("result.json"), serde_json::to_vec(&earlier)?)?;
    assert_eq!(prepare(&next, &out, 10_000, 0.01, false)?, 5);
    assert_eq!(collect(&next)?, 143);
    let transferred: Value =
        serde_json::from_reader(File::open(next.join("d128-s11-m27/result.json"))?)?;
    assert_eq!(transferred["mask_bits"], MILLI_ATTENTION_MASK_BITS);
    assert_eq!(transferred["reused_from"], earlier["reused_from"]);
    let newest = root.join("newest");
    fs::create_dir(&newest)?;
    fs::write(next.join(MASK_BITS_FILE), "12\n")?;
    fs::write(
        next.join("binary.sha256"),
        fs::read(source.join("binary.sha256"))?,
    )?;
    let mut earlier = transferred;
    earlier["mask_bits"] = json!(12);
    fs::write(
        next.join("d128-s11-m27/result.json"),
        serde_json::to_vec(&earlier)?,
    )?;
    assert_eq!(prepare(&newest, &next, 10_000, 0.01, false)?, 12);
    assert_eq!(collect(&newest)?, 9215);
    assert!(newest.join("d128-s11-m27/result.json").is_file());
    // Model a completed 14-bit source and check that collection reserves only its old masks.
    fs::write(newest.join(MASK_BITS_FILE), "14\n")?;
    let imported = newest.join("d128-s11-m27/result.json");
    let mut record: Value = serde_json::from_reader(File::open(&imported)?)?;
    record["mask_bits"] = json!(14);
    fs::write(imported, serde_json::to_vec(&record)?)?;
    let tied = root.join("tied");
    fs::create_dir(&tied)?;
    fs::write(
        newest.join("binary.sha256"),
        fs::read(source.join("binary.sha256"))?,
    )?;
    assert_eq!(prepare(&tied, &newest, 10_000, 0.01, false)?, 14);
    assert_eq!(collect(&tied)?, 20735);
    assert!(tied.join("d128-s11-m27/result.json").is_file());
    fs::remove_dir_all(root)?;
    Ok(())
}
