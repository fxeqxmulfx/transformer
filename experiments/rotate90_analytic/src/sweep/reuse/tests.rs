use super::*;

const PROTOCOL: &str = "rotate90-test\ndepth=2\nseed=11\nmasks=[0, 4, 131]\n";

#[test]
fn takes_the_cases_it_lacks_from_the_same_settings_only() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("rotate90-reuse-test-{}", std::process::id()));
    let (source, target) = (dir.join("source"), dir.join("target"));
    for mask in [0, 4, 8] {
        let case = source.join(format!("case-{mask:03}"));
        fs::create_dir_all(&case)?;
        fs::write(case.join("mask.txt"), format!("{mask}\n"))?;
    }
    fs::create_dir_all(target.join("case-004"))?;
    // What an interrupted copy leaves.
    fs::create_dir(target.join("reused"))?;
    fs::write(target.join("reused/best.f32"), "old")?;

    fs::write(source.join("protocol.txt"), PROTOCOL.replace("seed=11", "seed=17"))?;
    assert!(take(&source, &target, PROTOCOL, &[0, 4, 131]).is_err());
    assert!(!target.join("case-000").exists());

    fs::write(source.join("protocol.txt"), PROTOCOL.replace("[0, 4, 131]", "[0, 4, 8]"))?;
    assert_eq!(take(&source, &target, PROTOCOL, &[0, 4, 131])?, 1);
    let case = target.join("case-000");
    assert_eq!(fs::read_to_string(case.join("mask.txt"))?, "0\n");
    let record = fs::read_to_string(case.join("source.txt"))?;
    assert_eq!(Path::new(record.trim_end()), fs::canonicalize(&source)?);
    assert!(!case.join("best.f32").exists());
    assert!(!target.join("case-004/mask.txt").exists());
    assert!(!target.join("case-008").exists() && !target.join("case-131").exists());
    assert_eq!(take(&source, &target, PROTOCOL, &[0, 4, 131])?, 0);
    fs::remove_dir_all(dir)?;
    Ok(())
}
