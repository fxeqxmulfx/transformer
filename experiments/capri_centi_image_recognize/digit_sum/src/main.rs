mod images;

use images::{compose, plus, save_plus, save_rgb, target, Panel};
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Error = Box<dyn std::error::Error>;

// SplitMix64. Fix the generator and sort the file lists for reproducible corpora.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index(&mut self, length: usize) -> usize {
        ((self.next() as u128 * length as u128) >> 64) as usize
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.index(i + 1);
            items.swap(i, j);
        }
    }
}

fn pool(root: &Path, parts: &[u8]) -> Result<Vec<Vec<PathBuf>>, Error> {
    let mut classes = Vec::new();
    for digit in 0..10 {
        let mut files = Vec::new();
        for part in parts {
            let relative = PathBuf::from(format!("by_class/3{digit}/hsf_{part}"));
            for entry in fs::read_dir(root.join(&relative))? {
                let entry = entry?;
                if entry.path().extension().is_some_and(|x| x == "png") {
                    files.push(relative.join(entry.file_name()));
                }
            }
        }
        if files.is_empty() {
            return Err(format!("Missing scans for digit {digit}").into());
        }
        files.sort_unstable();
        classes.push(files);
    }
    Ok(classes)
}

fn write_split(
    root: &Path,
    out: &Path,
    training: bool,
    groups: usize,
    side: usize,
    moduli: &[usize],
    mut rng: Rng,
) -> Result<(), Error> {
    let name = if training { "train" } else { "test" };
    let parts: &[u8] = if training { &[0, 1, 2, 3, 6, 7] } else { &[4] };
    let classes = pool(root, parts)?;
    let mut corpus = BufWriter::new(File::create(out.join(format!("{name}.cen")))?);
    corpus.write_all(b"CEN1")?;
    corpus.write_all(&(3 * side as u32).to_le_bytes())?;
    corpus.write_all(&(side as u32).to_le_bytes())?;
    let mut manifest = BufWriter::new(File::create(out.join(format!("{name}.tsv")))?);
    writeln!(
        manifest,
        "group\tleft_scan\tplus_seed\tright_scan\tmodulus\tremainder"
    )?;
    let mut pairs: Vec<_> = (0..100).collect();
    let mut triplets = Vec::with_capacity(groups);
    for i in 0..groups {
        if i % 100 == 0 {
            rng.shuffle(&mut pairs);
        }
        let pair = pairs[i % 100];
        let left = &classes[pair / 10][rng.index(classes[pair / 10].len())];
        let right = &classes[pair % 10][rng.index(classes[pair % 10].len())];
        triplets.push((pair, left, rng.next(), right));
    }
    let mut order: Vec<_> = (0..groups)
        .flat_map(|i| moduli.iter().map(move |&m| (i, m)))
        .collect();
    rng.shuffle(&mut order);
    let mut preview_source = false;
    for (group, m) in order {
        let (pair, left, seed, right) = triplets[group];
        let src = compose(
            &Panel::load(&root.join(left))?,
            &plus(seed),
            &Panel::load(&root.join(right))?,
            side,
        );
        let residue = (pair / 10 + pair % 10) % m;
        let dst = target(residue, side);
        let text = format!("mod {m}");
        corpus.write_all(&(text.len() as u32).to_le_bytes())?;
        corpus.write_all(text.as_bytes())?;
        corpus.write_all(&src)?;
        corpus.write_all(&dst)?;
        writeln!(
            manifest,
            "{group}\t{}\t{seed}\t{}\t{m}\t{residue}",
            left.display(),
            right.display()
        )?;
        if !training && group == 0 {
            if !preview_source {
                save_rgb(&out.join("example-source.png"), side, &src)?;
                save_plus(&out.join("example-plus.png"), seed)?;
                preview_source = true;
            }
            save_rgb(&out.join(format!("example-target-mod-{m}.png")), side, &dst)?;
        }
    }
    manifest.flush()?;
    corpus.flush()?;
    println!(
        "{name}: {groups} triplets, {} image pairs",
        groups * moduli.len()
    );
    Ok(())
}

fn parse_side(value: &str) -> Result<usize, Error> {
    let side = value.parse()?;
    if !(9..=128).contains(&side) {
        return Err("Panel side must be 9..128".into());
    }
    Ok(side)
}

fn prepare(
    root: &Path,
    out: &Path,
    train: usize,
    test: usize,
    side: usize,
    seed: u64,
    list: &str,
) -> Result<(), Error> {
    let mut moduli = Vec::new();
    for field in list.split(',') {
        let m = field.parse::<usize>()?;
        if m == 0 || moduli.contains(&m) {
            return Err("Use distinct positive moduli".into());
        }
        moduli.push(m);
    }
    if train == 0 || test == 0 {
        return Err("Both splits need at least one triplet".into());
    }
    if out.exists() {
        return Err(format!("Output already exists: {}", out.display()).into());
    }
    let temp = out.with_file_name(format!(
        "{}.tmp-{}",
        out.file_name()
            .ok_or("Expected dataset directory name")?
            .to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&temp)?;
    let result = (|| -> Result<(), Error> {
        write_split(root, &temp, true, train, side, &moduli, Rng(seed))?;
        write_split(
            root,
            &temp,
            false,
            test,
            side,
            &moduli,
            Rng(seed ^ 0x52455349445545),
        )?;
        fs::rename(&temp, out)?;
        Ok(())
    })();
    if result.is_err() {
        fs::remove_dir_all(&temp)?;
    }
    result
}

fn run() -> Result<(), Error> {
    const USAGE: &str = "Usage: centi-sum-data prepare SD19 NEW_DIR TRAIN_TRIPLETS TEST_TRIPLETS PANEL_SIDE SEED MODULI\n       centi-sum-data plus NEW_PNG SEED\n       centi-sum-data compose LEFT_PNG PLUS_PNG RIGHT_PNG NEW_PNG PANEL_SIDE";
    let args: Vec<String> = env::args().skip(1).collect();
    let fields: Vec<&str> = args.iter().map(String::as_str).collect();
    match fields.as_slice() {
        ["prepare", root, out, train, test, side, seed, moduli] => prepare(
            root.as_ref(),
            out.as_ref(),
            train.parse()?,
            test.parse()?,
            parse_side(side)?,
            seed.parse()?,
            moduli,
        ),
        ["plus", out, seed] => save_plus(out.as_ref(), seed.parse()?),
        ["compose", left, operator, right, out, side] => {
            let side = parse_side(side)?;
            let rgb = compose(
                &Panel::load(left.as_ref())?,
                &Panel::load(operator.as_ref())?,
                &Panel::load(right.as_ref())?,
                side,
            );
            save_rgb(out.as_ref(), side, &rgb)
        }
        _ => Err(USAGE.into()),
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod dataset_tests {
    use super::*;
    use std::io::{Cursor, Read};

    fn read_u32(reader: &mut impl Read) -> std::io::Result<usize> {
        let mut word = [0; 4];
        reader.read_exact(&mut word)?;
        Ok(u32::from_le_bytes(word) as usize)
    }

    #[test]
    fn changing_only_the_modulus_changes_the_supervision() -> Result<(), Error> {
        let root = env::temp_dir().join(format!("centi-sum-test-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_records(&root);
        fs::remove_dir_all(root)?;
        result
    }

    fn check_records(root: &Path) -> Result<(), Error> {
        for digit in 0..10 {
            let dir = root.join(format!("by_class/3{digit}/hsf_4"));
            fs::create_dir_all(&dir)?;
            // Stand-ins for digit PNGs, each with a different known image.
            save_plus(&dir.join(format!("{digit}.png")), digit)?;
        }
        let side = 9;
        write_split(root, root, false, 1, side, &[1, 97], Rng(19))?;
        let bytes = fs::read(root.join("test.cen"))?;
        assert_eq!(&bytes[..4], b"CEN1");
        let mut records = Cursor::new(&bytes[4..]);
        assert_eq!(
            (read_u32(&mut records)?, read_u32(&mut records)?),
            (3 * side, side)
        );
        let manifest = fs::read_to_string(root.join("test.tsv"))?;
        let mut rows = Vec::new();
        for line in manifest.lines().skip(1) {
            let fields: Vec<_> = line.split('\t').collect();
            let digit = |path: &str| {
                Path::new(path)
                    .file_stem()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            let modulus: usize = fields[4].parse()?;
            let residue = (digit(fields[1]) + digit(fields[3])) % modulus;
            assert_eq!(fields[5], residue.to_string());
            let mut instruction = vec![0; read_u32(&mut records)?];
            records.read_exact(&mut instruction)?;
            assert_eq!(instruction, format!("mod {modulus}").as_bytes());
            let mut src = vec![0; 9 * side * side];
            records.read_exact(&mut src)?;
            assert_eq!(
                src,
                compose(
                    &Panel::load(&root.join(fields[1]))?,
                    &plus(fields[2].parse()?),
                    &Panel::load(&root.join(fields[3]))?,
                    side
                )
            );
            let mut dst = vec![0; src.len()];
            records.read_exact(&mut dst)?;
            assert_eq!(dst, target(residue, side));
            rows.push((src, dst));
        }
        assert_eq!(records.position() as usize, bytes.len() - 4);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, rows[1].0);
        assert_ne!(rows[0].1, rows[1].1);
        Ok(())
    }
}
