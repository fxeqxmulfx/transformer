//! Export finite windows of the live generator for inspection or CEN1 image training.
use crate::{new_dataset, parse_side, Error};
use centi_sum_data::division97::{Batches, Numeral, Split, PROMPT};
use centi_sum_data::images::{save_gray, save_rgb};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

struct Options {
    size: usize,
    batches: usize,
    start: usize,
    side: usize,
    split_seed: u32,
    render_seed: u64,
}
impl Options {
    fn parse(args: &[&str]) -> Result<Self, Error> {
        let mut o = Self {
            size: 512,
            batches: 1,
            start: 0,
            side: 32,
            split_seed: 11,
            render_seed: 17,
        };
        for flag in args.chunks(2) {
            let &[key, val] = flag else {
                return Err("Expected a value after the last option".into());
            };
            match key {
                "--batch-size" => o.size = val.parse()?,
                "--batches" => o.batches = val.parse()?,
                "--start-batch" => o.start = val.parse()?,
                "--side" => o.side = parse_side(val)?,
                "--split-seed" => o.split_seed = val.parse()?,
                "--render-seed" => o.render_seed = val.parse()?,
                _ => return Err(format!("Unknown division97 option: {key}").into()),
            }
        }
        if o.size == 0 || o.batches == 0 || o.start.checked_add(o.batches).is_none() {
            return Err("Invalid batch range".into());
        }
        Ok(o)
    }
}
fn style(n: &Numeral) -> &'static str {
    if n.scans.is_empty() {
        "synthetic"
    } else {
        "handwritten"
    }
}
fn paths(n: &Numeral) -> String {
    n.scans
        .iter()
        .map(|p| p.to_string_lossy())
        .collect::<Vec<_>>()
        .join("|")
}

fn export(
    root: &Path,
    out: &Path,
    split: Split,
    o: &Options,
    members: &mut impl Write,
) -> Result<(), Error> {
    let name = split.name();
    let mut stream = Batches::open(root, split, o.side, o.split_seed, o.render_seed)?;
    for &[a, b, q] in stream.membership() {
        writeln!(members, "{name}\t{a}\t{b}\t{q}")?;
    }
    stream.skip(o.start, o.size)?;
    let mut cen = crate::corpus_writer(&out.join(format!("{name}.cen")), o.side)?;
    let mut manifest = BufWriter::new(File::create(out.join(format!("{name}.tsv")))?);
    writeln!(manifest,"batch\tslot\ta\tb\tq\ta_style\tb_style\tanswer_style\tprompt\tanswer_text\tdirectory\ta_scans\tb_scans\tanswer_scans\tslash_seed")?;
    let mut total = 0;
    for number in o.start..o.start + o.batches {
        let examples = stream.next_batch(o.size)?;
        total += examples.len();
        let batch_dir = out.join(name).join(format!("{number:06}"));
        fs::create_dir_all(&batch_dir)?;
        for (slot, e) in examples.into_iter().enumerate() {
            let [a, b, q] = e.equation;
            let source = e.source_rgb();
            let target = e.target_rgb();
            crate::write_record(&mut cen, PROMPT, &source, &target)?;
            let dir = batch_dir.join(format!("{slot:04}"));
            fs::create_dir(&dir)?;
            for (file, gray) in [
                ("a.png", &e.a.pixels),
                ("slash.png", &e.slash),
                ("b.png", &e.b.pixels),
            ] {
                save_gray(&dir.join(file), o.side, gray)?;
            }
            save_rgb(&dir.join("source.png"), o.side, &source)?;
            save_rgb(&dir.join("answer.png"), o.side, &target)?;
            let text = e.answer_text();
            fs::write(dir.join("answer.txt"), format!("{text}\n"))?;
            writeln!(
                manifest,
                "{number}\t{slot}\t{a}\t{b}\t{q}\t{}\t{}\t{}\t{PROMPT}\t{text}\t{}\t{}\t{}\t{}\t{}",
                style(&e.a),
                style(&e.b),
                style(&e.answer),
                dir.strip_prefix(out)?.display(),
                paths(&e.a),
                paths(&e.b),
                paths(&e.answer),
                e.slash_seed
            )?;
        }
    }
    manifest.flush()?;
    cen.flush()?;
    println!(
        "{name}: {} logical equations, {total} rendered examples",
        stream.membership().len()
    );
    Ok(())
}

pub fn run(root: &Path, out: &Path, args: &[&str]) -> Result<(), Error> {
    let options = Options::parse(args)?;
    new_dataset(out, |temp| {
        let mut members = BufWriter::new(File::create(temp.join("membership.tsv"))?);
        writeln!(members, "split\ta\tb\tq")?;
        for split in [Split::Train, Split::Test] {
            export(root, temp, split, &options, &mut members)?;
        }
        members.flush()?;
        fs::write(temp.join("settings.tsv"),format!(
            "side\tsplit_seed\trender_seed\tbatch_size\tstart_batch\tbatches_per_split\n{}\t{}\t{}\t{}\t{}\t{}\n",
            options.side,options.split_seed,options.render_seed,options.size,options.start,options.batches))?;
        Ok(())
    })
}
