//! NIST Special Database 19's digits as `sd19.hpp` of `capri_centi_image_recognize` reads them: whole writers held out
//! of HSF 0, 1, 2, 3, 6 and 7 for validation, HSF 4 for the test, and the same orders.

use crate::random::{MersenneTwister, shuffle};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The side of a digit.
pub const DIGIT_SIDE: usize = 128;

#[derive(Clone)]
pub struct Example {
    pub file: PathBuf,
    pub label: u32,
    /// The example's row in [`Pixels`], once decoded.
    pub slot: usize,
}

/// `shuffle_digits`: the examples sorted by file and shuffled by `std::mt19937(seed)`.
pub fn shuffle_examples(examples: &mut [Example], seed: u32) {
    examples.sort_by(|first, second| first.file.cmp(&second.file));
    shuffle(examples, &mut MersenneTwister::new(seed));
}

pub struct Holdout {
    pub train: Vec<Example>,
    pub validation: Vec<Example>,
}

fn error(message: String) -> std::io::Error {
    std::io::Error::other(message)
}

/// `digit_holdout`: the writers of the six training partitions in an order that `std::mt19937(17)` draws, and the
/// whole writers that reach the nearest whole 20% of their images, by a subset sum, held out.
pub fn holdout(root: &Path, training_seed: u32) -> std::io::Result<Holdout> {
    let mut writers: BTreeMap<String, Vec<Example>> = BTreeMap::new();
    let mut total = 0usize;
    for label in 0..10u32 {
        let class = format!("3{label}");
        for partition in "012367".chars() {
            let partition = format!("hsf_{partition}");
            let index = root.join("writer-index").join(&class).join(format!("{partition}.mit"));
            let text = std::fs::read_to_string(&index).map_err(|cause| {
                error(format!("missing writer index {} ({cause}): run fetch-sd19.sh", index.display()))
            })?;
            let mut words = text.split_whitespace();
            let declared: usize = words
                .next()
                .and_then(|word| word.parse().ok())
                .ok_or_else(|| error(format!("no count in {}", index.display())))?;
            let mut count = 0;
            while let (Some(file), Some(origin)) = (words.next(), words.next()) {
                let writer_end =
                    origin.find('_').filter(|&end| origin.starts_with('f') && Some(end) < origin.find('/'));
                let writer_end = writer_end.ok_or_else(|| error(format!("invalid writer path {origin}")))?;
                let file = root.join("by_class").join(&class).join(&partition).join(file);
                writers.entry(origin[..writer_end].to_string()).or_default().push(Example { file, label, slot: 0 });
                count += 1;
            }
            if count != declared {
                return Err(error(format!("incomplete writer index {}", index.display())));
            }
            total += count;
        }
    }
    let mut generator = MersenneTwister::new(17);
    let mut order: Vec<(u32, String)> = writers.keys().map(|writer| (generator.next(), writer.clone())).collect();
    order.sort();
    // The whole writers that reach the nearest whole-image 20%: a 0/1 subset sum over the order.
    let target = (total + 2) / 5;
    let mut parent = vec![usize::MAX; target + 1];
    parent[0] = 0;
    for (index, (_, writer)) in order.iter().enumerate() {
        if parent[target] != usize::MAX {
            break;
        }
        let count = writers[writer].len();
        for reached in (count..=target).rev() {
            if parent[reached] == usize::MAX && parent[reached - count] != usize::MAX {
                parent[reached] = index;
            }
        }
    }
    if target == 0 || parent[target] == usize::MAX {
        return Err(error("no whole-writer subset matches the validation size".to_string()));
    }
    let mut held_out = vec![false; order.len()];
    let mut left = target;
    while left > 0 {
        let index = parent[left];
        held_out[index] = true;
        left -= writers[&order[index].1].len();
    }
    let mut split = Holdout { train: Vec::new(), validation: Vec::new() };
    for (index, (_, writer)) in order.iter().enumerate() {
        let rows = if held_out[index] { &mut split.validation } else { &mut split.train };
        rows.extend(writers[writer].iter().cloned());
    }
    shuffle_examples(&mut split.train, training_seed);
    shuffle_examples(&mut split.validation, 0);
    Ok(split)
}

/// `digit_split` of the test: the PNGs of HSF 4, in the order of seed 0.
pub fn test_split(root: &Path) -> std::io::Result<Vec<Example>> {
    let mut rows = Vec::new();
    for label in 0..10u32 {
        let directory = root.join("by_class").join(format!("3{label}")).join("hsf_4");
        let before = rows.len();
        for entry in std::fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|extension| extension == "png") && entry.file_type()?.is_file() {
                rows.push(Example { file: path, label, slot: 0 });
            }
        }
        if rows.len() == before {
            return Err(error(format!("missing digit images in {}", directory.display())));
        }
    }
    shuffle_examples(&mut rows, 0);
    Ok(rows)
}

/// The decoded digits, `DIGIT_SIDE²` bytes each.
pub struct Pixels {
    pub data: Vec<u8>,
}

impl Pixels {
    pub fn image(&self, slot: usize) -> &[u8] {
        &self.data[slot * DIGIT_SIDE * DIGIT_SIDE..(slot + 1) * DIGIT_SIDE * DIGIT_SIDE]
    }
}

/// The gray bytes of a 128 by 128 digit. SD19 stores RGB of three equal channels, so gray is any one of them; a PNG
/// whose channels differ is refused rather than mixed by some weights.
pub fn read_digit(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|cause| error(format!("{}: {cause}", path.display())))?;
    let size = reader.output_buffer_size().ok_or_else(|| error(format!("{}: no size", path.display())))?;
    let mut buffer = vec![0u8; size];
    let info = reader.next_frame(&mut buffer).map_err(|cause| error(format!("{}: {cause}", path.display())))?;
    if (info.width as usize, info.height as usize) != (DIGIT_SIDE, DIGIT_SIDE) {
        return Err(error(format!("expected a native 128x128 digit: {}", path.display())));
    }
    let channels = info.color_type.samples();
    let mut gray = Vec::with_capacity(DIGIT_SIDE * DIGIT_SIDE);
    for pixel in buffer[..info.buffer_size()].chunks_exact(channels) {
        let colour = &pixel[..channels.min(3)];
        if colour.iter().any(|&channel| channel != colour[0]) {
            return Err(error(format!("{}: a pixel of unequal channels", path.display())));
        }
        gray.push(colour[0]);
    }
    Ok(gray)
}

/// Decodes every listed PNG once, on every CPU, and numbers each example by its row.
pub fn decode(sets: &mut [&mut Vec<Example>]) -> std::io::Result<Pixels> {
    let total: usize = sets.iter().map(|set| set.len()).sum();
    let mut slot = 0;
    for set in sets.iter_mut() {
        for example in set.iter_mut() {
            example.slot = slot;
            slot += 1;
        }
    }
    let files: Vec<&Path> = sets.iter().flat_map(|set| set.iter().map(|example| example.file.as_path())).collect();
    let mut data = vec![0u8; total * DIGIT_SIDE * DIGIT_SIDE];
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let per = total.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let workers: Vec<_> = data
            .chunks_mut(per * DIGIT_SIDE * DIGIT_SIDE)
            .zip(files.chunks(per))
            .map(|(pixels, files)| {
                scope.spawn(move || -> std::io::Result<()> {
                    for (image, file) in pixels.chunks_exact_mut(DIGIT_SIDE * DIGIT_SIDE).zip(files) {
                        image.copy_from_slice(&read_digit(file)?);
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a decoding thread panicked"))
    })?;
    Ok(Pixels { data })
}
