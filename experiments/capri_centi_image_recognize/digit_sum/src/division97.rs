//! On-demand image batches for the token division table modulo 97.
use crate::{
    division97_reference as reference,
    images::{operator, triptych, Panel},
    pool, Error, Rng,
};
use std::path::{Path, PathBuf};

pub use reference::Row as Equation;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}
impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Test => "test",
        }
    }
    fn partitions(self) -> &'static [u8] {
        match self {
            Self::Train => &[0, 1, 2, 3, 6, 7],
            Self::Test => &[4],
        }
    }
}

/// Fetch the reference permutation once per epoch, then cut it at the caller's batch boundaries.
struct Equations {
    rows: Vec<reference::Row>,
    sampler: reference::Sampler,
    order: Vec<usize>,
    position: usize,
}
impl Equations {
    fn new(split: Split, seed: u32) -> Self {
        let (train, test) = reference::split(seed);
        let rows = if split == Split::Train { train } else { test };
        Self {
            sampler: reference::Sampler::new(seed, rows.len()),
            rows,
            order: Vec::new(),
            position: 0,
        }
    }

    fn window(&mut self, requested: usize) -> Result<std::ops::Range<usize>, Error> {
        if requested == 0 {
            return Err("Batch size must be positive".into());
        }
        if self.position == self.order.len() {
            self.order.clear();
            while self.order.len() < self.rows.len() {
                self.order.extend_from_slice(self.sampler.next());
            }
            self.position = 0;
        }
        let start = self.position;
        Ok(start..start.saturating_add(requested).min(self.order.len()))
    }
}

pub struct Numeral {
    pub pixels: Vec<u8>,
    /// Empty for a synthetic numeral; otherwise one original SD19 file per digit, in reading order.
    pub scans: Vec<PathBuf>,
}
impl Numeral {
    fn draw(
        value: u32,
        hand: bool,
        root: &Path,
        classes: &[Vec<PathBuf>],
        side: usize,
        rng: &mut Rng,
    ) -> Result<Self, Error> {
        let mut scans = Vec::new();
        let panel = if hand {
            let mut glyphs = Vec::new();
            for c in value.to_string().bytes() {
                let candidates = &classes[(c - b'0') as usize];
                let path = &candidates[rng.index(candidates.len())];
                glyphs.push(Panel::load(&root.join(path))?);
                scans.push(path.clone());
            }
            if glyphs.len() == 2 {
                glyphs[0].beside(&glyphs[1])?
            } else {
                glyphs.remove(0)
            }
        } else {
            Panel::printed(value as usize, rng)
        };
        Ok(Self {
            pixels: panel.fit(side),
            scans,
        })
    }
}
pub struct Example {
    side: usize,
    pub equation: Equation,
    pub a: Numeral,
    pub b: Numeral,
    pub answer: Numeral,
    pub slash: Vec<u8>,
    pub slash_seed: u64,
}
impl Example {
    pub fn source_rgb(&self) -> Vec<u8> {
        triptych([&self.a.pixels, &self.slash, &self.b.pixels], self.side)
    }
    pub fn target_rgb(&self) -> Vec<u8> {
        let white = vec![255; self.side * self.side];
        triptych([&white, &self.answer.pixels, &white], self.side)
    }
    pub fn answer_text(&self) -> String {
        format!("result {}", self.equation[2])
    }
}

fn styles(count: usize, offset: usize, role: usize, rng: &mut Rng) -> Vec<bool> {
    let hands = (count + usize::from((offset + role).is_multiple_of(2))) / 2;
    let mut mask: Vec<_> = (0..count).map(|i| i < hands).collect();
    rng.shuffle(&mut mask);
    mask
}

pub const PROMPT: &str = "divide mod 97";

pub struct Batches {
    equations: Equations,
    files: Vec<Vec<PathBuf>>,
    root: PathBuf,
    side: usize,
    render_seed: u64,
    number: u64,
}

mod native;
#[cfg(test)]
mod tests;
impl Batches {
    pub fn open(
        root: &Path,
        split: Split,
        side: usize,
        split_seed: u32,
        render_seed: u64,
    ) -> Result<Self, Error> {
        if !(9..=128).contains(&side) {
            return Err("Panel side must be 9..128".into());
        }
        Ok(Self {
            equations: Equations::new(split, split_seed),
            files: pool(root, split.partitions())?,
            root: root.into(),
            side,
            render_seed: render_seed
                ^ if split == Split::Test {
                    0x7465737400000000
                } else {
                    0
                },
            number: 0,
        })
    }
    pub fn membership(&self) -> &[Equation] {
        &self.equations.rows
    }

    /// Skip the same logical batches without decoding scans or constructing any images.
    pub fn skip(&mut self, count: usize, size: usize) -> Result<(), Error> {
        for _ in 0..count {
            self.equations.position = self.equations.window(size)?.end;
            self.number += 1;
        }
        Ok(())
    }

    /// Repeated calls visit each equation once per epoch, even when the requested size changes.
    pub fn next_batch(&mut self, size: usize) -> Result<Vec<Example>, Error> {
        let window = self.equations.window(size)?;
        let indices = &self.equations.order[window.clone()];
        let offset = window.start;
        let batch_seed = Rng(self.number).next_u64() ^ self.render_seed;
        let mut rng = Rng(batch_seed);
        let masks: [Vec<bool>; 3] =
            std::array::from_fn(|role| styles(indices.len(), offset, role, &mut rng));
        let mut batch = Vec::with_capacity(indices.len());
        for (i, &index) in indices.iter().enumerate() {
            let equation = self.equations.rows[index];
            let mut numeral = |role: usize| {
                Numeral::draw(
                    equation[role],
                    masks[role][i],
                    &self.root,
                    &self.files,
                    self.side,
                    &mut rng,
                )
            };
            let a = numeral(0)?;
            let b = numeral(1)?;
            let answer = numeral(2)?;
            let slash_seed = rng.next_u64();
            batch.push(Example {
                side: self.side,
                equation,
                a,
                b,
                answer,
                slash: operator(3, slash_seed).fit(self.side),
                slash_seed,
            });
        }
        self.number += 1;
        self.equations.position = window.end;
        Ok(batch)
    }
}
