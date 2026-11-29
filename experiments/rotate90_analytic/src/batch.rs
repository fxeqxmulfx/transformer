//! What the kernels that train many updates in a row read of the batches: equations packed into
//! words, the rows that look up each word, and the constants of each AdamW update.
use crate::adamw_plan::AdamWPlan;
use crate::data::{BATCH, P, Row};
use crate::{AdamW, Result};
use kernite_cuda::{Buffer, Cuda, Ptr};

/// Equations as `a | b << 8 | target << 16`, padded to whole chunks of 32.
pub(crate) fn pack(rows: &[Row]) -> Vec<u32> {
    let mut packed: Vec<_> = rows.iter().map(|&[a, b, q]| a | b << 8 | q << 16).collect();
    packed.resize(rows.len().next_multiple_of(32), 0);
    packed
}

/// The equations of a batch that look up each word. `entries[offsets[w]..offsets[w + 1]]` are
/// twice the row, plus one where the word is the denominator, in row order.
fn lookups(rows: &[Row]) -> (Vec<u32>, Vec<u32>) {
    let mut words = vec![Vec::new(); P];
    for (row, &[a, b, _]) in (0u32..).zip(rows) {
        words[a as usize].push(2 * row);
        words[b as usize].push(2 * row + 1);
    }
    let mut offsets = vec![0];
    for entries in &words {
        offsets.push(offsets[offsets.len() - 1] + entries.len() as u32);
    }
    (offsets, words.concat())
}

/// The constants of one AdamW update, rounded as `Engine::update` rounds them.
pub(crate) struct Scalars {
    pub rate: f32,
    pub decay: f32,
    pub bc1: f32,
    pub bc2root: f32,
}

impl Scalars {
    pub fn new(step: u32, optimizer: AdamW) -> Self {
        Self::with_plan(step, step, optimizer, AdamWPlan::Fast)
    }

    pub fn with_plan(step: u32, budget: u32, optimizer: AdamW, plan: AdamWPlan) -> Self {
        assert!(optimizer.embedding_decay == optimizer.weight_decay);
        Self {
            rate: plan.rate(optimizer.learning_rate, step, budget) as f32,
            decay: optimizer.weight_decay,
            bc1: (1.0 - AdamWPlan::BETA1.powi(step as i32)) as f32,
            bc2root: (1.0 - plan.beta2().powi(step as i32)).sqrt() as f32,
        }
    }
}

/// The batches of consecutive updates, for the training kernels.
pub(crate) struct Batches {
    counts: Vec<u32>,
    tokens: Buffer<u32>,
    offsets: Buffer<u32>,
    entries: Buffer<u32>,
}

/// One of them.
#[derive(Clone, Copy)]
pub(crate) struct Batch {
    pub count: u32,
    pub tokens: Ptr<u32>,
    pub offsets: Ptr<u32>,
    pub entries: Ptr<u32>,
}

impl Batches {
    pub fn new(cuda: &Cuda, batches: &[Vec<Row>]) -> Result<Self> {
        let mut counts = Vec::new();
        let (mut tokens, mut offsets, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for (index, rows) in batches.iter().enumerate() {
            // The update takes the rows four at a time.
            assert!(rows.len() <= BATCH && rows.len().is_multiple_of(4));
            counts.push(rows.len() as u32);
            tokens.extend(pack(rows));
            tokens.resize((index + 1) * BATCH, 0);
            let (bounds, list) = lookups(rows);
            offsets.extend(bounds);
            entries.extend(list);
            entries.resize((index + 1) * 2 * BATCH, 0);
        }
        Ok(Self {
            counts,
            tokens: cuda.upload(&tokens)?,
            offsets: cuda.upload(&offsets)?,
            entries: cuda.upload(&entries)?,
        })
    }

    pub fn at(&self, index: usize) -> Batch {
        Batch {
            count: self.counts[index],
            tokens: self.tokens.at(index * BATCH).unwrap(),
            offsets: self.offsets.at(index * (P + 1)).unwrap(),
            entries: self.entries.at(index * 2 * BATCH).unwrap(),
        }
    }
}
