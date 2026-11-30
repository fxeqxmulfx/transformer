//! Distinct periodic level templates and native DiffGPT first-difference windows.
use super::Grid;
use crate::{Result, random::Random};
use source_codec::{Difference, Domain, Matrix, Tokenizer, decode, encode};
use std::collections::BTreeSet;

pub const VOCAB: usize = 32;
const QUERY: u32 = VOCAB as u32;
const LEVELS: u32 = 8;

fn split(template_id: u32) -> usize {
    let mut hash = u64::from(template_id).wrapping_add(0x9e3779b97f4a7c15);
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
    match (hash ^ (hash >> 31)) >> 61 {
        0..=4 => 0,
        5 => 1,
        _ => 2,
    }
}

fn templates(period: usize) -> [Vec<u32>; 3] {
    let mut sets: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
    let available = LEVELS.pow(period as u32);
    if available <= 64 {
        for id in 0..available {
            sets[split(id)].push(id);
        }
    } else {
        let quota = [512, 128, 192];
        let mut seen = BTreeSet::new();
        let mut rng = Random::words(&[0x50484153, period as u32]);
        while sets.each_ref().map(Vec::len) != quota {
            let id = rng.below(available);
            let group = split(id);
            if sets[group].len() < quota[group] && seen.insert(id) {
                sets[group].push(id);
            }
        }
    }
    sets
}

fn raw_level(id: u32, period: usize, t: usize) -> f64 {
    // Difference token zero predicts the level at phase zero.
    let phase = (t + period - 1) % period;
    f64::from((id / LEVELS.pow(phase as u32) % LEVELS) as i32 - 4)
}

pub struct Window {
    pub prompt: Vec<u32>,
    pub target: u32,
    pub future: f64,
    zero: i64,
    last_base: f64,
    step: f64,
}

impl Window {
    pub fn forecast(&self, token: u32) -> f64 {
        self.last_base + (i64::from(token) - self.zero) as f64 * self.step
    }
}

fn windows(ids: &[u32], grid: Grid, codec: Tokenizer) -> Result<Vec<Window>> {
    let count = ids.len();
    let length = grid.length();
    let raw: Vec<_> = (0..=length)
        .flat_map(|t| ids.iter().map(move |&id| raw_level(id, grid.period, t)))
        .collect();
    let full = Matrix::new(count, raw.clone())?;
    let past = Matrix::new(count, raw[..length * count].to_vec())?;
    let domains = vec![Domain::symmetric(8.0); count];
    let operator = vec![Difference::order(1)?; count];
    let encoded = encode(&full, VOCAB as i64, &domains, &operator, codec)?;
    let history = encode(&past, VOCAB as i64, &domains, &operator, codec)?;
    if encoded.clipped_tokens != 0
        || history.clipped_tokens != 0
        || history.tokens.values() != &encoded.tokens.values()[..(length - 1) * count]
        || history.prefix != encoded.prefix
        || history.grid.scale != encoded.grid.scale
        || history.grid.zero != encoded.grid.zero
    {
        return Err("forecast windows must preserve past tokens and fit the codec grid".into());
    }
    let mut zero = history.tokens.values().to_vec();
    zero.extend_from_slice(&history.grid.zero);
    let baseline = decode(
        &history.prefix,
        &history.grid,
        &Matrix::new(count, zero)?,
        VOCAB as i64,
        &operator,
        codec,
    )?;
    let mut result = Vec::with_capacity(count);
    for column in 0..count {
        let prompt = (0..length - 1)
            .map(|row| history.tokens.values()[row * count + column] as u32)
            .chain([QUERY])
            .collect();
        let item = Window {
            prompt,
            target: encoded.tokens.values()[(length - 1) * count + column] as u32,
            future: raw[length * count + column],
            zero: history.grid.zero[column],
            last_base: baseline.values()[length * count + column],
            step: history.grid.scale[column].recip(),
        };
        if item.forecast(item.target).round_ties_even() != item.future {
            return Err("gold first-difference token fails to recover the raw future".into());
        }
        if item.prompt[length - 1 - grid.period] != item.target {
            return Err("the preceding cycle must supply the exact seasonal forecast".into());
        }
        result.push(item);
    }
    Ok(result)
}

pub fn dataset(grid: Grid, codec: Tokenizer) -> Result<[Vec<Window>; 3]> {
    let [train, validation, test] = templates(grid.period);
    Ok([
        windows(&train, grid, codec)?,
        windows(&validation, grid, codec)?,
        windows(&test, grid, codec)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_cycle_sizes_share_templates_and_decoders_recover_targets() -> Result<()> {
        let short = Grid {
            cycles: 2,
            period: 2,
        };
        let long = Grid {
            cycles: 4,
            period: 2,
        };
        let disjoint = templates(2);
        assert_eq!(disjoint.iter().flatten().collect::<BTreeSet<_>>().len(), 64);
        for codec in [Tokenizer::Lgt, Tokenizer::Mash, Tokenizer::MashHalf] {
            for (a, b) in dataset(short, codec)?
                .into_iter()
                .zip(dataset(long, codec)?)
            {
                assert_eq!(a.len(), b.len());
                for (a, b) in a.iter().zip(b) {
                    assert_eq!(a.future, b.future);
                    assert_eq!(a.prompt[..3], b.prompt[..3]);
                    assert_eq!(a.target, b.target);
                    assert_eq!(a.forecast(a.target).round_ties_even(), a.future);
                }
            }
        }
        Ok(())
    }
}
