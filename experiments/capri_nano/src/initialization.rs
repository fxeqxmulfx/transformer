//! Integer bounds for all width-32 groups of Nano v2 before the first update.
//! Each group consumes 16 pairs of words. Only the radial words affect its norm.

use crate::data::{FIRST_MULTIPLIER, RANDOM_INCREMENT, SECOND_MULTIPLIER, initial_stream};
use crate::{Outcome, list};
use kernite_cuda::{Cuda, Grid};

const GROUPS: u32 = 97 + 4 * 32;
const SCALE: u32 = 1 << 31;
const SEEDS_PER_LAUNCH: u64 = 1 << 26;

/// Upper bound on SCALE × product(1 − numerator / 2²⁴).
/// At each step ceil(value × (1 − fraction)) = value − floor(value × fraction).
fn product_bound(seed: u32, group: u32) -> u32 {
    let mut stream = initial_stream(seed);
    stream.0 = stream.0.wrapping_add(RANDOM_INCREMENT.wrapping_mul(32 * u64::from(group)));
    let mut product = SCALE;
    for _ in 0..16 {
        let numerator = stream.next() >> 40;
        product -= ((u64::from(product) * numerator) >> 24) as u32;
        stream.next();
    }
    product
}

#[kernite_macros::kernels]
mod device {
    /// Each thread visits one seed and discards prefixes below the cutoff.
    /// Atomic maximum breaks equal bounds in favor of the smallest seed.
    pub extern "ptx-kernel" fn largest_product(
        output: *mut u64,
        first: u32,
        count: u32,
        cutoff: u32,
        scale: u32,
        key: u64,
        offset: u64,
        stride: u64,
        first_multiplier: u64,
        second_multiplier: u64,
    ) {
        let (block, threads, lane, index, seed, product, numerator, reduction): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (state, shifted, mixed, wide, candidate, previous): (u64, u64, u64, u64, u64, u64);
        let skip: pred;
        mov.u32(block, ctaid.x);
        mov.u32(threads, ntid.x);
        mov.u32(lane, tid.x);
        mad.lo.u32(index, block, threads, lane);
        setp.ge.u32(skip, index, count);
        if skip {
            ret();
        }
        add.u32(seed, first, index);
        cvt.u64.u32(state, seed);
        xor.b64(state, state, key);
        add.u64(state, state, offset);
        mov.u32(product, scale);
        for pair in 0..16 {
            shr.u64(shifted, state, 30);
            xor.b64(mixed, state, shifted);
            mul.lo.u64(mixed, mixed, first_multiplier);
            shr.u64(shifted, mixed, 27);
            xor.b64(mixed, mixed, shifted);
            mul.lo.u64(mixed, mixed, second_multiplier);
            shr.u64(shifted, mixed, 31);
            xor.b64(mixed, mixed, shifted);
            shr.u64(shifted, mixed, 40);
            cvt.u32.u64(numerator, shifted);
            mul.wide.u32(wide, product, numerator);
            shr.u64(shifted, wide, 24);
            cvt.u32.u64(reduction, shifted);
            // The numerator has only 24 bits, so reduction ≤ product.
            // Make that bound explicit for Kernite's integer checks.
            setp.gt.u32(skip, reduction, product);
            if skip {
                ret();
            }
            sub.u32(product, product, reduction);
            setp.lt.u32(skip, product, cutoff);
            if skip {
                ret();
            }
            add.u64(state, state, stride);
        }
        cvt.u64.u32(candidate, product);
        shl.b64(candidate, candidate, 32);
        not.b32(seed, seed);
        cvt.u64.u32(wide, seed);
        or.b64(candidate, candidate, wide);
        atom.global.max.u64(previous, [output], candidate);
    }
}

struct Scanner {
    driver: Cuda,
    kernels: device::Kernels,
}

impl Scanner {
    fn new() -> Result<Self, kernite_cuda::Error> {
        let driver = Cuda::new()?;
        let kernels = device::Kernels::load(&driver)?;
        Ok(Self { driver, kernels })
    }

    fn maximum(
        &self,
        first: u32,
        last: u32,
        group: u32,
        cutoff: u32,
    ) -> Result<Option<(u32, u32)>, kernite_cuda::Error> {
        let mut packed = [0_u64];
        let mut output = self.driver.upload(&packed)?;
        let mut start = u64::from(first);
        let stop = u64::from(last) + 1;
        while start < stop {
            let count = (stop - start).min(SEEDS_PER_LAUNCH) as u32;
            self.kernels.largest_product(
                Grid::new(count.div_ceil(256), 256),
                &mut output,
                start as u32,
                count,
                cutoff,
                SCALE,
                initial_stream(0).0,
                RANDOM_INCREMENT.wrapping_mul(32 * u64::from(group) + 1),
                RANDOM_INCREMENT.wrapping_mul(2),
                FIRST_MULTIPLIER,
                SECOND_MULTIPLIER,
            )?;
            start += u64::from(count);
        }
        output.read_into(&mut packed)?;
        Ok((packed[0] != 0).then_some(((packed[0] >> 32) as u32, !(packed[0] as u32))))
    }

    /// Check both ends of the seed interval, both group types, an incomplete
    /// thread block, pruning, and the join between consecutive launches.
    fn validate(&self) -> Outcome {
        for (first, last, group) in [(0, 65_536, 0), (u32::MAX - 16_384, u32::MAX, 224), (128, 421, 97)] {
            let (maximum, inverted) = (first..=last).map(|seed| (product_bound(seed, group), !seed)).max().unwrap();
            for cutoff in [0, maximum, maximum + 1] {
                let expected = (maximum >= cutoff).then_some((maximum, !inverted));
                if self.maximum(first, last, group, cutoff)? != expected {
                    return Err(format!("group {group} failed the seed range check at cutoff {cutoff}").into());
                }
            }
        }
        let boundary = u32::MAX;
        let first = boundary - SEEDS_PER_LAUNCH as u32;
        let combined = self.maximum(first, boundary, 0, SCALE / 16)?;
        let left = self.maximum(first, boundary - 1, 0, SCALE / 16)?;
        let right = self.maximum(boundary, boundary, 0, SCALE / 16)?;
        let expected = left.into_iter().chain(right).max_by_key(|&(product, seed)| (product, !seed));
        if combined != expected {
            return Err("inconsistent results across the launch boundary".into());
        }
        Ok(())
    }
}

pub fn report(arguments: &[String]) -> Outcome {
    let first = list::<u32>(arguments, "from", "0")[0];
    let last = list::<u32>(arguments, "to", "4294967295")[0];
    let start = list::<u32>(arguments, "start", "0")[0];
    let stop = list::<u32>(arguments, "stop", "224")[0];
    if first > last || start > stop || stop >= GROUPS {
        return Err("expected a nonempty seed range and groups between 0 and 224".into());
    }
    let scanner = Scanner::new()?;
    scanner.validate()?;
    println!("group,seeds,maximum_product_upper_bound,denominator,seed,norm_lower_bound");
    for group in start..=stop {
        // A large cutoff saves work. If it pruned the entire range, repeat
        // without pruning to get a witness even for a very small test range.
        let (maximum, seed) = match scanner.maximum(first, last, group, SCALE / 16)? {
            Some(result) => result,
            None => scanner.maximum(first, last, group, 0)?.ok_or("empty group scan")?,
        };
        if !(first..=last).contains(&seed) || product_bound(seed, group) != maximum {
            return Err(format!("group {group} has inconsistent CPU and GPU results").into());
        }
        let lower = (-(f64::from(maximum) / f64::from(SCALE)).ln() / 16.0).sqrt();
        println!("{group},{},{maximum},{SCALE},{seed},{lower}", u64::from(last) + 1 - u64::from(first));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::initial_with_variance;

    #[test]
    fn upward_rounding_covers_every_contiguous_parameter_group() {
        for seed in [0, 1, 421, 1_084_097_949, u32::MAX] {
            let weights = initial_with_variance(seed, GROUPS as usize * 32, 1.0 / 32.0);
            for (group, values) in weights.as_chunks::<32>().0.iter().enumerate() {
                let square = values.iter().map(|weight| weight * weight).sum::<f64>();
                let product = (-16.0 * square).exp();
                let bound = f64::from(product_bound(seed, group as u32)) / f64::from(SCALE);
                // Each of the 16 updates adds less than 1/SCALE of slack.
                assert!(product <= bound + 1e-14 && bound - product <= 16.0 / f64::from(SCALE) + 1e-14);
            }
        }
    }
}
