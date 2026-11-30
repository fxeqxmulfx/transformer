//! Inputs and memory for the stress tests of the kernels. The inputs are every kind of FP32 number:
//! both zeros, denormals, the numbers on either side of where a square overflows, infinities and
//! NaN, and random bit patterns, whose exponents are spread over the whole range. The memory that a
//! kernel writes lies between guards, which it must leave as they are.
use crate::Result;
use kernite_cuda::{Buffer, Cuda, Ptr};

/// Elements of a guard on each side.
const GUARD: usize = 256;
/// What a guard holds: a NaN that no kernel writes.
const PATTERN: u32 = 0x7fc5_a5a5;

pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// Numbers that tend to break arithmetic, and their negatives.
pub(crate) fn specials() -> Vec<f32> {
    let magnitudes = [
        0.0,
        f32::from_bits(1),           // the smallest denormal
        f32::from_bits(0x007f_ffff), // the largest denormal
        f32::MIN_POSITIVE,
        1e-30,
        1e-10,
        f32::EPSILON,
        0.1,
        0.5,
        1.0,
        1.0 + f32::EPSILON,
        2.0,
        3.0,
        1e4,
        1.8446744e19, // sqrt(f32::MAX) rounded: its square is just above or below the largest
        1.8446743e19,
        1.85e19,
        1e20,
        1e30,
        1.7e38,
        f32::MAX,
        f32::INFINITY,
    ];
    magnitudes
        .into_iter()
        .flat_map(|v| [v, -v])
        .chain([f32::NAN])
        .collect()
}

/// `count` finite floats whose bit patterns are random, so that every exponent is as likely.
pub(crate) fn finite(seed: u64, count: usize) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| {
            loop {
                let value = f32::from_bits(rng.next() as u32);
                if value.is_finite() {
                    break value;
                }
            }
        })
        .collect()
}

/// `finite`, with the special numbers at random places: one in eight.
pub(crate) fn hostile(seed: u64, count: usize) -> Vec<f32> {
    let mut rng = Rng(seed ^ 0xabcd);
    let special = specials();
    let mut values = finite(seed, count);
    for value in &mut values {
        if rng.next() % 8 == 0 {
            *value = special[(rng.next() % special.len() as u64) as usize];
        }
    }
    values
}

/// A value equals what is wanted: the same bits, both NaN, or both zero.
pub(crate) fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits()
        || (got.is_nan() && want.is_nan())
        || (got == 0.0 && want == 0.0)
}

/// Memory of `count` elements between two guards of a known pattern.
pub(crate) struct Guarded {
    buffer: Buffer<u32>,
    count: usize,
}

impl Guarded {
    pub fn new(cuda: &Cuda, count: usize) -> Result<Self> {
        Ok(Self {
            buffer: cuda.upload(&vec![PATTERN; count + 2 * GUARD])?,
            count,
        })
    }

    pub fn of(cuda: &Cuda, values: &[f32]) -> Result<Self> {
        let mut result = Self::new(cuda, values.len())?;
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        result
            .buffer
            .part_mut(GUARD..GUARD + values.len())
            .unwrap()
            .write(&bits)?;
        Ok(result)
    }

    pub fn ptr<T>(&self) -> Ptr<T> {
        Ptr::new(self.buffer.ptr().addr() + (GUARD * 4) as u64)
    }

    /// The bits of the elements, after a check that the guards are what they were.
    pub fn bits(&self, name: &str) -> Result<Vec<u32>> {
        let all = self.buffer.read()?;
        let (before, rest) = all.split_at(GUARD);
        let (body, after) = rest.split_at(self.count);
        for (side, guard) in [("before", before), ("after", after)] {
            if let Some(at) = guard.iter().position(|&v| v != PATTERN) {
                panic!("{name} wrote {side} its memory, at element {at} of that guard");
            }
        }
        Ok(body.to_vec())
    }

    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.bits(name)?.into_iter().map(f32::from_bits).collect())
    }
}

/// The elements are as `want` says. Elements are compared on all the CPUs.
pub(crate) fn assert_all(name: &str, got: &[f32], want: &(dyn Fn(usize) -> f32 + Sync)) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let size = got.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk, got) in got.chunks(size).enumerate() {
            scope.spawn(move || {
                for (i, &got) in got.iter().enumerate() {
                    let at = chunk * size + i;
                    let want = want(at);
                    assert!(
                        same(got, want),
                        "{name} at {at}: got {got:e} ({:08x}), want {want:e} ({:08x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                }
            });
        }
    });
}

/// Rows of every magnitude, with a single outlier, zeros, and rows with a number that is not finite.
pub(crate) fn rows_of(width: usize, rows: usize) -> Vec<f32> {
    let mut rng = Rng(width as u64);
    let mut out = Vec::with_capacity(width * rows);
    for row in 0..rows {
        let scale = 10f32.powi((row % 84) as i32 - 45);
        let mut values: Vec<f32> = (0..width)
            .map(|_| ((rng.next() >> 40) as f32 / 8_388_608.0 - 1.0) * scale)
            .collect();
        match row % 9 {
            // One number far above the rest.
            0 => values[row % width] = 3e37,
            1 => values[row % width] = 1.9e19,
            2 => values.iter_mut().for_each(|v| *v = 0.0),
            3 => values[row % width] = f32::INFINITY,
            4 => values[row % width] = f32::NAN,
            5 => values.iter_mut().for_each(|v| *v = 1.8446744e19),
            6 => values.iter_mut().for_each(|v| *v = f32::from_bits(1)),
            _ => {}
        }
        out.extend(values);
    }
    out
}
