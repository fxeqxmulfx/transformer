//! The random numbers of `centi-v5` (C++), drawn as GCC's libstdc++ draws them, so that this program holds out the
//! same writers, reads the training digits in the same order and starts from the same weights: `std::mt19937`,
//! `std::shuffle` with its `uniform_int_distribution<unsigned long>`, and `std::normal_distribution<float>`.

/// `std::mt19937`: the 32-bit Mersenne Twister of Matsumoto and Nishimura.
pub struct MersenneTwister {
    state: [u32; 624],
    index: usize,
}

impl MersenneTwister {
    /// The generator `std::mt19937 generator(seed)` starts as.
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for index in 1..624 {
            let previous = state[index - 1];
            state[index] = 1_812_433_253u32.wrapping_mul(previous ^ (previous >> 30)).wrapping_add(index as u32);
        }
        Self { state, index: 624 }
    }

    /// The next number, `generator()`.
    pub fn next(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    fn twist(&mut self) {
        for index in 0..624 {
            let joined = (self.state[index] & 0x8000_0000) | (self.state[(index + 1) % 624] & 0x7fff_ffff);
            let mut shifted = joined >> 1;
            if joined & 1 != 0 {
                shifted ^= 0x9908_b0df;
            }
            self.state[index] = self.state[(index + 397) % 624] ^ shifted;
        }
        self.index = 0;
    }

    /// A number in `[0, count)`, as `uniform_int_distribution<unsigned long>{0, count - 1}(generator)` gives it for a
    /// `count` of 2^32 at most: Lemire's product of a 32-bit number and the count, whose low half is drawn again while
    /// it falls below `2^32 mod count`.
    pub fn below(&mut self, count: u64) -> u64 {
        assert!(0 < count && count <= 1 << 32, "a count of {count} is not one that a 32-bit draw serves");
        if count == 1 << 32 {
            return u64::from(self.next());
        }
        let range = count as u32;
        let mut product = u64::from(self.next()) * u64::from(range);
        let mut low = product as u32;
        if low < range {
            let threshold = range.wrapping_neg() % range;
            while low < threshold {
                product = u64::from(self.next()) * u64::from(range);
                low = product as u32;
            }
        }
        product >> 32
    }

    /// `std::generate_canonical<float, 24>(generator)`: one number over 2^32, rounded to a float, and the float below 1
    /// where that rounds to 1.
    pub fn canonical(&mut self) -> f32 {
        let value = self.next() as f32 / 4_294_967_296.0f32;
        if value >= 1.0 { 1.0f32.next_down() } else { value }
    }
}

/// `std::shuffle(items.begin(), items.end(), generator)`: Fisher and Yates from the front, as libstdc++ walks it. Where
/// the count squared fits in a draw, one draw places two items.
pub fn shuffle<Item>(items: &mut [Item], generator: &mut MersenneTwister) {
    let count = items.len() as u64;
    if count == 0 {
        return;
    }
    let draws = u64::from(u32::MAX);
    if draws / count >= count {
        let mut index = 1u64;
        if count % 2 == 0 {
            let other = generator.below(2);
            items.swap(index as usize, other as usize);
            index += 1;
        }
        while index != count {
            let range = index + 1;
            let both = generator.below(range * (range + 1));
            items.swap(index as usize, (both / (range + 1)) as usize);
            items.swap(index as usize + 1, (both % (range + 1)) as usize);
            index += 2;
        }
        return;
    }
    for index in 1..count {
        let other = generator.below(index + 1);
        items.swap(index as usize, other as usize);
    }
}

/// `std::normal_distribution<float>(0, deviation)`: Marsaglia's polar method, which draws two numbers at a time and
/// keeps the second for the next call.
pub struct Normal {
    deviation: f32,
    saved: Option<f32>,
}

impl Normal {
    pub fn new(deviation: f32) -> Self {
        Self { deviation, saved: None }
    }

    pub fn draw(&mut self, generator: &mut MersenneTwister) -> f32 {
        let value = match self.saved.take() {
            Some(value) => value,
            None => loop {
                // `2.0f * u - 1.0`: the float `2 u` less the double 1, stored as a float; `r²` in floats.
                let first = (f64::from(2.0f32 * generator.canonical()) - 1.0) as f32;
                let second = (f64::from(2.0f32 * generator.canonical()) - 1.0) as f32;
                let radius = first * first + second * second;
                if f64::from(radius) > 1.0 || radius == 0.0 {
                    continue;
                }
                let factor = (-2.0f32 * radius.ln() / radius).sqrt();
                self.saved = Some(first * factor);
                break second * factor;
            },
        };
        value * self.deviation + 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 10,000th number of `std::mt19937` of the default seed is 4123659995, as the C++ standard says.
    #[test]
    fn mersenne_twister_matches_the_standard() {
        let mut generator = MersenneTwister::new(5489);
        let mut last = 0;
        for _ in 0..10_000 {
            last = generator.next();
        }
        assert_eq!(last, 4_123_659_995);
    }

    #[test]
    fn below_stays_below() {
        let mut generator = MersenneTwister::new(17);
        for count in [1u64, 2, 3, 7, 1000, 1 << 31, (1 << 32) - 1] {
            for _ in 0..100 {
                assert!(generator.below(count) < count);
            }
        }
    }

    fn digest(values: &[u32]) -> u64 {
        values.iter().fold(1_469_598_103_934_665_603u64, |hash, &value| {
            (hash ^ u64::from(value)).wrapping_mul(1_099_511_628_211)
        })
    }

    /// What a C++ program built with GCC 15.2's libstdc++ printed: `std::shuffle` of `0..n` by `std::mt19937(seed)`, of
    /// both of its ways, one draw for each item and one for two, and `std::normal_distribution<float>` draws.
    #[test]
    fn draws_match_libstdcxx() {
        let expected = [
            (2u32, 0u32, [0u32, 1, 0], 11_126_444_148_914_698_056u64),
            (3, 0, [2, 1, 0], 10_947_662_795_537_084_930),
            (10, 0, [0, 2, 1], 7_953_043_442_730_882_908),
            (11, 0, [10, 4, 6], 18_301_681_184_639_396_236),
            (58_646, 0, [29_156, 16_633, 49_042], 2_051_818_217_802_547_574),
            (68_861, 0, [26_990, 68_204, 21_904], 12_939_186_857_866_499_593),
            (275_446, 17, [186_685, 12_387, 121_972], 5_118_658_380_384_541_220),
        ];
        for (count, seed, first, hash) in expected {
            let mut items: Vec<u32> = (0..count).collect();
            shuffle(&mut items, &mut MersenneTwister::new(seed));
            let shown = [items[0], items[usize::from(count > 1)], items[if count > 2 { 2 } else { 0 }]];
            assert_eq!((shown, digest(&items)), (first, hash), "the shuffle of {count}");
        }
        let mut generator = MersenneTwister::new(17);
        let mut narrow = Normal::new((1.0 / 64f64.sqrt()) as f32);
        let firsts: Vec<u32> = (0..5).map(|_| narrow.draw(&mut generator).to_bits()).collect();
        assert_eq!(firsts, [3_185_754_584, 3_180_482_828, 1_041_955_050, 1_012_683_256, 1_015_618_540]);
        let mut wide = Normal::new((1.0 / 1024f64.sqrt()) as f32);
        let bits: Vec<u32> = (0..3_000_001).map(|_| wide.draw(&mut generator).to_bits()).collect();
        assert_eq!((digest(&bits), bits[3_000_000]), (5_415_110_344_917_017_282, 3_154_341_830));
    }

    #[test]
    fn shuffle_is_a_permutation() {
        for count in [0usize, 1, 2, 3, 10, 11, 70_000] {
            let mut items: Vec<usize> = (0..count).collect();
            shuffle(&mut items, &mut MersenneTwister::new(3));
            items.sort_unstable();
            assert_eq!(items, (0..count).collect::<Vec<_>>());
        }
    }
}
