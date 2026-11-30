//! Static sparse voxel volume and two frames of stereo PCM16.
use crate::{Result, audio::pcm16_input, engine::Point, random::Random};

pub const SCENE: usize = 8;
pub const LENGTH: usize = SCENE + 1;
pub const VOXELS: usize = 4;
pub const SAMPLES: usize = 4;
pub const WORDS: usize = 4;
pub const EXTENT: [usize; 4] = [5, 5, 5, 9];
pub const VOXEL_FIRST: u32 = 256;
pub const AUDIO: u32 = VOXEL_FIRST + 2;
pub const SUMMARY: u32 = AUDIO + 1;
pub const DECIDE: u32 = SUMMARY + 1;
pub const OUTCOME: u32 = DECIDE + 1;
pub const VOCAB: usize = OUTCOME as usize + 8;

pub const OPTIONS: [u32; 8] = [
    OUTCOME,
    OUTCOME + 1,
    OUTCOME + 2,
    OUTCOME + 3,
    OUTCOME + 4,
    OUTCOME + 5,
    OUTCOME + 6,
    OUTCOME + 7,
];

pub fn byte_pairs() -> Result<[[u32; 2]; WORDS]> {
    // Frame-major, then channel, then little-endian byte.
    let pcm: Vec<_> = (0..WORDS)
        .flat_map(|id| [128 * (id / 2) as u8, 128 * (id % 2) as u8])
        .collect();
    let input = pcm16_input(&pcm, 2)?;
    Ok(std::array::from_fn(|i| {
        [input.tokens()[2 * i], input.tokens()[2 * i + 1]]
    }))
}

#[derive(Clone, Copy)]
pub struct Scene {
    pub voxels: [u32; VOXELS],
    pub words: [usize; SAMPLES],
}

impl Scene {
    fn from_bits(bits: usize) -> Self {
        Self {
            voxels: std::array::from_fn(|i| VOXEL_FIRST + ((bits >> i) & 1) as u32),
            words: std::array::from_fn(|i| (bits >> (VOXELS + 2 * i)) & 3),
        }
    }

    fn split(self) -> usize {
        let mut groups = self.words;
        groups.sort_unstable();
        let count = self
            .voxels
            .iter()
            .filter(|&&q| q == VOXEL_FIRST + 1)
            .count() as u32;
        let label = groups
            .into_iter()
            .fold(count, |key, word| 4 * key + word as u32);
        match label.wrapping_mul(0x9e37_79b9).rotate_left(11) % 10 {
            0..=5 => 0,
            6 | 7 => 1,
            _ => 2,
        }
    }

    pub fn answer(self, choice: usize) -> u32 {
        OUTCOME + 4 * (self.voxels[0] - VOXEL_FIRST) + self.words[choice] as u32
    }

    pub fn replace(self, choice: usize, mode: Swap) -> Option<Self> {
        let mut result = self;
        match mode {
            Swap::Voxel => {
                let other = (1..VOXELS).find(|&i| self.voxels[i] != self.voxels[0])?;
                result.voxels.swap(0, other);
            }
            Swap::Channel | Swap::Frame => {
                let other = choice ^ if matches!(mode, Swap::Channel) { 1 } else { 2 };
                if self.words[choice] == self.words[other] {
                    return None;
                }
                result.words.swap(choice, other);
            }
        }
        Some(result)
    }
}

pub fn dataset() -> [Vec<Scene>; 3] {
    let mut splits: [Vec<Scene>; 3] = std::array::from_fn(|_| Vec::new());
    for bits in 0..1 << (VOXELS + 2 * SAMPLES) {
        let scene = Scene::from_bits(bits);
        splits[scene.split()].push(scene);
    }
    splits
}

#[derive(Clone, Copy)]
pub enum Swap {
    Voxel,
    Channel,
    Frame,
}

pub struct Layout {
    pub order: [usize; SCENE],
    pub points: [Point<4>; LENGTH],
    pub choice: usize,
}

impl Layout {
    pub fn sample(rng: &mut Random) -> Self {
        let [z, y, x] = std::array::from_fn(|_| rng.below(15) as i32 - 7);
        let mut points = [[z, y, x, 0]; SCENE];
        for axis in 0..3 {
            points[axis + 1][axis] += [-4, -3, 3, 4][rng.below(4) as usize];
        }
        for (i, point) in points[VOXELS..].iter_mut().enumerate() {
            point[3] = 2 * (i + 1) as i32;
        }
        let choice = rng.below(SAMPLES as u32) as usize;
        let mut order = std::array::from_fn(|i| i);
        rng.shuffle(&mut order);
        Self {
            order,
            choice,
            points: std::array::from_fn(|i| {
                if i < SCENE {
                    points[order[i]]
                } else {
                    points[VOXELS + choice]
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_interventions_change_the_label_inside_one_split() -> Result<()> {
        let splits = dataset();
        assert_eq!(splits.iter().map(Vec::len).sum::<usize>(), 4096);
        assert!(splits.iter().all(|split| split.len() > 256));
        assert_eq!(byte_pairs()?, [[0, 0], [0, 128], [128, 0], [128, 128]]);
        for (split, cases) in splits.iter().enumerate() {
            for &scene in cases {
                for choice in 0..SAMPLES {
                    for mode in [Swap::Voxel, Swap::Channel, Swap::Frame] {
                        if let Some(edited) = scene.replace(choice, mode) {
                            assert_eq!(edited.split(), split);
                            assert_ne!(edited.answer(choice), scene.answer(choice));
                            match mode {
                                Swap::Voxel => assert_eq!(edited.words, scene.words),
                                Swap::Channel | Swap::Frame => {
                                    assert_eq!(edited.voxels, scene.voxels)
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
