//! Sparse audiovisual prompts with no sequence-order cue for the queried site.
use crate::{Result, audio::pcm16_input, engine::Point, random::Random};

pub const AXES: usize = 5;
pub const VISION: usize = 5;
pub const STEREO_BYTES: usize = 8;
pub const CONTEXT: usize = VISION + STEREO_BYTES;
pub const LENGTH: usize = CONTEXT + 4;
pub const EXTENT: [usize; AXES] = [5, 5, 5, 5, 9];
const BYTE_ONE: u8 = 128;
const VOXEL: u32 = 256;
const JOINT: u32 = VOXEL + 2;
const QUERY: u32 = JOINT + 8;
pub const VOCAB: usize = QUERY as usize + 4;
const MASK: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Scene {
    pub payload: [u32; CONTEXT],
}

impl Scene {
    fn from_mask(mask: usize) -> Result<Self> {
        let bit = |slot| ((mask >> slot) & 1_usize) as u8;
        let pcm: [u8; STEREO_BYTES] = std::array::from_fn(|i| bit(VISION + i) * BYTE_ONE);
        let input = pcm16_input(&pcm, 2)?;
        let mut payload = std::array::from_fn(|i| VOXEL + u32::from(bit(i)));
        payload[VISION..].copy_from_slice(input.tokens());
        Ok(Self { payload })
    }

    fn split(self) -> usize {
        // Keep interventions and every permutation of their value groups
        // in the same split. The two audio bytes are one PCM word.
        let mut words: [u32; 4] = std::array::from_fn(|i| {
            let lo = self.payload[VISION + 2 * i] / u32::from(BYTE_ONE);
            let hi = self.payload[VISION + 2 * i + 1] / u32::from(BYTE_ONE);
            2 * lo + hi
        });
        words.sort_unstable();
        let voxels = self.payload[..VISION]
            .iter()
            .filter(|&&v| v == VOXEL + 1)
            .count() as u32;
        let key = words
            .into_iter()
            .fold(voxels, |group, value| 4 * group + value);
        match key.wrapping_mul(0x9e37_79b9).rotate_left(11) % 10 {
            0..=5 => 0,
            6 | 7 => 1,
            _ => 2,
        }
    }

    fn answer(self, offset: usize) -> [u32; 4] {
        let [voxel, lo, hi] = [
            self.payload[0],
            self.payload[offset],
            self.payload[offset + 1],
        ];
        let joint = 4 * (voxel - VOXEL) + 2 * lo / u32::from(BYTE_ONE) + hi / u32::from(BYTE_ONE);
        [JOINT + joint, voxel, lo, hi]
    }
}

pub fn dataset() -> Result<[Vec<Scene>; 3]> {
    let mut splits: [Vec<Scene>; 3] = std::array::from_fn(|_| Vec::new());
    for mask in 0..1 << CONTEXT {
        let scene = Scene::from_mask(mask)?;
        splits[scene.split()].push(scene);
    }
    Ok(splits)
}

#[derive(Clone, Copy)]
pub enum Swap {
    Video,
    Sound,
}

pub struct Layout {
    order: [usize; CONTEXT],
    pub points: [Point<AXES>; LENGTH],
    audio: usize,
}

impl Layout {
    pub fn sample(rng: &mut Random, extension: [usize; AXES]) -> Self {
        let origin = std::array::from_fn(|_| rng.below(15) as i32 - 7);
        let delta: [i32; AXES - 1] = std::array::from_fn(|axis| {
            [-4, -3, 3, 4][rng.below(4) as usize] * extension[axis] as i32
        });
        let mut roles = [origin; CONTEXT];
        for (axis, &offset) in delta.iter().enumerate() {
            roles[1 + axis][axis] += offset;
        }
        for (i, point) in roles[VISION..].iter_mut().enumerate() {
            point[0] += (i / 4) as i32 * delta[0];
            let lane = 2 * (1 + i % 4) * extension[4];
            point[4] += lane as i32;
        }
        let audio = VISION + 2 * rng.below(2) as usize;
        let mut order = std::array::from_fn(|i| i);
        rng.shuffle(&mut order);
        let queries = [roles[audio], roles[0], roles[audio], roles[audio + 1]];
        let points = std::array::from_fn(|i| {
            if i < CONTEXT {
                roles[order[i]]
            } else {
                queries[i - CONTEXT]
            }
        });
        Self {
            points,
            order,
            audio,
        }
    }

    pub fn counterfactual(&self, mut scene: Scene, change: Swap) -> Option<Scene> {
        match change {
            Swap::Video => {
                let distractor = (1..VISION).find(|&i| scene.payload[i] != scene.payload[0])?;
                scene.payload.swap(0, distractor);
            }
            Swap::Sound => {
                let other = VISION + (self.audio - VISION + 2) % 4;
                if scene.payload[self.audio..self.audio + 2] == scene.payload[other..other + 2] {
                    return None;
                }
                scene.payload.swap(self.audio, other);
                scene.payload.swap(self.audio + 1, other + 1);
            }
        }
        Some(scene)
    }

    pub fn append(&self, scene: Scene, tokens: &mut Vec<u32>, labels: &mut Vec<u32>) -> [u32; 4] {
        let answer = scene.answer(self.audio);
        tokens.extend(self.order.map(|i| scene.payload[i]));
        tokens.extend(QUERY..QUERY + 4);
        labels.extend([MASK; CONTEXT]);
        labels.extend(answer);
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interventions_change_one_modality_and_stay_in_the_held_out_partition() -> Result<()> {
        let splits = dataset()?;
        assert_eq!(splits.iter().map(Vec::len).sum::<usize>(), 1 << CONTEXT);
        assert!(splits.iter().all(|split| split.len() > 1000));
        let mut rng = Random::words(&[3]);
        for _ in 0..8 {
            let layout = Layout::sample(&mut rng, [1; AXES]);
            for scene in &splits[2] {
                let a = scene.answer(layout.audio);
                for change in [Swap::Video, Swap::Sound] {
                    let Some(edited) = layout.counterfactual(*scene, change) else {
                        continue;
                    };
                    let b = edited.answer(layout.audio);
                    assert_eq!(edited.split(), scene.split());
                    assert_ne!(a[0], b[0]);
                    match change {
                        Swap::Video => {
                            assert_ne!(a[1], b[1]);
                            assert_eq!(a[2..], b[2..]);
                        }
                        Swap::Sound => {
                            assert_eq!(a[1], b[1]);
                            assert_ne!(a[2..], b[2..]);
                        }
                    }
                }
            }
            assert_eq!(layout.points[CONTEXT][..4], layout.points[CONTEXT + 1][..4]);
            assert_ne!(layout.points[CONTEXT][4], layout.points[CONTEXT + 1][4]);
        }
        Ok(())
    }
}
