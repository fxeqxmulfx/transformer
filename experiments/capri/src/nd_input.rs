//! Dense ND payloads in the Capri raster order, with the last axis fastest.
use crate::{
    Result,
    engine::{AxialYarn, Engine, Point},
};
use std::num::NonZeroUsize;

pub struct Input<const D: usize> {
    extent: [NonZeroUsize; D],
    tokens: Vec<u32>,
}

impl<const D: usize> Input<D> {
    pub fn new(extent: [usize; D], tokens: Vec<u32>) -> Result<Self> {
        if D == 0 || extent.iter().any(|&n| n == 0 || n > i32::MAX as usize) {
            return Err("ND input needs positive extents within the coordinate range".into());
        }
        let count = extent
            .iter()
            .try_fold(1usize, |count, &n| count.checked_mul(n));
        if count != Some(tokens.len()) {
            return Err("ND token count differs from the extent product".into());
        }
        Ok(Self {
            extent: extent.map(|n| NonZeroUsize::new(n).unwrap()),
            tokens,
        })
    }

    pub fn extent(&self) -> [usize; D] {
        self.extent.map(NonZeroUsize::get)
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn points(&self) -> Vec<Point<D>> {
        (0..self.tokens.len())
            .map(|mut index| {
                let mut point = [0; D];
                for (axis, extent) in point.iter_mut().zip(self.extent).rev() {
                    *axis = (index % extent.get()) as i32;
                    index /= extent.get();
                }
                point
            })
            .collect()
    }

    pub fn forward(&self, model: &mut Engine, training_extent: [NonZeroUsize; D]) -> Result<()> {
        model.forward_axial_yarn(
            &self.tokens,
            &vec![u32::MAX; self.tokens.len()],
            1,
            &self.points(),
            AxialYarn {
                training_extent,
                document_extent: self.extent,
                temperature_coefficient: 0.1,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Input;

    #[test]
    fn stereo_byte_sites_follow_nd_raster_order() {
        let input = Input::new([2, 2, 2], vec![0; 8]).unwrap();
        assert_eq!(
            input.points(),
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1]
            ]
        );
        assert!(Input::new([2, 2, 2], vec![0; 7]).is_err());
        assert!(Input::new([0, 2, 2], vec![]).is_err());
    }
}
