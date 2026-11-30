//! Axial rotary phases with Capri's shared LeRoPE grid and one learned offset per band.

pub type Point<const D: usize = 2> = [i32; D];

pub(super) fn base_tables<const D: usize>(
    points: &[Point<D>],
    head_width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let bands = head_width / 2;
    let count = points.len() * bands;
    let mut angles = vec![0.0; count];
    let mut rope = vec![0.0; 2 * count];
    for band in 0..bands {
        let divisor = 10000_f32.powf(2.0 * band as f32 / head_width as f32);
        for (slot, point) in points.iter().enumerate() {
            let i = slot * bands + band;
            let angle = point[band % D] as f32 / divisor;
            angles[i] = angle;
            rope[i] = angle.cos();
            rope[count + i] = angle.sin();
        }
    }
    (angles, rope)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_recovers_capri_grid() {
        let points = [[0, 0], [1, 1], [2, 2], [3, 3]];
        assert_eq!(
            base_tables(&points, 32),
            crate::rotary::base_tables(4, 32, false)
        );
        let (angles, _) = base_tables(&[[2, -3]], 32);
        assert_eq!(angles[0], 2.0);
        assert!(angles[1] < 0.0 && angles[2] > 0.0);
    }
}
