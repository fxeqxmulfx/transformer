pub type Error = Box<dyn std::error::Error>;

// SplitMix64. Fix the generator and sort the file lists for reproducible corpora.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn index(&mut self, length: usize) -> usize {
        ((self.next_u64() as u128 * length as u128) >> 64) as usize
    }
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.index(i + 1);
            items.swap(i, j);
        }
    }
}

pub mod images;

// The CUDA trainer owns the native SD19 buffers and the destination raster.
/// # Safety
/// Each operand must point to 128 × 128 grayscale bytes; output needs 9 × side² bytes.
/// The caller validates side (9..128) and the operation index (0..3).
#[no_mangle]
pub unsafe extern "C" fn centi_expression_rgb(
    left: *const u8,
    right: *const u8,
    op: u32,
    seed: u64,
    side: usize,
    out: *mut u8,
) {
    let panel = |ptr| images::Panel::scan(std::slice::from_raw_parts(ptr, 128 * 128));
    let image = images::compose(
        &panel(left),
        &images::operator(op, seed),
        &panel(right),
        side,
    );
    std::ptr::copy_nonoverlapping(image.as_ptr(), out, image.len());
}

/// # Safety
/// The caller supplies a value in 0..100, a side in 9..128, and 9 × side² writable bytes.
#[no_mangle]
pub unsafe extern "C" fn centi_numeral_rgb(value: usize, side: usize, out: *mut u8) {
    let image = images::target(value, side);
    std::ptr::copy_nonoverlapping(image.as_ptr(), out, image.len());
}
