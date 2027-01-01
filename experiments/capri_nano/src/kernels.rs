//! The hot loops of a training step as Kernite x86-64-v3 kernels.

#[kernite_macros::kernels]
pub mod cpu {
    const LN2_HI: f64 = f64::from_bits(0x3fe62e42fee00000);
    const LN2_LO: f64 = f64::from_bits(0x3dea39ef35793c76);
    const TAYLOR: [f64; 14] = [
        f64::from_bits(0x3de6124613a86d09),
        f64::from_bits(0x3e21eed8eff8d898),
        f64::from_bits(0x3e5ae64567f544e4),
        f64::from_bits(0x3e927e4fb7789f5c),
        f64::from_bits(0x3ec71de3a556c734),
        f64::from_bits(0x3efa01a01a01a01a),
        f64::from_bits(0x3f2a01a01a01a01a),
        f64::from_bits(0x3f56c16c16c16c17),
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0x3fa5555555555555),
        f64::from_bits(0x3fc5555555555555),
        0.5,
        1.0,
        1.0,
    ];

    /// Accumulate an eight-column panel, visiting the contraction index in order.
    /// The slices start at column zero of this panel and end with its last row.
    #[instances((32, 32, 1), (104, 32, 1), (32, 104, 1), (32, 1, 104), (32, 1, 32), (128, 128, 1), (104, 128, 1), (128, 104, 1), (128, 1, 104), (128, 1, 128), (256, 256, 1), (104, 256, 1), (256, 104, 1), (256, 1, 104), (256, 1, 256))]
    pub extern "sysv64" fn panel<const WIDTH: usize, const ROW_STRIDE: usize, const STEP: usize>(
        destination: &mut [f64],
        left: &[f64],
        right: &[f64],
    ) {
        let (destination_last, left_last, right_last): (gpr, gpr, gpr);
        mov(destination_last, destination.len);
        cmp(destination_last, 3 * WIDTH + 8);
        jb(done);
        sub(destination_last, 3 * WIDTH + 8);
        mov(left_last, left.len);
        cmp(left_last, 3 * ROW_STRIDE + 1);
        jb(done);
        sub(left_last, 3 * ROW_STRIDE + 1);
        mov(right_last, right.len);
        cmp(right_last, 8);
        jb(done);
        sub(right_last, 8);
        let (destination_index, left_start): (gpr, gpr);
        zero(destination_index);
        zero(left_start);
        label(rows);
        cmp(destination_index, destination_last);
        ja(done);
        let sums: [ymm; 8];
        for row in 0..4 {
            for vector in 0..2 {
                vmovupd(sums[2 * row + vector], [destination + destination_index * 8 + 8 * WIDTH * row + 32 * vector]);
            }
        }
        let (left_index, right_index): (gpr, gpr);
        mov(left_index, left_start);
        zero(right_index);
        label(step);
        cmp(right_index, right_last);
        ja(store);
        cmp(left_index, left_last);
        ja(done);
        let factors: [ymm; 2];
        for vector in 0..2 {
            vmovupd(factors[vector], [right + right_index * 8 + 32 * vector]);
        }
        for row in 0..4 {
            let factor: ymm;
            vbroadcastsd(factor, [left + left_index * 8 + 8 * ROW_STRIDE * row]);
            for vector in 0..2 {
                vfmadd231pd(sums[2 * row + vector], factor, factors[vector]);
            }
        }
        add(left_index, STEP);
        add(right_index, WIDTH);
        jmp(step);
        label(store);
        for row in 0..4 {
            for vector in 0..2 {
                vmovupd([destination + destination_index * 8 + 8 * WIDTH * row + 32 * vector], sums[2 * row + vector]);
            }
        }
        add(destination_index, 4 * WIDTH);
        add(left_start, 4 * ROW_STRIDE);
        jmp(rows);
        label(done);
    }

    /// `p[q] = e^(z[q] - peak)` for `n` classes, a positive multiple of 4, with every exponent at
    /// most zero. Each exponential is `e^r 2^k`, with `e^r` by its Taylor series to degree 13.
    pub extern "sysv64" fn exp(p: &mut [f64], z: &[f64], peak: f64) {
        vbroadcastsd(peak.ymm, peak);
        let (index, end): (gpr, gpr);
        zero(index);
        label(top);
        lea(end, [index + 4]);
        cmp(end, p.len);
        ja(done);
        cmp(end, z.len);
        ja(done);
        let (x, k, s): (ymm, ymm, ymm);
        vmovupd(x, [z + index * 8]);
        vsubpd(x, x, peak.ymm);
        vmaxpd(x, x, [[-700.0f64; 4]]);
        vmulpd(k, x, [[std::f64::consts::LOG2_E; 4]]);
        vroundpd(k, k, 0x08);
        vfnmadd231pd(x, k, [[LN2_HI; 4]]);
        vfnmadd231pd(x, k, [[LN2_LO; 4]]);
        vmovapd(s, [[TAYLOR[0]; 4]]);
        for c in 1..14 {
            vfmadd213pd(s, x, [[TAYLOR[c]; 4]]);
        }
        let e: ymm;
        vcvtpd2dq(e.xmm, k);
        vpmovsxdq(e, e.xmm);
        vpaddq(e, e, [[1023u64; 4]]);
        vpsllq(e, e, 52);
        vmulpd(s, s, e);
        vmovupd([p + index * 8], s);
        add(index, 4);
        jmp(top);
        label(done);
    }
}

/// `c += a b` for an `m * n` product over `k` steps, with `a[i][k]` at `a[i * rs + k * cs]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    c: &mut [f64],
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    ldb: usize,
    rs: usize,
    cs: usize,
) {
    assert!(m.is_multiple_of(4) && n.is_multiple_of(4) && m > 0 && n > 0 && k > 0);
    assert!((m - 1) * ldc + n <= c.len() && (k - 1) * ldb + n <= b.len() && (m - 1) * rs + (k - 1) * cs < a.len());
    // Match the five strided layouts used by the model. The readout has
    // padded width 104, and the transpose is a view of the same inputs.
    if ldc == ldb && n.is_multiple_of(8) {
        macro_rules! panels {
            ($(($width:literal, $row:literal, $step:literal)),+ $(,)?) => {
                match (ldc, rs, cs) {
                    $(($width, $row, $step) => {
                        for start in (0..n).step_by(8) {
                            let destination = &mut c[start..][..(m - 1) * ldc + 8];
                            let right = &b[start..][..(k - 1) * ldb + 8];
                            cpu::panel::<$width, $row, $step>(destination, a, right);
                        }
                        return;
                    },)+
                    _ => {}
                }
            };
        }
        panels!(
            (32, 32, 1),
            (104, 32, 1),
            (32, 104, 1),
            (32, 1, 104),
            (32, 1, 32),
            (128, 128, 1),
            (104, 128, 1),
            (128, 104, 1),
            (128, 1, 104),
            (128, 1, 128),
            (256, 256, 1),
            (104, 256, 1),
            (256, 104, 1),
            (256, 1, 104),
            (256, 1, 256),
        );
    }

    // Other widths use the same ordered fused multiply-adds.
    for row in 0..m {
        for inner in 0..k {
            let factor = a[row * rs + inner * cs];
            let destination = &mut c[row * ldc..][..n];
            for (sum, value) in destination.iter_mut().zip(&b[inner * ldb..][..n]) {
                *sum = factor.mul_add(*value, *sum);
            }
        }
    }
}

pub fn exp(p: &mut [f64], z: &[f64], peak: f64) {
    assert!(p.len().is_multiple_of(4) && p.len() == z.len() && !p.is_empty());
    cpu::exp(p, z, peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    #[test]
    fn every_matrix_layout_matches_ordered_fused_multiply_adds() {
        let mut random = Random(421);
        for width in [12, 32, 128, 256] {
            for (columns, row_stride, step, terms) in [
                (width, width, 1, width),
                (104, width, 1, width),
                (width, 104, 1, 97),
                (width, 1, 104, 96),
                (width, 1, width, 512),
            ] {
                let rows = 12;
                let left = random.normals((rows - 1) * row_stride + (terms - 1) * step + 1, 1.0);
                let right = random.normals(terms * columns, 1.0);
                let mut actual = random.normals(rows * columns, 1.0);
                let mut expected = actual.clone();
                gemm(&mut actual, &left, &right, rows, columns, terms, columns, columns, row_stride, step);
                for row in 0..rows {
                    for column in 0..columns {
                        let sum = &mut expected[row * columns + column];
                        for inner in 0..terms {
                            *sum = left[row * row_stride + inner * step].mul_add(right[inner * columns + column], *sum);
                        }
                    }
                }
                assert_eq!(actual, expected, "width {width}, columns {columns}, row stride {row_stride}, step {step}");
            }
        }
    }
}
