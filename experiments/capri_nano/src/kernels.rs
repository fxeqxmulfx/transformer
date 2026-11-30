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

    /// `c[i][j] += sum_k a[i * rs + k * cs] * b[k][j]` for `i < m` and `j < 4 * V`, `m` a multiple
    /// of 4. `shape` points at `m`, `k`, then the bytes `ldc`, `ldb`, `rs` and `cs`.
    #[instances(1, 2)]
    pub unsafe extern "sysv64" fn gemm<const V: usize>(c: *mut f64, a: *const f64, b: *const f64, shape: *const usize) {
        let (m, k, ldc, ldb, rs, cs): (gpr, gpr, gpr, gpr, gpr, gpr);
        mov(m, [shape]);
        mov(k, [shape + 8]);
        mov(ldc, [shape + 16]);
        mov(ldb, [shape + 24]);
        mov(rs, [shape + 32]);
        mov(cs, [shape + 40]);
        let (ldc3, rs3, ct, at): (gpr, gpr, gpr, gpr);
        lea(ldc3, [ldc + ldc * 2]);
        lea(rs3, [rs + rs * 2]);
        mov(ct, c);
        mov(at, a);
        label(rows);
        let acc: [ymm; 4 * V];
        for r in 0..4 {
            for v in 0..V {
                if r < 3 {
                    vmovupd(acc[r * V + v], [ct + ldc * r + 32 * v]);
                } else {
                    vmovupd(acc[r * V + v], [ct + ldc3 + 32 * v]);
                }
            }
        }
        let (pa, pb, l): (gpr, gpr, gpr);
        mov(pa, at);
        mov(pb, b);
        mov(l, k);
        label(step);
        let row: [ymm; V];
        for v in 0..V {
            vmovupd(row[v], [pb + 32 * v]);
        }
        for r in 0..4 {
            let t: ymm;
            if r < 3 {
                vbroadcastsd(t, [pa + rs * r]);
            } else {
                vbroadcastsd(t, [pa + rs3]);
            }
            for v in 0..V {
                vfmadd231pd(acc[r * V + v], t, row[v]);
            }
        }
        add(pa, cs);
        add(pb, ldb);
        dec(l);
        jnz(step);
        for r in 0..4 {
            for v in 0..V {
                if r < 3 {
                    vmovupd([ct + ldc * r + 32 * v], acc[r * V + v]);
                } else {
                    vmovupd([ct + ldc3 + 32 * v], acc[r * V + v]);
                }
            }
        }
        lea(ct, [ct + ldc * 4]);
        lea(at, [at + rs * 4]);
        sub(m, 4);
        ja(rows);
    }

    /// `p[q] = e^(z[q] - peak)` for `n` classes, a positive multiple of 4, with every exponent at
    /// most zero. Each exponential is `e^r 2^k`, with `e^r` by its Taylor series to degree 13.
    pub unsafe extern "sysv64" fn exp(p: *mut f64, z: *const f64, peak: f64, n: usize) {
        vbroadcastsd(peak.ymm, peak);
        label(top);
        let (x, k, s): (ymm, ymm, ymm);
        vmovupd(x, [z]);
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
        vmovupd([p], s);
        add(p, 32);
        add(z, 32);
        sub(n, 4);
        ja(top);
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
    let shape = [m, k, 8 * ldc, 8 * ldb, 8 * rs, 8 * cs];
    let mut j = 0;
    while j < n {
        // SAFETY: the asserts keep each element that a panel of 8 or 4 columns reaches in its slice, and the
        // crate is built for a CPU with AVX2 and FMA.
        unsafe {
            let (c, b) = (c.as_mut_ptr().add(j), b.as_ptr().add(j));
            if n - j >= 8 {
                cpu::gemm::<2>(c, a.as_ptr(), b, shape.as_ptr());
                j += 8;
            } else {
                cpu::gemm::<1>(c, a.as_ptr(), b, shape.as_ptr());
                j += 4;
            }
        }
    }
}

pub fn exp(p: &mut [f64], z: &[f64], peak: f64) {
    assert!(p.len().is_multiple_of(4) && p.len() == z.len() && !p.is_empty());
    // SAFETY: both slices have the multiple of 4 elements that the kernel reaches, and the crate is built for a
    // CPU with AVX2 and FMA.
    unsafe { cpu::exp(p.as_mut_ptr(), z.as_ptr(), peak, p.len()) }
}
