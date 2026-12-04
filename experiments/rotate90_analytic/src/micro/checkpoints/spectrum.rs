//! Approximate nuclear excess bounds from feasible primal and dual completions.
use crate::Result;
use crate::data::{P, Row};
use std::ffi::{c_char, c_int};

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    pub fn phase(angle: f64) -> Self {
        let (im, re) = angle.sin_cos();
        Self { re, im }
    }

    pub fn add_scaled(&mut self, z: Self, scale: f64) {
        self.re += scale * z.re;
        self.im += scale * z.im;
    }

    pub fn scaled(self, scale: f64) -> Self {
        Self {
            re: self.re * scale,
            im: self.im * scale,
        }
    }

    pub fn minus(self, z: Self) -> Self {
        Self {
            re: self.re - z.re,
            im: self.im - z.im,
        }
    }

    pub fn dot(self, z: Self) -> f64 {
        self.re * z.re + self.im * z.im
    }

    pub fn cross(self, z: Self) -> f64 {
        self.re * z.im - self.im * z.re
    }

    pub fn norm_squared(self) -> f64 {
        self.dot(self)
    }
}

#[link(name = "openblas")]
unsafe extern "C" {
    fn zgesvd_(
        jobu: *const c_char,
        jobvt: *const c_char,
        m: *const c_int,
        n: *const c_int,
        a: *mut Complex,
        lda: *const c_int,
        s: *mut f64,
        u: *mut Complex,
        ldu: *const c_int,
        vt: *mut Complex,
        ldvt: *const c_int,
        work: *mut Complex,
        lwork: *const c_int,
        rwork: *mut f64,
        info: *mut c_int,
        jobu_len: usize,
        jobvt_len: usize,
    );
}

fn nuclear_norm(matrix: &[Complex]) -> Result<f64> {
    if matrix.len() != P * (P - 1) {
        return Err("unexpected phase table shape".into());
    }
    let mut matrix = matrix.to_vec();
    let rows = P as c_int;
    let cols = rows - 1;
    let job = b'N' as c_char;
    let mut singular = [0.0; P - 1];
    let mut real_work = [0.0; 5 * (P - 1)];
    let mut unused_u = [Complex::default()];
    let mut unused_v = [Complex::default()];
    // With both jobs N, the LAPACK minimum is 2 * min(m,n) + max(m,n).
    let work_size = 2 * cols + rows;
    let mut work = vec![Complex::default(); work_size as usize];
    let mut info = 0;
    // Column-major complex doubles by pointer, with gfortran character lengths.
    unsafe {
        zgesvd_(
            &job,
            &job,
            &rows,
            &cols,
            matrix.as_mut_ptr(),
            &rows,
            singular.as_mut_ptr(),
            unused_u.as_mut_ptr(),
            &1,
            unused_v.as_mut_ptr(),
            &1,
            work.as_mut_ptr(),
            &work_size,
            real_work.as_mut_ptr(),
            &mut info,
            1,
            1,
        );
    }
    if info != 0 || singular.iter().any(|s| !s.is_finite()) {
        return Err(format!("SVD failed at checkpoint with info={info}").into());
    }
    Ok(singular.iter().sum())
}

pub(super) type Matchings = [[usize; P - 1]; 6];

fn augment(
    col: usize,
    edges: &[Vec<usize>; P - 1],
    seen: &mut [bool; P - 1],
    owner: &mut [Option<usize>; P - 1],
) -> bool {
    for &row in &edges[col] {
        if std::mem::replace(&mut seen[row], true) {
            continue;
        }
        if owner[row].is_none_or(|previous| augment(previous, edges, seen, owner)) {
            owner[row] = Some(col);
            return true;
        }
    }
    false
}

pub(super) fn matchings(train: &[Row]) -> Result<Matchings> {
    let mut edges: [Vec<usize>; P - 1] = std::array::from_fn(|_| Vec::new());
    for &[a, b, _] in train {
        if a != 0 {
            edges[b as usize - 1].push(a as usize - 1);
        }
    }
    let mut matchings = [[0; P - 1]; 6];
    for matched in &mut matchings {
        let mut owner = [None; P - 1];
        for col in 0..P - 1 {
            if !augment(col, &edges, &mut [false; P - 1], &mut owner) {
                return Err("the observed mask has no further perfect matching".into());
            }
        }
        for (row, col) in owner.into_iter().enumerate() {
            let col = col.expect("perfect matching covers every nonzero row");
            matched[col] = col * P + row + 1;
            edges[col].retain(|&edge| edge != row);
        }
    }
    Ok(matchings)
}

pub(super) fn excess_bracket(
    features: &[Complex],
    ideal: &[Complex],
    observed: &[bool],
    matchings: &Matchings,
) -> Result<(f64, f64)> {
    let cost = nuclear_norm(features)?;
    let (mut sum, mut count) = (0.0, 0);
    for (cell, (&seen, (&x, &k))) in observed.iter().zip(features.iter().zip(ideal)).enumerate() {
        if seen && cell % P != 0 {
            sum += x.dot(k);
            count += 1;
        }
    }
    let scale = sum / f64::from(count);
    // A feasible completion gives an upper bound on the best completion cost.
    let completed: Vec<_> = observed
        .iter()
        .zip(features.iter().zip(ideal))
        .map(|(&seen, (&x, &k))| if seen { x } else { k.scaled(scale) })
        .collect();
    let completion_cost = nuclear_norm(&completed)?;
    // The phased matching is a contraction supported on the training half.
    let dual = matchings
        .iter()
        .map(|matched| {
            matched
                .iter()
                .map(|&i| features[i].norm_squared().sqrt())
                .sum::<f64>()
        })
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(((cost - completion_cost).max(0.0), (cost - dual).max(0.0)))
}

#[test]
fn perfect_matchings_close_the_bracket_for_the_rank_one_code() -> Result<()> {
    let train = crate::data::Split::new(17).train;
    let mut observed = vec![false; P * (P - 1)];
    for [a, b, _] in &train {
        observed[(*b as usize - 1) * P + *a as usize] = true;
    }
    let mut ideal = vec![Complex::phase(0.0); observed.len()];
    for col in 0..P - 1 {
        ideal[col * P] = Complex::default();
    }
    assert!((nuclear_norm(&ideal)? - (P - 1) as f64).abs() < 1e-10);
    let matching = matchings(&train)?;
    let (lower, upper) = excess_bracket(&ideal, &ideal, &observed, &matching)?;
    assert!(lower < 1e-10 && upper < 1e-10, "{lower} <= gap <= {upper}");
    Ok(())
}
