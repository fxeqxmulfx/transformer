//! Families of columns for the searches: one side fixed at a vertex, the other free in its
//! polytope of partners.
//!
//! If u is fixed, a partner v has v_c = sign((K_Ωᴴ u)_c) where that is nonzero and is free in
//! [−1, 1] elsewhere, and K_Ω v vanishes where u is off the walls and has the sign of u's walls
//! elsewhere. The partners form a polytope, so n copies of the family sum to n times one point
//! of it: the program chooses the count n_f and x_f = n_f · (free side). Columns with both
//! sides inside their polytopes are not represented, so a search over families finds points but
//! cannot rule them out; `certificate` rules them out.
use crate::cells::{Cell, vertices};
use good_lp::{Constraint, Expression, Variable, constraint};
use std::collections::BTreeMap;

pub struct Family {
    pub fixed_is_u: bool,
    pub fixed: [f64; 6],
    /// Signs forced on the free side (0: free coordinate).
    pub forced: [i8; 6],
    /// Wall pattern of the fixed side, which the free side's image must match.
    pub tau: [i8; 6],
}

fn key(x: &[f64; 6]) -> [i64; 6] {
    x.map(|y| (y * 1e8).round() as i64)
}

fn apply(a: &[[f64; 6]; 6], x: &[f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6];
    for r in 0..6 {
        y[r] = (0..6).map(|c| a[r][c] * x[c]).sum();
    }
    y
}

/// One family per distinct vertex of a cell, on either side.
pub fn families(cells: &[Cell], aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6]) -> Vec<Family> {
    let mut us: BTreeMap<[i64; 6], [f64; 6]> = BTreeMap::new();
    let mut vs: BTreeMap<[i64; 6], [f64; 6]> = BTreeMap::new();
    for cell in cells {
        for u in &cell.us {
            us.insert(key(u), *u);
        }
        for v in &cell.vs {
            vs.insert(key(v), *v);
        }
    }
    let sgn = |x: f64| -> i8 {
        if x > 1e-9 {
            1
        } else if x < -1e-9 {
            -1
        } else {
            0
        }
    };
    let at_wall = |x: f64| -> i8 {
        if (x - 1.0).abs() < 1e-9 {
            1
        } else if (x + 1.0).abs() < 1e-9 {
            -1
        } else {
            0
        }
    };
    let mut fams = vec![];
    for (fixed_is_u, set, img_of_fixed) in [(true, &us, aq), (false, &vs, aw)] {
        for x in set.values() {
            if x.iter().all(|y| y.abs() < 1e-9) {
                continue;
            }
            let img = apply(img_of_fixed, x);
            fams.push(Family { fixed_is_u, fixed: *x, forced: img.map(sgn), tau: x.map(at_wall) });
        }
    }
    fams
}

impl Family {
    /// A column of the family: the fixed side and the given free side, as (u, v).
    pub fn column(&self, free: &[f64; 6]) -> ([f64; 6], [f64; 6]) {
        if self.fixed_is_u { (self.fixed, *free) } else { (*free, self.fixed) }
    }

    /// Some column of the family: the free side at a vertex of its polytope.
    pub fn some_column(&self, aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6]) -> ([f64; 6], [f64; 6]) {
        let a = if self.fixed_is_u { aw } else { aq };
        self.column(&vertices(&self.forced, &self.tau, a)[0])
    }
}

/// Constraints tying x_f to n_f times the partner polytope, and the 18 real coordinates of
/// Σ_f n_f · (column product), which is linear in (n_f, x_f).
pub fn family_model(
    fams: &[Family],
    aw: &[[f64; 6]; 6],
    aq: &[[f64; 6]; 6],
    ns: &[Variable],
    xs: &[Vec<Variable>],
) -> (Vec<Constraint>, Vec<Expression>) {
    let mut cons = vec![];
    let mut sum: Vec<Expression> = (0..18).map(|_| Expression::from(0.0)).collect();
    for (f, fam) in fams.iter().enumerate() {
        let n = ns[f];
        let x = &xs[f];
        for c in 0..6 {
            if fam.forced[c] != 0 {
                cons.push(constraint!(x[c] == (fam.forced[c] as f64) * n));
            } else {
                cons.push(constraint!(x[c] <= n));
                cons.push(constraint!(x[c] >= -1.0 * n));
            }
        }
        let a = if fam.fixed_is_u { aw } else { aq };
        for r in 0..6 {
            let row: Expression = (0..6).map(|c| a[r][c] * x[c]).sum();
            match fam.tau[r] {
                0 => cons.push(constraint!(row == 0.0)),
                1 => cons.push(constraint!(row >= 0.0)),
                _ => cons.push(constraint!(row <= 0.0)),
            }
        }
        for ai in 0..3 {
            for j in 0..3 {
                let (re, im): (Expression, Expression) = if fam.fixed_is_u {
                    let (ur, ui) = (fam.fixed[2 * ai], fam.fixed[2 * ai + 1]);
                    let (vr, vi) = (x[2 * j], x[2 * j + 1]);
                    (ur * vr + ui * vi, ui * vr - ur * vi)
                } else {
                    let (vr, vi) = (fam.fixed[2 * j], fam.fixed[2 * j + 1]);
                    let (ur, ui) = (x[2 * ai], x[2 * ai + 1]);
                    (vr * ur + vi * ui, vr * ui - vi * ur)
                };
                sum[2 * (3 * ai + j)] += re;
                sum[2 * (3 * ai + j) + 1] += im;
            }
        }
    }
    (cons, sum)
}

/// The columns of a solution: n_f copies of the family's column at the mean free side x_f / n_f,
/// which lies in the polytope because it is convex.
pub fn solution_columns(fams: &[Family], counts: &[f64], xs: &[Vec<f64>]) -> Vec<(usize, [f64; 6], [f64; 6])> {
    let mut out = vec![];
    for (f, fam) in fams.iter().enumerate() {
        let n = counts[f].round();
        if n < 0.5 {
            continue;
        }
        let mut free = [0.0; 6];
        for c in 0..6 {
            free[c] = xs[f][c] / n;
        }
        let (u, v) = fam.column(&free);
        out.push((n as usize, u, v));
    }
    out
}

/// Direct check of a solution, independent of the program: the largest violation of partial
/// optimality over the columns, and the L1 norms of Σ u vᴴ − c K and of c K on `coords`.
pub fn check_solution(
    cols: &[(usize, [f64; 6], [f64; 6])],
    aw: &[[f64; 6]; 6],
    aq: &[[f64; 6]; 6],
    kv: &[f64; 18],
    coords: &[usize],
    c: f64,
) -> (f64, f64, f64) {
    let mut viol: f64 = 0.0;
    let mut sum = [0.0; 18];
    for (n, u, v) in cols {
        viol = viol.max(crate::cells::kkt_violation(u, v, aw, aq));
        let p = crate::cells::product(u, v);
        for i in 0..18 {
            sum[i] += *n as f64 * p[i];
        }
    }
    let res: f64 = coords.iter().map(|&i| (sum[i] - c * kv[i]).abs()).sum();
    let size: f64 = coords.iter().map(|&i| (c * kv[i]).abs()).sum();
    (viol, res, size)
}
