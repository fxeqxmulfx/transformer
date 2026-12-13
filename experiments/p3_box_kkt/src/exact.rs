//! Exact versions of the kernel, its maps and the cell vertices, in Q(√3).
use crate::q3::{Q3, rat, solve_exact};
use std::cmp::Ordering;

pub type M6 = Vec<Vec<Q3>>;

/// K_ab = ω^{a(1+b)} as exact (Re, Im): ω = −1/2 + (√3/2) i.
pub fn exact_kernel() -> Vec<Vec<(Q3, Q3)>> {
    let w = [
        (Q3::int(1), Q3::zero()),
        (Q3::new(rat(-1, 2), rat(0, 1)), Q3::new(rat(0, 1), rat(1, 2))),
        (Q3::new(rat(-1, 2), rat(0, 1)), Q3::new(rat(0, 1), rat(-1, 2))),
    ];
    (0..3).map(|a| (0..3).map(|b| w[(a * (1 + b)) % 3].clone()).collect()).collect()
}

/// Exact real 6 × 6 matrices of v ↦ K_Ω v and u ↦ K_Ωᴴ u.
pub fn exact_maps(k: &[Vec<(Q3, Q3)>], seen: &[[bool; 3]; 3]) -> (M6, M6) {
    let mut aw = vec![vec![Q3::zero(); 6]; 6];
    let mut aq = vec![vec![Q3::zero(); 6]; 6];
    for a in 0..3 {
        for j in 0..3 {
            if !seen[a][j] {
                continue;
            }
            let (kr, ki) = &k[a][j];
            aw[2 * a][2 * j] = &aw[2 * a][2 * j] + kr;
            aw[2 * a][2 * j + 1] = &aw[2 * a][2 * j + 1] - ki;
            aw[2 * a + 1][2 * j] = &aw[2 * a + 1][2 * j] + ki;
            aw[2 * a + 1][2 * j + 1] = &aw[2 * a + 1][2 * j + 1] + kr;
            aq[2 * j][2 * a] = &aq[2 * j][2 * a] + kr;
            aq[2 * j][2 * a + 1] = &aq[2 * j][2 * a + 1] + ki;
            aq[2 * j + 1][2 * a] = &aq[2 * j + 1][2 * a] - ki;
            aq[2 * j + 1][2 * a + 1] = &aq[2 * j + 1][2 * a + 1] + kr;
        }
    }
    (aw, aq)
}

fn apply_f(a: &[[f64; 6]; 6], x: &[f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6];
    for r in 0..6 {
        y[r] = (0..6).map(|c| a[r][c] * x[c]).sum();
    }
    y
}

/// Recompute a floating vertex of the polytope `vertices(sigma, tau, ·)` exactly from its
/// active constraints, and check exactly that it lies in the polytope. Panics otherwise.
pub fn exact_vertex(sigma: &[i8; 6], tau: &[i8; 6], a3: &M6, af: &[[f64; 6]; 6], xf: &[f64; 6]) -> Vec<Q3> {
    let free: Vec<usize> = (0..6).filter(|&c| sigma[c] == 0).collect();
    let img = apply_f(af, xf);
    let mut rows = vec![];
    let mut rhs = vec![];
    for r in 0..6 {
        if tau[r] == 0 || img[r].abs() < 1e-7 {
            rows.push(free.iter().map(|&c| a3[r][c].clone()).collect::<Vec<_>>());
            let mut s = Q3::zero();
            for c in 0..6 {
                if sigma[c] != 0 {
                    s = &s - &(&a3[r][c] * &Q3::int(sigma[c] as i64));
                }
            }
            rhs.push(s);
        }
    }
    for (i, &c) in free.iter().enumerate() {
        for s in [-1i64, 1] {
            if (xf[c] - s as f64).abs() < 1e-7 {
                let mut row = vec![Q3::zero(); free.len()];
                row[i] = Q3::one();
                rows.push(row);
                rhs.push(Q3::int(s));
            }
        }
    }
    let y = solve_exact(&rows, &rhs, free.len()).expect("vertex not determined by its active constraints");
    let mut x: Vec<Q3> = (0..6).map(|c| Q3::int(sigma[c] as i64)).collect();
    for (i, &c) in free.iter().enumerate() {
        x[c] = y[i].clone();
    }
    for c in 0..6 {
        assert!((x[c].to_f64() - xf[c]).abs() < 1e-6, "exact vertex far from the floating one");
        assert!(
            (&x[c] - &Q3::one()).sign() != Ordering::Greater && (&x[c] + &Q3::one()).sign() != Ordering::Less,
            "exact vertex outside the box"
        );
    }
    for r in 0..6 {
        let mut s = Q3::zero();
        for c in 0..6 {
            s = &s + &(&a3[r][c] * &x[c]);
        }
        match tau[r] {
            0 => assert!(s.is_zero(), "equality fails exactly"),
            1 => assert!(s.sign() != Ordering::Less, "inequality fails exactly"),
            _ => assert!(s.sign() != Ordering::Greater, "inequality fails exactly"),
        }
    }
    x
}

/// The 18 exact real coordinates of u vᴴ.
pub fn exact_product(u: &[Q3], v: &[Q3]) -> Vec<Q3> {
    let mut x = vec![Q3::zero(); 18];
    for a in 0..3 {
        for j in 0..3 {
            let (ur, ui) = (&u[2 * a], &u[2 * a + 1]);
            let (vr, vi) = (&v[2 * j], -&v[2 * j + 1]);
            x[2 * (3 * a + j)] = &(ur * vr) - &(ui * &vi);
            x[2 * (3 * a + j) + 1] = &(ur * &vi) + &(ui * vr);
        }
    }
    x
}

pub fn dot(a: &[Q3], b: &[Q3]) -> Q3 {
    let mut s = Q3::zero();
    for (x, y) in a.iter().zip(b) {
        s = &s + &(x * y);
    }
    s
}
