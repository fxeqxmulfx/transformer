//! Cells of partial optima, in floating point.
//!
//! A column (u, v) ∈ C³ × C³ is written in real coordinates (Re, Im of each entry). For a pattern
//! pair (σ_u, σ_v) ∈ {−1, free, +1}⁶ × {−1, free, +1}⁶ the partial optima with these patterns
//! form a product P_u × P_v of two polytopes, a *cell*: u has σ_u's walls, the image K_Ωᴴ u
//! vanishes where v is free and has the sign of v's walls elsewhere, and symmetrically for v.
//! Every partial optimum lies in some cell. `vertices` lists a polytope's vertices by trying
//! every set of active constraints.

pub const TOL: f64 = 1e-9;

pub type C = (f64, f64);

/// Which cells are seen, and whether U Vᴴ = c K is also asked at the unseen cells.
pub struct Setting {
    pub seen: [[bool; 3]; 3],
    pub fill: bool,
}

impl Setting {
    /// Arguments `a,b` name unseen cells; `--fill` asks U Vᴴ = c K at them too.
    pub fn from_args(args: &[String]) -> Setting {
        let mut seen = [[true; 3]; 3];
        let mut fill = false;
        for s in args {
            if s == "--fill" {
                fill = true;
            } else if s.contains(',') {
                let p: Vec<usize> = s.split(',').map(|x| x.parse().expect("cell a,b")).collect();
                seen[p[0]][p[1]] = false;
            }
        }
        Setting { seen, fill }
    }

    /// Real coordinates of the 18-vector of a 3 × 3 complex matrix on which c K is asked.
    pub fn coords(&self) -> Vec<usize> {
        (0..9)
            .filter(|&c| self.fill || self.seen[c / 3][c % 3])
            .flat_map(|c| [2 * c, 2 * c + 1])
            .collect()
    }

    pub fn describe(&self) -> String {
        let unseen: Vec<String> = (0..9)
            .filter(|&c| !self.seen[c / 3][c % 3])
            .map(|c| format!("({},{})", c / 3, c % 3))
            .collect();
        format!(
            "unseen [{}], c K asked on {}",
            unseen.join(" "),
            if self.fill { "all cells" } else { "Ω" }
        )
    }
}

/// K_ab = ω^{a(1+b)} as (Re, Im), ω = e^{2πi/3}.
pub fn kernel() -> [[C; 3]; 3] {
    let s = 3f64.sqrt() / 2.0;
    let w = [(1.0, 0.0), (-0.5, s), (-0.5, -s)];
    let mut k = [[(0.0, 0.0); 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            k[a][b] = w[(a * (1 + b)) % 3];
        }
    }
    k
}

/// Real 6x6 matrices of v -> K_Ω v and u -> K_Ω^H u.
pub fn maps(k: &[[C; 3]; 3], seen: &[[bool; 3]; 3]) -> ([[f64; 6]; 6], [[f64; 6]; 6]) {
    let mut aw = [[0.0; 6]; 6];
    let mut aq = [[0.0; 6]; 6];
    for a in 0..3 {
        for j in 0..3 {
            if !seen[a][j] {
                continue;
            }
            let (kr, ki) = k[a][j];
            // w_a += k v_j
            aw[2 * a][2 * j] += kr;
            aw[2 * a][2 * j + 1] -= ki;
            aw[2 * a + 1][2 * j] += ki;
            aw[2 * a + 1][2 * j + 1] += kr;
            // q_j += conj(k) u_a
            aq[2 * j][2 * a] += kr;
            aq[2 * j][2 * a + 1] += ki;
            aq[2 * j + 1][2 * a] -= ki;
            aq[2 * j + 1][2 * a + 1] += kr;
        }
    }
    (aw, aq)
}

/// Solve the square system m x = r by Gaussian elimination; None if singular.
pub fn solve(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let n = r.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-10 {
            return None;
        }
        m.swap(c, p);
        r.swap(c, p);
        for i in 0..n {
            if i != c {
                let f = m[i][c] / m[c][c];
                if f != 0.0 {
                    for l in c..n {
                        m[i][l] -= f * m[c][l];
                    }
                    r[i] -= f * r[c];
                }
            }
        }
    }
    Some((0..n).map(|i| r[i] / m[i][i]).collect())
}

/// Affine solution set {y0 + N z} of E y = e, or None if inconsistent.
pub fn affine(e_rows: &[Vec<f64>], e_rhs: &[f64], f: usize) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut m: Vec<Vec<f64>> = e_rows.to_vec();
    let mut r: Vec<f64> = e_rhs.to_vec();
    let mut pivots = vec![];
    let mut row = 0;
    for c in 0..f {
        if row >= m.len() {
            break;
        }
        let p = (row..m.len())
            .max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())
            .unwrap();
        if m[p][c].abs() < 1e-10 {
            continue;
        }
        m.swap(row, p);
        r.swap(row, p);
        let d = m[row][c];
        for l in 0..f {
            m[row][l] /= d;
        }
        r[row] /= d;
        for i in 0..m.len() {
            if i != row {
                let g = m[i][c];
                if g != 0.0 {
                    for l in 0..f {
                        m[i][l] -= g * m[row][l];
                    }
                    r[i] -= g * r[row];
                }
            }
        }
        pivots.push(c);
        row += 1;
    }
    for i in row..m.len() {
        if r[i].abs() > 1e-9 {
            return None;
        }
    }
    let mut y0 = vec![0.0; f];
    for (i, &c) in pivots.iter().enumerate() {
        y0[c] = r[i];
    }
    let free: Vec<usize> = (0..f).filter(|c| !pivots.contains(c)).collect();
    let mut basis = vec![];
    for &fc in &free {
        let mut v = vec![0.0; f];
        v[fc] = 1.0;
        for (i, &c) in pivots.iter().enumerate() {
            v[c] = -m[i][fc];
        }
        basis.push(v);
    }
    Some((y0, basis))
}

/// Vertices of {x in [-1,1]^6 : x_c = σ_c (σ_c != 0), rows of A x with τ_r = 0 vanish,
/// τ_r (A x)_r >= 0}.
pub fn vertices(sigma: &[i8; 6], tau: &[i8; 6], a: &[[f64; 6]; 6]) -> Vec<[f64; 6]> {
    let free: Vec<usize> = (0..6).filter(|&c| sigma[c] == 0).collect();
    let f = free.len();
    // Row r of A x = const_r + Σ_i a[r][free_i] y_i.
    let constant: Vec<f64> = (0..6)
        .map(|r| (0..6).filter(|&c| sigma[c] != 0).map(|c| a[r][c] * sigma[c] as f64).sum())
        .collect();
    let lin = |r: usize| -> Vec<f64> { free.iter().map(|&c| a[r][c]).collect() };
    let mut e_rows = vec![];
    let mut e_rhs = vec![];
    // Inequalities g y <= h.
    let mut g_rows: Vec<Vec<f64>> = vec![];
    let mut h: Vec<f64> = vec![];
    for r in 0..6 {
        if tau[r] == 0 {
            e_rows.push(lin(r));
            e_rhs.push(-constant[r]);
        } else {
            let s = tau[r] as f64;
            g_rows.push(lin(r).iter().map(|x| -s * x).collect());
            h.push(s * constant[r]);
        }
    }
    for i in 0..f {
        let mut up = vec![0.0; f];
        up[i] = 1.0;
        g_rows.push(up.clone());
        h.push(1.0);
        up[i] = -1.0;
        g_rows.push(up);
        h.push(1.0);
    }
    let full = |y: &[f64]| -> [f64; 6] {
        let mut x = [0.0; 6];
        for c in 0..6 {
            x[c] = sigma[c] as f64;
        }
        for (i, &c) in free.iter().enumerate() {
            x[c] = y[i];
        }
        x
    };
    let feasible = |y: &[f64]| -> bool {
        g_rows
            .iter()
            .zip(&h)
            .all(|(g, &hh)| g.iter().zip(y).map(|(p, q)| p * q).sum::<f64>() <= hh + TOL)
            && e_rows
                .iter()
                .zip(&e_rhs)
                .all(|(g, &hh)| (g.iter().zip(y).map(|(p, q)| p * q).sum::<f64>() - hh).abs() <= 1e-8)
    };
    let Some((y0, basis)) = affine(&e_rows, &e_rhs, f) else {
        return vec![];
    };
    let d = basis.len();
    let to_y = |z: &[f64]| -> Vec<f64> {
        let mut y = y0.clone();
        for (k, b) in basis.iter().enumerate() {
            for i in 0..f {
                y[i] += z[k] * b[i];
            }
        }
        y
    };
    if d == 0 {
        return if feasible(&y0) { vec![full(&y0)] } else { vec![] };
    }
    // Inequalities in z: (g N) z <= h - g y0.
    let gz: Vec<Vec<f64>> = g_rows
        .iter()
        .map(|g| basis.iter().map(|b| g.iter().zip(b).map(|(p, q)| p * q).sum()).collect())
        .collect();
    let hz: Vec<f64> = g_rows
        .iter()
        .zip(&h)
        .map(|(g, &hh)| hh - g.iter().zip(&y0).map(|(p, q)| p * q).sum::<f64>())
        .collect();
    let m = gz.len();
    let mut out = vec![];
    let mut idx: Vec<usize> = (0..d).collect();
    loop {
        let mm: Vec<Vec<f64>> = idx.iter().map(|&i| gz[i].clone()).collect();
        let rr: Vec<f64> = idx.iter().map(|&i| hz[i]).collect();
        if let Some(z) = solve(mm, rr) {
            let y = to_y(&z);
            if feasible(&y) {
                out.push(full(&y));
            }
        }
        // next combination
        let mut i = d;
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            if idx[i] != i + m - d {
                break;
            }
            if i == 0 && idx[0] == m - d {
                return out;
            }
        }
        idx[i] += 1;
        for l in i + 1..d {
            idx[l] = idx[l - 1] + 1;
        }
    }
}

/// The 18 real coordinates of u vᴴ.
pub fn product(u: &[f64; 6], v: &[f64; 6]) -> [f64; 18] {
    let mut x = [0.0; 18];
    for a in 0..3 {
        for j in 0..3 {
            let (ur, ui) = (u[2 * a], u[2 * a + 1]);
            let (vr, vi) = (v[2 * j], -v[2 * j + 1]);
            x[2 * (3 * a + j)] = ur * vr - ui * vi;
            x[2 * (3 * a + j) + 1] = ur * vi + ui * vr;
        }
    }
    x
}

/// All 729 patterns in {−1, free = 0, +1}⁶.
pub fn patterns() -> Vec<[i8; 6]> {
    let mut out = vec![];
    for n in 0..729usize {
        let mut s = [0i8; 6];
        let mut m = n;
        for c in 0..6 {
            s[c] = (m % 3) as i8 - 1;
            m /= 3;
        }
        out.push(s);
    }
    out
}

/// Orthonormal basis of the span of `vecs` (Gram–Schmidt, twice).
pub fn rank_basis(vecs: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = vec![];
    for v in vecs {
        let mut w = v.clone();
        for _ in 0..2 {
            for b in &basis {
                let d: f64 = w.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in w.iter_mut().zip(b) {
                    *x -= d * y;
                }
            }
        }
        let n: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > tol {
            basis.push(w.iter().map(|x| x / n).collect());
        }
    }
    basis
}

pub struct Cell {
    pub su: [i8; 6],
    pub sv: [i8; 6],
    pub us: Vec<[f64; 6]>,
    pub vs: Vec<[f64; 6]>,
}

/// Every nonempty cell of partial optima of Re(uᴴ K_Ω v); `aw` is v ↦ K_Ω v, `aq` is u ↦ K_Ωᴴ u.
pub fn cells(aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6]) -> Vec<Cell> {
    let pats = patterns();
    let mut out = vec![];
    for su in &pats {
        for sv in &pats {
            let us = vertices(su, sv, aq);
            if us.is_empty() {
                continue;
            }
            let vs = vertices(sv, su, aw);
            if vs.is_empty() {
                continue;
            }
            out.push(Cell { su: *su, sv: *sv, us, vs });
        }
    }
    out
}

/// The 18 real coordinates of K.
pub fn kernel_vector(k: &[[C; 3]; 3]) -> [f64; 18] {
    let mut kv = [0.0; 18];
    for a in 0..3 {
        for j in 0..3 {
            kv[2 * (3 * a + j)] = k[a][j].0;
            kv[2 * (3 * a + j) + 1] = k[a][j].1;
        }
    }
    kv
}

/// Orthonormal directions of W^⊥ ∩ K^⊥ in the coordinates `coords`, where W spans the
/// directions inside every cell: functionals constant on every cell and zero on K.
pub fn quotient_dirs(cells: &[Cell], k: &[[C; 3]; 3], coords: &[usize]) -> Vec<Vec<f64>> {
    let proj = |x: &[f64; 18]| -> Vec<f64> { coords.iter().map(|&i| x[i]).collect() };
    let mut dirs: Vec<Vec<f64>> = vec![];
    for cell in cells {
        let p0 = proj(&product(&cell.us[0], &cell.vs[0]));
        for u in &cell.us {
            for v in &cell.vs {
                let p = proj(&product(u, v));
                dirs.push(p.iter().zip(&p0).map(|(a, b)| a - b).collect());
            }
        }
    }
    let mut w = rank_basis(&dirs, 1e-7);
    let nb = w.len();
    w.extend(rank_basis(&[w.clone(), vec![proj(&kernel_vector(k))]].concat(), 1e-7)[nb..].to_vec());
    let n = coords.len();
    let units: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    let nb = w.len();
    rank_basis(&[w, units].concat(), 1e-7)[nb..].to_vec()
}

/// How far (u, v) is from a partial optimum on the box: ‖w‖₁ − uᵀw with w = K_Ω v, the same
/// for v, plus any excess of a coordinate over 1. Zero exactly at partial optima.
pub fn kkt_violation(u: &[f64; 6], v: &[f64; 6], aw: &[[f64; 6]; 6], aq: &[[f64; 6]; 6]) -> f64 {
    let gap = |x: &[f64; 6], a: &[[f64; 6]; 6], y: &[f64; 6]| -> f64 {
        let mut s = 0.0;
        for r in 0..6 {
            let img: f64 = (0..6).map(|c| a[r][c] * y[c]).sum();
            s += img.abs() - x[r] * img;
        }
        s
    };
    let excess = u.iter().chain(v.iter()).map(|x| (x.abs() - 1.0).max(0.0)).fold(0.0, f64::max);
    gap(u, aw, v).max(gap(v, aq, u)) + excess
}

/// A pair (A, B) of 6 × 6 real matrices acting on (u, v).
pub type Symmetry = ([[f64; 6]; 6], [[f64; 6]; 6]);

/// Pairs (A, B) of signed permutations of the six real coordinates with A M = M B, M = `aw`.
/// They map partial optima to partial optima, and critical points at ε > 0 to critical points.
pub fn symmetries(aw: &[[f64; 6]; 6]) -> Vec<Symmetry> {
    let mut perms: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..6 {
        let mut next = vec![];
        for p in &perms {
            for i in 0..6 {
                if !p.contains(&i) {
                    let mut q = p.clone();
                    q.push(i);
                    next.push(q);
                }
            }
        }
        perms = next;
    }
    let mut group = vec![];
    for p in &perms {
        for s in 0..64u32 {
            let mut a = [[0.0; 6]; 6];
            for r in 0..6 {
                a[r][p[r]] = if s >> r & 1 == 1 { -1.0 } else { 1.0 };
            }
            let mut am = [[0.0; 6]; 6];
            for i in 0..6 {
                for j in 0..6 {
                    am[i][j] = (0..6).map(|k| a[i][k] * aw[k][j]).sum();
                }
            }
            // (A M) e_j = M B e_j = ± M e_{π(j)}
            let mut b = [[0.0; 6]; 6];
            let mut ok = true;
            for j in 0..6 {
                let mut found = false;
                for i in 0..6 {
                    for sg in [1.0, -1.0] {
                        if !found && (0..6).all(|r| (am[r][j] - sg * aw[r][i]).abs() < 1e-12) {
                            b[i][j] = sg;
                            found = true;
                        }
                    }
                }
                ok &= found;
            }
            if ok {
                group.push((a, b));
            }
        }
    }
    group
}
