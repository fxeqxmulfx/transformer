//! The row program of `src/Transformer/Rotate90/CapriNano/Row.lean` and the sums of a chunk of rows.

use crate::big::*;
use crate::data::P;
use crate::grid::*;

/// A matrix with its radius, an operator bound and the sums of its columns and rows.
pub struct Layer {
    pub mat: Mat,
    pub radius: u128,
    pub op: u128,
    pub col_sums: Vec<Vec<u64>>,
    pub row_sums: Vec<Vec<u64>>,
}

/// The digits of the weights with their radii.
pub struct Net {
    pub table: Mat,
    pub radii: Vec<u128>,
    pub radius: u128,
    pub size: u128,
    pub col_sums: Vec<Vec<u64>>,
    pub row_sums: Vec<Vec<u64>>,
    pub layers: Vec<Layer>,
}

/// The factors of a layer's gradient.
pub struct Outer {
    pub left: Mat,
    pub right: Mat,
    pub radius: u128,
}

/// What the chunk keeps of a row.
pub struct RowOut {
    pub left: usize,
    pub right: usize,
    pub hidden: Mat,
    pub cotangent: Mat,
    pub sizes: Vec<u128>,
    pub scale: u128,
    pub radius: u128,
    pub input: Mat,
    pub input_back: Mat,
    pub outers: Vec<Outer>,
}

fn dense(g: &Grid, acc: &mut Acc, l: &Layer, n: &Mat) -> Mat {
    let sa = n.row_sum(0);
    let mut out = g.mat(1, D);
    for j in 0..D {
        let terms = (0..D).map(|i| (n.at(0, i), l.mat.at(i, j)));
        g.lin(acc, terms, &l.col_sums[j], &sa, out.digits_mut(0, j));
    }
    out
}

fn dense_adjoint(g: &Grid, acc: &mut Acc, l: &Layer, z: &Mat) -> Mat {
    let sa = z.row_sum(0);
    let mut out = g.mat(1, D);
    for i in 0..D {
        let terms = (0..D).map(|j| (z.at(0, j), l.mat.at(i, j)));
        g.lin(acc, terms, &l.row_sums[i], &sa, out.digits_mut(0, i));
    }
    out
}

/// `rotK`: `(a, b)` goes to `(-b, a)`; `back` is its transpose, `(b, -a)`.
fn rotate(g: &Grid, x: &Mat, back: bool) -> Mat {
    let full = Big::pow2(g.p + 11);
    let mut out = g.mat(1, D);
    for i in (0..D).step_by(2) {
        let (a, b) = (x.big(0, i), x.big(0, i + 1));
        let (u, v) = if back { (b, full.sub(&a)) } else { (full.sub(&b), a) };
        out.set(0, i, &u);
        out.set(0, i + 1, &v);
    }
    out
}

fn row_of(g: &Grid, m: &Mat, r: usize) -> Mat {
    let mut out = g.mat(1, m.cols);
    for c in 0..m.cols {
        out.digits_mut(0, c).copy_from_slice(m.digits(r, c));
    }
    out
}

struct Trace {
    site: Site,
    branch: Site,
    on: Vec<bool>,
}

fn forward(g: &Grid, net: &Net, acc: &mut Acc, a: usize, b: usize, mut trace: impl FnMut(Trace)) -> (Site, Mat, u128) {
    let turned = rotate(g, &row_of(g, &net.table, b), false);
    let mut x = g.add(&net.table, a, &turned, 0);
    let mut rho = net.radii[a] + net.radii[b];
    let one = Big::pow2(g.p);
    let gain_digit = Big::pow2(g.e).add(&g.gain);
    for l in &net.layers {
        let site = g.norm(acc, rho, &x, 0);
        let y = dense(g, acc, l, &site.out);
        let rho_p = mul_up(site.rho, l.op) + ((1449 * l.radius) >> 8) + 7;
        let branch = g.norm(acc, rho_p, &y, 0);
        let (f, on) = g.relu(branch.rho, &branch.out);
        x = g.lin2(acc, &one, &gain_digit, &site.out, &f);
        rho = site.rho + mul_up(branch.rho, g.gain_up) + 14;
        trace(Trace { site, branch, on });
    }
    let h = g.norm(acc, rho, &x, 0);
    let mut z = g.mat(1, P);
    let sa = h.out.row_sum(0);
    for q in 0..P {
        let terms = (0..D).map(|i| (h.out.at(0, i), net.table.at(q, i)));
        g.lin(acc, terms, &net.row_sums[q], &sa, z.digits_mut(0, q));
    }
    let zeta = mul_up(h.rho, net.size) + ((1449 * net.radius) >> 8) + 2;
    (h, z, zeta)
}

/// The forward-only digits and their common coordinate error radius.
pub fn forward_logits(g: &Grid, net: &Net, acc: &mut Acc, a: usize, b: usize) -> (Mat, u128) {
    let (_, logits, radius) = forward(g, net, acc, a, b, |_| ());
    (logits, radius)
}

/// `rowK`.
pub fn row(g: &Grid, net: &Net, acc: &mut Acc, a: usize, b: usize, t: usize) -> RowOut {
    let mut traces = Vec::with_capacity(net.layers.len());
    let (h, z, zeta) = forward(g, net, acc, a, b, |trace| traces.push(trace));
    let d = g.cotangent(acc, zeta, t, &z);
    let sizes: Vec<u128> = (0..P).map(|q| g.signed(&d.big(0, q)).size.shr(g.p - 32).u128() + 1).collect();
    let total: u128 = sizes.iter().sum();
    let mut u = g.mat(1, D);
    let sa = d.row_sum(0);
    for i in 0..D {
        let terms = (0..P).map(|q| (d.at(0, q), net.table.at(q, i)));
        g.lin(acc, terms, &net.col_sums[i], &sa, u.digits_mut(0, i));
    }
    let kappa = ((129 * zeta) >> 6) + 1;
    let rho_u = mul_up(mul_up(kappa, total) + 291, net.size) + mul_up(net.radius, total) + 6;
    let size = g.nrm_up(acc, &u, 0);
    let (mut rho_v, mut v) = g.back(acc, &h.inv, h.j, h.rho, &h.out, rho_u, size, &u);
    let scale = h.rho + ((1449 * kappa) >> 8) + 1;
    let mut outers = vec![];
    for (l, tr) in net.layers.iter().zip(traces).rev() {
        let mut gu = g.mat(1, D);
        g.scale(acc, &g.gain, &v, 0, &mut gu);
        for (i, on) in tr.on.iter().enumerate() {
            if !on {
                gu.set(0, i, &Big::pow2(g.e));
            }
        }
        let ut = g.nrm_up(acc, &gu, 0);
        let (br, st) = (&tr.branch, &tr.site);
        let (rho_z, z) = g.back(acc, &br.inv, br.j, br.rho, &br.out, mul_up(rho_v, g.gain_up) + 8192, ut, &gu);
        let uz = g.nrm_up(acc, &z, 0);
        let w = dense_adjoint(g, acc, l, &z);
        let rho_d = rho_v + mul_up(l.radius, uz) + mul_up(rho_z, l.op) + 6;
        let d = g.add(&v, 0, &w, 0);
        let ud = g.nrm_up(acc, &d, 0);
        (rho_v, v) = g.back(acc, &st.inv, st.j, st.rho, &st.out, rho_d, ud, &d);
        let radius = mul_up(st.rho, uz) + ((1449 * rho_z) >> 8) + 1;
        outers.push(Outer { left: tr.site.out, right: z, radius });
    }
    outers.reverse();
    let input_back = rotate(g, &v, true);
    RowOut { left: a, right: b, hidden: h.out, cotangent: d, sizes, scale, radius: rho_v, input: v, input_back, outers }
}

/// Row `i` of the gradient of layer `l` over a chunk.
pub fn layer_row(g: &Grid, acc: &mut Acc, rows: &[&RowOut], l: usize, i: usize, out: &mut Mat) {
    let sa = lanes(rows.iter().map(|r| r.outers[l].left.digits(0, i)));
    for j in 0..D {
        let sx = lanes(rows.iter().map(|r| r.outers[l].right.digits(0, j)));
        let terms = rows.iter().map(|r| (r.outers[l].left.at(0, i), r.outers[l].right.at(0, j)));
        g.lin(acc, terms, &sx, &sa, out.digits_mut(0, j));
    }
}

pub fn layer_radius(rows: &[&RowOut], l: usize) -> u128 {
    32 + rows.iter().map(|r| r.outers[l].radius).sum::<u128>()
}

/// Row `q` of the gradient of the table over a chunk. The inputs enter with the coefficient one.
pub fn table_row(g: &Grid, acc: &mut Acc, rows: &[&RowOut], q: usize, out: &mut Mat) {
    let one = Big::pow2(g.e).add(&Big::pow2(g.p)).padded(g.n);
    let extras: Vec<&Mat> = rows
        .iter()
        .flat_map(|r| [(r.left == q).then_some(&r.input), (r.right == q).then_some(&r.input_back)])
        .flatten()
        .collect();
    let sa = lanes(rows.iter().map(|r| r.cotangent.digits(0, q)).chain(extras.iter().map(|_| &one[PAD..PAD + g.n])));
    for j in 0..D {
        let sx = lanes(rows.iter().map(|r| r.hidden.digits(0, j)).chain(extras.iter().map(|x| x.digits(0, j))));
        let terms = rows.iter().map(|r| (r.cotangent.at(0, q), r.hidden.at(0, j)));
        g.lin(acc, terms.chain(extras.iter().map(|x| (&one[..], x.at(0, j)))), &sx, &sa, out.digits_mut(0, j));
    }
}

pub fn table_radius(rows: &[&RowOut], q: usize) -> u128 {
    let of = |r: &&RowOut| {
        let input = (if r.left == q { r.radius } else { 0 }) + if r.right == q { r.radius } else { 0 };
        mul_up(r.scale, r.sizes[q]) + 17 + input
    };
    6 + rows.iter().map(of).sum::<u128>()
}
