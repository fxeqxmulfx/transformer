//! Exact test: is there a box-KKT point with U Vᴴ = c K (c > 0) for some width?
//!
//! Usage: certificate [a,b ...] [--fill] [--types]
//!
//! Every column lies in a cell P_u × P_v, and u vᴴ is a convex combination of the cell's vertex
//! products. A functional J vanishing on K and on the directions W inside every cell is constant
//! on each cell, with value A + B√3 (A, B rational). Σ_k J(u_k v_kᴴ) = J(c K) = 0 and √3 is
//! irrational, so an integer number of columns gives Σ_k A_k = 0. A certificate (Y, g) with
//! ⟨Y, p⟩ + g·A_cell ≥ 0 at every vertex product p and ⟨Y, K⟩ < 0 then rules out every width:
//! summing over the columns gives c⟨Y, K⟩ ≥ 0. The vertices come from the floating enumeration
//! and are recomputed and checked in Q(√3); W, J and the cell values are exact; the
//! certificate is rounded to rationals and checked exactly at every vertex product.
use good_lp::{Expression, Solution, SolverModel, constraint, default_solver, variable, variables};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use p3_box_kkt::cells::{Setting, cells, kernel, maps};
use p3_box_kkt::exact::{dot, exact_kernel, exact_maps, exact_product, exact_vertex};
use p3_box_kkt::q3::{Q3, Span, null_space, rat};
use std::cmp::Ordering;

fn to_rat(x: f64, den: i64) -> BigRational {
    BigRational::new(BigInt::from((x * den as f64).round() as i64), BigInt::from(den))
}

/// Best slack t of ⟨Y, p⟩ + Σ g·split ≥ t over the generators with ⟨Y, K⟩ = −1 (|Y| ≤ 100,
/// |g| ≤ 1000, t ≤ 1); `use_split` false forces g = 0. Returns (t, Y, g).
fn best_slack(gens: &[(Vec<f64>, Vec<f64>)], kf: &[f64], m2: usize, use_split: bool) -> (f64, Vec<f64>, Vec<f64>) {
    let n = kf.len();
    let mut vars = variables!();
    let y: Vec<_> = (0..n).map(|_| vars.add(variable().min(-100.0).max(100.0))).collect();
    let bound = if use_split { 1000.0 } else { 0.0 };
    let g: Vec<_> = (0..m2).map(|_| vars.add(variable().min(-bound).max(bound))).collect();
    let t = vars.add(variable().min(-1e6).max(1.0));
    let mut model = vars.maximise(t).using(default_solver);
    model.set_verbose(false);
    let ek: Expression = (0..n).map(|i| kf[i] * y[i]).sum();
    model = model.with(constraint!(ek == -1.0));
    for (p, s) in gens {
        let e: Expression = (0..n).map(|i| p[i] * y[i]).sum::<Expression>() + (0..m2).map(|i| s[i] * g[i]).sum::<Expression>();
        model = model.with(constraint!(e >= t));
    }
    let sol = model.solve().expect("the slack LP is always feasible");
    (sol.value(t), y.iter().map(|&v| sol.value(v)).collect(), g.iter().map(|&v| sol.value(v)).collect())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st = Setting::from_args(&args);
    let kf = kernel();
    let (awf, aqf) = maps(&kf, &st.seen);
    let k3 = exact_kernel();
    let (aw3, aq3) = exact_maps(&k3, &st.seen);
    let coords = st.coords();
    let n = coords.len();
    println!("{}", st.describe());
    // exact vertex products of every cell
    let mut cell_products: Vec<Vec<Vec<Q3>>> = vec![];
    for cell in cells(&awf, &aqf) {
        let eu: Vec<Vec<Q3>> = cell.us.iter().map(|u| exact_vertex(&cell.su, &cell.sv, &aq3, &aqf, u)).collect();
        let ev: Vec<Vec<Q3>> = cell.vs.iter().map(|v| exact_vertex(&cell.sv, &cell.su, &aw3, &awf, v)).collect();
        let mut ps = vec![];
        for u in &eu {
            for v in &ev {
                let p = exact_product(u, v);
                ps.push(coords.iter().map(|&i| p[i].clone()).collect::<Vec<_>>());
            }
        }
        cell_products.push(ps);
    }
    let ngen: usize = cell_products.iter().map(|c| c.len()).sum();
    println!("cells {}, vertex products {ngen}", cell_products.len());
    // W, and the functionals of W^⊥ ∩ K^⊥
    let mut w = Span::new();
    for ps in &cell_products {
        for p in &ps[1..] {
            let d: Vec<Q3> = p.iter().zip(&ps[0]).map(|(a, b)| a - b).collect();
            w.insert(&d);
        }
    }
    let kv: Vec<Q3> = coords
        .iter()
        .map(|&i| {
            let (a, j) = (i / 2 / 3, i / 2 % 3);
            if i % 2 == 0 { k3[a][j].0.clone() } else { k3[a][j].1.clone() }
        })
        .collect();
    let mut rows: Vec<Vec<Q3>> = w.rows.iter().map(|(_, r)| r.clone()).collect();
    println!("dim W = {} of {n}", rows.len());
    rows.push(kv.clone());
    let js = null_space(&rows, n);
    println!("functionals J on W^⊥ ∩ K^⊥: {}", js.len());
    for j in &js {
        println!("  J = [{}]", j.iter().map(|x| x.show()).collect::<Vec<_>>().join(", "));
    }
    // generators: vertex products with the cell's split (A, B) of every J
    let mut gen_f: Vec<(Vec<f64>, Vec<f64>)> = vec![];
    let mut gen_e: Vec<(Vec<Q3>, Vec<BigRational>)> = vec![];
    for ps in &cell_products {
        let vals: Vec<Q3> = js.iter().map(|j| dot(j, &ps[0])).collect();
        for p in ps {
            for (j, v) in js.iter().zip(&vals) {
                assert!(&dot(j, p) == v, "J is not constant on a cell");
            }
        }
        let split: Vec<BigRational> = vals.iter().flat_map(|v| [v.a.clone(), v.b.clone()]).collect();
        for p in ps {
            if p.iter().all(|x| x.is_zero()) {
                continue;
            }
            gen_f.push((p.iter().map(|x| x.to_f64()).collect(), split.iter().map(|x| x.to_f64().unwrap()).collect()));
            gen_e.push((p.clone(), split.clone()));
        }
    }
    println!("J is constant on every cell (checked exactly)");
    if args.iter().any(|a| a == "--types") {
        let mut hist: std::collections::BTreeMap<String, usize> = Default::default();
        for (_, s) in &gen_e {
            *hist.entry(s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")).or_default() += 1;
        }
        for (k, c) in &hist {
            println!("  cell value (A, B) = ({k}): {c} vertex products");
        }
    }
    let m2 = 2 * js.len();
    let kf64: Vec<f64> = kv.iter().map(|x| x.to_f64()).collect();
    let (t0, _, _) = best_slack(&gen_f, &kf64, m2, false);
    println!("without integrality: best slack {t0:.4e} ({})", if t0 > 1e-9 { "K outside the cone" } else { "K in the cone, no certificate" });
    let (t, yv, gv) = best_slack(&gen_f, &kf64, m2, true);
    println!("with Σ A = Σ B = 0: best slack {t:.4e}");
    if t < 1e-9 {
        println!("RESULT: no certificate; a KKT point with U Vᴴ = c K is not ruled out");
        return;
    }
    for den in [1000i64, 100000, 10000000] {
        let yr: Vec<Q3> = yv.iter().map(|&v| Q3::new(to_rat(v, den), rat(0, 1))).collect();
        let gr: Vec<BigRational> = gv.iter().map(|&v| to_rat(v, den)).collect();
        let yk = dot(&yr, &kv);
        let mut ok = yk.sign() == Ordering::Less;
        let mut worst = f64::INFINITY;
        for (p, s) in &gen_e {
            let mut val = dot(&yr, p);
            for (sv, g) in s.iter().zip(&gr) {
                val = &val + &Q3::new(sv * g, rat(0, 1));
            }
            worst = worst.min(val.to_f64());
            if val.sign() == Ordering::Less {
                ok = false;
            }
        }
        if ok {
            println!("RESULT: no KKT point with U Vᴴ = c K, c > 0, at any width");
            println!("  rational certificate, denominator {den}, checked exactly: least value {worst:.4}, ⟨Y, K⟩ = {}", yk.show());
            println!("  Y = [{}]", yr.iter().map(|x| x.show()).collect::<Vec<_>>().join(", "));
            println!("  g = [{}]", gr.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "));
            return;
        }
        println!("  rounding to denominator {den} fails (least value {worst:.3e})");
    }
    println!("RESULT: the LP found a certificate but rounding failed");
}
