//! Search for a box-KKT point with U Vᴴ = c K exactly, from families whose J value is 0.
//!
//! Usage: search [a,b ...] [--fill]
//!
//! Integer counts force Σ_k J(u_k v_kᴴ) = 0 exactly, and the J values of most cells are
//! irrational; families with J = 0 drop that condition. The program averages 30 LP relaxations
//! with random objectives (counts continuous, c = 1), scales the counts by N = 1, 2, … and rounds
//! them, and solves for the free sides and c with the rounded counts fixed. A solution is checked
//! directly, column by column.
use good_lp::{Expression, Solution, SolverModel, constraint, default_solver, variable, variables};
use p3_box_kkt::cells::{Setting, cells, kernel, kernel_vector, maps, product, quotient_dirs};
use p3_box_kkt::families::{Family, check_solution, families, family_model, solution_columns};

type Solved = (Vec<f64>, Vec<Vec<f64>>, f64);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st = Setting::from_args(&args);
    let k = kernel();
    let kv = kernel_vector(&k);
    let (aw, aq) = maps(&k, &st.seen);
    let coords = st.coords();
    let cs = cells(&aw, &aq);
    let jd = quotient_dirs(&cs, &k, &coords);
    let mut fams = families(&cs, &aw, &aq);
    println!("{}", st.describe());
    println!("families {}, functionals J {}", fams.len(), jd.len());
    let jval = |f: &Family| -> Vec<f64> {
        let (u, v) = f.some_column(&aw, &aq);
        let p = product(&u, &v);
        jd.iter().map(|d| d.iter().zip(&coords).map(|(a, &i)| a * p[i]).sum()).collect()
    };
    fams.retain(|f| jval(f).iter().all(|x| x.abs() < 1e-7));
    println!("families with J = 0: {}", fams.len());
    if fams.is_empty() {
        println!("RESULT: no family has J = 0; see `certificate`");
        return;
    }
    let solve_with = |fixed: Option<&Vec<f64>>, seed: u64| -> Option<Solved> {
        let mut vars = variables!();
        let c = match fixed {
            Some(_) => vars.add(variable().min(0.05).max(1000.0)),
            None => vars.add(variable().min(1.0).max(1.0)),
        };
        let mut ns = vec![];
        let mut xs = vec![];
        for f in 0..fams.len() {
            ns.push(match fixed {
                Some(fc) => vars.add(variable().min(fc[f]).max(fc[f])),
                None => vars.add(variable().min(0.0).max(1000.0)),
            });
            xs.push((0..6).map(|_| vars.add(variable().min(-1000.0).max(1000.0))).collect::<Vec<_>>());
        }
        let mut st_rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
        let mut rnd = move || {
            st_rng ^= st_rng << 13;
            st_rng ^= st_rng >> 7;
            st_rng ^= st_rng << 17;
            (st_rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut objective = Expression::from(0.0);
        if fixed.is_none() {
            for f in 0..fams.len() {
                objective += (0.5 + rnd()) * ns[f];
                for c in 0..6 {
                    objective += (rnd() - 0.5) * 0.2 * xs[f][c];
                }
            }
        }
        let (cons, sum) = family_model(&fams, &aw, &aq, &ns, &xs);
        let mut model = vars.minimise(objective).using(default_solver);
        model.set_verbose(false);
        for con in cons {
            model = model.with(con);
        }
        for &i in &coords {
            let e = sum[i].clone();
            model = model.with(constraint!(e == kv[i] * c));
        }
        let sol = model.solve().ok()?;
        Some((
            ns.iter().map(|&n| sol.value(n)).collect(),
            xs.iter().map(|x| x.iter().map(|&v| sol.value(v)).collect()).collect(),
            sol.value(c),
        ))
    };
    let reps = 30;
    let mut relaxed = vec![0.0; fams.len()];
    for r in 0..reps {
        let Some((cn, _, _)) = solve_with(None, r as u64 + 1) else {
            println!("RESULT: the relaxation is infeasible");
            return;
        };
        for f in 0..fams.len() {
            relaxed[f] += cn[f] / reps as f64;
        }
    }
    println!(
        "relaxation (c = 1): total count {:.4}, {} families used",
        relaxed.iter().sum::<f64>(),
        relaxed.iter().filter(|&&r| r > 1e-9).count()
    );
    for scale in 1..=400 {
        let s = scale as f64;
        for (mode, round) in [("round", f64::round as fn(f64) -> f64), ("floor", f64::floor), ("ceil", f64::ceil)] {
            let counts: Vec<f64> = relaxed.iter().map(|&r| round(s * r)).collect();
            if counts.iter().sum::<f64>() < 0.5 {
                continue;
            }
            let Some((cn, xv, c)) = solve_with(Some(&counts), 0) else { continue };
            let cols = solution_columns(&fams, &cn, &xv);
            let width: usize = cols.iter().map(|c| c.0).sum();
            let (viol, res, size) = check_solution(&cols, &aw, &aq, &kv, &coords, c);
            println!("RESULT: KKT point found at scale {scale} ({mode}): width {width}, c = {c:.12}");
            println!("  direct check: largest KKT violation {viol:.2e}, ‖Σ u vᴴ − c K‖₁ = {res:.2e} (‖c K‖₁ = {size:.2})");
            for (n, u, v) in &cols {
                println!("  {n} × u = {u:?}\n      v = {v:?}");
            }
            return;
        }
    }
    println!("RESULT: no rounding up to scale 400 was feasible");
}
