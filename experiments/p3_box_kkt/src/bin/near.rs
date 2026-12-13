//! How close can a box-KKT point bring U Vᴴ to c K? A MILP over the families.
//!
//! Usage: near [a,b ...] [--fill] --c C [--time SECONDS]
//!
//! With c fixed, integer counts and the free sides minimise ‖Σ u vᴴ − c K‖₁ on the asked cells.
//! Every point found is a KKT point (checked directly, column by column); with a time limit the
//! value is an upper bound on the least distance at that c.
use good_lp::{Expression, Solution, SolverModel, constraint, default_solver, variable, variables};
use p3_box_kkt::cells::{Setting, cells, kernel, kernel_vector, maps};
use p3_box_kkt::families::{check_solution, families, family_model, solution_columns};

fn flag(args: &[String], name: &str) -> Option<f64> {
    args.iter().position(|a| a == name).map(|i| args[i + 1].parse().expect("number"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st = Setting::from_args(&args);
    let cval = flag(&args, "--c").expect("--c C");
    let time = flag(&args, "--time").unwrap_or(120.0);
    let k = kernel();
    let kv = kernel_vector(&k);
    let (aw, aq) = maps(&k, &st.seen);
    let coords = st.coords();
    let fams = families(&cells(&aw, &aq), &aw, &aq);
    println!("{}; c = {cval}; {} families; time limit {time} s", st.describe(), fams.len());
    let mut vars = variables!();
    let mut ns = vec![];
    let mut xs = vec![];
    for _ in 0..fams.len() {
        ns.push(vars.add(variable().integer().min(0.0).max(1000.0)));
        xs.push((0..6).map(|_| vars.add(variable().min(-1000.0).max(1000.0))).collect::<Vec<_>>());
    }
    let rp: Vec<_> = (0..18).map(|_| vars.add(variable().min(0.0))).collect();
    let rm: Vec<_> = (0..18).map(|_| vars.add(variable().min(0.0))).collect();
    let objective: Expression = coords.iter().map(|&i| rp[i] + rm[i]).sum();
    let (cons, sum) = family_model(&fams, &aw, &aq, &ns, &xs);
    let mut model = vars.minimise(objective).using(default_solver);
    model.set_verbose(false);
    let mut model = model.set_time_limit(time).set_threads(8).set_mip_rel_gap(1e-4).unwrap();
    for con in cons {
        model = model.with(con);
    }
    for &i in &coords {
        let e = sum[i].clone();
        model = model.with(constraint!(e - kv[i] * cval == rp[i] - rm[i]));
    }
    let sol = match model.solve() {
        Ok(s) => s,
        Err(e) => {
            println!("RESULT: the MILP failed: {e:?}");
            return;
        }
    };
    let counts: Vec<f64> = ns.iter().map(|&n| sol.value(n)).collect();
    let xv: Vec<Vec<f64>> = xs.iter().map(|x| x.iter().map(|&v| sol.value(v)).collect()).collect();
    let cols = solution_columns(&fams, &counts, &xv);
    let width: usize = cols.iter().map(|c| c.0).sum();
    let (viol, res, size) = check_solution(&cols, &aw, &aq, &kv, &coords, cval);
    println!(
        "RESULT: width {width}, ‖Σ u vᴴ − c K‖₁ = {res:.4e}, relative {:.3e}; largest KKT violation {viol:.2e}",
        res / size
    );
    for (n, u, v) in &cols {
        println!("  {n} × u = {u:?}\n      v = {v:?}");
    }
}
