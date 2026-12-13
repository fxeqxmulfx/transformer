//! Signed permutations (A, B) of the six real coordinates of u and of v with A M = M B, where
//! M is the real form of v ↦ K_Ω v. They map critical points of the column problem at ε > 0 to
//! critical points (ψ acts coordinatewise and is odd). Orbit sums of products u vᴴ lie in the
//! image of the fixed space; if that image is the line of K, orbits give U Vᴴ = c K exactly.
//!
//! Usage: symmetry [a,b ...] [--fill]
use p3_box_kkt::cells::{Setting, kernel, kernel_vector, maps, rank_basis, symmetries};

fn mul(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut c = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            c[i][j] = (0..6).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st = Setting::from_args(&args);
    let k = kernel();
    let (aw, aq) = maps(&k, &st.seen);
    let coords = st.coords();
    println!("{}", st.describe());
    let group = symmetries(&aw);
    println!("symmetries (A, B): {}", group.len());
    let _ = aq;
    // Averaging operator on real outer products R = u vᵀ, then the complex-linear part on coords.
    let lin = |r: &[[f64; 6]; 6]| -> Vec<f64> {
        // u vᴴ entry (a, j) = (ur + i ui)(vr − i vi)
        let mut x = [0.0; 18];
        for a in 0..3 {
            for j in 0..3 {
                let (rr, ri, ir, ii) = (r[2 * a][2 * j], r[2 * a][2 * j + 1], r[2 * a + 1][2 * j], r[2 * a + 1][2 * j + 1]);
                x[2 * (3 * a + j)] = rr + ii;
                x[2 * (3 * a + j) + 1] = ir - ri;
            }
        }
        coords.iter().map(|&i| x[i]).collect()
    };
    let mut image = vec![];
    for e in 0..36 {
        let mut avg = [[0.0; 6]; 6];
        let mut r = [[0.0; 6]; 6];
        r[e / 6][e % 6] = 1.0;
        for (a, b) in &group {
            let t = mul(&mul(a, &r), &{
                let mut bt = [[0.0; 6]; 6];
                for i in 0..6 {
                    for j in 0..6 {
                        bt[i][j] = b[j][i];
                    }
                }
                bt
            });
            for i in 0..6 {
                for j in 0..6 {
                    avg[i][j] += t[i][j] / group.len() as f64;
                }
            }
        }
        image.push(lin(&avg));
    }
    let basis = rank_basis(&image, 1e-9);
    let kv = kernel_vector(&k);
    let kp: Vec<f64> = coords.iter().map(|&i| kv[i]).collect();
    let in_span = rank_basis(&[basis.clone(), vec![kp]].concat(), 1e-9).len() == basis.len();
    println!("image of the fixed products: dimension {}, contains K: {in_span}", basis.len());
}
