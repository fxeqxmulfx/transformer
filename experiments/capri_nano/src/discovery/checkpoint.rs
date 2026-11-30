//! Forward-only exact integer budgets for the discovery inequality.
//! The forecast supplies a witness. The checkpoint supplies the two
//! scalar bounds used to assess it.

use super::{RelativeClasses, UNITS, affine};
use crate::Outcome;
use crate::big::{Acc, Big};
use crate::cert::{State, forward_net, read_state};
use crate::data::{P, Row};
use crate::grid::{D, Grid, Mat};
use crate::rows::{Net, forward_logits};
use std::io::{self, Write};

const CHECK_PRECISION: usize = 64;
const OUTPUT_BITS: usize = 16;
const OUTPUT_SCALE: i128 = 1 << OUTPUT_BITS;
const WITNESS_SCALE: i128 = 256;

fn verification_net(state: &State, grid: &Grid) -> Result<Net, Box<dyn std::error::Error + Send + Sync>> {
    let Some(shift) = state.p.checked_sub(grid.p) else {
        return Err("the saved grid is coarser than the verification grid".into());
    };
    let mut narrowed = Vec::with_capacity(state.groups.len());
    for (index, group) in state.groups.iter().enumerate() {
        if Big::from(group.rw) > Big::pow2(shift) {
            return Err(format!("group {index} has more than one verification grid unit of weight error").into());
        }
        let mut weights = grid.mat(group.w.rows(), D);
        for row in 0..group.w.rows() {
            for c in 0..D {
                weights.set(row, c, &group.w.big(row, c).shr(shift));
            }
        }
        // Per coordinate, the old error and rounding cost one unit each.
        // Use a Euclidean radius of 2 * ceil(sqrt(dimension)).
        let radius = if index < P { 12 } else { 64 };
        narrowed.push((weights, radius));
    }
    Ok(forward_net(grid, &narrowed.iter().map(|(m, r)| (m, *r)).collect::<Vec<_>>()))
}

fn matrix_input(out: &mut impl Write, name: &str, matrix: &Mat) -> io::Result<String> {
    for row in 0..matrix.rows() {
        let digits: Vec<_> = (0..D).map(|c| matrix.big(row, c).u128()).collect();
        writeln!(out, "private def {name}_{row} : List Nat := {digits:?}")?;
    }
    Ok((0..matrix.rows()).map(|row| format!("{name}_{row}")).collect::<Vec<_>>().join(", "))
}

fn export_input(
    grid: &Grid,
    net: &Net,
    witness: &[i128; UNITS],
    lower: &[Vec<i128>],
    upper: &[Vec<i128>],
) -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "import CapriNanoGrid.CheckpointRows\n\nset_option maxRecDepth 20000\nset_option maxHeartbeats 0\n\nnamespace CapriNanoGrid.CheckpointInput"
    )?;
    let table = matrix_input(&mut out, "table", &net.table)?;
    let layers = (0..net.layers.len())
        .map(|i| matrix_input(&mut out, &format!("layer_{i}"), &net.layers[i].mat))
        .collect::<io::Result<Vec<_>>>()?;
    writeln!(out, "def data : Transformer.Rotate90.CapriNano.NetData := ")?;
    writeln!(
        out,
        "⟨{}, {}, {}, {}, [{table}], {:?}, {}, {}, [",
        grid.gain.u128(),
        grid.gain_up,
        grid.degree,
        grid.scale,
        net.radii,
        net.radius,
        net.size,
    )?;
    for (i, layer) in net.layers.iter().enumerate() {
        let comma = if i + 1 < net.layers.len() { "," } else { "" };
        writeln!(out, "⟨[{}], {}, {}⟩{comma}", layers[i], layer.radius, layer.op)?;
    }
    writeln!(out, "]⟩\ndef witness : List Int := {witness:?}")?;
    for (name, ty, rows) in [("lower", "Int", lower), ("upper", "Nat", upper)] {
        for (i, row) in rows.iter().enumerate() {
            writeln!(out, "private def {name}_{i} : Array {ty} := #{row:?}")?;
        }
        let names = (0..rows.len()).map(|i| format!("{name}_{i}")).collect::<Vec<_>>().join(", ");
        writeln!(out, "def {name} : Array (Array {ty}) := #[{names}]")?;
    }
    writeln!(out, "end CapriNanoGrid.CheckpointInput")?;
    out.flush()
}

pub fn run(dir: &str, t: usize, seed: u32, rows: &[Row], classes: &RelativeClasses, export: bool) -> Outcome {
    if seed != 421 {
        return Err("the archived run and its radii use seed 421".into());
    }
    let rounded = affine::checkpoint_witness(seed, t, rows, classes).map(|v| (v * WITNESS_SCALE as f64).round());
    if rounded.iter().any(|v| !v.is_finite() || v.abs() > f64::from(i32::MAX)) {
        return Err("the rounded forecast witness does not fit signed 32-bit digits".into());
    }
    let witness = rounded.map(|v| v as i128);
    let witness_abs: i128 = witness.iter().map(|v| v.abs()).sum();
    let witness_sq: i128 = witness.iter().map(|v| v * v).sum();
    if witness_sq == 0 {
        return Err("the rounded forecast witness is zero".into());
    }
    let state = read_state(&format!("{dir}/state_{t}.bin"), t)?;
    let grid = Grid::new(CHECK_PRECISION);
    let net = verification_net(&state, &grid)?;
    let mut acc = Acc::new();
    let mut projection_lower: i128 = 0;
    let mut energy_upper: i128 = 0;
    let mut max_radius: i128 = 0;
    let shift = grid.p - OUTPUT_BITS;
    let bias = 1i128 << (OUTPUT_BITS + 10);
    let mut exported = export.then(|| {
        let empty = vec![vec![0i128; UNITS]; UNITS];
        (empty.clone(), empty)
    });
    for &[a, b, q] in rows {
        let (logits, radius) = forward_logits(&grid, &net, &mut acc, a as usize, b as usize);
        let e = (radius >> shift) as i128 + 2;
        max_radius = max_radius.max(e);
        let z: [i128; P] = std::array::from_fn(|c| logits.big(0, c).shr(shift).u128() as i128 - bias);
        let sum: i128 = z[1..].iter().sum();
        let centered_radius = 2 * UNITS as i128 * e;
        let mut lower = -centered_radius * witness_abs;
        let mut upper = 0;
        for (&c, weight) in classes[q as usize].iter().zip(witness) {
            let centered = UNITS as i128 * z[c] - sum;
            lower += centered * weight;
            upper += (centered.abs() + centered_radius).pow(2);
        }
        projection_lower += lower;
        energy_upper += upper;
        if let Some((exported_lower, exported_upper)) = &mut exported {
            if e != 2 {
                return Err(format!("row ({a}, {b}) exceeds the proof's two-unit logit radius").into());
            }
            exported_lower[q as usize - 1][b as usize - 1] = lower;
            exported_upper[q as usize - 1][b as usize - 1] = upper;
        }
    }
    if let Some((lower, upper)) = exported {
        export_input(&grid, &net, &witness, &lower, &upper)?;
        return Ok(());
    }
    let projection = projection_lower as f64 / (rows.len() as f64 * (UNITS as i128 * OUTPUT_SCALE) as f64);
    let normalized_projection = projection / (witness_sq as f64).sqrt();
    let total_energy = energy_upper as f64 / rows.len() as f64 / ((UNITS as i128 * OUTPUT_SCALE) as f64).powi(2);
    let magnitude = Big::from(projection_lower.unsigned_abs());
    let lower_sq = magnitude.mul(&magnitude).small(2);
    let upper_sq = Big::from(energy_upper as u128).mul(&Big::from(witness_sq as u128)).small(rows.len() as u64);
    let passes = projection_lower > 0 && lower_sq >= upper_sq;
    println!(
        "step,rows,projection_lower_numerator,total_energy_upper_numerator,witness_square_sum,max_output_radius,projection_lower,total_energy_upper,passes"
    );
    println!(
        "{t},{},{projection_lower},{energy_upper},{witness_sq},{max_radius},{normalized_projection:.9e},{total_energy:.9e},{passes}",
        rows.len()
    );
    Ok(())
}
