//! S4 of `task.md`: the spectral edge of Xu, *Spectral Edge Dynamics Reveal Functional Modes of
//! Learning* (arXiv:2604.06256, §2.3), on checkpoints. The source takes the Gram matrix
//! `G_ij = ⟨δθ_i, δθ_j⟩` of 20 consecutive single updates of the attention weights; here an
//! "update" `δθ_i` is the change of all weights between two consecutive checkpoints, so with
//! checkpoints every epoch it spans the ten updates of an epoch. That is an adaptation, not the
//! source's measure.

use crate::spectrum::symmetric_eigenvalues;

pub const WINDOW: usize = 20;

pub const HEADER: &str = "epoch,trace,s1,s2,s3,s4,g23,k_star";

/// One row for the window of `WINDOW` deltas ending at `epoch`: the trace of the Gram matrix, its
/// four largest eigenvalues and `g₂₃ = σ₂ − σ₃` as shares of the trace, and `k*`, the `k ≤ 5` of
/// the largest ratio `σ_k / σ_{k+1}`.
pub fn row(epoch: usize, deltas: &[Vec<f64>]) -> String {
    let n = deltas.len();
    let mut gram = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] = deltas[i].iter().zip(&deltas[j]).map(|(a, b)| a * b).sum();
        }
    }
    let mut s = symmetric_eigenvalues(gram, n);
    s.sort_by(|a, b| b.total_cmp(a));
    let trace: f64 = s.iter().sum();
    let k_star = (0..5).max_by(|&i, &j| (s[i] / s[i + 1]).total_cmp(&(s[j] / s[j + 1]))).unwrap() + 1;
    format!(
        "{epoch},{trace:.4e},{:.4},{:.4},{:.4},{:.4},{:.4},{k_star}",
        s[0] / trace,
        s[1] / trace,
        s[2] / trace,
        s[3] / trace,
        (s[1] - s[2]) / trace
    )
}
