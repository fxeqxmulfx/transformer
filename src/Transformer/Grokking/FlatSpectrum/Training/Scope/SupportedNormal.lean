module

public import Transformer.Grokking.FlatSpectrum.OnesCertificate
public import Transformer.Grokking.FlatSpectrum.ContractionDual
public import Transformer.Grokking.FlatSpectrum.Training.Basic

/-!
# A normal-component bound at a noisy table

Source: `review/flat_spectrum.md`, *Strict nuclear completion certificates on the two splits*.
A flat supported certificate leaves unused contraction norm in the
normal block. A dual witness for the normal block uses that slack
while retaining the pairing with the certificate.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]

omit [Nonempty n] in
private theorem pairing_le_of_contraction {Z X : Matrix n n ℂ} (hZ : IsContraction Z) :
    pairing Z X ≤ nuclearNorm X :=
  (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hZ X)

/-- If the centered part of a bistochastic certificate has contraction
bound `r`, the nuclear norm dominates its signed alignment plus
`1-r` times the nuclear norm of the normal block of an arbitrary table. -/
theorem pairing_add_normal_le_nuclearNorm {Y : Matrix n n ℂ}
    (hrow : ∀ i, ∑ j, Y i j = 1) (hcol : ∀ j, ∑ i, Y i j = 1)
    {r : ℝ} (hr : 0 < r) (hr' : r ≤ 1)
    (hY : IsContraction ((r : ℂ)⁻¹ • (Y - meanProj n))) (X : Matrix n n ℂ) :
    pairing Y X + (1 - r) * nuclearNorm ((1 - meanProj n) * X * (1 - meanProj n)) ≤
      nuclearNorm X := by
  let Q := meanProj n
  let P := 1 - Q
  let W := (r : ℂ)⁻¹ • (Y - Q)
  have hQ : Qᴴ = Q := conjTranspose_meanProj
  have hQQ : Q * Q = Q := meanProj_mul_meanProj
  have hP : Pᴴ = P := by simp only [P, conjTranspose_sub, conjTranspose_one, hQ]
  have hQY : Q * Y = Q := meanProj_mul hcol
  have hYQ : Y * Q = Q := mul_meanProj hrow
  obtain ⟨Z, hZ, hz⟩ := exists_isContraction_trace_eq (P * X * P)
  have hmix : IsContraction (r • W + (1 - r) • Z) := by
    apply isContraction_of_re_trace_le
    intro M
    change pairing (r • W + (1 - r) • Z) M ≤ _
    rw [pairing_add_left, pairing_smul_left, pairing_smul_left]
    calc
      _ ≤ r * nuclearNorm M + (1 - r) * nuclearNorm M :=
        add_le_add (mul_le_mul_of_nonneg_left (pairing_le_of_contraction hY) hr.le)
          (mul_le_mul_of_nonneg_left (pairing_le_of_contraction hZ) (sub_nonneg.mpr hr'))
      _ = _ := by ring
  have hrW : r • W = Y - Q := by
    ext i j
    simp only [W, Matrix.smul_apply, Complex.real_smul, smul_eq_mul]
    have hrc : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
    rw [← mul_assoc, mul_inv_cancel₀ hrc, one_mul]
  have hcenter : P * (Y - Q) * P = Y - Q := by
    simp only [P, Matrix.mul_sub, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_one, hQY, hYQ, hQQ]
    abel
  have hdual : IsContraction (Y + (1 - r) • (P * Z * P)) := by
    have hc := hmix.proj_add hQ hQQ
    change IsContraction (Q + P * (r • W + (1 - r) • Z) * P) at hc
    rw [hrW, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, hcenter] at hc
    convert hc using 1
    abel
  have hpair : pairing (P * Z * P) X = nuclearNorm (P * X * P) := by
    rw [pairing_mul_right, pairing_mul_left, hP, ← Matrix.mul_assoc, pairing, hz, Complex.ofReal_re]
  have h := pairing_le_of_contraction (X := X) hdual
  rwa [pairing_add_left, pairing_smul_left, hpair] at h

example (X : Matrix (Fin 2) (Fin 2) ℂ) :=
  pairing_add_normal_le_nuclearNorm (Y := meanProj (Fin 2)) sum_meanProj
    (fun j => by simp [meanProj])
    (r := 1 / 2) (by norm_num) (by norm_num)
    (by rw [sub_self, smul_zero]; exact isContraction_zero) X

end Transformer.Grokking.FlatSpectrum.Training.Scope
