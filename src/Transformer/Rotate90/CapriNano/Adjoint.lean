module

public import Transformer.Rotate90.CapriNano.Norm

/-!
# Error of the RMSNorm adjoint, dense maps and ReLU gates

`rmsTangent` is its own adjoint: it removes the component along the
normalized vector and divides by the RMS. A dense map is bounded by an
operator bound of its center and a Frobenius radius of its error.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Landscape.Neural

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- The projection that RMSNorm's adjoint applies before dividing by the RMS. -/
noncomputable def centered (y u : ι → ℝ) (i : ι) : ℝ := u i - y i * ((∑ j, y j * u j) / Fintype.card ι)

theorem nrm_centered_le [Nonempty ι] {y : ι → ℝ} (hy : nrm y ≤ Real.sqrt (Fintype.card ι)) (u : ι → ℝ) :
    nrm (centered y u) ≤ nrm u := by
  have hd := card_pos (ι := ι)
  have hy2 : ∑ i, y i ^ 2 ≤ Fintype.card ι := by
    rw [← nrm_sq, ← Real.sq_sqrt hd.le]
    exact pow_le_pow_left₀ (nrm_nonneg y) hy 2
  apply Real.sqrt_le_sqrt
  generalize hc : (∑ j, y j * u j) = c
  have e : ∑ i, centered y u i ^ 2 =
      ∑ i, u i ^ 2 - 2 * (c / Fintype.card ι) * c + (c / Fintype.card ι) ^ 2 * ∑ i, y i ^ 2 := by
    rw [← hc, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [centered]
    ring
  rw [e]
  generalize (Fintype.card ι : ℝ) = d at hd hy2 ⊢
  have h : (c / d) ^ 2 * ∑ i, y i ^ 2 ≤ (c / d) ^ 2 * d := mul_le_mul_of_nonneg_left hy2 (sq_nonneg _)
  have h₂ : (c / d) ^ 2 * d = c / d * c := by field_simp
  have h₃ : 0 ≤ c / d * c := by
    rw [div_mul_eq_mul_div]
    exact div_nonneg (mul_self_nonneg c) hd.le
  linarith

theorem epsilon_pos : (0 : ℝ) < epsilon := by norm_num [epsilon]

theorem centered_sub (y u v : ι → ℝ) (i : ι) :
    centered y u i - centered y v i = centered y (fun j => u j - v j) i := by
  simp only [centered, mul_sub, Finset.sum_sub_distrib]
  ring

/-- A dense map and its transpose have the Euclidean operator bound `c`. -/
structure OpBound (A : ι → κ → ℝ) (c : ℝ) : Prop where
  nonneg : 0 ≤ c
  left : ∀ v : ι → ℝ, nrm (dense A v) ≤ c * nrm v
  right : ∀ u : κ → ℝ, nrm (fun i => ∑ j, A i j * u j) ≤ c * nrm u

/-- The Frobenius norm. -/
noncomputable def frob (A : ι → κ → ℝ) : ℝ := Real.sqrt (∑ i, ∑ j, A i j ^ 2)

theorem frob_nonneg (A : ι → κ → ℝ) : 0 ≤ frob A := Real.sqrt_nonneg _

theorem frob_opBound (A : ι → κ → ℝ) : OpBound A (frob A) := by
  refine ⟨frob_nonneg A, fun v => ?_, fun u => ?_⟩
  · rw [mul_comm]
    apply le_of_sq_le_sq _ (mul_nonneg (nrm_nonneg v) (frob_nonneg A))
    rw [mul_pow, nrm_sq, nrm_sq, frob, Real.sq_sqrt (Finset.sum_nonneg fun i _ => sum_sq_nonneg _),
      Finset.sum_comm, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => Finset.sum_mul_sq_le_sq_mul_sq _ v fun i => A i j
  · apply le_of_sq_le_sq _ (mul_nonneg (frob_nonneg A) (nrm_nonneg u))
    rw [mul_pow, nrm_sq, nrm_sq, frob, Real.sq_sqrt (Finset.sum_nonneg fun i _ => sum_sq_nonneg _),
      Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq _ (fun j => A i j) u

end Transformer.Rotate90.CapriNano
