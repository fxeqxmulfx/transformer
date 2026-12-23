module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature
public import Transformer.Grokking.FlatSpectrum.Training.Recovery

/-!
# How far a limit of AdamW is from a critical point of weight decay

Source: `review/flat_spectrum.md`, items WD1, WD10, WD17 and WD20. With weight decay of strength
`ρ = ε decay` the critical points `(U, V)` have `G V = -ρ U` and `Gᴴ U = -ρ V` for the gradient `G` of
the loss at `U Vᴴ` (WD1). At a limit of AdamW every coordinate has
`g = -ρ θ / (1 - decay |θ|) = -ρ (θ + θ · decay |θ| / (1 - decay |θ|))`, so

`G V = -ρ (U + R U)` and `Gᴴ U = -ρ (V + R V)`

with the residual `R` of `penaltyResidual` (`blocks_eq_of_limit`). Where
`decay |θ| ≤ 1/2`, the residual of a coordinate is at most `2 decay θ²`, so
`‖R U‖² + ‖R V‖² ≤ 4 decay² (‖U‖² + ‖V‖²)²` (`frobeniusSq_penaltyResidual_le`).

The largest value of `‖G y‖` over unit vectors is attained (`exists_largest_image`); it bounds
`-⟨G, K⟩` by its product with `‖K‖_S1` (`neg_pairing_le_of_image_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}
  {eps decay : ℝ}

/-- The excess `θ · decay |θ| / (1 - decay |θ|)` of the slope of the penalty, divided by `decay`, over
that of weight decay. -/
noncomputable def coordinateResidual (decay coordinate : ℝ) : ℝ :=
  coordinate * (decay * |coordinate|) / (1 - decay * |coordinate|)

/-- The residuals of the real and imaginary parts of the entries of a matrix. -/
noncomputable def penaltyResidual (decay : ℝ) (A : Matrix m k ℂ) : Matrix m k ℂ :=
  of fun row column =>
    ⟨coordinateResidual decay (A row column).re, coordinateResidual decay (A row column).im⟩

/-- The gradient of a coordinate at a limit of AdamW. -/
lemma slope_eq_of_limit (eps_pos : 0 < eps) (decay_pos : 0 < decay) {slope coordinate : ℝ}
    (limit : decay * coordinate = -(slope / (|slope| + eps))) :
    slope = -(eps * decay) * (coordinate + coordinateResidual decay coordinate) := by
  obtain ⟨inside, critical⟩ := (decay_mul_eq_iff decay_pos eps_pos).1 limit
  have room : 1 - decay * |coordinate| ≠ 0 := by linarith
  rw [coordinateResidual]
  field_simp at critical ⊢
  linarith

omit [Fintype m] [Fintype n] [Fintype k] in
/-- **The equations of a limit of AdamW on the factors** (`review/flat_spectrum.md`, items WD1 and
WD20): if `decay · θ = -g / (|g| + ε)` in every coordinate, the two blocks `G V` and `Gᴴ U` of the
gradient are `-ε decay (U + R U)` and `-ε decay (V + R V)`. -/
theorem blocks_eq_of_limit (eps_pos : 0 < eps) (decay_pos : 0 < decay) {U first : Matrix m k ℂ}
    {V second : Matrix n k ℂ} (limit : ∀ q, decay * pairCoords U V q =
      -(pairCoords first second q / (|pairCoords first second q| + eps))) :
    first = (-(eps * decay)) • (U + penaltyResidual decay U) ∧
      second = (-(eps * decay)) • (V + penaltyResidual decay V) := by
  constructor <;> ext row column
  · have real := slope_eq_of_limit eps_pos decay_pos (limit (Sum.inl (row, column), false))
    have imaginary := slope_eq_of_limit eps_pos decay_pos (limit (Sum.inl (row, column), true))
    simp only [pairCoords, reIm, Sum.elim_inl, Bool.cond_false, Bool.cond_true] at real imaginary
    refine Complex.ext (real.trans ?_) (imaginary.trans ?_) <;>
      simp [penaltyResidual, Matrix.smul_apply, Matrix.add_apply] <;> ring
  · have real := slope_eq_of_limit eps_pos decay_pos (limit (Sum.inr (row, column), false))
    have imaginary := slope_eq_of_limit eps_pos decay_pos (limit (Sum.inr (row, column), true))
    simp only [pairCoords, reIm, Sum.elim_inr, Bool.cond_false, Bool.cond_true] at real imaginary
    refine Complex.ext (real.trans ?_) (imaginary.trans ?_) <;>
      simp [penaltyResidual, Matrix.smul_apply, Matrix.add_apply] <;> ring

/-- The residual of a coordinate with `decay |θ| ≤ 1/2` is at most `2 decay θ²`. -/
lemma sq_coordinateResidual_le {coordinate : ℝ} (inside : decay * |coordinate| ≤ 1 / 2) :
    coordinateResidual decay coordinate ^ 2 ≤ 4 * decay ^ 2 * (coordinate ^ 2) ^ 2 := by
  have room : 1 / 2 ≤ 1 - decay * |coordinate| := by linarith
  have inverse : (1 - decay * |coordinate|)⁻¹ ≤ 2 := by
    rw [inv_le_comm₀ (by linarith) two_pos]
    linarith
  have inverse_nonneg : 0 ≤ (1 - decay * |coordinate|)⁻¹ := inv_nonneg.2 (by linarith)
  have square : (1 - decay * |coordinate|)⁻¹ ^ 2 ≤ 4 := by nlinarith
  rw [coordinateResidual, div_eq_mul_inv, mul_pow, mul_pow, mul_pow, sq_abs]
  nlinarith [mul_le_mul_of_nonneg_left square
    (by positivity : 0 ≤ coordinate ^ 2 * (decay ^ 2 * coordinate ^ 2))]

/-- **The residuals are quadratic in the factors**: `‖R U‖² + ‖R V‖² ≤ 4 decay² (‖U‖² + ‖V‖²)²`
where `decay |θ| ≤ 1/2`. -/
theorem frobeniusSq_penaltyResidual_le {U : Matrix m k ℂ}
    {V : Matrix n k ℂ} (inside : ∀ q, decay * |pairCoords U V q| ≤ 1 / 2) :
    frobeniusSq (penaltyResidual decay U) + frobeniusSq (penaltyResidual decay V) ≤
      4 * decay ^ 2 * (frobeniusSq U + frobeniusSq V) ^ 2 := by
  have squares {left : Matrix m k ℂ} {right : Matrix n k ℂ} :
      ∑ q, pairCoords left right q ^ 2 = frobeniusSq left + frobeniusSq right := by
    simp_rw [sq]
    rw [sum_pairCoords_mul, pairing_self, pairing_self]
  have residual (q : (m × k ⊕ n × k) × Bool) :
      pairCoords (penaltyResidual decay U) (penaltyResidual decay V) q =
        coordinateResidual decay (pairCoords U V q) := by
    rcases q with ⟨entry | entry, _ | _⟩ <;> rfl
  rw [← squares, ← squares]
  calc ∑ q, pairCoords (penaltyResidual decay U) (penaltyResidual decay V) q ^ 2
      ≤ ∑ q, 4 * decay ^ 2 * (pairCoords U V q ^ 2) ^ 2 := Finset.sum_le_sum fun q _ => by
        rw [residual]
        exact sq_coordinateResidual_le (inside q)
    _ = 4 * decay ^ 2 * ∑ q, (pairCoords U V q ^ 2) ^ 2 := by rw [Finset.mul_sum]
    _ ≤ 4 * decay ^ 2 * (∑ q, pairCoords U V q ^ 2) ^ 2 :=
        mul_le_mul_of_nonneg_left (Finset.sum_sq_le_sq_sum_of_nonneg fun q _ => sq_nonneg _)
          (by positivity)

/-- **The largest image of a unit vector is attained**: some `y` with `‖y‖ = 1` has
`‖G x‖² ≤ ‖G y‖² ‖x‖²` for every vector `x`. -/
theorem exists_largest_image [Nonempty n] (slope : Matrix m n ℂ) :
    ∃ y : Matrix n Unit ℂ, frobeniusSq y = 1 ∧ ∀ x : Matrix n Unit ℂ,
      frobeniusSq (slope * x) ≤ frobeniusSq (slope * y) * frobeniusSq x := by
  classical
  have compact : IsCompact {y : Matrix n Unit ℂ | frobeniusSq y = 1} := by
    refine (isCompact_setOf_norm_apply_le (m := n) (n := Unit) 1).of_isClosed_subset
      (isClosed_eq continuous_frobeniusSq continuous_const) fun y unit row column => ?_
    have entry : ‖y row column‖ ^ 2 ≤ 1 := by
      rw [← show frobeniusSq y = 1 from unit, frobeniusSq]
      exact (Finset.single_le_sum (f := fun j => ‖y row j‖ ^ 2) (fun _ _ => sq_nonneg _)
        (Finset.mem_univ column)).trans (Finset.single_le_sum
          (f := fun i => ∑ j, ‖y i j‖ ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
          (Finset.mem_univ row))
    exact (sq_le_one_iff₀ (norm_nonneg _)).1 entry
  have nonempty : {y : Matrix n Unit ℂ | frobeniusSq y = 1}.Nonempty := by
    obtain ⟨some⟩ := ‹Nonempty n›
    refine ⟨of fun row _ => if row = some then 1 else 0, ?_⟩
    rw [Set.mem_ofPred_eq, frobeniusSq, Finset.sum_eq_single some] <;> simp +contextual
  obtain ⟨y, unit, largest⟩ := compact.exists_isMaxOn nonempty (continuous_frobeniusSq.comp
    (continuous_const.matrix_mul continuous_id)).continuousOn (f := fun x => frobeniusSq (slope * x))
  refine ⟨y, unit, fun x => ?_⟩
  rcases (frobeniusSq_nonneg x).eq_or_lt with zero | positive
  · rw [eq_zero_of_frobeniusSq_eq_zero zero.symm]
    simp [frobeniusSq]
  · have scaled : frobeniusSq ((√(frobeniusSq x))⁻¹ • x) = 1 := by
      rw [frobeniusSq_smul, inv_pow, Real.sq_sqrt positive.le, inv_mul_cancel₀ positive.ne']
    have below := isMaxOn_iff.1 largest _ scaled
    rw [Matrix.mul_smul, frobeniusSq_smul, inv_pow, Real.sq_sqrt positive.le,
      inv_mul_le_iff₀ positive, mul_comm] at below
    exact below

/-- The squared entries of a matrix, column by column. -/
lemma frobeniusSq_eq_sum_columns (C : Matrix m k ℂ) :
    frobeniusSq C = ∑ index, frobeniusSq (of fun i (_ : Unit) => C i index) := by
  simp only [frobeniusSq, of_apply, Finset.univ_unique, Finset.sum_singleton]
  exact Finset.sum_comm

/-- **The largest image bounds the pairing with every matrix** by its product with the nuclear
norm, through the optimal factorization of Lemma 1. -/
theorem neg_pairing_le_of_image_le [DecidableEq n] {slope : Matrix m n ℂ} {size : ℝ}
    (size_nonneg : 0 ≤ size)
    (image : ∀ x : Matrix n Unit ℂ, frobeniusSq (slope * x) ≤ size ^ 2 * frobeniusSq x)
    (K : Matrix m n ℂ) : -pairing slope K ≤ size * nuclearNorm K := by
  obtain ⟨width, A, B, rfl, optimal⟩ := (nuclearNorm_isLeast K).1
  have wide : frobeniusSq (slope * B) ≤ size ^ 2 * frobeniusSq B := by
    rw [frobeniusSq_eq_sum_columns (slope * B), frobeniusSq_eq_sum_columns B, Finset.mul_sum]
    exact Finset.sum_le_sum fun index _ => image (of fun i _ => B i index)
  have product := abs_le_of_sq_le_sq' (a := pairing (slope * B) A)
    (b := size * ((frobeniusSq A + frobeniusSq B) / 2)) (by
      have average : frobeniusSq A * frobeniusSq B ≤ ((frobeniusSq A + frobeniusSq B) / 2) ^ 2 := by
        nlinarith [sq_nonneg (frobeniusSq A - frobeniusSq B)]
      calc pairing (slope * B) A ^ 2 ≤ frobeniusSq (slope * B) * frobeniusSq A := pairing_sq_le _ _
        _ ≤ size ^ 2 * frobeniusSq B * frobeniusSq A :=
            mul_le_mul_of_nonneg_right wide (frobeniusSq_nonneg A)
        _ = size ^ 2 * (frobeniusSq A * frobeniusSq B) := by ring
        _ ≤ size ^ 2 * ((frobeniusSq A + frobeniusSq B) / 2) ^ 2 :=
            mul_le_mul_of_nonneg_left average (sq_nonneg _)
        _ = (size * ((frobeniusSq A + frobeniusSq B) / 2)) ^ 2 := by ring)
    (mul_nonneg size_nonneg (div_nonneg (add_nonneg (frobeniusSq_nonneg A) (frobeniusSq_nonneg B))
      zero_le_two))
  rw [pairing_mul_right] at product
  rw [optimal]
  linarith [product.1]

/-! The witnesses: `1 × 1` factors at zero and the gradient `-1`. -/

example := blocks_eq_of_limit (eps := 1) (decay := 1) one_pos one_pos
  (U := (0 : Matrix (Fin 1) (Fin 1) ℂ)) (V := (0 : Matrix (Fin 1) (Fin 1) ℂ)) (first := 0)
  (second := 0) (by simp [pairCoords, reIm])

example := frobeniusSq_penaltyResidual_le (decay := 1) (U := (0 : Matrix (Fin 1) (Fin 1) ℂ))
  (V := (0 : Matrix (Fin 1) (Fin 1) ℂ)) (by simp [pairCoords, reIm])

example := exists_largest_image (-1 : Matrix (Fin 1) (Fin 1) ℂ)

example := neg_pairing_le_of_image_le (slope := (-1 : Matrix (Fin 1) (Fin 1) ℂ)) zero_le_one
  (fun x => by simp [frobeniusSq]) 1

end Transformer.Grokking.Protocol.AdamConvergence
