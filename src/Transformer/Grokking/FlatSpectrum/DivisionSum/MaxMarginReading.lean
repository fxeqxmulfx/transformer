module

public import Transformer.Grokking.FlatSpectrum.Training.MirroredCode
public import Transformer.Grokking.FlatSpectrum.WeightedPhases

/-!
# The margin bounds the readings of a product at the seen cells

Source: `review/flat_spectrum.md`, *Training with cross-entropy* (added), item XE11, for a table
of rank one of which only some cells are seen (added). Let `K = u vᵀ` with `|u_i| = |v_j| = 1`
have `r` rows and `c` columns, so that `‖K‖_S1 = √(r c)` (`nuclearNorm_vecMulVec_unit`). The
weights `a = √c u` and `b = √r v` have `a_i b_j = ‖K‖_S1 K_ij`, and a transport plan with every
row sum `c` and every column sum `r` goes from `|a_i|²` to `|b_j|²` (`transport_scaled`).

Let the answer code be mirrored at the gap `g > 0`, and let `K` show the labels at the seen cells.
There the two neighbours of the answer bound the margin, `μ(X) ≤ g Re (conj K_ij X_ij)`
(`margin_codeProbe_le_mul_re`). So the reading `Re (X_ij / (a_i b_j))` of a product `X`, which is
`Re (conj K_ij X_ij) / ‖K‖_S1` (`reading_scaled`), is at least `μ(X) / (g ‖K‖_S1)`
(`margin_div_le_reading`).

The witness is the `2 × 2` table of ones, with the code `±1`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training
open scoped ComplexConjugate

variable {rows columns : Type*} [Fintype rows] [Fintype columns] [DecidableEq columns]
  {left : rows → ℂ} {right : columns → ℂ}

/-- A rank-one table `u vᵀ` with `|u_i| = |v_j| = 1` has the nuclear norm `√(r c)`, for `r` rows
and `c` columns. -/
lemma nuclearNorm_vecMulVec_unit (left_unit : ∀ row, ‖left row‖ = 1)
    (right_unit : ∀ column, ‖right column‖ = 1) :
    nuclearNorm (vecMulVec left right) =
      √(Fintype.card rows) * √(Fintype.card columns) := by
  simp [nuclearNorm_vecMulVec, left_unit, right_unit]

omit [Fintype rows] [Fintype columns] [DecidableEq columns] in
/-- The reading of an entry `z` against the weights `s u_i` and `t v_j` with `|u_i| = |v_j| = 1`
and `s`, `t` real: `Re (z / (s u_i t v_j)) = Re (conj (u_i v_j) z) / (t s)`. -/
lemma reading_scaled (left_unit : ∀ row, ‖left row‖ = 1)
    (right_unit : ∀ column, ‖right column‖ = 1) (leftScale rightScale : ℝ) (entry : ℂ)
    (row : rows) (column : columns) :
    (((leftScale : ℂ) * left row)⁻¹ * entry * ((rightScale : ℂ) * right column)⁻¹).re =
      (conj (vecMulVec left right row column) * entry).re / (rightScale * leftScale) := by
  have value : ((leftScale : ℂ) * left row)⁻¹ * entry * ((rightScale : ℂ) * right column)⁻¹ =
      ((rightScale * leftScale)⁻¹ : ℝ) * (conj (vecMulVec left right row column) * entry) := by
    rw [mul_inv, mul_inv, Complex.inv_eq_conj (left_unit row),
      Complex.inv_eq_conj (right_unit column), vecMulVec_apply, map_mul]
    push_cast
    rw [mul_inv]
    ring
  rw [value, Complex.re_ofReal_mul, inv_mul_eq_div]

/-- A rank-one table `u vᵀ` with `|u_i| = |v_j| = 1`, a row and a column has a positive norm. -/
lemma nuclearNorm_vecMulVec_unit_pos [Nonempty rows] [Nonempty columns]
    (left_unit : ∀ row, ‖left row‖ = 1) (right_unit : ∀ column, ‖right column‖ = 1) :
    0 < nuclearNorm (vecMulVec left right) := by
  rw [nuclearNorm_vecMulVec_unit left_unit right_unit]
  positivity

omit [Fintype rows] [DecidableEq columns] in
/-- The weights `√c u_i` with `|u_i| = 1` and `c > 0` are not zero. -/
lemma scaled_ne_zero [Nonempty columns] (left_unit : ∀ row, ‖left row‖ = 1) (row : rows) :
    ((√(Fintype.card columns) : ℝ) : ℂ) * left row ≠ 0 :=
  mul_ne_zero (Complex.ofReal_ne_zero.mpr (by positivity))
    (norm_ne_zero_iff.mp (by rw [left_unit]; exact one_ne_zero))

omit [DecidableEq columns] in
/-- A plan with every row sum `c` and every column sum `r` goes from `|√c u_i|²` to
`|√r v_j|²`. -/
lemma transport_scaled (left_unit : ∀ row, ‖left row‖ = 1)
    (right_unit : ∀ column, ‖right column‖ = 1) {seen : Set (rows × columns)}
    {plan : rows → columns → ℝ}
    (transport : IsTransportPlan seen (fun _ => (Fintype.card columns : ℝ))
      (fun _ => (Fintype.card rows : ℝ)) plan) :
    IsTransportPlan seen (fun row => ‖((√(Fintype.card columns) : ℝ) : ℂ) * left row‖ ^ 2)
      (fun column => ‖((√(Fintype.card rows) : ℝ) : ℂ) * right column‖ ^ 2) plan := by
  simpa [left_unit, right_unit, mul_pow, Real.sq_sqrt] using transport

variable [DecidableEq rows] {samples classes : Type*} [Fintype samples] [Fintype classes]
  {code : classes → ℂ} {cell : samples → rows × columns} {label : samples → classes}
  {gapSize : ℝ}

/-- At a seen cell the reading against the weights `√c u` and `√r v` is at least
`μ(X) / (g ‖K‖_S1)`, for a code mirrored at the gap `g > 0` and a table `K = u vᵀ` with
`|u_i| = |v_j| = 1` that shows the labels. -/
lemma margin_div_le_reading (mirrored : IsMirroredCode code gapSize) (gap_pos : 0 < gapSize)
    (left_unit : ∀ row, ‖left row‖ = 1) (right_unit : ∀ column, ‖right column‖ = 1)
    (shows : ∀ sample,
      vecMulVec left right (cell sample).1 (cell sample).2 = code (label sample))
    (X : Matrix rows columns ℂ) {position : rows × columns} (inside : position ∈ Set.range cell) :
    margin (codeProbe code cell) label X /
        (gapSize * nuclearNorm (vecMulVec left right)) ≤
      (((√(Fintype.card columns) : ℝ) * left position.1)⁻¹ * X position.1 position.2 *
        ((√(Fintype.card rows) : ℝ) * right position.2)⁻¹).re := by
  obtain ⟨sample, rfl⟩ := inside
  have bound := margin_codeProbe_le_mul_re (cell := cell) (y := label) mirrored X sample
  rw [reading_scaled left_unit right_unit, shows, nuclearNorm_vecMulVec_unit left_unit right_unit,
    ← div_div]
  exact div_le_div_of_nonneg_right ((div_le_iff₀' gap_pos).mpr bound) (by positivity)

/-! The witness: the `2 × 2` table of ones, whose cells all show the codeword `1` of the code
`±1`. -/

example := nuclearNorm_vecMulVec_unit (left := fun _ : Fin 2 => 1)
  (right := fun _ : Fin 2 => 1) (by simp) (by simp)

example := nuclearNorm_vecMulVec_unit_pos (left := fun _ : Fin 2 => 1)
  (right := fun _ : Fin 2 => 1) (by simp) (by simp)

example := scaled_ne_zero (columns := Fin 2) (left := fun _ : Fin 2 => 1) (by simp) 0

example := reading_scaled (left := fun _ : Fin 2 => 1) (right := fun _ : Fin 2 => 1) (by simp)
  (by simp) 2 3 1 0 0

example := transport_scaled (left := fun _ : Fin 2 => 1) (right := fun _ : Fin 2 => 1) (by simp)
  (by simp) (isTransportPlan_perm (ι := Fin 2) (Ω := Set.univ) (σ := 1) (fun _ => Set.mem_univ _)
    (w := fun _ => (Fintype.card (Fin 2) : ℝ)) fun _ => Nat.cast_nonneg _)

example (X : Matrix (Fin 2) (Fin 2) ℂ) := margin_div_le_reading (cell := id)
  (label := fun _ => true) (left := fun _ => 1) (right := fun _ => 1) isMirroredCode_signCode
  two_pos (by simp) (by simp) (fun _ => by simp [signCode, vecMulVec_apply]) X
  (position := (0, 1)) (Set.mem_range_self (0, 1))

end Transformer.Grokking.FlatSpectrum.DivisionSum
