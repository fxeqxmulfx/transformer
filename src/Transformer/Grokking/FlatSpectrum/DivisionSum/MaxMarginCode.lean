module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMarginRankOne
public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMarginReading
public import Transformer.Grokking.FlatSpectrum.Training.UnitBall

/-!
# A connected transport plan replaces the unseen cells in the largest margin

Source: `review/flat_spectrum.md`, *Training with cross-entropy* (added), item XE11, which finds
the products of largest margin when every cell is seen (`Training/MirroredUnique.lean`). Here only
some cells are seen, and the table is of rank one (added). Let `K = u vᵀ` with
`|u_i| = |v_j| = 1` have `r` rows and `c` columns. Let the answer code be mirrored at the gap
`g > 0`, let `K` show the labels at the seen cells, and let the seen cells carry a transport plan
`T` with every row sum `c` and every column sum `r`.

* The plan has the total mass `r c = ‖K‖_S1²`, and every reading at a seen cell is at least
  `μ(X) / (g ‖K‖_S1)` (`margin_div_le_reading`). So the dual certificate
  `sum_plan_mul_reading_le_nuclearNorm` gives `μ(X) ‖K‖_S1 ≤ g ‖X‖_S1`
  (`margin_mul_nuclearNorm_le_of_transport`), and the largest margin is `g / ‖K‖_S1`
  (`maxMargin_eq_of_transport`), that of `K / ‖K‖_S1` (`margin_inv_smul_eq_maxMargin`).
* If the seen cells connect the rows with the columns, a product `Z` of the unit ball with this
  margin has every reading at least `1 / ‖K‖_S1²`, and `eq_smul_vecMulVec_of_le_reading` leaves
  only `Z = K / ‖K‖_S1` (`eq_inv_smul_of_margin_eq_maxMargin`).

The witness is the `2 × 2` table of ones with the cell `(1, 0)` unseen, read with the code `±1`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

section Code

variable {rows columns samples classes : Type*} [Fintype rows] [Fintype columns]
  [DecidableEq rows] [DecidableEq columns] [Fintype samples] [Fintype classes]
  [Nonempty samples] [Nontrivial classes] {left : rows → ℂ} {right : columns → ℂ}
  {code : classes → ℂ} {cell : samples → rows × columns} {label : samples → classes}
  {plan : rows → columns → ℝ} {gapSize : ℝ}

variable (mirrored : IsMirroredCode code gapSize) (gap_pos : 0 < gapSize)
  (left_unit : ∀ row, ‖left row‖ = 1) (right_unit : ∀ column, ‖right column‖ = 1)
  (shows : ∀ sample, vecMulVec left right (cell sample).1 (cell sample).2 = code (label sample))
  (transport : IsTransportPlan (Set.range cell) (fun _ => (Fintype.card columns : ℝ))
    (fun _ => (Fintype.card rows : ℝ)) plan)

include mirrored gap_pos left_unit right_unit shows transport

omit [Nontrivial classes] in
/-- **A transport plan on the seen cells bounds the margin by the norm**
(`review/flat_spectrum.md`, item XE11, for a rank-one table with unseen cells):
`μ(X) ‖K‖_S1 ≤ g ‖X‖_S1` for every product `X`. -/
theorem margin_mul_nuclearNorm_le_of_transport (X : Matrix rows columns ℂ) :
    margin (codeProbe code cell) label X * nuclearNorm (vecMulVec left right) ≤
      gapSize * nuclearNorm X := by
  have : Nonempty rows := ‹Nonempty samples›.map fun sample => (cell sample).1
  have : Nonempty columns := ‹Nonempty samples›.map fun sample => (cell sample).2
  have norm_pos := nuclearNorm_vecMulVec_unit_pos left_unit right_unit
  have norm_sq : nuclearNorm (vecMulVec left right) ^ 2 =
      Fintype.card rows * Fintype.card columns := by
    rw [nuclearNorm_vecMulVec_unit left_unit right_unit, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _),
      Real.sq_sqrt (Nat.cast_nonneg _)]
  set size := nuclearNorm (vecMulVec left right)
  set bound := margin (codeProbe code cell) label X / (gapSize * size) with bound_def
  have total : ∑ row, ∑ column, plan row column * bound = size ^ 2 * bound := by
    simp only [← sum_mul, transport.2.2.1, sum_const, card_univ, nsmul_eq_mul, norm_sq]
  have below : ∑ row, ∑ column, plan row column * bound ≤ nuclearNorm X := by
    refine le_trans (sum_le_sum fun row _ => sum_le_sum fun column _ => ?_)
      (sum_plan_mul_reading_le_nuclearNorm (scaled_ne_zero (columns := columns) left_unit)
        (scaled_ne_zero (columns := rows) right_unit)
        (transport_scaled left_unit right_unit transport) X)
    by_cases inside : (row, column) ∈ Set.range cell
    · exact mul_le_mul_of_nonneg_left (margin_div_le_reading mirrored gap_pos left_unit right_unit
        shows X inside) (transport.1 row column)
    · rw [transport.2.1 row column inside, zero_mul, zero_mul]
  rw [total, bound_def] at below
  calc margin (codeProbe code cell) label X * size
      = gapSize * (size ^ 2 * (margin (codeProbe code cell) label X / (gapSize * size))) := by
        field_simp
    _ ≤ gapSize * nuclearNorm X := mul_le_mul_of_nonneg_left below gap_pos.le

/-- **The largest margin with a transport plan on the seen cells is that of the table**
(`review/flat_spectrum.md`, item XE11, for a rank-one table with unseen cells):
`μ* = g / ‖K‖_S1`. -/
theorem maxMargin_eq_of_transport : maxMargin (codeProbe code cell) label =
    gapSize / nuclearNorm (vecMulVec left right) := by
  have : Nonempty rows := ‹Nonempty samples›.map fun sample => (cell sample).1
  have : Nonempty columns := ‹Nonempty samples›.map fun sample => (cell sample).2
  have norm_pos := nuclearNorm_vecMulVec_unit_pos left_unit right_unit
  refine le_antisymm (csSup_le ⟨_, ⟨0, nuclearNorm_zero.trans_le zero_le_one, rfl⟩⟩ ?_) ?_
  · rintro _ ⟨X, norm_le, rfl⟩
    rw [le_div_iff₀ norm_pos]
    exact (margin_mul_nuclearNorm_le_of_transport mirrored gap_pos left_unit right_unit shows
      transport X).trans (mul_le_of_le_one_right gap_pos.le norm_le)
  · rw [← margin_codeProbe_eq (cell := cell) (y := label) mirrored shows]
    exact margin_div_le_maxMargin _

/-- The normalized table has the largest margin: `μ(K / ‖K‖_S1) = μ*`. -/
theorem margin_inv_smul_eq_maxMargin :
    margin (codeProbe code cell) label ((nuclearNorm (vecMulVec left right))⁻¹ •
      vecMulVec left right) = maxMargin (codeProbe code cell) label := by
  rw [margin_inv_smul, margin_codeProbe_eq mirrored shows,
    maxMargin_eq_of_transport mirrored gap_pos left_unit right_unit shows transport]

/-- **On connected cells with a transport plan the normalized table is the only product of
largest margin** (`review/flat_spectrum.md`, item XE11, for a rank-one table with unseen cells):
a product with `‖Z‖_S1 ≤ 1` and `μ(Z) = μ*` is `K / ‖K‖_S1`. -/
theorem eq_inv_smul_of_margin_eq_maxMargin (connected : (patternGraph (Set.range cell)).Connected)
    {Z : Matrix rows columns ℂ} (norm_le : nuclearNorm Z ≤ 1)
    (largest : margin (codeProbe code cell) label Z = maxMargin (codeProbe code cell) label) :
    Z = (nuclearNorm (vecMulVec left right))⁻¹ • vecMulVec left right := by
  have : Nonempty rows := ‹Nonempty samples›.map fun sample => (cell sample).1
  have : Nonempty columns := ‹Nonempty samples›.map fun sample => (cell sample).2
  have norm_pos := nuclearNorm_vecMulVec_unit_pos left_unit right_unit
  have norm_value := nuclearNorm_vecMulVec_unit left_unit right_unit
  rw [maxMargin_eq_of_transport mirrored gap_pos left_unit right_unit shows transport] at largest
  have reading := fun position (inside : position ∈ Set.range cell) => margin_div_le_reading
    mirrored gap_pos left_unit right_unit shows Z inside
  set size := nuclearNorm (vecMulVec left right)
  have level_value : gapSize / size / (gapSize * size) = (size ^ 2)⁻¹ := by field_simp
  rw [largest, level_value] at reading
  have norm_sq : ∑ row, ‖((√(Fintype.card columns) : ℝ) : ℂ) * left row‖ ^ 2 = size ^ 2 := by
    simp [left_unit, mul_pow, Real.sq_sqrt, norm_value]
  rw [eq_smul_vecMulVec_of_le_reading (scaled_ne_zero (columns := columns) left_unit)
    (scaled_ne_zero (columns := rows) right_unit)
    (transport_scaled left_unit right_unit transport) connected reading (by
      rw [norm_sq, inv_mul_cancel₀ (pow_ne_zero 2 norm_pos.ne')]
      exact norm_le)]
  ext row column
  have scales : ((√(Fintype.card columns) : ℝ) : ℂ) * ((√(Fintype.card rows) : ℝ) : ℂ) =
      ((size : ℝ) : ℂ) := by
    rw [norm_value, ← Complex.ofReal_mul, mul_comm]
  have size_ne : ((size : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr norm_pos.ne'
  simp only [Matrix.smul_apply, vecMulVec_apply, Complex.real_smul]
  rw [mul_mul_mul_comm, scales]
  push_cast
  field_simp

end Code

/-! The witness: the `2 × 2` table of ones without the cell `(1, 0)`, read with the code `±1`. The
plan puts the mass `2` on both diagonal cells. -/

/-- The cell `(0, 0)` is seen. -/
lemma nonempty_threeCells : Nonempty {cell : Fin 2 × Fin 2 // cell ≠ (1, 0)} :=
  ⟨⟨(0, 0), by simp⟩⟩

/-- The mass `2` on both diagonal cells is a plan on the cells other than `(1, 0)`. -/
lemma isTransportPlan_diagonal : IsTransportPlan
    (Set.range (Subtype.val : {cell : Fin 2 × Fin 2 // cell ≠ (1, 0)} → Fin 2 × Fin 2))
    (fun _ => (Fintype.card (Fin 2) : ℝ)) (fun _ => (Fintype.card (Fin 2) : ℝ))
    fun row column => if column = (1 : Equiv.Perm (Fin 2)) row then (Fintype.card (Fin 2) : ℝ)
      else 0 :=
  isTransportPlan_perm (by simp) (w := fun _ => (Fintype.card (Fin 2) : ℝ))
    fun _ => Nat.cast_nonneg _

example (X : Matrix (Fin 2) (Fin 2) ℂ) :=
  have := nonempty_threeCells
  margin_mul_nuclearNorm_le_of_transport (label := fun _ => true) (left := fun _ => 1)
    (right := fun _ => 1) isMirroredCode_signCode two_pos (by simp) (by simp)
    (fun _ => by simp [signCode, vecMulVec_apply]) isTransportPlan_diagonal X

example :=
  have := nonempty_threeCells
  maxMargin_eq_of_transport (label := fun _ => true) (left := fun _ => 1)
    (right := fun _ => 1) isMirroredCode_signCode two_pos (by simp) (by simp)
    (fun _ => by simp [signCode, vecMulVec_apply]) isTransportPlan_diagonal

/-- The normalized table of ones is in the unit ball and has the largest margin, so the uniqueness
applies to it. -/
example :=
  have := nonempty_threeCells
  have shows : ∀ sample : {cell : Fin 2 × Fin 2 // cell ≠ (1, 0)},
      vecMulVec (fun _ : Fin 2 => (1 : ℂ)) (fun _ : Fin 2 => 1) sample.1.1 sample.1.2 =
        signCode true := fun _ => by simp [signCode, vecMulVec_apply]
  eq_inv_smul_of_margin_eq_maxMargin isMirroredCode_signCode two_pos (by simp) (by simp) shows
    isTransportPlan_diagonal
    (by rw [Subtype.range_coe_subtype]; exact (rigid_iff_connected _).mp rigid_ne_one_zero)
    (nuclearNorm_inv_smul_le _)
    (margin_inv_smul_eq_maxMargin isMirroredCode_signCode two_pos (by simp) (by simp) shows
      isTransportPlan_diagonal)

end Transformer.Grokking.FlatSpectrum.DivisionSum
