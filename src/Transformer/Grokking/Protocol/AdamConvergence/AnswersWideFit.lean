module

public import Transformer.Grokking.FlatSpectrum.WeightedPhases
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWide
public import Transformer.Grokking.Protocol.AdamConvergence.Factors

/-!
# In a wide model the limits of AdamW fit the seen cells

Source: `review/flat_spectrum.md`, items WD7, WD10, WD18 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The theorems are not there.

What `neg_pairing_le_of_wide` gives for the squared loss, with `wideSlope` as defined there:

* every seen entry of the product is within `wideSlope` of the table (`norm_sub_le_of_wide`),
  because the gradient is the error on the seen cells;
* the product nearly minimizes `loss + ε decay ‖·‖_S1` over all matrices, with `wideSlope` in the
  place of `ε decay` on the other side (`fitLoss_add_nuclearNorm_le_of_wide`);
* `wideSlope ≤ ε decay (1 + near)` for every `near > 0` once the width is large, whatever the decay
  and `ε` are (`exists_room_wideSlope_le`). The width that this takes grows with `decay³ / ε`.

The first says nothing about cells that were not seen. The second does, for tables that the
objective determines (`FlatSpectrum.DivisionSum.AdamWideHidden`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {eps decay energy share margin : ℝ}

/-- **The excess over `ε decay` vanishes with the width.** For every `near > 0` some `share` and
`margin` and every large enough `room` have `wideSlope ≤ ε decay (1 + near)`, whatever the ratio of
the decay to `ε` is. -/
theorem exists_room_wideSlope_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (energy_nonneg : 0 ≤ energy) {near : ℝ} (near_pos : 0 < near) :
    ∃ share > 0, ∃ margin > 0, ∃ least : ℝ, 0 < least ∧ ∀ room, least ≤ room →
      wideSlope eps decay energy share margin room ≤ eps * decay * (1 + near) := by
  have strength_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  set excess := (1 + 1 / (near / 3)) *
    (decay ^ 3 * energy ^ 2 / eps + 2 * decay ^ 2 * energy) with excess_def
  have excess_nonneg : 0 ≤ excess := by positivity
  refine ⟨near / 3, by positivity, eps * decay * (near / 3), by positivity,
    (excess + 1) / (eps * decay * (near / 3)), by positivity, fun room large => ?_⟩
  have room_pos : 0 < room := lt_of_lt_of_le (by positivity) large
  have small : excess / room ≤ eps * decay * (near / 3) := by
    rw [div_le_iff₀ room_pos]
    rw [div_le_iff₀ (by positivity)] at large
    linarith
  rw [wideSlope, ← excess_def]
  linarith

/-- **No bad second-order limit in a wide model** (`review/flat_spectrum.md`, items WD10 and WD18),
for the squared loss and whatever the ratio of the decay to `ε` is: under the hypotheses of
`neg_pairing_le_of_wide`, `X = U Vᴴ` has
`½ ‖X - K‖²_Ω + ε decay ‖X‖_S1 ≤ ½ ‖other - K‖²_Ω + wideSlope ‖other‖_S1` for every matrix `other`.
-/
theorem fitLoss_add_nuclearNorm_le_of_wide (Ω : Set (m × n)) (K : Matrix m n ℂ)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (share_pos : 0 < share)
    (wide : Fintype.card m + Fintype.card n < Fintype.card k)
    (rows : ∀ row, (∑ column, ‖K row column‖ ^ 2) / 4 ≤ energy)
    (columns : ∀ column, (∑ row, ‖K row column‖ ^ 2) / 4 ≤ energy)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - K)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps)))
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    (other : Matrix m n ℂ) :
    fitLoss Ω K (U * Vᴴ) + eps * decay * nuclearNorm (U * Vᴴ) ≤
      fitLoss Ω K other + wideSlope eps decay energy share margin
        ((Fintype.card k : ℝ) - Fintype.card m - Fintype.card n) * nuclearNorm other := by
  have dual := neg_pairing_le_of_wide Ω K eps_pos decay_pos share_pos wide rows columns limit curved
    other
  have primal := mul_nuclearNorm_le_of_tendsto_adamRun (h := ⟨1, 0, 0, 0, eps, decay⟩)
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ decay_pos (continuous_mask_sub Ω K)
    (tendsto_adamRun_of_decay_mul_eq (h := ⟨1, 0, 0, 0, eps, decay⟩)
      ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ limit)
  have tangent := fitLoss_first_order Ω K (U * Vᴴ) other
  rw [pairing_sub_right] at tangent
  dsimp only at primal
  linarith

/-- **In a wide model every seen entry of a second-order limit is within `wideSlope` of the table**,
under the hypotheses of `neg_pairing_le_of_wide`. It says nothing about the entries outside `Ω`. -/
theorem norm_sub_le_of_wide (Ω : Set (m × n)) (K : Matrix m n ℂ)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (share_pos : 0 < share)
    (wide : Fintype.card m + Fintype.card n < Fintype.card k)
    (rows : ∀ row, (∑ column, ‖K row column‖ ^ 2) / 4 ≤ energy)
    (columns : ∀ column, (∑ row, ‖K row column‖ ^ 2) / 4 ≤ energy)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - K)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps)))
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    {cell : m × n} (seen : cell ∈ Ω) :
    ‖(U * Vᴴ) cell.1 cell.2 - K cell.1 cell.2‖ ≤ wideSlope eps decay energy share margin
      ((Fintype.card k : ℝ) - Fintype.card m - Fintype.card n) := by
  classical
  obtain ⟨row, column⟩ := cell
  obtain ⟨error, error_def⟩ : ∃ error, error = (U * Vᴴ) row column - K row column := ⟨_, rfl⟩
  obtain ⟨phase, phase_unit, aligned⟩ : ∃ phase : ℂ, ‖phase‖ = 1 ∧
      (star error * phase).re = -‖error‖ := by
    rcases eq_or_ne error 0 with zero | nonzero
    · exact ⟨1, norm_one, by simp [zero]⟩
    · have size_ne : (‖error‖ : ℂ) ≠ 0 := by exact_mod_cast (norm_pos_iff.2 nonzero).ne'
      refine ⟨-(error / ‖error‖), by simp [div_self (norm_ne_zero_iff.2 nonzero)], ?_⟩
      have value : star error * -(error / ‖error‖) = ((-‖error‖ : ℝ) : ℂ) := by
        rw [mul_neg, ← mul_div_assoc, Complex.star_def, Complex.conj_mul', sq,
          mul_div_cancel_right₀ _ size_ne, Complex.ofReal_neg]
      rw [value, Complex.ofReal_re]
  have bound := neg_pairing_le_of_wide Ω K eps_pos decay_pos share_pos wide rows columns limit
    curved (vecMulVec (Pi.single row phase) (Pi.single column 1))
  have paired : pairing (mask Ω (U * Vᴴ - K))
      (vecMulVec (Pi.single row phase) (Pi.single column 1)) = -‖error‖ := by
    rw [pairing, trace_conjTranspose_mul, ← aligned, error_def]
    congr 1
    rw [Finset.sum_eq_single row (fun other _ different => ?_) (by simp),
      Finset.sum_eq_single column (fun other _ different => ?_) (by simp)]
    · simp [mask, seen, vecMulVec_apply]
    · simp [vecMulVec_apply, different]
    · simp [vecMulVec_apply, different]
  have unit : nuclearNorm (vecMulVec (Pi.single row phase : m → ℂ)
      (Pi.single column 1 : n → ℂ)) = 1 := by
    rw [nuclearNorm_vecMulVec, Finset.sum_eq_single row (fun other _ different => by
      simp [different]) (by simp), Finset.sum_eq_single column (fun other _ different => by
      simp [different]) (by simp)]
    simp [phase_unit]
  rw [paired, unit, neg_neg, mul_one, error_def] at bound
  exact bound

/-! The witness: AdamW on the `1 × 1` table `1` at width `3` with `ε = 1/10` and decay `1/10`. It
comes from a run, and by `norm_sub_le_of_wide` its product is within `1/20` of `1`. -/

omit [DecidableEq n] in
/-- The gradient field of the squared loss on the coordinates of the factors, for any table. -/
lemma lossField_coordsLoss_mask (Ω : Set (m × n)) (K : Matrix m n ℂ) :
    lossField (coordsLoss (k := k) (fitLoss Ω K)) = pairField fun X => mask Ω (X - K) := by
  funext point coordinate
  rw [lossField, gradient_coordsLoss (fitLoss_first_order Ω K) (continuous_mask_sub Ω K)
    (analyticAt_fitLoss Ω K)]

/-- Some factors of width `3` satisfy the hypotheses for the `1 × 1` table `1`. -/
lemma exists_limit_unit_table : ∃ (U : Matrix (Fin 1) (Fin 3) ℂ) (V : Matrix (Fin 1) (Fin 3) ℂ),
    (∀ q, 1 / 10 * pairCoords U V q =
      -(pairField (fun X => mask Set.univ (X - 1)) (pairCoords U V) q /
        (|pairField (fun X => mask Set.univ (X - 1)) (pairCoords U V) q| + 1 / 10))) ∧
    ∀ direction, -(1 / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Set.univ (X - 1)) (1 / 10) (1 / 10) (pairCoords U V) direction := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_coordsLoss (k := Fin 3) (analyticAt_fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 1))
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10) (decay := 1 / 10) (size := 1)
    (margin := 1 / 100) 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  obtain ⟨start, near, run⟩ := (MeasureTheory.Measure.dense_of_ae
    (converges rate rate_pos rate_lt)).inter_open_nonempty (Metric.ball 0 1) Metric.isOpen_ball
      ⟨0, Metric.mem_ball_self one_pos⟩
  obtain ⟨limit, -, balance, curved⟩ := run fun position =>
    (norm_le_pi_norm start position).trans (mem_ball_zero_iff.1 near).le
  rw [lossField_coordsLoss_mask, ← pairCoords_coords limit] at balance curved
  exact ⟨_, _, balance, curved⟩

example : ∃ (U : Matrix (Fin 1) (Fin 3) ℂ) (V : Matrix (Fin 1) (Fin 3) ℂ),
    ‖(U * Vᴴ) 0 0 - 1‖ ≤ 1 / 20 := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_unit_table
  refine ⟨U, V, (norm_sub_le_of_wide Set.univ 1 (by norm_num) (by norm_num) one_pos (by simp)
    (energy := 1 / 4) (by simp) (by simp) limit curved (cell := (0, 0)) trivial).trans ?_⟩
  norm_num [wideSlope]

example : ∃ (U : Matrix (Fin 1) (Fin 3) ℂ) (V : Matrix (Fin 1) (Fin 3) ℂ),
    fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 1 (U * Vᴴ) + 1 / 10 * (1 / 10) * nuclearNorm (U * Vᴴ) ≤
      fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 1 1 + wideSlope (1 / 10) (1 / 10) (1 / 4) 1 (1 / 100)
        ((Fintype.card (Fin 3) : ℝ) - Fintype.card (Fin 1) - Fintype.card (Fin 1)) *
          nuclearNorm (1 : Matrix (Fin 1) (Fin 1) ℂ) := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_unit_table
  exact ⟨U, V, fitLoss_add_nuclearNorm_le_of_wide Set.univ 1 (by norm_num) (by norm_num) one_pos
    (by simp) (by simp) (by simp) limit curved 1⟩

example : ∃ (U : Matrix (Fin 1) (Fin 3) ℂ) (V : Matrix (Fin 1) (Fin 3) ℂ),
    -pairing (mask Set.univ (U * Vᴴ - 1)) 1 ≤ wideSlope (1 / 10) (1 / 10) (1 / 4) 1 (1 / 100)
      ((Fintype.card (Fin 3) : ℝ) - Fintype.card (Fin 1) - Fintype.card (Fin 1)) *
        nuclearNorm (1 : Matrix (Fin 1) (Fin 1) ℂ) := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_unit_table
  exact ⟨U, V, neg_pairing_le_of_wide Set.univ 1 (by norm_num) (by norm_num) one_pos (by simp)
    (by simp) (by simp) limit curved 1⟩

/-- The programs' `ε`, decay `1` and the table of `a / b + c`, whose columns have the energy `2328`.
-/
example := exists_room_wideSlope_le (eps := 1 / 10 ^ 8) (decay := 1) (energy := 2328)
  (near := 1 / 10) (by norm_num) one_pos (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
