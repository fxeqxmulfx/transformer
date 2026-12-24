module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayEnergy

/-!
# How far a decayed minimum is from a multiple of the table

Source: `review/flat_spectrum.md`, Theorem G, item 1, and items WD2 and WD7, for the task
`a / b + c` of `experiments/capri_milli_v3/README.md`; notation of `ExplicitDecayAlignment`.

Let `T` be a transport plan on the seen cells `Ω` from the row masses `N` to the column masses
`M`. Its mean over `Ω` is `M N / |Ω|`, and its spread is `R = ∑_Ω (T_ij − M N / |Ω|)²`
(`planSpread`). At `t = 1 − λ σ / |Ω|` the weights `(1 − t) − λ T_ij / σ` of
`deviation_add_misalignment_le` are `(λ / σ) (M N / |Ω| − T_ij)`, whose squares add up to
`(λ / σ)² R`. With `w Re d ≤ |d|² + w² / 4` in each cell, a decayed minimum has

    ∑_Ω |z_ij − t|² ≤ (λ / σ)² R    and    ∑ T_ij ‖x_i − y_j‖² ≤ λ R / (2 σ)

(`exists_factors_deviation_misalignment_le`). For a plan that is constant on `Ω`, as on the full
table, `R = 0`. In general `R ≤ N · M N`, since no cell takes more than the mass `N` of its row
(`planSpread_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- The spread `∑_Ω (T_ij − M N / |Ω|)²` of a plan of total mass `M N` over the seen cells. -/
noncomputable def planSpread (Ω : Set (m × n)) (plan : m → n → ℝ) : ℝ :=
  ∑ cell ∈ (Set.toFinite Ω).toFinset,
    (plan cell.1 cell.2 - Fintype.card m * Fintype.card n / Ω.ncard) ^ 2

lemma planSpread_nonneg (Ω : Set (m × n)) (plan : m → n → ℝ) : 0 ≤ planSpread Ω plan :=
  sum_nonneg fun _ _ => sq_nonneg _

/-- A plan constant on the seen cells has no spread: on the full table, the plan `1`. -/
lemma planSpread_univ [Nonempty m] [Nonempty n] :
    planSpread (Set.univ : Set (m × n)) (fun _ _ => 1) = 0 := by
  have card : ((Set.univ : Set (m × n)).ncard : ℝ) = Fintype.card m * Fintype.card n := by
    rw [Set.ncard_univ, Nat.card_eq_fintype_card, Fintype.card_prod, Nat.cast_mul]
  have positive : (0 : ℝ) < Fintype.card m * Fintype.card n := by positivity
  exact sum_eq_zero fun _ _ => by rw [card, div_self positive.ne', sub_self, zero_pow two_ne_zero]

/-- The mass of a plan over the seen cells is `M N`. -/
lemma sum_plan_eq {Ω : Set (m × n)} {plan : m → n → ℝ}
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) :
    ∑ cell ∈ (Set.toFinite Ω).toFinset, plan cell.1 cell.2 =
      Fintype.card m * Fintype.card n := by
  have along := sum_sum_plan_mul_eq transport fun _ _ => 1
  simp only [mul_one, transport.2.2.1, sum_const, card_univ, nsmul_eq_mul] at along
  exact along.symm

example := sum_plan_eq (isTransportPlan_one (m := Fin 2) (n := Fin 2))

/-- No cell of a plan takes more than the mass `N` of its row. -/
lemma plan_le_card {Ω : Set (m × n)} {plan : m → n → ℝ}
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (row : m) (column : n) : plan row column ≤ Fintype.card n :=
  (single_le_sum (fun other _ => transport.1 row other) (mem_univ column)).trans_eq
    (transport.2.2.1 row)

example := plan_le_card (isTransportPlan_one (m := Fin 2) (n := Fin 2)) 0 1

/-- **The spread of every plan** is at most `N · M N`: the deviations from the mean have no more
square sum than the entries, and these are at most `N`. -/
lemma planSpread_le [Nonempty m] [Nonempty n] {Ω : Set (m × n)} {plan : m → n → ℝ}
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) :
    planSpread Ω plan ≤ Fintype.card n * (Fintype.card m * Fintype.card n) := by
  have total := sum_plan_eq transport
  set seen := (Set.toFinite Ω).toFinset
  set mean : ℝ := Fintype.card m * Fintype.card n / Ω.ncard with mean_def
  have mean_nonneg : 0 ≤ mean := by positivity
  have card : (#seen : ℝ) * mean ≤ Fintype.card m * Fintype.card n := by
    rw [mean_def, ← Set.ncard_eq_toFinset_card Ω]
    rcases eq_or_ne (Ω.ncard : ℝ) 0 with empty | nonempty
    · rw [empty, zero_mul]
      positivity
    · rw [mul_div_cancel₀ _ nonempty]
  calc planSpread Ω plan
      = ∑ cell ∈ seen, plan cell.1 cell.2 ^ 2 -
          2 * mean * ∑ cell ∈ seen, plan cell.1 cell.2 + mean * (#seen * mean) := by
        have constant : mean * (#seen * mean) = ∑ _cell ∈ seen, mean ^ 2 := by
          rw [sum_const, nsmul_eq_mul]
          ring
        rw [constant, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
        exact sum_congr rfl fun _ _ => by ring
    _ ≤ ∑ cell ∈ seen, plan cell.1 cell.2 ^ 2 := by
        rw [total]
        nlinarith [mul_le_mul_of_nonneg_left card mean_nonneg,
          mul_nonneg mean_nonneg (show (0 : ℝ) ≤ Fintype.card m * Fintype.card n by positivity)]
    _ ≤ ∑ cell ∈ seen, Fintype.card n * plan cell.1 cell.2 := sum_le_sum fun cell _ => by
        rw [sq]
        exact mul_le_mul_of_nonneg_right (plan_le_card transport _ _) (transport.1 _ _)
    _ = Fintype.card n * (Fintype.card m * Fintype.card n) := by rw [← mul_sum, total]

/-- If the squares of `d` and a remainder `E ≥ 0` add up to at most `∑ w Re d`, then
`∑ |d|² ≤ ∑ w²` and `E ≤ ¼ ∑ w²`. -/
lemma sum_norm_sq_le_and_le_of_add_le {cells : Type*} {seen : Finset cells} {weight : cells → ℝ}
    {deviation : cells → ℂ} {remainder : ℝ} (remainder_nonneg : 0 ≤ remainder)
    (bound : ∑ cell ∈ seen, ‖deviation cell‖ ^ 2 + remainder ≤
      ∑ cell ∈ seen, weight cell * (deviation cell).re) :
    ∑ cell ∈ seen, ‖deviation cell‖ ^ 2 ≤ ∑ cell ∈ seen, weight cell ^ 2 ∧
      remainder ≤ (∑ cell ∈ seen, weight cell ^ 2) / 4 := by
  have real_part (z : ℂ) : z.re ^ 2 ≤ ‖z‖ ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (Complex.abs_re_le_norm z) 2
  have half : ∑ cell ∈ seen, weight cell * (deviation cell).re ≤
      (∑ cell ∈ seen, weight cell ^ 2) / 2 + (∑ cell ∈ seen, ‖deviation cell‖ ^ 2) / 2 := by
    rw [sum_div, sum_div, ← sum_add_distrib]
    exact sum_le_sum fun cell _ => by
      nlinarith [real_part (deviation cell), sq_nonneg (weight cell - (deviation cell).re)]
  have quarter : ∑ cell ∈ seen, weight cell * (deviation cell).re ≤
      (∑ cell ∈ seen, weight cell ^ 2) / 4 + ∑ cell ∈ seen, ‖deviation cell‖ ^ 2 := by
    rw [sum_div, ← sum_add_distrib]
    exact sum_le_sum fun cell _ => by
      nlinarith [real_part (deviation cell), sq_nonneg (weight cell / 2 - (deviation cell).re)]
  exact ⟨by linarith, by linarith⟩

example := sum_norm_sq_le_and_le_of_add_le (seen := ({0} : Finset (Fin 1)))
  (weight := fun _ => 2) (deviation := fun _ => 1) (remainder := 1) zero_le_one (by norm_num)

variable [Nonempty m] [Nonempty n] [DecidableEq n] {Ω : Set (m × n)} {leftPhase : m → ℂ}
  {rightPhase : n → ℂ} {plan : m → n → ℝ} {decay : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **A decayed minimum is close to a multiple of the table** (`review/flat_spectrum.md`,
Theorem G, item 1, with WD7): for `0 < λ ≤ |Ω| / σ` and `t = 1 − λ σ / |Ω|` the product of a
decayed minimum is `K_ij z_ij`, `z_ij = ⟨x_i, y_j⟩`, with `∑_Ω |z_ij − t|² ≤ (λ / σ)² R` and
`∑ T_ij ‖x_i − y_j‖² ≤ λ R / (2 σ)`, `R` the spread of the plan. -/
theorem exists_factors_deviation_misalignment_le (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (decay_pos : 0 < decay) (small : decay * tableNorm m n / Ω.ncard ≤ 1)
    (minimal : IsDecayedMin (fitLoss Ω (vecMulVec leftPhase rightPhase)) decay U V) :
    ∃ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ) (columnFactor : Matrix n (Fin width) ℂ),
      (∀ row column, (U * Vᴴ) row column =
        vecMulVec leftPhase rightPhase row column * (rowFactor * columnFactorᴴ) row column) ∧
      ∑ cell ∈ (Set.toFinite Ω).toFinset, ‖(rowFactor * columnFactorᴴ) cell.1 cell.2 -
          ((1 - decay * tableNorm m n / Ω.ncard : ℝ) : ℂ)‖ ^ 2 ≤
        (decay / tableNorm m n) ^ 2 * planSpread Ω plan ∧
      misalignment plan rowFactor columnFactor ≤
        decay * planSpread Ω plan / (2 * tableNorm m n) := by
  obtain ⟨width, rowFactor, columnFactor, factored, bound⟩ :=
    deviation_add_misalignment_le left_unit right_unit transport decay_pos.le minimal
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  have aligned := misalignment_nonneg transport.1 rowFactor columnFactor
  have weights : ∑ cell ∈ (Set.toFinite Ω).toFinset,
      ((1 - (1 - decay * tableNorm m n / Ω.ncard)) -
        decay * plan cell.1 cell.2 / tableNorm m n) ^ 2 =
      (decay / tableNorm m n) ^ 2 * planSpread Ω plan := by
    rw [planSpread, mul_sum]
    refine sum_congr rfl fun cell _ => ?_
    rw [← tableNorm_sq (m := m) (n := n)]
    field_simp
    ring
  obtain ⟨deviation, remainder⟩ := sum_norm_sq_le_and_le_of_add_le
    (mul_nonneg (by positivity) aligned) (bound _ (sub_nonneg.mpr small))
  rw [weights] at deviation remainder
  refine ⟨width, rowFactor, columnFactor, factored, deviation, ?_⟩
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)] at remainder
  refine le_of_mul_le_mul_left (remainder.trans_eq ?_) decay_pos
  field_simp
  ring

/-- The `1 × 1` table with the plan `1`: the decayed minimum is `¼`, the multiple `1 − ¾`. -/
example := exists_factors_deviation_misalignment_le (fun _ => norm_one) (fun _ => norm_one)
  isTransportPlan_one (by norm_num) (by norm_num [tableNorm]) isDecayedMin_unitTable

example := planSpread_le (isTransportPlan_one (m := Fin 1) (n := Fin 1))

end Transformer.Grokking.FlatSpectrum.DivisionSum
