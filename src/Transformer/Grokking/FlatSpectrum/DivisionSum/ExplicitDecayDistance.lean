module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayEntries

/-!
# How far a decayed minimum is from the table, entry by entry

Source: `review/flat_spectrum.md`, Theorem G, item 1, and items WD2 and WD7, for the task
`a / b + c` of `experiments/capri_milli_v3/README.md`; notation of `ExplicitDecayEntries`.

With `ε = λ √R / σ` and `H = ρ λ R / (2 σ)`, a decayed minimum `X` has in every cell, seen or not,

    |X_ij − K_ij| ≤ λ σ / |Ω| + ε + 2 √H (√H + √(1 + ε))

(`norm_sub_table_le`): the shrinking `1 − t = λ σ / |Ω|` of the table by the weight decay, the
deviation `ε` in a seen cell of the row, and the change `|⟨x_i, y_j − y_j'⟩| ≤ 2 ‖x_i‖ √H` between
two cells of the row, where `‖x_i‖² ≤ 1 + ε + ‖x_i‖ √H` bounds the length of the row.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

/-- If `P² ≤ t + P h`, then `P ≤ h + √t`. -/
lemma le_add_sqrt_of_sq_le {size root level : ℝ} (root_nonneg : 0 ≤ root)
    (level_nonneg : 0 ≤ level) (bound : size ^ 2 ≤ level + size * root) :
    size ≤ root + √level := by
  by_contra! large
  have square := Real.sq_sqrt level_nonneg
  have level_root := Real.sqrt_nonneg level
  nlinarith

example := le_add_sqrt_of_sq_le (size := 2) (root := 1) (level := 4) zero_le_one zero_le_four
  (by norm_num)

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [Nonempty m] [Nonempty n]
  [DecidableEq n] {Ω : Set (m × n)} {leftPhase : m → ℂ} {rightPhase : n → ℂ} {plan : m → n → ℝ}
  {decay resistance : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **The distance of a decayed minimum from the table, in every cell** (`review/flat_spectrum.md`,
Theorem G, item 1, with WD7): for `λ σ ≤ |Ω|`, with `ε = λ √R / σ` and `H = λ ρ R / (2 σ)`,
`|X_ij − K_ij| ≤ λ σ / |Ω| + ε + 2 √H (√H + √(1 + ε))`. -/
theorem norm_sub_table_le (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (resistant : IsResistance plan resistance) (decay_pos : 0 < decay)
    (small : decay * tableNorm m n / Ω.ncard ≤ 1)
    (minimal : IsDecayedMin (fitLoss Ω (vecMulVec leftPhase rightPhase)) decay U V)
    (row : m) (column : n) :
    ‖(U * Vᴴ) row column - vecMulVec leftPhase rightPhase row column‖ ≤
      decay * tableNorm m n / Ω.ncard + decay * √(planSpread Ω plan) / tableNorm m n +
        2 * √(decay * (resistance * planSpread Ω plan / (2 * tableNorm m n))) *
          (√(decay * (resistance * planSpread Ω plan / (2 * tableNorm m n))) +
            √(1 + decay * √(planSpread Ω plan) / tableNorm m n)) := by
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  obtain ⟨width, rowFactor, columnFactor, factored, seen, aligned⟩ :=
    exists_factors_entries left_unit right_unit transport resistant decay_pos small minimal
  have shrink_nonneg : 0 ≤ decay * tableNorm m n / Ω.ncard := by positivity
  have error_nonneg : 0 ≤ decay * √(planSpread Ω plan) / tableNorm m n := by positivity
  set shrink := decay * tableNorm m n / Ω.ncard
  set error := decay * √(planSpread Ω plan) / tableNorm m n
  set root := √(decay * (resistance * planSpread Ω plan / (2 * tableNorm m n)))
  set size := √(∑ index, ‖rowFactor row index‖ ^ 2) with size_def
  have size_sq : size ^ 2 = ∑ index, ‖rowFactor row index‖ ^ 2 :=
    Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  have close (other : n) :
      ‖(rowFactor * columnFactorᴴ) row other - ((size ^ 2 : ℝ) : ℂ)‖ ≤ size * root := by
    rw [size_sq]
    exact (norm_entry_sub_sum_norm_sq_le rowFactor columnFactor row other).trans
      (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (aligned row other)) (Real.sqrt_nonneg _))
  obtain ⟨other, near⟩ := seen row
  have size_le : size ≤ root + √(1 + error) := by
    refine le_add_sqrt_of_sq_le (Real.sqrt_nonneg _) (by linarith) ?_
    have first := (Complex.abs_re_le_norm _).trans near
    have second := (Complex.abs_re_le_norm _).trans (close other)
    rw [Complex.sub_re, Complex.ofReal_re] at first second
    linarith [neg_le_of_abs_le second, le_of_abs_le first]
  have unit : ‖vecMulVec leftPhase rightPhase row column‖ = 1 := by
    rw [vecMulVec_apply, norm_mul, left_unit, right_unit, one_mul]
  set entry := (rowFactor * columnFactorᴴ) row column
  set seenEntry := (rowFactor * columnFactorᴴ) row other
  have split : entry - 1 = (entry - ((size ^ 2 : ℝ) : ℂ)) -
      (seenEntry - ((size ^ 2 : ℝ) : ℂ)) + (seenEntry - ((1 - shrink : ℝ) : ℂ)) -
        ((shrink : ℝ) : ℂ) := by
    push_cast
    ring
  have shrink_norm : ‖((shrink : ℝ) : ℂ)‖ = shrink := by
    rw [Complex.norm_real, Real.norm_of_nonneg shrink_nonneg]
  calc ‖(U * Vᴴ) row column - vecMulVec leftPhase rightPhase row column‖
      = ‖entry - 1‖ := by
        rw [factored, ← mul_sub_one, norm_mul, unit, one_mul]
    _ ≤ size * root + size * root + error + shrink := by
        rw [split]
        refine (norm_sub_le _ _).trans (add_le_add ?_ shrink_norm.le)
        refine (norm_add_le _ _).trans (add_le_add ?_ near)
        exact (norm_sub_le _ _).trans (add_le_add (close column) (close other))
    _ ≤ shrink + error + 2 * root * (root + √(1 + error)) := by
        nlinarith [mul_le_mul_of_nonneg_left size_le
          (show 0 ≤ 2 * root from mul_nonneg zero_le_two (Real.sqrt_nonneg _))]

/-- The `1 × 1` table at the weight decay `¾`: the bound is `¾`, and the entry is `¼`. -/
example := norm_sub_table_le (fun _ => norm_one) (fun _ => norm_one) isTransportPlan_one
  isResistance_one (by norm_num) (by norm_num [tableNorm]) isDecayedMin_unitTable 0 0

end Transformer.Grokking.FlatSpectrum.DivisionSum
