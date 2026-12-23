module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayResistance
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecaySpread

/-!
# Every entry of a decayed minimum, seen or not

Source: `review/flat_spectrum.md`, Theorem G, item 1, and items WD2 and WD7, for the task
`a / b + c` of `experiments/capri_milli_v3/README.md`; notation of `ExplicitDecaySpread` and
`ExplicitDecayResistance`.

Let `K = u vᵀ` be a table of phases, `T` a plan on `Ω` with spread `R` and resistance `ρ`, and
`X_ij = K_ij ⟨x_i, y_j⟩` a decayed minimum. With `ε = (λ / σ) √R` and `H = ρ λ R / (2 σ)` every row
has a seen cell with `|z_ij − t| ≤ ε`, and every cell has `‖x_i − y_j‖² ≤ H`
(`exists_factors_entries`). Since `|⟨x_i, y_j⟩ − ‖x_i‖²| ≤ ‖x_i‖ ‖x_i − y_j‖`, the entry
`X_ij` is close to `‖x_i‖² K_ij`: if `0 < s` and

    λ (σ / |Ω| + √R / σ + ρ R (1 + s) / (2 σ s²)) < 1,

then it is within `s ‖x_i‖²` of it (`exists_scale_norm_sub_lt`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

omit [Fintype m] [Fintype n] in
/-- `|⟨x_i, y_j⟩ − ‖x_i‖²| ≤ ‖x_i‖ ‖x_i − y_j‖`, by Cauchy–Schwarz. -/
lemma norm_entry_sub_sum_norm_sq_le {width : Type*} [Fintype width] (rowFactor : Matrix m width ℂ)
    (columnFactor : Matrix n width ℂ) (row : m) (column : n) :
    ‖(rowFactor * columnFactorᴴ) row column - ((∑ index, ‖rowFactor row index‖ ^ 2 : ℝ) : ℂ)‖ ≤
      √(∑ index, ‖rowFactor row index‖ ^ 2) *
        √(∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2) := by
  have cauchy := norm_sum_star_mul_le univ (fun index => star (rowFactor row index))
    fun index => star (rowFactor row index - columnFactor column index)
  simp only [star_star, norm_star] at cauchy
  refine (le_of_eq ?_).trans cauchy
  rw [← norm_neg, Matrix.mul_apply, Complex.ofReal_sum, ← sum_sub_distrib, ← sum_neg_distrib]
  congr 1
  refine sum_congr rfl fun index _ => ?_
  rw [conjTranspose_apply, star_sub, Complex.ofReal_pow, ← Complex.mul_conj', Complex.star_def]
  ring

/-- If `t ≤ P² + P h` and `h² (1 + s) < t s²`, then `h < P s`. -/
lemma lt_mul_of_mul_lt {size root level sine : ℝ} (root_nonneg : 0 ≤ root)
    (sine_pos : 0 < sine) (level_le : level ≤ size ^ 2 + size * root)
    (small : root ^ 2 * (1 + sine) < level * sine ^ 2) (size_nonneg : 0 ≤ size) :
    root < size * sine := by
  by_contra! large
  have square : (size * sine) ^ 2 ≤ root ^ 2 := pow_le_pow_left₀ (by positivity) large 2
  have cross : size * sine * (sine * root) ≤ root * (sine * root) :=
    mul_le_mul_of_nonneg_right large (by positivity)
  have scaled := mul_le_mul_of_nonneg_right level_le (sq_nonneg sine)
  nlinarith

example := lt_mul_of_mul_lt (size := 2) (root := 1) (level := 4) (sine := 1) zero_le_one one_pos
  (by norm_num) (by norm_num) zero_le_two

variable [Nonempty m] [Nonempty n] [DecidableEq n] {Ω : Set (m × n)} {leftPhase : m → ℂ}
  {rightPhase : n → ℂ} {plan : m → n → ℝ} {decay resistance : ℝ} {U : Matrix m k ℂ}
  {V : Matrix n k ℂ}

/-- **Aligned factors of a decayed minimum, cell by cell**: for `t = 1 − λ σ / |Ω| ≥ 0`, every row
has a cell with `|z_ij − t| ≤ (λ / σ) √R`, and every cell has `‖x_i − y_j‖² ≤ ρ λ R / (2 σ)`. -/
theorem exists_factors_entries (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (resistant : IsResistance plan resistance) (decay_pos : 0 < decay)
    (small : decay * tableNorm m n / Ω.ncard ≤ 1)
    (minimal : IsDecayedMin (fitLoss Ω (vecMulVec leftPhase rightPhase)) decay U V) :
    ∃ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ) (columnFactor : Matrix n (Fin width) ℂ),
      (∀ row column, (U * Vᴴ) row column =
        vecMulVec leftPhase rightPhase row column * (rowFactor * columnFactorᴴ) row column) ∧
      (∀ row, ∃ column, ‖(rowFactor * columnFactorᴴ) row column -
        ((1 - decay * tableNorm m n / Ω.ncard : ℝ) : ℂ)‖ ≤
          decay * √(planSpread Ω plan) / tableNorm m n) ∧
      ∀ row column, ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2 ≤
        decay * (resistance * planSpread Ω plan / (2 * tableNorm m n)) := by
  obtain ⟨width, rowFactor, columnFactor, factored, deviation, aligned⟩ :=
    exists_factors_deviation_misalignment_le left_unit right_unit transport decay_pos small minimal
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  refine ⟨width, rowFactor, columnFactor, factored, fun row => ?_, fun row column => ?_⟩
  · have mass : ∑ column, plan row column ≠ 0 := by
      rw [transport.2.2.1 row]
      exact Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    obtain ⟨column, _, positive⟩ := exists_ne_zero_of_sum_ne_zero mass
    have seen : (row, column) ∈ Ω := by
      by_contra unseen
      exact positive (transport.2.1 row column unseen)
    refine ⟨column, le_of_sq_le_sq ?_ (by positivity)⟩
    refine (single_le_sum (f := fun cell : m × n => ‖(rowFactor * columnFactorᴴ) cell.1 cell.2 -
      ((1 - decay * tableNorm m n / Ω.ncard : ℝ) : ℂ)‖ ^ 2) (fun _ _ => sq_nonneg _)
      ((Set.toFinite Ω).mem_toFinset.mpr seen)).trans (deviation.trans_eq ?_)
    rw [mul_div_right_comm, mul_pow, Real.sq_sqrt (planSpread_nonneg Ω plan)]
  · refine (resistant width rowFactor columnFactor row column).trans ?_
    refine (mul_le_mul_of_nonneg_left aligned (resistant.pos transport.1).le).trans_eq ?_
    ring

/-- **Every entry of a decayed minimum is close to a positive multiple of the table**
(`review/flat_spectrum.md`, Theorem G, item 1, with WD7): for `s > 0` and
`λ (σ / |Ω| + √R / σ + ρ R (1 + s) / (2 σ s²)) < 1`, every cell, seen or not, has a scale `c > 0`
with `|X_ij − c K_ij| < c s`. -/
theorem exists_scale_norm_sub_lt (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (resistant : IsResistance plan resistance) {sine : ℝ} (sine_pos : 0 < sine)
    (decay_pos : 0 < decay)
    (small : decay * (tableNorm m n / Ω.ncard + √(planSpread Ω plan) / tableNorm m n +
      resistance * planSpread Ω plan * (1 + sine) / (2 * tableNorm m n * sine ^ 2)) < 1)
    (minimal : IsDecayedMin (fitLoss Ω (vecMulVec leftPhase rightPhase)) decay U V)
    (row : m) (column : n) :
    ∃ scale : ℝ, 0 < scale ∧
      ‖(U * Vᴴ) row column - scale * vecMulVec leftPhase rightPhase row column‖ < scale * sine := by
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  have resistance_pos := resistant.pos transport.1
  have spread_nonneg := planSpread_nonneg Ω plan
  have second : 0 ≤ decay * √(planSpread Ω plan) / tableNorm m n := by positivity
  have third : 0 ≤ decay * (resistance * planSpread Ω plan / (2 * tableNorm m n)) := by positivity
  have last : decay * (resistance * planSpread Ω plan * (1 + sine) /
      (2 * tableNorm m n * sine ^ 2)) =
      decay * (resistance * planSpread Ω plan / (2 * tableNorm m n)) * (1 + sine) / sine ^ 2 := by
    field_simp
  rw [mul_add, mul_add, last, ← mul_div_assoc, ← mul_div_assoc] at small
  have last_nonneg : 0 ≤ decay * (resistance * planSpread Ω plan / (2 * tableNorm m n)) *
      (1 + sine) / sine ^ 2 := by positivity
  obtain ⟨width, rowFactor, columnFactor, factored, seen, aligned⟩ :=
    exists_factors_entries left_unit right_unit transport resistant decay_pos (by linarith) minimal
  set level := decay * (resistance * planSpread Ω plan / (2 * tableNorm m n))
  set size := √(∑ index, ‖rowFactor row index‖ ^ 2) with size_def
  have size_sq : size ^ 2 = ∑ index, ‖rowFactor row index‖ ^ 2 :=
    Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  have close (other : n) : ‖(rowFactor * columnFactorᴴ) row other - ((size ^ 2 : ℝ) : ℂ)‖ ≤
      size * √level := by
    rw [size_sq]
    exact (norm_entry_sub_sum_norm_sq_le rowFactor columnFactor row other).trans
      (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (aligned row other)) (Real.sqrt_nonneg _))
  obtain ⟨other, near⟩ := seen row
  have triangle : 1 - decay * tableNorm m n / Ω.ncard -
      decay * √(planSpread Ω plan) / tableNorm m n ≤ size ^ 2 + size * √level := by
    have first := (Complex.abs_re_le_norm _).trans near
    have second := (Complex.abs_re_le_norm _).trans (close other)
    rw [Complex.sub_re, Complex.ofReal_re] at first second
    linarith [neg_le_of_abs_le first, le_of_abs_le second]
  have root_lt : √level < size * sine := by
    refine lt_mul_of_mul_lt (Real.sqrt_nonneg _) sine_pos triangle ?_ (Real.sqrt_nonneg _)
    rw [Real.sq_sqrt third, ← div_lt_iff₀ (by positivity)]
    linarith
  have size_pos : 0 < size :=
    pos_of_mul_pos_left ((Real.sqrt_nonneg _).trans_lt root_lt) sine_pos.le
  refine ⟨size ^ 2, by positivity, ?_⟩
  have unit : ‖vecMulVec leftPhase rightPhase row column‖ = 1 := by
    rw [vecMulVec_apply, norm_mul, left_unit, right_unit, one_mul]
  rw [factored, mul_comm ((size ^ 2 : ℝ) : ℂ), ← mul_sub, norm_mul, unit, one_mul]
  refine (close column).trans_lt ?_
  rw [sq, mul_assoc]
  exact mul_lt_mul_of_pos_left root_lt size_pos

/-- The `1 × 1` table with the plan `1`, of spread `0` and resistance `1`. -/
example := exists_factors_entries (fun _ => norm_one) (fun _ => norm_one) isTransportPlan_one
  isResistance_one (by norm_num) (by norm_num [tableNorm]) isDecayedMin_unitTable

example := exists_scale_norm_sub_lt (fun _ => norm_one) (fun _ => norm_one) isTransportPlan_one
  isResistance_one (sine := 1) one_pos (by norm_num)
  (by rw [planSpread_univ]; norm_num [tableNorm]) isDecayedMin_unitTable 0 0

end Transformer.Grokking.FlatSpectrum.DivisionSum
