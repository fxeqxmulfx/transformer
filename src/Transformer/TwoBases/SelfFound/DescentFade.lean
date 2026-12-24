module

public import Transformer.TwoBases.SelfFound.DescentSizes

/-!
# A function of a unit that dies out dies out fast

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table.

A table that lacks some characters has critical points that are no strict saddles and yet no fit:
one function of the unit is zero and the other two hold only characters that the table lacks. The
theorems on strict saddles do not exclude them as limits. This file and `DescentReads` do.

* `FallingRun.fades_fast`: suppose that a run converges to a unit whose last function is zero and
  whose other two are not. The loss never falls below that of the unit without weights, so the
  correlation with the table is at most half the product of the three squared sizes. Then each step
  multiplies the squared size of the last function by at most `1 - rate · size² · size²`, so it dies
  out like a geometric sequence.
* `exists_zero_of_summable_share`: two sequences that move by at most a share of themselves, with
  shares that have a finite sum, do not go to zero together unless they reach it. `DescentReads`
  applies it to what the table holds for the other two functions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

/-- **Two sequences that move by summable shares of themselves** do not go to zero together, unless
both are zero at some step. -/
lemma exists_zero_of_summable_share {P Q : Type*} [NormedAddCommGroup P] [NormedAddCommGroup Q]
    {first : ℕ → P} {second : ℕ → Q} {share : ℕ → ℝ} (share_nonneg : ∀ step, 0 ≤ share step)
    (summable : Summable share)
    (first_moves : ∀ step, ‖first (step + 1) - first step‖ ≤
      share step * (‖first step‖ + ‖second step‖))
    (second_moves : ∀ step, ‖second (step + 1) - second step‖ ≤
      share step * (‖first step‖ + ‖second step‖))
    (first_fades : Tendsto first atTop (𝓝 0)) (second_fades : Tendsto second atTop (𝓝 0)) :
    ∃ step, first step = 0 ∧ second step = 0 := by
  obtain ⟨late, small⟩ := ((tendsto_sum_nat_add share).eventually
    (gt_mem_nhds (show (0 : ℝ) < 1 / 4 by norm_num))).exists
  set total : ℕ → ℝ := fun step => ‖first step‖ + ‖second step‖ with htotal
  have total_nonneg (step : ℕ) : 0 ≤ total step := by positivity
  have falls (step : ℕ) : (1 - 2 * share step) * total step ≤ total (step + 1) := by
    have one := norm_sub_norm_le (first step) (first (step + 1))
    have two := norm_sub_norm_le (second step) (second (step + 1))
    rw [norm_sub_rev] at one two
    have := first_moves step
    have := second_moves step
    simp only [htotal] at *
    linarith
  have tail : Summable fun step => share (step + late) := (summable_nat_add_iff late).mpr summable
  have stays (step : ℕ) : (1 - 2 * ∑ before ∈ range step, share (before + late)) * total late ≤
      total (step + late) := by
    induction step with
    | zero => simp
    | succ step ih =>
      have sum_nonneg : 0 ≤ ∑ before ∈ range step, share (before + late) :=
        sum_nonneg fun _ _ => share_nonneg _
      have sum_le : ∑ before ∈ range (step + 1), share (before + late) ≤ 1 / 4 :=
        (tail.sum_le_tsum _ fun _ _ => share_nonneg _).trans small.le
      rw [sum_range_succ] at sum_le ⊢
      have now := share_nonneg (step + late)
      have h := falls (step + late)
      rw [show step + 1 + late = step + late + 1 by ring]
      refine le_trans ?_ (le_trans (mul_le_mul_of_nonneg_left ih (by linarith)) h)
      nlinarith [mul_nonneg (mul_nonneg now sum_nonneg) (total_nonneg late)]
  have half (step : ℕ) : 1 / 2 * total late ≤ total (step + late) := by
    have sum_le : ∑ before ∈ range step, share (before + late) ≤ 1 / 4 :=
      (tail.sum_le_tsum _ fun _ _ => share_nonneg _).trans small.le
    exact le_trans (mul_le_mul_of_nonneg_right (by linarith) (total_nonneg late)) (stays step)
  have limit : Tendsto total atTop (𝓝 0) := by
    simpa using first_fades.norm.add second_fades.norm
  have zero : total late = 0 := by
    have := ge_of_tendsto' ((tendsto_add_atTop_iff_nat late).mpr limit) half
    linarith [total_nonneg late]
  refine ⟨late, ?_, ?_⟩
  · exact norm_le_zero_iff.mp (by linarith [norm_nonneg (second late)])
  · exact norm_le_zero_iff.mp (by linarith [norm_nonneg (first late)])

example := exists_zero_of_summable_share (first := fun _ => (0 : ℝ)) (second := fun _ => (0 : ℝ))
  (share := 0) (fun _ => le_rfl) summable_zero (by simp) (by simp) tendsto_const_nhds
  tendsto_const_nhds

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- A run of `descend` whose loss falls at every step as the loss of gradient descent does. -/
structure FallingRun (rate : ℝ) (table : A → B → C → ℂ) (run : ℕ → ProductUnit A B C) : Prop where
  /-- Every unit is the step of the one before it. -/
  step : ∀ round, run (round + 1) = descend rate table (run round)
  /-- The loss falls by half the rate times the squared size of the gradient. -/
  falls : ∀ round, squaredError table (run (round + 1)) ≤ squaredError table (run round) -
    rate / 2 * ∑ role, roleSize (unitGradient table (run round)) role

omit [Fintype A] [Fintype B] in
lemma size_le_of_le_mul {before after : C → ℂ} {factor : ℝ}
    (le : size after ^ 2 ≤ factor * size before ^ 2) : size after ≤ √factor * size before := by
  rw [← Real.sqrt_sq (size_nonneg after), ← Real.sqrt_sq (size_nonneg before),
    ← Real.sqrt_mul' _ (sq_nonneg _)]
  exact Real.sqrt_le_sqrt le

/-- **A last function that dies out while the other two do not dies out fast**: its sizes have a
finite sum. -/
lemma FallingRun.fades_fast {rate : ℝ} {table : A → B → C → ℂ} {run : ℕ → ProductUnit A B C}
    (falling : FallingRun rate table run) (rate_pos : 0 < rate) {limit : ProductUnit A B C}
    (tends : Tendsto run atTop (𝓝 limit)) (first_ne : limit.1 ≠ 0) (second_ne : limit.2.1 ≠ 0)
    (last : limit.2.2 = 0) : Summable fun round => size (run round).2.2 := by
  have continuous : Continuous (squaredError table) := by
    unfold squaredError
    fun_prop
  have value : squaredError table limit = squaredError table 0 := by
    rw [squaredError_eq, last]
    simp [correlation, size, last]
  have antitone : Antitone fun round => squaredError table (run round) :=
    antitone_nat_of_succ_le fun round => (falling.falls round).trans (sub_le_self _
      (mul_nonneg (by linarith) (sum_nonneg fun role _ => roleSize_nonneg _ role)))
  have above (round : ℕ) : squaredError table 0 ≤ squaredError table (run round) :=
    value ▸ antitone.le_of_tendsto ((continuous.tendsto limit).comp tends) round
  have shrinks (round : ℕ) : size (run (round + 1)).2.2 ^ 2 ≤
      (1 - rate * (size (run round).1 ^ 2 * size (run round).2.1 ^ 2)) *
        size (run round).2.2 ^ 2 := by
    have moves : size (run (round + 1)).2.2 ^ 2 = _ :=
      (congrArg (fun unit => roleSize unit 2) (falling.step round)).trans
        (roleSize_descend rate table (run round) 2)
    have gradient : roleSize (unitGradient table (run round)) 2 ≤
        ∑ role, roleSize (unitGradient table (run round)) role :=
      single_le_sum (fun role _ => roleSize_nonneg _ role) (mem_univ 2)
    have fall := falling.falls round
    have after := above (round + 1)
    rw [squaredError_eq table (run round)] at fall
    have own : roleSize (run round) 2 = size (run round).2.2 ^ 2 := rfl
    rw [moves, own]
    nlinarith [mul_le_mul_of_nonneg_left gradient (sq_nonneg rate),
      mul_le_mul_of_nonneg_left (after.trans fall) rate_pos.le]
  set product := size limit.1 ^ 2 * size limit.2.1 ^ 2 with hproduct
  have product_pos : 0 < product :=
    mul_pos (pow_pos (size_pos first_ne) 2) (pow_pos (size_pos second_ne) 2)
  have sizes : Tendsto (fun round => size (run round).1 ^ 2 * size (run round).2.1 ^ 2) atTop
      (𝓝 product) :=
    (((continuous_roleSize 0).mul (continuous_roleSize 1)).tendsto limit).comp tends
  refine summable_of_ratio_norm_eventually_le (r := √(1 - rate * (product / 2))) ?_ ?_
  · rw [Real.sqrt_lt' one_pos]
    nlinarith [mul_pos rate_pos product_pos]
  · filter_upwards [sizes.eventually (lt_mem_nhds (half_lt_self product_pos))] with round large
    rw [Real.norm_of_nonneg (size_nonneg _), Real.norm_of_nonneg (size_nonneg _)]
    refine size_le_of_le_mul ((shrinks round).trans
      (mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)))
    linarith [mul_le_mul_of_nonneg_left large.le rate_pos.le]

end Transformer.TwoBases.SelfFound
