module

public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Transformer.DirichletClocks.Certificate
public import Transformer.TwoBases.TableAtRest.TurnTable
public import Transformer.TwoBases.TablePrice.Recorded

/-!
# The training loss on the seen pairs

Source: `experiments/capri_milli_convergence/task.md`: the network is trained by the cross-entropy
of the 97 candidates at the answer, on triples of the seen pairs only. Here the loss is its mean
over the seen pairs, each counted once.

* `seenLoss`: that mean, for any scores.
* `differentiable_seenLoss`, `analyticOnNhd_seenLoss`: it is smooth everywhere.
* `fderiv_seenLoss`: its slope along a change of the scores is the mean, over the seen pairs, of the
  change that softmax expects less the change at the answer.
* `recorded_table_not_isLocalMin`: on every recorded split no table of one unit for each seen pair,
  whose units write a peak, is a local minimum of this loss plus decay.
* `seenLoss_sub_le`: scores that change by little change it by little. The bound is
  `√(2 · (the sum of the squares of the change) / (the number of seen pairs))`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.DirichletClocks (crossEntropy sum_exp_pos)

/-- The cross-entropy has a derivative in the scores. -/
lemma differentiable_crossEntropy {ι : Type*} [Fintype ι] (answer : ι) :
    Differentiable ℝ fun scores : ι → ℝ => crossEntropy scores answer := by
  unfold crossEntropy
  refine Differentiable.sub (Differentiable.log ?_ fun scores => (sum_exp_pos scores answer).ne') ?_
  · exact Differentiable.fun_sum fun q _ => (differentiable_apply q).exp
  · exact differentiable_apply answer

/-- **What a change of the scores takes off the cross-entropy at most.** -/
lemma crossEntropy_sub_le {ι : Type*} [Fintype ι] (scores change : ι → ℝ) (answer : ι) :
    crossEntropy scores answer - √(2 * ∑ q, change q ^ 2) ≤
      crossEntropy (scores + change) answer := by
  classical
  obtain ⟨least, -, below⟩ := exists_min_image univ change ⟨answer, mem_univ answer⟩
  have grown : Real.exp (change least) * ∑ q, Real.exp (scores q) ≤
      ∑ q, Real.exp ((scores + change) q) := by
    rw [mul_sum]
    refine sum_le_sum fun q member => ?_
    rw [← Real.exp_add, Pi.add_apply]
    exact Real.exp_le_exp.mpr (by linarith [below q member])
  have logs := Real.log_le_log (mul_pos (Real.exp_pos _) (sum_exp_pos scores answer)) grown
  rw [Real.log_mul (Real.exp_pos _).ne' (sum_exp_pos scores answer).ne', Real.log_exp] at logs
  have apart : (change answer - change least) ^ 2 ≤ 2 * ∑ q, change q ^ 2 := by
    rcases eq_or_ne answer least with same | other
    · rw [same, sub_self]
      exact le_trans (by norm_num) (mul_nonneg two_pos.le (sum_nonneg fun q _ => sq_nonneg _))
    · have two : change answer ^ 2 + change least ^ 2 ≤ ∑ q, change q ^ 2 := by
        rw [← sum_pair (f := fun q => change q ^ 2) other]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun q _ _ => sq_nonneg _
      nlinarith [sq_nonneg (change answer + change least)]
  have root := (abs_le.mp (Real.abs_le_sqrt apart)).2
  simp only [crossEntropy, Pi.add_apply] at logs ⊢
  linarith

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **The training loss**: the mean cross-entropy over the seen pairs, at the answer `x + c`. -/
noncomputable def seenLoss (seen : Finset (G × G)) (scores : Scores G) : ℝ :=
  (∑ pair ∈ seen, crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2)) / #seen

lemma differentiable_seenLoss (seen : Finset (G × G)) : Differentiable ℝ (seenLoss seen) := by
  have total : Differentiable ℝ fun scores : Scores G =>
      ∑ pair ∈ seen, crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2) := by
    refine Differentiable.fun_sum fun pair _ => ?_
    have read : Differentiable ℝ fun scores : Scores G => scores pair.1 pair.2 := by fun_prop
    exact (differentiable_crossEntropy (pair.1 + pair.2)).comp read
  have same : seenLoss seen = fun scores : Scores G =>
      (∑ pair ∈ seen, crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2)) * (#seen : ℝ)⁻¹ :=
    funext fun scores => div_eq_mul_inv _ _
  rw [same]
  exact total.mul_const _

lemma analyticOnNhd_seenLoss (seen : Finset (G × G)) :
    AnalyticOnNhd ℝ (seenLoss seen) Set.univ := by
  have entry : ∀ x c q : G, AnalyticOnNhd ℝ (fun scores : Scores G => scores x c q) Set.univ :=
    fun x c q => ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : G => ℝ) q).comp
      ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : G => G → ℝ) c).comp
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : G => G → G → ℝ) x))).analyticOnNhd _
  have each : ∀ pair : G × G, AnalyticOnNhd ℝ (fun scores : Scores G =>
      crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2)) Set.univ := fun pair => by
    have total : AnalyticOnNhd ℝ (fun scores : Scores G =>
        ∑ q, Real.exp (scores pair.1 pair.2 q)) Set.univ :=
      Finset.analyticOnNhd_fun_sum _ fun q _ => (entry _ _ q).rexp
    exact (analyticOnNhd_log.comp total fun scores _ =>
      sum_exp_pos (scores pair.1 pair.2) (pair.1 + pair.2)).sub (entry _ _ _)
  have whole : AnalyticOnNhd ℝ (fun scores : Scores G =>
      ∑ pair ∈ seen, crossEntropy (scores pair.1 pair.2) (pair.1 + pair.2)) Set.univ :=
    Finset.analyticOnNhd_fun_sum _ fun pair _ => each pair
  exact whole.div_const

lemma seenLoss_nonneg (seen : Finset (G × G)) (scores : Scores G) : 0 ≤ seenLoss seen scores :=
  div_nonneg (sum_nonneg fun _ _ => DirichletClocks.crossEntropy_nonneg _ _) (Nat.cast_nonneg _)

/-- The slope of the cross-entropy along a line of scores. -/
lemma hasDerivAt_crossEntropy_line {ι : Type*} [Fintype ι] (scores change : ι → ℝ) (answer : ι) :
    HasDerivAt (fun height : ℝ => crossEntropy (scores + height • change) answer)
      ((∑ q, Real.exp (scores q) * change q) / ∑ q, Real.exp (scores q) - change answer) 0 := by
  have line : ∀ q, HasDerivAt (fun height : ℝ => scores q + height * change q) (change q) 0 :=
    fun q => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (change q)).const_add (scores q)
  have total : HasDerivAt (fun height : ℝ => ∑ q, Real.exp (scores q + height * change q))
      (∑ q, Real.exp (scores q) * change q) 0 :=
    (HasDerivAt.fun_sum fun q _ => (line q).exp).congr_deriv (by simp)
  have logs := total.log (by simpa using (sum_exp_pos scores answer).ne')
  refine (logs.sub (line answer)).congr_deriv ?_
  simp

/-- **The slope of the training loss.** -/
theorem fderiv_seenLoss (seen : Finset (G × G)) (scores change : Scores G) :
    fderiv ℝ (seenLoss seen) scores change =
      (∑ pair ∈ seen, ((∑ q, Real.exp (scores pair.1 pair.2 q) * change pair.1 pair.2 q) /
        ∑ q, Real.exp (scores pair.1 pair.2 q) - change pair.1 pair.2 (pair.1 + pair.2))) /
          #seen :=
  (hasDerivAt_line (differentiable_seenLoss seen scores) change).unique
    ((HasDerivAt.fun_sum fun pair _ => hasDerivAt_crossEntropy_line (scores pair.1 pair.2)
      (change pair.1 pair.2) (pair.1 + pair.2)).div_const _)

/-- **What a change of the scores takes off the training loss at most.** -/
lemma seenLoss_sub_le (seen : Finset (G × G)) (scores change : Scores G) :
    seenLoss seen scores - √(2 * (∑ x, ∑ c, ∑ q, change x c q ^ 2) / #seen) ≤
      seenLoss seen (scores + change) := by
  rcases seen.eq_empty_or_nonempty with none | some
  · simp [none, seenLoss]
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  have each := sum_le_sum fun pair (_ : pair ∈ seen) =>
    crossEntropy_sub_le (scores pair.1 pair.2) (change pair.1 pair.2) (pair.1 + pair.2)
  rw [sum_sub_distrib] at each
  have squares : ∑ pair ∈ seen, 2 * ∑ q, change pair.1 pair.2 q ^ 2 ≤
      2 * ∑ x, ∑ c, ∑ q, change x c q ^ 2 := by
    rw [← mul_sum, ← Fintype.sum_prod_type' fun x c => ∑ q, change x c q ^ 2]
    exact mul_le_mul_of_nonneg_left (sum_le_univ_sum_of_nonneg fun pair =>
      sum_nonneg fun q _ => sq_nonneg _) two_pos.le
  have roots : ∑ pair ∈ seen, √(2 * ∑ q, change pair.1 pair.2 q ^ 2) ≤
      √(#seen * (2 * ∑ x, ∑ c, ∑ q, change x c q ^ 2)) := by
    refine Real.le_sqrt_of_sq_le (le_trans sq_sum_le_card_mul_sum_sq ?_)
    refine mul_le_mul_of_nonneg_left (le_trans (le_of_eq ?_) squares) count.le
    exact sum_congr rfl fun pair _ => Real.sq_sqrt (by positivity)
  have divided : √(2 * (∑ x, ∑ c, ∑ q, change x c q ^ 2) / #seen) =
      √(#seen * (2 * ∑ x, ∑ c, ∑ q, change x c q ^ 2)) / #seen := by
    rw [eq_div_iff count.ne']
    nth_rewrite 2 [← Real.sqrt_sq count.le]
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  rw [divided, seenLoss, seenLoss, ← sub_div]
  refine div_le_div_of_nonneg_right ?_ count.le
  exact (sub_le_sub_left roots _).trans each

/-- **On every recorded split the table of one unit for each seen pair is no local minimum** of the
mean cross-entropy on the seen pairs plus the weight decay, at any decay but zero, the recorded
`0.01` included. The units of a table here read `x` alone and `c` alone in any way, and write one
number at the answer and another elsewhere, not both zero. The weights are real and may all move.

**Such a table is not at rest to begin with**, if its units read one pair each (`NotAtRest.lean`), so
for those the first derivative says it already. The table that is at rest near them, with the pairs
of a recorded split hidden, is no such layer, and of it nothing is said here. Nor is anything said of
the trained network, whose decay is not a term of the loss. -/
theorem recorded_table_not_isLocalMin (seed : Fin 10) (reads others : ZMod 97 → ZMod 97 → ℝ)
    {top bottom : ℝ} (peaked : top ≠ 0 ∨ bottom ≠ 0) {decay : ℝ} (decays : decay ≠ 0) :
    ¬IsLocalMin (objective (seenLoss (TablePrice.recordedSeen seed)) decay)
      (pairTable (TablePrice.recordedSeen seed) reads others (peak top bottom)) := by
  have : Fact (1 < 97) := ⟨by norm_num⟩
  refine pairTable_not_isLocalMin TablePrice.odd_card ?_ reads others peaked decays
    (differentiable_seenLoss _ _)
  rw [(TablePrice.recorded_spread seed).1, Fintype.card_prod, ZMod.card]
  norm_num

/-- The plain table of seed 4 that writes the label at the height `3`, at the recorded decay. -/
example := recorded_table_not_isLocalMin 4 (peak 1 0) (peak 1 0) (top := 3) (bottom := 0)
  (.inl three_ne_zero) (decay := 1 / 100) (by norm_num)

end Transformer.TwoBases.TableAtRest
