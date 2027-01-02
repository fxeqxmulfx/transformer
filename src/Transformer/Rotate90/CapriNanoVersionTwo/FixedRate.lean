module

public import Transformer.Rotate90.CapriNanoVersionTwo.GradientProducts
public import Transformer.Rotate90.CapriNanoVersionTwo.SegmentCurvature

/-!
# A common interval of fixed steps for the addition model

Source `experiments/capri_nano/fixed_rate.md`, §§1–2. The split and the
entire initial parameter vector can be chosen after the rate bound.
The loss and the gradient are those of the actual tied residual model.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Set Filter
open scoped Topology

/-- Fixed rate note, (1). Keep the same scalar throughout the iteration. -/
noncomputable def additionFixedIterate (rate : ℝ) (training : AdditionTraining)
    (initial : AdditionWeights) : ℕ → AdditionWeights
  | 0 => initial
  | epoch + 1 =>
    let weight := additionFixedIterate rate training initial epoch
    weight - rate • gradient (additionLoss training) weight

/-- Fixed rate note, (1). The full gradient before the update, excluding
the learning rate. -/
noncomputable def additionFixedGradient (rate : ℝ) (training : AdditionTraining)
    (initial : AdditionWeights) (epoch : ℕ) : AdditionWeights :=
  gradient (additionLoss training) (additionFixedIterate rate training initial epoch)

/-- Fixed rate note, §1. Rate one recovers the unit iteration exactly. -/
theorem additionFixedIterateOne (training : AdditionTraining)
    (initial : AdditionWeights) (epoch : ℕ) :
    additionFixedIterate 1 training initial epoch = additionIterate training initial epoch := by
  induction epoch with
  | zero => rw [additionFixedIterate, additionIterate]
  | succ epoch previous =>
    rw [additionFixedIterate, additionIterate, previous]
    simp only [one_smul]

/-- Fixed rate note, (2). The correct class already contributes one of
the positive masses inside each logarithm. -/
theorem additionLossNonnegative (training : AdditionTraining) (weight : AdditionWeights) :
    0 ≤ additionLoss training weight := by
  let directions := effectiveWeights additionOffset weight
  change 0 ≤ (∑ index, additionRowLoss (training index) directions) / 4704
  apply div_nonneg _ (by norm_num)
  apply Finset.sum_nonneg
  intro index _
  let row := training index
  let answer := row.1 + row.2
  have lower := Finset.single_le_sum (s := Finset.univ)
    (f := fun token => Real.exp (additionScore row token directions))
    (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ answer)
  have estimate := Real.log_le_log (Real.exp_pos _) lower
  rw [Real.log_exp] at estimate
  exact sub_nonneg.mpr estimate

/-- Fixed rate note, (3). The smoothness bound gives a quadratic upper
model at every raw weight and for every motion. -/
theorem additionQuadraticBound :
    ∃ constant : ℝ, 0 ≤ constant ∧ ∀ training weight motion,
      additionLoss training (weight + motion) ≤ additionLoss training weight +
        inner ℝ (gradient (additionLoss training) weight) motion +
        constant / 2 * ‖motion‖ ^ 2 := by
  obtain ⟨_, _, bound, estimates⟩ := uniformAdditionSmoothness
  refine ⟨bound, NNReal.coe_nonneg _, ?_⟩
  intro training weight motion
  let objective := additionLoss training
  let line := fun time : ℝ => weight + time • motion
  let slope := fun time : ℝ => inner ℝ (gradient objective (line time)) motion
  let start := inner ℝ (gradient objective weight) motion
  let curvature := (bound : ℝ) * ‖motion‖ ^ 2
  let upper := fun time : ℝ => objective weight + start * time + curvature / 2 * time ^ 2
  have smooth : Differentiable ℝ objective :=
    ((additionMeanLossSmooth training).comp additionNormalizationSmooth).differentiable two_ne_zero
  have derivative (time : ℝ) : HasDerivAt (objective ∘ line) (slope time) time := by
    have velocity : HasDerivAt line motion time := by
      simpa only [one_smul] using ((hasDerivAt_id' time).smul_const motion).const_add weight
    simpa only [InnerProductSpace.toDual_apply_apply, slope] using
      (smooth (line time)).hasGradientAt.hasFDerivAt.comp_hasDerivAt time velocity
  have comparison (time : ℝ) (inside : time ∈ Ico (0 : ℝ) 1) :
      slope time ≤ start + curvature * time := by
    have boundAlong := (estimates training).2.2.2.dist_le_mul (line time) weight
    rw [dist_eq_norm_sub, dist_eq_norm_sub, show line time - weight = time • motion from
      add_sub_cancel_left _ _, norm_smul, Real.norm_of_nonneg inside.1] at boundAlong
    have estimate := (real_inner_le_norm (gradient objective (line time) -
      gradient objective weight) motion).trans
      (mul_le_mul_of_nonneg_right boundAlong (norm_nonneg _))
    rw [inner_sub_left] at estimate
    dsimp only [slope, start, curvature]
    linarith only [estimate]
  have upperDerivative (time : ℝ) : HasDerivAt upper (start + curvature * time) time := by
    have identity := hasDerivAt_id' time
    have computed := ((identity.const_mul start).const_add (objective weight)).fun_add
      ((identity.fun_pow 2).const_mul (curvature / 2))
    convert computed using 1
    norm_num
    ring
  have endpoint := image_le_of_deriv_right_le_deriv_boundary
    (f := objective ∘ line) (f' := slope) (a := 0) (b := 1)
    (B := upper) (B' := fun time => start + curvature * time)
    (fun time _ => (derivative time).continuousAt.continuousWithinAt)
    (fun time _ => (derivative time).hasDerivWithinAt)
    (by simp [line, upper])
    (fun time _ => (upperDerivative time).continuousAt.continuousWithinAt)
    (fun time _ => (upperDerivative time).hasDerivWithinAt)
    comparison (x := 1) (by norm_num)
  simp only [Function.comp_apply, line, one_smul, upper, start, curvature, objective,
    mul_one, one_pow] at endpoint
  linarith only [endpoint]

/-- Fixed rate note, (4). One positive threshold suffices for every
split and every weight, even if the iterates are unbounded. -/
theorem additionFixedDescent :
    ∃ threshold : ℝ, 0 < threshold ∧ ∀ rate : ℝ, 0 < rate → rate ≤ threshold →
      ∀ training weight, rate / 2 * ‖gradient (additionLoss training) weight‖ ^ 2 ≤
        additionLoss training weight -
          additionLoss training (weight - rate • gradient (additionLoss training) weight) := by
  obtain ⟨constant, nonnegative, upper⟩ := additionQuadraticBound
  have denominator : 0 < constant + 1 := by linarith
  refine ⟨1 / (constant + 1), one_div_pos.mpr denominator, ?_⟩
  intro rate positive small training weight
  have control : rate * constant ≤ 1 := by
    linarith only [(le_div_iff₀ denominator).mp small, positive]
  let direction := gradient (additionLoss training) weight
  have cost := mul_le_mul_of_nonneg_right control
    (mul_nonneg positive.le (sq_nonneg ‖direction‖))
  have step := upper training weight (-(rate • direction))
  rw [inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
    norm_neg, norm_smul, Real.norm_of_nonneg positive.le] at step
  rw [sub_eq_add_neg weight]
  dsimp only [direction] at cost step
  linarith only [step, cost]

/-- Fixed rate note, (5). All training lists and initial vectors share
a nonempty interval of step sizes. The gradient is square summable,
the mean loss converges, and the gradient tends to zero. -/
theorem additionSmallRateStationarity :
    ∃ threshold : ℝ, 0 < threshold ∧ ∀ rate : ℝ, 0 < rate → rate ≤ threshold →
      ∀ training initial,
        let energy := additionLoss training ∘ additionFixedIterate rate training initial
        let direction := additionFixedGradient rate training initial
        Antitone energy ∧ Tendsto energy atTop (𝓝 (⨅ epoch, energy epoch)) ∧
        (∀ count, ∑ epoch ∈ Finset.range count, ‖direction epoch‖ ^ 2 ≤
          additionLoss training initial / (rate / 2)) ∧
        Summable (fun epoch => ‖direction epoch‖ ^ 2) ∧
        Tendsto direction atTop (𝓝 0) := by
  obtain ⟨threshold, positive, descent⟩ := additionFixedDescent
  refine ⟨threshold, positive, ?_⟩
  intro rate step small training initial energy direction
  have decrease (epoch : ℕ) : rate / 2 * ‖direction epoch‖ ^ 2 ≤
      energy epoch - energy (epoch + 1) := by
    dsimp only [energy, Function.comp_apply, direction, additionFixedGradient]
    rw [additionFixedIterate]
    exact descent rate step small training _
  have payment : 0 < rate / 2 := by linarith
  have floor (epoch : ℕ) : 0 ≤ energy epoch := additionLossNonnegative training _
  have monotone : Antitone energy := by
    apply antitone_nat_of_succ_le
    intro epoch
    exact sub_nonneg.mp (le_trans (mul_nonneg payment.le (sq_nonneg _)) (decrease epoch))
  have bounded : BddBelow (Set.range energy) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨epoch, rfl⟩
    exact floor epoch
  refine ⟨monotone, tendsto_atTop_ciInf monotone bounded, ?_⟩
  have result := variableBlockStationarity (gradient := direction) (energy := energy)
    (boundary := fun epoch => 0 ≤ epoch) payment (by omega) (fun epoch _ => floor epoch)
    (by
      intro epoch _
      refine ⟨epoch + 1, by omega, by omega, ?_⟩
      rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
      exact decrease epoch)
  refine ⟨?_, result.2⟩
  intro count
  simpa only [energy, Function.comp_apply, additionFixedIterate, sub_zero] using result.1 count

end Transformer.Rotate90.CapriNanoVersionTwo
