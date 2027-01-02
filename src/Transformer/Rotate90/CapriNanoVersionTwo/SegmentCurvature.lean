module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Transformer.Rotate90.CapriNanoVersionTwo.VariableBlocks

/-!
# Directional control along unit gradient descent steps

Source `experiments/capri_nano/segment_curvature.md`, equations (1)–(4).
Time parametrizes a single straight step from zero to one. The derivative
of the gradient already includes the length of that step. Each step can
have a different upper bound. A cumulative bound permits occasional
steps with constants above two.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter Set
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space] [InnerProductSpace ℝ Space]

/-- Segment curvature note, (1). Bounding the derivative in the update
direction controls every pair of gradient values within that step. -/
theorem segmentGradientBound {gradient variation : ℝ → Space} {constant : ℝ}
    (derivative : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt gradient (variation time) time)
    (control : ∀ time ∈ Icc (0 : ℝ) 1, ‖variation time‖ ≤ constant * ‖gradient 0‖)
    {start finish : ℝ} (started : start ∈ Icc (0 : ℝ) 1) (finished : finish ∈ Icc (0 : ℝ) 1) :
    ‖gradient finish - gradient start‖ ≤ constant * ‖gradient 0‖ * ‖finish - start‖ :=
  (convex_Icc (𝕜 := ℝ) (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun time inside => (derivative time inside).hasDerivWithinAt) control started finished

/-- Segment curvature note, (2)–(3). Compare the loss with its quadratic
upper bound along the GD direction. This only needs first derivatives. -/
theorem segmentLossDescent {gradient variation : ℝ → Space} {loss : ℝ → ℝ} {constant : ℝ}
    (derivative : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt gradient (variation time) time)
    (control : ∀ time ∈ Icc (0 : ℝ) 1, ‖variation time‖ ≤ constant * ‖gradient 0‖)
    (slope : ∀ time ∈ Icc (0 : ℝ) 1,
      HasDerivAt loss (-inner ℝ (gradient 0) (gradient time)) time) :
    (1 - constant / 2) * ‖gradient 0‖ ^ 2 ≤ loss 0 - loss 1 := by
  let square := ‖gradient 0‖ ^ 2
  let upper := fun time : ℝ => loss 0 + (-square) * time + (constant * square / 2) * time ^ 2
  have upperDerivative (time : ℝ) :
      HasDerivAt upper (-square + constant * square * time) time := by
    have identity := hasDerivAt_id' time
    have computed := ((identity.const_mul (-square)).const_add (loss 0)).fun_add
      ((identity.fun_pow 2).const_mul (constant * square / 2))
    convert computed using 1
    norm_num
    ring
  have comparison (time : ℝ) (inside : time ∈ Ico (0 : ℝ) 1) :
      -inner ℝ (gradient 0) (gradient time) ≤ -square + constant * square * time := by
    have change := segmentGradientBound derivative control
      (start := 0) (by norm_num) (Ico_subset_Icc_self inside)
    rw [sub_zero, Real.norm_of_nonneg inside.1, norm_sub_rev] at change
    have estimate := (real_inner_le_norm (gradient 0) (gradient 0 - gradient time)).trans
      (mul_le_mul_of_nonneg_left change (norm_nonneg _))
    rw [inner_sub_right, real_inner_self_eq_norm_sq] at estimate
    dsimp [square]
    linarith only [estimate]
  have result := image_le_of_deriv_right_le_deriv_boundary
    (f := loss) (f' := fun time => -inner ℝ (gradient 0) (gradient time))
    (a := 0) (b := 1) (B := upper) (B' := fun time => -square + constant * square * time)
    (fun time inside => (slope time inside).continuousAt.continuousWithinAt)
    (fun time inside => (slope time (Ico_subset_Icc_self inside)).hasDerivWithinAt)
    (by simp [upper])
    (fun time _ => (upperDerivative time).continuousAt.continuousWithinAt)
    (fun time _ => (upperDerivative time).hasDerivWithinAt)
    comparison (x := 1) (by norm_num)
  dsimp [upper, square] at result
  linarith only [result]

/-- Segment curvature note, (4). A bounded cumulative excess suffices
for stationarity. No uniform bound below two is required at each step. -/
theorem cumulativeCurvatureStationarity
    {gradient variation : ℕ → ℝ → Space} {loss : ℕ → ℝ → ℝ}
    {constant : ℕ → ℝ} {payment budget floorValue : ℝ}
    (positive : 0 < payment)
    (bounded : ∀ epoch, floorValue ≤ loss epoch 0)
    (connected : ∀ epoch, loss epoch 1 = loss (epoch + 1) 0)
    (derivative : ∀ epoch, ∀ time ∈ Icc (0 : ℝ) 1,
      HasDerivAt (gradient epoch) (variation epoch time) time)
    (control : ∀ epoch, ∀ time ∈ Icc (0 : ℝ) 1,
      ‖variation epoch time‖ ≤ constant epoch * ‖gradient epoch 0‖)
    (slope : ∀ epoch, ∀ time ∈ Icc (0 : ℝ) 1,
      HasDerivAt (loss epoch) (-inner ℝ (gradient epoch 0) (gradient epoch time)) time)
    (cumulative : ∀ count, ∑ epoch ∈ Finset.range count,
      (constant epoch / 2 + payment - 1) * ‖gradient epoch 0‖ ^ 2 ≤ budget) :
    Summable (fun epoch => ‖gradient epoch 0‖ ^ 2) ∧
      Tendsto (fun epoch => gradient epoch 0) atTop (𝓝 0) := by
  let adjusted := fun count => loss count 0 - ∑ epoch ∈ Finset.range count,
    (constant epoch / 2 + payment - 1) * ‖gradient epoch 0‖ ^ 2
  have below (epoch : ℕ) : floorValue - budget ≤ adjusted epoch := by
    dsimp [adjusted]
    linarith only [bounded epoch, cumulative epoch]
  have decrease (epoch : ℕ) :
      payment * ‖gradient epoch 0‖ ^ 2 ≤ adjusted epoch - adjusted (epoch + 1) := by
    have step := segmentLossDescent (derivative epoch) (control epoch) (slope epoch)
    rw [connected epoch] at step
    dsimp [adjusted]
    rw [Finset.sum_range_succ]
    linarith only [step]
  refine (variableBlockStationarity (gradient := fun epoch => gradient epoch 0)
    (energy := adjusted) (boundary := fun epoch => 0 ≤ epoch) positive
    (by omega) (fun epoch _ => below epoch) ?_).2
  intro epoch _
  refine ⟨epoch + 1, by omega, by omega, ?_⟩
  rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
  exact decrease epoch

example : ‖(1 - (1 : ℝ)) - (1 - (0 : ℝ))‖ ≤ 1 * ‖1 - (0 : ℝ)‖ * ‖1 - (0 : ℝ)‖ := by
  apply segmentGradientBound (gradient := fun time : ℝ => 1 - time)
    (variation := fun _ => -1) (constant := 1) (start := 0) (finish := 1)
  · exact fun time _ => (hasDerivAt_id' time).const_sub 1
  · intros
    norm_num
  · norm_num
  · norm_num

example : (1 - (1 : ℝ) / 2) * ‖1 - (0 : ℝ)‖ ^ 2 ≤
    1 / 2 * (1 - (0 : ℝ)) ^ 2 - 1 / 2 * (1 - (1 : ℝ)) ^ 2 := by
  apply segmentLossDescent (gradient := fun time : ℝ => 1 - time)
    (variation := fun _ => -1) (loss := fun time => 1 / 2 * (1 - time) ^ 2) (constant := 1)
  · exact fun time _ => (hasDerivAt_id' time).const_sub 1
  · intros
    norm_num
  · intro time _
    convert (((hasDerivAt_id' time).const_sub 1).fun_pow 2).const_mul (1 / 2) using 1
    norm_num [Real.inner_apply]
    ring

example : Summable (fun epoch : ℕ => ‖if epoch = 0 then (1 : ℝ) else 0‖ ^ 2) ∧
    Tendsto (fun epoch : ℕ => if epoch = 0 then (1 : ℝ) else 0) atTop (𝓝 0) := by
  let gradient := fun (epoch : ℕ) (time : ℝ) => if epoch = 0 then 1 - time else 0
  have result := cumulativeCurvatureStationarity
    (gradient := gradient) (variation := fun epoch _ => if epoch = 0 then -1 else 0)
    (loss := fun epoch time => 1 / 2 * gradient epoch time ^ 2)
    (constant := fun _ => 1) (payment := 1 / 2) (floorValue := 0) (budget := 0)
    (by norm_num)
    (by intro epoch; positivity)
    (by intro epoch; simp [gradient])
    (by
      intro epoch time _
      by_cases initial : epoch = 0
      · simpa [gradient, initial] using (hasDerivAt_id' time).const_sub 1
      · simpa [gradient, initial] using hasDerivAt_const time (0 : ℝ))
    (by intro epoch time _; by_cases initial : epoch = 0 <;> norm_num [initial, gradient])
    (by
      intro epoch time _
      by_cases initial : epoch = 0
      · simp [gradient, initial]
        convert (((hasDerivAt_id' time).const_sub 1).fun_pow 2).const_mul (1 / 2) using 1
        norm_num
        ring
      · simpa [gradient, initial] using hasDerivAt_const time (0 : ℝ))
    (by intro count; norm_num)
  simpa [gradient] using result

end Transformer.Rotate90.CapriNanoVersionTwo
