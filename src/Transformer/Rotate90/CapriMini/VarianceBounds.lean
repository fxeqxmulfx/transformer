module

public import Transformer.Rotate90.CapriMini.Bounds
public import Transformer.Grokking.AdamW.ScalarRecurrence
public import Mathlib.Analysis.Complex.Norm

/-!
# Replay the root of AdamW's second buffer

The scalar recurrence used by capri-mini is in
`experiments/rotate90_analytic/src/stacks/program.rs`. The square root
of the retained variance can be updated as a two-dimensional Euclidean
norm. Its centered error is bounded by the norm of the scaled input
errors, including near zero variance.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

/-- The actual next square root of the uncorrected variance buffer. -/
noncomputable def rootVarianceStep (beta root gradient : ℝ) : ℝ :=
  Real.sqrt (beta * root ^ 2 + (1 - beta) * gradient ^ 2)

/-- The root recurrence follows from the unmodified scalar AdamW step. -/
theorem rootVarianceStep_eq (b1 b2 eps decay rate g : ℝ) (s : ScalarState)
    (hv : 0 ≤ s.variance) :
    rootVarianceStep b2 (Real.sqrt s.variance) g =
      Real.sqrt (scalarNativeStep b1 b2 eps decay rate s g).variance := by
  unfold rootVarianceStep
  rw [Real.sq_sqrt hv]
  rfl

example : rootVarianceStep (1/2) (Real.sqrt 0) 1 =
    Real.sqrt (scalarNativeStep (9/10) (1/2) (1/100000000) 0 1 (seededScalarState 0) 1).variance :=
  rootVarianceStep_eq (9/10) (1/2) (1/100000000) 0 1 1
    (seededScalarState 0) (by norm_num [seededScalarState])

/-- A centered perturbation estimate for the root buffer. The estimate
is uniform even when the true variance and gradient both vanish. -/
theorem rootVarianceStep_error (beta u v g h : ℝ) (hb : 0 ≤ beta) (h1 : beta ≤ 1) :
    |rootVarianceStep beta u g - rootVarianceStep beta v h| ≤
      rootVarianceStep beta (u - v) (g - h) := by
  let embed (r x : ℝ) : ℂ := ⟨Real.sqrt beta * r, Real.sqrt (1 - beta) * x⟩
  have norm_eq (r x : ℝ) : ‖embed r x‖ = rootVarianceStep beta r x := by
    rw [Complex.norm_def, Complex.normSq_apply, rootVarianceStep]
    congr 1
    change (Real.sqrt beta * r) * (Real.sqrt beta * r) +
      (Real.sqrt (1 - beta) * x) * (Real.sqrt (1 - beta) * x) = _
    rw [← pow_two, ← pow_two (Real.sqrt (1 - beta) * x), mul_pow, mul_pow,
      Real.sq_sqrt hb, Real.sq_sqrt (sub_nonneg.mpr h1)]
  have sub_eq : embed u g - embed v h = embed (u - v) (g - h) := by
    apply Complex.ext <;> simp [embed, mul_sub]
  simpa only [norm_eq, sub_eq] using abs_norm_sub_norm_le (embed u g) (embed v h)

example : |rootVarianceStep (95/100) 0 1 - rootVarianceStep (95/100) 0 0| ≤
    rootVarianceStep (95/100) (0 - 0) (1 - 0) :=
  rootVarianceStep_error _ _ _ _ _ (by norm_num) (by norm_num)

/-- Evaluate the root variance recurrence with outward arithmetic,
clamping a squared interval to its known nonnegative range. -/
def rootVarianceBounds {bits : ℕ} (beta root gradient : DyadicBounds bits) : DyadicBounds bits :=
  let mix := (DyadicBounds.exact 1 bits).add beta.neg
  ((beta.mul (root.mul root).relu).add (mix.mul (gradient.mul gradient).relu)).sqrt

theorem rootVarianceBounds_sound {bits : ℕ} {B S G : DyadicBounds bits} {beta s g : ℝ}
    (hB : B.Holds beta) (hS : S.Holds s) (hG : G.Holds g)
    (hb : 0 ≤ beta) (h1 : beta ≤ 1) :
    (rootVarianceBounds B S G).Holds (rootVarianceStep beta s g) := by
  have hone : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
    simpa using DyadicBounds.exact_sound 1 bits
  have hm : ((DyadicBounds.exact 1 bits).add B.neg).Holds (1 - beta) := by
    simpa only [sub_eq_add_neg] using DyadicBounds.add_sound hone (DyadicBounds.neg_sound hB)
  have hh {X : DyadicBounds bits} {x : ℝ} (h : X.Holds x) :
      (X.mul X).relu.Holds (x ^ 2) := by
    simpa [pow_two, max_eq_right (mul_self_nonneg x)] using
      DyadicBounds.relu_sound (DyadicBounds.mul_sound h h)
  exact DyadicBounds.sqrt_sound
    (DyadicBounds.add_sound (DyadicBounds.mul_sound hB (hh hS)) (DyadicBounds.mul_sound hm (hh hG)))
    (add_nonneg (mul_nonneg hb (sq_nonneg _)) (mul_nonneg (sub_nonneg.mpr h1) (sq_nonneg _)))

example : (rootVarianceBounds (.rational 95 100 128) (.exact 0 128) (.exact 1 128)).Holds
    (rootVarianceStep (95/100) 0 1) := by
  apply rootVarianceBounds_sound
  · simpa using DyadicBounds.rational_sound 95 100 (by decide) 128
  · simpa using DyadicBounds.exact_sound 0 128
  · simpa using DyadicBounds.exact_sound 1 128
  · norm_num
  · norm_num

end Transformer.Rotate90.CapriMini
