module

public import Transformer.Grokking.AdamW.DecayCoordinates
public import Mathlib.Analysis.Calculus.FDeriv.Equiv
public import Mathlib.Analysis.Calculus.Deriv.Mul

/-!
# Weight decay on weights whose scale the scores do not see is a growing rate

Source: `experiments/capri_milli_mixed/README.md`, § *How the decay does it: by the size of the
steps*. An RMSNorm follows the table, Q, K, V, Out and Down of Capri-Milli, so the scores are the
same at `w` and at `c • w` for every `c > 0`. What then does AdamW's decay do to them?

* `sum_mul_coordinateGradient`: the gradient is at a right angle to the weights, so the decay's own
  pull, along them, moves no function of the scores.
* `coordinateGradient_smul`: the gradient at `c • w` is the one at `w` divided by `c`.
* `coordinateRun_eq_grownRun`: the run with the decay is, at every update `t`,
  `(1 − rate · decay)^t` times a run without any decay, whose rate grows by `1 / (1 − rate · decay)`
  an update.
* `score_coordinateRun`: so the two have the same scores at every update. The decay shrinks nothing
  that the scores see; what it sets is the size of the steps against the weights.

Li and Arora, arXiv 1910.07454, have this for SGD with momentum. For AdamW it is exact once the two
moments and `ε`, which are in the units of a gradient, follow the scale: `grownRun` multiplies the
moments that it carries over by `1 − rate · decay` and its square, and `ε` by
`(1 − rate · decay)^t`. The run `--then-decay rate` of the experiment leaves them alone; there
`1 − rate · decay = 0.9999`, and the moments forget a batch in 10 and 50 updates. Up, the gains and
the offsets of Capri-Milli, whose scale the scores see, and the `ε` of its RMSNorms are outside the
hypothesis.
-/

@[expose] public section

namespace Transformer.TwoBases

open Grokking.AdamW

variable {ι : Type*}

/-- A function of the weights that does not see their scale. -/
def HidesScale {α : Type*} (score : (ι → ℝ) → α) : Prop :=
  ∀ c : ℝ, 0 < c → ∀ w, score (c • w) = score w

section Gradient

variable [Fintype ι] [DecidableEq ι]

/-- The gradient of `loss` at `w`, coordinate by coordinate. -/
noncomputable def coordinateGradient (loss : (ι → ℝ) → ℝ) (w : ι → ℝ) (i : ι) : ℝ :=
  fderiv ℝ loss w (Pi.single i 1)

/-- **The gradient is at a right angle to the weights** (Euler). -/
theorem sum_mul_coordinateGradient {loss : (ι → ℝ) → ℝ} (hloss : HidesScale loss) (w : ι → ℝ) :
    ∑ i, w i * coordinateGradient loss w i = 0 := by
  have hradial : fderiv ℝ loss w w = 0 := by
    by_cases hdifferentiable : DifferentiableAt ℝ loss w
    · have hray : HasDerivAt (fun c : ℝ => c • w) w 1 := by
        simpa using (hasDerivAt_id (1 : ℝ)).smul_const w
      have hmoved : HasDerivAt (fun c : ℝ => loss (c • w)) (fderiv ℝ loss w w) 1 :=
        hdifferentiable.hasFDerivAt.comp_hasDerivAt_of_eq 1 hray (one_smul ℝ w).symm
      have hsame : (fun c : ℝ => loss (c • w)) =ᶠ[nhds 1] fun _ => loss w := by
        filter_upwards [eventually_gt_nhds zero_lt_one] with c hc using hloss c hc w
      exact (hmoved.congr_of_eventuallyEq hsame.symm).unique (hasDerivAt_const 1 (loss w))
    · simp [fderiv_zero_of_not_differentiableAt hdifferentiable]
  have hsum : ∑ i, w i • (Pi.single i 1 : ι → ℝ) = w := by
    simp [← Pi.single_smul, Finset.univ_sum_single]
  rw [← hradial]
  conv_rhs => rw [← hsum, map_sum]
  simp [coordinateGradient, hsum]

/-- **The gradient of a loss that does not see the scale goes as one over the scale.** -/
theorem coordinateGradient_smul {loss : (ι → ℝ) → ℝ} (hloss : HidesScale loss) {c : ℝ} (hc : 0 < c)
    (w : ι → ℝ) (i : ι) : coordinateGradient loss (c • w) i = coordinateGradient loss w i / c := by
  have h := fderiv_comp_smul (f := loss) (x := w) c
  rw [funext (hloss c hc)] at h
  rw [coordinateGradient, coordinateGradient, h]
  simp [hc.ne']

end Gradient

/-- AdamW without decay whose rate grows by `1 / shrink` an update. The moments that it carries
over, and `ε`, follow the units of the gradient. -/
noncomputable def grownRun (gradient : ℕ → (ι → ℝ) → ι → ℝ) (b1 b2 eps rate shrink : ℝ)
    (start : ι → ℝ) : ℕ → ι → ScalarState
  | 0 => fun i => seededScalarState (start i)
  | t + 1 => fun i =>
      let state := grownRun gradient b1 b2 eps rate shrink start t
      (scalarNativeStep b1 b2 (shrink ^ t * eps) 0 (rate / shrink ^ (t + 1)) (state i)
        (gradient t (fun j => (state j).parameter) i)).scaleMoments shrink

/-- **AdamW's decay is a growing rate**: with gradients that go as one over the scale, the run with
the decay is `(1 − rate · decay)^t` times the run without it whose rate grows. -/
theorem coordinateRun_eq_grownRun {gradient : ℕ → (ι → ℝ) → ι → ℝ}
    (hgradient : ∀ t (c : ℝ), 0 < c → ∀ w i, gradient t (c • w) i = gradient t w i / c)
    (b1 b2 eps : ℝ) {decay rate : ℝ} (hshrink : rate * decay < 1) (start : ι → ℝ) (t : ℕ) (i : ι) :
    coordinateRun gradient b1 b2 (fun _ => eps) (fun _ => decay) (fun _ _ => rate) start t i =
      (grownRun gradient b1 b2 eps rate (1 - rate * decay) start t i).rescale
        ((1 - rate * decay) ^ t) := by
  have hpos : 0 < 1 - rate * decay := by linarith
  induction t generalizing i with
  | zero => simp [coordinateRun, grownRun, ScalarState.rescale]
  | succ t ih =>
    have hc := pow_pos hpos t
    have hparameter : (fun j => (coordinateRun gradient b1 b2 (fun _ => eps) (fun _ => decay)
        (fun _ _ => rate) start t j).parameter) = (1 - rate * decay) ^ t •
          fun j => (grownRun gradient b1 b2 eps rate (1 - rate * decay) start t j).parameter := by
      funext j
      rw [ih j]
      rfl
    simp only [coordinateRun, grownRun]
    rw [hparameter, hgradient t _ hc, ih i, scalarNativeStep_decay_coordinates hc
      (pow_pos hpos (t + 1)) b1 b2 eps decay rate (rate / (1 - rate * decay) ^ (t + 1)) _ _
      (by field_simp) (pow_succ _ _), pow_succ, mul_div_cancel_left₀ _ hc.ne']

/-- **So the scores of the two runs are the same**, at every update. -/
theorem score_coordinateRun [Fintype ι] [DecidableEq ι] {α : Type*} {score : (ι → ℝ) → α}
    (hscore : HidesScale score) {loss : ℕ → (ι → ℝ) → ℝ} (hloss : ∀ t, HidesScale (loss t))
    (b1 b2 eps : ℝ) {decay rate : ℝ} (hshrink : rate * decay < 1) (start : ι → ℝ) (t : ℕ) :
    score (fun i => (coordinateRun (fun t => coordinateGradient (loss t)) b1 b2 (fun _ => eps)
        (fun _ => decay) (fun _ _ => rate) start t i).parameter) =
      score (fun i => (grownRun (fun t => coordinateGradient (loss t)) b1 b2 eps rate
        (1 - rate * decay) start t i).parameter) := by
  rw [← hscore ((1 - rate * decay) ^ t) (pow_pos (by linarith) t)
    fun i => (grownRun _ _ _ _ _ _ _ _ i).parameter]
  congr 1
  funext i
  rw [coordinateRun_eq_grownRun (fun t c hc => coordinateGradient_smul (hloss t) hc) b1 b2 eps
    hshrink]
  rfl

/-- The share of one of two weights in the sum of their squares does not see their scale. -/
lemma hidesScale_share : HidesScale fun w : Fin 2 → ℝ => w 0 ^ 2 / (w 0 ^ 2 + w 1 ^ 2) := by
  intro c hc w
  simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_add]
  exact mul_div_mul_left _ _ (pow_pos hc 2).ne'

/-- At Capri-Milli's betas, `ε`, rate and decay. -/
example (start : Fin 2 → ℝ) (t : ℕ) :=
  score_coordinateRun hidesScale_share (fun _ => hidesScale_share) (9 / 10) (98 / 100) (1 / 10 ^ 8)
    (decay := 1 / 100) (rate := 1 / 100) (by norm_num) start t

end Transformer.TwoBases
