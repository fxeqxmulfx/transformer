module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.FDeriv.Equiv

/-!
# Weights of which some have a scale that the scores do not see

Source: `experiments/capri_milli_mixed/README.md`, § *How the decay does it: by the size of the
steps*. An RMSNorm follows the table, Q, K, V, Out and Down of Capri-Milli, so the scores are the
same when all of these, the `hidden` weights, are multiplied by one `c > 0`. The scores do see the
scale of the others: Up, the gains and the offsets.

* `sum_mul_coordinateGradient`: the gradient is at a right angle to the hidden weights, so their
  decay, which pulls along them, moves no function of the scores.
* `coordinateGradient_scaled`: with the hidden weights multiplied by `c`, the gradient is divided by
  `c` on them and is the same on the others.

`HiddenDecay.lean` has what AdamW's decay of the hidden weights does in such a network. The `ε` of
Capri-Milli's RMSNorms is outside the hypothesis.
-/

@[expose] public section

namespace Transformer.TwoBases

variable {ι : Type*} (hidden : ι → Prop) [DecidablePred hidden]

/-- The weights `w` with the hidden ones multiplied by `c`. -/
def scaled (c : ℝ) (w : ι → ℝ) : ι → ℝ := fun i => if hidden i then c * w i else w i

/-- A function of the weights that does not see the common scale of the hidden ones. -/
def HidesScale {α : Type*} (score : (ι → ℝ) → α) : Prop :=
  ∀ c : ℝ, 0 < c → ∀ w, score (scaled hidden c w) = score w

section Gradient

variable [Fintype ι] [DecidableEq ι]

/-- The gradient of `loss` at `w`, coordinate by coordinate. -/
noncomputable def coordinateGradient (loss : (ι → ℝ) → ℝ) (w : ι → ℝ) (i : ι) : ℝ :=
  fderiv ℝ loss w (Pi.single i 1)

/-- `scaled` as a linear equivalence, for `c ≠ 0`. -/
noncomputable def scaledEquiv (c : ℝ) (hc : c ≠ 0) : (ι → ℝ) ≃L[ℝ] (ι → ℝ) :=
  ContinuousLinearEquiv.piCongrRight fun i =>
    if hidden i then ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 c hc)
    else ContinuousLinearEquiv.refl ℝ ℝ

omit [Fintype ι] [DecidableEq ι] in
lemma scaledEquiv_apply {c : ℝ} (hc : c ≠ 0) (w : ι → ℝ) :
    scaledEquiv hidden c hc w = scaled hidden c w := by
  funext i
  by_cases h : hidden i <;> simp [scaledEquiv, scaled, h, mul_comm]

variable {hidden}

/-- **The gradient is divided by the scale on the hidden weights, and the same on the others.** -/
theorem coordinateGradient_scaled {loss : (ι → ℝ) → ℝ} (hloss : HidesScale hidden loss) {c : ℝ}
    (hc : 0 < c) (w : ι → ℝ) (i : ι) : coordinateGradient loss (scaled hidden c w) i =
      if hidden i then coordinateGradient loss w i / c else coordinateGradient loss w i := by
  have hsame : loss ∘ scaledEquiv hidden c hc.ne' = loss := funext fun v => by
    rw [Function.comp_apply, scaledEquiv_apply, hloss c hc]
  have h := (scaledEquiv hidden c hc.ne').comp_right_fderiv (f := loss) (x := w)
  rw [hsame, scaledEquiv_apply] at h
  have hsingle : scaledEquiv hidden c hc.ne' (Pi.single i 1) =
      (if hidden i then c else 1) • (Pi.single i 1 : ι → ℝ) := by
    rw [scaledEquiv_apply]
    funext j
    by_cases hj : j = i
    · subst hj
      simp [scaled]
    · simp [scaled, hj]
  have hvalue : coordinateGradient loss w i =
      (if hidden i then c else 1) * coordinateGradient loss (scaled hidden c w) i := by
    rw [coordinateGradient, h, ContinuousLinearMap.comp_apply, ContinuousLinearEquiv.coe_coe,
      hsingle, map_smul, smul_eq_mul, coordinateGradient]
  rw [hvalue]
  by_cases hi : hidden i <;> simp [hi, hc.ne']

/-- **The gradient is at a right angle to the hidden weights** (Euler). -/
theorem sum_mul_coordinateGradient {loss : (ι → ℝ) → ℝ} (hloss : HidesScale hidden loss)
    (w : ι → ℝ) : ∑ i, (if hidden i then w i else 0) * coordinateGradient loss w i = 0 := by
  set part : ι → ℝ := fun i => if hidden i then w i else 0 with hpart
  have hradial : fderiv ℝ loss w part = 0 := by
    by_cases hdifferentiable : DifferentiableAt ℝ loss w
    · have hmoved : ∀ c : ℝ, scaled hidden c w = w + (c - 1) • part := fun c => by
        funext i
        by_cases hi : hidden i
        · simp [scaled, hpart, hi]
          ring
        · simp [scaled, hpart, hi]
      have hray : HasDerivAt (fun c : ℝ => scaled hidden c w) part 1 := by
        rw [funext hmoved]
        simpa using (((hasDerivAt_id (1 : ℝ)).sub_const 1).smul_const part).const_add w
      have hloss' : HasDerivAt (fun c : ℝ => loss (scaled hidden c w)) (fderiv ℝ loss w part) 1 :=
        hdifferentiable.hasFDerivAt.comp_hasDerivAt_of_eq 1 hray (by simp [hmoved])
      have hsame : (fun c : ℝ => loss (scaled hidden c w)) =ᶠ[nhds 1] fun _ => loss w := by
        filter_upwards [eventually_gt_nhds zero_lt_one] with c hc using hloss c hc w
      exact (hloss'.congr_of_eventuallyEq hsame.symm).unique (hasDerivAt_const 1 (loss w))
    · simp [fderiv_zero_of_not_differentiableAt hdifferentiable]
  have hsum : ∑ i, part i • (Pi.single i 1 : ι → ℝ) = part := by
    simp [← Pi.single_smul, Finset.univ_sum_single]
  calc ∑ i, part i * coordinateGradient loss w i
      = ∑ i, fderiv ℝ loss w (part i • Pi.single i 1) :=
        Finset.sum_congr rfl fun i _ => by rw [map_smul, smul_eq_mul, coordinateGradient]
    _ = fderiv ℝ loss w part := by rw [← map_sum, hsum]
    _ = 0 := hradial

end Gradient

/-- The share of one of two hidden weights in the sum of their squares, times a third weight that is
seen: a score with a row under an RMSNorm and a gain. -/
lemma hidesScale_gain : HidesScale (fun i : Fin 3 => i ≠ 2)
    fun w : Fin 3 → ℝ => w 2 * (w 0 ^ 2 / (w 0 ^ 2 + w 1 ^ 2)) := by
  intro c hc w
  have h0 : scaled (fun i : Fin 3 => i ≠ 2) c w 0 = c * w 0 := by simp [scaled]
  have h1 : scaled (fun i : Fin 3 => i ≠ 2) c w 1 = c * w 1 := by simp [scaled]
  have h2 : scaled (fun i : Fin 3 => i ≠ 2) c w 2 = w 2 := by simp [scaled]
  simp only [h0, h1, h2, mul_pow, ← mul_add]
  rw [mul_div_mul_left _ _ (pow_pos hc 2).ne']

example (w : Fin 3 → ℝ) := sum_mul_coordinateGradient hidesScale_gain w

end Transformer.TwoBases
