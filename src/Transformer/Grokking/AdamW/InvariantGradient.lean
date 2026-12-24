module

public import Transformer.Grokking.AdamW.Rescaling
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Linear

/-!
# Gradients of losses that ignore a coordinate scale

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`.

Suppose a loss takes the same value at `w` and at `s * w`, where `s` multiplies each
coordinate by a nonzero number. Then its partial derivative along coordinate `i` at
`s * w` is the one at `w` divided by `s i` (`partialDeriv_scale`). This holds at every
point: where the loss is not differentiable, it is not differentiable at the other point
either, and both derivatives are zero by `fderiv`'s convention. With positive scales,
AdamW on such losses from `s * start` is `s` times AdamW from `start` with every
coordinate's learning rate divided by its scale, and its decay and epsilon multiplied by
it (`coordinateRun_invariant`).
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The derivative of `f` at `w` along coordinate `i`. It is zero where `f` is not
differentiable, by `fderiv`'s convention. -/
noncomputable def partialDeriv (f : (ι → ℝ) → ℝ) (w : ι → ℝ) (i : ι) : ℝ :=
  fderiv ℝ f w (Pi.single i 1)

/-- Coordinatewise multiplication by `s`, as a continuous linear map. -/
noncomputable def scaleMap (s : ι → ℝ) : (ι → ℝ) →L[ℝ] (ι → ℝ) :=
  ContinuousLinearMap.pi fun j => s j • ContinuousLinearMap.proj j

omit [Fintype ι] [DecidableEq ι] in
theorem scaleMap_apply (s w : ι → ℝ) : scaleMap s w = fun j => s j * w j := by
  funext j
  simp [scaleMap]

omit [Fintype ι] in
theorem scaleMap_single (s : ι → ℝ) (i : ι) :
    scaleMap s (Pi.single i 1) = s i • Pi.single i 1 := by
  funext j
  by_cases hj : j = i
  · subst hj
    simp [scaleMap_apply]
  · simp [scaleMap_apply, hj]

omit [Fintype ι] [DecidableEq ι] in
/-- With nonzero scales, a function that ignores `s` also ignores `1 / s`. -/
theorem invariant_inv {s : ι → ℝ} (hs : ∀ i, s i ≠ 0) {f : (ι → ℝ) → ℝ}
    (hf : ∀ w, f (fun j => s j * w j) = f w) (y : ι → ℝ) :
    f (fun j => (s j)⁻¹ * y j) = f y := by
  rw [← hf]
  congr 1
  funext j
  field_simp [hs j]

omit [Fintype ι] in
/-- The partial derivatives of a function that ignores the coordinate scale `s` are
divided by `s` at the scaled point. -/
theorem partialDeriv_scale {s : ι → ℝ} (hs : ∀ i, s i ≠ 0) {f : (ι → ℝ) → ℝ}
    (hf : ∀ w, f (fun j => s j * w j) = f w) (w : ι → ℝ) (i : ι) :
    partialDeriv f (fun j => s j * w j) i = partialDeriv f w i / s i := by
  rw [← scaleMap_apply]
  have hcomp : f ∘ scaleMap s = f := funext fun x => by simp [scaleMap_apply, hf]
  by_cases hd : DifferentiableAt ℝ f (scaleMap s w)
  · have h := hd.hasFDerivAt.comp w (scaleMap s).hasFDerivAt
    rw [hcomp] at h
    have hval := congrArg (fun L => L (Pi.single i 1)) h.fderiv
    simp only [ContinuousLinearMap.comp_apply, scaleMap_single, map_smul,
      smul_eq_mul] at hval
    rw [partialDeriv, partialDeriv, hval]
    field_simp [hs i]
  · have hw : ¬ DifferentiableAt ℝ f w := by
      intro hw
      apply hd
      have hinv : f ∘ scaleMap (fun j => (s j)⁻¹) = f :=
        funext fun y => by simp [scaleMap_apply, invariant_inv hs hf]
      have hback : scaleMap (fun j => (s j)⁻¹) (scaleMap s w) = w := by
        funext j
        simp [scaleMap_apply, inv_mul_cancel_left₀ (hs j)]
      rw [← hinv]
      exact (hback ▸ hw).comp _ (scaleMap _).differentiableAt
    rw [partialDeriv, partialDeriv, fderiv_zero_of_not_differentiableAt hd,
      fderiv_zero_of_not_differentiableAt hw]
    simp

omit [Fintype ι] in
/-- AdamW on losses that ignore the positive coordinate scale `s`: the run from
`s * start` is `s` times the run from `start` whose coordinate `i` uses learning rate
`rate / s i`, decay `s i * decay` and epsilon `s i * eps`. -/
theorem coordinateRun_invariant {s : ι → ℝ} (hs : ∀ i, 0 < s i)
    {loss : ℕ → (ι → ℝ) → ℝ} (hloss : ∀ t w, loss t (fun j => s j * w j) = loss t w)
    (b1 b2 : ℝ) (eps decay : ι → ℝ) (rate : ℕ → ι → ℝ) (start : ι → ℝ) (t : ℕ) (i : ι) :
    coordinateRun (fun n => partialDeriv (loss n)) b1 b2 eps decay rate
        (fun j => s j * start j) t i =
      (coordinateRun (fun n => partialDeriv (loss n)) b1 b2 (fun j => s j * eps j)
        (fun j => s j * decay j) (fun n j => rate n j / s j) start t i).rescale (s i) :=
  coordinateRun_rescale hs
    (fun n w j => partialDeriv_scale (fun k => (hs k).ne') (hloss n) w j) b1 b2 eps decay
    rate start t i

/-- The share of the first coordinate in the squared length ignores a common scale. -/
noncomputable def firstShare (w : Fin 2 → ℝ) : ℝ := w 0 ^ 2 / (w 0 ^ 2 + w 1 ^ 2)

theorem firstShare_scale (w : Fin 2 → ℝ) :
    firstShare (fun j => (fun _ => (2 : ℝ)) j * w j) = firstShare w := by
  simp only [firstShare, mul_pow]
  rw [← mul_add, mul_div_mul_left _ _ (by norm_num : (2 : ℝ) ^ 2 ≠ 0)]

example (w : Fin 2 → ℝ) :
    partialDeriv firstShare (fun j => (fun _ => (2 : ℝ)) j * w j) 0 =
      partialDeriv firstShare w 0 / 2 :=
  partialDeriv_scale (fun _ => two_ne_zero) firstShare_scale w 0

example (t : ℕ) (i : Fin 2) :
    coordinateRun (fun _ => partialDeriv firstShare) (9 / 10) (98 / 100)
        (fun _ => 1 / 10 ^ 8) (fun _ => 1 / 10 ^ 4) (fun _ _ => 1 / 10)
        (fun j => (fun _ => (2 : ℝ)) j * ![3, 4] j) t i =
      (coordinateRun (fun _ => partialDeriv firstShare) (9 / 10) (98 / 100)
        (fun j => (fun _ => (2 : ℝ)) j * (1 / 10 ^ 8))
        (fun j => (fun _ => (2 : ℝ)) j * (1 / 10 ^ 4))
        (fun _ j => 1 / 10 / (fun _ => (2 : ℝ)) j) ![3, 4] t i).rescale 2 :=
  coordinateRun_invariant (fun _ => two_pos) (fun _ => firstShare_scale) _ _ _ _ _ _ t i

end Transformer.Grokking.AdamW
