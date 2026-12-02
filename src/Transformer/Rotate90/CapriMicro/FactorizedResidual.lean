module

public import Transformer.Rotate90.CapriMicro.RowAdjoint
public import Transformer.Rotate90.CapriMicro.BlockMargins
public import Transformer.Rotate90.CapriMicro.Continuity
public import Transformer.Grokking.FlatSpectrum.Training.OffsetCode
public import Transformer.Grokking.FlatSpectrum.Training.MovingGradient

/-!
# Capri Micro with a factorized residual before the tied readout

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stages 3 and 4.
The auxiliary product writes to one adjacent channel pair after the Capri stack.
The gradient of the shared embedding includes its readout of this write.
At a fixed backbone the hybrid loss is an offset cross-entropy of the product, convex
in it. Its gradient is continuous in the backbone and bounded by `2 √(2 · pairs)`, since
the readout rows are normalized. So the moving-field form of WD4 applies to a convergent
joint run (`residualRun_nuclearMin_of_tendsto`).
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Matrix Filter Topology
open Grokking.FlatSpectrum.Training
open CapriNorm (rows logits rowPullback)
open CapriMini (softmaxValue)
open CapriMini.Paired (lossCotangent rmsTangent)

variable {pairs ffnWidth depth : ℕ+} {k : Type*} [Fintype k]

/-- The factorized product uses the two readout weights of one adjacent pair. -/
noncomputable def residualCode (w : Weights pairs ffnWidth depth) (pair : Fin pairs)
    (q : Token) : ℂ :=
  ⟨rows w q (pair, 0), rows w q (pair, 1)⟩

/-- The extra class score from writing a complex number into that pair. -/
noncomputable def residualScore (w : Weights pairs ffnWidth depth) (pair : Fin pairs)
    (R : Matrix Token Token ℂ) (a b q : Token) : ℝ :=
  (star (residualCode w pair q) * R a b).re

/-- The hybrid uses the exact shared Capri readout on the augmented hidden state. -/
noncomputable def residualLogits (w : Weights pairs ffnWidth depth) (pair : Fin pairs)
    (R : Matrix Token Token ℂ) (a b q : Token) : ℝ :=
  logits w a b q + residualScore w pair R a b q

/-- Mean observed loss for the auxiliary product at a given backbone. -/
noncomputable def residualLoss (observed : Finset (Token × Token)) (label : Token × Token → Token)
    (w : Weights pairs ffnWidth depth) (pair : Fin pairs) (R : Matrix Token Token ℂ) : ℝ :=
  (∑ cell ∈ observed,
    Landscape.Neural.crossEntropy (residualLogits w pair R cell.1 cell.2) (label cell)) /
      observed.card

/-- The softmax residual of a single augmented row. -/
noncomputable def residualCotangent (label : Token × Token → Token)
    (w : Weights pairs ffnWidth depth) (pair : Fin pairs) (R : Matrix Token Token ℂ)
    (cell : Token × Token) : Token → ℝ :=
  lossCotangent (softmaxValue (residualLogits w pair R cell.1 cell.2)) (label cell)

/-- The derivative of the observed loss with respect to the auxiliary product. -/
noncomputable def residualProductGradient (observed : Finset (Token × Token))
    (label : Token × Token → Token) (w : Weights pairs ffnWidth depth) (pair : Fin pairs)
    (R : Matrix Token Token ℂ) : Matrix Token Token ℂ :=
  (observed.card : ℝ)⁻¹ • ∑ cell ∈ observed, ∑ q : Token,
    residualCotangent label w pair R cell q • codedProbe (residualCode w pair) cell q

/-- Backpropagation through the backbone and the extra use of its normalized
readout row. Each use of the shared embedding contributes to its update. -/
noncomputable def residualRowGradient (label : Token × Token → Token)
    (w : Weights pairs ffnWidth depth) (pair : Fin pairs) (R : Matrix Token Token ℂ)
    (cell : Token × Token) : Weights pairs ffnWidth depth :=
  let d := residualCotangent label w pair R cell
  let z := R cell.1 cell.2
  fun coordinate =>
    rowPullback w cell.1 cell.2 d coordinate + match coordinate with
    | .inl (q, i) =>
        rmsTangent (CapriMini.Projected.embedding w q) (fun j =>
          if j.1 = pair then d q * (if j.2 = 0 then z.re else z.im) else 0) i
    | .inr _ => 0

/-- All parameters are updated from the same full batch and old state. -/
noncomputable def residualStep (observed : Finset (Token × Token)) (label : Token × Token → Token)
    (pair : Fin pairs) (lam decay η : ℝ)
    (state : Weights pairs ffnWidth depth × (Matrix Token k ℂ × Matrix Token k ℂ)) :
    Weights pairs ffnWidth depth × (Matrix Token k ℂ × Matrix Token k ℂ) :=
  let (w, factors) := state
  let R := factors.1 * factors.2ᴴ
  (fun i => w i - η * ((∑ cell ∈ observed, residualRowGradient label w pair R cell i) /
      observed.card + decay * w i),
    decayStep (residualProductGradient observed label w pair) η lam factors)

/-- Full-gradient trajectory of the backbone and auxiliary factors. -/
noncomputable def residualRun (observed : Finset (Token × Token)) (label : Token × Token → Token)
    (pair : Fin pairs) (lam decay η : ℝ) (w₀ : Weights pairs ffnWidth depth)
    (U₀ V₀ : Matrix Token k ℂ) (t : ℕ) :
    Weights pairs ffnWidth depth × (Matrix Token k ℂ × Matrix Token k ℂ) :=
  (residualStep observed label pair lam decay η)^[t] (w₀, U₀, V₀)

/-- With the backbone held fixed, the hybrid loss is the offset cross-entropy of the product:
the backbone scores are the offsets and the readout pair is the code. -/
theorem residualLoss_eq_offsetLoss (observed : Finset (Token × Token))
    (label : Token × Token → Token) (w : Weights pairs ffnWidth depth) (pair : Fin pairs) :
    residualLoss observed label w pair =
      offsetLoss observed label (residualCode w pair) fun cell => logits w cell.1 cell.2 :=
  rfl

theorem residualProductGradient_eq_offsetGradient (observed : Finset (Token × Token))
    (label : Token × Token → Token) (w : Weights pairs ffnWidth depth) (pair : Fin pairs) :
    residualProductGradient observed label w pair =
      offsetGradient observed label (residualCode w pair) fun cell => logits w cell.1 cell.2 :=
  rfl

/-- The readout pair of a normalized row has modulus at most `√(2 · pairs)`. -/
theorem norm_residualCode_le (w : Weights pairs ffnWidth depth) (pair : Fin pairs)
    (q : Token) : ‖residualCode w pair q‖ ≤ √(Fintype.card (Channel pairs)) := by
  have hsub : rows w q (pair, 0) ^ 2 + rows w q (pair, 1) ^ 2 ≤ ∑ i, rows w q i ^ 2 := by
    rw [← Finset.sum_pair (f := fun i => rows w q i ^ 2)
      (show ((pair, 0) : Channel pairs) ≠ (pair, 1) by simp)]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _
  rw [residualCode, Complex.norm_def, Complex.normSq_mk]
  exact Real.sqrt_le_sqrt (by nlinarith [CapriNorm.sum_sq_rows_le w q])

/-- The readout pair is continuous in the weights. -/
theorem continuous_residualCode (pair : Fin pairs) :
    Continuous fun w : Weights pairs ffnWidth depth => residualCode w pair := by
  have h (w : Weights pairs ffnWidth depth) : residualCode w pair =
      fun q => (rows w q (pair, 0) : ℂ) + (rows w q (pair, 1) : ℂ) * Complex.I := by
    funext q
    apply Complex.ext <;> simp [residualCode]
  simp only [h]
  have hr (i : Channel pairs) (q : Token) :
      Continuous fun w : Weights pairs ffnWidth depth => rows w q i :=
    (continuous_apply i).comp ((continuous_apply q).comp CapriNorm.continuous_rows)
  exact continuous_pi fun q => (Complex.continuous_ofReal.comp (hr _ q)).add
    ((Complex.continuous_ofReal.comp (hr _ q)).mul continuous_const)

/-- The product gradient moves continuously with the backbone and the product. -/
theorem continuous_residualProductGradient (observed : Finset (Token × Token))
    (label : Token × Token → Token) (pair : Fin pairs) :
    Continuous fun x : Weights pairs ffnWidth depth × Matrix Token Token ℂ =>
      residualProductGradient observed label x.1 pair x.2 := by
  have hoff : Continuous fun w : Weights pairs ffnWidth depth =>
      fun cell : Token × Token => logits w cell.1 cell.2 :=
    continuous_pi fun cell => continuous_pi fun q => CapriNorm.continuous_logits _ _ q
  have hin : Continuous fun x : Weights pairs ffnWidth depth × Matrix Token Token ℂ =>
      (residualCode x.1 pair, (fun cell : Token × Token => logits x.1 cell.1 cell.2), x.2) :=
    ((continuous_residualCode pair).comp continuous_fst).prodMk
      ((hoff.comp continuous_fst).prodMk continuous_snd)
  exact ((continuous_offsetGradient (m := Token) (n := Token) (C := Token) observed label).comp
    hin).congr fun x =>
      (congrFun (residualProductGradient_eq_offsetGradient observed label x.1 pair) x.2).symm

/-- **A convergent joint Capri run leaves a nuclear minimum for its auxiliary
product** (`review/flat_spectrum.md`, stage 3). Small steps keep the lifted
factor update positive definite. The comparator uses the limiting backbone.
The source's stage 3 has no hypothesis on the backbone's weight decay or on the
observed cells, and none is needed: the step bound `η₀ = 1 / (λ + 2 √(2 · pairs) + 1)`
uses only the softmax cotangent and the normalized readout. -/
theorem residualRun_nuclearMin_of_tendsto
    {observed : Finset (Token × Token)} (label : Token × Token → Token)
    (pair : Fin pairs) {lam decay : ℝ} (hlam : 0 < lam)
    (w₀ : Weights pairs ffnWidth depth) {U₀ V₀ : Matrix Token k ℂ}
    (hstart : Function.Surjective (stack U₀ V₀).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∀ (w : Weights pairs ffnWidth depth) (U V : Matrix Token k ℂ),
        Tendsto (residualRun observed label pair lam decay η w₀ U₀ V₀) atTop (𝓝 (w, U, V)) →
          IsNuclearMin (residualLoss observed label w pair) lam (U * Vᴴ) := by
  set g := 2 * √(Fintype.card (Channel pairs))
  have hg : 0 ≤ g := by positivity
  refine ⟨1 / (lam + g + 1), by positivity, fun η hη w U V hlim => ?_⟩
  obtain ⟨hη0, hη1⟩ := hη
  rw [lt_div_iff₀ (by positivity)] at hη1
  refine isNuclearMin_of_tendsto_of_moving
    (G := fun w R => residualProductGradient observed label w pair R)
    (p := fun t => (residualRun observed label pair lam decay η w₀ U₀ V₀ t).1)
    (W := fun t => (residualRun observed label pair lam decay η w₀ U₀ V₀ t).2)
    (fun X Y => by
      simpa only [residualLoss_eq_offsetLoss, residualProductGradient_eq_offsetGradient] using
        offsetLoss_first_order observed label (residualCode w pair)
          (fun cell => logits w cell.1 cell.2) X Y)
    (continuous_residualProductGradient observed label pair).continuousAt hη0 hlam.le
    (fun t => by simp only [residualRun, Function.iterate_succ_apply']; rfl) hstart
    (fun t => one_sub_smul_lift_posDef hη0.le hg (frobeniusSq_offsetGradient_le _ _
      (Real.sqrt_nonneg _) (norm_residualCode_le _ pair) _ _) (by
        rw [abs_of_pos hlam]
        nlinarith))
    ((continuous_fst.tendsto _).comp hlim) ((continuous_snd.tendsto _).comp hlim)

/-- One observed cell, unit penalties and the identity stack of `[1 0]` and `[0 1]`: every
limit of the joint run gives a nuclear minimum. -/
example (w₀ : Weights 1 1 1) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀, ∀ (w : Weights 1 1 1) (U V : Matrix Token (Token ⊕ Token) ℂ),
      Tendsto (residualRun {(0, 0)} (fun _ => 0) 0 1 1 η w₀ (fromCols 1 0) (fromCols 0 1))
        atTop (𝓝 (w, U, V)) → IsNuclearMin (residualLoss {(0, 0)} (fun _ => 0) w 0) 1 (U * Vᴴ) :=
  residualRun_nuclearMin_of_tendsto _ _ one_pos w₀ fun v =>
    ⟨v, by rw [stack_fromCols_one, one_mulVec]⟩

/-- **Removal preserves strict decisions under a contrast error bound**
(`review/flat_spectrum.md`, stage 4). Use `residualScore` as the correction
and `CapriNorm.logits` as the backbone scores. -/
theorem strict_margin_after_residual_removal {C : Type*} (label : C → C → C)
    (backbone correction : C → C → C → ℝ) {margin : ℝ}
    (hmargin : HasMargin label (fun a b q => backbone a b q + correction a b q) margin)
    (hsmall : ∀ a b q, q ≠ label a b →
      |correction a b (label a b) - correction a b q| < margin) :
    ∀ a b q, q ≠ label a b → backbone a b q < backbone a b (label a b) := by
  intro a b q hq
  have h1 := hmargin a b q hq
  have h2 := (abs_lt.mp (hsmall a b q hq)).2
  linarith

/-- A backbone margin of two with a correction of one half: removing the
correction keeps the label's decision. -/
example (a b q : Fin 2) (hq : q ≠ 0) :
    (fun _ _ q => if q = 0 then (2 : ℝ) else 0 : Fin 2 → Fin 2 → Fin 2 → ℝ) a b q <
      (fun _ _ q => if q = 0 then (2 : ℝ) else 0 : Fin 2 → Fin 2 → Fin 2 → ℝ) a b 0 :=
  strict_margin_after_residual_removal (fun _ _ => (0 : Fin 2))
    (fun _ _ q => if q = 0 then 2 else 0) (fun _ _ q => if q = 0 then 1 / 2 else 0)
    (margin := 1) (fun _ _ q hq => by norm_num [hq]) (fun _ _ q hq => by norm_num [hq]) a b q hq

end Transformer.Rotate90.CapriMicro
