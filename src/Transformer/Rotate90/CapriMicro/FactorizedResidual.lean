module

public import Transformer.Rotate90.CapriMicro.RowAdjoint
public import Transformer.Rotate90.CapriMicro.BlockMargins
public import Transformer.Grokking.FlatSpectrum.Training.JointAnswerCode

/-!
# Capri Micro with a factorized residual before the tied readout

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stages 3 and 4.
The auxiliary product writes to one adjacent channel pair after the Capri stack.
The gradient of the shared embedding includes its readout of this write.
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

/-- **A convergent joint Capri run leaves a nuclear minimum for its auxiliary
product** (`review/flat_spectrum.md`, stage 3). Small steps keep the lifted
factor update positive definite. The comparator uses the limiting backbone. -/
theorem residualRun_nuclearMin_of_tendsto
    {observed : Finset (Token × Token)} (ho : observed.Nonempty) (label : Token × Token → Token)
    (pair : Fin pairs) {lam decay : ℝ} (hlam : 0 < lam) (hdecay : 0 < decay)
    (w₀ : Weights pairs ffnWidth depth) {U₀ V₀ : Matrix Token k ℂ}
    (hstart : Function.Surjective (stack U₀ V₀).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∀ (w : Weights pairs ffnWidth depth) (U V : Matrix Token k ℂ),
        Tendsto (residualRun observed label pair lam decay η w₀ U₀ V₀) atTop (𝓝 (w, U, V)) →
          IsNuclearMin (residualLoss observed label w pair) lam (U * Vᴴ) := by
  sorry

/-- One observed cell gives an admissible full-rank starting stack with unit
penalties. The conditional conclusion can be used at any limit of the run. -/
example :
    let observed : Finset (Token × Token) := {(0, 0)}
    let U₀ : Matrix Token (Token ⊕ Token) ℂ := fromCols 1 0
    let V₀ : Matrix Token (Token ⊕ Token) ℂ := fromCols 0 1
    observed.Nonempty ∧ (0 : ℝ) < 1 ∧ Function.Surjective (stack U₀ V₀).mulVec := by
  refine ⟨by decide, one_pos, ?_⟩
  intro v
  refine ⟨v, ?_⟩
  rw [stack, fromRows_mulVec]
  funext i
  cases i <;> simp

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
