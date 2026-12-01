module

public import Transformer.Rotate90.CapriMini.Projected
public import Transformer.Rotate90.Scale.ProjectedFirstTwelve

/-!
# capri-norm, the selected capri-micro model for division modulo 97

Source: step 12 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
Mask 675 uses the projected Capri weight layout and initializer.
The normalized operand rows enter a single ordered pass through the
ReLU blocks, and the final state is read against the normalized tied table.
The model and its equations are in real arithmetic.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

abbrev Token := CapriMini.Token
abbrev Channel := CapriMini.Paired.Channel
abbrev Inner := CapriMini.Projected.Inner
abbrev Coordinate := CapriMini.Projected.Coordinate
abbrev Weights := CapriMini.Projected.Weights
noncomputable abbrev initialWeights := CapriMini.Projected.initialWeights

namespace CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Projected (embedding upMatrix downMatrix)

variable {pairs ffnWidth depth : ℕ+}

/-- The native configuration selected by the twelve steps. -/
def mask : ℕ := 675

/-- The same normalized row is used for operands and for the tied readout. -/
noncomputable def rows (w : Weights pairs ffnWidth depth) : Token → Channel pairs → ℝ :=
  fun q => rmsNorm epsilon (embedding w q)

/-- The two dense matrices of one capri-micro layer in native weight order. -/
def layer (w : Weights pairs ffnWidth depth) (j : Fin (depth : ℕ)) :
    ProjectedLayer (Channel pairs) (Inner ffnWidth) :=
  ⟨upMatrix w j, downMatrix w j⟩

/-- One entry for each layer, in forward order. -/
def layers (w : Weights pairs ffnWidth depth) :
    List (ProjectedLayer (Channel pairs) (Inner ffnWidth)) :=
  List.ofFn (layer w)

theorem layers_length (w : Weights pairs ffnWidth depth) :
    (layers w).length = (depth : ℕ) :=
  List.length_ofFn

/-- Entry `j` in the forward pass is precisely stored layer `j`. Together
with the length, this describes the one-pass traversal in step 12. -/
theorem layers_getElem (w : Weights pairs ffnWidth depth) (j : Fin (depth : ℕ)) :
    (layers w)[j.val]'(by rw [layers_length]; exact j.isLt) = layer w j := by
  simp only [layers, List.getElem_ofFn]

/-- The hidden state after the ordered pass from the rotated operand sum. -/
noncomputable def hidden (w : Weights pairs ffnWidth depth) (a b : Token) : Channel pairs → ℝ :=
  projectedLastState epsilon (residualGain depth) firstTwelveSites (layers w) (embedding w) a b

/-- Candidate scores against the normalized shared rows. -/
noncomputable def logits (w : Weights pairs ffnWidth depth) (a b : Token) : Token → ℝ :=
  tiedReadout (rows w) (hidden w a b)

/-- The named model gives the native mask-675 logits on every input and
every set of projected weights, in the real-arithmetic forward pass. -/
theorem logits_eq_mask (w : Weights pairs ffnWidth depth) (a b : Token) :
    logits w a b = projectedLogits epsilon (projectedReluGainOfMask depth mask)
      (projectedReluSitesOfMask mask) (layers w) (embedding w) a b := by
  obtain ⟨hsite, hgain⟩ := firstTwelveGridMask_settings depth ((firstTwelveGridMask_iff mask).2 rfl)
  rw [hsite, hgain]
  rfl

/-- Unfold the forward pass of step 12 as one additive update per layer,
with ReLU followed by RMSNorm, Down and a second RMSNorm. -/
theorem hidden_eq_fold (w : Weights pairs ffnWidth depth) (a b : Token) :
    hidden w a b = (layers w).foldl (fun x block i =>
      let act := rmsNorm epsilon (fun j => max 0 (dense block.up x j))
      x i + residualGain depth * rmsNorm epsilon (dense block.down act) i)
      (tiedInput (rows w) a b) := by
  change (layers w).foldl (fun x block =>
    projectedBlock epsilon (residualGain depth) firstTwelveSites block x)
      (tiedInput (rows w) a b) = _
  simp_rw [projectedBlock_firstTwelve_eq]

/-- Step 12's additive state, squared-RMS budget and class scores for the
capri-norm model, with the fixed normalization epsilon. -/
theorem forward (w : Weights pairs ffnWidth depth) (a b : Token) :
    let x := tiedInput (rows w) a b
    let writes := firstSixWrites epsilon (residualGain depth) firstTwelveSites (layers w) x
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < residualGain depth) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (hidden w a b = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, logits w a b q =
        tiedReadout (embedding w) (hidden w a b) q /
          Real.sqrt (epsilon + meanSquare (embedding w q)) :=
  projectedFirstTwelve_forward (by norm_num [epsilon]) depth (layers w)
    (layers_length w) (embedding w) a b

example (seed : UInt32) :
    let w := initialWeights 16 32 128 seed
    (layers w).length = 128 :=
  layers_length (initialWeights 16 32 128 seed)

example (seed : UInt32) :
    let w := initialWeights 16 32 128 seed
    (layers w)[127]'(by rw [layers_length]; decide) = layer w 127 :=
  layers_getElem (initialWeights 16 32 128 seed) 127

example (seed : UInt32) :
    let w := initialWeights 16 32 128 seed
    logits w 0 1 = projectedLogits epsilon (projectedReluGainOfMask 128 675)
      (projectedReluSitesOfMask 675) (layers w) (embedding w) 0 1 :=
  logits_eq_mask (initialWeights 16 32 128 seed) 0 1

example (seed : UInt32) :
    let w := initialWeights 16 32 128 seed
    let x := tiedInput (rows w) 0 1
    let writes := firstSixWrites epsilon (residualGain 128) firstTwelveSites (layers w) x
    (writes.map meanSquare).sum < 1 / 2 :=
  (forward (initialWeights 16 32 128 seed) 0 1).2.1

end CapriNorm
end Transformer.Rotate90.CapriMicro
