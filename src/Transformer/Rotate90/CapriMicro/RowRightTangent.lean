module

public import Transformer.Rotate90.CapriMicro.BlockRightTangent
public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity

/-!
# Right derivative of the tied mask-675 logits

Sources: step 12 of “Normalization order and residual scaling matter”
and the native computation in `CapriMicro.CapriNorm`. The tangent of
the shared table is used twice in the operand sum and once more in
the readout. The ordered block stack propagates right tangents at
all preactivations.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Set Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Paired (rmsTangent)
open CapriMini.Projected (embedding)

/-- Propagate a right tangent through the full ordered stack. Each entry
contains a block and the tangent of both its matrices. -/
noncomputable def stackRightTangent {C H : Type*} [Fintype C] [Fintype H] (gain : ℝ) :
    List (ProjectedLayer C H × ProjectedLayer C H) → (C → ℝ) → (C → ℝ) → C → ℝ
  | [], _, dx => dx
  | (w, dw) :: rest, x, dx =>
      stackRightTangent gain rest (projectedBlock epsilon gain firstTwelveSites w x)
        (blockRightTangent gain w dw x dx)

variable {pairs ffnWidth depth : ℕ+}

/-- The right tangent of each normalized embedding row. -/
noncomputable def rowsRightTangent (w dw : Weights pairs ffnWidth depth) : Token → Channel pairs → ℝ :=
  fun q => rmsTangent (embedding w q) (embedding dw q)

/-- The right tangent of the residual state on a row. -/
noncomputable def hiddenRightTangent (w dw : Weights pairs ffnWidth depth) (a b : Token) : Channel pairs → ℝ :=
  stackRightTangent (residualGain depth) (List.ofFn fun j => (layer w j, layer dw j))
    (tiedInput (rows w) a b) (tiedInput (rowsRightTangent w dw) a b)

/-- The right tangent of a logit includes variation of the shared readout row. -/
noncomputable def logitRightTangent (w dw : Weights pairs ffnWidth depth) (a b : Token) : Token → ℝ :=
  fun q => tiedReadout (rows w) (hiddenRightTangent w dw a b) q +
    tiedReadout (rowsRightTangent w dw) (hidden w a b) q

private theorem hasDerivWithinAt_rows_right {w : ℝ → Weights pairs ffnWidth depth}
    {dw : Weights pairs ffnWidth depth} {p : ℝ}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (dw k) (Ioi p) p) (q : Token)
    (i : Channel pairs) :
    HasDerivWithinAt (fun t => rows (w t) q i) (rowsRightTangent (w p) dw q i) (Ioi p) p :=
  hasDerivWithinAt_rmsNorm (x := fun t => embedding (w t) q) (dx := embedding dw q)
    (fun k => hw (.inl (q, k))) i

private theorem hasDerivWithinAt_tiedInput {E : ℝ → Token → Channel pairs → ℝ}
    {dE : Token → Channel pairs → ℝ} {p : ℝ} (a b : Token)
    (hE : ∀ q i, HasDerivWithinAt (fun t => E t q i) (dE q i) (Ioi p) p)
    (i : Channel pairs) :
    HasDerivWithinAt (fun t => tiedInput (E t) a b i) (tiedInput dE a b i) (Ioi p) p := by
  unfold tiedInput rotate90
  split_ifs
  · exact (hE a i).add (hE b _).neg
  · exact (hE a i).add (hE b _)

private theorem hasDerivWithinAt_layerFold_right {w : ℝ → Weights pairs ffnWidth depth}
    {dw : Weights pairs ffnWidth depth} {p : ℝ}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (dw k) (Ioi p) p)
    (l : List (Fin (depth : ℕ))) {x : ℝ → Channel pairs → ℝ} {dx : Channel pairs → ℝ}
    (hx : ∀ i, HasDerivWithinAt (fun t => x t i) (dx i) (Ioi p) p) (i : Channel pairs) :
    HasDerivWithinAt (fun t =>
      ((l.map (layer (w t))).foldl (fun v block =>
        projectedBlock epsilon (residualGain depth) firstTwelveSites block v) (x t)) i)
      (stackRightTangent (residualGain depth) (l.map fun j => (layer (w p) j, layer dw j)) (x p) dx i)
      (Ioi p) p := by
  induction l generalizing x dx with
  | nil => exact hx i
  | cons j l ih =>
    simp only [List.map_cons, List.foldl_cons, stackRightTangent]
    exact ih (hasDerivWithinAt_projectedBlock_right (w := fun t => layer (w t) j)
      (dw := layer dw j) (residualGain depth)
      (fun c k => hw (.inr (j, .inl (c, k))))
      (fun k c => hw (.inr (j, .inr (k, c)))) hx)

private theorem hasDerivWithinAt_hidden_right {w : ℝ → Weights pairs ffnWidth depth}
    {dw : Weights pairs ffnWidth depth} {p : ℝ}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (dw k) (Ioi p) p) (a b : Token) (i : Channel pairs) :
    HasDerivWithinAt (fun t => hidden (w t) a b i) (hiddenRightTangent (w p) dw a b i) (Ioi p) p := by
  have htied := hasDerivWithinAt_tiedInput a b (hasDerivWithinAt_rows_right hw)
  have h := hasDerivWithinAt_layerFold_right hw (List.finRange _) htied i
  simpa only [hidden_eq_fold, layers, List.ofFn_eq_map, hiddenRightTangent,
    projectedBlock_firstTwelve_eq] using h

/-- The right tangent of the Up preactivation at a stored layer.
Only the preceding blocks and the selected Up matrix contribute. -/
noncomputable def reluPreactivationRightTangent (w dw : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) : ℝ :=
  let dx := stackRightTangent (residualGain depth)
    ((List.ofFn fun k => (layer w k, layer dw k)).take j.val)
    (tiedInput (rows w) a b) (tiedInput (rowsRightTangent w dw) a b)
  dense (layer w j).up dx i + dense (layer dw j).up (layerInput w a b j) i

theorem hasDerivWithinAt_reluPreactivation_right {w : ℝ → Weights pairs ffnWidth depth}
    {dw : Weights pairs ffnWidth depth} {p : ℝ}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (dw k) (Ioi p) p)
    (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    HasDerivWithinAt (fun t => reluPreactivation (w t) a b j i)
      (reluPreactivationRightTangent (w p) dw a b j i) (Ioi p) p := by
  let dx := stackRightTangent (residualGain depth)
    ((List.ofFn fun k => (layer (w p) k, layer dw k)).take j.val)
    (tiedInput (rows (w p)) a b) (tiedInput (rowsRightTangent (w p) dw) a b)
  have hx (c : Channel pairs) : HasDerivWithinAt (fun t => layerInput (w t) a b j c)
      (dx c) (Ioi p) p := by
    have ht := hasDerivWithinAt_layerFold_right hw ((List.finRange _).take j.val)
      (hasDerivWithinAt_tiedInput a b (hasDerivWithinAt_rows_right hw)) c
    simpa only [layerInput, stackState, layers, dx, List.ofFn_eq_map, List.map_take] using ht
  exact hasDerivWithinAt_dense (A := fun t => (layer (w t) j).up) (dA := (layer dw j).up)
    (fun c k => hw (.inr (j, .inl (c, k)))) hx i

/-- The forward logits have the stated right derivative along any weight
curve with the specified coordinate tangents, even when a ReLU ties. -/
theorem hasDerivWithinAt_logits_right {w : ℝ → Weights pairs ffnWidth depth}
    {dw : Weights pairs ffnWidth depth} {p : ℝ}
    (hw : ∀ k, HasDerivWithinAt (fun t => w t k) (dw k) (Ioi p) p) (a b q : Token) :
    HasDerivWithinAt (fun t => logits (w t) a b q) (logitRightTangent (w p) dw a b q) (Ioi p) p := by
  exact hasDerivWithinAt_dense (A := fun t i q => rows (w t) q i)
    (dA := fun i q => rowsRightTangent (w p) dw q i)
    (fun i q => hasDerivWithinAt_rows_right hw q i) (hasDerivWithinAt_hidden_right hw a b) q

example (w : Weights 8 16 4) := hasDerivWithinAt_logits_right (w := fun _ => w)
  (dw := fun _  => 0) (p := 0) (fun k => hasDerivWithinAt_const 0 (Ioi 0) (w k)) 0 1 0

example (w : Weights 8 16 4) := hasDerivWithinAt_reluPreactivation_right (w := fun _ => w)
  (dw := 0) (p := 0) (fun k => hasDerivWithinAt_const 0 (Ioi 0) (w k)) 0 1 0 0

end Transformer.Rotate90.CapriMicro.CapriNorm
