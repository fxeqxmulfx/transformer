module

public import Transformer.Rotate90.CapriMini.Defs
public import Transformer.Landscape.Neural.Loss

/-!
# capri-mini minibatch objective and gradient

Source: `experiments/rotate90_analytic/src/stacks/program.rs`, the mask-92
forward, loss and backward kernels. These are their real-arithmetic equations,
including the chosen ReLU derivative of zero at the kink. Rounding of the
native BF16 products and FP32 computations is outside this model.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs depth : ℕ+}

/-- The mean full-vocabulary cross-entropy for a minibatch of table slots. -/
noncomputable def batchLoss (batch : List (Fin 9312)) (w : Weights pairs depth) : ℝ :=
  (batch.map fun slot =>
    let row := Reference.operands slot
    crossEntropy (logit w row.1 row.2) (Reference.quotient row)).sum / batch.length

/-- The linearization of RMSNorm at its input, with fixed positive epsilon.
If `y = RMSNorm(x)`, the output tangent is `(dx - y mean(y * dx)) / RMS(x)`. -/
noncomputable def rmsTangent {C : Type*} [Fintype C] (x dx : C → ℝ) : C → ℝ :=
  let y := rmsNorm epsilon x
  let coupling := (∑ i, y i * dx i) / Fintype.card C
  fun i => (dx i - y i * coupling) / Real.sqrt (epsilon + meanSquare x)

/-- Like the fused backward kernel, only a strictly positive preactivation
passes a tangent through ReLU. -/
noncomputable def reluTangent (value tangent : ℝ) : ℝ :=
  if 0 < value then tangent else 0

example : reluTangent 0 1 = 0 := by simp [reluTangent]

/-- One residual block's tangent, including the direct FFN weight contribution. -/
noncomputable def blockTangent (gain : ℝ)
    (A dA : Channel pairs → Channel pairs → ℝ) (x dx : Channel pairs → ℝ) :
    Channel pairs → ℝ :=
  let n := rmsNorm epsilon x
  let dn := rmsTangent x dx
  let pre := dense A n
  let dpre := fun i => dense A dn i + dense dA n i
  let activatedInput := rmsNorm epsilon pre
  let dActivatedInput := rmsTangent pre dpre
  fun i => dn i + gain * reluTangent (activatedInput i) (dActivatedInput i)

/-- The logit linearization in a specified weight direction. The tied table
contributes through both operands and again through the readout. -/
noncomputable def logitTangent (w dw : Weights pairs depth) (a b : Token) :
    Token → ℝ :=
  let gain := residualGain depth
  let layers := List.ofFn fun j => (blockMatrix w j, blockMatrix dw j)
  let (x, dx) := layers.foldl (fun (x, dx) (A, dA) =>
    (Scale.block epsilon gain A x, blockTangent gain A dA x dx))
    (tiedInput (embedding w) a b, tiedInput (embedding dw) a b)
  let h := rmsNorm epsilon x
  let dh := rmsTangent x dx
  fun q => tiedReadout (embedding w) dh q + tiedReadout (embedding dw) h q

/-- The mean cross-entropy gradient in scalar coordinates. Each coordinate
is obtained by pairing the logit tangent in its unit direction with the
softmax residual. The recurrence uses this gradient without clipping. -/
noncomputable def batchGradient (batch : List (Fin 9312)) (w : Weights pairs depth) :
    Weights pairs depth :=
  fun k =>
    let unit : Weights pairs depth := fun j => if j = k then 1 else 0
    (batch.map fun slot =>
      let row := Reference.operands slot
      let expLogit := fun q => Real.exp (logit w row.1 row.2 q)
      let normalizer := ∑ q, expLogit q
      let tangent := logitTangent w unit row.1 row.2
      (∑ q, expLogit q / normalizer * tangent q) - tangent (Reference.quotient row)).sum /
      batch.length

end Transformer.Rotate90.CapriMini.Paired
