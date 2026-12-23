module

public import Transformer.CapriCenti.V4.Loss
public import Transformer.CapriCenti.V3.Training

/-!
# Capri-Centi v4: one update

Source: the capri_centi notes, `model_v4.md` §8, §9 and §12 at revision `fca8582`. The training is
that of v3 for v4's model. A batch holds `B` pairs of an SD19 image and its digit; example `i` is
read in recognition order for even `i` and in drawing order for odd `i`. `L_text` and `L_img` sum
their terms over the batch and divide by `B`. With `modalityNorm` the update follows the sum of
the two unit gradients, each length taken at least 10⁻³⁰ (`V3.unitGradient`). AdamW uses
β = (0.9, 0.98), ε = 10⁻⁸ and decay 0.1 on every parameter but δ and the blocks' κ, with no
gradient clip, and the rate of v2 (`V3.update`). The notes step AdamW on FP32 masters of the BF16
parameters and round them back (`MasterAdamW`); in real arithmetic the rounding is exact and the
masters are the parameters, so the step is `V3.update`.
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open V2 (Batch pair)
open V3 (shape Passes read partials unitGradient update)

variable (activation : ℝ → ℝ) (passes : Passes)

/-- §8: `L_text` of a batch. -/
noncomputable def textObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => textLoss activation w passes (read (pair e.1.1 e.1.2 e.2))).sum /
    batch.length

/-- §8: `L_img` of a batch. -/
noncomputable def imageObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => imageLoss activation w passes (read (pair e.1.1 e.1.2 e.2))).sum /
    batch.length

/-- §8: with `modalityNorm` the sum of the two unit gradients, else the gradient of
`L_text + L_img`. -/
noncomputable def gradient (modalityNorm : Bool) (w : Weights shape) (batch : Batch) :
    Weights shape :=
  if modalityNorm then
    unitGradient (partials (fun v => textObjective activation passes v batch) w) +
      unitGradient (partials (fun v => imageObjective activation passes v batch) w)
  else partials (fun v => textObjective activation passes v batch +
    imageObjective activation passes v batch) w

/-- §12: one update per nonempty batch, at most `K`. The default peak is `η_max = 0.003`. -/
noncomputable def train (modalityNorm : Bool) (w : Weights shape) (K : ℕ+) (batches : List Batch)
    (peak : ℝ := 3 / 1000) : Option (TrainState shape) :=
  batches.foldlM (fun st batch =>
    if st.completed < (K : ℕ) ∧ 0 < batch.length then
      some (update peak K st (gradient activation passes modalityNorm st.weights batch))
    else none) (seedState w)

example (w : Weights shape) (img : V2.Image) (c : Fin 10) :
    (train activation .two true w 1 [[(img, c)]]).isSome := by
  simp [train, seedState, List.foldlM]

/-- §8 at the zero checkpoint: a batch of one SD19 example costs `ln 272` of text. -/
theorem textObjective_zero (img : V2.Image) (c : Fin 10) :
    textObjective activation passes 0 [(img, c)] = Real.log 272 := by
  simp [textObjective, textLoss_zero]

end Transformer.CapriCenti.V4
