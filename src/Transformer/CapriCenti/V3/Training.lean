module

public import Transformer.CapriCenti.V3.Loss
public import Transformer.CapriCenti.V2.Training

/-!
# Capri-Centi v3: one update

Source: the capri_centi notes, `model_v3.md` §8, §9 and §12 at revision `20f247b`. The training is
that of v2, for the model chosen by `passes`. A batch holds `B` pairs of an SD19 image and its
digit; example `i` is read in recognition order for even `i` and in drawing order for odd `i`.
`L_text` and `L_img` sum their terms over the batch and divide by `B`. With `modalityNorm` the
update follows the sum of the two unit gradients, each length taken at least 10⁻³⁰. AdamW uses
β = (0.9, 0.98), ε = 10⁻⁸ and decay 0.1 on every parameter but δ and the blocks' κ, with no
gradient clip; the decay comes before the Adam step. The rate is v2's (`V2.rate`): a linear
warmup over `max(1, ⌊K/100⌋)` steps and a cosine over the last `⌊K/10⌋` with divisor
`⌊K/10⌋ + 1`, so the last step is not empty (`V2.rate_last_pos`). `Capri.Training`'s AdamW state is
reused; its `applyGradientAt` is not, since it clips δ's gradient and decays κ.
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open V2 (Batch pair rate)

variable (stack : StackConfig) (passes : Passes)

/-- §8: `L_text` of a batch. -/
noncomputable def textObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => textLoss stack w passes (read (pair e.1.1 e.1.2 e.2))).sum / batch.length

/-- §8: `L_img` of a batch. -/
noncomputable def imageObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => imageLoss stack w passes (read (pair e.1.1 e.1.2 e.2))).sum / batch.length

/-- The coordinate partials of `f` at `w`. -/
noncomputable def partials {s : Shape} (f : Weights s → ℝ) (w : Weights s) : Weights s :=
  fun i => fderiv ℝ f w (Pi.single i 1)

/-- A gradient over its Euclidean length over all parameters, taken at least 10⁻³⁰. -/
noncomputable def unitGradient {s : Shape} (g : Weights s) : Weights s :=
  (max (Real.sqrt (∑ i, g i ^ 2)) (1 / 10 ^ 30))⁻¹ • g

/-- §8: with `modalityNorm` the sum of the two unit gradients, else the gradient of
`L_text + L_img`. -/
noncomputable def gradient (modalityNorm : Bool) (w : Weights shape) (batch : Batch) : Weights shape :=
  if modalityNorm then
    unitGradient (partials (fun v => textObjective stack passes v batch) w) +
      unitGradient (partials (fun v => imageObjective stack passes v batch) w)
  else partials (fun v => textObjective stack passes v batch + imageObjective stack passes v batch) w

/-- §9: weight decay applies to every parameter but δ (`frequency`) and the blocks' κ
(`scoreScale`). -/
def decays {s : Shape} : Coordinate s → Bool
  | .frequency .. | .scoreScale .. => false
  | _ => true

/-- §9, `update`: one AdamW step at the rate of step `completed + 1`. The relative-bias
coordinates of `Capri.Weights` are not parameters of the model and stay fixed. -/
noncomputable def update {s : Shape} (peak : ℝ) (K : ℕ) (state : TrainState s) (g : Weights s) : TrainState s :=
  ⟨state.completed + 1, fun i =>
    if i.active .leRoPE then
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (if decays i then 1 / 10 else 0)
        (rate peak K (state.completed + 1)) (state.coordinates i) (g i)
    else state.coordinates i⟩

/-- δ takes its raw gradient, without clip or decay. -/
theorem update_frequency {s : Shape} (peak : ℝ) (K : ℕ) (state : TrainState s) (g : Weights s)
    (j : Band s) :
    (update peak K state g).coordinates (.frequency j) =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) 0
        (rate peak K (state.completed + 1)) (state.coordinates (.frequency j)) (g (.frequency j)) := by
  rfl

/-- §12: one update per nonempty batch, at most `K`. The default peak is `η_max = 0.003`. -/
noncomputable def train (modalityNorm : Bool) (w : Weights shape) (K : ℕ+) (batches : List Batch)
    (peak : ℝ := 3 / 1000) : Option (TrainState shape) :=
  batches.foldlM (fun st batch =>
    if st.completed < (K : ℕ) ∧ 0 < batch.length then
      some (update peak K st (gradient stack passes modalityNorm st.weights batch))
    else none) (seedState w)

example (w : Weights shape) (img : V2.Image) (c : Fin 10) :
    (train stack .two true w 1 [[(img, c)]]).isSome := by
  simp [train, seedState, List.foldlM]

end Transformer.CapriCenti.V3
