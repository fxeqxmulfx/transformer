module

public import Transformer.CapriCenti.V5.Activation
public import Transformer.CapriCenti.V4.Derivative

/-!
# Capri-Centi v5: the model, its losses and one update

Source: the capri_centi notes, `model_v5.md` §3–§10 and §12. Every definition is v4's at the
activation `boundedSilu`: the block (`residualBlock_eq` writes it out), a tile's row `encode`,
recognition, the losses and the training. One thing more differs: the loss is one, `L_text +
L_img`, and the update follows its gradient (`gradient`), without v4's `modalityNorm`. So v4's
theorems hold for v5: a tile's row depends only on its bytes and the parities of its strip and
column (`encode_tileOf_eq`), and at the zero checkpoint an SD19 example costs `23,704 ln 272`
(`loss_zero`). Both objectives are differentiable. As in v4, weight decay spares exactly LeRoPE's
`δ` and the SSMax gains `κ` (`decays_eq_false_iff`, `update_frequency`, `update_scoreScale`), and
decays the rest at `0.1` (`update_of_decays`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V5

open Capri
open Landscape.Neural (rmsNorm)
open V2 (Batch Image Pos Tile cell canvas tileOf pair rate)
open V3 (Slot Passes read shape partials update decays)

section Block

variable {s : Shape}

/-- §3: v4's block at `boundedSilu`. -/
noncomputable def residualBlock (scale : ℝ) {last : ℕ} (position : Fin (last + 1) → Band s → ℝ)
    (weights : Weights s) (layer : Layer s) (rows : Fin (last + 1) → Row s ℝ)
    (index : Fin (last + 1)) : Row s ℝ :=
  V4.residualBlock boundedSilu scale position weights layer rows index

/-- §3: `Y = S + γ·rms(att·W_O)` and `OUT = Y + γ·rms(f(Y·W_up)·W_down)`. -/
theorem residualBlock_eq (scale : ℝ) {last : ℕ} (position : Fin (last + 1) → Band s → ℝ)
    (weights : Weights s) (layer : Layer s) (rows : Fin (last + 1) → Row s ℝ)
    (index : Fin (last + 1)) :
    residualBlock scale position weights layer rows index =
      let middle := addWrite realOps scale (rows index) (V4.attentionWrite weights layer index
        (fun visible => position (visible.castLE index.isLt)) (rows index)
        (fun visible => rows (visible.castLE index.isLt)))
      let raised := project realOps middle (fun input unit => weights (.ffnUp layer input unit))
      addWrite realOps scale middle (rmsNorm rowEps (project realOps
        (fun unit => 6 * Real.tanh (raised unit / 6) * Real.sigmoid (raised unit))
        (fun unit output => weights (.ffnDown layer unit output)))) := rfl

end Block

variable (weights : Weights shape)

/-- §4: the row of a tile read alone. -/
noncomputable def encode (tile : Tile) : Row shape ℝ := V4.enc boundedSilu weights tile

/-- §4: two tiles whose strips and columns have the same parities and whose 9 × 9 windows hold the
same bytes have the same row, in any images and from any cursors. -/
theorem encode_tileOf_eq {image other : Image} (cursor moved : Pos) {tile twin : Fin 289}
    (strips : (cell 17 twin).1 % 2 = (cell 17 tile).1 % 2)
    (columns : (cell 17 twin).2 % 2 = (cell 17 tile).2 % 2)
    (windows : ∀ down < 9, ∀ right < 9,
      canvas other (8 * (cell 17 twin).1 + down) (8 * (cell 17 twin).2 + right) =
        canvas image (8 * (cell 17 tile).1 + down) (8 * (cell 17 tile).2 + right)) :
    encode weights (tileOf other moved twin) = encode weights (tileOf image cursor tile) :=
  V4.enc_tileOf_eq boundedSilu weights cursor moved strips columns windows

example (image : Image) (tile : Fin 289) :
    encode weights (tileOf image (5, 5) tile) = encode weights (tileOf image (2, 2) tile) :=
  encode_tileOf_eq weights _ _ rfl rfl (fun _ _ _ _ => rfl)

/-- §10: the distribution of the token after the TEXT row that follows an image. -/
noncomputable def recognize (passes : Passes) (image : Image) (token : Token shape) : ℝ :=
  V4.recognize boundedSilu weights passes image token

/-- §7: the sum of the cross-entropies of all targets. -/
noncomputable def loss (passes : Passes) (rows : List (Slot × Pos)) : ℝ :=
  V4.loss boundedSilu weights passes rows

/-- §7 at the zero checkpoint: `ln 272` for each of the 23,704 targets. -/
theorem loss_zero (passes : Passes) (image : Image) (digit : Fin 10) (index : ℕ) :
    loss 0 passes (read (pair image digit index)) = 23704 * Real.log 272 :=
  V4.loss_zero boundedSilu passes image digit index

/-- §8: `L_text` of a batch. -/
noncomputable def textObjective (passes : Passes) (batch : Batch) : ℝ :=
  V4.textObjective boundedSilu passes weights batch

/-- §8: `L_img` of a batch. -/
noncomputable def imageObjective (passes : Passes) (batch : Batch) : ℝ :=
  V4.imageObjective boundedSilu passes weights batch

theorem textObjective_differentiable (passes : Passes) (batch : Batch) :
    Differentiable ℝ (fun weights => textObjective weights passes batch) :=
  V4.textObjective_differentiable boundedSilu_differentiable passes batch

theorem imageObjective_differentiable (passes : Passes) (batch : Batch) :
    Differentiable ℝ (fun weights => imageObjective weights passes batch) :=
  V4.imageObjective_differentiable boundedSilu_differentiable passes batch

/-- §8: the loss of a batch, `L_text + L_img`: every target weighs the same. -/
noncomputable def objective (passes : Passes) (batch : Batch) : ℝ :=
  textObjective weights passes batch + imageObjective weights passes batch

theorem objective_differentiable (passes : Passes) (batch : Batch) :
    Differentiable ℝ (fun weights => objective weights passes batch) :=
  (textObjective_differentiable passes batch).add (imageObjective_differentiable passes batch)

/-- §8: the gradient of the one loss. -/
noncomputable def gradient (passes : Passes) (batch : Batch) : Weights shape :=
  partials (fun weights => objective weights passes batch) weights

/-- v5's gradient is v4's without `modalityNorm`. -/
theorem gradient_eq (passes : Passes) (batch : Batch) :
    gradient weights passes batch = V4.gradient boundedSilu passes false weights batch := by
  simp [gradient, V4.gradient, objective, textObjective, imageObjective]

/-- §12: one update per nonempty batch by the gradient of its loss, at most `steps`. The default
peak is `η_max = 0.003`. -/
noncomputable def train (passes : Passes) (steps : ℕ+) (batches : List Batch)
    (peak : ℝ := 3 / 1000) : Option (TrainState shape) :=
  batches.foldlM (fun state batch =>
    if state.completed < (steps : ℕ) ∧ 0 < batch.length then
      some (update peak steps state (gradient state.weights passes batch))
    else none) (seedState weights)

/-- v5's training is v4's at `boundedSilu` without `modalityNorm`. -/
theorem train_eq (passes : Passes) (steps : ℕ+) (batches : List Batch) (peak : ℝ) :
    train weights passes steps batches peak =
      V4.train boundedSilu passes false weights steps batches peak := by
  simp only [train, V4.train, gradient_eq]

section Decay

variable {s : Shape}

/-- §9: the parameters without weight decay are exactly LeRoPE's `δ` and the SSMax gains `κ`. -/
theorem decays_eq_false_iff (coordinate : Coordinate s) :
    decays coordinate = false ↔
      (∃ band, coordinate = .frequency band) ∨ ∃ layer head, coordinate = .scoreScale layer head :=
        by
  cases coordinate <;> simp [decays]

/-- §9: LeRoPE's `δ` takes its AdamW step with decay `0`. -/
theorem update_frequency (peak : ℝ) (steps : ℕ) (state : TrainState s) (gradient : Weights s)
    (band : Band s) :
    (update peak steps state gradient).coordinates (.frequency band) =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) 0
        (rate peak steps (state.completed + 1)) (state.coordinates (.frequency band))
        (gradient (.frequency band)) := rfl

/-- §9: an SSMax gain `κ` takes its AdamW step with decay `0`. -/
theorem update_scoreScale (peak : ℝ) (steps : ℕ) (state : TrainState s) (gradient : Weights s)
    (layer : Layer s) (head : Head s) :
    (update peak steps state gradient).coordinates (.scoreScale layer head) =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) 0
        (rate peak steps (state.completed + 1)) (state.coordinates (.scoreScale layer head))
        (gradient (.scoreScale layer head)) := rfl

/-- §9: every other parameter of the model takes its AdamW step with decay `λ = 0.1`. -/
theorem update_of_decays (peak : ℝ) (steps : ℕ) (state : TrainState s) (gradient : Weights s)
    {coordinate : Coordinate s} (active : coordinate.active .leRoPE)
    (decayed : decays coordinate = true) :
    (update peak steps state gradient).coordinates coordinate =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (1 / 10)
        (rate peak steps (state.completed + 1)) (state.coordinates coordinate)
        (gradient coordinate) := by
  simp [update, active, decayed]

example (state : TrainState s) (gradient : Weights s) (token : Token s) (channel : Channel s) :
    (update 1 100 state gradient).coordinates (.embedding token channel) =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (1 / 10)
        (rate 1 100 (state.completed + 1)) (state.coordinates (.embedding token channel))
        (gradient (.embedding token channel)) :=
  update_of_decays 1 100 state gradient (by simp [Coordinate.active]) rfl

end Decay

end Transformer.CapriCenti.V5
