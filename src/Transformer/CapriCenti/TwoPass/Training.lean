module

public import Transformer.CapriCenti.TwoPass.Model
public import Transformer.CapriCenti.Training

/-!
# Two-pass Capri-Centi: one update

Source: the capri_centi notes, `model_en.md` §9 and §10, `accumulate_update` in
`experiments/capri_centi_image_recognize/two_pass_model.cpp` and `Adam::step` in
`two_pass_main.cpp`. Both objectives sum their predictions over every example of the batch, in
either order, and divide by the batch size `B`. With the modality norm the update follows the sum
of the two unit gradients, each length taken at least 10⁻³⁰; the shared AdamW step then clips
δ's gradient to length 1. Every loss is differentiable in all weights, through both passes, so
the coordinate partials are the gradient.
-/

@[expose] public section

namespace Transformer.CapriCenti.TwoPass

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable)
open Landscape.Neural (crossEntropy sum_exp_pos)

variable {n : ℕ} (loops : ℕ+)

/-- §9: `L_dig`, the digit predictions of the batch over its size. -/
noncomputable def digitObjective (w : Weights shape) (batch : List (Example n)) : ℝ :=
  (batch.map (digitLoss loops w)).sum / batch.length

/-- §9: `L_img`, the pixel and control predictions of the batch over its size. -/
noncomputable def imageObjective (w : Weights shape) (batch : List (Example n)) : ℝ :=
  (batch.map (imageLoss loops w)).sum / batch.length

/-- The coordinate partials of `f` at `w`. -/
noncomputable def partials (f : Weights shape → ℝ) (w : Weights shape) : Weights shape :=
  fun i => fderiv ℝ f w (Pi.single i 1)

/-- A gradient over its Euclidean length, the length taken at least 10⁻³⁰. -/
noncomputable def unitGradient (g : Weights shape) : Weights shape :=
  (max (Real.sqrt (∑ i, g i ^ 2)) (1 / 10 ^ 30))⁻¹ • g

/-- §9, `modalityNorm`: the sum of both objectives' unit gradients. -/
noncomputable def gradient (w : Weights shape) (batch : List (Example n)) : Weights shape :=
  unitGradient (partials (fun v => digitObjective loops v batch) w) +
    unitGradient (partials (fun v => imageObjective loops v batch) w)

/-- §10: one AdamW step per nonempty batch at the WSD rate. The default peak 0.003 is the one the
checkpoints were trained with; the code's own default is 0.001. -/
noncomputable def train (w : Weights shape) (budget : ℕ+) (batches : List (List (Example n)))
    (peak : ℝ := 3 / 1000) : Option (TrainState shape) :=
  trainWith w budget batches (gradient loops) peak

example (w : Weights shape) (ex : Example n) : (train loops w 1 [[ex]]).isSome := by
  simp [train, trainWith, seedState, List.foldlM]

section Differentiable

variable (ex : Example n)

private theorem hidden_diff (t : ℕ) (point : ℕ → AxialPoint 2) (input : Weights shape → ℕ → Row shape ℝ)
    (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel shape) :
    Differentiable ℝ (fun w => hiddenAt loops w t point (input w) j) :=
  lastHiddenWith_differentiable (pairedBaseFrequency shape) (by norm_num [rowEps]) (by norm_num [rowEps])
    loops t point input hx j

example (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => hiddenAt loops w t localPoint (fun _ => embeddingRow w (byteToken 0)) j) :=
  hidden_diff loops t localPoint _ (fun _ a => embeddingRow_differentiable _ a) j

private theorem crossEntropy_diff {V : Type} [Fintype V] (z : Weights shape → V → ℝ)
    (hz : ∀ q, Differentiable ℝ (fun w => z w q)) (c : V) :
    Differentiable ℝ (fun w => crossEntropy (z w) c) := by
  have hs : Differentiable ℝ (fun w => ∑ q, Real.exp (z w q)) := Differentiable.fun_sum (fun q _ => (hz q).exp)
  exact (hs.log (fun w => (sum_exp_pos (z w) c).ne')).sub (hz c)

example (c : Fin 4) : Differentiable ℝ (fun w : Weights shape => crossEntropy (fun q => w (.embedding (controlToken q) 0)) c) :=
  crossEntropy_diff _ (fun _ => differentiable_apply _) c

private theorem tiedLogit_diff (h : Weights shape → Row shape ℝ) (hh : ∀ k, Differentiable ℝ (fun w => h w k))
    (q : Token shape) : Differentiable ℝ (fun w => tiedLogit w (h w) q) := by
  unfold tiedLogit dot realOps
  exact Differentiable.fun_sum fun k _ => (hh k).mul (embeddingRow_differentiable q k)

example (q : Token shape) : Differentiable ℝ (fun w => tiedLogit w (embeddingRow w q) q) :=
  tiedLogit_diff _ (embeddingRow_differentiable q) q

private theorem listSum_diff {α : Type} (l : List α) (f : Weights shape → α → ℝ)
    (hf : ∀ a, Differentiable ℝ (fun w => f w a)) : Differentiable ℝ (fun w => (l.map (f w)).sum) := by
  induction l with
  | nil => exact differentiable_const 0
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (hf a).fun_add ih

example (l : List (Token shape)) : Differentiable ℝ (fun w : Weights shape => (l.map (fun q => w (.embedding q 0))).sum) :=
  listSum_diff l _ (fun _ => differentiable_apply _)

theorem tileRow_differentiable (bytes : Fin 81 → Fin 256) (j : Channel shape) :
    Differentiable ℝ (fun w => tileRow loops w bytes j) := by
  refine rmsNorm_differentiable (by norm_num [rowEps]) (fun k => hidden_diff loops _ _ _ (fun i a => ?_) k) j
  by_cases h : i < 81 <;> simp [h, embeddingRow_differentiable]

theorem mainInput_differentiable (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainInput loops w ex t j) := by
  unfold mainInput
  cases (slots (n * n) ex.labelFirst)[t]? with
  | none => exact differentiable_const _
  | some σ =>
    cases σ <;> simp only [Option.map_some, Option.getD_some, slotRow] <;>
      first | exact embeddingRow_differentiable _ j | exact tileRow_differentiable loops _ j

theorem mainHidden_differentiable (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainHidden loops w ex t j) :=
  hidden_diff loops t _ _ (fun i a => mainInput_differentiable loops ex i a) j

theorem forkHidden_differentiable (tile : Fin (n * n)) (p : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => forkHidden loops w ex tile p j) := by
  refine hidden_diff loops _ _ _ (fun i a => ?_) j
  by_cases hm : i < opening ex.labelFirst + 1 + tile
  · simpa [hm] using mainInput_differentiable loops ex i a
  · by_cases h : i - (opening ex.labelFirst + 1 + tile) < 81 <;> simp [hm, h, embeddingRow_differentiable]

theorem imageLoss_differentiable : Differentiable ℝ (fun w => imageLoss loops w ex) := by
  have hslot (t : ℕ) (σ : Slot (n * n)) : Differentiable ℝ (fun w => slotLoss loops w ex t σ) := by
    cases σ with
    | tile j => exact crossEntropy_diff _ (fun _ => tiedLogit_diff _ (mainHidden_differentiable loops ex t) _) _
    | control c => exact crossEntropy_diff _ (fun _ => tiedLogit_diff _ (mainHidden_differentiable loops ex t) _) _
    | digit => exact differentiable_const 0
  refine (listSum_diff _ (fun w (tσ : ℕ × Slot (n * n)) => slotLoss loops w ex tσ.1 tσ.2) (fun _ => hslot _ _)).fun_add ?_
  exact Differentiable.fun_sum fun j _ => Differentiable.fun_sum fun p _ =>
    crossEntropy_diff _ (fun _ => tiedLogit_diff _ (forkHidden_differentiable loops ex j p) _) _

theorem digitLoss_differentiable : Differentiable ℝ (fun w => digitLoss loops w ex) :=
  crossEntropy_diff _ (fun _ => tiedLogit_diff _ (mainHidden_differentiable loops ex _) _) _

theorem imageObjective_differentiable (batch : List (Example n)) :
    Differentiable ℝ (fun w => imageObjective loops w batch) := by
  simp only [imageObjective, div_eq_mul_inv]
  exact (listSum_diff batch _ (imageLoss_differentiable loops)).fun_mul (differentiable_const _)

theorem digitObjective_differentiable (batch : List (Example n)) :
    Differentiable ℝ (fun w => digitObjective loops w batch) := by
  simp only [digitObjective, div_eq_mul_inv]
  exact (listSum_diff batch _ (digitLoss_differentiable loops)).fun_mul (differentiable_const _)

end Differentiable

end Transformer.CapriCenti.TwoPass
