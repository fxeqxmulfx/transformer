module

public import Transformer.CapriCenti.V2.Training
public import Transformer.CapriCenti.Training

/-!
# Capri-Centi v2: both objectives are differentiable

Source: the capri_centi notes, `model_v2.md` §4–§7. Every loss is differentiable in all weights,
through pass 1, the main stream and the forks, so the coordinate partials of `gradient` are the
gradient. Training uses the gain of the ring schedule (`loops : ℕ+`), as
`lastHiddenWith_differentiable` states it.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable)
open Landscape.Neural (crossEntropy sum_exp_pos)

variable (loops : ℕ+)

theorem hiddenAt_differentiable (t : ℕ) (point : ℕ → AxialPoint 2) (input : Weights shape → ℕ → Row shape ℝ)
    (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel shape) :
    Differentiable ℝ (fun w => hiddenAt loops w t point (input w) j) :=
  lastHiddenWith_differentiable (pairedBaseFrequency shape) (by norm_num [rowEps]) (by norm_num [rowEps])
    loops t point input hx j

example (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => hiddenAt loops w t Stream.globalPoint (fun _ => embeddingRow w text) j) :=
  hiddenAt_differentiable loops t _ _ (fun _ a => embeddingRow_differentiable _ a) j

theorem ce_differentiable (o : Weights shape → Row shape ℝ) (ho : ∀ k, Differentiable ℝ (fun w => o w k))
    (tok : Token shape) : Differentiable ℝ (fun w => ce w (o w) tok) := by
  have hz (q : Token shape) : Differentiable ℝ (fun w => tiedLogit w (o w) q) := by
    unfold tiedLogit dot realOps
    exact Differentiable.fun_sum fun k _ => (ho k).mul (embeddingRow_differentiable q k)
  have hs : Differentiable ℝ (fun w => ∑ q, Real.exp (tiedLogit w (o w) q)) :=
    Differentiable.fun_sum (fun q _ => (hz q).exp)
  exact (hs.log (fun w => (sum_exp_pos (tiedLogit w (o w)) tok).ne')).sub (hz tok)

example (tok : Token shape) : Differentiable ℝ (fun w => ce w (embeddingRow w tok) tok) :=
  ce_differentiable _ (embeddingRow_differentiable tok) tok

theorem pixelInput_differentiable (T : Tile) (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => pixelInput w T i j) := by
  unfold pixelInput
  split_ifs
  · exact embeddingRow_differentiable _ j
  · exact differentiable_const _

theorem enc_differentiable (T : Tile) (j : Channel shape) : Differentiable ℝ (fun w => enc loops w T j) :=
  rmsNorm_differentiable (by norm_num [rowEps])
    (fun k => hiddenAt_differentiable loops _ _ _ (fun i a => pixelInput_differentiable T i a) k) j

theorem mainInput_differentiable (X : List (Slot × Pos)) (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainInput loops w X i j) := by
  unfold mainInput
  rcases X[i]? with _ | ⟨tok | T, p⟩
  · exact differentiable_const _
  · exact embeddingRow_differentiable tok j
  · exact enc_differentiable loops T j

theorem mainHidden_differentiable (X : List (Slot × Pos)) (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainHidden loops w X t j) :=
  hiddenAt_differentiable loops t _ _ (fun i a => mainInput_differentiable loops X i a) j

theorem forkHidden_differentiable (X : List (Slot × Pos)) (t : ℕ) (T : Tile) (k : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => forkHidden loops w X t T k j) := by
  refine hiddenAt_differentiable loops _ _ _ (fun i a => ?_) j
  by_cases h : i < t
  · simpa [h] using mainInput_differentiable loops X i a
  · simpa [h] using pixelInput_differentiable T (i - t) a

theorem mainLoss_differentiable (keep : Bool → Bool) (X : List (Slot × Pos)) :
    Differentiable ℝ (fun w => mainLoss loops w keep X) := by
  unfold mainLoss
  induction List.range X.length with
  | nil => exact differentiable_const 0
  | cons t l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Differentiable.fun_add ?_ ih
    unfold mainTerm
    split
    · split_ifs
      · exact ce_differentiable _ (mainHidden_differentiable loops X t) _
      · exact differentiable_const 0
    · exact differentiable_const 0

theorem forkLoss_differentiable (X : List (Slot × Pos)) :
    Differentiable ℝ (fun w => forkLoss loops w X) := by
  unfold forkLoss
  induction List.range X.length with
  | nil => exact differentiable_const 0
  | cons t l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Differentiable.fun_add ?_ ih
    unfold forkTerm
    split
    · exact Differentiable.fun_sum fun k _ => ce_differentiable _ (forkHidden_differentiable loops X t _ k) _
    · exact differentiable_const 0

private theorem objective_diff (f : Weights shape → Image × Fin 10 × ℕ → ℝ)
    (hf : ∀ e, Differentiable ℝ (fun w => f w e)) (batch : Batch) :
    Differentiable ℝ (fun w => (batch.zipIdx.map fun e => f w (e.1.1, e.1.2, e.2)).sum / batch.length) := by
  simp only [div_eq_mul_inv]
  refine Differentiable.fun_mul ?_ (differentiable_const _)
  induction batch.zipIdx with
  | nil => exact differentiable_const 0
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (hf _).fun_add ih

example (batch : Batch) : Differentiable ℝ (fun w : Weights shape =>
    (batch.zipIdx.map fun e => w (.frequency 0) * e.2).sum / batch.length) :=
  objective_diff (fun w e => w (.frequency 0) * e.2.2) (fun _ => (differentiable_apply _).mul_const _) batch

theorem textObjective_differentiable (batch : Batch) :
    Differentiable ℝ (fun w => textObjective loops w batch) :=
  objective_diff (fun w e => textLoss loops w (read (pair e.1 e.2.1 e.2.2)))
    (fun _ => mainLoss_differentiable loops _ _) batch

theorem imageObjective_differentiable (batch : Batch) :
    Differentiable ℝ (fun w => imageObjective loops w batch) :=
  objective_diff (fun w e => imageLoss loops w (read (pair e.1 e.2.1 e.2.2)))
    (fun _ => (mainLoss_differentiable loops _ _).fun_add (forkLoss_differentiable loops _)) batch

end Transformer.CapriCenti.V2
