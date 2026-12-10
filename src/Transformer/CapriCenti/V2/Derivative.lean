module

public import Transformer.CapriCenti.V2.Training
public import Transformer.CapriMilli.V1.StackDerivative

/-!
# Capri-Centi v2: both objectives are differentiable

Source: the capri_centi notes, `model_v2.md` §4–§7. Every loss is differentiable in all weights,
through pass 1, the main stream and the forks, so the coordinate partials of `gradient` are the
gradient. Training uses the gain of the ring schedule (`loops : ℕ+`). The attention write is
differentiable by Milli v1's `attentionWriteAtWith_differentiable`; the feed-forward without the
RMSNorm after SiLU is proved here.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable
  attentionWriteAtWith attentionWriteAtWith_differentiable)
open Landscape.Neural (crossEntropy sum_exp_pos silu)

theorem feedForward_differentiable (l : Layer shape) {y : Weights shape → Row shape ℝ}
    (hy : ∀ i, Differentiable ℝ (fun w => y w i)) (j : Channel shape) :
    Differentiable ℝ (fun w => feedForward w l (y w) j) := by
  have hs : Differentiable ℝ silu := fun u => (Landscape.Neural.analyticAt_silu u).differentiableAt
  have hup (a b) : Differentiable ℝ (fun w : Weights shape => w (.ffnUp l a b)) := differentiable_apply _
  have hdown (a b) : Differentiable ℝ (fun w : Weights shape => w (.ffnDown l a b)) := differentiable_apply _
  have hu (k) : Differentiable ℝ (fun w => silu (project realOps (y w) (fun a b => w (.ffnUp l a b)) k)) := by
    refine hs.comp ?_
    unfold project realOps
    fun_prop
  unfold feedForward
  refine rmsNorm_differentiable (by norm_num [rowEps]) (fun i => ?_) j
  unfold project realOps
  fun_prop

theorem residualBlock_differentiable (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band shape → ℝ) (l : Layer shape)
    {x : Weights shape → Fin (n + 1) → Row shape ℝ} (hx : ∀ t j, Differentiable ℝ (fun w => x w t j))
    (t : Fin (n + 1)) (j : Channel shape) :
    Differentiable ℝ (fun w => residualBlock γ position w l (x w) t j) := by
  have ha (i) := attentionWriteAtWith_differentiable (pairedBaseFrequency shape) (qkε := rowEps) (scoreε := rowEps)
    (by norm_num [rowEps]) (by norm_num [rowEps]) l t.val (fun u => position (u.castLE t.isLt)) (hx t) (fun u => hx (u.castLE t.isLt)) i
  let y := fun w i => x w t i + γ * attentionWriteAtWith (pairedBaseFrequency shape) rowEps rowEps w l t.val
    (fun u => position (u.castLE t.isLt)) (x w t) (fun u => x w (u.castLE t.isLt)) i
  have hy (i) : Differentiable ℝ (fun w => y w i) := (hx t i).add ((ha i).const_mul _)
  exact (hy j).add ((feedForward_differentiable l hy j).const_mul _)

variable (loops : ℕ+)

theorem hiddenAt_differentiable (t : ℕ) (point : ℕ → AxialPoint 2) (input : Weights shape → ℕ → Row shape ℝ)
    (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel shape) :
    Differentiable ℝ (fun w => hiddenAt loops w t point (input w) j) := by
  let pos (i : Fin (t + 1)) (k : Band shape) : ℝ := (point i).get (axialBandAxis 2 k)
  have diff (ls : List (Layer shape)) (state : Weights shape → Fin (t + 1) → Row shape ℝ)
      (hs : ∀ u c, Differentiable ℝ (fun w => state w u c)) :
      ∀ u c, Differentiable ℝ (fun w => ls.foldl
        (fun x l => residualBlock (StackConfig.gamma loops shape) pos w l x) (state w) u c) := by
    induction ls generalizing state with
    | nil => exact hs
    | cons l ls ih => exact ih _ (residualBlock_differentiable _ pos l hs)
  exact diff (ringSchedule shape loops) (fun w i => input w i) (fun i => hx i) (Fin.last t) j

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

theorem enc_differentiable (pre : List (Token shape × Pos)) (T : Tile) (j : Channel shape) :
    Differentiable ℝ (fun w => enc loops w pre T j) := by
  refine rmsNorm_differentiable (by norm_num [rowEps])
    (fun k => hiddenAt_differentiable loops _ _ _ (fun i a => ?_) k) j
  rcases pre[i]? with _ | ⟨tok, p⟩
  · exact pixelInput_differentiable T _ a
  · exact embeddingRow_differentiable tok a

theorem mainInput_differentiable (X : List (Slot × Pos)) (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainInput loops w X i j) := by
  unfold mainInput
  rcases X[i]? with _ | ⟨tok | T, p⟩
  · exact differentiable_const _
  · exact embeddingRow_differentiable tok j
  · exact enc_differentiable loops _ T j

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
