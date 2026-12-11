module

public import Transformer.CapriCenti.V3.Training
public import Transformer.CapriMilli.V1.StackDerivative

/-!
# Capri-Centi v3: both objectives are differentiable

Source: the capri_centi notes, `model_v3.md` §3–§8 at revision `5466351`. Every loss is
differentiable in all weights, through pass 1, the stream and the branches of pass 2 and, in the
three-pass model, the clean rows and pass 3, for any stack configuration; so the coordinate
partials of `gradient` are the gradient. The attention write is differentiable by Milli v1's
`attentionWriteAtWith_differentiable`; the feed-forward without the RMSNorm after SiLU is proved
here, for any shape.
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable
  attentionWriteAtWith attentionWriteAtWith_differentiable)
open Landscape.Neural (crossEntropy sum_exp_pos silu)
open V2 (Batch Pos Tile pair)

section Block

variable {s : Shape}

theorem feedForward_differentiable (l : Layer s) {y : Weights s → Row s ℝ}
    (hy : ∀ i, Differentiable ℝ (fun w => y w i)) (j : Channel s) :
    Differentiable ℝ (fun w => feedForward w l (y w) j) := by
  have hs : Differentiable ℝ silu := fun u => (Landscape.Neural.analyticAt_silu u).differentiableAt
  have hu (k) : Differentiable ℝ (fun w => silu (project realOps (y w) (fun a b => w (.ffnUp l a b)) k)) := by
    refine hs.comp ?_
    unfold project realOps
    fun_prop
  unfold feedForward
  refine rmsNorm_differentiable (by norm_num [rowEps]) (fun i => ?_) j
  unfold project realOps
  fun_prop

theorem residualBlock_differentiable (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band s → ℝ) (l : Layer s)
    {x : Weights s → Fin (n + 1) → Row s ℝ} (hx : ∀ t j, Differentiable ℝ (fun w => x w t j))
    (t : Fin (n + 1)) (j : Channel s) :
    Differentiable ℝ (fun w => residualBlock γ position w l (x w) t j) := by
  have ha (i) := attentionWriteAtWith_differentiable (pairedBaseFrequency s) (qkε := rowEps) (scoreε := rowEps)
    (by norm_num [rowEps]) (by norm_num [rowEps]) l t.val (fun u => position (u.castLE t.isLt)) (hx t)
    (fun u => hx (u.castLE t.isLt)) i
  let y := fun w i => x w t i + γ * attentionWriteAtWith (pairedBaseFrequency s) rowEps rowEps w l t.val
    (fun u => position (u.castLE t.isLt)) (x w t) (fun u => x w (u.castLE t.isLt)) i
  have hy (i) : Differentiable ℝ (fun w => y w i) := (hx t i).add ((ha i).const_mul _)
  exact (hy j).add ((feedForward_differentiable l hy j).const_mul _)

theorem hiddenAt_differentiable (stack : StackConfig) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : Weights s → ℕ → Row s ℝ) (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel s) :
    Differentiable ℝ (fun w => hiddenAt stack w t point (input w) j) := by
  let pos (i : Fin (t + 1)) (k : Band s) : ℝ := (point i).get (axialBandAxis 2 k)
  have diff (ls : List (Layer s)) (state : Weights s → Fin (t + 1) → Row s ℝ)
      (hs : ∀ u c, Differentiable ℝ (fun w => state w u c)) :
      ∀ u c, Differentiable ℝ (fun w => ls.foldl
        (fun x l => residualBlock (stack.gamma s) pos w l x) (state w) u c) := by
    induction ls generalizing state with
    | nil => exact hs
    | cons l ls ih => exact ih _ (residualBlock_differentiable _ pos l hs)
  exact diff (ringSchedule s stack.turns) (fun w i => input w i) (fun i => hx i) (Fin.last t) j

example (stack : StackConfig) (t : ℕ) (tok : Token s) (j : Channel s) :
    Differentiable ℝ (fun w => hiddenAt stack w t Stream.globalPoint (fun _ => embeddingRow w tok) j) :=
  hiddenAt_differentiable stack t _ _ (fun _ a => embeddingRow_differentiable _ a) j

theorem ce_differentiable (o : Weights s → Row s ℝ) (ho : ∀ k, Differentiable ℝ (fun w => o w k))
    (tok : Token s) : Differentiable ℝ (fun w => ce w (o w) tok) := by
  have hz (q : Token s) : Differentiable ℝ (fun w => tiedLogit w (o w) q) := by
    unfold tiedLogit dot realOps
    exact Differentiable.fun_sum fun k _ => (ho k).mul (embeddingRow_differentiable q k)
  have hs : Differentiable ℝ (fun w => ∑ q, Real.exp (tiedLogit w (o w) q)) :=
    Differentiable.fun_sum (fun q _ => (hz q).exp)
  exact (hs.log (fun w => (sum_exp_pos (tiedLogit w (o w)) tok).ne')).sub (hz tok)

example (tok : Token s) : Differentiable ℝ (fun w => ce w (embeddingRow w tok) tok) :=
  ce_differentiable _ (embeddingRow_differentiable tok) tok

end Block

variable (stack : StackConfig)

theorem pixelInput_differentiable (T : Tile) (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => pixelInput w T i j) := by
  unfold pixelInput
  split_ifs
  · exact embeddingRow_differentiable _ j
  · exact differentiable_const _

theorem streamInput_differentiable (X : List (Slot × Pos)) (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => streamInput stack w X i j) := by
  unfold streamInput
  rcases X[i]? with _ | ⟨tok | T, p⟩
  · exact differentiable_const _
  · exact embeddingRow_differentiable tok j
  · exact rmsNorm_differentiable (by norm_num [rowEps])
      (fun k => hiddenAt_differentiable stack _ _ _ (fun i a => pixelInput_differentiable T i a) k) j

theorem branchHidden_differentiable (X : List (Slot × Pos)) (t : ℕ) (T : Tile) (k : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => branchHidden stack w X t T k j) := by
  refine hiddenAt_differentiable stack _ _ _ (fun i a => ?_) j
  by_cases h : i < t
  · simpa [h] using streamInput_differentiable stack X i a
  · simpa [h] using pixelInput_differentiable T (i - t) a

theorem mainHidden_differentiable (passes : Passes) (X : List (Slot × Pos)) (t : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => mainHidden stack w passes X t j) := by
  cases passes with
  | two => exact hiddenAt_differentiable stack t _ _ (fun i a => streamInput_differentiable stack X i a) j
  | three =>
    refine hiddenAt_differentiable stack t _ _ (fun i a => ?_) j
    unfold cleanInput
    rcases X[i]? with _ | ⟨tok | T, p⟩
    · exact streamInput_differentiable stack X i a
    · exact streamInput_differentiable stack X i a
    · exact rmsNorm_differentiable (by norm_num [rowEps]) (fun k => branchHidden_differentiable stack X i T 80 k) a

theorem keptCe_differentiable (keep : Bool → Bool) (o : Weights shape → Row shape ℝ)
    (ho : ∀ k, Differentiable ℝ (fun w => o w k)) (tok : Token shape) :
    Differentiable ℝ (fun w => keptCe w keep (o w) tok) := by
  unfold keptCe
  split_ifs
  · exact ce_differentiable o ho tok
  · exact differentiable_const 0

example (tok : Token shape) : Differentiable ℝ (fun w => keptCe w id (embeddingRow w tok) tok) :=
  keptCe_differentiable id _ (embeddingRow_differentiable tok) tok

theorem lossWith_differentiable (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) :
    Differentiable ℝ (fun w => lossWith stack w passes keep X) := by
  have opt (o : Weights shape → Row shape ℝ) (ho : ∀ k, Differentiable ℝ (fun w => o w k))
      (y : Option (Token shape)) : Differentiable ℝ (fun w => (y.map (keptCe w keep (o w))).getD 0) := by
    rcases y with _ | tok
    · exact differentiable_const 0
    · exact keptCe_differentiable keep o ho tok
  unfold lossWith
  induction List.range X.length with
  | nil => exact differentiable_const 0
  | cons t l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Differentiable.fun_add (Differentiable.fun_add ?_ ?_) ih
    · exact opt _ (mainHidden_differentiable stack passes X t) _
    · unfold branchTerm
      split
      · next T p _ =>
        exact (Differentiable.fun_sum fun (k : Fin 80) _ => keptCe_differentiable keep _
          (branchHidden_differentiable stack X t T k) _).fun_add
          (opt _ (branchHidden_differentiable stack X t T 80) _)
      · exact differentiable_const 0

theorem textObjective_differentiable (passes : Passes) (batch : Batch) :
    Differentiable ℝ (fun w => textObjective stack passes w batch) := by
  simp only [textObjective, div_eq_mul_inv]
  refine Differentiable.fun_mul ?_ (differentiable_const _)
  induction batch.zipIdx with
  | nil => exact differentiable_const 0
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (lossWith_differentiable stack passes _ _).fun_add ih

theorem imageObjective_differentiable (passes : Passes) (batch : Batch) :
    Differentiable ℝ (fun w => imageObjective stack passes w batch) := by
  simp only [imageObjective, div_eq_mul_inv]
  refine Differentiable.fun_mul ?_ (differentiable_const _)
  induction batch.zipIdx with
  | nil => exact differentiable_const 0
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (lossWith_differentiable stack passes _ _).fun_add ih

end Transformer.CapriCenti.V3
