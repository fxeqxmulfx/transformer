module

public import Transformer.CapriCenti.V4.Training
public import Transformer.CapriCenti.V3.Derivative

/-!
# Capri-Centi v4: both objectives are differentiable

Source: the capri_centi notes, `model_v4.md` §3–§8 at revision `fca8582`. Every loss is
differentiable in all weights, through pass 1, the stream and the branches of pass 2 and, in the
three-pass model, the clean rows and pass 3; so the coordinate partials of `gradient` are the
gradient. The attention write is differentiable by `attentionWrite_differentiable`, the
feed-forward for every differentiable activation (`feedForward_differentiable`), among them v4's
`silu` (`silu_differentiable`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open CapriMilli.V1 (embeddingRow embeddingRow_differentiable rmsNorm_differentiable)
open Landscape.Neural (silu)
open V2 (Batch Pos Tile)
open V3 (shape Slot Passes pixelInput_differentiable
  keptCe_differentiable)

variable {activation : ℝ → ℝ}

/-- v4's activation is differentiable. -/
theorem silu_differentiable : Differentiable ℝ silu :=
  fun u => (Landscape.Neural.analyticAt_silu u).differentiableAt

section Block

variable {s : Shape}

theorem feedForward_differentiable (smooth : Differentiable ℝ activation) (l : Layer s)
    {y : Weights s → Row s ℝ} (hy : ∀ i, Differentiable ℝ (fun w => y w i)) (j : Channel s) :
    Differentiable ℝ (fun w => feedForward activation w l (y w) j) := by
  have hu (k) : Differentiable ℝ
      (fun w => activation (project realOps (y w) (fun a b => w (.ffnUp l a b)) k)) := by
    refine smooth.comp ?_
    unfold project realOps
    fun_prop
  unfold feedForward
  refine rmsNorm_differentiable (by norm_num [rowEps]) (fun i => ?_) j
  unfold project realOps
  fun_prop

theorem residualBlock_differentiable (smooth : Differentiable ℝ activation) (γ : ℝ) {n : ℕ}
    (position : Fin (n + 1) → Band s → ℝ)
    (l : Layer s) {x : Weights s → Fin (n + 1) → Row s ℝ}
    (hx : ∀ t j, Differentiable ℝ (fun w => x w t j)) (t : Fin (n + 1)) (j : Channel s) :
    Differentiable ℝ (fun w => residualBlock activation γ position w l (x w) t j) := by
  have ha (i) := attentionWrite_differentiable l t.val (fun u => position (u.castLE t.isLt)) (hx t)
    (fun u => hx (u.castLE t.isLt)) i
  let y := fun w i => x w t i + γ * attentionWrite w l t.val
    (fun u => position (u.castLE t.isLt)) (x w t) (fun u => x w (u.castLE t.isLt)) i
  have hy (i) : Differentiable ℝ (fun w => y w i) := (hx t i).add ((ha i).const_mul _)
  exact (hy j).add ((feedForward_differentiable smooth l hy j).const_mul _)

example (l : Layer s) (tok : Token s) (t : Fin 3) (j : Channel s) :
    Differentiable ℝ (fun w => residualBlock silu (gain s)
      (fun _ _ => 0) w l (fun _ => embeddingRow w tok) t j) :=
  residualBlock_differentiable silu_differentiable _ _ l (fun _ => embeddingRow_differentiable tok)
    t j

theorem hiddenAt_differentiable (smooth : Differentiable ℝ activation) (t : ℕ)
    (point : ℕ → AxialPoint 2) (input : Weights s → ℕ → Row s ℝ)
    (hx : ∀ i j, Differentiable ℝ (fun w => input w i j)) (j : Channel s) :
    Differentiable ℝ (fun w => hiddenAt activation w t point (input w) j) := by
  let pos (i : Fin (t + 1)) (k : Band s) : ℝ := (point i).get (axialBandAxis 2 k)
  have diff (ls : List (Layer s)) (state : Weights s → Fin (t + 1) → Row s ℝ)
      (hs : ∀ u c, Differentiable ℝ (fun w => state w u c)) :
      ∀ u c, Differentiable ℝ (fun w => ls.foldl
        (fun x l => residualBlock activation (gain s) pos w l x) (state w) u c) := by
    induction ls generalizing state with
    | nil => exact hs
    | cons l ls ih => exact ih _ (residualBlock_differentiable smooth _ pos l hs)
  exact diff (List.finRange _) (fun w i => input w i) (fun i => hx i) (Fin.last t) j

example (t : ℕ) (tok : Token s) (j : Channel s) :
    Differentiable ℝ (fun w => hiddenAt silu w t Stream.globalPoint (fun _ => embeddingRow w tok)
      j) :=
  hiddenAt_differentiable silu_differentiable t _ _ (fun _ a => embeddingRow_differentiable _ a) j

end Block

theorem streamInput_differentiable (smooth : Differentiable ℝ activation) (X : List (Slot × Pos))
    (i : ℕ) (j : Channel shape) :
    Differentiable ℝ (fun w => streamInput activation w X i j) := by
  unfold streamInput
  rcases X[i]? with _ | ⟨tok | T, p⟩
  · exact differentiable_const _
  · exact embeddingRow_differentiable tok j
  · exact rmsNorm_differentiable (by norm_num [rowEps])
      (fun k => hiddenAt_differentiable smooth _ _ _ (fun i a => pixelInput_differentiable T i a)
        k) j

theorem branchHidden_differentiable (smooth : Differentiable ℝ activation) (X : List (Slot × Pos))
    (t : ℕ) (T : Tile) (k : ℕ)
    (j : Channel shape) : Differentiable ℝ (fun w => branchHidden activation w X t T k j) := by
  refine hiddenAt_differentiable smooth _ _ _ (fun i a => ?_) j
  by_cases h : i < t
  · simpa [h] using streamInput_differentiable smooth X i a
  · simpa [h] using pixelInput_differentiable T (i - t) a

theorem mainHidden_differentiable (smooth : Differentiable ℝ activation) (passes : Passes)
    (X : List (Slot × Pos)) (t : ℕ)
    (j : Channel shape) : Differentiable ℝ (fun w => mainHidden activation w passes X t j) := by
  cases passes with
  | two =>
    exact hiddenAt_differentiable smooth t _ _ (fun i a => streamInput_differentiable smooth X i a) j
  | three =>
    refine hiddenAt_differentiable smooth t _ _ (fun i a => ?_) j
    unfold cleanInput
    rcases X[i]? with _ | ⟨tok | T, p⟩
    · exact streamInput_differentiable smooth X i a
    · exact streamInput_differentiable smooth X i a
    · exact rmsNorm_differentiable (by norm_num [rowEps])
        (fun k => branchHidden_differentiable smooth X i T 80 k) a

theorem lossWith_differentiable (smooth : Differentiable ℝ activation) (passes : Passes)
    (keep : Bool → Bool) (X : List (Slot × Pos)) :
    Differentiable ℝ (fun w => lossWith activation w passes keep X) := by
  have opt (o : Weights shape → Row shape ℝ) (ho : ∀ k, Differentiable ℝ (fun w => o w k))
      (y : Option (Token shape)) :
      Differentiable ℝ (fun w => (y.map (V3.keptCe w keep (o w))).getD 0) := by
    rcases y with _ | tok
    · exact differentiable_const 0
    · exact keptCe_differentiable keep o ho tok
  unfold lossWith
  induction List.range X.length with
  | nil => exact differentiable_const 0
  | cons t l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Differentiable.fun_add (Differentiable.fun_add ?_ ?_) ih
    · exact opt _ (mainHidden_differentiable smooth passes X t) _
    · unfold branchTerm
      split
      · next T p _ =>
        exact (Differentiable.fun_sum fun (k : Fin 80) _ => keptCe_differentiable keep _
          (branchHidden_differentiable smooth X t T k) _).fun_add
          (opt _ (branchHidden_differentiable smooth X t T 80) _)
      · exact differentiable_const 0

theorem textObjective_differentiable (smooth : Differentiable ℝ activation) (passes : Passes)
    (batch : Batch) :
    Differentiable ℝ (fun w => textObjective activation passes w batch) := by
  simp only [textObjective, div_eq_mul_inv]
  refine Differentiable.fun_mul ?_ (differentiable_const _)
  induction batch.zipIdx with
  | nil => exact differentiable_const 0
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (lossWith_differentiable smooth passes _ _).fun_add ih

theorem imageObjective_differentiable (smooth : Differentiable ℝ activation) (passes : Passes)
    (batch : Batch) :
    Differentiable ℝ (fun w => imageObjective activation passes w batch) := by
  simp only [imageObjective, div_eq_mul_inv]
  refine Differentiable.fun_mul ?_ (differentiable_const _)
  induction batch.zipIdx with
  | nil => exact differentiable_const 0
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (lossWith_differentiable smooth passes _ _).fun_add ih

end Transformer.CapriCenti.V4
