module

public import Transformer.CapriMilli.V1.BackwardBounds
public import Transformer.CapriMilli.V1.StackDerivative
public import Mathlib.Analysis.InnerProductSpace.Adjoint

/-!
# The v1 readout is differentiable in its weights

Field Notes “Capri-Milli v1”, forward and backward bounds. Every score row
has at least one visible key, and the actual RMSNorm denominators have
positive epsilon. The zero checkpoint cancels both factors of the tied dot
product, including their first-order contributions.
-/

@[expose] public section

namespace Transformer.CapriMilli.V1

open Capri (Shape Weights Row Layer Channel addWrite realOps project dot)
open Landscape.Neural (rmsNorm)

variable {s : Shape} {document : ℕ+}

private theorem stack_diff (tokens : Fin (document : ℕ) → Capri.Token s)
    (passes : Capri.MiddlePasses) (t : Fin (document : ℕ)) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s =>
      Capri.runStack realOps (block w) id passes (fun i => embeddingRow w (tokens i)) t j) :=
  stackAt_differentiable (fun i _ => i.val) _ (fun i => embeddingRow_differentiable (tokens i)) passes t j

example (position : Fin 2 → Capri.Band s → ℝ) (token : Fin 2 → Capri.Token s) (j : Channel s) :
    Differentiable ℝ (fun w : Weights s => Capri.runStack realOps
      (blockAt (document := 2) position w) id 2 (fun i => embeddingRow w (token i)) 1 j) := by
  apply stackAt_differentiable
  intro i k
  exact rmsNorm_differentiable (by norm_num [Capri.rowEps])
    (fun a => differentiable_apply (Capri.Coordinate.embedding (token i) a)) k

/-- Every tied v1 logit is differentiable in the full weight tensor. -/
theorem forward_differentiable (passes : Capri.MiddlePasses)
    (tokens : Fin (document : ℕ) → Capri.Token s) (t : Fin (document : ℕ)) (q : Capri.Token s) :
    Differentiable ℝ (fun w : Weights s => forward passes w tokens t q) := by
  unfold forward forwardAt forwardAtWith dot realOps
  dsimp only
  exact Differentiable.fun_sum (fun i _ => (stack_diff tokens passes t i).mul (embeddingRow_differentiable q i))

private theorem zero_embedding (u : Capri.Token s) (i : Channel s) :
    embeddingRow (0 : Weights s) u i = 0 := by
  simp [embeddingRow, Capri.embedRow, rmsNorm]

private theorem zero_stack (passes : Capri.MiddlePasses) (tokens : Fin (document : ℕ) → Capri.Token s) :
    Capri.runStack realOps (block (0 : Weights s)) id passes
      (fun i => embeddingRow 0 (tokens i)) = fun _ _ => 0 := by
  let z : Fin (document : ℕ) → Row s ℝ := fun _ _ => 0
  have he : (fun i => embeddingRow (0 : Weights s) (tokens i)) = z :=
    funext (fun i => funext (zero_embedding (tokens i)))
  have hb (l : Layer s) (x : Fin (document : ℕ) → Row s ℝ) :
      block (0 : Weights s) l x = x := by
    funext t i
    simp [block, blockAt, blockAtWith, blockAtWithGain, attentionWriteAtWith, ffnWrite, project, realOps, rmsNorm, addWrite]
  have hf (ls : List (Layer s)) (m : Fin (document : ℕ) → Option (Row s ℝ))
      (hm : Capri.addMessage realOps z m = z) :
      ls.foldl (fun x l => block (0 : Weights s) l (Capri.addMessage realOps x m)) z = z := by
    induction ls with
    | nil => rfl
    | cons l ls ih => rw [List.foldl_cons, hb, hm, ih]
  have hlo (n : ℕ) :
      InklingLoop.passes (Capri.middleWith realOps (block (0 : Weights s))) id z n = z := by
    induction n with
    | zero => exact hf _ _ rfl
    | succ n ih =>
      rw [InklingLoop.passes, ih]
      exact hf _ _ (by funext i j; simp [z, Capri.addMessage, addWrite, realOps])
  rw [he]
  simp only [Capri.runStack, hb, hlo, ite_self, z]

/-- At the all-zero checkpoint every weight derivative of a full tied logit
is zero. Both factors of each readout product vanish. -/
theorem forward_hasFDerivAt_zero (passes : Capri.MiddlePasses)
    (tokens : Fin (document : ℕ) → Capri.Token s) (t : Fin (document : ℕ)) (q : Capri.Token s) :
    HasFDerivAt (fun w : Weights s => forward passes w tokens t q) (0 : Weights s →L[ℝ] ℝ) 0 := by
  let term (i : Channel s) (w : Weights s) :=
    Capri.runStack realOps (block w) id passes (fun j => embeddingRow w (tokens j)) t i *
      embeddingRow w q i
  have ht (i : Channel s) : HasFDerivAt (term i) (0 : Weights s →L[ℝ] ℝ) 0 := by
    have hx := (stack_diff tokens passes t i (0 : Weights s)).hasFDerivAt
    have hy := (embeddingRow_differentiable q i (0 : Weights s)).hasFDerivAt
    have hp := hx.mul hy
    change HasFDerivAt (term i) _ _ at hp
    simpa only [zero_stack passes tokens, zero_embedding, zero_smul, add_zero] using hp
  change HasFDerivAt (fun w => ∑ i, term i w) _ _
  simpa only [Finset.sum_const_zero] using HasFDerivAt.fun_sum (fun i _ => ht i)

/-- The greatest possible gradient norm is unbounded even at the fixed
division width and depth, with exactly one pass through the middle stack. -/
theorem division_backward_unbounded (B : ℝ) :
    ∃ w : DivisionWeightSpace, B < ‖fderiv ℝ divisionReadout w‖ := by
  by_contra! h
  apply no_uniform_backward_bound
  refine ⟨B, fun w => ⟨_, ?_, h w⟩⟩
  have hcoord : Differentiable ℝ (WithLp.ofLp : DivisionWeightSpace → Weights divisionShape) :=
    differentiable_pi.mpr (fun i =>
      (PiLp.proj 2 (𝕜 := ℝ) (fun _ : Capri.Coordinate divisionShape => ℝ) i).differentiable)
  have hd : Differentiable ℝ divisionReadout :=
    (forward_differentiable (document := 2) 1 (fun _ => 0) 0 0).comp hcoord
  exact (hd w).hasFDerivAt

/-- Reverse mode uses the adjoint, whose operator norm has the same
unbounded supremum over division checkpoints. -/
theorem division_backward_adjoint_unbounded (B : ℝ) :
    ∃ w : DivisionWeightSpace, B < ‖ContinuousLinearMap.adjoint (fderiv ℝ divisionReadout w)‖ := by
  obtain ⟨w, hw⟩ := division_backward_unbounded B
  exact ⟨w, by rw [ContinuousLinearMap.adjoint.norm_map]; exact hw⟩

end Transformer.CapriMilli.V1
