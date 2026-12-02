module

public import Transformer.Rotate90.CapriMicro.CapriNorm

/-!
# The capri-norm scores are continuous in the weights

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 3. The limit
argument of WD4 needs the gradient of the auxiliary product to move continuously with the
backbone. The forward pass of mask 675 is built from RMSNorm with a positive epsilon, dense
maps, ReLU and the tied readout, so the normalized rows (`continuous_rows`) and the class
scores (`continuous_logits`) are continuous in the weights. Every normalized row has squared
norm at most its width (`sum_sq_rows_le`).
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Projected (embedding upMatrix downMatrix)

variable {pairs ffnWidth depth : ℕ+}

lemma epsilon_pos : 0 < epsilon := by norm_num [epsilon]

/-- RMSNorm with a positive epsilon is continuous. -/
lemma continuous_rmsNorm {I : Type*} [Fintype I] {eps : ℝ} (heps : 0 < eps) :
    Continuous (rmsNorm eps : (I → ℝ) → I → ℝ) := by
  refine continuous_pi fun i => (continuous_apply i).div ?_ fun v =>
    (Real.sqrt_pos.2 (rmsNorm_radicand_pos heps v)).ne'
  exact (continuous_const.add ((continuous_finsetSum _ fun j _ =>
    (continuous_apply j).pow 2).div_const _)).sqrt

/-- A dense map is continuous in the matrix and the vector together. -/
lemma continuous_dense {α C H : Type*} [TopologicalSpace α] [Fintype C] {A : α → C → H → ℝ}
    {v : α → C → ℝ} (hA : Continuous A) (hv : Continuous v) :
    Continuous fun x => dense (A x) (v x) :=
  continuous_pi fun j => continuous_finsetSum _ fun i _ =>
    ((continuous_apply i).comp hv).mul ((continuous_apply j).comp ((continuous_apply i).comp hA))

lemma continuous_embedding : Continuous (embedding : Weights pairs ffnWidth depth → _) :=
  continuous_pi fun _ => continuous_pi fun _ => continuous_apply _

lemma continuous_rows : Continuous (rows : Weights pairs ffnWidth depth → _) :=
  continuous_pi fun q => (continuous_rmsNorm epsilon_pos).comp
    ((continuous_apply q).comp continuous_embedding)

/-- One block of mask 675 is continuous in its two matrices and its input. -/
lemma continuous_block {α : Type*} [TopologicalSpace α] {up : α → Channel pairs →
    Inner ffnWidth → ℝ} {down : α → Inner ffnWidth → Channel pairs → ℝ}
    {x : α → Channel pairs → ℝ} (hup : Continuous up) (hdown : Continuous down)
    (hx : Continuous x) (gain : ℝ) :
    Continuous fun a i => x a i + gain * rmsNorm epsilon (dense (down a)
      (rmsNorm epsilon (fun j => max 0 (dense (up a) (x a) j)))) i := by
  have hact : Continuous fun a => rmsNorm epsilon (fun j => max 0 (dense (up a) (x a) j)) :=
    (continuous_rmsNorm epsilon_pos).comp (continuous_pi fun j => continuous_const.max
      ((continuous_apply j).comp (continuous_dense hup hx)))
  have hw := (continuous_rmsNorm epsilon_pos).comp (continuous_dense hdown hact)
  exact continuous_pi fun i => ((continuous_apply i).comp hx).add
    (continuous_const.mul ((continuous_apply i).comp hw))

lemma continuous_upLayer (j : Fin (depth : ℕ)) :
    Continuous (fun w : Weights pairs ffnWidth depth => (layer w j).up) :=
  continuous_pi fun _ => continuous_pi fun _ => continuous_apply _

lemma continuous_downLayer (j : Fin (depth : ℕ)) :
    Continuous (fun w : Weights pairs ffnWidth depth => (layer w j).down) :=
  continuous_pi fun _ => continuous_pi fun _ => continuous_apply _

/-- The rotated operand sum is continuous in the tied table. -/
theorem continuous_tiedInput (a b : Token) :
    Continuous fun w : Weights pairs ffnWidth depth => tiedInput (rows w) a b := by
  refine continuous_pi fun i => ((continuous_apply i).comp ((continuous_apply a).comp
    continuous_rows)).add ?_
  unfold rotate90
  split_ifs
  · exact ((continuous_apply _).comp ((continuous_apply b).comp continuous_rows)).neg
  · exact ((continuous_apply _).comp ((continuous_apply b).comp continuous_rows))

/-- The forward pass over any ordered segment is continuous in the weights. -/
theorem continuous_layerFold (l : List (Fin (depth : ℕ)))
    {x : Weights pairs ffnWidth depth → Channel pairs → ℝ} (hx : Continuous x) :
    Continuous fun w => (l.map (layer w)).foldl
      (fun v block => projectedBlock epsilon (residualGain depth) firstTwelveSites block v) (x w) := by
  induction l generalizing x with
  | nil => exact hx
  | cons j l ih =>
    simp only [List.map_cons, List.foldl_cons]
    apply ih
    simp_rw [projectedBlock_firstTwelve_eq]
    exact continuous_block (continuous_upLayer j) (continuous_downLayer j) hx _

/-- The hidden state is continuous in the weights. -/
lemma continuous_hidden (a b : Token) :
    Continuous fun w : Weights pairs ffnWidth depth => hidden w a b := by
  simp only [hidden_eq_fold, layers, List.ofFn_eq_map]
  simpa only [projectedBlock_firstTwelve_eq] using
    continuous_layerFold (List.finRange _) (continuous_tiedInput a b)

example := continuous_layerFold (pairs := 8) (ffnWidth := 16) (depth := 4)
  [0, 1] (continuous_tiedInput 0 1)

/-- **The capri-norm scores are continuous in the weights.** -/
theorem continuous_logits (a b q : Token) :
    Continuous fun w : Weights pairs ffnWidth depth => logits w a b q :=
  continuous_finsetSum _ fun i _ => ((continuous_apply i).comp (continuous_hidden a b)).mul
    ((continuous_apply i).comp ((continuous_apply q).comp continuous_rows))

/-- A normalized row has squared norm at most its width: `‖v‖² / (ε + ‖v‖² / N) < N`. -/
theorem sum_sq_rows_le (w : Weights pairs ffnWidth depth) (q : Token) :
    ∑ i, rows w q i ^ 2 ≤ Fintype.card (Channel pairs) := by
  set v := embedding w q
  have hN : (0 : ℝ) < Fintype.card (Channel pairs) := by exact_mod_cast Fintype.card_pos
  have hS : 0 ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hR := rmsNorm_radicand_pos epsilon_pos v
  have hsq : ∀ i, rows w q i ^ 2 = v i ^ 2 / (epsilon + meanSquare v) := fun i => by
    rw [rows, rmsNorm, div_pow, Real.sq_sqrt hR.le]
  simp only [hsq, ← Finset.sum_div]
  rw [div_le_iff₀ hR, meanSquare, mul_add, mul_div_cancel₀ _ hN.ne']
  nlinarith [epsilon_pos]

end Transformer.Rotate90.CapriMicro.CapriNorm
