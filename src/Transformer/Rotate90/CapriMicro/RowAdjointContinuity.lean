module

public import Transformer.Rotate90.CapriMicro.BlockAdjointContinuity
public import Transformer.Rotate90.CapriMicro.RowAdjoint

/-!
# Continuity of a native row gradient away from ReLU ties

Sources: the native reverse pass in `CapriMicro.RowAdjoint` and step 12
of “Normalization order and residual scaling matter”. For each row the
condition is on the Up preactivations actually reached in the forward
pass. The proof follows the reverse suffix and accounts for all three
contributions to the tied table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Paired (inputAdjoint rmsTangent)
open CapriMini.Projected (embedding)

variable {pairs ffnWidth depth : ℕ+}

/-- The value read by ReLU at neuron `i` of the stored layer `j`. -/
noncomputable def reluPreactivation (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) : ℝ :=
  dense (layer w j).up (layerInput w a b j) i

private noncomputable def prefixInput (w : Weights pairs ffnWidth depth) (a b : Token) (k : ℕ) :
    Channel pairs → ℝ :=
  stackState (residualGain depth) ((layers w).take k) (tiedInput (rows w) a b)

private theorem continuous_prefixInput (a b : Token) (k : ℕ) :
    Continuous fun w : Weights pairs ffnWidth depth => prefixInput w a b k := by
  let indices : List (Fin (depth : ℕ)) := List.ofFn id
  have h (w : Weights pairs ffnWidth depth) : layers w = indices.map (layer w) := by
    simp only [layers, indices, List.map_ofFn, Function.comp_id]
  simp only [prefixInput, h, ← List.map_take, stackState]
  exact continuous_layerFold _ (continuous_tiedInput a b)

/-- The forward preactivation before each native ReLU is continuous in the weights. -/
theorem continuous_reluPreactivation (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    Continuous fun w : Weights pairs ffnWidth depth => reluPreactivation w a b j i :=
  (continuous_apply i).comp (continuous_dense (continuous_upLayer j) (continuous_prefixInput a b j.val))

private theorem prefixInput_succ (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) :
    prefixInput w a b (j.val + 1) =
      projectedBlock epsilon (residualGain depth) firstTwelveSites (layer w j) (prefixInput w a b j.val) := by
  have hj : j.val < (layers w).length := by rw [layers_length]; exact j.isLt
  simp only [prefixInput, stackState, List.take_succ_eq_append_getElem hj, layers_getElem w j,
    List.foldl_append, List.foldl_cons, List.foldl_nil]

private noncomputable def suffixPullback (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (k : ℕ) : Channel pairs → ℝ :=
  stackInputPullback (residualGain depth) (terminalCotangent w d) ((layers w).drop k)
    (prefixInput w a b k)

private theorem continuousAt_suffix {w : Weights pairs ffnWidth depth} (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContinuousAt d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) (k : ℕ) (hk : k ≤ (depth : ℕ)) :
    ContinuousAt (fun v => suffixPullback v a b (d v) k) w := by
  refine Nat.decreasingInduction (motive := fun n _ =>
    ContinuousAt (fun v => suffixPullback v a b (d v) n) w) (fun n hn ih => ?_) ?_ hk
  · let j : Fin (depth : ℕ) := ⟨n, hn⟩
    have h (v : Weights pairs ffnWidth depth) : suffixPullback v a b (d v) n =
        (blockPullback (residualGain depth) (layer v j) (prefixInput v a b n)
          (suffixPullback v a b (d v) (n + 1))).input := by
      have hlt : n < (layers v).length := by rw [layers_length]; exact hn
      have hget : (layers v)[n]'hlt = layer v j := layers_getElem v j
      rw [suffixPullback, List.drop_eq_getElem_cons hlt, hget, stackInputPullback, suffixPullback]
      rw [prefixInput_succ v a b j]
    simp only [h]
    exact (continuousAt_blockPullback _ (continuous_upLayer j) (continuous_downLayer j)
      (continuous_prefixInput a b n) ih (hgate j)).1
  · have hdrop (v : Weights pairs ffnWidth depth) : (layers v).drop (depth : ℕ) = [] :=
      List.drop_eq_nil_iff.mpr (layers_length v).le
    simp only [suffixPullback, hdrop, stackInputPullback]
    exact continuousAt_denseAdjoint (continuous_pi fun i => continuous_pi fun q =>
      ((continuous_apply i).comp ((continuous_apply q).comp continuous_rows))) hd

private theorem continuousAt_layerMatrices {w : Weights pairs ffnWidth depth} (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContinuousAt d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) (j : Fin (depth : ℕ)) :
    ContinuousAt (fun v => (layerPullback v a b (d v) j).up) w ∧
      ContinuousAt (fun v => (layerPullback v a b (d v) j).down) w := by
  have h := continuousAt_blockPullback (residualGain depth) (continuous_upLayer j)
    (continuous_downLayer j) (continuous_prefixInput a b j.val)
    (continuousAt_suffix a b hd hgate (j.val + 1) j.isLt) (hgate j)
  simp only [suffixPullback, prefixInput_succ] at h
  simpa only [prefixInput, layerPullback, layerInput] using h.2

private theorem continuousAt_embeddingPullback {w : Weights pairs ffnWidth depth} (a b q : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContinuousAt d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContinuousAt (fun v => embeddingPullback v a b (d v) q) w := by
  let back (v : Weights pairs ffnWidth depth) := inputCotangent v a b (d v)
  have hback : ContinuousAt back w := by
    simpa only [suffixPullback, List.drop_zero, prefixInput, stackState, List.take_zero, List.foldl_nil,
      back, inputCotangent] using continuousAt_suffix a b hd hgate 0 (Nat.zero_le _)
  unfold embeddingPullback
  apply continuousAt_rmsTangent ((continuous_apply q).comp continuous_embedding)
  apply continuousAt_pi.mpr
  intro i
  apply ((continuousAt_pi.mp hd q).mul (((continuous_apply i).comp (continuous_hidden a b)).continuousAt)).add
  change ContinuousAt (fun v => inputAdjoint a b q (back v) i) w
  unfold inputAdjoint
  apply ContinuousAt.add
  · split_ifs
    · exact continuousAt_pi.mp hback i
    · exact continuousAt_const
  · split_ifs
    · apply ContinuousAt.neg
      unfold rotate90
      split_ifs
      · exact (continuousAt_pi.mp hback _).neg
      · exact continuousAt_pi.mp hback _
    · exact continuousAt_const

private theorem continuous_rowLossCotangent (a b q : Token) :
    Continuous fun w : Weights pairs ffnWidth depth => rowLossCotangent w a b q := by
  have h (c : Token) := Real.continuous_exp.comp
    (continuous_logits (pairs := pairs) (ffnWidth := ffnWidth) (depth := depth) a b c)
  refine continuous_pi fun c => ((h c).div (continuous_finsetSum _ fun j _ => h j) ?_).sub continuous_const
  intro w
  exact (sum_exp_pos (logits w a b) c).ne'

/-- The gradient passed to AdamW for a row is continuous at every weight
vector with nonzero realized ReLU preactivations on that row. -/
theorem continuousAt_rowGradient {w : Weights pairs ffnWidth depth} (a b target : Token)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContinuousAt (fun v => rowGradient v a b target) w := by
  have hd := (continuous_rowLossCotangent (pairs := pairs) (ffnWidth := ffnWidth) (depth := depth)
    a b target).continuousAt (x := w)
  apply continuousAt_pi.mpr
  rintro (⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩)
  · exact continuousAt_pi.mp (continuousAt_embeddingPullback a b q hd hgate) i
  · exact continuousAt_pi.mp (continuousAt_pi.mp (continuousAt_layerMatrices a b hd hgate j).1 i) k
  · exact continuousAt_pi.mp (continuousAt_pi.mp (continuousAt_layerMatrices a b hd hgate j).2 k) i

example : ContinuousAt (fun v : Weights 1 1 1 => rowGradient v 0 1 0) (fun _ => 1) := by
  apply continuousAt_rowGradient
  intro j i
  have hj : j = 0 := Fin.eq_zero j
  subst j
  let r := 1 / Real.sqrt (epsilon + meanSquare (fun _ : Channel 1 => (1 : ℝ)))
  have hr : 0 < r := div_pos zero_lt_one (Real.sqrt_pos.mpr (rmsNorm_radicand_pos epsilon_pos _))
  unfold reluPreactivation layerInput stackState
  change dense (fun (_ : Channel 1) (_ : Inner 1) => (1 : ℝ))
    (tiedInput (fun _ (_ : Channel 1) => r) (0 : Token) 1) i ≠ 0
  rw [dense, Fintype.sum_prod_type]
  change (∑ j : Fin 1, ∑ k : Fin 2,
    tiedInput (fun _ (_ : Channel 1) => r) (0 : Token) 1 (j, k) * 1) ≠ 0
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  simpa only [Fin.sum_univ_one, Fin.sum_univ_two, tiedInput, rotate90, ite_true, h10, ite_false,
    add_neg_cancel, mul_one, zero_add] using (add_pos hr hr).ne'

end Transformer.Rotate90.CapriMicro.CapriNorm
