module

public import Transformer.Rotate90.CapriMicro.BlockAdjointContinuity
public import Transformer.Rotate90.CapriMicro.RowAdjoint

/-!
# Continuity of a native row gradient through stable ReLU pullbacks

Sources: the native reverse pass in `CapriMicro.RowAdjoint` and step 12
of “Normalization order and residual scaling matter”. A tied gate
can carry zero cotangent or remain closed locally. The proof follows
the reverse suffix and accounts for all three contributions to the
tied table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Set Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Paired (inputAdjoint rmsTangent)
open CapriMini.Projected (embedding)
open scoped Topology

variable {pairs ffnWidth depth : ℕ+}

/-- The value read by ReLU at neuron `i` of the stored layer `j`. -/
noncomputable def reluPreactivation (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) : ℝ :=
  dense (layer w j).up (layerInput w a b j) i

/-- The loss cotangent presented to the selected ReLU by the reverse pass. -/
noncomputable def reluRowIncomingCotangent (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) : ℝ :=
  reluIncomingCotangent (residualGain depth) (layer w j) (layerInput w a b j)
    (layerOutputCotangent w a b d j) i

/-- Gate conditions on the realized forward state and reverse suffix of
a row. At a tie the pullback can remain continuous for either reason. -/
def rowPullbackGatesStable (w : Weights pairs ffnWidth depth) (a b : Token) (d : Token → ℝ) : Prop :=
  ∀ j i, reluPreactivation w a b j i ≠ 0 ∨
    reluRowIncomingCotangent w a b d j i = 0 ∨ ∀ᶠ v in 𝓝 w, reluPreactivation v a b j i ≤ 0

/-- Along a restricted set, a tied gate need only stay closed there. -/
def rowPullbackGatesStableWithin (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (s : Set (Weights pairs ffnWidth depth)) : Prop :=
  ∀ j i, reluPreactivation w a b j i ≠ 0 ∨
    reluRowIncomingCotangent w a b d j i = 0 ∨ ∀ᶠ v in 𝓝[s] w, reluPreactivation v a b j i ≤ 0

/-- A zero outgoing Down row at each tie is a structural sufficient
condition, independent of the row's loss cotangent. -/
theorem rowPullbackGatesStable_of_zero_down_at_ties (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ)
    (h : ∀ j i, reluPreactivation w a b j i = 0 → ∀ k, (layer w j).down i k = 0) :
    rowPullbackGatesStable w a b d := by
  intro j i
  by_cases htie : reluPreactivation w a b j i = 0
  · exact Or.inr (Or.inl (reluIncomingCotangent_eq_zero_of_tie_of_down_zero _ _ _ _ i htie (h j i htie)))
  · exact Or.inl htie

/-- The state after the first `k` blocks of a row's forward pass. -/
noncomputable def prefixInput (w : Weights pairs ffnWidth depth) (a b : Token) (k : ℕ) :
    Channel pairs → ℝ :=
  stackState (residualGain depth) ((layers w).take k) (tiedInput (rows w) a b)

theorem continuous_prefixInput (a b : Token) (k : ℕ) :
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

theorem prefixInput_succ (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) :
    prefixInput w a b (j.val + 1) =
      projectedBlock epsilon (residualGain depth) firstTwelveSites (layer w j) (prefixInput w a b j.val) := by
  have hj : j.val < (layers w).length := by rw [layers_length]; exact j.isLt
  simp only [prefixInput, stackState, List.take_succ_eq_append_getElem hj, layers_getElem w j,
    List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- Reverse the suffix after the first `k` blocks using the actual gates. -/
noncomputable def suffixPullback (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (k : ℕ) : Channel pairs → ℝ :=
  stackInputPullback (residualGain depth) (terminalCotangent w d) ((layers w).drop k)
    (prefixInput w a b k)

theorem suffixPullback_succ_eq_layerOutputCotangent (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) :
    suffixPullback w a b d (j.val + 1) = layerOutputCotangent w a b d j := by
  unfold suffixPullback
  rw [prefixInput_succ w a b j]
  rfl

/-- Reversing one more block takes its local pullback of the suffix cotangent. -/
theorem suffixPullback_eq_block_input (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) :
    suffixPullback w a b d j.val =
      (blockPullback (residualGain depth) (layer w j) (prefixInput w a b j.val)
        (suffixPullback w a b d (j.val + 1))).input := by
  have hlt : j.val < (layers w).length := by rw [layers_length]; exact j.isLt
  rw [suffixPullback, List.drop_eq_getElem_cons hlt, layers_getElem w j, stackInputPullback, suffixPullback]
  rw [prefixInput_succ w a b j]

private theorem stable_at_block {w : Weights pairs ffnWidth depth} (a b : Token)
    {s : Set (Weights pairs ffnWidth depth)} (d : Token → ℝ) (j : Fin (depth : ℕ))
    (h : rowPullbackGatesStableWithin w a b d s) :
    ∀ i, dense (layer w j).up (prefixInput w a b j.val) i ≠ 0 ∨
      reluIncomingCotangent (residualGain depth) (layer w j) (prefixInput w a b j.val)
        (suffixPullback w a b d (j.val + 1)) i = 0 ∨
      ∀ᶠ v in 𝓝[s] w, dense (layer v j).up (prefixInput v a b j.val) i ≤ 0 := by
  rw [suffixPullback_succ_eq_layerOutputCotangent]
  exact h j

private theorem continuousWithinAt_suffix {w : Weights pairs ffnWidth depth} (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} {s : Set (Weights pairs ffnWidth depth)}
    (hd : ContinuousWithinAt d s w)
    (hgate : rowPullbackGatesStableWithin w a b (d w) s) (k : ℕ) (hk : k ≤ (depth : ℕ)) :
    ContinuousWithinAt (fun v => suffixPullback v a b (d v) k) s w := by
  refine Nat.decreasingInduction (motive := fun n _ =>
    ContinuousWithinAt (fun v => suffixPullback v a b (d v) n) s w) (fun n hn ih => ?_) ?_ hk
  · let j : Fin (depth : ℕ) := ⟨n, hn⟩
    have h (v : Weights pairs ffnWidth depth) : suffixPullback v a b (d v) n =
        (blockPullback (residualGain depth) (layer v j) (prefixInput v a b n)
          (suffixPullback v a b (d v) (n + 1))).input :=
      suffixPullback_eq_block_input v a b (d v) j
    simp only [h]
    exact (continuousWithinAt_blockPullback_of_stable_relu _ (continuous_upLayer j) (continuous_downLayer j)
      (continuous_prefixInput a b n) ih (stable_at_block a b (d w) j hgate)).1
  · have hdrop (v : Weights pairs ffnWidth depth) : (layers v).drop (depth : ℕ) = [] :=
      List.drop_eq_nil_iff.mpr (layers_length v).le
    simp only [suffixPullback, hdrop, stackInputPullback]
    exact continuousWithinAt_denseAdjoint (continuous_pi fun i => continuous_pi fun q =>
      ((continuous_apply i).comp ((continuous_apply q).comp continuous_rows))) hd

private theorem continuousWithinAt_layerMatrices {w : Weights pairs ffnWidth depth} (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} {s : Set (Weights pairs ffnWidth depth)}
    (hd : ContinuousWithinAt d s w)
    (hgate : rowPullbackGatesStableWithin w a b (d w) s) (j : Fin (depth : ℕ)) :
    ContinuousWithinAt (fun v => (layerPullback v a b (d v) j).up) s w ∧
      ContinuousWithinAt (fun v => (layerPullback v a b (d v) j).down) s w := by
  have h := continuousWithinAt_blockPullback_of_stable_relu (residualGain depth) (continuous_upLayer j)
    (continuous_downLayer j) (continuous_prefixInput a b j.val)
    (continuousWithinAt_suffix a b hd hgate (j.val + 1) j.isLt) (stable_at_block a b (d w) j hgate)
  simp only [suffixPullback_succ_eq_layerOutputCotangent] at h
  simpa only [prefixInput, layerPullback, layerInput] using h.2

private theorem continuousWithinAt_embeddingPullback {w : Weights pairs ffnWidth depth} (a b q : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} {s : Set (Weights pairs ffnWidth depth)}
    (hd : ContinuousWithinAt d s w) (hgate : rowPullbackGatesStableWithin w a b (d w) s) :
    ContinuousWithinAt (fun v => embeddingPullback v a b (d v) q) s w := by
  let back (v : Weights pairs ffnWidth depth) := inputCotangent v a b (d v)
  have hback : ContinuousWithinAt back s w := by
    simpa only [suffixPullback, List.drop_zero, prefixInput, stackState, List.take_zero, List.foldl_nil,
      back, inputCotangent] using continuousWithinAt_suffix a b hd hgate 0 (Nat.zero_le _)
  unfold embeddingPullback
  apply continuousWithinAt_rmsTangent ((continuous_apply q).comp continuous_embedding)
  apply continuousWithinAt_pi.mpr
  intro i
  apply ((continuousWithinAt_pi.mp hd q).mul
    (((continuous_apply i).comp (continuous_hidden a b)).continuousWithinAt)).add
  change ContinuousWithinAt (fun v => inputAdjoint a b q (back v) i) s w
  unfold inputAdjoint
  apply ContinuousWithinAt.add
  · split_ifs
    · exact continuousWithinAt_pi.mp hback i
    · exact continuousWithinAt_const
  · split_ifs
    · apply ContinuousWithinAt.neg
      unfold rotate90
      split_ifs
      · exact (continuousWithinAt_pi.mp hback _).neg
      · exact continuousWithinAt_pi.mp hback _
    · exact continuousWithinAt_const

theorem continuous_rowLossCotangent (a b q : Token) :
    Continuous fun w : Weights pairs ffnWidth depth => rowLossCotangent w a b q := by
  have h (c : Token) := Real.continuous_exp.comp
    (continuous_logits (pairs := pairs) (ffnWidth := ffnWidth) (depth := depth) a b c)
  refine continuous_pi fun c => ((h c).div (continuous_finsetSum _ fun j _ => h j) ?_).sub continuous_const
  intro w
  exact (sum_exp_pos (logits w a b) c).ne'

/-- Stability of the realized ReLU pullbacks gives continuity of the
actual native row gradient, including all three tied embedding reads. -/
theorem continuousWithinAt_rowGradient_of_stable_relu {w : Weights pairs ffnWidth depth}
    {s : Set (Weights pairs ffnWidth depth)} (a b target : Token)
    (hgate : rowPullbackGatesStableWithin w a b (rowLossCotangent w a b target) s) :
    ContinuousWithinAt (fun v => rowGradient v a b target) s w := by
  have hd := (continuous_rowLossCotangent (pairs := pairs) (ffnWidth := ffnWidth) (depth := depth)
    a b target).continuousWithinAt (s := s) (x := w)
  apply continuousWithinAt_pi.mpr
  rintro (⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩)
  · exact continuousWithinAt_pi.mp (continuousWithinAt_embeddingPullback a b q hd hgate) i
  · exact continuousWithinAt_pi.mp (continuousWithinAt_pi.mp (continuousWithinAt_layerMatrices a b hd hgate j).1 i) k
  · exact continuousWithinAt_pi.mp (continuousWithinAt_pi.mp (continuousWithinAt_layerMatrices a b hd hgate j).2 k) i

theorem continuousAt_rowGradient_of_stable_relu {w : Weights pairs ffnWidth depth} (a b target : Token)
    (hgate : rowPullbackGatesStable w a b (rowLossCotangent w a b target)) :
    ContinuousAt (fun v => rowGradient v a b target) w :=
  (continuousWithinAt_univ _ _).mp (continuousWithinAt_rowGradient_of_stable_relu
    a b target (by simpa only [rowPullbackGatesStableWithin, rowPullbackGatesStable, nhdsWithin_univ] using hgate))

/-- The preactivation-only criterion remains sufficient. -/
theorem continuousAt_rowGradient {w : Weights pairs ffnWidth depth} (a b target : Token)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContinuousAt (fun v => rowGradient v a b target) w :=
  continuousAt_rowGradient_of_stable_relu a b target (fun j i => Or.inl (hgate j i))

example (a b target : Token) : ContinuousAt (fun v : Weights 8 16 4 => rowGradient v a b target) 0 :=
  continuousAt_rowGradient_of_stable_relu a b target
    (rowPullbackGatesStable_of_zero_down_at_ties _ _ _ _ (fun _ _ _ _ => rfl))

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
