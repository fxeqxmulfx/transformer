module

public import Transformer.Rotate90.CapriMicro.BlockAdjointSmooth
public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Smoothness of the native row gradient

Source: `review/flat_spectrum.md`, *The native minibatch Jacobian*.
The actual forward prefixes and reverse suffixes preserve local
smoothness at every nonzero preactivation. The packed gradient also
includes the readout and both operand cotangents of the tied table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain softmaxValue)
open CapriMini.Paired (inputAdjoint lossCotangent)
open CapriMini.Projected (embedding upMatrix downMatrix)

variable {pairs ffnWidth depth : ℕ+} {n : WithTop ℕ∞}
variable {w : Weights pairs ffnWidth depth}

private theorem contDiffAt_embedding (q : Token) :
    ContDiffAt ℝ n (fun v => embedding v q) w := by
  apply contDiffAt_pi.mpr
  intro i
  unfold embedding
  fun_prop

private theorem contDiffAt_rows : ContDiffAt ℝ n rows w :=
  contDiffAt_pi.mpr fun q => contDiffAt_nativeRmsNorm (contDiffAt_embedding q)

private theorem contDiffAt_upLayer (j : Fin (depth : ℕ)) :
    ContDiffAt ℝ n (fun v => (layer v j).up) w := by
  apply contDiffAt_pi.mpr
  intro i
  apply contDiffAt_pi.mpr
  intro k
  change ContDiffAt ℝ n (fun v => v (.inr (j, .inl (i, k)))) w
  fun_prop

private theorem contDiffAt_downLayer (j : Fin (depth : ℕ)) :
    ContDiffAt ℝ n (fun v => (layer v j).down) w := by
  apply contDiffAt_pi.mpr
  intro k
  apply contDiffAt_pi.mpr
  intro i
  change ContDiffAt ℝ n (fun v => v (.inr (j, .inr (k, i)))) w
  fun_prop

private theorem contDiffAt_tiedInput (a b : Token) :
    ContDiffAt ℝ n (fun v => tiedInput (rows v) a b) w := by
  have hr := contDiffAt_pi.mp (contDiffAt_rows (n := n) (w := w))
  apply contDiffAt_pi.mpr
  intro i
  unfold tiedInput rotate90
  apply (contDiffAt_pi.mp (hr a) i).add
  split_ifs
  · exact (contDiffAt_pi.mp (hr b) (i.1, 1)).neg
  · exact contDiffAt_pi.mp (hr b) (i.1, 0)

/-- Forward prefixes are smooth at a weight with nonzero realized gates. -/
theorem contDiffAt_prefixInput (a b : Token)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) (k : ℕ) (hk : k ≤ (depth : ℕ)) :
    ContDiffAt ℝ n (fun v => prefixInput v a b k) w := by
  induction k with
  | zero =>
    simpa only [prefixInput, List.take_zero, stackState, List.foldl_nil] using
      contDiffAt_tiedInput (w := w) (n := n) a b
  | succ k ih =>
    let j : Fin (depth : ℕ) := ⟨k, hk⟩
    have h (v : Weights pairs ffnWidth depth) : prefixInput v a b (k + 1) =
        projectedBlock epsilon (residualGain depth) firstTwelveSites (layer v j) (prefixInput v a b k) :=
      prefixInput_succ v a b j
    simp only [h]
    exact contDiffAt_projectedBlock (residualGain depth)
      (contDiffAt_upLayer j) (contDiffAt_downLayer j) (ih (Nat.le_of_succ_le hk)) (hgate j)

theorem contDiffAt_hidden (a b : Token) (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContDiffAt ℝ n (fun v => hidden v a b) w := by
  have he (v : Weights pairs ffnWidth depth) : prefixInput v a b (depth : ℕ) = hidden v a b := by
    rw [prefixInput, List.take_of_length_le (layers_length v).le, stackState, hidden_eq_fold]
    simp only [projectedBlock_firstTwelve_eq]
  simpa only [he] using contDiffAt_prefixInput (n := n) a b hgate (depth : ℕ) le_rfl

private theorem contDiffAt_rowLossCotangent (a b target : Token)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContDiffAt ℝ n (fun v => rowLossCotangent v a b target) w := by
  have hh := contDiffAt_pi.mp (contDiffAt_hidden (n := n) a b hgate)
  have hr := contDiffAt_pi.mp (contDiffAt_rows (n := n) (w := w))
  have he (q : Token) : ContDiffAt ℝ n (fun v => Real.exp (logits v a b q)) w := by
    apply ContDiffAt.exp
    exact ContDiffAt.sum fun i _ => (hh i).mul (contDiffAt_pi.mp (hr q) i)
  apply contDiffAt_pi.mpr
  intro q
  exact ((he q).fun_div (ContDiffAt.sum fun j _ => he j) (sum_exp_pos (logits w a b) q).ne').sub
    contDiffAt_const

private theorem contDiffAt_suffixPullback (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContDiffAt ℝ n d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) (k : ℕ) (hk : k ≤ (depth : ℕ)) :
    ContDiffAt ℝ n (fun v => suffixPullback v a b (d v) k) w := by
  refine Nat.decreasingInduction (motive := fun t _ =>
    ContDiffAt ℝ n (fun v => suffixPullback v a b (d v) t) w) (fun k0 hk0 ih => ?_) ?_ hk
  · let j : Fin (depth : ℕ) := ⟨k0, hk0⟩
    have h (v : Weights pairs ffnWidth depth) : suffixPullback v a b (d v) k0 =
        (blockPullback (residualGain depth) (layer v j) (prefixInput v a b k0)
          (suffixPullback v a b (d v) (k0 + 1))).input :=
      suffixPullback_eq_block_input v a b (d v) j
    simp only [h]
    exact (contDiffAt_blockPullback _ (contDiffAt_upLayer j) (contDiffAt_downLayer j)
      (contDiffAt_prefixInput a b hgate k0 hk0.le) ih (hgate j)).1
  · have he (v : Weights pairs ffnWidth depth) : (layers v).drop (depth : ℕ) = [] :=
      List.drop_eq_nil_iff.mpr (layers_length v).le
    simp only [suffixPullback, he, stackInputPullback]
    have hr := contDiffAt_pi.mp (contDiffAt_rows (n := n) (w := w))
    exact contDiffAt_denseAdjoint
      (contDiffAt_pi.mpr fun i => contDiffAt_pi.mpr fun q => contDiffAt_pi.mp (hr q) i) hd

private theorem contDiffAt_layerPullback (a b : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContDiffAt ℝ n d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) (j : Fin (depth : ℕ)) :
    ContDiffAt ℝ n (fun v => (layerPullback v a b (d v) j).up) w ∧
      ContDiffAt ℝ n (fun v => (layerPullback v a b (d v) j).down) w := by
  have h := contDiffAt_blockPullback (residualGain depth) (contDiffAt_upLayer j) (contDiffAt_downLayer j)
    (contDiffAt_prefixInput a b hgate j.val j.isLt.le)
    (contDiffAt_suffixPullback a b hd hgate (j.val + 1) j.isLt) (hgate j)
  simpa only [suffixPullback_succ_eq_layerOutputCotangent, layerPullback, prefixInput, layerInput] using h.2

private theorem contDiffAt_embeddingPullback (a b q : Token)
    {d : Weights pairs ffnWidth depth → Token → ℝ} (hd : ContDiffAt ℝ n d w)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContDiffAt ℝ n (fun v => embeddingPullback v a b (d v) q) w := by
  have hback : ContDiffAt ℝ n (fun v => inputCotangent v a b (d v)) w := by
    simpa only [suffixPullback, List.drop_zero, prefixInput, stackState, List.take_zero, List.foldl_nil,
      inputCotangent] using contDiffAt_suffixPullback a b hd hgate 0 (Nat.zero_le _)
  unfold embeddingPullback
  apply contDiffAt_rmsTangent (contDiffAt_embedding q)
  apply contDiffAt_pi.mpr
  intro i
  apply ((contDiffAt_pi.mp hd q).mul (contDiffAt_pi.mp (contDiffAt_hidden a b hgate) i)).add
  unfold inputAdjoint
  apply ContDiffAt.add
  · split_ifs
    · exact contDiffAt_pi.mp hback i
    · exact contDiffAt_const
  · split_ifs
    · apply ContDiffAt.neg
      unfold rotate90
      split_ifs
      · exact (contDiffAt_pi.mp hback _).neg
      · exact contDiffAt_pi.mp hback _
    · exact contDiffAt_const

/-- The implemented packed gradient of a row is smooth away from its
realized gate ties, including both operand gradients and the readout. -/
theorem contDiffAt_rowGradient (a b target : Token)
    (hgate : ∀ j i, reluPreactivation w a b j i ≠ 0) :
    ContDiffAt ℝ n (fun v => rowGradient v a b target) w := by
  have hd := contDiffAt_rowLossCotangent (n := n) a b target hgate
  apply contDiffAt_pi.mpr
  rintro (⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩)
  · exact contDiffAt_pi.mp (contDiffAt_embeddingPullback a b q hd hgate) i
  · exact contDiffAt_pi.mp (contDiffAt_pi.mp (contDiffAt_layerPullback a b hd hgate j).1 i) k
  · exact contDiffAt_pi.mp (contDiffAt_pi.mp (contDiffAt_layerPullback a b hd hgate j).2 k) i

example : ContDiffAt ℝ 2 (fun v : Weights 1 1 1 => rowGradient v 0 1 0) (fun _ => 1) := by
  apply contDiffAt_rowGradient
  intro j i
  have hj : j = 0 := Fin.eq_zero j
  subst j
  let r := 1 / Real.sqrt (epsilon + meanSquare (fun _ : Channel 1 => (1 : ℝ)))
  have hr : 0 < r := div_pos zero_lt_one (Real.sqrt_pos.mpr (rmsNorm_radicand_pos (by norm_num [epsilon]) _))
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
