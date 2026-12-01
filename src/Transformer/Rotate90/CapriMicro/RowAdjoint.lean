module

public import Transformer.Rotate90.CapriMicro.StackAdjoint
public import Transformer.Rotate90.CapriMini.AdjointGradient
public import Transformer.Rotate90.CapriMini.SoftmaxSecantBounds

/-!
# Backward bounds for capri-norm's tied embeddings and loss

Source: mask 675 in step 12 of “Normalization order and residual scaling
matter”, the projected training kernels and `update_words` in
`experiments/rotate90_analytic/src/stacks/program.rs`.
A row receives gradients through its class score and through both operand
positions that use it. The reverse pass bounds each contribution before the
shared embedding RMSNorm.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural
open CapriMini (residualGain softmaxValue)
open CapriMini.Paired (inputAdjoint lossCotangent rmsTangent)

variable {pairs ffnWidth depth : ℕ+}

/-- The raw embedding-row gradient after combining the three reads of the
normalized table. Both operand terms contribute when the operands coincide. -/
noncomputable def embeddingPullback (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (q : Token) : Channel pairs → ℝ :=
  rmsTangent (CapriMini.Projected.embedding w q)
    (fun i => d q * hidden w a b i + inputAdjoint a b q (inputCotangent w a b d) i)

/-- Reverse the real forward pass into the native packed weight coordinates. -/
noncomputable def rowPullback (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) : Weights pairs ffnWidth depth
  | .inl (q, i) => embeddingPullback w a b d q i
  | .inr (j, .inl (i, k)) => (layerPullback w a b d j).up i k
  | .inr (j, .inr (k, i)) => (layerPullback w a b d j).down k i

/-- Number of operand positions in this row that read vocabulary entry `q`. -/
def operandMultiplicity (a b q : Token) : ℝ :=
  (if q = a then 1 else 0) + (if q = b then 1 else 0)

private theorem operandMultiplicity_nonneg (a b q : Token) :
    0 ≤ operandMultiplicity a b q := by
  unfold operandMultiplicity
  split <;> split <;> norm_num

private theorem inputAdjoint_bound (a b q : Token) (u : Channel pairs → ℝ) :
    l2 (inputAdjoint a b q u) ≤ operandMultiplicity a b q * l2 u := by
  have ha : l2 (fun i => if q = a then u i else 0) =
      (if q = a then 1 else 0) * l2 u := by
    by_cases h : q = a <;> simp [h, l2_eq]
  have hb : l2 (fun i => if q = b then -rotate90 u i else 0) =
      (if q = b then 1 else 0) * l2 u := by
    by_cases h : q = b
    · simp only [h, ite_true, one_mul]
      calc
        l2 (fun i => -rotate90 u i) = l2 (rotate90 u) := by simp [l2_eq]
        _ = l2 u := l2_rotate90 u
    · simp [h, l2_eq]
  unfold inputAdjoint operandMultiplicity
  exact (l2_add_le _ _).trans (by rw [ha, hb, add_mul])

/-- A direct readout term and one term per operand occurrence bound each
raw embedding-row cotangent, divided by that row's realized RMS divisor. -/
theorem embeddingPullback_bound (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (q : Token) :
    let amp := stackAmplification (residualGain depth) (layers w) (tiedInput (rows w) a b)
    l2 (embeddingPullback w a b d q) ≤
      (|d q| * l2 (hidden w a b) + operandMultiplicity a b q *
        (amp * (frobenius (rows w) * l2 d))) / rmsDivisor (CapriMini.Projected.embedding w q) := by
  unfold embeddingPullback
  refine (rmsTangent_l2_le _ _).trans (div_le_div_of_nonneg_right ?_ (rmsDivisor_pos _).le)
  refine (l2_add_le _ _).trans ?_
  rw [l2_scale]
  exact add_le_add le_rfl ((inputAdjoint_bound a b q _).trans
    (mul_le_mul_of_nonneg_left (inputCotangent_bound w a b d) (operandMultiplicity_nonneg a b q)))

/-- The single-row cotangent used by the projected cross-entropy kernel. -/
noncomputable def rowLossCotangent (w : Weights pairs ffnWidth depth) (a b target : Token) :
    Token → ℝ :=
  lossCotangent (softmaxValue (logits w a b)) target

/-- The real-arithmetic gradient for one equation with the kernel's ReLU
convention. `target` is the equation's label in the tied vocabulary. -/
noncomputable def rowGradient (w : Weights pairs ffnWidth depth) (a b target : Token) :
    Weights pairs ffnWidth depth :=
  rowPullback w a b (rowLossCotangent w a b target)

/-- The softmax residual has Euclidean norm at most square root of two.
This bounds the initial cotangent for every single-row cross-entropy pass. -/
theorem lossCotangent_l2_le (z : Token → ℝ) (target : Token) :
    l2 (lossCotangent (softmaxValue z) target) ≤ Real.sqrt 2 := by
  let p := softmaxValue z
  have hden := sum_exp_pos z target
  have hp (q : Token) : 0 ≤ p q := div_nonneg (Real.exp_pos _).le hden.le
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← Finset.sum_div, div_self hden.ne']
  have hle (q : Token) : p q ≤ 1 := by
    rw [← hsum]
    exact Finset.single_le_sum (fun i (_ : i ∈ Finset.univ) => hp i) (Finset.mem_univ q)
  have hs : ∑ q, p q ^ 2 ≤ 1 := by
    rw [← hsum]
    exact Finset.sum_le_sum fun i _ => by
      simpa only [pow_two, one_mul] using mul_le_mul_of_nonneg_right (hle i) (hp i)
  have hterm (q : Token) : (lossCotangent p target q) ^ 2 =
      p q ^ 2 + (if q = target then 1 - 2 * p q else 0) := by
    unfold lossCotangent
    split <;> ring
  rw [l2_eq]
  apply Real.sqrt_le_sqrt
  change (∑ q, lossCotangent p target q ^ 2) ≤ 2
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  linarith [hp target]

/-- End-to-end bound on the input signal from one labeled equation in
the capri-norm backward pass. -/
theorem rowLoss_inputCotangent_bound (w : Weights pairs ffnWidth depth) (a b target : Token) :
    let amp := stackAmplification (residualGain depth) (layers w) (tiedInput (rows w) a b)
    l2 (inputCotangent w a b (rowLossCotangent w a b target)) ≤
      amp * (frobenius (rows w) * Real.sqrt 2) := by
  exact (inputCotangent_bound w a b _).trans
    (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (lossCotangent_l2_le (logits w a b) target) (frobenius_nonneg _))
      (stackAmplification_nonneg _ _ _))

example (w : Weights 16 32 128) :
    l2 (inputCotangent w 1 1 (rowLossCotangent w 1 1 1)) ≤
      stackAmplification (residualGain 128) (layers w) (tiedInput (rows w) 1 1) *
        (frobenius (rows w) * Real.sqrt 2) :=
  rowLoss_inputCotangent_bound w 1 1 1

example : operandMultiplicity 1 1 1 = 2 := by norm_num [operandMultiplicity]

end Transformer.Rotate90.CapriMicro.CapriNorm
