module

public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Tactic.NormNum

/-!
# Smoothness of the width-32 CAPRI Nano v2 residual update

Source `experiments/capri_nano/global_smoothness.md`, §4, (9)–(11),
and `experiments/capri_nano/src/model/scalar.rs` with positive column
offset and tied readout. The variable here consists of all effective
directions before rescaling the table rows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

abbrev AdditionToken := Fin 97
abbrev AdditionChannel := Fin 32
abbrev AdditionPair := AdditionToken × AdditionToken
abbrev AdditionGroup := AdditionToken ⊕ (Fin 4 × AdditionChannel)
abbrev AdditionState := AdditionChannel → ℝ
abbrev AdditionDirections := AdditionGroup → AdditionState

/-- Global smoothness note, (9). Both input lookup and output readout
use the same effective table row, with the mean-square rescaling. -/
noncomputable def additionEmbedding (weights : AdditionDirections)
    (token : AdditionToken) (channel : AdditionChannel) : ℝ :=
  Real.sqrt 32 * weights (.inl token) channel

/-- Global smoothness note, (9). The second operand is rotated by
a quarter turn inside each consecutive pair of channels. -/
noncomputable def additionInput (row : AdditionPair)
    (weights : AdditionDirections) (channel : AdditionChannel) : ℝ :=
  let right := additionEmbedding weights row.2
  let rotated := if channel.val % 2 = 0 then -right (channel + 1) else right (channel - 1)
  (additionEmbedding weights row.1 channel + rotated) / Real.sqrt 2

/-- Global smoothness note, (10). The bounded activation before
normalizing the residual branch. -/
noncomputable def additionActivation (value : ℝ) : ℝ :=
  6 * Real.tanh (value / 6) / (1 + Real.exp (-value))

/-- Global smoothness note, (10). A projection column is indexed by
its input channel. The output index runs along that column. -/
noncomputable def additionBranch (layer : Fin 4) (before : AdditionDirections → AdditionState)
    (weights : AdditionDirections) (output : AdditionChannel) : ℝ :=
  additionActivation (∑ input, before weights input * weights (.inr (layer, input)) output)

/-- Global smoothness note, (11). The squared divisor is bounded below
by the positive offset, even when every activation vanishes. -/
noncomputable def additionBranchSquare (branch : AdditionState) : ℝ :=
  1 / 100000 + (∑ channel, branch channel ^ 2) / 32

/-- Global smoothness note, (11). Keep the identity path and use
one half for the depth-four write factor. -/
noncomputable def additionLayer (layer : Fin 4) (before : AdditionDirections → AdditionState)
    (weights : AdditionDirections) (channel : AdditionChannel) : ℝ :=
  let branch := additionBranch layer before weights
  before weights channel + (branch channel / Real.sqrt (additionBranchSquare branch)) / 2

/-- Global smoothness note, §4. Taking one effective coordinate is smooth. -/
theorem additionCoordinateSmooth (group : AdditionGroup) (channel : AdditionChannel) :
    ContDiff ℝ 2 (fun weights : AdditionDirections => weights group channel) := by
  have identitySmooth : ContDiff ℝ 2 (fun weights : AdditionDirections => weights) := contDiff_id
  exact contDiff_pi.mp (contDiff_pi.mp identitySmooth group) channel

/-- Global smoothness note, (9). The embedding row is a fixed
multiple of a coordinate projection. -/
theorem additionEmbeddingSmooth (token : AdditionToken) (channel : AdditionChannel) :
    ContDiff ℝ 2 (fun weights => additionEmbedding weights token channel) :=
  contDiff_const.mul (additionCoordinateSmooth (.inl token) channel)

/-- Global smoothness note, (9). The parity test depends only on the
index, including the last pair of channels. -/
theorem additionInputSmooth (row : AdditionPair) : ContDiff ℝ 2 (additionInput row) := by
  apply contDiff_pi.mpr
  intro channel
  simp only [additionInput]
  split
  · exact ((additionEmbeddingSmooth row.1 channel).add
      (additionEmbeddingSmooth row.2 (channel + 1)).neg).div_const _
  · exact ((additionEmbeddingSmooth row.1 channel).add
      (additionEmbeddingSmooth row.2 (channel - 1))).div_const _

/-- Global smoothness note, (10). Both the hyperbolic cosine and
the denominator of the logistic factor are strictly positive. -/
theorem additionActivationSmooth : ContDiff ℝ 2 additionActivation := by
  have identitySmooth : ContDiff ℝ 2 (fun value : ℝ => value) := contDiff_id
  have scaled := identitySmooth.div_const 6
  have hyperbolic : ContDiff ℝ 2 (fun value : ℝ => Real.tanh (value / 6)) := by
    simp only [Real.tanh_eq_sinh_div_cosh]
    exact scaled.sinh.fun_div scaled.cosh (fun _ => (Real.cosh_pos _).ne')
  exact (contDiff_const.mul hyperbolic).fun_div
    (contDiff_const.add identitySmooth.neg.exp)
    (fun _ => (add_pos zero_lt_one (Real.exp_pos _)).ne')

/-- Global smoothness note, (11). Every residual update preserves
twice continuous differentiability in the entire tied parameter table. -/
theorem additionLayerSmooth (layer : Fin 4) {before : AdditionDirections → AdditionState}
    (previous : ContDiff ℝ 2 before) : ContDiff ℝ 2 (additionLayer layer before) := by
  have branchSmooth : ∀ output, ContDiff ℝ 2
      (fun weights => additionBranch layer before weights output) := by
    intro output
    apply additionActivationSmooth.comp
      (f := fun weights => ∑ input, before weights input * weights (.inr (layer, input)) output)
    apply ContDiff.sum
    intro input _
    exact (contDiff_pi.mp previous input).mul (additionCoordinateSmooth (.inr (layer, input)) output)
  let square := fun weights => additionBranchSquare (additionBranch layer before weights)
  have squareSmooth : ContDiff ℝ 2 square := by
    unfold square additionBranchSquare
    refine contDiff_const.add (ContDiff.div_const (ContDiff.sum ?_) _)
    intro channel _
    exact (branchSmooth channel).pow 2
  have positive : ∀ weights, 0 < square weights := by
    intro weights
    unfold square additionBranchSquare
    exact add_pos_of_pos_of_nonneg (by norm_num)
      (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by norm_num))
  have divisor := squareSmooth.sqrt (fun weights => (positive weights).ne')
  apply contDiff_pi.mpr
  intro channel
  exact (contDiff_pi.mp previous channel).add (((branchSmooth channel).fun_div divisor
    (fun weights => (Real.sqrt_pos.mpr (positive weights)).ne')).div_const 2)

example (row : AdditionPair) :
    ContDiff ℝ 2 (additionLayer 0 (additionInput row)) :=
  additionLayerSmooth 0 (additionInputSmooth row)

end Transformer.Rotate90.CapriNanoVersionTwo
