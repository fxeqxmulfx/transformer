module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Data.Set.Finite.Lattice
public import Mathlib.Tactic.Choose
public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionLayer
public import Transformer.Rotate90.CapriNanoVersionTwo.NormalizedObjective

/-!
# Uniform smoothness of the full CAPRI Nano v2 addition loss

Source `experiments/capri_nano/global_smoothness.md`, §4, equations
(9)–(14). The final constants cover every raw weight vector and every
ordered list of 4,704 training pairs, including every seeded split.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open scoped NNReal

abbrev AdditionTraining := Fin 4704 → AdditionPair
abbrev AdditionWeights := RawWeights AdditionGroup AdditionChannel

/-- Global smoothness note, (9). The row offset includes the factor
of 32 from changing the mean square to a sum. -/
noncomputable def additionOffset : AdditionGroup → ℝ
  | .inl _ => 32 / 100000
  | .inr _ => 1 / 100000

/-- Global smoothness note, (11). Apply the four residual updates in
storage order, with the same directions available to each. -/
noncomputable def additionHidden (row : AdditionPair) : AdditionDirections → AdditionState :=
  additionLayer 3 (additionLayer 2 (additionLayer 1 (additionLayer 0 (additionInput row))))

/-- Global smoothness note, (12). The readout uses the same table
that created the two inputs. -/
noncomputable def additionScore (row : AdditionPair) (token : AdditionToken)
    (weights : AdditionDirections) : ℝ :=
  ∑ channel, additionEmbedding weights token channel * additionHidden row weights channel

/-- Global smoothness note, (12). The addition in `Fin 97` computes
the required sum modulo 97. -/
noncomputable def additionRowLoss (row : AdditionPair) (weights : AdditionDirections) : ℝ :=
  Real.log (∑ token, Real.exp (additionScore row token weights)) -
    additionScore row (row.1 + row.2) weights

/-- Global smoothness note, (12). Full training mean on the effective
directions including the table rescaling from (9). -/
noncomputable def additionMeanLoss (training : AdditionTraining)
    (weights : AdditionDirections) : ℝ :=
  (∑ index, additionRowLoss (training index) weights) / 4704

/-- Global smoothness note, (13). Raw Euclidean loss on all 7,200
parameters with both types of group normalization. -/
noncomputable def additionLoss (training : AdditionTraining) : AdditionWeights → ℝ :=
  additionMeanLoss training ∘ effectiveWeights additionOffset

/-- Global smoothness note, §4. The two factors in each score
summand depend on the same set of trainable directions. -/
theorem additionScoreSmooth (row : AdditionPair) (token : AdditionToken) :
    ContDiff ℝ 2 (additionScore row token) := by
  have hidden : ContDiff ℝ 2 (additionHidden row) :=
    additionLayerSmooth 3 (additionLayerSmooth 2 (additionLayerSmooth 1
      (additionLayerSmooth 0 (additionInputSmooth row))))
  unfold additionScore
  apply ContDiff.sum
  intro channel _
  exact (additionEmbeddingSmooth token channel).mul (contDiff_pi.mp hidden channel)

/-- Global smoothness note, §4 after (12). Every exponential is positive
and at least one class exists, so the logarithm is smooth. -/
theorem additionRowLossSmooth (row : AdditionPair) :
    ContDiff ℝ 2 (additionRowLoss row) := by
  have mass : ContDiff ℝ 2 (fun weights =>
      ∑ token, Real.exp (additionScore row token weights)) := by
    apply ContDiff.sum
    intro token _
    exact (additionScoreSmooth row token).exp
  have positive : ∀ weights, 0 < ∑ token, Real.exp (additionScore row token weights) :=
    fun _ => Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  exact (mass.log (fun weights => (positive weights).ne')).sub
    (additionScoreSmooth row (row.1 + row.2))

/-- Global smoothness note, §4. The effective objective satisfies the
smoothness hypothesis of the compact translation argument. -/
theorem additionMeanLossSmooth (training : AdditionTraining) :
    ContDiff ℝ 2 (additionMeanLoss training) := by
  unfold additionMeanLoss
  refine ContDiff.div_const (ContDiff.sum ?_) _
  intro index _
  exact additionRowLossSmooth (training index)

/-- Global smoothness note, (13). For a fixed training list, positive
offsets give finite global bounds without restricting the raw weights. -/
theorem additionLossBounds (training : AdditionTraining) :
    ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
      (∀ weight, ‖additionLoss training weight‖ ≤ valueBound) ∧
      (∀ weight, ‖gradient (additionLoss training) weight‖ ≤ gradientBound) ∧
      LipschitzWith smoothnessBound (gradient (additionLoss training)) := by
  have positive : ∀ group, 0 < additionOffset group := by
    intro group
    cases group <;> norm_num [additionOffset]
  exact normalizedObjectiveSmoothness positive (additionMeanLossSmooth training)

/-- Global smoothness note, (14). A single set of constants works for
all splits and raw weights. The gradient bound also holds coordinate by
coordinate, hence for the infinity norm. -/
theorem uniformAdditionSmoothness :
    ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
      ∀ training : AdditionTraining,
        (∀ weight, ‖additionLoss training weight‖ ≤ valueBound) ∧
        (∀ weight, ‖gradient (additionLoss training) weight‖ ≤ gradientBound) ∧
        (∀ weight index, |gradient (additionLoss training) weight index| ≤ gradientBound) ∧
        LipschitzWith smoothnessBound (gradient (additionLoss training)) := by
  choose values gradients constants estimates using additionLossBounds
  obtain ⟨valueBound, valueUpper⟩ := (Set.finite_range values).bddAbove
  obtain ⟨gradientBound, gradientUpper⟩ := (Set.finite_range gradients).bddAbove
  obtain ⟨smoothnessBound, smoothnessUpper⟩ := (Set.finite_range constants).bddAbove
  refine ⟨valueBound, gradientBound, smoothnessBound, ?_⟩
  intro training
  obtain ⟨valueEstimate, gradientEstimate, smoothness⟩ := estimates training
  have uniform : ∀ weight, ‖gradient (additionLoss training) weight‖ ≤ gradientBound := by
    intro weight
    exact le_trans (gradientEstimate weight)
      (NNReal.coe_le_coe.mpr (gradientUpper (Set.mem_range_self training)))
  refine ⟨fun weight => le_trans (valueEstimate weight)
    (valueUpper (Set.mem_range_self training)), uniform, ?_,
    smoothness.weaken (smoothnessUpper (Set.mem_range_self training))⟩
  intro weight index
  rw [← Real.norm_eq_abs]
  exact le_trans (PiLp.norm_apply_le _ index) (uniform weight)

end Transformer.Rotate90.CapriNanoVersionTwo
