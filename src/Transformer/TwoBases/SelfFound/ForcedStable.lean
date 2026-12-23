module

public import Mathlib.Analysis.Complex.Basic
public import Transformer.TwoBases.SelfFound.ForcedBases

/-!
# A bounded network close to the labels is close to a network that reproduces them

Source: the claim T8c of the question whether product units find their bases by themselves. A
trained network does not reproduce the labels exactly. Its scores come within some precision of
them, and its weights stay below some bound.

* `near_exact`: on a compact set of weights, a continuous error that is small enough puts the
  weights within any tolerance of weights with error zero.
* `two_layers_near_exact`: hence two bounded layers with scores close to the labels of `a / b + c`
  are close to two layers that reproduce the labels. This holds at every width; at 97 units a layer
  `two_bases_forced` describes the network nearby.

The precision is not computed here: it is the least error on a compact set, and the theorem says
only that it is positive. It depends on the bound, on the tolerance and on the numbers of units and
channels. At 97 units a layer `ForcedPrecisionBases` computes a precision for the two bases.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- **A small error on a compact set means an exact point nearby.** -/
theorem near_exact {weights : Type*} [PseudoMetricSpace weights] {error : weights → ℝ}
    (continuous : Continuous error) (nonneg : ∀ point, 0 ≤ error point) {region : Set weights}
    (compact : IsCompact region) {tolerance : ℝ} (positive : 0 < tolerance) :
    ∃ precision > 0, ∀ point ∈ region, error point < precision →
      ∃ exact, error exact = 0 ∧ dist point exact < tolerance := by
  set near := Metric.thickening tolerance {point | error point = 0} with hnear
  have far_compact : IsCompact (region \ near) := compact.diff Metric.isOpen_thickening
  rcases (region \ near).eq_empty_or_nonempty with hempty | hnonempty
  · refine ⟨1, one_pos, fun point hpoint _ => ?_⟩
    have h : point ∈ near := by
      by_contra hfar
      exact Set.notMem_empty point (hempty ▸ ⟨hpoint, hfar⟩)
    exact Metric.mem_thickening_iff.mp h
  · obtain ⟨least, hleast, hmin⟩ := far_compact.exists_isMinOn hnonempty continuous.continuousOn
    refine ⟨error least, (nonneg least).lt_of_ne fun h => hleast.2 ?_,
      fun point hpoint hsmall => ?_⟩
    · exact Metric.self_subset_thickening positive _ h.symm
    · have h : point ∈ near := by
        by_contra hfar
        exact absurd (isMinOn_iff.mp hmin point ⟨hpoint, hfar⟩) (not_le.mpr hsmall)
      exact Metric.mem_thickening_iff.mp h

example := near_exact (error := fun point : ℝ => |point|) continuous_abs abs_nonneg
  (isCompact_Icc (a := (-1 : ℝ)) (b := 1)) one_half_pos

section TwoLayers

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]

/-- The weights of the two layers: the functions of `a` and `b`, the writes and the reads of the
channels, and the functions of `c` and of the answer. -/
abbrev TwoLayerWeights (k l channel : Type*) : Type _ :=
  (k → ZMod 97 → ℂ) × (k → (ZMod 97)ˣ → ℂ) × (k → channel → ℂ) × (l → channel → ℂ) ×
    (l → ZMod 97 → ℂ) × (l → ZMod 97 → ℂ)

/-- The scores of a network from its weights. -/
def weightScores (weights : TwoLayerWeights k l channel) (question : Question)
    (candidate : ZMod 97) : ℂ :=
  twoLayerScores weights.1 weights.2.1 weights.2.2.1 weights.2.2.2.1 weights.2.2.2.2.1
    weights.2.2.2.2.2 question candidate

/-- **A bounded network whose scores are close to the labels of `a / b + c` is close to a network
that reproduces them.** The norm is the largest weight. The numbers of units and channels are
arbitrary. The precision comes from compactness and is not computed. -/
theorem two_layers_near_exact (k l channel : Type*) [Fintype k] [Fintype l] [Fintype channel]
    (bound : ℝ) {tolerance : ℝ} (positive : 0 < tolerance) :
    ∃ precision > 0, ∀ weights : TwoLayerWeights k l channel, ‖weights‖ ≤ bound →
      (∀ question candidate, ‖weightScores weights question candidate -
        (if candidate = answer question then 1 else 0)‖ < precision) →
      ∃ exact : TwoLayerWeights k l channel, ‖weights - exact‖ < tolerance ∧
        ∀ question candidate, weightScores exact question candidate =
          if candidate = answer question then 1 else 0 := by
  let error : TwoLayerWeights k l channel → ℝ := fun weights =>
    ‖fun cell : Question × ZMod 97 => weightScores weights cell.1 cell.2 -
      if cell.2 = answer cell.1 then 1 else 0‖
  have hcontinuous : Continuous error := by
    simp only [error, weightScores, twoLayerScores]
    fun_prop
  obtain ⟨precision, hprecision, hnear⟩ := near_exact hcontinuous (fun _ => norm_nonneg _)
    (isCompact_closedBall (0 : TwoLayerWeights k l channel) bound) positive
  refine ⟨precision, hprecision, fun weights hbound hfit => ?_⟩
  obtain ⟨exact, hexact, hdist⟩ := hnear weights (mem_closedBall_zero_iff.mpr hbound)
    ((pi_norm_lt_iff hprecision).mpr fun cell => hfit _ _)
  exact ⟨exact, by rwa [← dist_eq_norm], fun question candidate =>
    sub_eq_zero.mp (congrFun (norm_eq_zero.mp hexact) (question, candidate))⟩

example := two_layers_near_exact (Fin 97) (Fin 97) (Fin 97) 10 one_half_pos

end TwoLayers

end Transformer.TwoBases.SelfFound
