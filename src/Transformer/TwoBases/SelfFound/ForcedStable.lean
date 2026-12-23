module

public import Mathlib.Analysis.Complex.Basic
public import Transformer.TwoBases.SelfFound.ForcedBases

/-!
# Almost exact labels force almost the two bases

Source: the claim T8c of the question whether product units find their bases by themselves. A
trained network does not reproduce the labels exactly. Its scores come within some precision of
them, and its weights stay below some bound.

* `near_exact`: on a compact set of weights, a continuous error that is small enough puts the
  weights within any tolerance of weights with error zero.
* `units_near_characters`: one layer of `|G|` units with bounded weights and scores close to the
  labels of a sum has every unit within the tolerance of a multiple of a character.
* `two_layers_near_exact` and `two_bases_near`: the same for the two layers of `a / b + c`. The
  weights are close to the weights of a network that reproduces the labels exactly, and
  `two_bases_forced` describes that one.

The precision is not computed here: it is the least error on a compact set, and the theorems say
only that it is positive. It depends on the bound, on the tolerance and on the numbers of units and
channels. The multiples are those of the exact network nearby.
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

section OneLayer

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]

/-- **T8a for scores close to the labels.** For every bound on the weights and every tolerance there
is a precision such that a layer of `|G|` units with weights under the bound and scores within the
precision of the labels has each unit within the tolerance of a multiple of a character. The
precision comes from compactness and is not computed. -/
theorem units_near_characters (width : Fintype.card k = Fintype.card G) (bound : ℝ)
    {tolerance : ℝ} (positive : 0 < tolerance) :
    ∃ precision > 0, ∀ left right out : k → G → ℂ,
      (∀ j x, ‖left j x‖ ≤ bound ∧ ‖right j x‖ ≤ bound ∧ ‖out j x‖ ≤ bound) →
      (∀ first second answer, ‖unitScores left right out first second answer -
        (if answer = first + second then 1 else 0)‖ < precision) →
      ∃ frequency : k ≃ AddChar G ℂ, ∀ j,
        (∃ scale ≠ 0, ∀ x, ‖left j x - scale * frequency j x‖ < tolerance) ∧
        (∃ scale ≠ 0, ∀ x, ‖right j x - scale * frequency j x‖ < tolerance) ∧
        ∃ scale ≠ 0, ∀ x, ‖out j x - scale * conj (frequency j x)‖ < tolerance := by
  let error : (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ) → ℝ := fun point =>
    ‖fun question : G × G × G => unitScores point.1 point.2.1 point.2.2 question.1 question.2.1
      question.2.2 - if question.2.2 = question.1 + question.2.1 then 1 else 0‖
  have hcontinuous : Continuous error := by
    simp only [error, unitScores]
    fun_prop
  obtain ⟨precision, hprecision, hnear⟩ := near_exact hcontinuous (fun _ => norm_nonneg _)
    (isCompact_closedBall (0 : (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ)) |bound|) positive
  refine ⟨precision, hprecision, fun left right out hbound hfit => ?_⟩
  have hball : (left, right, out) ∈ Metric.closedBall
      (0 : (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ)) |bound| := by
    simp only [mem_closedBall_zero_iff, Prod.norm_def, sup_le_iff,
      pi_norm_le_iff_of_nonneg (abs_nonneg bound)]
    exact ⟨fun j x => (hbound j x).1.trans (le_abs_self bound),
      fun j x => (hbound j x).2.1.trans (le_abs_self bound),
      fun j x => (hbound j x).2.2.trans (le_abs_self bound)⟩
  obtain ⟨⟨exactLeft, exactRight, exactOut⟩, hexact, hdist⟩ := hnear _ hball
    ((pi_norm_lt_iff hprecision).mpr fun question => hfit _ _ _)
  have hfits : FitsLabels exactLeft exactRight exactOut := fun x y q =>
    sub_eq_zero.mp (congrFun (norm_eq_zero.mp hexact) (x, y, q))
  simp only [Prod.dist_eq, sup_lt_iff, dist_pi_lt_iff positive] at hdist
  simp only [dist_eq_norm] at hdist
  obtain ⟨frequency, hunits⟩ := units_are_characters width hfits
  refine ⟨frequency, fun j => ?_⟩
  obtain ⟨⟨leftScale, hleft, hleft'⟩, ⟨rightScale, hright, hright'⟩, ⟨outScale, hout, hout'⟩⟩ :=
    hunits j
  exact ⟨⟨leftScale, hleft, fun x => hleft' x ▸ hdist.1 j x⟩,
    ⟨rightScale, hright, fun x => hright' x ▸ hdist.2.1 j x⟩,
    ⟨outScale, hout, fun x => hout' x ▸ hdist.2.2 j x⟩⟩

example := units_near_characters (G := ZMod 97) (k := Fin 97) (by simp) 10 one_half_pos

end OneLayer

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

/-- **T8c for scores close to the labels.** For every bound on the weights and every tolerance there
is a precision such that two layers of 97 units with weights under the bound and scores within the
precision of the labels of `a / b + c` have, within the tolerance, a Dirichlet character in every
unit of the first layer and an additive wave in every unit of the second. The precision comes from
compactness and is not computed. -/
theorem two_bases_near (firstWidth : Fintype.card k = 97) (secondWidth : Fintype.card l = 97)
    (bound : ℝ) {tolerance : ℝ} (positive : 0 < tolerance) :
    ∃ precision > 0, ∀ weights : TwoLayerWeights k l channel, ‖weights‖ ≤ bound →
      (∀ question candidate, ‖weightScores weights question candidate -
        (if candidate = answer question then 1 else 0)‖ < precision) →
      (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
        (∃ scale ≠ 0, ∀ b, ‖weights.2.1 j b - scale * conj (character j b)‖ < tolerance) ∧
        ∃ scale, ∀ a ≠ 0, ‖weights.1 j a - scale * character j a‖ < tolerance) ∧
      ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
        (∃ scale ≠ 0, ∀ c, ‖weights.2.2.2.2.1 unit c - scale * wave unit c‖ < tolerance) ∧
        ∃ scale ≠ 0, ∀ q, ‖weights.2.2.2.2.2 unit q - scale * conj (wave unit q)‖ < tolerance := by
  obtain ⟨precision, hprecision, hnear⟩ := two_layers_near_exact k l channel bound positive
  refine ⟨precision, hprecision, fun weights hbound hfit => ?_⟩
  obtain ⟨exact, hdist, hexact⟩ := hnear weights hbound hfit
  simp only [Prod.norm_def, sup_lt_iff, pi_norm_lt_iff positive, Prod.fst_sub, Prod.snd_sub,
    Pi.sub_apply] at hdist
  obtain ⟨hnumerator, hdenominator, -, -, hsummand, hout⟩ := hdist
  obtain ⟨⟨character, surjective, first⟩, wave, second⟩ :=
    two_bases_forced firstWidth secondWidth hexact
  refine ⟨⟨character, surjective, fun j => ?_⟩, wave, fun unit => ?_⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, ⟨other, hother⟩⟩ := first j
    exact ⟨⟨scale, hscale, fun b => hvalue b ▸ hdenominator j b⟩,
      ⟨other, fun a ha => hother a ha ▸ hnumerator j a⟩⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, ⟨other, hother, hother'⟩⟩ := second unit
    exact ⟨⟨scale, hscale, fun c => hvalue c ▸ hsummand unit c⟩,
      ⟨other, hother, fun q => hother' q ▸ hout unit q⟩⟩

example := two_bases_near (k := Fin 97) (l := Fin 97) (channel := Fin 97) (Fintype.card_fin 97)
  (Fintype.card_fin 97) 10 one_half_pos

end TwoLayers

end Transformer.TwoBases.SelfFound
