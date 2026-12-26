module

public import Transformer.TwoBases.TwoRoads.KeptLabels
public import Transformer.TwoBases.TwoRoads.LeastRoads

/-!
# With complex weights the whole task costs both roads the same weight decay

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs in weight decay.
`Price` has the sum of the products of the sizes, which is the same for both roads. The weight decay
of a unit goes with the power `2 / 3` of its product, and so it could still differ. It does not.

* `answers_decay_ge`: two roads with complex weights that write the plain labels, in any numbers of
  units and any mix, have weights of the square `291 · 9312 ^ (1 / 3)` at least, near `6122`.
* `both_roads_decay`: each road alone reaches this, with 97 units of three equal parts.

`PriceReal` has the lower bound for real weights, where it is not said to be reached. `LeastRoads`
has the same tie for the whole loss, squared error included.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (label)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **No mix of the two roads writes the labels with a lower weight decay** than
`291 · 9312 ^ (1 / 3)` in squares of weights, complex weights included. -/
theorem answers_decay_ge {common : ComplexCommon k} {other : ComplexOther l}
    (fits : complexRoadScores commonCut common + complexRoadScores otherCut other = labelScores) :
    291 * (9312 : ℝ) ^ (1 / 3 : ℝ) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  have powers := root_price_ge_of_family (EuclideanSpace.basisFun (ZMod 97) ℂ).orthonormal
    (scores := fun question candidate => (label question candidate : ℂ))
    (fun question candidate => (sum_halves common other question candidate).trans
      (congrArg (fun scores : EuclideanSpace ℂ Place => scores (question, candidate)) fits))
    fun which => label_keeps _
  rw [ZMod.card] at powers
  push_cast at powers
  linarith [three_mul_halves_le common other]

/-- **Each road alone writes the labels with this weight decay**, with 97 units: the common road
with one for each character and one for `a = 0`, the other road with one for each wave. -/
theorem both_roads_decay : ∃ (common : ComplexCommon (Option (ZMod 96)))
    (other : ComplexOther (ZMod 97)), complexRoadScores commonCut common = labelScores ∧
      complexRoadScores otherCut other = labelScores ∧
        ‖common‖ ^ 2 = 291 * (9312 : ℝ) ^ (1 / 3 : ℝ) ∧
          ‖other‖ ^ 2 = 291 * (9312 : ℝ) ^ (1 / 3 : ℝ) := by
  set size := (9312 : ℝ) ^ (1 / 6 : ℝ) with size_eq
  have nonneg : 0 ≤ size := by positivity
  have cube : size ^ 3 = √9312 := by
    rw [size_eq, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num), Real.sqrt_eq_rpow]
    norm_num
  have square : size ^ 2 = (9312 : ℝ) ^ (1 / 3 : ℝ) := by
    rw [size_eq, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    norm_num
  have whole : ((size ^ 3 / √9312 : ℝ) : ℂ) • labelScores = labelScores := by
    rw [cube, div_self (by positivity), Complex.ofReal_one, one_smul]
  obtain ⟨numerator, denominator, sums, fits, sizes⟩ := common_units
  obtain ⟨divisions, summand, candidate, fits', sizes'⟩ := other_units
  obtain ⟨common, writes, weighs⟩ := exists_balanced commonCut numerator denominator sums
    (fun place => fits place.1 place.2) sizes nonneg
  obtain ⟨other, writes', weighs'⟩ := exists_balanced otherCut divisions summand candidate
    (fun place => (sum_congr rfl fun _ _ => mul_assoc _ _ _).trans (fits' place.1 place.2)) sizes'
      nonneg
  refine ⟨common, other, writes.trans whole, writes'.trans whole, ?_, ?_⟩
  · rw [weighs, square, Fintype.card_option, ZMod.card]
    push_cast
    ring
  · rw [weighs', square, ZMod.card]
    push_cast
    ring

/-- The bound is reached, so it is the best one. -/
example : ∃ common : ComplexCommon (Option (ZMod 96)),
    complexRoadScores commonCut common + complexRoadScores otherCut (0 : ComplexOther (Fin 1)) =
      labelScores ∧ ‖common‖ ^ 2 + ‖(0 : ComplexOther (Fin 1))‖ ^ 2 =
        291 * (9312 : ℝ) ^ (1 / 3 : ℝ) := by
  obtain ⟨common, -, writes, -, weighs, -⟩ := both_roads_decay
  exact ⟨common, by rw [writes, complexRoadScores_zero, add_zero], by
    rw [weighs, norm_zero, zero_pow two_ne_zero, add_zero]⟩

end Transformer.TwoBases.TwoRoads
