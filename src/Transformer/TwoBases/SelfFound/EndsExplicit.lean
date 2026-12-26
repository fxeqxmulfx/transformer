module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionTolerance
public import Transformer.TwoBases.SelfFound.JointNetwork

/-!
# A loss below which there are only the characters, in numbers

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `characters_of_low_loss`: at widths of exactly `97` and `97` and a tiny weight decay, all weights
  with a loss of at most `decay / 2 * bound ^ 2` have a character in each unit of the first layer
  and a wave in each unit of the second, up to a share of the unit. The bound on the decay is a
  formula.
* `joint_descent_ends_with_characters`: so every run that is at or below this level at some step
  ends with them.

`two_bases_of_low_loss` (`SizeSmallNetwork`) says this near the least loss at any widths, with a
bound on the decay that has no formula. Here the level may be any multiple of the least loss, but
the layers must have no unit to spare, and the numbers are far from any real run.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Landscape.SaddleAvoidance
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- Each score misses its label by at most the root of twice the loss. -/
lemma sq_miss_le (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    ‖jointScores weights question candidate -
      (if candidate = answer question then 1 else 0)‖ ^ 2 ≤ 2 * jointError weights := by
  have row := single_le_sum (f := fun candidate => ‖jointScores weights question candidate -
    (if candidate = answer question then 1 else 0)‖ ^ 2) (fun _ _ => sq_nonneg _)
      (mem_univ candidate)
  have all := single_le_sum (f := fun question => ∑ candidate, ‖jointScores weights question
    candidate - (if candidate = answer question then 1 else 0)‖ ^ 2)
      (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ question)
  rw [jointError]
  linarith [row.trans all]

/-- **Below an explicit loss there are only the characters.** Take widths of exactly `97` and `97`,
a `bound` of at least `1`, a `tolerance` of at most `1`, and a weight decay below the formula in
`decay_le`. Then in all weights with a loss of at most `decay / 2 * bound ^ 2` each unit has its
place in the two bases, up to the share `tolerance` of its own size: the function of the denominator
of each unit of the first layer is near a multiple of a Dirichlet character, with every character in
some unit, and the functions of each unit of the second layer are near multiples of an additive
wave, each wave in one unit. For a `tolerance` below `1` this shuts out a unit without weights and a
unit that is zero at some denominator, as with a character on the squares only (`halfLine`).

There are such weights from `bound = 54` on (`exists_cheapest_weights`), and `bound` can be any
larger number, for a smaller weight decay.

**What it does not say.** With `bound = 54` the weight decay has to be below `10 ^ (-293)`, and with
`tolerance = 1 / 100` below `10 ^ (-297)`, so no real run is covered. How large the units are is not
said, nor what the numerators hold. Nothing is said about wider layers: with one unit more than `97`
an exact fit need not have a character in every unit (`one_more_unit_fits`). -/
theorem characters_of_low_loss (firstWidth : Fintype.card k = 97)
    (secondWidth : Fintype.card l = 97)
    {bound tolerance decay : ℝ} (one_le : 1 ≤ bound) (positive : 0 < tolerance)
    (le_one : tolerance ≤ 1) (decay_pos : 0 < decay)
    (decay_le : decay * bound ^ 2 ≤
      (tolerance / (209 * 97 ^ 6 * (97 * 97 * bound ^ 4) ^ 12)) ^ 2)
    {weights : AllWeights k l} (low : jointLoss decay weights ≤ decay / 2 * bound ^ 2) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ,
        ‖denominators weights j b - scale * conj (character j (b : ZMod 97))‖ ≤
          tolerance * ‖scale‖) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, ‖summands weights unit c - scale * wave unit c‖ ≤ tolerance * ‖scale‖) ∧
      ∃ scale ≠ 0, ∀ q, ‖outs weights unit q - scale * conj (wave unit q)‖ ≤
        tolerance * ‖scale‖ := by
  have bound_nonneg : 0 ≤ bound := zero_le_one.trans one_le
  have error_nonneg : 0 ≤ jointError weights := by unfold jointError; positivity
  have half := div_pos decay_pos two_pos
  have size_le : ‖weights‖ ≤ bound := by
    refine le_of_sq_le_sq (le_of_mul_le_mul_left ?_ half) bound_nonneg
    rw [jointLoss] at low
    linarith
  have weight_le (index) : ‖weights index‖ ≤ bound :=
    (PiLp.norm_apply_le weights index).trans size_le
  have near (question : Question) (candidate : ZMod 97) : ‖jointScores weights question candidate -
      (if candidate = answer question then 1 else 0)‖ ≤
        tolerance / (209 * 97 ^ 6 * (97 * 97 * bound ^ 4) ^ 12) := by
    refine le_of_sq_le_sq ((sq_miss_le weights question candidate).trans ?_) (by positivity)
    rw [jointLoss] at low
    have := mul_nonneg half.le (sq_nonneg ‖weights‖)
    linarith
  let layers : TwoLayerWeights k l (ZMod 97) := (numerators weights, denominators weights,
    writes weights, reads weights, summands weights, outs weights)
  have bounded : ‖layers‖ ≤ bound := by
    simp only [layers, Prod.norm_mk, max_le_iff, pi_norm_le_iff_of_nonneg bound_nonneg]
    exact ⟨fun _ _ => weight_le _, fun _ _ => weight_le _, fun _ _ => weight_le _,
      fun _ _ => weight_le _, fun _ _ => weight_le _, fun _ _ => weight_le _⟩
  exact two_bases_near_in_proportion firstWidth secondWidth one_le bounded positive le_one
    fun question candidate => by rw [ZMod.card]; exact near question candidate

/-- **A run that comes below this level ends with the characters.** In the setting of
`characters_of_low_loss`, for every small constant rate, every run whose loss is at most
`decay / 2 * bound ^ 2` at its start, which may be any step of a longer run, converges to a critical
point with one Dirichlet character in each unit of the first layer, up to the share `tolerance` of
the unit, and with every character in some unit.

**What it does not say.** The start is near the characters already, for at such a loss there are no
other weights. -/
theorem joint_descent_ends_with_characters (firstWidth : Fintype.card k = 97)
    (secondWidth : Fintype.card l = 97) {bound tolerance decay : ℝ} (one_le : 1 ≤ bound)
    (positive : 0 < tolerance) (le_one : tolerance ≤ 1) (decay_pos : 0 < decay)
    (decay_le : decay * bound ^ 2 ≤
      (tolerance / (209 * 97 ^ 6 * (97 * 97 * bound ^ 4) ^ 12)) ^ 2) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ start : AllWeights k l,
      jointLoss decay start ≤ decay / 2 * bound ^ 2 →
        ∃ limit, gradient (jointLoss decay) limit = 0 ∧
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          ∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
            ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ,
              ‖denominators limit j b - scale * conj (character j (b : ZMod 97))‖ ≤
                tolerance * ‖scale‖ := by
  obtain ⟨largest, largest_pos, converge⟩ := exists_tendsto_critical_le
    (analyticOnNhd_jointLoss (k := k) (l := l) decay)
    (isCompact_jointLoss_le decay_pos (decay / 2 * bound ^ 2))
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt start low => ?_⟩
  obtain ⟨limit, critical, below, tends⟩ := converge rate rate_pos rate_lt start low
  exact ⟨limit, critical, tends, (characters_of_low_loss firstWidth secondWidth one_le positive
    le_one decay_pos decay_le (below.trans low)).1⟩

/-- Widths `97` and `97`, `bound` `54` and `tolerance` `1 / 100`: there is a weight decay that fits,
and there are weights below the level. -/
example : ∃ decay > 0, (decay * 54 ^ 2 ≤
    ((1 / 100 : ℝ) / (209 * 97 ^ 6 * (97 * 97 * 54 ^ 4) ^ 12)) ^ 2) ∧
    ∃ weights : AllWeights (Fin 97) (Fin 97), jointLoss decay weights ≤ decay / 2 * 54 ^ 2 := by
  refine ⟨((1 / 100 : ℝ) / (209 * 97 ^ 6 * (97 * 97 * 54 ^ 4) ^ 12)) ^ 2 / 54 ^ 2, by positivity,
    (div_mul_cancel₀ _ (by positivity)).le, ?_⟩
  set decay := ((1 / 100 : ℝ) / (209 * 97 ^ 6 * (97 * 97 * 54 ^ 4) ^ 12)) ^ 2 / 54 ^ 2 with hdecay
  have decay_pos : 0 < decay := by rw [hdecay]; positivity
  obtain ⟨weights, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp) (by simp)
    decay
  refine ⟨weights, value.trans_le (mul_le_mul_of_nonneg_left ?_ (by positivity))⟩
  linarith [least_decay_lt]

end Transformer.TwoBases.SelfFound
