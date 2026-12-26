module

public import Transformer.TwoBases.HiddenPairs.DecayObjectiveSets
public import Transformer.TwoBases.HiddenPairs.DecayLeastSets

/-!
# With hidden pairs and a small weight decay the best layers are close to the clock

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units.
`SelfFound.characters_of_small_decay` has this for a loss that sees every pair. Here the loss is half the
squared errors of the seen pairs.

* `characters_of_small_weightDecay`: when the seen pairs carry balanced and steady weights, there is for
  every `distance` a bound on the coefficient below which **every global minimum of loss and weight decay is
  within that distance, in every weight, of a layer with one unit for each character and zero in the
  others**.
* `characters_of_recorded_of_weightDecay`: this for the 500 pairs of each recorded seed.

`DecayObjectiveSets` says that right answers need no closeness to the clock and has a number for the
coefficient. **Here the bound is not given as a number**, for the proof is by compactness, and it may depend
on the width. Nothing is said of where training ends.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {k : Type*} [Fintype k] {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]
  {seen : Finset (G × G)} {weight : G → G → ℝ} {spread : ℝ}

/-- A layer without misfit fits the seen pairs. -/
lemma fitsSeen_of_misfit_eq_zero {left right out : k → G → ℂ} (none : misfit seen left right out = 0) :
    FitsSeen seen left right out := by
  intro first second mem answer
  have small := norm_error_le_sqrt_misfit left right out mem answer
  rw [none, Real.sqrt_zero] at small
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm small (norm_nonneg _)))

/-- **With hidden pairs and a small weight decay the minima come close to the clock.** The seen pairs carry
balanced weights that are steady with `spread < √2 - 1`, and there are at least `|G|` units. For every
`distance` there is a `small` such that, at a `decay` below `small`, each global minimum of half the misfit of
the seen pairs plus `decay` times the weight decay is within `distance`, in every weight, of a layer with one
unit for each character of `G` and zero in the other units. -/
theorem characters_of_small_weightDecay (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (tight : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (width : Fintype.card G ≤ Fintype.card k) {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ decay > 0, decay < small → ∀ left right out : k → G → ℂ,
      (∀ left' right' out' : k → G → ℂ,
        misfit seen left right out / 2 + decay * weightDecay left right out ≤
          misfit seen left' right' out' / 2 + decay * weightDecay left' right' out') →
      ∃ (left' right' out' : k → G → ℂ) (unit : AddChar G ℂ ↪ k),
        FitsLabels left' right' out' ∧
        (∀ character, IsCharacterUnit left' right' out' (unit character) character) ∧
        (∀ j ∉ Set.range unit, left' j = 0 ∧ right' j = 0 ∧ out' j = 0) ∧
        (∀ j x, ‖left j x - left' j x‖ < distance) ∧
        (∀ j x, ‖right j x - right' j x‖ < distance) ∧
        ∀ j x, ‖out j x - out' j x‖ < distance := by
  obtain ⟨small, small_pos, near⟩ := near_cheapest_fit
    (E := (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ))
    (loss := fun weights => misfit seen weights.1 weights.2.1 weights.2.2 / 2)
    (by unfold misfit error unitScores; fun_prop) continuous_weightDecay
    (fun _ => div_nonneg (misfit_nonneg _ _ _ _) zero_le_two) isBounded_weightDecay
    (least := 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))
    (fun _ none => le_weightDecay_of_fitsSeen balanced spread_nonneg tight.le steady
      (fitsSeen_of_misfit_eq_zero (by linarith)))
    (fun _ => sum_nonneg fun _ _ => by positivity) distance_pos
  refine ⟨small, small_pos, fun decay decay_pos decay_small left right out minimal => ?_⟩
  obtain ⟨fit, none, cheap, close⟩ := near decay decay_pos decay_small (left, right, out)
    ((objective_of_minimum width minimal).trans
      (mul_le_mul_of_nonneg_left (by linarith) decay_pos.le))
  have labels := fitsLabels_of_least_weightDecay balanced spread_nonneg tight steady
    (fitsSeen_of_misfit_eq_zero (by linarith)) cheap.le
  obtain ⟨unit, rest, characters⟩ := spectrum_of_least_decay labels cheap
  exact ⟨fit.1, fit.2.1, fit.2.2, unit, labels, fun character => (characters character).1, rest,
    norm_sub_lt_of_dist_lt close⟩

/-- **The same for the 500 pairs that a recorded run hides.** -/
theorem characters_of_recorded_of_weightDecay {seed : ℕ} (recorded : seed < 10)
    (width : 97 ≤ Fintype.card k) {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ decay > 0, decay < small → ∀ left right out : k → ZMod 97 → ℂ,
      (∀ left' right' out' : k → ZMod 97 → ℂ,
        misfit (drawnPairs seed)ᶜ left right out / 2 + decay * weightDecay left right out ≤
          misfit (drawnPairs seed)ᶜ left' right' out' / 2 + decay * weightDecay left' right' out') →
      ∃ (left' right' out' : k → ZMod 97 → ℂ) (unit : AddChar (ZMod 97) ℂ ↪ k),
        FitsLabels left' right' out' ∧
        (∀ character, IsCharacterUnit left' right' out' (unit character) character) ∧
        (∀ j ∉ Set.range unit, left' j = 0 ∧ right' j = 0 ∧ out' j = 0) ∧
        (∀ j x, ‖left j x - left' j x‖ < distance) ∧
        (∀ j x, ‖right j x - right' j x‖ < distance) ∧
        ∀ j x, ‖out j x - out' j x‖ < distance := by
  obtain ⟨weight, balanced, -, steady⟩ :=
    exists_balanced_of_evenlyHidden (evenlyHidden_of_recorded recorded)
  exact characters_of_small_weightDecay balanced (by norm_num) (by norm_num) steady
    (by rwa [ZMod.card]) distance_pos

/-! The witness: the pairs of the seed `3` are hidden. `DecayNearWitness` has one for
`characters_of_small_weightDecay`. -/

example := characters_of_recorded_of_weightDecay (k := Fin 100) (seed := 3) (by norm_num) (by simp)
  one_pos

end Transformer.TwoBases.HiddenPairs
