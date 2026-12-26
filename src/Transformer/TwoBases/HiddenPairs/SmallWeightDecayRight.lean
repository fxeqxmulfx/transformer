module

public import Transformer.TwoBases.HiddenPairs.SmallWeightDecay

/-!
# With a small coefficient on the ordinary weight decay a few hidden pairs are answered right

Source: the hidden pairs of `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden
pairs*, and the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. The sum in question is half the squared errors of the seen pairs plus `decay` times the
squares of all weights.

* `exists_decay_of_readable`: **under the conditions of `LeastDecay` there is a bound such that with every
  positive `decay` up to it every layer, of any width, for which the sum is no more than for the clock,
  answers every pair right**, seen or hidden.

`SmallWeightDecayNumbers` has sets of hidden pairs modulo 97, one bound as a number, and the witnesses.

**What it does not say.** `SmallWeightDecay` has the limits. The bounds are what the proof gives, not the
largest that are true, and they are not to be compared with the coefficient `0.01` of the runs: that one
belongs to AdamW and to the mean cross-entropy of another network.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- One error at a seen pair is at most the root of the misfit. -/
lemma norm_error_le_sqrt_misfit {k : Type*} [Fintype k] (left right out : k → G → ℂ)
    {pair : G × G} (mem : pair ∈ seen) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤ √(misfit seen left right out) := by
  refine Real.le_sqrt_of_sq_le ?_
  refine (single_le_sum (f := fun z => ‖error left right out pair.1 pair.2 z‖ ^ 2)
    (fun _ _ => sq_nonneg _) (mem_univ candidate)).trans ?_
  exact single_le_sum (f := fun pair : G × G => ∑ z, ‖error left right out pair.1 pair.2 z‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) mem

/-- **Right answers from the sum of loss and weight decay**, with the conditions as numbers. -/
theorem lead_pos_of_objective {factor target decay : ℝ} (factor_pos : 0 < factor)
    (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (readable : ∀ pair, pair ∉ seen → Readable seen pair factor)
    (decay_pos : 0 < decay) (target_pos : 0 < target) (target_lt : target < 1 / 2)
    (first : 20 / 3 * decay * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) ≤ target / 2)
    (second : 21 / 10 * decay * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) * (#seenᶜ / Fintype.card G) ≤
      target ^ 2 / 2)
    (third : factor * (√(Fintype.card G) * ((#seenᶜ / Fintype.card G : ℝ) ^ 2 / 5 + 10 / 9 * target *
      (3 / 2 + 3 / 4 * (#seenᶜ / Fintype.card G + 10 / 9 * target)) + √2 * target)) < 1 / 2)
    {k : Type*} [Fintype k] {left right out : k → G → ℂ}
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)))
    (x y : G) {candidate : G} (wrong : candidate ≠ x + y) :
    0 < lead left right out x y candidate := by
  have small := sqrt_misfit_le few decay_pos target_pos first second objective
  refine lead_pos_of_norm_error_lt (fun candidate => ?_) wrong
  by_cases mem : (x, y) ∈ seen
  · exact ((norm_error_le_sqrt_misfit left right out mem candidate).trans small).trans_lt target_lt
  · exact (norm_error_le_of_misfit factor_pos few (pair := (x, y)) mem (readable _ mem)
      (weightDecay_le_of_objective decay_pos objective) small candidate).trans_lt third

/-- **A bound for the coefficient**: every positive `decay` up to it makes every layer that is no worse
than the clock answer every pair right. -/
theorem exists_decay_of_readable {factor : ℝ} (factor_pos : 0 < factor)
    (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (readable : ∀ pair, pair ∉ seen → Readable seen pair factor)
    (total : factor * (√(Fintype.card G) * ((#seenᶜ / Fintype.card G : ℝ) ^ 2 / 5)) < 1 / 2) :
    ∃ bound : ℝ, 0 < bound ∧ ∀ decay, 0 < decay → decay ≤ bound → ∀ (width : ℕ)
      (left right out : Fin width → G → ℂ),
      misfit seen left right out / 2 + decay * weightDecay left right out ≤
        decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) →
      ∀ x y candidate, candidate ≠ x + y → 0 < lead left right out x y candidate := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  have share_nonneg : (0 : ℝ) ≤ #seenᶜ / Fintype.card G := by positivity
  set share : ℝ := #seenᶜ / Fintype.card G with share_eq
  set root : ℝ := (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) with root_eq
  have continuous : Continuous fun target : ℝ => factor * (√(Fintype.card G) * (share ^ 2 / 5 +
      10 / 9 * target * (3 / 2 + 3 / 4 * (share + 10 / 9 * target)) + √2 * target)) := by fun_prop
  have near : ∀ᶠ target in nhdsWithin (0 : ℝ) (Set.Ioi 0), factor * (√(Fintype.card G) *
      (share ^ 2 / 5 + 10 / 9 * target * (3 / 2 + 3 / 4 * (share + 10 / 9 * target)) +
        √2 * target)) < 1 / 2 := by
    refine (continuous.tendsto 0).mono_left nhdsWithin_le_nhds |>.eventually_lt_const ?_
    simpa using total
  have half : ∀ᶠ target in nhdsWithin (0 : ℝ) (Set.Ioi 0), target < 1 / 2 :=
    nhdsWithin_le_nhds (Iio_mem_nhds (by norm_num))
  obtain ⟨target, ⟨third, target_lt⟩, target_pos⟩ :=
    ((near.and half).and self_mem_nhdsWithin).exists
  have target_pos : 0 < target := target_pos
  refine ⟨min (target / (40 / 3 * root)) (target ^ 2 / (21 / 5 * root * (share + 1))), by positivity,
    fun decay decay_pos decay_le width left right out objective x y candidate wrong =>
      lead_pos_of_objective factor_pos few readable decay_pos target_pos target_lt ?_ ?_ third
        objective x y wrong⟩
  · have bound := (le_div_iff₀ (by positivity)).mp (decay_le.trans (min_le_left _ _))
    linarith
  · have bound := (le_div_iff₀ (by positivity)).mp (decay_le.trans (min_le_right _ _))
    have positive := mul_pos decay_pos root_pos
    linarith

end Transformer.TwoBases.HiddenPairs
