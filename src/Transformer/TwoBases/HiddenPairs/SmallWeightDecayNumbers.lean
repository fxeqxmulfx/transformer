module

public import Transformer.TwoBases.HiddenPairs.DecayWitness
public import Transformer.TwoBases.HiddenPairs.SmallWeightDecayRight

/-!
# A small coefficient on the ordinary weight decay, modulo 97

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and the argument
for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units: the numbers of
`SmallWeightDecayRight` for sums modulo 97.

* `exists_decay_of_seven_hidden`, `exists_decay_of_twenty_hidden`: there is a bound for the coefficient for
  any seven hidden pairs, and for twenty with at most three on each row, column and answer.
* `lead_pos_of_three_hidden_of_objective`: for any three hidden pairs the bound `1 / 100000` on the positive
  coefficient is enough.

**What it does not say.** The bounds are what the proof gives and not the largest that are true. The `500`
hidden pairs of the runs are not covered here but in `DecayObjectiveSets`, which has numbers for the first two
cases as well. For three pairs the number here is the larger one. `SmallWeightDecay` has the other limits.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {seen : Finset (ZMod 97 × ZMod 97)}

lemma root_ninetySeven : √(Fintype.card (ZMod 97)) ≤ 985 / 100 := by
  rw [ZMod.card]
  exact Real.sqrt_le_iff.mpr (by norm_num)

/-- **Any seven hidden pairs modulo 97**: a small enough weight decay leads to right answers. -/
theorem exists_decay_of_seven_hidden (seven : #seenᶜ ≤ 7) :
    ∃ bound : ℝ, 0 < bound ∧ ∀ decay, 0 < decay → decay ≤ bound → ∀ (width : ℕ)
      (left right out : Fin width → ZMod 97 → ℂ),
      misfit seen left right out / 2 + decay * weightDecay left right out ≤
        decay * (3 * (Fintype.card (ZMod 97) : ℝ) ^ (4 / 3 : ℝ)) →
      ∀ x y candidate, candidate ≠ x + y → 0 < lead left right out x y candidate := by
  have few (direction : Fin 3) (line : ZMod 97) : #(hiddenOn seen direction line) ≤ 7 :=
    (card_hiddenOn_le seen direction line).trans seven
  refine exists_decay_of_readable (factor := 45) (by norm_num) (fun z => ?_)
    (fun pair outside => readable_of_seven few outside) ?_
  · rw [ZMod.card]
    exact (Nat.mul_le_mul_left 10 (few 2 z)).trans (by norm_num)
  · have count : (#seenᶜ : ℝ) ≤ 7 := by exact_mod_cast seven
    calc _ ≤ 45 * (985 / 100 * ((7 / Fintype.card (ZMod 97) : ℝ) ^ 2 / 5)) := by
          gcongr
          exact root_ninetySeven
      _ < 1 / 2 := by rw [ZMod.card]; norm_num

/-- **Twenty hidden pairs modulo 97, at most three on each row, column and answer.** -/
theorem exists_decay_of_twenty_hidden (few : ∀ direction line, #(hiddenOn seen direction line) ≤ 3)
    (twenty : #seenᶜ ≤ 20) :
    ∃ bound : ℝ, 0 < bound ∧ ∀ decay, 0 < decay → decay ≤ bound → ∀ (width : ℕ)
      (left right out : Fin width → ZMod 97 → ℂ),
      misfit seen left right out / 2 + decay * weightDecay left right out ≤
        decay * (3 * (Fintype.card (ZMod 97) : ℝ) ^ (4 / 3 : ℝ)) →
      ∀ x y candidate, candidate ≠ x + y → 0 < lead left right out x y candidate := by
  refine exists_decay_of_readable (factor := 28 / 5) (by norm_num) (fun z => ?_)
    (fun pair outside => readable_of_three few outside) ?_
  · rw [ZMod.card]
    exact (Nat.mul_le_mul_left 10 (few 2 z)).trans (by norm_num)
  · have count : (#seenᶜ : ℝ) ≤ 20 := by exact_mod_cast twenty
    calc _ ≤ 28 / 5 * (985 / 100 * ((20 / Fintype.card (ZMod 97) : ℝ) ^ 2 / 5)) := by
          gcongr
          exact root_ninetySeven
      _ < 1 / 2 := by rw [ZMod.card]; norm_num

/-- **Any three hidden pairs modulo 97, with a number for the coefficient.** -/
theorem lead_pos_of_three_hidden_of_objective (three : #seenᶜ ≤ 3) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 1 / 100000) {k : Type*} [Fintype k] {left right out : k → ZMod 97 → ℂ}
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (97 : ℝ) ^ (4 / 3 : ℝ)))
    (x y : ZMod 97) {candidate : ZMod 97} (wrong : candidate ≠ x + y) :
    0 < lead left right out x y candidate := by
  have few (direction : Fin 3) (line : ZMod 97) : #(hiddenOn seen direction line) ≤ 3 :=
    (card_hiddenOn_le seen direction line).trans three
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  have root_le : (Fintype.card (ZMod 97) : ℝ) ^ (1 / 3 : ℝ) ≤ 23 / 5 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_third_cube (Nat.cast_nonneg _), ← count]
    norm_num
  have root_nonneg : 0 ≤ (Fintype.card (ZMod 97) : ℝ) ^ (1 / 3 : ℝ) := by positivity
  have share_le : (#seenᶜ : ℝ) / Fintype.card (ZMod 97) ≤ 3 / 97 := by
    rw [← count]
    gcongr
    exact_mod_cast three
  have share_nonneg : (0 : ℝ) ≤ #seenᶜ / Fintype.card (ZMod 97) := by positivity
  have two : √2 ≤ 3 / 2 := Real.sqrt_le_iff.mpr (by norm_num)
  refine lead_pos_of_objective (factor := 28 / 5) (target := 1 / 400) (by norm_num) (fun z => ?_)
    (fun pair outside => readable_of_three few outside) decay_pos (by norm_num) (by norm_num)
    ?_ ?_ ?_ (count ▸ objective) x y wrong
  · rw [ZMod.card]
    exact (Nat.mul_le_mul_left 10 (few 2 z)).trans (by norm_num)
  · calc _ ≤ 20 / 3 * (1 / 100000) * (23 / 5 : ℝ) := by gcongr
      _ ≤ _ := by norm_num
  · calc _ ≤ 21 / 10 * (1 / 100000) * (23 / 5) * (3 / 97 : ℝ) := by gcongr
      _ ≤ _ := by norm_num
  · calc _ ≤ 28 / 5 * (985 / 100 * ((3 / 97 : ℝ) ^ 2 / 5 + 10 / 9 * (1 / 400) *
          (3 / 2 + 3 / 4 * (3 / 97 + 10 / 9 * (1 / 400))) + 3 / 2 * (1 / 400))) := by
          gcongr
          exact root_ninetySeven
      _ < 1 / 2 := by norm_num

/-- The witness of `weightDecay_ge_of_misfit`, `sqrt_misfit_le` and `norm_error_le_of_misfit`: the clock
modulo 11, with the pair `(0, 0)` hidden, the coefficient `1 / 1000` and the target `1`. -/
example : ∃ left right out : Fin 11 → ZMod 11 → ℂ,
    √(misfit {((0 : ZMod 11), (0 : ZMod 11))}ᶜ left right out) ≤ 1 ∧
      ∀ candidate, ‖error left right out 0 0 candidate‖ ≤ 240 * (√(Fintype.card (ZMod 11)) *
        ((#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ / Fintype.card (ZMod 11) : ℝ) ^ 2 / 5 +
          10 / 9 * 1 * (3 / 2 + 3 / 4 * (#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ /
            Fintype.card (ZMod 11) + 10 / 9 * 1)) + √2 * 1)) := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  have root_le : (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) ≤ 3 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_third_cube (Nat.cast_nonneg _), ZMod.card]
    norm_num
  have root_nonneg : 0 ≤ (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) := by positivity
  have small := sqrt_misfit_le (seen := {((0 : ZMod 11), (0 : ZMod 11))}ᶜ) (left := left)
    (right := right) (out := out) (decay := 1 / 1000) (target := 1) (few_hidden_eleven 2) (by norm_num)
    one_pos (by linarith) (by
      rw [compl_compl, card_singleton, ZMod.card] at *
      push_cast at *
      linarith) (by
      rw [misfit_eq_zero (fitsSeen_of_fitsLabels fits _), attained, zero_div, zero_add])
  exact ⟨left, right, out, small, norm_error_le_of_misfit (pair := (0, 0)) (by norm_num)
    (few_hidden_eleven 2) (by simp) (readable_of_few_hidden few_hidden_eleven (by simp)) attained.le
    small⟩

/-- The witness of `lead_pos_of_three_hidden_of_objective`, and through it of `lead_pos_of_objective`:
the clock, with three pairs of the diagonal hidden and the coefficient `1 / 100000`. -/
example : ∃ left right out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_clock_ninetySeven
  exact ⟨left, right, out, fun x y _ => lead_pos_of_three_hidden_of_objective
    (seen := ((range 3).image fun index : ℕ => ((index : ZMod 97), (index : ZMod 97)))ᶜ)
    (by rw [compl_compl]; exact card_image_le) (by norm_num) le_rfl
    (by rw [misfit_eq_zero (fitsSeen_of_fitsLabels fits _), attained, zero_div, zero_add]) x y⟩

/-- The witness of `exists_decay_of_seven_hidden`: seven pairs of the row `0` are hidden. -/
example := exists_decay_of_seven_hidden
  (seen := ((range 7).image fun index : ℕ => ((0 : ZMod 97), (index : ZMod 97)))ᶜ)
  (by rw [compl_compl]; exact card_image_le)

/-- The witness of `exists_decay_of_twenty_hidden`: twenty pairs of the diagonal are hidden. -/
example := exists_decay_of_twenty_hidden few_twentyPairs (by rw [compl_compl]; exact card_image_le)

end Transformer.TwoBases.HiddenPairs
