module

public import Transformer.TwoBases.HiddenPairs.LeastDecay

/-!
# The witnesses for the ordinary weight decay

Source: the witnesses of `DecayExcess` and `LeastDecay`, with the clock of `SelfFound.exists_least_decay`,
whose units have three functions of one size each and the weight decay `3 |G| ^ (4/3)`. Hidden are one
pair, seven pairs of one row, or twenty pairs on the diagonal, no two of which share a row, a column or
an answer.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

/-- The witness of `cost_le_of_near_decay`, `cost_le_of_decay` and
`norm_error_le_of_few_hidden_of_squares`: modulo 11 the pair `(0, 0)` is hidden. -/
example : ∃ left right out : Fin 11 → ZMod 11 → ℂ,
    (∀ more : ℝ, 0 ≤ more → cost left right out ≤ (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ) +
      √(Fintype.card (ZMod 11)) * ((#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ /
        Fintype.card (ZMod 11) : ℝ) ^ 2 / 5 + more * (3 / 2 + 3 / 4 *
          (#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ / Fintype.card (ZMod 11) + more)))) ∧
    cost left right out ≤ (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ) +
      (#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ : ℝ) ^ 2 /
        (5 * (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ)) ∧
    ∀ candidate, ‖error left right out 0 0 candidate‖ ≤
      48 * (#({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _)ᶜ : ℝ) ^ 2 /
        (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ) := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  have seen_fits := fitsSeen_of_fitsLabels fits {((0 : ZMod 11), (0 : ZMod 11))}ᶜ
  refine ⟨left, right, out, fun more more_nonneg => cost_le_of_near_decay (few_hidden_eleven 2)
    more_nonneg ?_ (by simp [misfit_eq_zero seen_fits]),
    cost_le_of_decay (few_hidden_eleven 2) seen_fits attained.le,
    norm_error_le_of_few_hidden_of_squares few_hidden_eleven (pair := (0, 0)) (by simp) seen_fits
      attained.le⟩
  rw [attained, rpow_four_thirds (by simp)]
  gcongr
  linarith

/-- The witness of `weightDecay_le_of_least`: every pair modulo 5 is seen. -/
example : ∃ left right out : Fin 8 → ZMod 5 → ℂ, FitsSeen univ left right out ∧
    weightDecay left right out ≤ 3 * (Fintype.card (ZMod 5) : ℝ) ^ (4 / 3 : ℝ) := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_least_decay (G := ZMod 5) (k := Fin 8) (by simp)
  refine ⟨left, right, out, fitsSeen_of_fitsLabels fits _, weightDecay_le_of_least (by simp)
    (seen := univ) fun left' right' out' fits' => attained.trans_le (least_decay fun x y =>
      fits' x y (mem_univ _))⟩

/-- The clock modulo 97 of the least weight decay with every pair seen. -/
lemma exists_clock_ninetySeven : ∃ left right out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ,
    FitsLabels left right out ∧ weightDecay left right out = 3 * (97 : ℝ) ^ (4 / 3 : ℝ) := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  rw [count]
  exact exists_least_decay AddChar.card_eq.ge

/-- The witness of `lead_pos_of_few_hidden_of_squares`: modulo 97 the pair `(0, 0)` is hidden. -/
example : ∃ left right out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_clock_ninetySeven
  have one : #({((0 : ZMod 97), (0 : ZMod 97))}ᶜ : Finset _)ᶜ = 1 := by rw [compl_compl, card_singleton]
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  refine ⟨left, right, out, fun x y _ => lead_pos_of_few_hidden_of_squares
    (few_of_nine_hidden (one.trans_le (by norm_num))) ?_ (fitsSeen_of_fitsLabels fits _)
    (count ▸ attained.le) x y⟩
  have root : (9 : ℝ) ≤ √97 := Real.le_sqrt_of_sq_le (by norm_num)
  rw [one, card_rpow_three_halves, ZMod.card]
  push_cast
  linarith

/-- The witness of `lead_pos_of_seven_hidden`: seven pairs of the row `0` are hidden. -/
example : ∃ left right out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_clock_ninetySeven
  exact ⟨left, right, out, fun x y _ => lead_pos_of_seven_hidden
    (seen := ((range 7).image fun index : ℕ => ((0 : ZMod 97), (index : ZMod 97)))ᶜ)
    (by rw [compl_compl]; exact card_image_le) (fitsSeen_of_fitsLabels fits _) attained.le x y⟩

/-- Twenty pairs of the diagonal. -/
def twentyPairs : Finset (ZMod 97 × ZMod 97) :=
  (range 20).image fun index : ℕ => ((index : ZMod 97), (index : ZMod 97))

lemma few_twentyPairs (direction : Fin 3) (line : ZMod 97) :
    #(hiddenOn twentyPairsᶜ direction line) ≤ 3 := by
  have same : hiddenOn twentyPairsᶜ direction line =
      twentyPairs.filter fun pair => place direction pair = line := by
    ext pair
    simp only [hiddenOn, mem_filter, mem_onLine, notMem_compl]
    exact and_comm
  rw [same]
  refine (card_le_one.mpr fun first first_mem second second_mem => ?_).trans (by norm_num)
  obtain ⟨first_pair, first_place⟩ := mem_filter.mp first_mem
  obtain ⟨second_pair, second_place⟩ := mem_filter.mp second_mem
  obtain ⟨one, -, rfl⟩ := mem_image.mp first_pair
  obtain ⟨other, -, rfl⟩ := mem_image.mp second_pair
  have together := first_place.trans second_place.symm
  suffices equal : (one : ZMod 97) = other by rw [equal]
  fin_cases direction
  · exact together
  · exact together
  · have sums : (one : ZMod 97) + one = other + other := together
    have none : (97 : ZMod 97) = 0 := by exact_mod_cast ZMod.natCast_self 97
    linear_combination 49 * sums - (one - other : ZMod 97) * none

/-- The witness of `lead_pos_of_twenty_hidden`. -/
example : ∃ left right out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_clock_ninetySeven
  exact ⟨left, right, out, fun x y _ => lead_pos_of_twenty_hidden few_twentyPairs
    (by rw [compl_compl]; exact card_image_le) (fitsSeen_of_fitsLabels fits _) attained.le x y⟩

end Transformer.TwoBases.HiddenPairs
