module

public import Transformer.TwoBases.TablePrice.Balance

/-!
# When few pairs are hidden the cheapest layer of all answers them

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, and the question of the page,
why training ends at right answers on pairs that it never saw. The layers have any number of product
units of any kind, and nothing is asked of their scores at the hidden pairs.

* `isLeast_of_few_hidden`: if of the pairs on each line, those with one `x`, with one `c` and with
  one answer, at most `most ≤ 2 |G| / 97` are hidden, the least price of any layer that leads by `1`
  at the seen pairs is `(|G| - 1) √|G|`, the price of the clock.
* `isClock_of_few_hidden`: every layer that attains it is a clock and leads by `1` at each hidden
  pair as well.

For the group of 97 remainders this is two hidden pairs on each line, 194 of the 9,409 at most, so
no split with 500 hidden pairs meets the condition. A group of 48 elements or fewer meets it only
with no pair hidden. `Recorded.lean` has the weaker statement that holds for the recorded splits.

The preference is weak: a layer that is silent at one hidden pair costs at most `√(1 - 1 / |G|)`
more than the least price (`exists_one_silent`), about a thousandth of it for 97 remainders.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {most : ℕ}

/-- **Weights that certify the clock**: balanced, small, not negative, and zero at the hidden
pairs. -/
theorem exists_extra (few : FewHidden seen most) (spread : 97 * most ≤ 2 * Fintype.card G) :
    ∃ extra : G × G → ℝ, IsBalanced extra ∧ IsSmall extra ∧ (∀ pair, 0 ≤ 1 + extra pair) ∧
      ∀ pair ∉ seen, 1 + extra pair = 0 := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  obtain ⟨function, lives, le, solved⟩ := exists_balance_eq few spread
  have at_seen : ∀ pair ∈ seen, |balance function pair| ≤ 10 / 87 := fun pair member => by
    have h := abs_smooth_le few spread lives le pair
    rw [balance, lives pair member, zero_add]
    exact h.trans (by norm_num)
  refine ⟨balance function, isBalanced_balance function, fun left right out => ?_, fun pair => ?_,
    fun pair hidden => by rw [solved pair hidden]; norm_num⟩
  · have line : ∀ answer, ∑ x with left x ≠ 0, balance function (x, answer - x) ^ 2 ≤
        (Fintype.card G : ℝ) * (1 / 5) ^ 2 := fun answer => by
      have square : ∀ x, balance function (x, answer - x) ^ 2 ≤
          (10 / 87) ^ 2 + if (x, answer - x) ∉ seen then 1 else 0 := fun x => by
        by_cases member : (x, answer - x) ∈ seen
        · rw [ite_eq_right (not_not.mpr member), add_zero, ← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) (at_seen _ member) 2
        · rw [ite_eq_left member, solved _ member]
          norm_num
      have share : (most : ℝ) ≤ 2 / 97 * Fintype.card G := by
        have h : (97 * most : ℝ) ≤ 2 * Fintype.card G := by exact_mod_cast spread
        linarith
      calc _ ≤ ∑ x, balance function (x, answer - x) ^ 2 :=
            sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
        _ ≤ ∑ x, ((10 / 87 : ℝ) ^ 2 + if (x, answer - x) ∉ seen then 1 else 0) :=
            sum_le_sum fun x _ => square x
        _ = (10 / 87) ^ 2 * Fintype.card G + #{x | (x, answer - x) ∉ seen} := by
            rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_comm, sum_boole]
        _ ≤ (10 / 87) ^ 2 * Fintype.card G + most := by
            gcongr
            exact few.2.2 answer
        _ ≤ _ := by nlinarith
    have h := norm_weighedPairing_le (right := right) (out := out) line
    rwa [Real.sqrt_mul card_pos.le, Real.sqrt_sq (by norm_num), mul_assoc] at h
  · by_cases member : pair ∈ seen
    · linarith [(abs_le.mp (at_seen pair member)).1]
    · rw [solved pair member]
      norm_num

/-- **When few pairs are hidden on each line, no layer at all is cheaper than the clock.**

It promises, for layers of product units with complex weights of any width, that leading by `1` at
the seen pairs costs at least `(|G| - 1) √|G|` in the sum over the units of the products of the
three sizes. It does not say that training finds a cheapest layer, and it is not about the plain
weight decay, the sum of the squares. -/
theorem isLeast_of_few_hidden (few : FewHidden seen most)
    (spread : 97 * most ≤ 2 * Fintype.card G) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen})
      ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) := by
  obtain ⟨extra, balanced, small, nonneg, hidden⟩ := exists_extra few spread
  exact isLeast_of_extra balanced small nonneg hidden

/-- Some pair is seen when few are hidden. -/
lemma FewHidden.nonempty (few : FewHidden seen most) (spread : 97 * most ≤ 2 * Fintype.card G) :
    seen.Nonempty := by
  by_contra empty
  have h := few.1 0
  rw [not_nonempty_iff_eq_empty.mp empty] at h
  simp only [notMem_empty, not_false_eq_true, filter_true, card_univ] at h
  have := Fintype.card_pos (α := G)
  omega

/-- **The cheapest layer answers the hidden pairs.** When few pairs are hidden on each line, a layer
that leads by `1` at the seen pairs at the least price is a clock, and it leads by `1` at every
pair.

It promises this for every layer of the least price, whatever its units. It does not promise it for
a layer that is only close to the least price: one unit of the price more, of about 945 for 97
remainders, is enough to be wrong at a hidden pair (`exists_one_silent`). Nor does it say that
training ends at a least price. -/
theorem isClock_of_few_hidden (few : FewHidden seen most)
    (spread : 97 * most ≤ 2 * Fintype.card G) {layer : Layer G} (leads : layer.Leads seen)
    (cheapest : layer.price = (Fintype.card G - 1) * √(Fintype.card G : ℝ)) :
    layer.IsClock ∧ layer.Leads univ := by
  obtain ⟨extra, balanced, small, nonneg, hidden⟩ := exists_extra few spread
  exact isClock_of_extra balanced small nonneg hidden (few.nonempty spread) leads cheapest

/-! The witness: every pair of remainders modulo 97 is seen but `(0, 0)` and `(0, 1)`. -/

/-- Two hidden pairs with one `x`. -/
lemma fewHidden_but_two :
    FewHidden ({(0, 0), (0, 1)}ᶜ : Finset (ZMod 97 × ZMod 97)) 2 := by
  have two : ∀ line : ZMod 97 → ZMod 97 × ZMod 97, Function.Injective line →
      #{x | line x ∉ ({(0, 0), (0, 1)}ᶜ : Finset (ZMod 97 × ZMod 97))} ≤ 2 := by
    intro line injective
    refine (card_le_card_of_injOn line (t := {(0, 0), (0, 1)}) (fun x member => ?_)
      injective.injOn).trans card_le_two
    simpa [or_iff_not_imp_left] using member
  exact ⟨fun x => two _ fun _ _ same => (Prod.mk.inj same).2,
    fun c => two _ fun _ _ same => (Prod.mk.inj same).1,
    fun answer => two _ fun _ _ same => (Prod.mk.inj same).1⟩

example := exists_extra fewHidden_but_two (by rw [ZMod.card])

example := isLeast_of_few_hidden fewHidden_but_two (by rw [ZMod.card])

example : (clockLayer (univ : Finset (ZMod 97))).Leads univ :=
  (isClock_of_few_hidden fewHidden_but_two (by rw [ZMod.card])
    (fun pair _ => leads_clockLayer univ pair (by simp))
    (by simpa using price_clockLayer (univ : Finset (ZMod 97)))).2

end Transformer.TwoBases.TablePrice
