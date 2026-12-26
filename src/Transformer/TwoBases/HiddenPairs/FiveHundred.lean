module

public import Transformer.TwoBases.HiddenPairs.EvenClock
public import Transformer.TwoBases.HiddenPairs.LineWeights

/-!
# Five hundred hidden pairs of 9409, spread as a random draw spreads them

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole*: "`recipe
--hide-pairs 500` holds out every triple of 500 of the 9,409 pairs"; and
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units.

* `EvenlyHidden`: 500 pairs modulo 97 are hidden, at most `14` on each line, at most `12` on each line
  of one direction, and the squares of the `291` counts add up to at most `9381`.
* `exists_balanced_of_evenlyHidden`: then the seen pairs carry balanced weights that are positive and
  steady.
* `fitsLabels_of_evenlyHidden`, `lead_eq_of_evenlyHidden`: **so the least layer for the seen pairs
  answers the hidden ones, and so does a layer of largest margin.**

A line has `500 / 97 = 5.2` hidden pairs in the mean, and with equal counts the squares would add up
to `7732`. The conditions speak of the counts and of nothing else. `Recorded` checks them for the
hidden pairs of the ten recorded runs. How likely a random draw meets them is not proved. Counted
outside Lean, 93,337 of 100,000 other seeds meet them, and so do 39 of the 42 seeds `0` to `9` and
`100` to `131` of the study: `107`, `110` and `117` do not, for the sum of the squares. The witnesses
of the theorems are in `RecordedRuns`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

/-- Weights near `1` on every line of one direction are steady. -/
lemma steady_of_lines {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]
    {weight : G × G → ℝ} {spread : ℝ} {direction : Fin 3}
    (near : ∀ line, ∑ pair ∈ onLine direction line, (weight pair - 1) ^ 2 ≤
      spread ^ 2 * Fintype.card G) : Steady spread fun x y => weight (x, y) := by
  fin_cases direction
  · exact .inr (.inr fun x =>
      (sum_onLine_zero (fun pair => (weight pair - 1) ^ 2) x).symm.trans_le (near x))
  · exact .inr (.inl fun y =>
      (sum_onLine_one (fun pair => (weight pair - 1) ^ 2) y).symm.trans_le (near y))
  · exact .inl fun z =>
      (sum_onLine_two (fun pair => (weight pair - 1) ^ 2) z).symm.trans_le (near z)

/-- The conditions on the counts of 500 hidden pairs modulo 97. -/
structure EvenlyHidden (seen : Finset (ZMod 97 × ZMod 97)) : Prop where
  /-- Five hundred pairs are hidden. -/
  count : #seenᶜ = 500
  /-- At most `14` of them are on each row, column and answer. -/
  most : ∀ direction line, #(hiddenOn seen direction line) ≤ 14
  /-- In one of the three directions there are at most `12` on each line. -/
  least : ∃ direction, ∀ line, #(hiddenOn seen direction line) ≤ 12
  /-- The squares of the `291` counts add up to at most `9381`. -/
  squares : ∑ direction, ∑ line, #(hiddenOn seen direction line) ^ 2 ≤ 9381

variable {seen : Finset (ZMod 97 × ZMod 97)}

/-- The irregularity of the counts, from the sum of their squares. -/
lemma irregularity_le (even : EvenlyHidden seen) : irregularity seen ≤ 1650 := by
  have squares : ∑ direction, ∑ line, (#(hiddenOn seen direction line) : ℝ) ^ 2 ≤ 9381 := by
    exact_mod_cast even.squares
  rw [irregularity_eq, even.count, ZMod.card]
  refine (sub_le_sub_right squares _).trans ?_
  norm_num

/-- The distances of the numbers of the lines from their means. -/
lemma deviations_le (even : EvenlyHidden seen) (nonempty : seen.Nonempty)
    {potential : Fin 3 → ZMod 97 → ℝ} (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) :
    deviations potential ≤ 613 / 1000 := by
  have irregular := irregularity_le even
  have bound := sqrt_deviations_le even.most nonempty solves
  rw [even.count, ZMod.card] at bound
  have root := Real.sq_sqrt (deviations_nonneg potential)
  have root_nonneg := Real.sqrt_nonneg (deviations potential)
  have irregular_nonneg : 0 ≤ irregularity seen :=
    sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have other_root := Real.sq_sqrt irregular_nonneg
  have other_nonneg := Real.sqrt_nonneg (irregularity seen)
  push_cast at bound
  generalize √(deviations potential) = size at *
  generalize √(irregularity seen) = spread at *
  have linear : 488345 * size ≤ 9409 * spread := by nlinarith
  have := pow_le_pow_left₀ (by positivity) linear 2
  nlinarith

/-- **The seen pairs carry balanced and steady weights when 500 pairs are evenly hidden.** -/
theorem exists_balanced_of_evenlyHidden (even : EvenlyHidden seen) :
    ∃ weight : ZMod 97 → ZMod 97 → ℝ, Balanced seen weight ∧
      (∀ x y, (x, y) ∈ seen → 0 < weight x y) ∧ Steady (4136 / 10000) weight := by
  have small : 5 * 14 < Fintype.card (ZMod 97) := by
    rw [ZMod.card]
    norm_num
  have fifth (direction : Fin 3) (line : ZMod 97) :
      5 * #(hiddenOn seen direction line) < Fintype.card (ZMod 97) :=
    (Nat.mul_le_mul_left 5 (even.most direction line)).trans_lt small
  obtain ⟨potential, solves⟩ := exists_solution fifth
  have nonempty := nonempty_of_few fifth
  obtain ⟨direction, least⟩ := even.least
  refine ⟨_, balanced_correctedWeight nonempty solves,
    fun x y mem => correctedWeight_pos even.most small solves mem,
    steady_of_lines (direction := direction) fun line => ?_⟩
  refine (sum_sq_line_le nonempty solves (solution_bounds even.most small solves direction line).1
    (least line) (by rw [ZMod.card]; norm_num) (deviations_le even nonempty solves)).trans ?_
  have root : √(2 * (12 : ℕ) * (613 / 1000)) ≤ 3836 / 1000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have root_nonneg := Real.sqrt_nonneg (2 * (12 : ℕ) * (613 / 1000))
  rw [ZMod.card]
  generalize √(2 * (12 : ℕ) * (613 / 1000)) = size at *
  have square : ((12 : ℕ) + size) ^ 2 ≤ (15836 / 1000) ^ 2 :=
    pow_le_pow_left₀ (by positivity) (by push_cast; linarith) 2
  rw [div_pow]
  push_cast at square ⊢
  linarith

variable {k : Type*} [Fintype k] {left right out : k → ZMod 97 → ℂ}

/-- **The least layer answers 500 evenly hidden pairs.** -/
theorem fitsLabels_of_evenlyHidden (even : EvenlyHidden seen) (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (97 : ℝ) ^ (3 / 2 : ℝ)) : FitsLabels left right out := by
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_evenlyHidden even
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact fitsLabels_of_least_cost balanced (by norm_num) (by norm_num) steady fits (count ▸ least)

/-- **A layer of largest margin leads by it on 500 evenly hidden pairs too.** -/
theorem lead_eq_of_evenlyHidden {margin : ℝ} (even : EvenlyHidden seen)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√97 * 96)) (x y : ZMod 97) {q : ZMod 97}
    (wrong : q ≠ x + y) : lead left right out x y q = margin := by
  obtain ⟨weight, balanced, positive, steady⟩ := exists_balanced_of_evenlyHidden even
  exact lead_eq_of_largest_margin balanced positive (by norm_num) (by norm_num) steady leads
    (largest.trans_eq (by rw [root_mul_card])) x y wrong

end Transformer.TwoBases.HiddenPairs
