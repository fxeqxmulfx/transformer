module

public import Transformer.TwoBases.HiddenPairs.MarginClock

/-!
# The clock of largest margin, and few hidden pairs on each line

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units; see
`Margin` for its words and for what is different here.

* `lead_evenClock`, `cost_evenClock`: the clock with one unit for each character but the constant one
  leads by `1` at every pair and costs `√|G| (|G| - 1)`. So the bound of `margin_mul_le_cost` is the
  best one (`isLeast_cost_of_margin`), with every pair seen or with some hidden.
* `margin_mul_le_cost_of_few_hidden`, `lead_eq_of_few_hidden`: **if at most a tenth of the pairs of
  each row, each column and each answer are hidden, a layer of largest margin on the seen pairs has
  this margin on the hidden ones too.**
* `lead_pos_of_nine_hidden`: any nine of the `9409` pairs modulo 97 may be hidden.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What the clock writes when the unit of the constant character is left out: it moves no lead. -/
noncomputable def evenWrite (character : AddChar G ℂ) (z : G) : ℂ :=
  open Classical in if character = 0 then 0 else clockWrite character z

/-- **The clock without the constant character leads by `1` everywhere.** -/
theorem lead_evenClock (x y : G) {q : G} (wrong : q ≠ x + y) :
    lead (clockRead (G := G)) clockRead evenWrite x y q = 1 := by
  classical
  have scores (z : G) : unitScores (clockRead (G := G)) clockRead evenWrite x y z =
      (if z = x + y then 1 else 0) - (Fintype.card G : ℂ)⁻¹ := by
    rw [← fitsLabels_clock x y z, unitScores, unitScores,
      ← add_sum_erase univ _ (mem_univ (0 : AddChar G ℂ)),
      ← add_sum_erase univ (fun j => clockRead j x * clockRead j y * clockWrite j z)
        (mem_univ (0 : AddChar G ℂ)),
      sum_congr rfl fun character mem => by rw [evenWrite, ite_eq_right (ne_of_mem_erase mem)]]
    simp [evenWrite, clockRead, clockWrite]
  rw [lead, scores, scores]
  simp [wrong]

/-- The cost of `|G| - 1` units of the size `√|G|` each. -/
theorem cost_evenClock : cost (clockRead (G := G)) clockRead evenWrite =
    √(Fintype.card G) * (Fintype.card G - 1) := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root := Real.sq_sqrt card_pos.le
  have silent : size (evenWrite (0 : AddChar G ℂ)) = 0 := by simp [size, evenWrite]
  have unit (character : AddChar G ℂ) (mem : character ∈ univ.erase 0) :
      size (clockRead character) * size (clockRead character) * size (evenWrite character) =
        √(Fintype.card G) := by
    rw [show evenWrite character = clockWrite character from funext fun z => by
      rw [evenWrite, ite_eq_right (ne_of_mem_erase mem)], size_clockRead, size_clockWrite,
      ← sq, root, mul_inv_cancel_left₀ card_pos.ne']
  rw [cost, ← add_sum_erase univ _ (mem_univ (0 : AddChar G ℂ)), silent, mul_zero, zero_add,
    sum_congr rfl unit, sum_const, card_erase_of_mem (mem_univ _), card_univ, AddChar.card_eq,
    nsmul_eq_mul, Nat.cast_sub Fintype.card_pos, Nat.cast_one, mul_comm]

variable [DecidableEq G] {seen : Finset (G × G)}

/-- **`√|G| (|G| - 1)` is the least cost of a lead of `1` on the seen pairs**, whenever these carry
balanced and steady weights that are not negative. A lead of `margin` costs `margin` times as much,
for the scores and the cost scale alike with the functions `out`. -/
theorem isLeast_cost_of_margin {weight : G → G → ℝ} {spread : ℝ} (balanced : Balanced seen weight)
    (nonneg : ∀ x y, 0 ≤ weight x y) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight) :
    IsLeast {total | ∃ left right out : AddChar G ℂ → G → ℂ, (∀ x y, (x, y) ∈ seen →
      ∀ q, q ≠ x + y → 1 ≤ lead left right out x y q) ∧ cost left right out = total}
      (√(Fintype.card G) * (Fintype.card G - 1)) := by
  refine ⟨⟨clockRead, clockRead, evenWrite, fun x y _ q wrong => (lead_evenClock x y wrong).ge,
    cost_evenClock⟩, ?_⟩
  rintro total ⟨left, right, out, leads, rfl⟩
  exact (one_mul _).symm.trans_le
    (margin_mul_le_cost balanced nonneg spread_nonneg small steady leads)

section Few

variable {k : Type*} [Fintype k] {left right out : k → G → ℂ} {margin : ℝ}

/-- With few hidden pairs on each line a margin on the seen pairs costs as much as on all pairs. -/
theorem margin_mul_le_cost_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q) :
    margin * (√(Fintype.card G) * (Fintype.card G - 1)) ≤ cost left right out := by
  obtain ⟨weight, balanced, positive, steady⟩ := exists_balanced_of_few_hidden few
  refine margin_mul_le_cost balanced (fun x y => ?_) (by norm_num) (by norm_num) steady leads
  by_cases mem : (x, y) ∈ seen
  · exact (positive x y mem).le
  · rw [balanced.hidden x y mem]

/-- **The largest margin on the seen pairs is reached on the hidden ones too, when at most a tenth of
each row, each column and each answer is hidden** (`experiments/hidden_pair_margin/README.md`,
§ *The theorem to aim at*, for product units, with `δ = 1/10`). -/
theorem lead_eq_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√(Fintype.card G) * (Fintype.card G - 1)))
    (x y : G) {q : G} (wrong : q ≠ x + y) : lead left right out x y q = margin :=
  let ⟨_, balanced, positive, steady⟩ := exists_balanced_of_few_hidden few
  lead_eq_of_largest_margin balanced positive (by norm_num) (by norm_num) steady leads largest x y
    wrong

end Few

lemma root_mul_card : √(Fintype.card (ZMod 97)) * ((Fintype.card (ZMod 97) : ℝ) - 1) = √97 * 96 := by
  rw [ZMod.card]
  norm_num

/-- **Any nine of the 9409 pairs modulo 97 may be hidden**: at the largest margin, positive, every
question of every pair is answered right. -/
theorem lead_pos_of_nine_hidden {k : Type*} [Fintype k] {seen : Finset (ZMod 97 × ZMod 97)}
    {left right out : k → ZMod 97 → ℂ} {margin : ℝ} (positive : 0 < margin) (nine : #seenᶜ ≤ 9)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√97 * 96)) (x y : ZMod 97) {q : ZMod 97}
    (wrong : q ≠ x + y) : 0 < lead left right out x y q := by
  exact positive.trans_eq (lead_eq_of_few_hidden (few_of_nine_hidden nine) leads
    (largest.trans_eq (by rw [root_mul_card])) x y wrong).symm

/-! The witnesses: the even clock, with one pair of eleven or nine pairs modulo 97 hidden. -/

example := isLeast_cost_of_margin (G := ZMod 5) balanced_one (fun _ _ => zero_le_one) le_rfl
  (by norm_num) steady_one

example := margin_mul_le_cost (G := ZMod 5) balanced_one (fun _ _ => zero_le_one) le_rfl
  (by norm_num) steady_one fun x y _ _ wrong => (lead_evenClock x y wrong).ge

example (x y q : ZMod 5) (wrong : q ≠ x + y) := lead_eq_of_largest_margin (G := ZMod 5)
  balanced_one (fun _ _ _ => zero_lt_one) le_rfl (by norm_num) steady_one
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge) (by rw [cost_evenClock, one_mul]) x y wrong

example := margin_mul_le_cost_of_few_hidden few_hidden_eleven
  fun x y _ _ wrong => (lead_evenClock x y wrong).ge

example (x y q : ZMod 11) (wrong : q ≠ x + y) := lead_eq_of_few_hidden few_hidden_eleven
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge) (by rw [cost_evenClock, one_mul]) x y wrong

example (x y q : ZMod 97) (wrong : q ≠ x + y) := lead_pos_of_nine_hidden one_pos (seen :=
    ((range 9).image fun n : ℕ => ((n : ZMod 97), (n : ZMod 97)))ᶜ)
  (by rw [compl_compl]; exact card_image_le) (fun x y _ _ wrong => (lead_evenClock x y wrong).ge)
  (by rw [cost_evenClock]; norm_num [ZMod.card]) x y wrong

end Transformer.TwoBases.HiddenPairs
