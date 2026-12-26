module

public import Transformer.TwoBases.HiddenPairs.Clock
public import Transformer.TwoBases.HiddenPairs.Corrected

/-!
# At most a tenth of each row, column and answer hidden

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "there are `δ > 0` and
`p₀` such that the same holds for every prime `p ≥ p₀` and every hidden set with at most `δ p` pairs
in each row, each column and each answer." For product units and the least cost it holds with
`δ = 1/10` for every finite abelian group, so with `p₀ = 2`.

* `exists_balanced_of_few_hidden`: weights that are balanced, positive on the seen pairs, and steady
  with the spread `2/5`. The proof shows this along the answers, and one direction is enough.
* `fitsLabels_of_few_hidden`: **if at most a tenth of the pairs of each row, each column and each
  answer are hidden, the least layer for the seen pairs reproduces the labels of the hidden ones.**
* `le_cost_of_few_hidden`: its cost is `|G| ^ (3/2)`, as with every pair seen.

Modulo 97 that is up to `9` hidden pairs on a line, so any `9` of the `9409` pairs may be hidden
(`fitsLabels_of_nine_hidden`), and up to `873` in all if they are spread evenly. The recorded runs
hide `500` at random. These have `5.2` on a line in the mean, but on the fullest line of a direction
`10` to `14` for the seeds `0` to `9`, so this theorem does not cover them. `FiveHundred` and
`Recorded` cover these ten seeds.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- The squared distances from `1` on a line, from the bounds on the numbers of the lines. -/
lemma energy_bound {count hidden m : ℝ} (hidden_nonneg : 0 ≤ hidden)
    (few : 10 * hidden ≤ count) (m_le : m ≤ 1 / 7) :
    ((3 / 7 - 4 * m) * hidden + 2 * m * (3 / 7 - 2 * m) * (count - hidden)) + hidden ≤
      (2 / 5) ^ 2 * count := by
  have coefficient : 0 ≤ 10 / 7 - 34 / 7 * m + 4 * m ^ 2 := by nlinarith
  nlinarith [mul_nonneg coefficient (sub_nonneg.mpr few),
    mul_nonneg (show 0 ≤ count by linarith) (sq_nonneg (m - 13 / 252))]

/-- **Weights for a set with few hidden pairs on each line**: balanced, positive on the seen pairs,
and near `1` on every line of one direction. -/
theorem exists_balanced_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G) :
    ∃ weight : G → G → ℝ, Balanced seen weight ∧ (∀ x y, (x, y) ∈ seen → 0 < weight x y) ∧
      Steady (2 / 5) weight := by
  have card_pos : 0 < Fintype.card G := Fintype.card_pos
  have most (direction : Fin 3) (line : G) :
      #(hiddenOn seen direction line) ≤ Fintype.card G / 10 := by
    have := few direction line
    lia
  have fifth (direction : Fin 3) (line : G) :
      5 * #(hiddenOn seen direction line) < Fintype.card G := by
    have := few direction line
    lia
  obtain ⟨potential, solves⟩ := exists_solution fifth
  have nonempty := nonempty_of_few fifth
  have bounds (direction : Fin 3) (line : G) :
      0 ≤ potential direction line ∧ potential direction line ≤ 1 / 7 := by
    obtain ⟨low, high⟩ := solution_bounds most (by lia) solves direction line
    have tenth : (10 : ℝ) * (Fintype.card G / 10 : ℕ) ≤ Fintype.card G := by
      exact_mod_cast Nat.mul_div_le _ _
    have card_real : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr card_pos
    refine ⟨low, ?_⟩
    generalize ((Fintype.card G / 10 : ℕ) : ℝ) = tenth_part at high tenth
    refine le_of_mul_le_mul_left (high.trans ?_) (show 0 < Fintype.card G - 3 * tenth_part by linarith)
    linarith
  have m_le := (mean_bounds bounds 0).2
  refine ⟨_, balanced_correctedWeight nonempty solves,
    fun x y mem => correctedWeight_pos most (by lia) solves mem, .inl fun z => ?_⟩
  rw [← sum_onLine_two (fun pair => (correctedWeight seen potential pair - 1) ^ 2),
    sum_sq_correctedWeight]
  set m := mean potential 0 with m_eq
  have square (pair : G × G) : correction potential pair ^ 2 ≤
      (3 / 7 - 4 * m) * correction potential pair + 2 * m * (3 / 7 - 2 * m) := by
    have value := correction_eq_three nonempty solves pair
    rw [← m_eq] at value
    have above : 0 ≤ correction potential pair + 2 * m := by
      linarith [(bounds 0 (place 0 pair)).1, (bounds 1 (place 1 pair)).1,
        (bounds 2 (place 2 pair)).1]
    have below : 0 ≤ 3 / 7 - 2 * m - correction potential pair := by
      linarith [(bounds 0 (place 0 pair)).2, (bounds 1 (place 1 pair)).2,
        (bounds 2 (place 2 pair)).2]
    nlinarith [mul_nonneg above below]
  have count : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few 2 z
  have seen_count : (#{pair ∈ onLine 2 z | pair ∈ seen} : ℝ) =
      Fintype.card G - #(hiddenOn seen 2 z) := by
    rw [← card_seen_add_card_hidden seen 2 z]
    push_cast
    ring
  refine le_trans ?_ (energy_bound (Nat.cast_nonneg _) count m_le)
  have squares := sum_le_sum fun pair (_ : pair ∈ (onLine 2 z).filter (· ∈ seen)) => square pair
  rw [sum_add_distrib, ← mul_sum, sum_correction nonempty solves, sum_const, nsmul_eq_mul,
    seen_count] at squares
  linarith

variable {k : Type*} [Fintype k] {left right out : k → G → ℂ}

/-- **Few hidden pairs on each line cost nothing**: a layer that fits the seen pairs costs at least
`|G| ^ (3/2)`, as much as if every pair were seen. -/
theorem le_cost_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out) :
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) ≤ cost left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_few_hidden few
  le_cost_of_fitsSeen balanced (by norm_num) (by norm_num) steady fits

/-- **The least layer for the seen pairs answers the hidden ones, when at most a tenth of each row,
each column and each answer is hidden** (`experiments/hidden_pair_margin/README.md`, § *The theorem
to aim at*, for product units and the least cost, with `δ = 1/10`). -/
theorem fitsLabels_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) :
    FitsLabels left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_few_hidden few
  fitsLabels_of_least_cost balanced (by norm_num) (by norm_num) steady fits least

/-- With at most nine hidden pairs modulo 97 there are at most nine on each line. -/
lemma few_of_nine_hidden {seen : Finset (ZMod 97 × ZMod 97)} (nine : #seenᶜ ≤ 9)
    (direction : Fin 3) (line : ZMod 97) :
    10 * #(hiddenOn seen direction line) ≤ Fintype.card (ZMod 97) := by
  rw [ZMod.card]
  exact (Nat.mul_le_mul_left 10 ((card_hiddenOn_le seen direction line).trans nine)).trans
    (by norm_num)

/-- **Any nine of the 9409 pairs modulo 97 may be hidden.** -/
theorem fitsLabels_of_nine_hidden {seen : Finset (ZMod 97 × ZMod 97)}
    {left right out : k → ZMod 97 → ℂ} (nine : #seenᶜ ≤ 9) (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (97 : ℝ) ^ (3 / 2 : ℝ)) : FitsLabels left right out := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact fitsLabels_of_few_hidden (few_of_nine_hidden nine) fits (count ▸ least)

/-! The witness of the first two theorems: one pair of eleven is hidden on some lines, none on the
others. -/

lemma few_hidden_eleven (direction : Fin 3) (line : ZMod 11) :
    10 * #(hiddenOn {(0, 0)}ᶜ direction line) ≤ Fintype.card (ZMod 11) := by
  refine (Nat.mul_le_mul_left 10 (card_hiddenOn_le _ direction line)).trans ?_
  rw [compl_compl, card_singleton, ZMod.card]
  norm_num

example := exists_balanced_of_few_hidden few_hidden_eleven

example := le_cost_of_few_hidden few_hidden_eleven (fitsSeen_of_fitsLabels fitsLabels_clock _)

example := fitsLabels_of_few_hidden few_hidden_eleven (fitsSeen_of_fitsLabels fitsLabels_clock _)
  cost_clock.le

/-! The witness: the nine pairs `(0, 0), …, (8, 8)` are hidden. -/

example := fitsLabels_of_nine_hidden
  (seen := ((range 9).image fun n : ℕ => ((n : ZMod 97), (n : ZMod 97)))ᶜ)
  (by rw [compl_compl]; exact card_image_le) (fitsSeen_of_fitsLabels fitsLabels_clock _)
  (by simpa using (cost_clock (G := ZMod 97)).le)

end Transformer.TwoBases.HiddenPairs
