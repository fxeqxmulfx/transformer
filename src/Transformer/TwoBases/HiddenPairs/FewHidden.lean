module

public import Transformer.TwoBases.HiddenPairs.Clock
public import Transformer.TwoBases.HiddenPairs.Solution

/-!
# At most a tenth of each row, column and answer hidden

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "there are `δ > 0` and
`p₀` such that the same holds for every prime `p ≥ p₀` and every hidden set with at most `δ p` pairs
in each row, each column and each answer." For product units and the least cost it holds with
`δ = 1/10` for every finite abelian group, so with `p₀ = 2`.

* `exists_balanced_of_few_hidden`: weights that are balanced, positive on the seen pairs, and steady
  with the spread `2/5` in all three directions.
* `fitsLabels_of_few_hidden`: **if at most a tenth of the pairs of each row, each column and each
  answer are hidden, the least layer for the seen pairs reproduces the labels of the hidden ones.**
* `le_cost_of_few_hidden`: its cost is `|G| ^ (3/2)`, as with every pair seen.

Modulo 97 that is up to `9` hidden pairs on a line, so any `9` of the `9409` pairs may be hidden
(`fitsLabels_of_nine_hidden`), and up to `873` in all if they are spread evenly. The recorded runs
hide `500` at random. These have `5.2` on a line in the mean, but `9` to `16` on the fullest line of a
direction, so this theorem does not cover them. `fitsLabels_of_least_cost` does, with weights
computed for the given set; see `README.md` of `experiments/hidden_pair_margin`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- What a seen pair gets for the hidden pairs on its lines. -/
noncomputable def correction (potential : Fin 3 → G → ℝ) (pair : G × G) : ℝ :=
  together potential pair + mean potential 0

/-- The weight of a pair: `0` when it is hidden, and `1` with the correction when it is seen. -/
noncomputable def correctedWeight (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ)
    (pair : G × G) : ℝ :=
  if pair ∈ seen then 1 + correction potential pair else 0

/-- The squared distances from `1` on a line, from the bounds on the numbers of the lines. -/
lemma energy_bound {count hidden m : ℝ} (hidden_nonneg : 0 ≤ hidden)
    (few : 10 * hidden ≤ count) (m_le : m ≤ 1 / 7) :
    hidden + ((3 / 7 - 4 * m) * hidden + 2 * m * (3 / 7 - 2 * m) * (count - hidden)) ≤
      (2 / 5) ^ 2 * count := by
  have coefficient : 0 ≤ 10 / 7 - 34 / 7 * m + 4 * m ^ 2 := by nlinarith
  nlinarith [mul_nonneg coefficient (sub_nonneg.mpr few),
    mul_nonneg (show 0 ≤ count by linarith) (sq_nonneg (m - 13 / 252))]

/-- **Weights for a set with few hidden pairs on each line**: balanced, positive on the seen pairs,
and near `1` on every line. -/
theorem exists_balanced_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G) :
    ∃ weight : G → G → ℝ, Balanced seen weight ∧ (∀ x y, (x, y) ∈ seen → 0 < weight x y) ∧
      Steady (2 / 5) weight := by
  obtain ⟨potential, solves⟩ := exists_solution few
  have card_pos : 0 < Fintype.card G := Fintype.card_pos
  have card_real : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr card_pos
  have parts (direction : Fin 3) (line : G) :
      #{pair ∈ onLine direction line | pair ∈ seen} + #(hiddenOn seen direction line) =
        Fintype.card G := by
    rw [hiddenOn, card_filter_add_card_filter_not, card_onLine]
  have nonempty : seen.Nonempty := by
    have some_seen : 0 < #{pair ∈ onLine 0 (0 : G) | pair ∈ seen} := by
      have := parts 0 0
      have := few 0 0
      lia
    obtain ⟨pair, mem⟩ := Finset.card_pos.mp some_seen
    exact ⟨pair, (mem_filter.mp mem).2⟩
  have bounds := solution_bounds few solves
  have means := fun direction => mean_eq nonempty solves direction 0
  set m := mean potential 0 with m_eq
  have m_nonneg : 0 ≤ m := div_nonneg (sum_nonneg fun l _ => (bounds 0 l).1) card_real.le
  have m_le : m ≤ 1 / 7 := by
    rw [m_eq, mean, div_le_iff₀ card_real]
    simpa [mul_comm] using sum_le_card_nsmul univ _ (1 / 7 : ℝ) fun l _ => (bounds 0 l).2
  have value (pair : G × G) : correction potential pair = potential 0 (place 0 pair) +
      potential 1 (place 1 pair) + potential 2 (place 2 pair) - 2 * m := by
    rw [correction, together, Fin.sum_univ_three, means 1, means 2, ← m_eq]
    ring
  have correction_ge (pair : G × G) : -(2 * m) ≤ correction potential pair := by
    linarith [value pair, (bounds 0 (place 0 pair)).1, (bounds 1 (place 1 pair)).1,
      (bounds 2 (place 2 pair)).1]
  have correction_le (pair : G × G) : correction potential pair ≤ 3 / 7 - 2 * m := by
    linarith [value pair, (bounds 0 (place 0 pair)).2, (bounds 1 (place 1 pair)).2,
      (bounds 2 (place 2 pair)).2]
  have on_seen (direction : Fin 3) (line : G) :
      ∑ pair ∈ onLine direction line with pair ∈ seen, correction potential pair =
        #(hiddenOn seen direction line) := by
    rw [← solves, system]
    refine sum_congr rfl fun pair mem => ?_
    rw [correction, ← m_eq, ← means direction, ← potential_add_others,
      mem_onLine.mp (mem_filter.mp mem).1]
  have split (function : ℝ → ℝ) (direction : Fin 3) (line : G) :
      ∑ pair ∈ onLine direction line, function (correctedWeight seen potential pair) =
        ∑ pair ∈ onLine direction line with pair ∈ seen, function (1 + correction potential pair) +
          #(hiddenOn seen direction line) * function 0 := by
    rw [← sum_filter_add_sum_filter_not _ (· ∈ seen), hiddenOn, ← nsmul_eq_mul, ← sum_const]
    congr 1 <;> refine sum_congr rfl fun pair mem => ?_
    · rw [correctedWeight, ite_eq_left (mem_filter.mp mem).2]
    · rw [correctedWeight, ite_eq_right (mem_filter.mp mem).2]
  have balanced : Balanced seen fun x y => correctedWeight seen potential (x, y) := by
    refine balanced_of_lines (fun pair outside => by rw [correctedWeight, ite_eq_right outside])
      fun direction line => ?_
    have total := split id direction line
    simp only [id, mul_zero, add_zero, sum_add_distrib, on_seen, sum_const, nsmul_eq_mul,
      mul_one] at total
    rw [total]
    exact_mod_cast parts direction line
  refine ⟨_, balanced, fun x y mem => ?_, .inl fun z => ?_⟩
  · rw [correctedWeight, ite_eq_left mem]
    linarith [correction_ge (x, y)]
  · rw [← sum_onLine_two (fun pair => (correctedWeight seen potential pair - 1) ^ 2),
      split fun weight => (weight - 1) ^ 2]
    have square (pair : G × G) : (1 + correction potential pair - 1) ^ 2 ≤
        (3 / 7 - 4 * m) * correction potential pair + 2 * m * (3 / 7 - 2 * m) := by
      nlinarith [mul_nonneg (sub_nonneg.mpr (correction_ge pair))
        (sub_nonneg.mpr (correction_le pair))]
    have count : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few 2 z
    have seen_count : (#{pair ∈ onLine 2 z | pair ∈ seen} : ℝ) =
        Fintype.card G - #(hiddenOn seen 2 z) := by
      rw [← parts 2 z]
      push_cast
      ring
    refine le_trans ?_ (energy_bound (Nat.cast_nonneg _) count m_le)
    have squares := sum_le_sum fun pair (_ : pair ∈ (onLine 2 z).filter (· ∈ seen)) => square pair
    rw [sum_add_distrib, ← mul_sum, on_seen, sum_const, nsmul_eq_mul, seen_count] at squares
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
