module

public import Transformer.TwoBases.HiddenPairs.DecayExcess
public import Transformer.TwoBases.HiddenPairs.FewReadable

/-!
# The layer of least weight decay answers a few hidden pairs

Source: the hidden pairs of `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden
pairs*, and the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. `Least` and `NearFewHidden` count the product of the three sizes of a unit. Here the
size is the ordinary one, the sum of the squares of all weights, for the same layer and its cost.

Let a layer with any number of units fit the seen pairs, with a weight decay of at most `3 |G| ^ (4/3)`,
that of the clock. A layer of least weight decay is one of these when it has at least `|G|` units
(`weightDecay_le_of_least`).

* `norm_error_le_of_few_hidden_of_squares`: with at most a tenth of each row, column and answer hidden,
  and `h` pairs in all, its error at every hidden pair is at most `48 h² / |G| ^ (3/2)`.
* `lead_pos_of_few_hidden_of_squares`: **so with `96 h² < |G| ^ (3/2)` it answers every pair right.**
* `lead_pos_of_seven_hidden`: modulo 97 **any seven pairs may be hidden**.
* `lead_pos_of_twenty_hidden`: or twenty, if at most three are on each row, column and answer.

**What it promises.** For the ordinary weight decay too, right answers on the seen pairs and a small size
are enough for some hidden pairs, and nothing of these has to be told. **What it does not.** The number of
pairs is far below the `500` that the runs hide: the bound allows a multiple of `|G| ^ (3/4)` pairs, a
share that goes to zero. `DecayLeast` has more, by another way: with at most a tenth of each line hidden, and
for the `500` recorded pairs (`DecayLeastSets`), such a layer reproduces the labels of all pairs exactly, and
no layer that fits the seen pairs has less weight decay. So the three theorems on right answers here follow
from `fitsLabels_of_few_hidden_of_weightDecay`. It does not say that training gets there, and
the units are product units with complex weights that are given `a / b`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

section General

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {k : Type*} [Fintype k] {left right out : k → G → ℂ} {pair : G × G}

/-- A layer of least weight decay among those of its width that fit the seen pairs has at most that of
the clock, when it has at least `|G|` units. -/
theorem weightDecay_le_of_least (width : Fintype.card G ≤ Fintype.card k)
    (least : ∀ left' right' out' : k → G → ℂ, FitsSeen seen left' right' out' →
      weightDecay left right out ≤ weightDecay left' right' out') :
    weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) := by
  obtain ⟨left', right', out', fits, attained⟩ := exists_least_decay width
  exact (least left' right' out' (fitsSeen_of_fitsLabels fits seen)).trans_eq attained

/-- The error at a readable hidden pair, for a layer with no more weight decay than the clock. -/
theorem norm_error_le_of_readable_of_squares {factor : ℝ} (factor_pos : 0 < factor)
    (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G) (outside : pair ∉ seen)
    (readable : Readable seen pair factor) (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤
      factor * ((#seenᶜ : ℝ) ^ 2 / (5 * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ))) := by
  refine (norm_error_le_of_readable factor_pos outside readable fits candidate).trans ?_
  exact mul_le_mul_of_nonneg_left (by linarith [cost_le_of_decay few fits decay]) factor_pos.le

/-- **With little weight decay the hidden pairs are nearly right**, with at most a tenth of each line
hidden and `#seenᶜ` pairs in all. -/
theorem norm_error_le_of_few_hidden_of_squares
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (outside : pair ∉ seen) (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤
      48 * (#seenᶜ : ℝ) ^ 2 / (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have power_pos : 0 < (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) := Real.rpow_pos_of_pos card_pos _
  refine (norm_error_le_of_readable_of_squares (by norm_num) (few 2) outside
    (readable_of_few_hidden few outside) fits decay candidate).trans_eq ?_
  field_simp
  ring

omit [Fintype G] in
/-- At a seen pair the right answer leads by `1`. -/
lemma lead_pos_of_seen (fits : FitsSeen seen left right out) {x y candidate : G}
    (mem : (x, y) ∈ seen) (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  rw [lead, fits x y mem, fits x y mem]
  simp [wrong]

/-- **A layer with no more weight decay than the clock answers every hidden pair right**, with at most a
tenth of each row, column and answer hidden and `h` pairs in all, `96 h² < |G| ^ (3/2)`. -/
theorem lead_pos_of_few_hidden_of_squares
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (total : 96 * (#seenᶜ : ℝ) ^ 2 < (Fintype.card G : ℝ) ^ (3 / 2 : ℝ))
    (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) (x y : G)
    {candidate : G} (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  by_cases mem : (x, y) ∈ seen
  · exact lead_pos_of_seen fits mem wrong
  refine lead_pos_of_norm_error_lt (fun candidate => (norm_error_le_of_few_hidden_of_squares few
    (pair := (x, y)) mem fits decay candidate).trans_lt ?_) wrong
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  rw [div_lt_iff₀ (Real.rpow_pos_of_pos card_pos _)]
  linarith

end General

section NinetySeven

variable {seen : Finset (ZMod 97 × ZMod 97)} {k : Type*} [Fintype k]
  {left right out : k → ZMod 97 → ℂ}

/-- Modulo 97 the excess of the cost over the clock is at most `h² / 4775`. -/
lemma excess_ninetySeven {count bound : ℝ} (few : count ≤ bound) (count_nonneg : 0 ≤ count) :
    count ^ 2 / (5 * (Fintype.card (ZMod 97) : ℝ) ^ (3 / 2 : ℝ)) ≤ bound ^ 2 / 4775 := by
  have root : (98488 / 10000 : ℝ) ≤ √97 := Real.le_sqrt_of_sq_le (by norm_num)
  have power : (955 : ℝ) ≤ (Fintype.card (ZMod 97) : ℝ) ^ (3 / 2 : ℝ) := by
    rw [card_rpow_three_halves, ZMod.card, Nat.cast_ofNat]
    linarith
  have squares := pow_le_pow_left₀ count_nonneg few 2
  exact div_le_div₀ (sq_nonneg _) squares (by norm_num) (by linarith)

/-- **Any seven pairs modulo 97 may be hidden**: a layer that fits the other `9402` with no more weight
decay than the clock, `3 · 97 ^ (4/3)`, answers all pairs right. -/
theorem lead_pos_of_seven_hidden (seven : #seenᶜ ≤ 7) (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ)) (x y : ZMod 97)
    {candidate : ZMod 97} (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  by_cases mem : (x, y) ∈ seen
  · exact lead_pos_of_seen fits mem wrong
  have few (direction : Fin 3) (line : ZMod 97) : #(hiddenOn seen direction line) ≤ 7 :=
    (card_hiddenOn_le seen direction line).trans seven
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  refine lead_pos_of_norm_error_lt (fun candidate => (norm_error_le_of_readable_of_squares
    (by norm_num) (fun z => ?_) (pair := (x, y)) mem (readable_of_seven few mem) fits (count ▸ decay)
    candidate).trans_lt ?_) wrong
  · rw [ZMod.card]
    exact (Nat.mul_le_mul_left 10 (few 2 z)).trans (by norm_num)
  · have small := excess_ninetySeven (Nat.cast_le (α := ℝ).mpr seven) (Nat.cast_nonneg _)
    push_cast at small
    linarith

/-- **Twenty pairs modulo 97 may be hidden, with at most three on each row, column and answer**: a layer
that fits the others with no more weight decay than the clock answers all pairs right. -/
theorem lead_pos_of_twenty_hidden (few : ∀ direction line, #(hiddenOn seen direction line) ≤ 3)
    (twenty : #seenᶜ ≤ 20) (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ)) (x y : ZMod 97)
    {candidate : ZMod 97} (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  by_cases mem : (x, y) ∈ seen
  · exact lead_pos_of_seen fits mem wrong
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  refine lead_pos_of_norm_error_lt (fun candidate => (norm_error_le_of_readable_of_squares
    (by norm_num) (fun z => ?_) (pair := (x, y)) mem (readable_of_three few mem) fits (count ▸ decay)
    candidate).trans_lt ?_) wrong
  · rw [ZMod.card]
    exact (Nat.mul_le_mul_left 10 (few 2 z)).trans (by norm_num)
  · have small := excess_ninetySeven (Nat.cast_le (α := ℝ).mpr twenty) (Nat.cast_nonneg _)
    push_cast at small
    linarith

end NinetySeven

end Transformer.TwoBases.HiddenPairs
