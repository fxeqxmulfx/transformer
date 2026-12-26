module

public import Transformer.TwoBases.TablePrice.Masks

/-!
# The flipped pairs of all shifts, counted by the kernel

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `Recorded.lean`.

* `pairFlips`: the ones of two masks less twice those they share, the answers at which the two
  differ. These are the flipped pairs of `Flips.lean` (`flips_eq`, `columnFlips_eq`).
* `tally`: one pass over the 97 masks at a shift, which puts the sum of the flips, the sum of their
  squares and what any is above `most` into one number (`tally_spec`).
* `isSpread_of_tally`: the tallies of the 96 shifts decide whether the hidden pairs are spread out.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

local instance neZero97' : NeZero 97 := ⟨by norm_num⟩

/-- The number of bits in which two masks differ. -/
def pairFlips (masks x other : ℕ) : ℕ :=
  Nat.sub (Nat.add (ones 97 (maskAt masks x)) (ones 97 (maskAt masks other)))
    (Nat.mul 2 (ones 97 (Nat.land (maskAt masks x) (maskAt masks other))))

lemma pairFlips_eq (masks x other : ℕ) :
    pairFlips masks x other = #{q : ZMod 97 | (maskAt masks x).testBit q.val ≠
      (maskAt masks other).testBit q.val} := by
  have shared : Nat.land (maskAt masks x) (maskAt masks other) < 2 ^ 97 :=
    Nat.and_lt_two_pow _ (maskAt_lt _ _)
  have counts : #{q : ZMod 97 | (maskAt masks x).testBit q.val} +
      #{q : ZMod 97 | (maskAt masks other).testBit q.val} =
        #{q : ZMod 97 | (maskAt masks x).testBit q.val ≠ (maskAt masks other).testBit q.val} +
          2 * #{q : ZMod 97 | (Nat.land (maskAt masks x) (maskAt masks other)).testBit q.val} := by
    simp only [card_filter, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun q _ => ?_
    have both : (Nat.land (maskAt masks x) (maskAt masks other)).testBit q.val =
        ((maskAt masks x).testBit q.val && (maskAt masks other).testBit q.val) :=
      Nat.testBit_and _ _ _
    rw [both]
    cases (maskAt masks x).testBit q.val <;> cases (maskAt masks other).testBit q.val <;> simp
  change ones 97 _ + ones 97 _ - 2 * ones 97 _ = _
  rw [ones_eq (maskAt_lt _ _), ones_eq (maskAt_lt _ _), ones_eq shared]
  omega

lemma pairFlips_le (masks x other : ℕ) : pairFlips masks x other ≤ 97 := by
  rw [pairFlips_eq]
  exact (card_le_univ _).trans_eq (ZMod.card 97)

/-- A number, its square and what it is above `most`, in one number. -/
def weighed (most value : ℕ) : ℕ :=
  Nat.add (Nat.add value (Nat.mul 1048576 (Nat.mul value value)))
    (Nat.mul 17592186044416 (Nat.sub value most))

/-- The flips between each mask and the one `offset` places on, tallied in one pass. -/
def tally (masks most offset : ℕ) : ℕ :=
  sumBelow (fun x => strict (weighed most)
    (strict (pairFlips masks x) (Nat.mod (Nat.add x offset) 97))) 97

/-- **What a tally says**: no number is above `most`, and it holds the sum and the sum of the
squares. -/
lemma tally_spec {masks most offset : ℕ} {value : ZMod 97 → ℕ}
    (value_eq : ∀ x : ZMod 97, value x = pairFlips masks x.val ((x.val + offset) % 97))
    (small : tally masks most offset < 17592186044416) :
    (∀ x, value x ≤ most) ∧ ∑ x, value x = tally masks most offset % 1048576 ∧
      ∑ x, value x ^ 2 = tally masks most offset / 1048576 := by
  have parts : tally masks most offset = ∑ x, value x + 1048576 * ∑ x, value x ^ 2 +
      17592186044416 * ∑ x, (value x - most) := by
    rw [tally, sumBelow_eq, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun x _ => ?_
    rw [strict_eq, strict_eq, value_eq, sq]
    rfl
  have total : ∑ x, value x ≤ 97 * 97 := by
    calc _ ≤ ∑ _x : ZMod 97, 97 := sum_le_sum fun x _ => by
          rw [value_eq]
          exact pairFlips_le _ _ _
      _ = _ := by rw [sum_const, card_univ, ZMod.card, smul_eq_mul]
  have none : ∑ x, (value x - most) = 0 := by omega
  refine ⟨fun x => ?_, by omega, by omega⟩
  exact Nat.sub_eq_zero_iff_le.mp ((sum_eq_zero_iff.mp none) x (mem_univ x))

variable {rows columns : ℕ}

/-- The masks of the `c` say the same as those of the `x`, bit by bit. -/
def masksAgree (rows columns : ℕ) : Bool :=
  allBelow (fun c => allBelow (fun x => (maskAt columns c).testBit ((x + c) % 97) ==
    (maskAt rows x).testBit ((x + c) % 97)) 97) 97

lemma masksAgree_apply (agree : masksAgree rows columns = true) (x c : ZMod 97) :
    (maskAt columns c.val).testBit (x + c).val = (maskAt rows x.val).testBit (x + c).val := by
  rw [ZMod.val_add]
  exact beq_iff_eq.mp (of_allBelow (of_allBelow agree c.val (ZMod.val_lt c)) x.val (ZMod.val_lt x))

/-- **The flipped pairs with one `x`.** -/
lemma flips_eq (shift x : ZMod 97) :
    flips (hiddenOf rows)ᶜ shift x = pairFlips rows x.val ((x.val + (97 - shift.val)) % 97) := by
  have moved : (x.val + (97 - shift.val)) % 97 = (x - shift).val := by
    rw [add_comm]
    exact (Fin.val_sub x shift).symm
  rw [moved, pairFlips_eq, flips]
  refine card_equiv (Equiv.addLeft x) fun c => ?_
  simp only [mem_filter, mem_univ, true_and, mem_seen, Equiv.coe_addLeft]
  rw [show x - shift + (c + shift) = x + c by abel]
  cases (maskAt rows x.val).testBit (x + c).val <;>
    cases (maskAt rows (x - shift).val).testBit (x + c).val <;> simp

/-- **The flipped pairs with one `c`.** -/
lemma columnFlips_eq (agree : masksAgree rows columns = true) (shift c : ZMod 97) :
    columnFlips (hiddenOf rows)ᶜ shift c =
      pairFlips columns c.val ((c.val + shift.val) % 97) := by
  rw [← ZMod.val_add, pairFlips_eq, columnFlips]
  refine card_equiv (Equiv.addRight c) fun x => ?_
  have there := masksAgree_apply agree (x - shift) (c + shift)
  rw [show x - shift + (c + shift) = x + c by abel] at there
  simp only [mem_filter, mem_univ, true_and, mem_seen, Equiv.coe_addRight,
    masksAgree_apply agree x c]
  rw [show x - shift + (c + shift) = x + c by abel, there]
  cases (maskAt rows x.val).testBit (x + c).val <;>
    cases (maskAt rows (x - shift).val).testBit (x + c).val <;> simp

/-- The conditions of `FlipsAreEven` on the tallies of the rows and of the columns. -/
def evenTallies (most limit row column : ℕ) : Bool :=
  Nat.ble (row + 1) 17592186044416 && Nat.ble (column + 1) 17592186044416 &&
    Nat.ble 9409 (97 * limit + 2 * (row % 1048576)) &&
    Nat.ble (4 * (97 * (row / 1048576))) (4 * (row % 1048576 * (row % 1048576)) +
      (97 * limit + 2 * (row % 1048576) - 9409) * (limit - 2 * most) * 97) &&
    Nat.ble (4 * (97 * (column / 1048576))) (4 * (row % 1048576 * (row % 1048576)) +
      (97 * limit + 2 * (row % 1048576) - 9409) * (limit - 2 * most) * 97)

/-- **The tallies of all shifts decide whether the hidden pairs are spread out.** -/
theorem isSpread_of_tally (agree : masksAgree rows columns = true) {most limit : ℕ}
    (small : 2 * most ≤ limit) (below : limit ≤ 97)
    (even : allBelow (fun shift => shift == 0 ||
      evenTallies most limit (tally rows most (97 - shift)) (tally columns most shift)) 97 = true) :
    IsSpread (hiddenOf rows)ᶜ limit := by
  refine isSpread_of_flips small (by rwa [ZMod.card]) fun shift nonzero => ?_
  have h := of_allBelow even shift.val (ZMod.val_lt shift)
  rw [Bool.or_eq_true, beq_iff_eq, or_iff_right ((ZMod.val_eq_zero shift).not.mpr nonzero)] at h
  simp only [evenTallies, Bool.and_eq_true, Nat.ble_eq, Nat.succ_le_iff] at h
  obtain ⟨⟨⟨⟨row_small, column_small⟩, many⟩, even_rows⟩, even_columns⟩ := h
  obtain ⟨row_le, row_sum, row_squares⟩ := tally_spec (fun x => flips_eq shift x) row_small
  obtain ⟨column_le, -, column_squares⟩ :=
    tally_spec (fun c => columnFlips_eq agree shift c) column_small
  rw [FlipsAreEven, row_sum, row_squares, column_squares, ZMod.card, sq (_ % _)]
  exact ⟨row_le, column_le, many, even_rows, even_columns⟩

end Transformer.TwoBases.TablePrice
