module

public import Transformer.Grokking.FlatSpectrum.TablePart.E6Shuffle
public import Transformer.TwoBases.HiddenPairs.FiveHundred

/-!
# The conditions of five hundred hidden pairs, counted in a mask

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. A set of
hidden pairs modulo 97 is one number: its bit `97 x + c` says that the pair `(x, c)` is hidden. The
kernel computes with such a number quickly, and with a set of pairs slowly.

`EvenMask` are the conditions of `EvenlyHidden` for the counts of a mask, and `evenlyHidden_of_mask`
says that they are the conditions for the set. `Recorded` has the masks of the recorded runs.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

/-- The sum of the first values of a function, with every partial sum computed before the next. -/
def sumBelow (function : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | count + 1 => strict (sumBelow function count) fun sum => sum + function count

lemma sumBelow_eq (function : ℕ → ℕ) (count : ℕ) :
    sumBelow function count = ∑ index ∈ range count, function index := by
  induction count with
  | zero => rfl
  | succ count ih => rw [sumBelow, strict_eq, ih, sum_range_succ]

/-- The place of pair number `index` on a line of a direction, as the bit `97 x + c`. -/
def bitOnLine (direction : Fin 3) (line index : ℕ) : ℕ :=
  match direction with
  | 0 => 97 * line + index
  | 1 => 97 * index + line
  | 2 => 97 * index + (line + (97 - index)) % 97

/-- The number of hidden pairs on a line, counted in the mask. -/
def countOnLine (mask : ℕ) (direction : Fin 3) (line : ℕ) : ℕ :=
  sumBelow (fun index => (mask >>> bitOnLine direction line index) % 2) 97

/-- The conditions of `EvenlyHidden`, for the counts of a mask. -/
def EvenMask (mask : ℕ) : Prop :=
  sumBelow (countOnLine mask 0) 97 = 500 ∧
  (∀ direction, ∀ line < 97, countOnLine mask direction line ≤ 14) ∧
  (∃ direction, ∀ line < 97, countOnLine mask direction line ≤ 12) ∧
  ∑ direction, sumBelow (fun line => strict (countOnLine mask direction line) (· ^ 2)) 97 ≤ 9381

instance (mask : ℕ) : Decidable (EvenMask mask) := by
  unfold EvenMask
  infer_instance

/-- A bit as a number. -/
lemma shiftRight_mod_two (mask place : ℕ) :
    (mask >>> place) % 2 = if mask.testBit place = true then 1 else 0 := by
  rw [Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
  cases mask.testBit place <;> rfl

lemma sum_residues (function : ℕ → ℕ) :
    ∑ residue : ZMod 97, function residue.val = sumBelow function 97 :=
  (Fin.sum_univ_eq_sum_range function 97).trans (sumBelow_eq function 97).symm

lemma val_sub_eq (line index : ZMod 97) :
    (line - index).val = (line.val + (97 - index.val)) % 97 := by
  have same : ((line.val + (97 - index.val) : ℕ) : ZMod 97) = line - index := by
    rw [Nat.cast_add, Nat.cast_sub (ZMod.val_lt index).le, ZMod.natCast_zmod_val,
      ZMod.natCast_zmod_val, ZMod.natCast_self, zero_sub, sub_eq_add_neg]
  rw [← same, ZMod.val_natCast]

variable {seen : Finset (ZMod 97 × ZMod 97)} {mask : ℕ}

/-- The mask counts the hidden pairs of a line. -/
lemma card_hiddenOn_eq (masked : ∀ pair, pair ∉ seen ↔
      mask.testBit (97 * pair.1.val + pair.2.val) = true) (direction : Fin 3) (line : ZMod 97) :
    #(hiddenOn seen direction line) = countOnLine mask direction line.val := by
  rw [hiddenOn, card_filter, countOnLine, ← sum_residues]
  simp only [masked, shiftRight_mod_two]
  match direction with
  | 0 => exact sum_onLine_zero _ line
  | 1 => exact sum_onLine_one _ line
  | 2 =>
    refine (sum_onLine_two _ line).trans (sum_congr rfl fun index _ => ?_)
    rw [val_sub_eq]
    rfl

/-- **The conditions on the counts, read from the mask.** -/
theorem evenlyHidden_of_mask (masked : ∀ pair, pair ∉ seen ↔
      mask.testBit (97 * pair.1.val + pair.2.val) = true) (even : EvenMask mask) :
    EvenlyHidden seen := by
  obtain ⟨count, most, ⟨direction, least⟩, squares⟩ := even
  have counts := card_hiddenOn_eq masked
  refine ⟨?_, fun direction line => ?_, ⟨direction, fun line => ?_⟩, ?_⟩
  · rw [← sum_card_hiddenOn seen 0, ← count, ← sum_residues]
    exact sum_congr rfl fun line _ => counts 0 line
  · exact (counts direction line).trans_le (most direction _ (ZMod.val_lt line))
  · exact (counts direction line).trans_le (least _ (ZMod.val_lt line))
  · refine le_of_eq_of_le (sum_congr rfl fun direction _ => ?_) squares
    rw [← sum_residues]
    exact sum_congr rfl fun line _ => by rw [counts, strict_eq]

end Transformer.TwoBases.HiddenPairs
