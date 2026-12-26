module

public import Transformer.TwoBases.TablePrice.Overlap
public import Transformer.TwoBases.TablePrice.PackedWaves

/-!
# Weights for a recorded split, in natural numbers

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
On a recorded split a hidden pair gets the weight `-9 / 20`, and the seen pairs get weights such
that those of each line, the pairs with one `x`, with one `c` or with one answer, sum to the same.
The weight of a seen pair is a sum of a number for its `x`, one for its `c` and one for its answer,
and six lists of 97 numbers hold them (`Lists`). `scripts/real_price_weights.rs` prints them. On the
ten splits the weights of the seen pairs run from `0.807` to `1.357`, and the kernel checks of them
only what the proofs need, that they are not negative and that none is further than `1.3731` from
the mean.

* `entry rows lists x c`: the weight of a pair and one more, in units of `1 / unit`.
* `Certified rows lists share`: what the kernel checks of the entries. The lines sum to the same,
  the weights are what they should be, and the bounds of `PackedPower.lean` and `PackedLags.lean`
  hold.
* `extraWeight`: how far a weight is below their mean `8684 / 9409`. It is balanced
  (`isBalanced_extraWeight`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- The numbers for the `x`, the `c` and the answers, 97 of 32 bits in each list: three lists for
the seen pairs and three for the hidden ones. -/
structure Lists where
  /-- For the `x` of a seen pair. -/
  seenRow : ℕ
  /-- For the `c` of a seen pair. -/
  seenColumn : ℕ
  /-- For the answer of a seen pair. -/
  seenAnswer : ℕ
  /-- For the `x` of a hidden pair. -/
  hiddenRow : ℕ
  /-- For the `c` of a hidden pair. -/
  hiddenColumn : ℕ
  /-- For the answer of a hidden pair. -/
  hiddenAnswer : ℕ

/-- Numbers of 32 bits, one after the other in one number. -/
def packedList (values : List ℕ) : ℕ := values.foldr (fun value rest => value + 2 ^ 32 * rest) 0

/-- The weight `1` in the units of the entries. -/
def unit : ℕ := 940900000

/-- The mean of the entries: `1 + 8684 / 9409` in their units. -/
def middle : ℕ := 1809300000

/-- One if the pair is hidden, and zero if it is seen. -/
def hiddenBit (rows x c : ℕ) : ℕ :=
  Nat.mod (Nat.div (maskAt rows x) (Nat.pow 2 (Nat.mod (Nat.add x c) 97))) 2

/-- **The weight of a pair and one more**, in units of `1 / unit`. -/
def entry (rows : ℕ) (lists : Lists) (x c : ℕ) : ℕ :=
  match hiddenBit rows x c with
  | 0 => Nat.add (Nat.add (digit lists.seenRow 32 x) (digit lists.seenColumn 32 c))
      (digit lists.seenAnswer 32 (Nat.mod (Nat.add x c) 97))
  | _ + 1 => Nat.add (Nat.add (digit lists.hiddenRow 32 x) (digit lists.hiddenColumn 32 c))
      (digit lists.hiddenAnswer 32 (Nat.mod (Nat.add x c) 97))

/-- The entries by `x` and the answer. -/
def answerEntry (rows : ℕ) (lists : Lists) (x answer : ℕ) : ℕ :=
  entry rows lists x (Nat.mod (Nat.add answer (Nat.sub 97 x)) 97)

/-- The entries by `c` and the answer. -/
def summandEntry (rows : ℕ) (lists : Lists) (c answer : ℕ) : ℕ :=
  entry rows lists (Nat.mod (Nat.add answer (Nat.sub 97 c)) 97) c

/-- The entries of each line sum to the same. -/
def linesEven (table : ℕ → ℕ → ℕ) : Bool :=
  allBelow (fun row => Nat.beq (sumBelow (table row) 97) 175502100000) 97

/-- The entry of a pair is the one asked for: `1` or more for a seen pair, `11 / 20` for a hidden
one, up to `1 / 50000`, and none is further than `1.3731` from the mean. -/
def entryFits (rows x c value : ℕ) : Bool :=
  Nat.ble (distance value middle) 1291949790 &&
    match hiddenBit rows x c with
    | 0 => Nat.ble unit value
    | _ + 1 => Nat.ble (distance value 517495000) 18818

/-- **What the kernel checks of the weights of a split.** The numbers are `7.67 · unit`,
`97 · (4.71 · unit) ^ 2`, `97 ^ 2 · middle ^ 2 - 10 · unit ^ 2`, and hundredths of `unit ^ 2`. -/
structure Certified (rows : ℕ) (lists : Lists) (share : ℕ) : Prop where
  /-- The pairs with one `x`. -/
  row_even : linesEven (entry rows lists) = true
  /-- The pairs with one `c`. -/
  column_even : linesEven (fun c x => entry rows lists x c) = true
  /-- The pairs with one answer. -/
  answer_even : linesEven (fun answer x => answerEntry rows lists x answer) = true
  /-- The entries. -/
  fits : allBelow (fun x => allBelow (fun c =>
    strictly (entryFits rows x c) (entry rows lists x c)) 97) 97 = true
  /-- The table by `x` and `c`. -/
  norm : Nat.ble (powerExcess (entry rows lists)) (97 * 7216703000 ^ 16) = true
  /-- The table by `x` and the answer. -/
  answer_norm : Nat.ble (powerExcess (answerEntry rows lists)) (97 * 7216703000 ^ 16) = true
  /-- The table by `c` and the answer. -/
  summand_norm : Nat.ble (powerExcess (summandEntry rows lists)) (97 * 7216703000 ^ 16) = true
  /-- The characters of `x`, for each `c`. -/
  wave : Nat.ble (waveTotal (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) (entry rows lists))
    (97 * 4431639000 ^ 2) = true
  /-- The characters of `c`, for each `x`. -/
  summand_wave : Nat.ble (waveTotal (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2)
    fun c x => entry rows lists x c) (97 * 4431639000 ^ 2) = true
  /-- The characters of `x`, for each answer. -/
  answer_wave : Nat.ble (waveTotal (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) (answerEntry rows lists))
    (97 * 4431639000 ^ 2) = true
  /-- What two `x` share. -/
  answer_share : overlapsBelow (share * (unit ^ 2 / 100))
    (fun x answer => distance (answerEntry rows lists x answer) middle) = true
  /-- What two `c` share. -/
  summand_share : overlapsBelow ((2560 - share) * (unit ^ 2 / 100))
    (fun c answer => distance (summandEntry rows lists c answer) middle) = true

variable {rows share : ℕ} {lists : Lists}

lemma hiddenBit_eq (pair : ZMod 97 × ZMod 97) :
    pair ∈ hiddenOf rows ↔ hiddenBit rows pair.1.val pair.2.val ≠ 0 := by
  have bit : hiddenBit rows pair.1.val pair.2.val =
      maskAt rows pair.1.val / 2 ^ (pair.1 + pair.2).val % 2 := by
    rw [ZMod.val_add]
    rfl
  rw [hiddenOf, mem_filter, and_iff_right (mem_univ _), bit, Nat.testBit_eq_decide_div_mod_eq,
    decide_eq_true_iff]
  omega

lemma entry_le (rows : ℕ) (lists : Lists) (x c : ℕ) : entry rows lists x c ≤ 2 ^ 34 := by
  have three : ∀ first second third place other last : ℕ,
      Nat.add (Nat.add (digit first 32 place) (digit second 32 other)) (digit third 32 last) ≤
        2 ^ 34 := fun first second third place other last => by
    have one := digit_lt first 32 place
    have two := digit_lt second 32 other
    have three := digit_lt third 32 last
    change digit first 32 place + digit second 32 other + digit third 32 last ≤ 2 ^ 34
    omega
  rw [entry]
  split <;> exact three _ _ _ _ _ _

lemma answerEntry_le (rows : ℕ) (lists : Lists) (x answer : ℕ) :
    answerEntry rows lists x answer ≤ 2 ^ 34 := entry_le rows lists x _

lemma summandEntry_le (rows : ℕ) (lists : Lists) (c answer : ℕ) :
    summandEntry rows lists c answer ≤ 2 ^ 34 := entry_le rows lists _ c

/-- How far the weight of a pair is below their mean. -/
noncomputable def extraWeight (rows : ℕ) (lists : Lists) (pair : ZMod 97 × ZMod 97) : ℝ :=
  ((middle : ℝ) - entry rows lists pair.1.val pair.2.val) / unit

lemma val_sub_eq (first second : ZMod 97) :
    (first - second).val = (first.val + (97 - second.val)) % 97 := by
  rw [add_comm]
  exact Fin.val_sub first second

/-- The entry of a pair, found by its `x` and its answer. -/
lemma answerEntry_eq (x answer : ZMod 97) :
    answerEntry rows lists x.val answer.val = entry rows lists x.val (answer - x).val := by
  rw [val_sub_eq]
  rfl

/-- The entry of a pair, found by its `c` and its answer. -/
lemma summandEntry_eq (c answer : ZMod 97) :
    summandEntry rows lists c.val answer.val = entry rows lists (answer - c).val c.val := by
  rw [val_sub_eq]
  rfl

/-- The entries of a line, over the remainders. -/
lemma sum_line {table : ℕ → ℕ → ℕ} (even : linesEven table = true) (row : ZMod 97) :
    ∑ place : ZMod 97, ((middle : ℝ) - table row.val place.val) / unit = 0 := by
  have h := Nat.eq_of_beq_eq_true (of_allBelow even row.val (ZMod.val_lt row))
  rw [sumBelow_eq] at h
  have cast : ∑ place : ZMod 97, (table row.val place.val : ℝ) = 97 * middle := by
    rw [← Nat.cast_sum, h, middle]
    norm_num
  rw [← sum_div, sum_sub_distrib, cast, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- **The extra weights are balanced.** -/
theorem isBalanced_extraWeight (certified : Certified rows lists share) :
    IsBalanced (extraWeight rows lists) := by
  refine ⟨fun c => sum_line certified.column_even c, fun x => sum_line certified.row_even x,
    fun answer => ?_⟩
  have h := sum_line certified.answer_even answer
  simp only [answerEntry_eq] at h
  exact h

end Transformer.TwoBases.TablePrice
