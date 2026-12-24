module

public import Mathlib.Data.ZMod.Basic
public import Transformer.CapriMilli.V3.ExistsSpread

/-!
# Weights that answer: letters for the residues, and the named channels

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the same normalized rows
of the table look a token up and read the answer off. For the existence of right weights
(`Exists.lean`) each residue `x` gets a letter, a signed unit vector: the residues `0, …, 48` get
`e_x` and the residues `49, …, 96` get `-e_(x - 49)`. Forty-nine channels are enough, and the
product of two different letters is at most `0` (`sum_code_mul_le`).

Besides the letters the construction uses five channels, the `Slot`s.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (meanSquare)

/-- The letter of a residue. -/
def code (residue : ZMod 97) : Fin 49 → ℝ :=
  Pi.single ⟨residue.val % 49, Nat.mod_lt _ (by decide)⟩ (if residue.val < 49 then 1 else -1)

/-- A letter has length `1`. -/
theorem sum_code_mul_self (residue : ZMod 97) :
    ∑ index, code residue index * code residue index = 1 := by
  rw [Finset.sum_eq_single ⟨residue.val % 49, Nat.mod_lt _ (by decide)⟩
    (fun other _ distinct => by rw [code, Pi.single_eq_of_ne distinct, zero_mul]) (by simp),
    code, Pi.single_eq_same]
  split_ifs <;> norm_num

/-- **Different residues have letters whose product is at most `0`.** -/
theorem sum_code_mul_le {first second : ZMod 97} (distinct : first ≠ second) :
    ∑ index, code first index * code second index ≤ 0 := by
  rw [Finset.sum_eq_single ⟨first.val % 49, Nat.mod_lt _ (by decide)⟩
    (fun other _ away => by rw [code, Pi.single_eq_of_ne away, zero_mul]) (by simp),
    code, code, Pi.single_eq_same, Pi.single_apply]
  have first_lt := ZMod.val_lt first
  have second_lt := ZMod.val_lt second
  have values : first.val ≠ second.val := fun same => distinct (ZMod.val_injective 97 same)
  simp only [Fin.mk.injEq]
  split_ifs <;> first | omega | norm_num

/-- The channels that are not letters. -/
inductive Slot
  /-- Holds `1` in every row. -/
  | constant
  /-- The logarithm of the token. -/
  | exponent
  /-- The token as a number. -/
  | summand
  /-- What the attention of block `0` writes. -/
  | difference
  /-- The quotient `a / b` as a number. -/
  | quotient
  deriving DecidableEq, Fintype

/-- The channels of the letters, and the slots. -/
abbrev Place := Fin 49 ⊕ Slot

theorem card_place : Fintype.card Place = 54 := by
  rw [Fintype.card_sum, Fintype.card_fin]
  rfl

theorem sum_place (values : Place → ℝ) : ∑ place, values place =
    ∑ index, values (.inl index) + (values (.inr .constant) + values (.inr .exponent) +
      values (.inr .summand) + values (.inr .difference) + values (.inr .quotient)) := by
  rw [Fintype.sum_sum_type]
  have slots : (Finset.univ : Finset Slot) =
      {.constant, .exponent, .summand, .difference, .quotient} := by decide
  rw [slots]
  simp [add_assoc]

/-- A multiple of a letter, with nothing in the slots. -/
def letters (size : ℝ) (residue : ZMod 97) : Place → ℝ :=
  Sum.elim (fun index => size * code residue index) 0

@[simp] theorem letters_inl (size : ℝ) (residue : ZMod 97) (index : Fin 49) :
    letters size residue (.inl index) = size * code residue index := rfl

@[simp] theorem letters_inr (size : ℝ) (residue : ZMod 97) (slot : Slot) :
    letters size residue (.inr slot) = 0 := rfl

theorem sum_sq_letters (size : ℝ) (residue : ZMod 97) :
    ∑ index, (size * code residue index) ^ 2 = size ^ 2 := by
  simp only [mul_pow, ← Finset.mul_sum, pow_two (code residue _), sum_code_mul_self, mul_one]

theorem meanSquare_letters {index : Type*} [Fintype index] (channels : Place ↪ index) (size : ℝ)
    (residue : ZMod 97) : meanSquare (spread channels (letters size residue)) =
      size ^ 2 / Fintype.card index := by
  rw [meanSquare_spread, sum_place]
  simp [sum_sq_letters]

/-! The witness: the letters of `1` and `50` are opposite. -/

example : ∑ index, code 1 index * code 50 index ≤ 0 := sum_code_mul_le (by decide)

end Transformer.CapriMilli.V3
