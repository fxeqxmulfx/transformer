module

public import Transformer.TwoBases.TablePrice.EvenTable

/-!
# When the hidden pairs are spread out: a condition on counts

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. At a shift, a pair `(x, c)` is
*flipped* if one of it and `(x - shift, c + shift)`, the pair with the same answer, is hidden and
the other seen. The product of their weights is then `-1`, and it is `1` at every other pair.

* `flips`, `columnFlips`: the numbers of flipped pairs with one `x` and with one `c`.
* `isSpread_of_flips`: the hidden pairs are spread out (`IsSpread`) if at every shift there are
  enough flipped pairs and nearly as many with each `x` and each `c` (`FlipsAreEven`).

These are finitely many counts, and for the recorded splits of the experiment the kernel makes them
(`Masks.lean`, `Tally.lean`, `Splits.lean`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The number of flipped pairs with one `x`: one of `(x, c)` and `(x - shift, c + shift)`, which
have the same answer, is seen and the other hidden. -/
def flips (seen : Finset (G × G)) (shift x : G) : ℕ :=
  #{c | ¬ ((x, c) ∈ seen ↔ (x - shift, c + shift) ∈ seen)}

/-- The number of flipped pairs with one `c`. -/
def columnFlips (seen : Finset (G × G)) (shift c : G) : ℕ :=
  #{x | ¬ ((x, c) ∈ seen ↔ (x - shift, c + shift) ∈ seen)}

/-- The counts at one shift that make the hidden pairs spread out: at most `most` flipped pairs with
one `x` or one `c`, enough flipped pairs in all, and nearly as many with each `x` and each `c`. -/
def FlipsAreEven (seen : Finset (G × G)) (most limit : ℕ) (shift : G) : Prop :=
  (∀ x, flips seen shift x ≤ most) ∧ (∀ c, columnFlips seen shift c ≤ most) ∧
    Fintype.card G ^ 2 ≤ Fintype.card G * limit + 2 * ∑ x, flips seen shift x ∧
    4 * (Fintype.card G * ∑ x, flips seen shift x ^ 2) ≤ 4 * (∑ x, flips seen shift x) ^ 2 +
      (Fintype.card G * limit + 2 * ∑ x, flips seen shift x - Fintype.card G ^ 2) *
        (limit - 2 * most) * Fintype.card G ∧
    4 * (Fintype.card G * ∑ c, columnFlips seen shift c ^ 2) ≤
      4 * (∑ x, flips seen shift x) ^ 2 +
        (Fintype.card G * limit + 2 * ∑ x, flips seen shift x - Fintype.card G ^ 2) *
          (limit - 2 * most) * Fintype.card G

/-- **Counts that make the hidden pairs spread out.** -/
theorem isSpread_of_flips {seen : Finset (G × G)} {most limit : ℕ} (small : 2 * most ≤ limit)
    (below : limit ≤ Fintype.card G)
    (even : ∀ shift : G, shift ≠ 0 → FlipsAreEven seen most limit shift) :
    IsSpread seen limit := by
  intro shift nonzero left right
  have : Nonempty G := ⟨0⟩
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  obtain ⟨rows, columns, many, even_rows, even_columns⟩ := even shift nonzero
  set table : G → G → ℝ := fun x c =>
    if ¬ ((x, c) ∈ seen ↔ (x - shift, c + shift) ∈ seen) then 1 else 0 with table_def
  have row_sum : ∀ x, ∑ c, table x c = flips seen shift x := fun x => by
    rw [table_def, sum_boole, flips]
  have column_sum : ∀ c, ∑ x, table x c = columnFlips seen shift c := fun c => by
    rw [table_def, sum_boole, columnFlips]
  have entry : ∀ x c, sign seen (x, c) * sign seen (x - shift, c + shift) = 1 - 2 * table x c :=
    fun x c => by
      simp only [sign, table_def]
      by_cases here : (x, c) ∈ seen <;> by_cases there : (x - shift, c + shift) ∈ seen <;>
        simp [here, there] <;> norm_num
  have few : 2 * ∑ x, flips seen shift x ≤ Fintype.card G * limit := by
    calc _ ≤ 2 * ∑ _x : G, most := Nat.mul_le_mul_left 2 (sum_le_sum fun x _ => rows x)
      _ = Fintype.card G * (2 * most) := by
          rw [sum_const, card_univ, smul_eq_mul]
          ring
      _ ≤ _ := Nat.mul_le_mul_left _ small
  have square : Fintype.card G * limit ≤ Fintype.card G ^ 2 := by
    rw [sq]
    exact Nat.mul_le_mul_left _ below
  set total := ∑ x, flips seen shift x with total_def
  have total_eq : ∑ x, ∑ c, table x c = total := by
    simp only [row_sum]
    rw [total_def]
    push_cast
    rfl
  have positive : |(Fintype.card G : ℝ) ^ 2 - 2 * total| = (Fintype.card G : ℝ) ^ 2 - 2 * total :=
    abs_of_nonneg (sub_nonneg.mpr (by exact_mod_cast few.trans square))
  -- the condition on the squares, over the reals
  have condition : ∀ sums : G → ℕ, 4 * (Fintype.card G * ∑ x, sums x ^ 2) ≤ 4 * total ^ 2 +
      (Fintype.card G * limit + 2 * total - Fintype.card G ^ 2) * (limit - 2 * most) *
        Fintype.card G → 4 * (∑ x, (sums x : ℝ) ^ 2 - (total : ℝ) ^ 2 / Fintype.card G) ≤
          (Fintype.card G * limit - ((Fintype.card G : ℝ) ^ 2 - 2 * total)) *
            (limit - 2 * (most : ℕ)) := fun sums h => by
    have cast := (Nat.cast_le (α := ℝ)).mpr h
    push_cast [Nat.cast_sub many, Nat.cast_sub small] at cast
    refine le_of_mul_le_mul_right ?_ card_pos
    field_simp
    linarith
  have h := norm_one_sub_two_mul_le (table := table) (most := most) (limit := limit)
    (fun x c => by simp only [table_def]; split_ifs <;> norm_num)
    (fun x => by rw [row_sum]; exact_mod_cast rows x)
    (fun c => by rw [column_sum]; exact_mod_cast columns c) (by exact_mod_cast small)
    (by
      rw [total_eq, positive, sub_le_iff_le_add]
      exact_mod_cast many)
    (by rw [total_eq, positive]; simp only [row_sum]; exact condition _ even_rows)
    (by rw [total_eq, positive]; simp only [column_sum]; exact condition _ even_columns) left right
  simpa only [entry] using h

/-- With every pair seen nothing is flipped, and the limit is `|G|`. -/
lemma isSpread_univ : IsSpread (univ : Finset (G × G)) (Fintype.card G : ℕ) :=
  isSpread_of_flips (most := 0) (Nat.zero_le _) le_rfl fun shift _ => by
    simp [FlipsAreEven, flips, columnFlips, sq]

example := norm_sign_pairing_le (Nat.cast_nonneg _) (isSpread_univ (G := ZMod 5)) 1 1 1

end Transformer.TwoBases.TablePrice
