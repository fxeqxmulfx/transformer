module

public import Transformer.TwoBases.TablePrice.Faint
public import Transformer.TwoBases.TablePrice.PackedLags

/-!
# A character against a table

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `sum_norm_sq_character`: the squares of what a character of the rows gives the columns sum to the
  products of the rows at each lag, each times the character of the lag.
* `size_wave_sq_le`: one number may be taken from the sums of all lags, for a character that is not
  trivial sums to zero. So the squares are at most `waveTotal`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

/-- **The squares sorted by the lag of two rows.** -/
lemma sum_norm_sq_character {G H : Type*} [AddCommGroup G] [Fintype G] [Fintype H]
    (matrix : G → H → ℝ) (character : AddChar G ℂ) :
    ((∑ place, ‖∑ x, (matrix x place : ℂ) * character x‖ ^ 2 : ℝ) : ℂ) =
      ∑ lag, ((∑ x, ∑ place, matrix x place * matrix (lag + x) place : ℝ) : ℂ) *
        conj (character lag) := by
  calc _ = ∑ place, ∑ x, ∑ y, ((matrix x place * matrix y place : ℝ) : ℂ) *
        (character x * conj (character y)) := by
        push_cast
        refine sum_congr rfl fun place _ => ?_
        rw [← Complex.mul_conj', map_sum, sum_mul_sum]
        refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
        rw [map_mul, Complex.conj_ofReal]
        ring
    _ = ∑ place, ∑ x, ∑ lag, ((matrix x place * matrix (lag + x) place : ℝ) : ℂ) *
        conj (character lag) := by
        refine sum_congr rfl fun place _ => sum_congr rfl fun x _ => ?_
        rw [← Equiv.sum_comp (Equiv.addRight x)]
        refine sum_congr rfl fun lag _ => ?_
        have one := character_mul_conj character x
        rw [Equiv.coe_addRight, AddChar.map_add_eq_mul, map_mul]
        linear_combination ((matrix x place * matrix (lag + x) place : ℝ) : ℂ) *
          conj (character lag) * one
    _ = _ := by
        rw [sum_congr rfl fun place _ => Finset.sum_comm, Finset.sum_comm]
        refine sum_congr rfl fun lag _ => ?_
        rw [Finset.sum_comm]
        push_cast
        rw [sum_mul]
        exact sum_congr rfl fun x _ => by rw [sum_mul]

lemma cast_distance (first second : ℕ) :
    ((distance first second : ℕ) : ℝ) = |(first : ℝ) - second| := by
  change ((first - second + (second - first) : ℕ) : ℝ) = _
  rcases le_total first second with le | le
  · rw [Nat.sub_eq_zero_of_le le, zero_add, Nat.cast_sub le, abs_sub_comm,
      abs_of_nonneg (sub_nonneg.mpr (Nat.cast_le.mpr le))]
  · rw [Nat.sub_eq_zero_of_le le, add_zero, Nat.cast_sub le,
      abs_of_nonneg (sub_nonneg.mpr (Nat.cast_le.mpr le))]

/-- **What a character gets out of a table.** -/
theorem size_wave_sq_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34)
    (middle : ℕ) {character : AddChar (ZMod 97) ℂ} (nontrivial : character ≠ 0) :
    size (fun place : ZMod 97 =>
      ∑ x : ZMod 97, (table x.val place.val : ℂ) * character x) ^ 2 ≤ waveTotal middle table := by
  have sorted := sum_norm_sq_character (fun x place : ZMod 97 => (table x.val place.val : ℝ))
    character
  simp only [cast_square, Complex.ofReal_natCast] at sorted
  have none : ∑ lag : ZMod 97, conj (character lag) = 0 := by
    rw [← map_sum, AddChar.sum_eq_zero_iff_ne_zero.mpr nontrivial, map_zero]
  have moved : ∑ lag : ZMod 97, ((∑ x : ZMod 97, (square table x.val (lag + x).val : ℝ) : ℝ) : ℂ) *
      conj (character lag) = ∑ lag : ZMod 97,
        ((∑ x : ZMod 97, (square table x.val (lag + x).val : ℝ) - middle : ℝ) : ℂ) *
          conj (character lag) := by
    simp only [Complex.ofReal_sub, sub_mul, sum_sub_distrib, ← mul_sum, none, mul_zero, sub_zero]
  rw [size_sq_eq_sum, ← Real.norm_of_nonneg (sum_nonneg fun _ _ => sq_nonneg _),
    ← Complex.norm_real, sorted, moved, waveTotal_eq middle le,
    ← sum_val fun lag => distance (∑ place ∈ range 97, square table place ((lag + place) % 97))
      middle, Nat.cast_sum]
  refine (norm_sum_le _ _).trans (sum_le_sum fun lag _ => le_of_eq ?_)
  rw [norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one, Complex.norm_real, cast_distance,
    ← sum_val fun place => square table place ((lag.val + place) % 97), Nat.cast_sum]
  simp only [ZMod.val_add]
  rfl

end Transformer.TwoBases.TablePrice
