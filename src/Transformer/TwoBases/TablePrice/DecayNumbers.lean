module

public import Transformer.TwoBases.TablePrice.EightWaves
public import Transformer.TwoBases.TablePrice.Numbers

/-!
# The numbers for `(a / b + c) mod 97`, by the plain weight decay

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The size is now the sum of the
squares of all weights, which favours few loud units, so a clock does well with few waves.

* `decay_turns`, complex weights: a table is the cheaper one up to 96 pairs, and a clock of eight
  waves from 231 on.
* `real_decay_turns`, real weights: a table up to 121 pairs, and a clock of eight waves from 419 on.

Between these numbers the order is open, for the least weight decay of a clock is not known.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {seen : Finset (ZMod 97 × ZMod 97)}

lemma cast_card_97 : (Fintype.card (ZMod 97) : ℝ) = 97 := by rw [ZMod.card]; norm_num

/-- The cube of a third of the least weight decay of a table. -/
lemma table_decay_cube (count : ℝ) :
    ((1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) * count) ^ 3 = 96 / 97 * count ^ 3 := by
  rw [mul_pow, rpow_third_cube (by norm_num)]
  norm_num

/-- A clock whose weight decay has a small cube beats every table of the seen pairs. -/
lemma decay_lt_of_cube_lt {clock : Layer (ZMod 97)} {third : ℝ} (decay : clock.decay = 3 * third)
    (cube : third ^ 3 < 96 / 97 * (#seen : ℝ) ^ 3) (table : Layer (ZMod 97))
    (leads : table.Leads seen) (is_table : table.IsTable) : clock.decay < table.decay := by
  have least := (isLeast_decay_table seen).2 ⟨table, ⟨leads, is_table⟩, rfl⟩
  rw [cast_card_97] at least
  refine lt_of_lt_of_le ?_ least
  rw [decay]
  refine mul_lt_mul_of_pos_left (lt_of_pow_lt_pow_left₀ 3 ?_ ?_) (by norm_num)
  · exact mul_nonneg (Real.rpow_nonneg (by norm_num) _) (Nat.cast_nonneg _)
  · rwa [table_decay_cube]

/-- Some table of the seen pairs beats every clock that pays a large cube. -/
lemma table_lt_of_lt_cube {price : ℝ} (nonneg : 0 ≤ price)
    (cube : 96 / 97 * (#seen : ℝ) ^ 3 < price ^ 2) :
    ∃ table : Layer (ZMod 97), table.Leads seen ∧ table.IsTable ∧ table.IsReal ∧
      ∀ clock : Layer (ZMod 97), 3 * price ^ (2 / 3 : ℝ) ≤ clock.decay →
        table.decay < clock.decay := by
  obtain ⟨table, leads, is_table, real, decay⟩ := exists_table_decay_eq seen
  refine ⟨table, leads, is_table, real, fun clock pays => lt_of_lt_of_le ?_ pays⟩
  rw [decay, cast_card_97]
  refine mul_lt_mul_of_pos_left (lt_of_pow_lt_pow_left₀ 3 (Real.rpow_nonneg nonneg _) ?_)
    (by norm_num)
  rwa [table_decay_cube, rpow_two_thirds_cube nonneg]

/-- **The order in the plain weight decay.** Up to 96 pairs some table with real weights that
leads by `1` at them needs less than every clock that does. From 231 pairs on some clock, of eight
waves, leads by `1` at every pair with less than any table of the seen ones needs. The weights may
be complex. What happens between 97 and 230 pairs is not settled, and other layers are not
compared. -/
theorem decay_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 96 → ∃ table : Layer (ZMod 97), table.Leads seen ∧ table.IsTable ∧ table.IsReal ∧
      ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → table.decay < clock.decay) ∧
    (231 ≤ #seen → ∃ clock : Layer (ZMod 97), clock.Leads univ ∧ clock.IsClock ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable →
        clock.decay < table.decay) := by
  refine ⟨fun few => ?_, fun many => ?_⟩
  · have few_cube : (#seen : ℝ) ^ 3 ≤ 96 ^ 3 := by gcongr; exact_mod_cast few
    obtain ⟨table, leads, is_table, real, less⟩ := table_lt_of_lt_cube (seen := seen)
      (price := (Fintype.card (ZMod 97) - 1) * √(Fintype.card (ZMod 97) : ℝ))
      (mul_nonneg (card_sub_one_nonneg _) (Real.sqrt_nonneg _))
      (by rw [cast_card_97, mul_pow, Real.sq_sqrt (by norm_num)]; linarith)
    exact ⟨table, leads, is_table, real, fun clock leads is_clock =>
      less clock (le_decay_of_isClock nonempty leads is_clock)⟩
  · obtain ⟨clock, leads, is_clock, decay⟩ := exists_clock_of_waves (waves := eightWaves)
      (by norm_num) eightWaves_gap
    refine ⟨clock, leads, is_clock, decay_lt_of_cube_lt decay ?_⟩
    have many_cube : (231 : ℝ) ^ 3 ≤ (#seen : ℝ) ^ 3 := by gcongr; exact_mod_cast many
    have square : (√(97 : ℝ) ^ 3) ^ 2 = 97 ^ 3 := by
      rw [← pow_mul, mul_comm, pow_mul, Real.sq_sqrt (by norm_num)]
    rw [cast_card_97, Fintype.card_fin, mul_pow, rpow_two_thirds_cube (by positivity), div_pow,
      square]
    refine lt_of_lt_of_le ?_ (mul_le_mul_of_nonneg_left many_cube (by norm_num))
    norm_num

/-- **The order in the plain weight decay with real weights.** Up to 121 pairs some table with
real weights needs less than every clock with real weights. From 419 pairs on some clock with real
weights, of eight waves in three units each, needs less than every table, even one with complex
weights. What happens between 122 and 418 pairs is not settled, and other layers are not
compared. -/
theorem real_decay_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 121 → ∃ table : Layer (ZMod 97), table.Leads seen ∧ table.IsTable ∧ table.IsReal ∧
      ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → clock.IsReal →
        table.decay < clock.decay) ∧
    (419 ≤ #seen → ∃ clock : Layer (ZMod 97), clock.Leads univ ∧ clock.IsClock ∧ clock.IsReal ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable →
        clock.decay < table.decay) := by
  refine ⟨fun few => ?_, fun many => ?_⟩
  · have few_cube : (#seen : ℝ) ^ 3 ≤ 121 ^ 3 := by gcongr; exact_mod_cast few
    obtain ⟨table, leads, is_table, real, less⟩ := table_lt_of_lt_cube (seen := seen)
      (price := (Fintype.card (ZMod 97) - 1) * √(2 * Fintype.card (ZMod 97) : ℝ))
      (mul_nonneg (card_sub_one_nonneg _) (Real.sqrt_nonneg _))
      (by rw [cast_card_97, mul_pow, Real.sq_sqrt (by norm_num)]; linarith)
    exact ⟨table, leads, is_table, real, fun clock leads is_clock real =>
      less clock (le_decay_of_isClock_of_isReal odd_card nonempty leads is_clock real)⟩
  · obtain ⟨clock, leads, is_clock, real, decay⟩ := exists_real_clock_of_waves
      (waves := eightWaves) odd_card eightWaves_ne_zero (by norm_num) eightWaves_gap
    refine ⟨clock, leads, is_clock, real, decay_lt_of_cube_lt decay ?_⟩
    have many_cube : (419 : ℝ) ^ 3 ≤ (#seen : ℝ) ^ 3 := by gcongr; exact_mod_cast many
    have square : (√(97 / 2 : ℝ) ^ 3) ^ 2 = (97 / 2) ^ 3 := by
      rw [← pow_mul, mul_comm, pow_mul, Real.sq_sqrt (by norm_num)]
    rw [cast_card_97, Fintype.card_fin, mul_pow, rpow_two_thirds_cube (by positivity), div_pow,
      mul_pow (4 / 3 : ℝ), square]
    refine lt_of_lt_of_le ?_ (mul_le_mul_of_nonneg_left many_cube (by norm_num))
    norm_num

example : ∃ (seen : Finset (ZMod 97 × ZMod 97)) (clock : Layer (ZMod 97)),
    clock.IsReal ∧ clock.IsClock ∧ clock.decay < (tableLayer seen).decay := by
  obtain ⟨seen, card⟩ := exists_seen (count := 419) (by norm_num)
  obtain ⟨clock, -, is_clock, real, less⟩ :=
    (real_decay_turns (seen := seen) (card_pos.mp (by omega))).2 card.ge
  exact ⟨seen, clock, real, is_clock, less _ (leads_tableLayer seen) (isTable_tableLayer seen)⟩

example : ∃ (seen : Finset (ZMod 97 × ZMod 97)) (table : Layer (ZMod 97)), table.IsTable ∧
    ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → table.decay < clock.decay := by
  obtain ⟨seen, card⟩ := exists_seen (count := 96) (by norm_num)
  obtain ⟨table, -, is_table, -, less⟩ := (decay_turns (card_pos.mp (by omega))).1 card.le
  exact ⟨seen, table, is_table, less⟩

end Transformer.TwoBases.TablePrice
