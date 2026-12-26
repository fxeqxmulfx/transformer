module

public import Transformer.TwoBases.TablePrice.RealRoom

/-!
# The room left when the hidden pairs have the weight zero

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RealLeast.lean`.
`hasRoom_least` is the inequality for two numbers that `HasRoom` asks for, as `hasRoom_recorded` in
`RealRoom.lean`, when only `0.6722` of the extra weights of a recorded split are kept. Then a hidden
pair has the weight `0`, and the bound for a unit is `6.464` in place of `6.539`. The room is least
for a unit that has about a thirteenth as much of the rest as of its character.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

/-- The polynomial near one character. -/
lemma least_near {part : ℝ} (nonneg : 0 ≤ part) (small : part ≤ 1) :
    0 ≤ 0.3661 + -9.2175 * part + 60.6801 * part ^ 2 + -7.6444 * part ^ 3 +
      -10.9522 * part ^ 4 := by
  have by_inner : ∀ {inner : ℝ}, inner ≤ 60.6801 + -7.6444 * part + -10.9522 * part ^ 2 →
      0 ≤ 0.3661 + -9.2175 * part + inner * part ^ 2 →
        0 ≤ 0.3661 + -9.2175 * part + 60.6801 * part ^ 2 + -7.6444 * part ^ 3 +
          -10.9522 * part ^ 4 := fun le enough => by
    nlinarith [mul_le_mul_of_nonneg_left le (sq_nonneg part)]
  rcases le_total part (1 / 4) with near | far
  · exact by_inner (inner := 58.08) (by nlinarith) (by nlinarith [sq_nonneg (part - 0.07935)])
  · exact by_inner (inner := 42) (by nlinarith) (by nlinarith)

/-- **The room that is left with the weight `0` at the hidden pairs.** -/
theorem hasRoom_least : HasRoom 97 (8684 / 9409) (0.6722 * 7.67) (0.6722 * 4.71) (0.6722 * 3.84)
    6.464 := by
  intro along apart along_nonneg apart_nonneg unit
  have root_gt : 9.8488 < √(97 : ℝ) := Real.lt_sqrt_of_sq_lt (by norm_num)
  have two_lt : √(2 : ℝ) < 1.41422 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have root_pos : (0 : ℝ) < √97 := by linarith
  have first : 0.6722 * 4.71 / √(97 : ℝ) ≤ 0.3215 := by
    rw [div_le_iff₀ root_pos]
    linarith
  have second : 2 * (√2 / √(97 : ℝ) * (0.6722 * 7.67)) ≤ 1.4807 := by
    rw [div_mul_eq_mul_div, mul_div_assoc', div_le_iff₀ root_pos]
    linarith
  have third : √2 * (0.6722 * 4.71) ≤ (4.4776 : ℝ) := by linarith
  have spent_le : ∀ near : ℝ, spent 97 (8684 / 9409) (0.6722 * 7.67) (0.6722 * 4.71)
      (0.6722 * 3.84) near along apart ≤
        (8684 / 9409) ^ 2 * 97 / 2 * along ^ 4 + 2 * (8684 / 9409) * along ^ 2 * near +
          ((8684 / 9409) ^ 2 * 97 / 2 - 8684 / 9409 * (0.6722 * 7.67)) *
            (min (along ^ 2) (apart ^ 2) * apart ^ 2) +
          2 * (8684 / 9409) * (0.6722 * 7.67) * apart ^ 2 +
          (0.3215 * along ^ 2 + 1.4807 * (along * apart) + 0.6722 * 3.84 * apart ^ 2) ^ 2 :=
    fun near => by
      rw [spent]
      gcongr
  have square : (along ^ 2 + apart ^ 2) ^ 2 = 1 := by rw [unit, one_pow]
  have fourth := pow_nonneg along_nonneg 4
  have fourth_apart := pow_nonneg apart_nonneg 4
  have cubed := mul_nonneg (pow_nonneg along_nonneg 3) apart_nonneg
  have cubed_apart := mul_nonneg along_nonneg (pow_nonneg apart_nonneg 3)
  have middle := mul_nonneg (sq_nonneg along) (sq_nonneg apart)
  have squared : apart ^ 2 = apart ^ 2 * (along ^ 2 + apart ^ 2) := by rw [unit, mul_one]
  have squared_along : along ^ 2 = along ^ 2 * (along ^ 2 + apart ^ 2) := by rw [unit, mul_one]
  rcases le_total apart along with near | far
  · left
    have positive : 0 < along := along_nonneg.lt_of_ne' fun zero => by
      rw [zero] at near
      rw [zero, le_antisymm near apart_nonneg] at unit
      norm_num at unit
    have room := of_quotient positive (least_near (div_nonneg apart_nonneg along_nonneg)
      ((div_le_one positive).mpr near))
    refine (spent_le _).trans ?_
    have wave := mul_le_mul_of_nonneg_right third cubed
    rw [min_eq_right (pow_le_pow_left₀ apart_nonneg near 2)]
    linarith
  · right
    refine (spent_le _).trans ?_
    rw [min_eq_left (pow_le_pow_left₀ along_nonneg far 2)]
    have less := mul_le_mul_of_nonneg_left far (pow_nonneg apart_nonneg 3)
    have less_along := mul_le_mul_of_nonneg_left far (pow_nonneg along_nonneg 3)
    have less_square := mul_le_mul_of_nonneg_left far (mul_nonneg (sq_nonneg along) apart_nonneg)
    linarith

end Transformer.TwoBases.TablePrice
