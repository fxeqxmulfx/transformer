module

public import Transformer.TwoBases.TablePrice.RealUnit

/-!
# The room left for the recorded splits

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
`hasRoom_recorded` is the inequality for two numbers that `HasRoom` asks for, with the constants of
the ten recorded splits: the mean weight `8684 / 9409`, which gives the seen pairs `1` and the 500
hidden ones `-9 / 20` on the mean, and the bounds that the kernel checks in `Splits/`.

With `along` and `apart` in place of the two parts it is about polynomials of degree four in their
quotient. The room is least for a unit that has about a sixth as much of the rest as of its
character. There it is less than two thousandths of the square of the bound.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

/-- The room near one character, for the quotient of the two parts. -/
lemma room_near {part : ℝ} (nonneg : 0 ≤ part) (small : part ≤ 4 / 5) :
    0 ≤ 1.2158 + -14.4028 * part + 48.674 * part ^ 2 + -16.9177 * part ^ 3 +
      -20.381 * part ^ 4 := by
  have by_inner : ∀ {inner : ℝ}, inner ≤ 48.674 + -16.9177 * part + -20.381 * part ^ 2 →
      0 ≤ 1.2158 + -14.4028 * part + inner * part ^ 2 →
        0 ≤ 1.2158 + -14.4028 * part + 48.674 * part ^ 2 + -16.9177 * part ^ 3 +
          -20.381 * part ^ 4 := fun le enough => by
    nlinarith [mul_le_mul_of_nonneg_left le (sq_nonneg part)]
  rcases le_total part (1 / 4) with near | far
  · exact by_inner (inner := 42.7) (by nlinarith) (by nlinarith [sq_nonneg (part - 0.1687)])
  rcases le_total part (2 / 5) with near | far
  · exact by_inner (inner := 38.6) (by nlinarith) (by nlinarith)
  rcases le_total part (3 / 5) with near | far
  · exact by_inner (inner := 31.1) (by nlinarith) (by nlinarith)
  · exact by_inner (inner := 22) (by nlinarith) (by nlinarith)

/-- The room between one character and the rest. -/
lemma room_middle {part : ℝ} (large : 4 / 5 ≤ part) (small : part ≤ 1) :
    0 ≤ -5.8635 + -2.1073 * part + 48.674 * part ^ 2 + -16.9177 * part ^ 3 +
      -20.381 * part ^ 4 := by
  have inner : 11.3 ≤ 48.674 + -16.9177 * part + -20.381 * part ^ 2 := by nlinarith
  rcases le_total part (9 / 10) with near | far
  · have inner : 16.9 ≤ 48.674 + -16.9177 * part + -20.381 * part ^ 2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left inner (sq_nonneg part)]
  · nlinarith [mul_le_mul_of_nonneg_left inner (sq_nonneg part)]

/-- The room far from every character. -/
lemma room_far {part : ℝ} (nonneg : 0 ≤ part) (small : part ≤ 1) :
    0 ≤ 13.8545 + -16.9177 * part + 14.439 * part ^ 2 + -2.1073 * part ^ 3 +
      -5.8635 * part ^ 4 := by
  have inner : 6.4 ≤ 14.439 + -2.1073 * part + -5.8635 * part ^ 2 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left inner (sq_nonneg part)]

/-- A polynomial in a quotient, as one in the two numbers. -/
lemma of_quotient {along apart zero one two three four : ℝ} (positive : 0 < along)
    (quotient : 0 ≤ zero + one * (apart / along) + two * (apart / along) ^ 2 +
      three * (apart / along) ^ 3 + four * (apart / along) ^ 4) :
    0 ≤ zero * along ^ 4 + one * (along ^ 3 * apart) + two * (along ^ 2 * apart ^ 2) +
      three * (along * apart ^ 3) + four * apart ^ 4 := by
  have h := mul_nonneg (pow_pos positive 4).le quotient
  field_simp at h
  linarith

/-- The three roots in the bounds, for a group of 97 elements. -/
lemma root_bounds : 4.71 / √(97 : ℝ) ≤ 0.4783 ∧ 2 * (√2 / √(97 : ℝ) * 7.67) ≤ 2.2028 ∧
    √2 * 4.71 ≤ (6.6611 : ℝ) := by
  have root_gt : 9.8488 < √(97 : ℝ) := Real.lt_sqrt_of_sq_lt (by norm_num)
  have two_lt : √(2 : ℝ) < 1.41422 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have root_pos : (0 : ℝ) < √97 := by linarith
  refine ⟨?_, ?_, by linarith⟩
  · rw [div_le_iff₀ root_pos]
    linarith
  · rw [div_mul_eq_mul_div, mul_div_assoc', div_le_iff₀ root_pos]
    linarith

/-- The bounds with decimal numbers for the roots. -/
lemma spent_le {near along apart : ℝ} (along_nonneg : 0 ≤ along) (apart_nonneg : 0 ≤ apart) :
    spent 97 (8684 / 9409) 7.67 4.71 3.84 near along apart ≤
      (8684 / 9409) ^ 2 * 97 / 2 * along ^ 4 + 2 * (8684 / 9409) * along ^ 2 * near +
        ((8684 / 9409) ^ 2 * 97 / 2 - 8684 / 9409 * 7.67) *
          (min (along ^ 2) (apart ^ 2) * apart ^ 2) + 2 * (8684 / 9409) * 7.67 * apart ^ 2 +
        (0.4783 * along ^ 2 + 2.2028 * (along * apart) + 3.84 * apart ^ 2) ^ 2 := by
  obtain ⟨first, second, -⟩ := root_bounds
  rw [spent]
  gcongr

/-- **The room left for the recorded splits.** -/
theorem hasRoom_recorded : HasRoom 97 (8684 / 9409) 7.67 4.71 3.84 6.539 := by
  intro along apart along_nonneg apart_nonneg unit
  have square : (along ^ 2 + apart ^ 2) ^ 2 = 1 := by rw [unit, one_pow]
  have fourth := pow_nonneg along_nonneg 4
  have fourth_apart := pow_nonneg apart_nonneg 4
  have third := mul_nonneg (pow_nonneg along_nonneg 3) apart_nonneg
  have third_apart := mul_nonneg along_nonneg (pow_nonneg apart_nonneg 3)
  have middle := mul_nonneg (sq_nonneg along) (sq_nonneg apart)
  have squared : apart ^ 2 = apart ^ 2 * (along ^ 2 + apart ^ 2) := by rw [unit, mul_one]
  rcases le_total apart (4 / 5 * along) with near | far
  · left
    have positive : 0 < along := along_nonneg.lt_of_ne' fun zero => by
      rw [zero, mul_zero] at near
      rw [zero, le_antisymm near apart_nonneg] at unit
      norm_num at unit
    have room := of_quotient positive (room_near (div_nonneg apart_nonneg along_nonneg)
      ((div_le_iff₀ positive).mpr near))
    refine (spent_le along_nonneg apart_nonneg).trans ?_
    have least : min (along ^ 2) (apart ^ 2) = apart ^ 2 :=
      min_eq_right (pow_le_pow_left₀ apart_nonneg (by linarith) 2)
    have wave := mul_le_mul_of_nonneg_right root_bounds.2.2 third
    rw [least]
    nlinarith
  · right
    refine (spent_le along_nonneg apart_nonneg).trans ?_
    rcases le_total apart along with near | farther
    · have positive : 0 < along := along_nonneg.lt_of_ne' fun zero => by
        rw [zero] at near
        rw [zero, le_antisymm near apart_nonneg] at unit
        norm_num at unit
      have room := of_quotient positive (room_middle ((le_div_iff₀ positive).mpr far)
        ((div_le_one positive).mpr near))
      rw [min_eq_right (pow_le_pow_left₀ apart_nonneg near 2)]
      nlinarith
    · have positive : 0 < apart := apart_nonneg.lt_of_ne' fun zero => by
        rw [zero] at farther
        rw [zero, le_antisymm farther along_nonneg] at unit
        norm_num at unit
      have room := of_quotient positive (room_far (div_nonneg along_nonneg apart_nonneg)
        ((div_le_one positive).mpr farther))
      rw [min_eq_left (pow_le_pow_left₀ along_nonneg farther 2)]
      nlinarith

end Transformer.TwoBases.TablePrice
