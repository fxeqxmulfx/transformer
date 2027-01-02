module

public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Tactic.IntervalCases
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum

/-!
# Two close pairs of rivals for any two frequencies modulo 97

Source: `experiments/capri_nano/cosine_capacity.md`, "Two rivals that stay
close". Use the first frequency as the unit of phase. The second frequency
then has a representative in the range from 1 to 48, up to sign. The
integer witnesses below also cover coinciding frequencies and zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

/-- Distance of a residue to zero on the cyclic group of order 97. -/
def residueDistance (amount : ℕ) : ℕ := min (amount % 97) (97 - amount % 97)

/-- The two squared distances with weights adding to 25. -/
def rivalCost (frequency first second weight : ℕ) : ℕ :=
  weight * residueDistance (frequency * first) ^ 2 +
    (25 - weight) * residueDistance (frequency * second) ^ 2

/-- All integer constraints on a pair of offsets in the capacity note.
The strict ordering ensures distinct opposite pairs of rival classes. -/
def IsRivalPair (ratio first second weight : ℕ) : Prop :=
  1 ≤ first ∧ first < second ∧ second ≤ 48 ∧ 5 ≤ weight ∧ weight ≤ 20 ∧
    rivalCost 1 first second weight ≤ 25 * 53 ∧
    rivalCost ratio first second weight ≤ 25 * 53

/-- Integer witnesses in "Two rivals that stay close" of the capacity note.
The kernel checks the distance bounds for each possible frequency ratio. -/
theorem existsRivalPair (ratio : ℕ) (small : ratio ≤ 48) :
    ∃ first second weight, IsRivalPair ratio first second weight := by
  unfold IsRivalPair
  interval_cases ratio
  · exact ⟨1, 2, 5, by decide⟩
  · exact ⟨1, 2, 5, by decide⟩
  · exact ⟨1, 2, 5, by decide⟩
  · exact ⟨1, 2, 5, by decide⟩
  · exact ⟨1, 2, 6, by decide⟩
  · exact ⟨1, 2, 16, by decide⟩
  · exact ⟨1, 15, 20, by decide⟩
  · exact ⟨1, 13, 18, by decide⟩
  · exact ⟨1, 12, 16, by decide⟩
  · exact ⟨1, 11, 15, by decide⟩
  · exact ⟨1, 10, 12, by decide⟩
  · exact ⟨1, 9, 9, by decide⟩
  · exact ⟨1, 8, 5, by decide⟩
  · exact ⟨7, 8, 19, by decide⟩
  · exact ⟨1, 7, 5, by decide⟩
  · exact ⟨6, 7, 19, by decide⟩
  · exact ⟨1, 6, 5, by decide⟩
  · exact ⟨5, 6, 5, by decide⟩
  · exact ⟨5, 11, 18, by decide⟩
  · exact ⟨5, 10, 16, by decide⟩
  · exact ⟨5, 9, 20, by decide⟩
  · exact ⟨5, 9, 13, by decide⟩
  · exact ⟨4, 9, 11, by decide⟩
  · exact ⟨4, 8, 16, by decide⟩
  · exact ⟨4, 8, 6, by decide⟩
  · exact ⟨4, 8, 6, by decide⟩
  · exact ⟨4, 11, 17, by decide⟩
  · exact ⟨4, 7, 5, by decide⟩
  · exact ⟨3, 7, 5, by decide⟩
  · exact ⟨3, 10, 13, by decide⟩
  · exact ⟨3, 13, 19, by decide⟩
  · exact ⟨3, 6, 6, by decide⟩
  · exact ⟨3, 6, 5, by decide⟩
  · exact ⟨3, 6, 5, by decide⟩
  · exact ⟨3, 6, 16, by decide⟩
  · exact ⟨3, 11, 16, by decide⟩
  · exact ⟨3, 8, 5, by decide⟩
  · exact ⟨5, 8, 8, by decide⟩
  · exact ⟨5, 8, 19, by decide⟩
  · exact ⟨5, 10, 16, by decide⟩
  · exact ⟨5, 7, 20, by decide⟩
  · exact ⟨5, 7, 5, by decide⟩
  · exact ⟨2, 7, 5, by decide⟩
  · exact ⟨2, 9, 10, by decide⟩
  · exact ⟨2, 11, 15, by decide⟩
  · exact ⟨2, 13, 18, by decide⟩
  · exact ⟨2, 4, 16, by decide⟩
  · exact ⟨2, 4, 5, by decide⟩
  · exact ⟨2, 4, 5, by decide⟩

example := existsRivalPair 10 (by decide)

/-- Cosine gap as a function of an integer phase modulo 97. Evenness
and periodicity allow the angle to use the distance to zero. -/
noncomputable def angularGap (amount : ℕ) : ℝ :=
  1 - Real.cos (2 * (Real.pi * residueDistance amount / 97))

/-- Quadratic upper bound for a gap in the capacity note. -/
theorem angularGapUpper (amount : ℕ) :
    angularGap amount ≤ (21 / 10000) * (residueDistance amount : ℝ) ^ 2 := by
  let angle : ℝ := Real.pi * residueDistance amount / 97
  have small : Real.sin angle ^ 2 ≤ angle ^ 2 := sq_le_sq.mpr Real.abs_sin_le_abs
  have circle : Real.pi ^ 2 ≤ (22 / 7 : ℝ) ^ 2 := by
    nlinarith only [Real.pi_pos, Real.pi_lt_d4]
  have scaled := mul_le_mul_of_nonneg_right circle (sq_nonneg (residueDistance amount : ℝ))
  unfold angularGap
  change 1 - Real.cos (2 * angle) ≤ _
  have identity := Real.sin_sq_eq_half_sub angle
  unfold angle at *
  linarith only [small, identity, scaled, sq_nonneg (residueDistance amount : ℝ)]

example := angularGapUpper 11

/-- Real-valued average gap of a frequency at two rival offsets. -/
noncomputable def rivalAverage (frequency first second weight : ℕ) : ℝ :=
  (weight : ℝ) / 25 * angularGap (frequency * first) +
    (1 - (weight : ℝ) / 25) * angularGap (frequency * second)

/-- Conversion of an integer distance witness to the bound 0.1113 in
"Two rivals that stay close" of the capacity note. -/
theorem rivalAverageUpper {frequency first second weight : ℕ}
    (small : weight ≤ 20) (cost : rivalCost frequency first second weight ≤ 25 * 53) :
    rivalAverage frequency first second weight ≤ 1113 / 10000 := by
  have bound : (weight : ℝ) ≤ 20 := by exact_mod_cast small
  have cast : (rivalCost frequency first second weight : ℝ) ≤ 25 * 53 := by
    exact_mod_cast cost
  unfold rivalCost at cast
  rw [Nat.cast_add, Nat.cast_mul, Nat.cast_mul, Nat.cast_sub (by omega : weight ≤ 25)] at cast
  push_cast at cast
  have left := mul_le_mul_of_nonneg_left (angularGapUpper (frequency * first))
    (show 0 ≤ (weight : ℝ) by positivity)
  have right := mul_le_mul_of_nonneg_left (angularGapUpper (frequency * second))
    (show 0 ≤ 25 - (weight : ℝ) by linarith only [bound])
  unfold rivalAverage
  linarith only [left, right, cast]

example : rivalAverage 10 1 10 12 ≤ 1113 / 10000 :=
  rivalAverageUpper (by decide) (by decide)

/-- Simultaneous cosine bounds, independent of the two amplitudes, as
used in the cross-entropy lower bound of the capacity note. -/
theorem simultaneousRivalGaps (ratio : ℕ) (small : ratio ≤ 48) :
    ∃ first second weight, IsRivalPair ratio first second weight ∧
      rivalAverage 1 first second weight ≤ 1113 / 10000 ∧
      rivalAverage ratio first second weight ≤ 1113 / 10000 := by
  obtain ⟨first, second, weight, witnesses⟩ := existsRivalPair ratio small
  refine ⟨first, second, weight, witnesses, ?_⟩
  obtain ⟨_, _, _, _, upper, firstCost, secondCost⟩ := witnesses
  exact ⟨rivalAverageUpper upper firstCost, rivalAverageUpper upper secondCost⟩

example := simultaneousRivalGaps 29 (by decide)

end Transformer.Rotate90.CapriNanoVersionTwo
