module

public import Transformer.TwoBases.HiddenPairs.Waves

/-!
# What uneven weights add to a unit's meeting with the labels

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units: "the correction that moves the hidden pairs' weight onto the seen ones must vanish at
every clock neuron together with its slope there".

Let `deviation x y` be numbers that add up to `0` on every row, every column and every answer, and
whose squares add up to at most `spread² |G|` on every answer. `weightedMeeting deviation left right`
is what they add to the sums `∑ left x · right (z - x)` of a unit.

* `size_sq_weightedMeeting_le`: they add nothing to a unit that is a wave, and in general at most
  `spread²` times what the unit lacks to be one. Only the answers enter here.
* `waveSum_weightedMeeting_without`: the amount of a wave in what they add does not see the part of
  the unit along that wave. This uses the rows and the columns, and it is the slope that vanishes.

So what they add is nearly at a right angle to the meeting (`norm_cross_le` in `Cross`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The products of a unit that meet at the answer `z`, each pair counted by its weight. -/
def weightedMeeting (weight : G → G → ℝ) (left right : G → ℂ) (z : G) : ℂ :=
  ∑ x, (weight x (z - x) : ℂ) * (left x * right (z - x))

/-- What a unit's meeting lacks to be as large as its sizes allow. It is `0` for a wave. -/
noncomputable def gap (left right : G → ℂ) : ℝ :=
  Fintype.card G * (size left ^ 2 * size right ^ 2) - size (meeting left right) ^ 2

lemma gap_eq (left right : G → ℂ) : gap left right =
    ∑ z, Fintype.card G * ∑ x, ‖left x * right (z - x) - meeting left right z / Fintype.card G‖ ^ 2 := by
  rw [gap, size_sq_eq_sum (meeting left right), card_mul_sub_sum_meeting]

lemma gap_nonneg (left right : G → ℂ) : 0 ≤ gap left right := by
  rw [gap_eq]
  positivity

variable {deviation : G → G → ℝ} {spread : ℝ}

/-- **The deviations add at most `spread²` times the gap**, when they add up to `0` on every
answer and their squares to at most `spread² |G|`. -/
theorem size_sq_weightedMeeting_le (answer_zero : ∀ z, ∑ x, deviation x (z - x) = 0)
    (steady : ∀ z, ∑ x, deviation x (z - x) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (left right : G → ℂ) :
    size (weightedMeeting deviation left right) ^ 2 ≤ spread ^ 2 * gap left right := by
  rw [size_sq_eq_sum, gap_eq, mul_sum]
  refine sum_le_sum fun z _ => ?_
  set mean := meeting left right z / Fintype.card G with mean_eq
  have centred : weightedMeeting deviation left right z =
      ∑ x, star (deviation x (z - x) : ℂ) * (left x * right (z - x) - mean) := by
    have zero : ∑ x, (deviation x (z - x) : ℂ) = 0 := by exact_mod_cast answer_zero z
    simp only [weightedMeeting, Complex.star_def, Complex.conj_ofReal, mul_sub, sum_sub_distrib,
      ← sum_mul, zero, zero_mul, sub_zero]
  have bound := norm_sum_star_mul_le univ (fun x => (deviation x (z - x) : ℂ))
    fun x => left x * right (z - x) - mean
  rw [← centred] at bound
  simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs] at bound
  calc ‖weightedMeeting deviation left right z‖ ^ 2
      ≤ (√(∑ x, deviation x (z - x) ^ 2) * √(∑ x, ‖left x * right (z - x) - mean‖ ^ 2)) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) bound 2
    _ = (∑ x, deviation x (z - x) ^ 2) * ∑ x, ‖left x * right (z - x) - mean‖ ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    _ ≤ spread ^ 2 * Fintype.card G * ∑ x, ‖left x * right (z - x) - mean‖ ^ 2 :=
        mul_le_mul_of_nonneg_right (steady z) (by positivity)
    _ = _ := by ring

/-- The amount of a wave in a weighted meeting, as a sum over the pairs. -/
theorem waveSum_weightedMeeting (weight : G → G → ℝ) (left right : G → ℂ)
    (character : AddChar G ℂ) : waveSum (weightedMeeting weight left right) character =
      ∑ x, ∑ y, (weight x y : ℂ) * (left x * character x * (right y * character y)) := by
  simp only [waveSum, weightedMeeting, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp (Equiv.addRight x)]
  refine sum_congr rfl fun y _ => ?_
  simp only [Equiv.coe_addRight, add_sub_cancel_right, AddChar.map_add_eq_mul]
  ring

/-- **The amount of a wave in what the deviations add does not see the unit's own part along that
wave**, when they add up to `0` on every row and every column. -/
theorem waveSum_weightedMeeting_without (row_zero : ∀ x, ∑ y, deviation x y = 0)
    (column_zero : ∀ y, ∑ x, deviation x y = 0) (left right : G → ℂ) (character : AddChar G ℂ) :
    waveSum (weightedMeeting deviation (without left character) (without right character))
      character = waveSum (weightedMeeting deviation left right) character := by
  rw [waveSum_weightedMeeting, waveSum_weightedMeeting]
  have peel (function : G → ℂ) (x : G) : without function character x * character x =
      function x * character x - waveSum function character / Fintype.card G := by
    have one := conj_mul_character character x
    rw [without]
    linear_combination -(waveSum function character / Fintype.card G) * one
  set first := waveSum left character / Fintype.card G
  set second := waveSum right character / Fintype.card G
  have term (x y : G) : (deviation x y : ℂ) * (without left character x * character x *
      (without right character y * character y)) =
      deviation x y * (left x * character x * (right y * character y)) -
        left x * character x * second * deviation x y -
        first * (right y * character y - second) * deviation x y := by
    rw [peel, peel]
    ring
  have row_complex (x : G) : ∑ y, (deviation x y : ℂ) = 0 := by exact_mod_cast row_zero x
  have column_complex (y : G) : ∑ x, (deviation x y : ℂ) = 0 := by exact_mod_cast column_zero y
  have columns : ∑ x, ∑ y, first * (right y * character y - second) * (deviation x y : ℂ) = 0 := by
    rw [sum_comm]
    simp only [← mul_sum, column_complex, mul_zero, sum_const_zero]
  simp only [term, sum_sub_distrib]
  rw [columns]
  simp only [← mul_sum, row_complex, mul_zero, sum_const_zero, sub_zero]

/-! The witnesses, with no deviation. `FewHidden` and `HiddenLine` have deviations of hidden pairs. -/

example (left right : ZMod 5 → ℂ) := size_sq_weightedMeeting_le (deviation := fun _ _ => 0)
  (spread := 0) (by simp) (by simp) left right

example (left right : ZMod 5 → ℂ) (character : AddChar (ZMod 5) ℂ) :=
  waveSum_weightedMeeting_without (deviation := fun _ _ => 0) (by simp) (by simp) left right
    character

end Transformer.TwoBases.HiddenPairs
