module

public import Transformer.TwoBases.HiddenPairs.Deviation

/-!
# What uneven weights add is nearly at a right angle to the meeting

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units.

`norm_cross_shift_le`: the inner product of a unit's meeting with what the deviations add to it is at most
`spread` times what the unit lacks to be a wave. The meeting may be moved by a fixed `shift` of the
answers, for a wave moved is a multiple of itself. `norm_cross_le` is the case without a shift, and
`Disturbed` needs the others.

* If the meeting is at most half as large as it can be, in the square, it is no larger than what it
  lacks, and Cauchy–Schwarz is enough.
* If it is larger, one wave holds more than half of both functions (`exists_common_wave`). Along
  that wave the deviations see only the rest of the unit, and the rest of the meeting is small. The
  sum of the two parts is bounded by `cross_le_gap`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {deviation : G → G → ℝ} {spread : ℝ}

omit [AddCommGroup G] in
lemma size_comp_equiv (function : G → ℂ) (move : G ≃ G) :
    size (fun x => function (move x)) = size function :=
  congrArg Real.sqrt (Equiv.sum_comp move fun x => ‖function x‖ ^ 2)

/-- **The deviations and the meeting are nearly at a right angle**: their inner product is at most
`spread` times the gap, also when the meeting is moved by a shift of the answers. -/
theorem norm_cross_shift_le (row_zero : ∀ x, ∑ y, deviation x y = 0)
    (column_zero : ∀ y, ∑ x, deviation x y = 0) (answer_zero : ∀ z, ∑ x, deviation x (z - x) = 0)
    (spread_nonneg : 0 ≤ spread)
    (steady : ∀ z, ∑ x, deviation x (z - x) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (left right : G → ℂ) (shift : G) :
    ‖∑ z, star (meeting left right (z + shift)) * weightedMeeting deviation left right z‖ ≤
      spread * gap left right := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have added_le (left right : G → ℂ) : size (weightedMeeting deviation left right) ≤
      spread * √(gap left right) := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (gap_nonneg left right)]
    exact size_sq_weightedMeeting_le answer_zero steady left right
  by_cases large : Fintype.card G * (size left ^ 2 * size right ^ 2) <
      2 * size (meeting left right) ^ 2
  · obtain ⟨character, first_large, second_large⟩ := exists_common_wave large
    set main := meeting left right with main_eq
    set added := weightedMeeting deviation left right with added_eq
    set left_in := ‖waveSum left character‖ ^ 2 / Fintype.card G with left_in_eq
    set right_in := ‖waveSum right character‖ ^ 2 / Fintype.card G with right_in_eq
    set both_out := size (without main character) ^ 2 / Fintype.card G with both_out_eq
    have left_rest := size_sq_without left character
    have right_rest := size_sq_without right character
    have main_rest := size_sq_without main character
    rw [← left_in_eq] at left_rest
    rw [← right_in_eq] at right_rest
    have main_wave : ‖waveSum main character‖ ^ 2 / Fintype.card G =
        Fintype.card G * (left_in * right_in) := by
      rw [main_eq, waveSum_meeting, norm_mul, left_in_eq, right_in_eq]
      field_simp
    have main_size : size main ^ 2 = Fintype.card G * (left_in * right_in + both_out) := by
      rw [main_wave] at main_rest
      rw [both_out_eq]
      field_simp
      linarith
    have both_rest : meeting (without left character) (without right character) =
        without main character := funext (meeting_without left right character)
    set left_out := size (without left character) ^ 2 with left_out_eq
    set right_out := size (without right character) ^ 2 with right_out_eq
    set lack := (left_in + left_out) * (right_in + right_out) - left_in * right_in - both_out
      with lack_eq
    have whole : gap left right = Fintype.card G * lack := by
      rw [gap, ← main_eq, main_size, lack_eq, left_rest, right_rest]
      ring
    have rest : gap (without left character) (without right character) =
        Fintype.card G * (left_out * right_out - both_out) := by
      rw [gap, both_rest, ← left_out_eq, ← right_out_eq, both_out_eq]
      field_simp
    have both_out_nonneg : 0 ≤ both_out := by positivity
    have both_out_le : both_out ≤ left_out * right_out := by
      have := gap_nonneg (without left character) (without right character)
      rw [rest] at this
      exact sub_nonneg.mp (nonneg_of_mul_nonneg_right this card_pos)
    have inequality := cross_le_gap (left_in := left_in) (right_in := right_in)
      (left_out := left_out) (right_out := right_out) (sq_nonneg _) (sq_nonneg _) both_out_nonneg
      (by linarith) (by linarith) both_out_le
    have split : ∑ z, star (main (z + shift)) * added z =
        ∑ z, star (without main character (z + shift)) * added z +
          character shift * (star (waveSum main character) / Fintype.card G *
            waveSum added character) := by
      rw [show waveSum added character = ∑ z, added z * character z from rfl, mul_sum,
        mul_sum, ← sum_add_distrib]
      refine sum_congr rfl fun z _ => ?_
      simp only [without, star_sub, star_mul', star_div₀, Complex.star_def, Complex.conj_conj,
        Complex.conj_natCast, AddChar.map_add_eq_mul]
      ring
    have wave_part : ‖star (waveSum main character) / Fintype.card G * waveSum added character‖ ≤
        √(left_in * right_in) * (Fintype.card G * (spread * √(left_out * right_out - both_out))) := by
      have root : ‖waveSum main character‖ = Fintype.card G * √(left_in * right_in) := by
        have square : ‖waveSum main character‖ ^ 2 = Fintype.card G ^ 2 * (left_in * right_in) := by
          rw [div_eq_iff card_pos.ne'] at main_wave
          linarith
        rw [← Real.sqrt_sq (norm_nonneg (waveSum main character)), square,
          Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq card_pos.le]
      rw [norm_mul, norm_div, norm_star, Complex.norm_natCast, root,
        mul_div_cancel_left₀ _ card_pos.ne', added_eq,
        ← waveSum_weightedMeeting_without row_zero column_zero]
      refine mul_le_mul_of_nonneg_left ((norm_waveSum_le _ _).trans ?_) (Real.sqrt_nonneg _)
      refine (mul_le_mul_of_nonneg_left (added_le _ _) (Real.sqrt_nonneg _)).trans_eq ?_
      rw [rest, Real.sqrt_mul card_pos.le]
      linear_combination spread * √(left_out * right_out - both_out) *
        Real.mul_self_sqrt card_pos.le
    have rest_part : ‖∑ z, star (without main character (z + shift)) * added z‖ ≤
        Fintype.card G * (spread * (√both_out * √lack)) := by
      refine (norm_sum_star_mul_le univ (fun z => without main character (z + shift)) _).trans ?_
      have moved := size_comp_equiv (without main character) (Equiv.addRight shift)
      have rest_size : size (without main character) = √(Fintype.card G) * √both_out := by
        rw [← Real.sqrt_mul card_pos.le, both_out_eq, mul_div_cancel₀ _ card_pos.ne',
          Real.sqrt_sq (zero_le_size _)]
      calc size (fun z => without main character (z + shift)) * size added
          ≤ √(Fintype.card G) * √both_out * (spread * √(gap left right)) :=
            (mul_le_mul_of_nonneg_left (added_le left right) (zero_le_size _)).trans_eq
              (by rw [← rest_size, ← moved]; rfl)
        _ = _ := by
            rw [whole, Real.sqrt_mul card_pos.le]
            linear_combination spread * √both_out * √lack *
              Real.mul_self_sqrt card_pos.le
    calc ‖∑ z, star (main (z + shift)) * added z‖
        ≤ Fintype.card G * (spread * (√both_out * √lack)) +
            √(left_in * right_in) * (Fintype.card G * (spread * √(left_out * right_out - both_out))) := by
          rw [split]
          refine (norm_add_le _ _).trans (add_le_add rest_part ?_)
          rwa [norm_mul, character.norm_apply, one_mul]
      _ = Fintype.card G * spread * (√(left_in * right_in) * √(left_out * right_out - both_out) +
            √both_out * √lack) := by ring
      _ ≤ Fintype.card G * spread * lack :=
          mul_le_mul_of_nonneg_left inequality (by positivity)
      _ = spread * gap left right := by rw [whole]; ring
  · refine (norm_sum_star_mul_le univ (fun z => meeting left right (z + shift)) _).trans ?_
    have moved : size (fun z => meeting left right (z + shift)) = size (meeting left right) :=
      size_comp_equiv (meeting left right) (Equiv.addRight shift)
    have half : size (meeting left right) ≤ √(gap left right) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [gap]
      linarith
    calc size (fun z => meeting left right (z + shift)) *
          size (weightedMeeting deviation left right)
        ≤ √(gap left right) * (spread * √(gap left right)) :=
          mul_le_mul (moved.trans_le half) (added_le left right) (zero_le_size _) (Real.sqrt_nonneg _)
      _ = spread * (√(gap left right) * √(gap left right)) := by ring
      _ = spread * gap left right := by rw [Real.mul_self_sqrt (gap_nonneg left right)]

/-- The case without a shift. -/
theorem norm_cross_le (row_zero : ∀ x, ∑ y, deviation x y = 0)
    (column_zero : ∀ y, ∑ x, deviation x y = 0) (answer_zero : ∀ z, ∑ x, deviation x (z - x) = 0)
    (spread_nonneg : 0 ≤ spread)
    (steady : ∀ z, ∑ x, deviation x (z - x) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (left right : G → ℂ) :
    ‖∑ z, star (meeting left right z) * weightedMeeting deviation left right z‖ ≤
      spread * gap left right := by
  simpa only [add_zero] using
    norm_cross_shift_le row_zero column_zero answer_zero spread_nonneg steady left right 0

example (left right : ZMod 5 → ℂ) := norm_cross_le (deviation := fun _ _ => 0) (spread := 0)
  (by simp) (by simp) (by simp) le_rfl (by simp) left right

example (left right : ZMod 5 → ℂ) := norm_cross_shift_le (deviation := fun _ _ => 0) (spread := 0)
  (by simp) (by simp) (by simp) le_rfl (by simp) left right 2

end Transformer.TwoBases.HiddenPairs
