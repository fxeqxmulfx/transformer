module

public import Transformer.TwoBases.SelfFound.SizeVolume
public import Transformer.Grokking.FlatSpectrum.SeenShare

/-!
# How much volume three matrices can add for their size

Source: the question whether weight decay makes product units find their bases by themselves. A
layer of product units is a product of three matrices, so three is the number that matters here.

* `volume_three_le`: three matrices of total squared norm `total` multiply the volume of `|ι|`
  columns by at most `(total / (3 |ι|)) ^ (3 |ι|)`. When they attain it, no part of the last two is
  wasted outside the frame, and the middle one stretches the frame alike in all directions.
* `eq_of_mean_cube`: three nonnegative numbers with the least sum for their product are equal.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {a b c d ι : Type*} [Fintype a] [Fintype b] [Fintype c] [Fintype d] [Fintype ι]
  [DecidableEq ι]

omit [Fintype a] [DecidableEq ι] in
/-- If the columns stay independent after a matrix, they were independent before it. -/
lemma independent_of_mul (layer : Matrix a b ℂ) {frame : Matrix b ι ℂ}
    (independent : Function.Injective (layer * frame).mulVec) :
    Function.Injective frame.mulVec := fun x y h =>
  independent (by simp only [← mulVec_mulVec, h])

/-- The mean of three nonnegative numbers, cubed, is at least their product. -/
lemma mul_le_mean_cube {x y z : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) :
    x * y * z ≤ ((x + y + z) / 3) ^ 3 := by
  nlinarith [mul_nonneg hx (sq_nonneg (y - z)), mul_nonneg hy (sq_nonneg (x - z)),
    mul_nonneg hz (sq_nonneg (x - y)), mul_nonneg hx (sq_nonneg (x - y)),
    mul_nonneg hx (sq_nonneg (x - z)), mul_nonneg hy (sq_nonneg (y - x)),
    mul_nonneg hy (sq_nonneg (y - z)), mul_nonneg hz (sq_nonneg (z - x)),
    mul_nonneg hz (sq_nonneg (z - y))]

example := mul_le_mean_cube (x := 1) (y := 2) (z := 3) zero_le_one zero_le_two zero_le_three

/-- Three numbers with the least sum for their product are equal. -/
lemma eq_of_mean_cube {x y z mean : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) (hmean : 0 < mean)
    (product : x * y * z = mean ^ 3) (sum : x + y + z = 3 * mean) :
    x = mean ∧ y = mean ∧ z = mean := by
  have hgap : (x + y + z) * ((x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2) ≤ 0 := by
    have hidentity : (x + y + z) ^ 3 - 27 * (x * y * z) =
        (x + y + z) * ((x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2) / 2 +
          3 * (x * (y - z) ^ 2 + y * (z - x) ^ 2 + z * (x - y) ^ 2) := by ring
    rw [product, sum] at hidentity
    have hrest : 0 ≤ x * (y - z) ^ 2 + y * (z - x) ^ 2 + z * (x - y) ^ 2 := by positivity
    rw [sum]
    nlinarith
  have hsquares : (x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2 ≤ 0 :=
    nonpos_of_mul_nonpos_right hgap (by rw [sum]; positivity)
  have hxy : x - y = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - x)]
  have hyz : y - z = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - x)]
  exact ⟨by linarith, by linarith, by linarith⟩

example := eq_of_mean_cube (x := 1) (y := 1) (z := 1) (mean := 1) zero_le_one zero_le_one
  zero_le_one one_pos (by norm_num) (by norm_num)

/-- **Three matrices of total squared norm `total`** multiply the volume of a frame by at most
`(total / (3 |ι|)) ^ (3 |ι|)`. If they attain this, then the rows of `second` and `third` lie in the
span of the frame that each receives, and `second` stretches its frame alike in all directions. -/
theorem volume_three_le [Nonempty ι] (first : Matrix a b ℂ) (second : Matrix b c ℂ)
    (third : Matrix c d ℂ) {frame : Matrix d ι ℂ} {total : ℝ}
    (independent : Function.Injective (first * (second * (third * frame))).mulVec)
    (budget : frobeniusSq first + frobeniusSq second + frobeniusSq third ≤ total) :
    volume (first * (second * (third * frame))) ≤
      volume frame * ((total / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ∧
    (volume frame * ((total / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
        volume (first * (second * (third * frame))) →
      (∃ combination, secondᴴ = third * frame * combination) ∧
      (∃ combination, thirdᴴ = frame * combination) ∧
      (second * (third * frame))ᴴ * (second * (third * frame)) =
        ((total / (3 * Fintype.card ι) : ℝ) : ℂ) • ((third * frame)ᴴ * (third * frame))) := by
  have hsecond := independent_of_mul first independent
  have hthird := independent_of_mul second hsecond
  have hframe := independent_of_mul third hthird
  obtain ⟨x, hx, hxle, hxvolume, -, -⟩ := exists_seen first hsecond
  obtain ⟨y, hy, hyle, hyvolume, hystretch, hyall⟩ := exists_seen second hthird
  obtain ⟨z, hz, hzle, hzvolume, -, hzall⟩ := exists_seen third hframe
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  set count : ℝ := (Fintype.card ι : ℝ)
  have hmean : x / count * (y / count) * (z / count) ≤ (total / (3 * count)) ^ 3 := by
    refine (mul_le_mean_cube (by positivity) (by positivity) (by positivity)).trans
      (pow_le_pow_left₀ (by positivity) ?_ 3)
    calc (x / count + y / count + z / count) / 3 = (x + y + z) / (3 * count) := by field_simp
      _ ≤ _ := by gcongr; linarith
  have hlast : volume (first * (second * (third * frame))) ≤ volume (third * frame) *
      (y / count) ^ Fintype.card ι * (x / count) ^ Fintype.card ι :=
    hxvolume.trans (mul_le_mul_of_nonneg_right hyvolume (by positivity))
  have hall : volume (third * frame) * (y / count) ^ Fintype.card ι * (x / count) ^ Fintype.card ι ≤
      volume frame * (x / count * (y / count) * (z / count)) ^ Fintype.card ι := by
    calc _ ≤ volume frame * (z / count) ^ Fintype.card ι * (y / count) ^ Fintype.card ι *
          (x / count) ^ Fintype.card ι := by
          refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hzvolume ?_) ?_ <;>
            positivity
      _ = _ := by rw [mul_pow, mul_pow]; ring
  have hbound : volume frame * (x / count * (y / count) * (z / count)) ^ Fintype.card ι ≤
      volume frame * ((total / (3 * count)) ^ 3) ^ Fintype.card ι :=
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hmean _) (volume_nonneg _)
  refine ⟨hlast.trans (hall.trans hbound), fun attained => ?_⟩
  -- every inequality above is now an equality
  have hproduct : x / count * (y / count) * (z / count) = (total / (3 * count)) ^ 3 :=
    le_antisymm hmean (le_of_pow_le_pow_left₀ Fintype.card_ne_zero (by positivity)
      (le_of_mul_le_mul_left (attained.trans (hlast.trans hall)) (volume_pos hframe)))
  have hsum : (total / (3 * count)) ≤ (x / count + y / count + z / count) / 3 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
    rw [← hproduct]
    exact mul_le_mean_cube (by positivity) (by positivity) (by positivity)
  have hsum' : total ≤ x + y + z := by
    rwa [show (x / count + y / count + z / count) / 3 = (x + y + z) / (3 * count) by field_simp,
      div_le_div_iff_of_pos_right (by positivity)] at hsum
  have hlast_pos := volume_pos independent
  have hfactor : 0 < (x / count) ^ Fintype.card ι := by
    refine pow_pos ((div_nonneg hx hcard.le).lt_of_ne fun h => ?_) _
    rw [← h, zero_pow Fintype.card_ne_zero, mul_zero] at hxvolume
    exact absurd hlast_pos (not_lt.mpr hxvolume)
  have hmean_pos : 0 < total / (3 * count) := by
    refine (div_nonneg (by linarith) (by positivity)).lt_of_ne fun h => ?_
    rw [← h, zero_pow three_ne_zero, zero_pow Fintype.card_ne_zero, mul_zero] at hbound
    exact absurd hlast_pos (not_lt.mpr (hlast.trans (hall.trans hbound)))
  have hy_eq : y / count = total / (3 * count) := by
    refine (eq_of_mean_cube (div_nonneg hx hcard.le) (div_nonneg hy hcard.le)
      (div_nonneg hz hcard.le) hmean_pos hproduct ?_).2.1
    rw [show total = x + y + z by linarith]
    field_simp
  refine ⟨hyall (by linarith), hzall (by linarith), hy_eq ▸ hystretch ?_⟩
  exact le_of_mul_le_mul_right ((hall.trans (hbound.trans attained)).trans hxvolume) hfactor

/-- Three identity matrices of squared norm `2` each. -/
example := volume_three_le (1 : Matrix (Fin 2) (Fin 2) ℂ) (1 : Matrix (Fin 2) (Fin 2) ℂ)
  (1 : Matrix (Fin 2) (Fin 2) ℂ) (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (total := 6)
  (fun _ _ h => by simpa using h) (by norm_num [frobeniusSq_one])

end Transformer.TwoBases.SelfFound
