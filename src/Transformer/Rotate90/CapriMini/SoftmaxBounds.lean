module

public import Transformer.Rotate90.CapriMini.Bounds

/-!
# Softmax bounds using the same numerator in the denominator

The capri-mini softmax in `experiments/rotate90_analytic/lean/CapriMiniNumerical/Model.lean`
divides each exponential by a sum containing that exponential. An interval
for one probability uses the same endpoint for its numerator and its term
in the denominator. The interval for the sum of the other terms is supplied
separately.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

/-- Enclose `x / (x + y)` for a positive exponential `x`
and the nonnegative sum `y` of the competing exponentials. -/
def probabilityBounds (exponent competitors : DyadicBounds) : DyadicBounds :=
  if 0 < exponent.lo ∧ 0 ≤ competitors.lo then
    ⟨(DyadicBounds.rational exponent.lo (exponent.lo + competitors.hi)).lo,
      (DyadicBounds.rational exponent.hi (exponent.hi + competitors.lo)).hi⟩
  else ⟨0, DyadicBounds.scale⟩

/-- The range guarantee for the coupled softmax fraction. A supplied
exponential enclosure can be calculated by any sound method. -/
theorem probabilityBounds_sound {exponent competitors : DyadicBounds} {x y : ℝ}
    (hx : exponent.Holds x) (hy : competitors.Holds y) (hx0 : 0 < x) (hy0 : 0 ≤ y) :
    (probabilityBounds exponent competitors).Holds (x / (x + y)) := by
  have hs : (0 : ℝ) < (DyadicBounds.scale : ℝ) := by norm_num [DyadicBounds.scale]
  have hp : 0 < x + y := add_pos_of_pos_of_nonneg hx0 hy0
  unfold probabilityBounds
  by_cases h : 0 < exponent.lo ∧ 0 ≤ competitors.lo
  · rw [ite_eq_left h]
    have he : (0 : ℝ) < (exponent.lo : ℝ) := by exact_mod_cast h.1
    have hc : (0 : ℝ) ≤ (competitors.lo : ℝ) := by exact_mod_cast h.2
    have hev : (0 : ℝ) < (exponent.hi : ℝ) := (he.trans_le hx.1).trans_le hx.2
    have hcv : (0 : ℝ) ≤ (competitors.hi : ℝ) := (hc.trans hy.1).trans hy.2
    have hl : (0 : ℝ) < (exponent.lo : ℝ) + competitors.hi := add_pos_of_pos_of_nonneg he hcv
    have hu : (0 : ℝ) < (exponent.hi : ℝ) + competitors.lo := add_pos_of_pos_of_nonneg hev hc
    have lower : (exponent.lo : ℝ) / ((exponent.lo : ℝ) + competitors.hi) ≤ x / (x + y) := by
      rw [div_le_div_iff₀ hl hp]
      have h₁ := mul_le_mul_of_nonneg_right hx.1 hy0
      have h₂ := mul_le_mul_of_nonneg_left hy.2 hx0.le
      exact (by nlinarith only [h₁, h₂])
    have upper : x / (x + y) ≤ (exponent.hi : ℝ) / ((exponent.hi : ℝ) + competitors.lo) := by
      rw [div_le_div_iff₀ hp hu]
      have h₁ := mul_le_mul_of_nonneg_left hy.1 hx0.le
      have h₂ := mul_le_mul_of_nonneg_right hx.2 hy0
      exact (by nlinarith only [h₁, h₂])
    have lo := DyadicBounds.rational_sound exponent.lo (exponent.lo + competitors.hi)
      (by exact_mod_cast hl)
    have hi := DyadicBounds.rational_sound exponent.hi (exponent.hi + competitors.lo)
      (by exact_mod_cast hu)
    exact ⟨lo.1.trans (by
        push_cast
        exact mul_le_mul_of_nonneg_left lower hs.le),
      (by
        push_cast at hi
        exact (mul_le_mul_of_nonneg_left upper hs.le).trans hi.2)⟩
  · simp only [ite_eq_right h, DyadicBounds.Holds, Int.cast_zero]
    constructor
    · exact mul_nonneg hs.le (div_nonneg hx0.le hp.le)
    · simpa only [mul_one] using mul_le_mul_of_nonneg_left
        ((div_le_iff₀ hp).2 (by linarith : x ≤ 1 * (x + y))) hs.le

example : (probabilityBounds (.exact 1) (.exact 3)).Holds (1 / 4 : ℝ) := by
  have h := probabilityBounds_sound (DyadicBounds.exact_sound 1) (DyadicBounds.exact_sound 3)
    (by norm_num) (by norm_num)
  norm_num at h
  exact h

end Transformer.Rotate90.CapriMini
