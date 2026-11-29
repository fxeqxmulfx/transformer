module

public import Transformer.Rotate90.CapriMini.AngleBounds

/-!
# Cosine enclosures for rational fractions of π

Bracket the angle with neighboring dyadic fractions of π and use the
monotonicity of cosine on [0, π]. Compute the two endpoint rotations
on a finer grid to retain precision through repeated half angles.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open DyadicBounds

/-- Outward cosine bounds for the angle `π * numerator / denominator`
when the numerator is at most the positive denominator. -/
def rationalCosineBounds (bits numerator denominator : ℕ) : DyadicBounds bits :=
  let depth := bits + 8
  let fine := 3 * depth
  let grid := 2 ^ depth
  let lower := numerator * grid / denominator
  let upper := min (lower + 1) grid
  let left := (dyadicRotations fine depth lower).2.1
  let right := (dyadicRotations fine depth upper).2.1
  ⟨(rational right.lo (scaleAt fine) bits).lo, (rational left.hi (scaleAt fine) bits).hi⟩

theorem rationalCosineBounds_sound (bits numerator denominator : ℕ)
    (hden : 0 < denominator) (hnum : numerator ≤ denominator) :
    (rationalCosineBounds bits numerator denominator).Holds
      (Real.cos (Real.pi * numerator / denominator)) := by
  let depth := bits + 8
  let fine := 3 * depth
  let grid : ℕ := 2 ^ depth
  let lower := numerator * grid / denominator
  let upper := min (lower + 1) grid
  let left := (dyadicRotations fine depth lower).2.1
  let right := (dyadicRotations fine depth upper).2.1
  let unit := Real.pi / (2 : ℝ) ^ depth
  have hgrid : (grid : ℝ) = (2 : ℝ) ^ depth := by simp [grid]
  have hdenR : 0 < (denominator : ℝ) := by exact_mod_cast hden
  have hNumR : (numerator : ℝ) ≤ denominator := by exact_mod_cast hnum
  have hunit : 0 ≤ unit := by dsimp [unit]; positivity
  have hmul : (grid : ℝ) * unit = Real.pi := by
    rw [hgrid]
    dsimp [unit]
    field_simp
  have hquot : (denominator : ℝ) * lower + (numerator * grid % denominator : ℕ) =
      (numerator : ℝ) * grid := by
    exact_mod_cast Nat.div_add_mod (numerator * grid) denominator
  have hrem : ((numerator * grid % denominator : ℕ) : ℝ) < denominator := by
    exact_mod_cast Nat.mod_lt (numerator * grid) hden
  have hleft : (lower : ℝ) * unit ≤ Real.pi * numerator / denominator := by
    apply (le_div_iff₀ hdenR).2
    have h : (denominator : ℝ) * lower ≤ (numerator : ℝ) * grid := by
      linarith [show (0 : ℝ) ≤ (numerator * grid % denominator : ℕ) by positivity]
    calc
      (lower : ℝ) * unit * denominator = ((denominator : ℝ) * lower) * unit := by ring
      _ ≤ ((numerator : ℝ) * grid) * unit := mul_le_mul_of_nonneg_right h hunit
      _ = Real.pi * numerator := by rw [mul_assoc, hmul, mul_comm]
  have hangle : Real.pi * numerator / denominator ≤ Real.pi := by
    apply (div_le_iff₀ hdenR).2
    exact mul_le_mul_of_nonneg_left hNumR Real.pi_pos.le
  have hsucc : Real.pi * numerator / denominator ≤ ((lower : ℝ) + 1) * unit := by
    apply (div_le_iff₀ hdenR).2
    have h : (numerator : ℝ) * grid ≤ (denominator : ℝ) * (lower + 1) := by linarith
    calc
      Real.pi * numerator = ((numerator : ℝ) * grid) * unit := by rw [mul_assoc, hmul, mul_comm]
      _ ≤ ((denominator : ℝ) * (lower + 1)) * unit := mul_le_mul_of_nonneg_right h hunit
      _ = ((lower : ℝ) + 1) * unit * denominator := by ring
  have hright : Real.pi * numerator / denominator ≤ (upper : ℝ) * unit := by
    by_cases h : lower + 1 ≤ grid
    · simpa only [upper, min_eq_left h, Nat.cast_add, Nat.cast_one] using hsucc
    · simpa only [upper, min_eq_right (le_of_not_ge h), hmul] using hangle
  have hupper : (upper : ℝ) * unit ≤ Real.pi := by
    rw [← hmul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast (min_le_right (lower + 1) grid)) hunit
  have hcosLeft := Real.cos_le_cos_of_nonneg_of_le_pi
    (mul_nonneg (by positivity : 0 ≤ (lower : ℝ)) hunit) hangle hleft
  have hcosRight := Real.cos_le_cos_of_nonneg_of_le_pi
    (by positivity : 0 ≤ Real.pi * numerator / denominator) hupper hright
  have hl : left.Holds (Real.cos ((lower : ℝ) * unit)) :=
    (dyadicRotations_sound fine depth lower).2.1
  have hr : right.Holds (Real.cos ((upper : ℝ) * unit)) :=
    (dyadicRotations_sound fine depth upper).2.1
  have hrl : (right.lo : ℝ) / (scaleAt fine : ℝ) ≤ Real.cos ((upper : ℝ) * unit) :=
    (div_le_iff₀ (scaleAt_pos fine)).2 (by simpa only [mul_comm] using hr.1)
  have hlr : Real.cos ((lower : ℝ) * unit) ≤ (left.hi : ℝ) / (scaleAt fine : ℝ) :=
    (le_div_iff₀ (scaleAt_pos fine)).2 (by simpa only [mul_comm] using hl.2)
  change ((rational right.lo (scaleAt fine) bits).lo : ℝ) ≤
      (scaleAt bits : ℝ) * Real.cos (Real.pi * numerator / denominator) ∧
    (scaleAt bits : ℝ) * Real.cos (Real.pi * numerator / denominator) ≤
      ((rational left.hi (scaleAt fine) bits).hi : ℝ)
  refine ⟨?_, ?_⟩
  · exact (rational_sound _ _ (scaleAt_pos_int fine) bits).1.trans
      (mul_le_mul_of_nonneg_left (hrl.trans hcosRight) (scaleAt_pos bits).le)
  · exact (mul_le_mul_of_nonneg_left (hcosLeft.trans hlr) (scaleAt_pos bits).le).trans
      (rational_sound _ _ (scaleAt_pos_int fine) bits).2

example : (rationalCosineBounds 192 600 1200).Holds (Real.cos (Real.pi / 2)) := by
  rw [show Real.pi / 2 = Real.pi * (600 : ℕ) / (1200 : ℕ) by push_cast; ring]
  exact rationalCosineBounds_sound 192 600 1200 (by decide) (by decide)

end Transformer.Rotate90.CapriMini
