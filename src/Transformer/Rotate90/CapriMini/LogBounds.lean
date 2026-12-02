module

public import Transformer.Rotate90.CapriMini.Bounds
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# A checked logarithm for the Box–Muller input

The exact initialization in `Transformer.Rotate90.Reference.normalEntry`
uses the logarithm of a positive dyadic rational. Multiply that argument
by a power of two, then use the convergent series for `log (1 - x)`
on a domain with `|x| ≤ 1/2`. The error uses
`Real.abs_log_sub_add_sum_range_le`.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits : ℕ}

/-- Track the current power and the sum of the first logarithm terms. -/
def logSeries (x : DyadicBounds bits) : ℕ → DyadicBounds bits × DyadicBounds bits
  | 0 => (exact 1 bits, exact 0 bits)
  | n + 1 =>
    let (power, series) := logSeries x n
    let next := power.mul x
    (next, series.add (next.divNat (n + 1)))

theorem logSeries_sound {X : DyadicBounds bits} {x : ℝ} (hx : X.Holds x) (n : ℕ) :
    (logSeries X n).1.Holds (x ^ n) ∧
      (logSeries X n).2.Holds (∑ j ∈ Finset.range n, x ^ (j + 1) / ((j : ℝ) + 1)) := by
  induction n with
  | zero =>
    exact ⟨by simpa only [logSeries, pow_zero, Int.cast_one] using exact_sound 1 bits,
      by simpa only [logSeries, Finset.range_zero, Finset.sum_empty, Int.cast_zero] using
        exact_sound 0 bits⟩
  | succ n ih =>
    have hp := mul_sound ih.1 hx
    have hp' : ((logSeries X n).1.mul X).Holds (x^(n+1)) := by simpa only [pow_succ] using hp
    rw [logSeries, Finset.sum_range_succ]
    refine ⟨hp', add_sound ih.2 ?_⟩
    simpa only [Nat.cast_succ] using divNat_sound hp' (Nat.succ_pos n)

/-- Enclose the logarithm of `1 - x` using the regime `|x| ≤ 1/2`. -/
def logSmallBounds (X : DyadicBounds bits) (terms : ℕ) : DyadicBounds bits :=
  (logSeries X terms).2.neg.widen (rational 1 ((2 : ℕ)^terms) bits)

theorem logSmallBounds_sound {X : DyadicBounds bits} {x : ℝ}
    (hx : X.Holds x) (hsmall : |x| ≤ 1 / 2) (terms : ℕ) :
    (logSmallBounds X terms).Holds (Real.log (1 - x)) := by
  let p := ∑ j ∈ Finset.range terms, x ^ (j + 1) / ((j : ℝ) + 1)
  have hp : (logSeries X terms).2.neg.Holds (-p) := neg_sound (logSeries_sound hx terms).2
  have habs : |x| < 1 := by linarith
  have hhalf : (1 / 2 : ℝ) ≤ 1 - |x| := by linarith
  have hpow : |x| ^ (terms + 1) ≤ (1 / 2 : ℝ) ^ (terms + 1) :=
    pow_le_pow_left₀ (abs_nonneg _) hsmall _
  have hbound : |x| ^ (terms + 1) / (1 - |x|) ≤ 1 / (2 : ℝ)^terms := by
    calc
      _ ≤ |x| ^ (terms + 1) / (1 / 2) :=
        div_le_div_of_nonneg_left (pow_nonneg (abs_nonneg _) _) (by norm_num) hhalf
      _ ≤ (1 / 2 : ℝ)^ (terms + 1) / (1 / 2) :=
        div_le_div_of_nonneg_right hpow (by norm_num)
      _ = _ := by rw [pow_succ, mul_div_cancel_right₀ _ (by norm_num : (1 / 2 : ℝ) ≠ 0), one_div_pow]
  have he : |Real.log (1 - x) - (-p)| ≤ 1 / (2 : ℝ)^terms := by
    rw [sub_neg_eq_add, add_comm]
    exact (Real.abs_log_sub_add_sum_range_le habs terms).trans hbound
  have hr : (rational 1 ((2 : ℕ)^terms) bits).Holds (1 / (2 : ℝ)^terms) := by
    simpa using rational_sound 1 ((2 : ℕ)^terms) (by positivity) bits
  exact widen_sound hp hr he

/-- Evaluate the logarithm of a positive interval. The caller supplies
the number of doublings, and the small-argument test is checked. -/
def logBounds (X : DyadicBounds bits) (terms doublings : ℕ) : Option (DyadicBounds bits) :=
  let scaled := (exact ((2 : ℕ)^doublings) bits).mul X
  let u := (exact 1 bits).add scaled.neg
  if -scaleAt bits ≤ 2 * u.lo ∧ 2 * u.hi ≤ scaleAt bits then
    let halfLog := logSmallBounds (rational 1 2 bits) terms
    some ((logSmallBounds u terms).add ((exact doublings bits).mul halfLog))
  else none

theorem logBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {terms doublings : ℕ}
    (hx : X.Holds x) (hx0 : 0 < x) (h : logBounds X terms doublings = some Y) :
    Y.Holds (Real.log x) := by
  let r := (2 : ℝ)^doublings * x
  let scaled := (exact ((2 : ℕ)^doublings) bits).mul X
  let u := (exact 1 bits).add scaled.neg
  let halfLog := logSmallBounds (rational 1 2 bits) terms
  have hr : scaled.Holds r := by
    simpa [r, scaled] using mul_sound (exact_sound ((2 : ℕ)^doublings) bits) hx
  have hOne : (exact 1 bits).Holds (1 : ℝ) := by simpa using exact_sound 1 bits
  have hu : u.Holds (1 - r) := by
    simpa only [u, sub_eq_add_neg] using add_sound hOne (neg_sound hr)
  change (if -scaleAt bits ≤ 2 * u.lo ∧ 2 * u.hi ≤ scaleAt bits then
    some ((logSmallBounds u terms).add ((exact doublings bits).mul halfLog)) else none) =
      some Y at h
  by_cases hc : -scaleAt bits ≤ 2 * u.lo ∧ 2 * u.hi ≤ scaleAt bits
  · rw [ite_eq_left hc] at h
    have hY := Option.some.inj h
    rw [← hY]
    have hs := scaleAt_pos bits
    have lo : -(scaleAt bits : ℝ) ≤ 2 * (u.lo : ℝ) := by exact_mod_cast hc.1
    have hi : 2 * (u.hi : ℝ) ≤ (scaleAt bits : ℝ) := by exact_mod_cast hc.2
    have hsmall : |1 - r| ≤ 1 / 2 := by
      apply abs_le.2
      constructor
      · apply le_of_mul_le_mul_left _ hs
        nlinarith only [lo, hu.1]
      · apply le_of_mul_le_mul_left _ hs
        nlinarith only [hi, hu.2]
    have hh : (rational 1 2 bits).Holds (1 / 2 : ℝ) := by
      simpa using rational_sound 1 2 (by decide) bits
    have hl := logSmallBounds_sound hh (by norm_num : |(1 / 2 : ℝ)| ≤ 1 / 2) terms
    have heq : Real.log (1 - (1 - r)) + (doublings : ℝ) * Real.log (1 - 1/2) = Real.log x := by
      have ht : (1 - 1/2 : ℝ) = (2 : ℝ)⁻¹ := by norm_num
      rw [sub_sub_cancel, ht, Real.log_inv]
      dsimp only [r]
      rw [Real.log_mul (by positivity) hx0.ne', Real.log_pow]
      ring
    rw [← heq]
    exact add_sound (logSmallBounds_sound hu hsmall terms) (mul_sound
      (by simpa using exact_sound doublings bits) hl)
  · rw [ite_eq_right hc] at h
    cases h

example : (logBounds (rational 1 8 128) 144 2).isSome = true := by decide

end Transformer.Rotate90.CapriMini.DyadicBounds
