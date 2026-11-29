module

public import Transformer.Grokking.FiniteRecovery.CapriMiniWarmup
public import Transformer.Rotate90.CapriMini.AdamWStateBounds
public import Transformer.Rotate90.CapriMini.RationalCosineBounds

/-!
# Certified learning rates for the seed-11 cosine cooldown

The WSD cooldown in the W12 × 8 experiment starts after update 4,800
and ends at update 6,000. Its argument is a rational multiple of π.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90.CapriMini
open Transformer.Grokking.AdamW

/-- The seed-11 WSD rate at the update after `completed` steps. -/
def wsdRateBounds (bits completed : ℕ) : DyadicBounds bits :=
  if completed < 4800 then prefixRateBounds bits completed
  else if 5999 ≤ completed then .exact 0 bits
  else (DyadicBounds.rational 3 50 bits).mul
    ((DyadicBounds.exact 1 bits).add (rationalCosineBounds bits (completed + 1 - 4800) 1200))

theorem cooldownRate_eq (t : ℕ) (hstart : 4800 ≤ t) (hstop : t < 5999) :
    seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (t + 1) =
      (3 / 50) * (1 + Real.cos (Real.pi * (t + 1 - 4800 : ℕ) / 1200)) := by
  have hguard : 4800 < t + 1 := by omega
  have hmin : t + 1 ≤ 6000 := by omega
  change Schedule.rate .wsd (3/25) 6000 (t + 1) = _
  unfold Schedule.rate
  dsimp only [Schedule.cooldownStart]
  have hStart : (6000 : ℕ) - 6000 / 5 = 4800 := by decide
  have hLength : (6000 : ℕ) - 4800 = 1200 := by decide
  have hPeak : (3 / 25 : ℝ) / 2 = 3 / 50 := by norm_num
  rw [hStart, ite_eq_left (And.intro (by decide : 4800 < 6000) hguard), min_eq_left hmin]
  rw [hLength, hPeak]
  simp only [Nat.cast_ofNat]

theorem wsdRateBounds_sound (bits t : ℕ) :
    (wsdRateBounds bits t).Holds
      (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (t + 1)) := by
  by_cases hp : t < 4800
  · simpa only [wsdRateBounds, ite_eq_left hp] using prefixRateBounds_sound bits t hp
  by_cases hz : 5999 ≤ t
  · rw [wsdRateBounds, ite_eq_right hp, ite_eq_left hz]
    change (DyadicBounds.exact 0 bits).Holds (Schedule.rate .wsd (3/25) 6000 (t + 1))
    rw [wsd_rate_zero _ _ _ (by decide) (by omega)]
    simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  rw [wsdRateBounds, ite_eq_right hp, ite_eq_right hz, cooldownRate_eq t (by omega) (by omega)]
  have hcos := rationalCosineBounds_sound bits (t + 1 - 4800) 1200 (by decide) (by omega)
  have h1 : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  have hscale : (DyadicBounds.rational 3 50 bits).Holds (3 / 50 : ℝ) := by
    norm_cast
    exact DyadicBounds.rational_sound 3 50 (by decide) bits
  exact DyadicBounds.mul_sound hscale (DyadicBounds.add_sound h1 hcos)

def wsdCoefficients (bits completed : ℕ) : AdamWStepCoefficients bits where
  beta1 := .rational 9 10 bits
  beta2 := .rational 95 100 bits
  epsilon := .rational 1 100000000 bits
  decay := .rational 1 10000 bits
  rate := wsdRateBounds bits completed
  correction1 := biasBounds bits completed 9 10
  correction2 := biasBounds bits completed 95 100

theorem wsdCoefficients_sound (bits t : ℕ) :
    (wsdCoefficients bits t).Encloses (9 / 10) (95 / 100) (1 / 100000000) (1 / 10000)
      (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (t + 1)) t := by
  exact ⟨by simpa [wsdCoefficients] using
      DyadicBounds.rational_sound 9 10 (by decide) bits,
    by simpa [wsdCoefficients] using
      DyadicBounds.rational_sound 95 100 (by decide) bits,
    by simpa [wsdCoefficients] using
      DyadicBounds.rational_sound 1 100000000 (by decide) bits,
    by simpa [wsdCoefficients] using
      DyadicBounds.rational_sound 1 10000 (by decide) bits,
    wsdRateBounds_sound bits t,
    by simpa only [wsdCoefficients, Int.cast_ofNat] using
      biasBounds_sound bits t 9 10 (by decide),
    by simpa only [wsdCoefficients, Int.cast_ofNat] using
      biasBounds_sound bits t 95 100 (by decide)⟩

example : seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget 5400 = 3 / 50 := by
  have h := cooldownRate_eq 5399 (by decide) (by decide)
  norm_num at h
  rw [h, show Real.pi * 600 / 1200 = Real.pi / 2 by ring, Real.cos_pi_div_two]
  norm_num

end Transformer.Grokking.FiniteRecovery.CapriMini
