module

public import Transformer.Grokking.FiniteRecovery.CapriMiniDirection
public import Transformer.Rotate90.CapriMini.Bounds

/-!
# Exact rational coefficients for the seed-11 WSD prefix

The first 120 updates warm up to 3/25 and the rate stays there through
update 4,800. The bias denominators use integer powers of the exact
rational betas for every such update.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90.CapriMini
open Transformer.Grokking.AdamW

/-- The WSD prefix rate at a zero-based completed-update count. -/
def prefixRateBounds (bits completed : ℕ) : DyadicBounds bits :=
  .rational (min 120 (completed + 1) : ℕ) 1000 bits

theorem prefixRate_eq (t : ℕ) (ht : t < 4800) :
    seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (t + 1) =
      (min 120 (t + 1) : ℕ) / (1000 : ℝ) := by
  have hguard : ¬4800 < t + 1 := by omega
  simp [seed11Wsd, Rotate90.CapriMini.wsd, Schedule.rate, Schedule.cooldownStart,
    Schedule.warmup, hguard]
  by_cases h : t + 1 ≤ 120
  · have hh : (t : ℝ) + 1 ≤ 120 := by exact_mod_cast h
    rw [min_eq_right hh, min_eq_right (show ((t : ℝ) + 1) / 120 ≤ 1 by linarith)]
    ring
  · have hh : (120 : ℝ) ≤ t + 1 := by exact_mod_cast (show 120 ≤ t + 1 by omega)
    rw [min_eq_left hh, min_eq_left (show (1 : ℝ) ≤ (t + 1) / 120 by linarith)]
    norm_num

theorem prefixRateBounds_sound (bits t : ℕ) (ht : t < 4800) :
    (prefixRateBounds bits t).Holds
      (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (t + 1)) := by
  rw [prefixRate_eq t ht]
  simpa only [prefixRateBounds, Int.cast_natCast, Int.cast_ofNat] using
    DyadicBounds.rational_sound (min 120 (t + 1) : ℕ) 1000 (by decide) bits

/-- Exact rational enclosure for the bias denominator at the new clock. -/
def biasBounds (bits clock : ℕ) (numerator denominator : ℤ) : DyadicBounds bits :=
  .rational (denominator^(clock + 1) - numerator^(clock + 1)) (denominator^(clock + 1)) bits

theorem biasBounds_sound (bits clock : ℕ) (numerator denominator : ℤ) (hd : 0 < denominator) :
    (biasBounds bits clock numerator denominator).Holds
      (1 - ((numerator : ℝ) / denominator) ^ (clock + 1)) := by
  have hp : (0 : ℤ) < denominator^(clock + 1) := pow_pos hd _
  have hdR : 0 < (denominator : ℝ) := by exact_mod_cast hd
  have hb := DyadicBounds.rational_sound
    (denominator^(clock + 1) - numerator^(clock + 1)) (denominator^(clock + 1)) hp bits
  simpa only [biasBounds, Int.cast_sub, Int.cast_pow, sub_div, div_pow,
    div_self (pow_ne_zero _ hdR.ne')] using hb

example : seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget 4800 = 3 / 25 :=
  (prefixRate_eq 4799 (by decide)).trans (by norm_num)

end Transformer.Grokking.FiniteRecovery.CapriMini
