module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.LogDrift
import Transformer.Rotate90.CapriMini.LogBounds
import Transformer.GRH

/-!
# Exact signs of the binomial logarithmic drift

The certified logarithm implementation reduces each rational argument to
the interval around one where its series estimate applies. Multiplication
by 96^m gives integer binomial weights at the uniform law.
-/

public section

open Filter Finset
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

open Transformer.Rotate90.CapriMini.DyadicBounds

local notation "Bound" => Transformer.Rotate90.CapriMini.DyadicBounds 48

private def logDoublings (d : ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | fuel + 1, n => if d ≤ 2 * n then 0 else logDoublings d fuel (2 * n) + 1

private def logRatioBound (n d : ℕ) : Option Bound :=
  if n ≤ d then logBounds (rational n d 48) 20 (logDoublings d 12 n)
  else (logBounds (rational d n 48) 20 (logDoublings n 12 d)).map neg

private theorem logRatioBound_sound {n d : ℕ} (hn : 0 < n) (hd : 0 < d) {B : Bound}
    (h : logRatioBound n d = some B) : B.Holds (Real.log ((n : ℝ) / d)) := by
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn
  have hd₀ : (0 : ℝ) < d := by exact_mod_cast hd
  unfold logRatioBound at h
  split at h
  · have hr : (rational n d 48).Holds ((n : ℝ) / d) := by
      simpa using rational_sound n d (by exact_mod_cast hd) 48
    exact logBounds_sound hr (div_pos hn₀ hd₀) h
  · cases he : logBounds (rational d n 48) 20 (logDoublings n 12 d) with
    | none => simp [he] at h
    | some C =>
      simp only [he, Option.map_some, Option.some.injEq] at h
      subst B
      have hr : (rational d n 48).Holds ((d : ℝ) / n) := by
        simpa using rational_sound d n (by exact_mod_cast hn) 48
      have hc := neg_sound (logBounds_sound hr (div_pos hd₀ hn₀) he)
      simpa only [Real.log_div hn₀.ne' hd₀.ne', Real.log_div hd₀.ne' hn₀.ne', neg_sub] using hc

private def scaledBinomialWeight (m k : ℕ) : ℕ :=
  m.factorial / (k.factorial * (m - k).factorial) * 95 ^ (m - k)

private def logMultiplierBound (m k : ℕ) : Option Bound :=
  if 8 ≤ k then some ⟨0, 96 * scaleAt 48⟩
  else logRatioBound (primeBatchMultiplierNumerator97 m k) m

private theorem logMultiplierBound_sound {m k : ℕ} (hm : 0 < m) (hm' : m < 96) (hk : k ≤ m)
    {B : Bound} (h : logMultiplierBound m k = some B) :
    B.Holds (Real.log (primeBatchMultiplierAbs97 m k)) := by
  unfold logMultiplierBound at h
  split at h
  · rename_i htail
    have he := Option.some.inj h
    subst B
    have hm₀ : 0 < (m : ℝ) := by exact_mod_cast hm
    have hm₁ : (m : ℝ) ≤ 95 := by exact_mod_cast (show m ≤ 95 by omega)
    have hk' : (k : ℝ) ≤ m := by exact_mod_cast hk
    have ht : (8 : ℝ) ≤ k := by exact_mod_cast htail
    have h₁ : 2 ≤ 96 * (k : ℝ) / m := (le_div_iff₀ hm₀).mpr (by linarith)
    have h₂ : 96 * (k : ℝ) / m ≤ 96 := (div_le_iff₀ hm₀).mpr (by linarith)
    have harg : 1 ≤ primeBatchMultiplierAbs97 m k := by
      rw [primeBatchMultiplierAbs97, abs_of_nonpos (by linarith)]
      linarith
    have harg' : primeBatchMultiplierAbs97 m k ≤ 95 := by
      rw [primeBatchMultiplierAbs97, abs_of_nonpos (by linarith)]
      linarith
    have hlog : Real.log (primeBatchMultiplierAbs97 m k) ≤ 96 :=
      (Real.log_le_sub_one_of_pos (zero_lt_one.trans_le harg)).trans (by linarith)
    change (↑(0 : ℤ) : ℝ) ≤ (scaleAt 48 : ℝ) * _ ∧ (scaleAt 48 : ℝ) * _ ≤ ↑(96 * scaleAt 48)
    push_cast
    exact ⟨mul_nonneg (scaleAt_pos 48).le (Real.log_nonneg harg),
      (mul_le_mul_of_nonneg_left hlog (scaleAt_pos 48).le).trans_eq (mul_comm _ _)⟩
  · have hp := primeBatchMultiplierAbs97_pos hm hm' k
    rw [primeBatchMultiplierAbs97_eq_ratio hm] at hp
    have hn : 0 < primeBatchMultiplierNumerator97 m k := by
      by_contra! hzero
      simp [Nat.eq_zero_of_le_zero hzero] at hp
    rw [primeBatchMultiplierAbs97_eq_ratio hm]
    exact logRatioBound_sound hn hm h

private def scaledDriftBounds (m : ℕ) : ℕ → Option Bound
  | 0 => some (exact 0 48)
  | n + 1 => do
    let old ← scaledDriftBounds m n
    let term ← logMultiplierBound m n
    return old.add ((exact (scaledBinomialWeight m n) 48).mul term)

private theorem scaledDriftBounds_sound {m : ℕ} (hm : 0 < m) (hm' : m < 96)
    (n : ℕ) (hn : n ≤ m + 1) {B : Bound} (h : scaledDriftBounds m n = some B) :
    B.Holds (∑ k ∈ Finset.range n, (scaledBinomialWeight m k : ℝ) *
      Real.log (primeBatchMultiplierAbs97 m k)) := by
  induction n generalizing B with
  | zero =>
    simp only [scaledDriftBounds, Option.some.injEq] at h
    subst B
    simpa using exact_sound 0 48
  | succ k ih =>
    cases hB : scaledDriftBounds m k with
    | none => simp [scaledDriftBounds, hB] at h
    | some A =>
      cases hL : logMultiplierBound m k with
      | none => simp [scaledDriftBounds, hB, hL] at h
      | some L =>
        simp only [scaledDriftBounds, hB, hL] at h
        change some (A.add ((exact (scaledBinomialWeight m k) 48).mul L)) = some B at h
        have hEq := Option.some.inj h
        subst B
        have hl := logMultiplierBound_sound hm hm' (by omega : k ≤ m) hL
        rw [Finset.sum_range_succ]
        exact add_sound (ih (by omega) hB) (mul_sound (by simpa using exact_sound (scaledBinomialWeight m k) 48) hl)

private theorem scaledDrift_eq (m : ℕ) :
    (96 : ℝ) ^ m * primeBatchLogDrift97 m (1 / 96) =
      ∑ k ∈ Finset.range (m + 1), (scaledBinomialWeight m k : ℝ) *
        Real.log (primeBatchMultiplierAbs97 m k) := by
  rw [primeBatchLogDrift97, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k hk
  have hkm : k ≤ m := by simpa using hk
  rw [show (96 : ℝ) ^ m = 96 ^ k * 96 ^ (m - k) by rw [← pow_add, Nat.add_sub_of_le hkm]]
  have hweight : scaledBinomialWeight m k = m.choose k * 95 ^ (m - k) := by
    rw [scaledBinomialWeight, Nat.choose_eq_factorial_div_factorial hkm]
  simp only [hweight, Nat.cast_mul, Nat.cast_pow]
  rw [show (1 : ℝ) - 1 / 96 = 95 / 96 by norm_num, div_pow, div_pow]
  field_simp
  ring

private def positiveDriftChecked (m : ℕ) : Bool :=
  ((scaledDriftBounds m (m + 1)).map fun B => decide (0 < B.lo)).getD false

private def negativeDriftChecked (m : ℕ) : Bool :=
  ((scaledDriftBounds m (m + 1)).map fun B => decide (B.hi < 0)).getD false

set_option maxRecDepth 16384 in
set_option maxHeartbeats 0 in
private theorem positive_uniform_checked : ∀ i : Fin 8, positiveDriftChecked (49 + i.val) = true := by
  decide

set_option maxRecDepth 16384 in
set_option maxHeartbeats 0 in
private theorem negative_uniform_checked : ∀ i : Fin 39, negativeDriftChecked (57 + i.val) = true := by
  decide

/-- The uniform log drift is strictly positive for sizes 49 through 56. -/
theorem primeBatchLogDrift97_uniform_pos {m : ℕ} (hm : 49 ≤ m) (hm' : m ≤ 56) :
    0 < primeBatchLogDrift97 m (1 / 96) := by
  have h := positive_uniform_checked ⟨m - 49, by omega⟩
  rw [show 49 + (m - 49) = m by omega] at h
  cases hB : scaledDriftBounds m (m + 1) with
  | none => simp [positiveDriftChecked, hB] at h
  | some B =>
    have hlo : 0 < B.lo := by simpa [positiveDriftChecked, hB] using h
    have hlo' : (0 : ℝ) < B.lo := by exact_mod_cast hlo
    have hsound := (scaledDriftBounds_sound (by omega) (by omega) _ le_rfl hB).1
    rw [← scaledDrift_eq] at hsound
    have hs := hlo'.trans_le hsound
    have hp : 0 < (scaleAt 48 : ℝ) * 96 ^ m := mul_pos (scaleAt_pos 48) (by positivity)
    exact pos_of_mul_pos_right (by simpa only [mul_assoc] using hs) hp.le

/-- The uniform log drift is strictly negative for sizes 57 through 95. -/
theorem primeBatchLogDrift97_uniform_neg {m : ℕ} (hm : 57 ≤ m) (hm' : m ≤ 95) :
    primeBatchLogDrift97 m (1 / 96) < 0 := by
  have h := negative_uniform_checked ⟨m - 57, by omega⟩
  rw [show 57 + (m - 57) = m by omega] at h
  cases hB : scaledDriftBounds m (m + 1) with
  | none => simp [negativeDriftChecked, hB] at h
  | some B =>
    have hhi : B.hi < 0 := by simpa [negativeDriftChecked, hB] using h
    have hhi' : (B.hi : ℝ) < 0 := by exact_mod_cast hhi
    have hsound := (scaledDriftBounds_sound (by omega) (by omega) _ le_rfl hB).2
    rw [← scaledDrift_eq] at hsound
    have hs := hsound.trans_lt hhi'
    have hp : 0 < (scaleAt 48 : ℝ) * 96 ^ m := mul_pos (scaleAt_pos 48) (by positivity)
    exact neg_of_mul_neg_right (by simpa only [mul_assoc] using hs) hp.le

example := primeBatchLogDrift97_uniform_pos (m := 56) (by decide) (by decide)
example := primeBatchLogDrift97_uniform_neg (m := 57) (by decide) (by decide)

end Transformer.Grokking.FiniteRecovery
