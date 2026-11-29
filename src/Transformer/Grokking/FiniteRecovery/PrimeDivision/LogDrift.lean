module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDCoordinates
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Transformer.GRH

/-!
# Logarithmic drift of a quotient coordinate

For a fresh binomial count of hits, the unit-step update is a scalar
multiplication in each quotient coordinate. The expected logarithm of
its absolute value determines the almost-sure exponential rate.
-/

@[expose] public section

open Filter Finset
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

/-- The magnitude of the error multiplier when a batch contains k hits. -/
noncomputable def primeBatchMultiplierAbs97 (m k : ℕ) : ℝ :=
  |1 - 96 * (k : ℝ) / m|

/-- The first logarithmic moment of the absolute multiplier. Its continuity
in the class probability allows strict signs to transfer from the uniform law. -/
noncomputable def primeBatchLogDrift97 (m : ℕ) (p : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (m + 1), (m.choose k : ℝ) * p ^ k * (1 - p) ^ (m - k) *
    Real.log (primeBatchMultiplierAbs97 m k)

theorem continuous_primeBatchLogDrift97 (m : ℕ) : Continuous (primeBatchLogDrift97 m) := by
  unfold primeBatchLogDrift97
  fun_prop

/-- Subcritical batch sizes below 96 have no zero multiplier. -/
theorem primeBatchMultiplierAbs97_pos {m : ℕ} (hm : 0 < m) (hm' : m < 96) (k : ℕ) :
    0 < primeBatchMultiplierAbs97 m k := by
  apply abs_pos.mpr
  intro h
  have hp : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hx : (m : ℝ) = 96 * k := by
    have h' : 96 * (k : ℝ) / m = 1 := by linarith
    simpa [eq_comm] using (div_eq_iff hp.ne').mp h'
  have he : m = 96 * k := by exact_mod_cast hx
  omega

/-- Batches of size at most 48 cannot decrease a nonzero coordinate. -/
theorem one_le_primeBatchMultiplierAbs97_of_le_fortyEight {m : ℕ} (hm : 0 < m)
    (hm' : m ≤ 48) (k : ℕ) : 1 ≤ primeBatchMultiplierAbs97 m k := by
  cases k with
  | zero => simp [primeBatchMultiplierAbs97]
  | succ k =>
    have hm₀ : (0 : ℝ) < m := Nat.cast_pos.mpr hm
    have hm₁ : (m : ℝ) ≤ 48 := by exact_mod_cast hm'
    have hk : (1 : ℝ) ≤ k + 1 := by linarith [Nat.cast_nonneg (α := ℝ) k]
    have h : 2 ≤ 96 * ((k : ℝ) + 1) / m := (le_div_iff₀ hm₀).mpr (by linarith)
    rw [primeBatchMultiplierAbs97, Nat.cast_succ, abs_of_nonpos (by linarith)]
    linarith

/-- The integer numerator of the magnitude is useful for rational certificates. -/
def primeBatchMultiplierNumerator97 (m k : ℕ) : ℕ := ((m : ℤ) - 96 * (k : ℤ)).natAbs

theorem primeBatchMultiplierAbs97_eq_ratio {m : ℕ} (hm : 0 < m) (k : ℕ) :
    primeBatchMultiplierAbs97 m k = (primeBatchMultiplierNumerator97 m k : ℝ) / m := by
  have hm₀ : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  calc
    primeBatchMultiplierAbs97 m k = |((m : ℝ) - 96 * k) / m| := by
      rw [primeBatchMultiplierAbs97, sub_div, div_self hm₀.ne']
    _ = _ := by
      simp only [abs_div, abs_of_pos hm₀, primeBatchMultiplierNumerator97, Nat.cast_natAbs,
        Int.cast_sub, Int.cast_mul, Int.cast_natCast, Int.cast_ofNat, Int.cast_abs]

example := primeBatchMultiplierAbs97_pos (m := 57) (by decide) (by decide) 1
example := one_le_primeBatchMultiplierAbs97_of_le_fortyEight (m := 48) (by decide) (by decide) 2
example := primeBatchMultiplierAbs97_eq_ratio (m := 57) (by decide) 1

local notation "Units97" => (ZMod 97)ˣ

/-- GRH gives convergence of every normalized class count to the uniform probability. -/
theorem tendsto_primeDivisionFrequency97_of_grh (grh : DirichletLZerosOnLine) (b q : Units97) :
    Tendsto (primeDivisionFrequency97 b q) atTop (𝓝 (1 / 96)) := by
  apply Metric.tendsto_nhds.mpr
  intro ε hε
  filter_upwards [eventually_primeDivisionRelativeError97_lt_of_grh grh
    (show 0 < 96 * ε by positivity)] with x hx
  rw [Real.dist_eq, show primeDivisionFrequency97 b q x - 1 / 96 =
    (96 * primeDivisionFrequency97 b q x - 1) / 96 by ring, abs_div, abs_of_pos (show (0 : ℝ) < 96 by norm_num)]
  exact (div_lt_iff₀ (by norm_num)).mpr
    ((abs_primeDivisionFrequency97_le b q x).trans_lt (hx b) |>.trans_eq (mul_comm _ _))

example := tendsto_primeDivisionFrequency97_of_grh Transformer.GRH.LFunction_eq_zero_re 1 1

end Transformer.Grokking.FiniteRecovery
