module

public import Mathlib.Algebra.Field.ZMod
public import TauCeti.Analysis.SpecialFunctions.LogIntegral.Basic
public import TauCeti.NumberTheory.Chebyshev.ResidueClass
import Mathlib.NumberTheory.AbelSummation
import Mathlib.NumberTheory.LSeries.WeakPNT

/-!
# Prime numerators in division modulo 97

Fix a nonzero denominator and count prime numerators up to a real cutoff by their quotient.
A nonzero quotient picks one reduced residue class. The logarithmic-integral normalization
is that of Lee's Corollary 1.1, with lower endpoint 2.
-/

public section

open Asymptotics Filter Finset MeasureTheory Set
open scoped Interval
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The number of prime numerators at most `x` giving quotient `q` at denominator `b`. -/
noncomputable def primeDivisionCount (b q : ZMod 97) (x : ℝ) : ℕ :=
  ((Nat.primesLE ⌊x⌋₊).filter fun (p : ℕ) => (p : ZMod 97) / b = q).card

theorem primeDivisionCount_def (b q : ZMod 97) (x : ℝ) :
    primeDivisionCount b q x =
      ((Nat.primesLE ⌊x⌋₊).filter fun (p : ℕ) => (p : ZMod 97) / b = q).card := (rfl)

/-- For a nonzero denominator, division selects the progression of residue `b * q`. -/
theorem primeDivisionCount_eq_primeCountAP (b q : ZMod 97) (hb : b ≠ 0) (x : ℝ) :
    primeDivisionCount b q x = Chebyshev.primeCountAP 97 (b * q) x := by
  rw [primeDivisionCount, Chebyshev.primeCountAP_def]
  apply congrArg Finset.card
  ext p
  simp [div_eq_iff hb, mul_comm]

/-- The zero quotient counts only the prime 97, including the endpoint. -/
theorem primeDivisionCount_zero (b : ZMod 97) (hb : b ≠ 0) (x : ℝ) :
    primeDivisionCount b 0 x = if (97 : ℝ) ≤ x then 1 else 0 := by
  rw [primeDivisionCount_eq_primeCountAP b 0 hb, mul_zero]
  exact Chebyshev.primeCountAP_zero_of_prime (by decide : Nat.Prime 97) x

example : primeDivisionCount 3 0 97 = 1 := by
  rw [primeDivisionCount_zero 3 (by decide : (3 : ZMod 97) ≠ 0)]
  simp

private theorem classCoprime {r : ZMod 97} (hr : r ≠ 0) : r.val.Coprime 97 := by
  refine ((show Nat.Prime 97 by decide).coprime_iff_not_dvd.mpr ?_).symm
  intro hd
  exact hr ((ZMod.val_eq_zero r).mp (Nat.eq_zero_of_dvd_of_lt hd (ZMod.val_lt r)))

/-- In a nonzero quotient class the leading term is `x / (96 * log x)`.
This follows from Mathlib's prime number theorem in arithmetic progressions. -/
theorem primeDivisionCount_isEquivalent (b q : ZMod 97) (hb : b ≠ 0) (hq : q ≠ 0) :
    (fun x : ℝ => (primeDivisionCount b q x : ℝ)) ~[atTop]
      (fun x => x / (96 * Real.log x)) := by
  have h := Nat.isEquivalent_card_prime_modEq (classCoprime (mul_ne_zero hb hq))
  have hφ : Nat.totient 97 = 96 := by decide
  have hc (x : ℝ) :
      primeDivisionCount b q x =
        (Finset.Ioc 0 ⌊x⌋₊ |>.filter fun p => p.Prime ∧ p ≡ (b * q).val [MOD 97]).card := by
    rw [primeDivisionCount_eq_primeCountAP b q hb, Chebyshev.primeCountAP_def]
    apply congrArg Finset.card
    ext p
    rw [Finset.mem_filter, Finset.mem_filter, Nat.mem_primesLE, Finset.mem_Ioc,
      ← ZMod.natCast_eq_natCast_iff, ZMod.natCast_zmod_val]
    constructor
    · rintro ⟨⟨hle, hp⟩, hclass⟩
      exact ⟨⟨hp.pos, hle⟩, hp, hclass⟩
    · rintro ⟨⟨_, hle⟩, hp, hclass⟩
      exact ⟨⟨hle, hp⟩, hclass⟩
  simpa only [hc, hφ, Nat.cast_ofNat] using h

example : (fun x : ℝ => (primeDivisionCount 3 2 x : ℝ)) ~[atTop]
    (fun x => x / (96 * Real.log x)) :=
  primeDivisionCount_isEquivalent 3 2 (by decide) (by decide)

private theorem primeCountAP_eq_thetaAP (r : ZMod 97) {x : ℝ} (hx : 2 ≤ x) :
    (Chebyshev.primeCountAP 97 r x : ℝ) = Chebyshev.thetaAP 97 r x / Real.log x +
      ∫ t in 2..x, Chebyshev.thetaAP 97 r t / (t * Real.log t ^ 2) := by
  let c (n : ℕ) : ℝ := if n.Prime ∧ (n : ZMod 97) = r then Real.log n else 0
  let f (t : ℝ) : ℝ := (Real.log t)⁻¹
  have hset (t : ℝ) :
      (Finset.Icc 0 ⌊t⌋₊).filter (fun (n : ℕ) => n.Prime ∧ (n : ZMod 97) = r) =
        (Nat.primesLE ⌊t⌋₊).filter (fun (n : ℕ) => (n : ZMod 97) = r) := by
    ext n
    simp [Nat.mem_primesLE, and_assoc]
  have hsum (t : ℝ) : ∑ n ∈ Finset.Icc 0 ⌊t⌋₊, c n = Chebyshev.thetaAP 97 r t := by
    rw [Chebyshev.thetaAP_def, ← hset, Finset.sum_filter]
  have hcount : ∑ n ∈ Finset.Icc 0 ⌊x⌋₊, f n * c n = Chebyshev.primeCountAP 97 r x := by
    rw [Chebyshev.primeCountAP_def, ← hset, Finset.card_eq_sum_ones, Nat.cast_sum, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro n _
    by_cases hn : n.Prime ∧ (n : ZMod 97) = r
    · have hlog : Real.log n ≠ 0 := ne_of_gt (Real.log_pos (by exact_mod_cast hn.1.one_lt))
      simp [c, f, hn, hlog]
    · simp [c, hn]
  have hf (t : ℝ) (ht : t ∈ Set.Icc 2 x) : Real.log t ≠ 0 :=
    ne_of_gt (Real.log_pos (by linarith [ht.1]))
  have hdiff : ∀ t ∈ Set.Icc 2 x, DifferentiableAt ℝ f t := by
    intro t ht
    have ht0 : t ≠ 0 := by linarith [ht.1]
    exact (Real.differentiableAt_log ht0).inv (hf t ht)
  have hderiv : IntegrableOn (deriv f) (Set.Icc 2 x) := by
    refine ContinuousOn.integrableOn_Icc fun t ht => ?_
    unfold f
    rw [Real.deriv_inv_log]
    have ht0 : t ≠ 0 := by linarith [ht.1]
    have hlog := pow_ne_zero 2 (hf t ht)
    exact (show ContinuousAt (fun s : ℝ => -s⁻¹ / Real.log s ^ 2) t by fun_prop).continuousWithinAt
  have h := sum_mul_eq_sub_integral_mul₁ c (f := f) (by simp [c]) (by simp [c]) x hdiff hderiv
  rw [hcount, ← intervalIntegral.integral_of_le hx] at h
  simp_rw [hsum] at h
  have hi : (∫ t in 2..x, deriv f t * Chebyshev.thetaAP 97 r t) =
      -(∫ t in 2..x, Chebyshev.thetaAP 97 r t / (t * Real.log t ^ 2)) := by
    rw [← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr fun t _ => ?_
    simp only [f, Real.deriv_inv_log_apply, div_eq_mul_inv, mul_inv_rev]
    ring
  rw [hi, sub_neg_eq_add] at h
  simpa only [f, div_eq_mul_inv, mul_comm (Real.log x)⁻¹] using h

/-- The exact remainder after Abel summation in one residue class modulo 97.
Source: Lee, arXiv:2301.13457, §5.2, with the lower endpoint of the integral at 2. -/
theorem primeCountAP_sub_logIntegral_eq (r : ZMod 97) {x : ℝ} (hx : 2 ≤ x) :
    (Chebyshev.primeCountAP 97 r x : ℝ) - logIntegral x / 96 =
      (Chebyshev.thetaAP 97 r x - x / 96) / Real.log x +
      (∫ t in 2..x, (Chebyshev.thetaAP 97 r t - t / 96) / (t * Real.log t ^ 2)) +
      2 / (96 * Real.log 2) := by
  have hx' : 1 < x := by linarith
  have hsplit := TauCeti.Real.integral_div_mul_log_sq_eq_sub_add (1 / 96)
    one_lt_two hx' (Chebyshev.thetaAP_mono 97 r).intervalIntegrable
  have hδ (t : ℝ) : (1 / 96 : ℝ) * t = t / 96 := by ring
  simp_rw [hδ] at hsplit
  have hLi := TauCeti.Real.integral_inv_log_sq_eq_logIntegral_sub_div_log_sub one_lt_two hx'
  rw [TauCeti.Real.logIntegral_two] at hLi
  rw [primeCountAP_eq_thetaAP r hx, hsplit, hLi, sub_div]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

example := primeCountAP_sub_logIntegral_eq (6 : ZMod 97) (x := 2) le_rfl

end Transformer.Grokking.FiniteRecovery
