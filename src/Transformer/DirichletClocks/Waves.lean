module

public import Mathlib.Algebra.Field.GeomSum
public import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar
public import Mathlib.Analysis.SpecialFunctions.Complex.Log
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.NumberTheory.LegendreSymbol.AddCharacter

/-!
# Waves on a circle and on 96 points

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *What does a shift do to a
wave?* and § *What if the circle has only 96 points?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`).

* `wave_shift`: shifting `exp(ikθ)` by `φ` multiplies it by `exp(ikφ)`.
* `wave_overlap`: `(1/2π) ∫₀^{2π} exp(ikθ) · conj(exp(imθ)) dθ` is `1` if `k = m` and `0` otherwise.
* `sum_wave`: the 96 arrows `exp(2πi·kt/96)`, `t < 96`, sum to `96` at `k = 0` and to `0` for
  `0 < k < 96`.
* `wave k t = exp(2πi·kt/96)` on `ZMod 96` (`wave_natCast`); `sum_wave_mul_conj`: the waves are
  orthogonal; `wave_expansion_iff`, `existsUnique_wave_expansion`: every function on the 96 points
  is a sum of waves in exactly one way, with the overlap `cₖ = (1/96) Σₜ f(t) · conj(wave k t)`.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Complex
open scoped ComplexConjugate Real

/-- **A shift only turns a wave**: `exp(ik(θ + φ)) = exp(ikφ) · exp(ikθ)`. -/
theorem wave_shift (k : ℤ) (θ φ : ℝ) :
    exp (I * k * (θ + φ)) = exp (I * k * φ) * exp (I * k * θ) := by
  rw [← Complex.exp_add]
  ring_nf

/-- **Waves of different frequencies have overlap 0**, and a wave has overlap 1 with itself. -/
theorem wave_overlap (k m : ℤ) :
    (1 / (2 * π) : ℂ) * ∫ θ in (0 : ℝ)..2 * π, exp (I * k * θ) * conj (exp (I * m * θ)) =
      if k = m then 1 else 0 := by
  have h : ∀ θ : ℝ, exp (I * k * θ) * conj (exp (I * m * θ)) = exp (I * ((k - m : ℤ) : ℂ) * θ) := by
    intro θ
    rw [← Complex.exp_conj, ← Complex.exp_add]
    simp only [map_mul, conj_I, map_intCast, conj_ofReal, Int.cast_sub]
    ring_nf
  simp_rw [h]
  have hπ : (π : ℂ) ≠ 0 := ofReal_ne_zero.mpr Real.pi_ne_zero
  split_ifs with hkm
  · subst hkm
    simp only [sub_self, Int.cast_zero, mul_zero, zero_mul, Complex.exp_zero,
      intervalIntegral.integral_const, sub_zero, real_smul, mul_one]
    push_cast
    field_simp
  · have hc : I * ((k - m : ℤ) : ℂ) ≠ 0 :=
      mul_ne_zero I_ne_zero (Int.cast_ne_zero.mpr (sub_ne_zero.mpr hkm))
    rw [integral_exp_mul_complex hc]
    have h2 : exp (I * ((k - m : ℤ) : ℂ) * ((2 * π : ℝ) : ℂ)) = 1 := by
      rw [← exp_int_mul_two_pi_mul_I (k - m)]
      push_cast
      ring_nf
    rw [h2]
    simp

/-- **The 96 arrows of a wave sum to 0**, unless the wave never turns (`k = 0`), when they sum to
96. The note's argument: turning every arrow by one more step `ζ = exp(2πi·k/96)` permutes them,
so `ζ · S = S`, and `ζ ≠ 1`. -/
theorem sum_wave (k : ℕ) (hk : k < 96) :
    ∑ t ∈ Finset.range 96, exp (2 * π * I * k * t / 96) = if k = 0 then 96 else 0 := by
  have hterm : ∀ t : ℕ, exp (2 * π * I * k * t / 96) = exp (2 * π * I * k / 96) ^ t := by
    intro t
    rw [← Complex.exp_natCast_mul]
    ring_nf
  simp_rw [hterm]
  split_ifs with h0
  · subst h0
    simp
  · have hne : exp (2 * π * I * k / 96) ≠ 1 := by
      intro h1
      obtain ⟨n, hn⟩ := Complex.exp_eq_one_iff.mp h1
      have h2 : (k : ℂ) = (96 * n : ℤ) := by
        have hπ : (2 * π * I : ℂ) ≠ 0 := by simp [Real.pi_ne_zero, I_ne_zero]
        push_cast
        have := congrArg (· * 96 / (2 * π * I)) hn
        field_simp at this
        linear_combination this
      have h3 : (k : ℤ) = 96 * n := by exact_mod_cast h2
      omega
    rw [geom_sum_eq hne, ← Complex.exp_natCast_mul]
    have h96 : ((96 : ℕ) : ℂ) * (2 * π * I * k / 96) = (k : ℤ) * (2 * π * I) := by
      push_cast
      ring
    rw [h96, exp_int_mul_two_pi_mul_I, sub_self, zero_div]

/-- The wave of frequency `k` on the 96 points of `ZMod 96`. -/
noncomputable def wave (k t : ZMod 96) : ℂ := ZMod.stdAddChar (k * t)

/-- On natural numbers, `wave k t = exp(2πi·kt/96)`. -/
theorem wave_natCast (k t : ℕ) : wave k t = exp (2 * π * I * k * t / 96) := by
  rw [wave, ← Nat.cast_mul, ZMod.stdAddChar_apply, ZMod.toCircle_natCast]
  push_cast
  ring_nf

/-- A shift by `s` turns the wave by `wave k s`. -/
theorem wave_add (k t s : ZMod 96) : wave k (t + s) = wave k s * wave k t := by
  rw [wave, wave, wave, mul_add, AddChar.map_add_eq_mul, mul_comm]

/-- **On 96 points the waves are orthogonal.** -/
theorem sum_wave_mul_conj (k m : ZMod 96) :
    ∑ t, wave k t * conj (wave m t) = if k = m then 96 else 0 := by
  have h : ∀ t, wave k t * conj (wave m t) = ZMod.stdAddChar (t * (k - m)) := by
    intro t
    rw [wave, wave, ← AddChar.map_neg_eq_conj, ← AddChar.map_add_eq_mul]
    ring_nf
  simp_rw [h]
  rw [AddChar.sum_mulShift _ (ZMod.isPrimitive_stdAddChar 96), ZMod.card]
  simp [sub_eq_zero]

/-- The dual orthogonality: summed over the frequency, `wave k t · conj (wave k s)` is `96` if
`t = s` and `0` otherwise. -/
theorem sum_wave_mul_conj_freq (t s : ZMod 96) :
    ∑ k, wave k t * conj (wave k s) = if t = s then 96 else 0 := by
  simp_rw [wave, mul_comm _ t, mul_comm _ s]
  exact sum_wave_mul_conj t s

/-- **Every function on the 96 points is a sum of waves, with the overlaps as the amounts.** The
expansion `f(t) = Σₖ cₖ · wave k t` holds exactly when every `cₖ` is the overlap
`(1/96) Σₜ f(t) · conj(wave k t)`: orthogonality wipes out every other term. -/
theorem wave_expansion_iff (f c : ZMod 96 → ℂ) :
    (∀ t, f t = ∑ k, c k * wave k t) ↔
      ∀ k, c k = (96 : ℂ)⁻¹ * ∑ t, f t * conj (wave k t) := by
  constructor
  · intro hf k
    have h : ∑ t, f t * conj (wave k t) = 96 * c k := calc
      ∑ t, f t * conj (wave k t) = ∑ t, ∑ j, c j * (wave j t * conj (wave k t)) := by
        simp_rw [hf, Finset.sum_mul, mul_assoc]
      _ = ∑ j, c j * ∑ t, wave j t * conj (wave k t) := by
        rw [Finset.sum_comm]
        simp_rw [Finset.mul_sum]
      _ = 96 * c k := by
        simp_rw [sum_wave_mul_conj, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
          ite_true, mul_comm]
    rw [h, ← mul_assoc, inv_mul_cancel₀ (by norm_num), one_mul]
  · intro hc t
    calc f t = (96 : ℂ)⁻¹ * ∑ s, f s * ∑ k, wave k t * conj (wave k s) := by
          simp_rw [sum_wave_mul_conj_freq, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ,
            ite_true]
          rw [mul_comm (f t), ← mul_assoc, inv_mul_cancel₀ (by norm_num), one_mul]
      _ = ∑ s, ∑ k, (96 : ℂ)⁻¹ * (f s * (wave k t * conj (wave k s))) := by
          simp_rw [Finset.mul_sum]
      _ = ∑ k, ∑ s, (96 : ℂ)⁻¹ * (f s * (wave k t * conj (wave k s))) := Finset.sum_comm
      _ = ∑ k, c k * wave k t := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [hc k, mul_assoc, Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun s _ => ?_
          ring

/-- **The expansion in waves exists and is unique** (the discrete Fourier transform). -/
theorem existsUnique_wave_expansion (f : ZMod 96 → ℂ) :
    ∃! c : ZMod 96 → ℂ, ∀ t, f t = ∑ k, c k * wave k t :=
  ⟨fun k => (96 : ℂ)⁻¹ * ∑ t, f t * conj (wave k t), (wave_expansion_iff f _).mpr fun _ => rfl,
    fun c hc => funext ((wave_expansion_iff f c).mp hc)⟩

example := sum_wave 1 (by norm_num)

example := sum_wave 0 (by norm_num)

end Transformer.DirichletClocks
