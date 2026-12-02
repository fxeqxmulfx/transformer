module

public import Transformer.Grokking.FlatSpectrum.NuclearBounds

/-!
# A nuclear lower bound from an observed matching

Source: `review/flat_spectrum.md`, *Theorem G for moduli one*. A matching
with prescribed unit phases gives orthonormal columns, also in a
rectangular matrix. Its pairing is a lower bound on the nuclear norm
of every completion of the observed entries. The same bound applies
to noisy entries without reusing an ideal minimizer as a completion.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Matrix Finset
open scoped ComplexOrder

/-- A real phase-aligned sum along distinct matched rows lower-bounds
the nuclear norm. The phases may be fixed independently of the matrix. -/
theorem matched_phase_sum_le_nuclearNorm {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (r : n ↪ m) (phase : n → ℂ) (hphase : ∀ j, ‖phase j‖ = 1) (Y : Matrix m n ℂ) :
    (∑ j, (star (phase j) * Y (r j) j).re) ≤ nuclearNorm Y := by
  classical
  let Z : Matrix m n ℂ := fun i j => if i = r j then phase j else 0
  have hZ (j : n) (i : m) : Zᴴ j i = star (Z i j) := rfl
  have hgram : Zᴴ * Z = 1 := by
    ext j k
    rw [Matrix.mul_apply, Matrix.one_apply]
    by_cases hjk : j = k
    · subst k
      rw [ite_eq_left rfl, Finset.sum_eq_single (r j)]
      · rw [hZ]
        simp only [Z, ite_eq_left rfl, Complex.star_def,
          Complex.conj_mul', hphase, one_pow, Complex.ofReal_one]
      · intro i _ hi
        rw [hZ]
        simp [Z, hi]
      · simp
    · rw [ite_eq_right hjk]
      refine Finset.sum_eq_zero fun i _ => ?_
      by_cases hi : i = r j
      · have hk : i ≠ r k := fun h => hjk (r.injective (hi.symm.trans h))
        rw [hZ]
        simp only [Z, ite_eq_right hk, mul_zero]
      · rw [hZ]
        simp only [Z, ite_eq_right hi, star_zero, zero_mul]
  have hc : IsContraction Z := by
    rw [IsContraction, hgram, sub_self]
    exact Matrix.PosSemidef.zero
  have htrace : (Zᴴ * Y).trace.re = ∑ j, (star (phase j) * Y (r j) j).re := by
    unfold Matrix.trace
    rw [Complex.re_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [Matrix.diag_apply, Matrix.mul_apply, Finset.sum_eq_single (r j)]
    · rw [hZ]
      simp only [Z, ite_eq_left rfl]
    · intro i _ hi
      rw [hZ]
      simp only [Z, ite_eq_right hi, star_zero, zero_mul]
    · simp
  rw [← htrace]
  exact (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hc Y)

/-- Choosing each matched phase from the entry itself makes the sum of
matched magnitudes a nuclear lower bound. Source: Theorem G, matching
contraction, applied to the phases of an arbitrary observed matrix. -/
theorem matched_norm_sum_le_nuclearNorm {m n : Type*} [Fintype m] [Fintype n]
    [DecidableEq n] (r : n ↪ m) (Y : Matrix m n ℂ) :
    (∑ j, ‖Y (r j) j‖) ≤ nuclearNorm Y := by
  let phase (z : ℂ) := if z = 0 then 1 else z / (‖z‖ : ℂ)
  have hn (z : ℂ) : ‖phase z‖ = 1 := by
    by_cases hz : z = 0
    · simp [phase, hz]
    · simp only [phase, ite_eq_right hz]
      rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (norm_nonneg _),
        div_self (norm_ne_zero_iff.mpr hz)]
  have hp (z : ℂ) : (star (phase z) * z).re = ‖z‖ := by
    by_cases hz : z = 0
    · simp [hz]
    · simp only [phase, ite_eq_right hz]
      rw [star_div₀, div_mul_eq_mul_div, Complex.star_def, Complex.conj_ofReal,
        Complex.conj_mul', ← Complex.ofReal_pow, ← Complex.ofReal_div, Complex.ofReal_re,
        pow_two, mul_div_cancel_right₀ _ (norm_ne_zero_iff.mpr hz)]
  simpa only [hp] using
    matched_phase_sum_le_nuclearNorm r (fun j => phase (Y (r j) j)) (fun _ => hn _) Y

example (Y : Matrix (Fin 2) (Fin 2) ℂ) :=
  matched_norm_sum_le_nuclearNorm (Function.Embedding.refl (Fin 2)) Y

example (Y : Matrix (Fin 2) (Fin 2) ℂ) :=
  matched_phase_sum_le_nuclearNorm (Function.Embedding.refl (Fin 2)) (fun _ => 1)
    (fun _ => norm_one) Y

end Transformer.Grokking.FlatSpectrum
