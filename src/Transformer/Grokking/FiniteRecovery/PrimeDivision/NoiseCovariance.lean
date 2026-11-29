module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseFreshness

/-!
# Correlations between noisy quotient errors

The centered innovation has zero correlation with the past.
Every additional epoch multiplies the cross moment by the mean multiplier.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem integral_mul_noisyQuotientError97_succ (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hmA : ∀ t, Measurable (A t)) (hmZ : ∀ t, Measurable (Z t))
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ)
    (hmeanZ : ∀ t, (∫ ω, Z t ω ∂μ) = 0) {s t : ℕ} (hst : s ≤ t) :
    (∫ ω, noisyQuotientError97 A Z e₀ s ω * noisyQuotientError97 A Z e₀ (t + 1) ω ∂μ) =
      (∫ ω, A t ω ∂μ) *
        (∫ ω, noisyQuotientError97 A Z e₀ s ω * noisyQuotientError97 A Z e₀ t ω ∂μ) := by
  let E := noisyQuotientError97 A Z e₀
  have hE (k : ℕ) : MemLp (E k) 2 μ := memLp_noisyQuotientError97 A Z e₀ hA hZ k
  have hpair := indepFun_noisyQuotientError97_past_pair A Z e₀ hmA hmZ hind hst
  have h₁ : IndepFun (A t) (fun ω => E s ω * E t ω) μ :=
    hpair.symm.comp measurable_fst (measurable_fst.mul measurable_snd)
  have h₂ : IndepFun (Z t) (E s) μ := hpair.symm.comp measurable_snd measurable_fst
  have hI₁ : Integrable (fun ω => A t ω * (E s ω * E t ω)) μ := by
    have hI : MemLp (fun ω => E s ω * E t ω) 1 μ := (hE s).fun_mul (hE t)
    exact memLp_one_iff_integrable.mp ((hA t).fun_mul hI)
  have hI₂ : Integrable (fun ω => Z t ω * E s ω) μ :=
    memLp_one_iff_integrable.mp ((hZ t).fun_mul (hE s))
  have hEq : (fun ω => E s ω * E (t + 1) ω) =
      (fun ω => A t ω * (E s ω * E t ω) + Z t ω * E s ω) := by
    funext ω
    simp only [E, noisyQuotientError97]
    ring
  change (∫ ω, E s ω * E (t + 1) ω ∂μ) = _
  rw [hEq, integral_add hI₁ hI₂,
    h₁.integral_fun_mul_eq_mul_integral (hmA t).aestronglyMeasurable
      ((hE s).aemeasurable.mul (hE t).aemeasurable).aestronglyMeasurable,
    h₂.integral_fun_mul_eq_mul_integral (hmZ t).aestronglyMeasurable (hE s).aestronglyMeasurable,
    hmeanZ, zero_mul, add_zero]

/-- Cross moments at lag d equal the initial second moment times a^d,
where a is the mean multiplier. -/
theorem integral_mul_noisyQuotientError97_lag (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hmA : ∀ t, Measurable (A t)) (hmZ : ∀ t, Measurable (Z t))
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ)
    {a : ℝ} (hmeana : ∀ t, (∫ ω, A t ω ∂μ) = a)
    (hmeanZ : ∀ t, (∫ ω, Z t ω ∂μ) = 0) (s d : ℕ) :
    (∫ ω, noisyQuotientError97 A Z e₀ s ω * noisyQuotientError97 A Z e₀ (s + d) ω ∂μ) =
      a ^ d * (∫ ω, noisyQuotientError97 A Z e₀ s ω ^ 2 ∂μ) := by
  induction d with
  | zero => simp [pow_two]
  | succ d ih =>
    rw [Nat.add_succ, integral_mul_noisyQuotientError97_succ A Z e₀ hmA hmZ hA hZ hind hmeanZ
      (Nat.le_add_right s d), hmeana, ih, pow_succ]
    ring

end Transformer.Grokking.FiniteRecovery
