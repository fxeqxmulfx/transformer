module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDual

/-!
# Simultaneous descent of the spectral budgets

Source: `review/flat_spectrum.md`, *A common descent direction for the spectral budgets*.
A move toward a minimum completion reduces the excess without changing the
observations. A correction toward the observed target can be added to the
same direction. Its size controls how much excess the correction can add.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix Finset Set

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Squared error on the observed entries of the feature table. -/
noncomputable def observedSquaredError (observed : Finset (m × n)) (K X : Matrix m n ℂ) : ℝ :=
  ∑ cell ∈ observed, ‖X cell.1 cell.2 - K cell.1 cell.2‖ ^ 2

/-- Nuclear norm in excess of the cheapest completion of the observations. -/
noncomputable def nuclearCompletionExcess (Ω : Set (m × n)) (X : Matrix m n ℂ) : ℝ :=
  nuclearNorm X - nuclearCompletionCost Ω X

/-- The excess can increase by at most twice the nuclear size of the change. -/
theorem nuclearCompletionExcess_sub_le (Ω : Set (m × n)) (X Y : Matrix m n ℂ) :
    nuclearCompletionExcess Ω X - nuclearCompletionExcess Ω Y ≤ 2 * nuclearNorm (X - Y) := by
  have hnorm := nuclearNorm_add_le Y (X - Y)
  rw [show Y + (X - Y) = X by abel] at hnorm
  have hcost := (abs_le.mp (abs_nuclearCompletionCost_sub_le Ω X Y)).1
  unfold nuclearCompletionExcess
  linarith only [hnorm, hcost]

omit [DecidableEq m] in
private theorem nuclearCompletionCost_eq_on_observed (Ω : Set (m × n)) (X Y : Matrix m n ℂ)
    (h : ∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) :
    nuclearCompletionCost Ω Y = nuclearCompletionCost Ω X := by
  unfold nuclearCompletionCost
  congr 2
  ext Z
  change (∀ cell ∈ Ω, Z cell.1 cell.2 = Y cell.1 cell.2) ↔
    (∀ cell ∈ Ω, Z cell.1 cell.2 = X cell.1 cell.2)
  exact ⟨fun hZ cell hc => (hZ cell hc).trans (h cell hc),
    fun hZ cell hc => (hZ cell hc).trans (h cell hc).symm⟩

/-- At a positive excess budget, an affine direction reduces the observed
residual by a fixed factor per unit step. The excess bound also gives an
allowance for a perturbation of the direction in nuclear norm. -/
theorem exists_jointSpectralDirection (observed : Finset (m × n)) (K X : Matrix m n ℂ)
    (budget : ℝ) (hb : 0 < budget) :
    let g := nuclearCompletionExcess (↑observed) X
    ∃ (D : Matrix m n ℂ) (κ : ℝ), 0 < κ ∧ κ ≤ 1 ∧
      (∀ cell ∈ observed, D cell.1 cell.2 = κ • (K - X) cell.1 cell.2) ∧
      ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
        observedSquaredError observed K (X + t • D) =
          (1 - t * κ) ^ 2 * observedSquaredError observed K X ∧
        ∀ V : Matrix m n ℂ, nuclearCompletionExcess (↑observed) (X + t • V) ≤
          (1 - t) * g + (t / 2) * max g budget + 2 * t * nuclearNorm (V - D) := by
  let Ω : Set (m × n) := ↑observed
  let g := nuclearCompletionExcess Ω X
  change ∃ D κ, 0 < κ ∧ κ ≤ 1 ∧
    (∀ cell ∈ observed, D cell.1 cell.2 = κ • (K - X) cell.1 cell.2) ∧
    ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
    observedSquaredError observed K (X + t • D) =
      (1 - t * κ) ^ 2 * observedSquaredError observed K X ∧
    ∀ V, nuclearCompletionExcess Ω (X + t • V) ≤
      (1 - t) * g + (t / 2) * max g budget + 2 * t * nuclearNorm (V - D)
  obtain ⟨Y, hY, hmin⟩ := exists_nuclearCompletionCost Ω X
  obtain ⟨R, hR, _⟩ := exists_nuclearCompletionCost Ω (K - X)
  let κ : ℝ := min 1 (max g budget / (4 * (nuclearNorm R + 1)))
  have hR₀ := nuclearNorm_nonneg R
  have hκ : 0 < κ := lt_min zero_lt_one (div_pos (hb.trans_le (le_max_right ..)) (by positivity))
  have hκ₁ : κ ≤ 1 := min_le_left ..
  have hsize : 2 * κ * nuclearNorm R ≤ max g budget / 2 := by
    have h := (le_div_iff₀ (show 0 < 4 * (nuclearNorm R + 1) by positivity)).mp
      (min_le_right 1 (max g budget / (4 * (nuclearNorm R + 1))))
    nlinarith only [h, hκ]
  let D := Y - X + κ • R
  have hentry : ∀ cell ∈ observed, D cell.1 cell.2 = κ • (K - X) cell.1 cell.2 := by
    intro cell hc
    simp only [D, Matrix.add_apply, Matrix.sub_apply, hY cell hc, sub_self, zero_add,
      Matrix.smul_apply, hR cell hc]
  refine ⟨D, κ, hκ, hκ₁, hentry, fun t ht ht₁ => ⟨?_, ?_⟩⟩
  · have ha : 0 ≤ 1 - t * κ := by nlinarith only [ht, ht₁, hκ, hκ₁, mul_nonneg ht (sub_nonneg.mpr hκ₁)]
    unfold observedSquaredError
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun cell hc => ?_
    have he : (X + t • D) cell.1 cell.2 - K cell.1 cell.2 =
        (1 - t * κ) • (X cell.1 cell.2 - K cell.1 cell.2) := by
      simp only [Matrix.add_apply, Matrix.smul_apply, hentry cell hc,
        Matrix.sub_apply, Complex.real_smul, Complex.ofReal_sub,
        Complex.ofReal_mul, Complex.ofReal_one]
      ring
    rw [he, norm_smul, Real.norm_of_nonneg ha, mul_pow]
  · intro V
    let S := (1 - t) • X + t • Y
    have hmatch : ∀ cell ∈ Ω, S cell.1 cell.2 = X cell.1 cell.2 := by
      intro cell hc
      simp only [S, Matrix.add_apply, Matrix.smul_apply, hY cell hc,
        Complex.real_smul, Complex.ofReal_sub, Complex.ofReal_one]
      ring
    have hS : nuclearCompletionExcess Ω S ≤ (1 - t) * g := by
      have h := nuclearNorm_add_le ((1 - t) • X) (t • Y)
      rw [nuclearNorm_real_smul (sub_nonneg.mpr ht₁), nuclearNorm_real_smul ht, hmin] at h
      dsimp only [g, nuclearCompletionExcess]
      rw [nuclearCompletionCost_eq_on_observed Ω X S hmatch]
      change nuclearNorm S ≤ _ at h
      linarith only [h]
    have hD := nuclearCompletionExcess_sub_le Ω (X + t • D) S
    have heD : X + t • D - S = (t * κ) • R := by
      dsimp only [D, S]
      module
    rw [heD, nuclearNorm_real_smul (mul_nonneg ht hκ.le)] at hD
    have hV := nuclearCompletionExcess_sub_le Ω (X + t • V) (X + t • D)
    have heV : X + t • V - (X + t • D) = t • (V - D) := by module
    rw [heV, nuclearNorm_real_smul ht] at hV
    nlinarith only [hS, hD, hV, mul_le_mul_of_nonneg_left hsize ht]

/-- Every nonnegative maximum of the two violations has a strict
descent direction in the space of feature tables. Both budgets may
be active at the starting table. -/
theorem exists_jointSpectralViolation_descent (observed : Finset (m × n)) (K X : Matrix m n ℂ)
    (errorBudget excessBudget : ℝ) (he : 0 < errorBudget) (hg : 0 < excessBudget) :
    let violation (Z : Matrix m n ℂ) :=
      max (observedSquaredError observed K Z - errorBudget)
        (nuclearCompletionExcess (↑observed) Z - excessBudget)
    0 ≤ violation X →
      ∃ D : Matrix m n ℂ, ∀ t : ℝ, 0 < t → t ≤ 1 → violation (X + t • D) < violation X := by
  dsimp only
  intro hnonneg
  let g := nuclearCompletionExcess (↑observed) X
  let e := observedSquaredError observed K X
  let worst := max (e - errorBudget) (g - excessBudget)
  obtain ⟨D, κ, hκ, hκ₁, _, hD⟩ := exists_jointSpectralDirection observed K X excessBudget hg
  refine ⟨D, fun t ht ht₁ => max_lt_iff.mpr ⟨?_, ?_⟩⟩
  · rw [(hD t ht.le ht₁).1]
    have hs : 0 ≤ 1 - t * κ :=
      sub_nonneg.mpr ((mul_le_of_le_one_right ht.le hκ₁).trans ht₁)
    have hsq : (1 - t * κ) ^ 2 < 1 := by
      have hpos := mul_pos ht hκ
      have hlt : 1 - t * κ < 1 := by linarith only [hpos]
      simpa only [one_pow] using pow_lt_pow_left₀ hlt hs (show 2 ≠ 0 by decide)
    have he₀ : 0 ≤ e := sum_nonneg fun _ _ => sq_nonneg _
    rcases he₀.eq_or_lt with ez | ep
    · have hz : e = 0 := ez.symm
      change (1 - t * κ) ^ 2 * e - errorBudget < worst
      rw [hz, mul_zero]
      exact (sub_neg.mpr he).trans_le hnonneg
    · have hr := mul_lt_mul_of_pos_right hsq ep
      rw [one_mul] at hr
      exact (sub_lt_sub_right hr _).trans_le (le_max_left ..)
  · have h := (hD t ht.le ht₁).2 D
    rw [sub_self, nuclearNorm_zero, mul_zero, add_zero] at h
    change nuclearCompletionExcess (↑observed) (X + t • D) ≤
      (1 - t) * g + t / 2 * max g excessBudget at h
    by_cases hc : excessBudget ≤ g
    · rw [max_eq_left hc] at h
      have hstep : nuclearCompletionExcess (↑observed) (X + t • D) < g := by
        nlinarith only [h, mul_pos ht (hg.trans_le hc)]
      exact (sub_lt_sub_right hstep _).trans_le (le_max_right ..)
    · have hc' := lt_of_not_ge hc
      rw [max_eq_right hc'.le] at h
      have hstep : nuclearCompletionExcess (↑observed) (X + t • D) < excessBudget := by
        nlinarith only [h, mul_nonneg (sub_nonneg.mpr ht₁) (sub_nonneg.mpr hc'.le), mul_pos ht hg]
      exact (sub_neg.mpr hstep).trans_le hnonneg

example := exists_jointSpectralDirection ({(0, 0)} : Finset (Fin 2 × Fin 2))
  0 (1 : Matrix (Fin 2) (Fin 2) ℂ) 1 zero_lt_one

example := exists_jointSpectralViolation_descent ({(0, 0)} : Finset (Fin 2 × Fin 2))
  0 (1 : Matrix (Fin 2) (Fin 2) ℂ) 1 1 zero_lt_one zero_lt_one (by
    have he : observedSquaredError ({(0, 0)} : Finset (Fin 2 × Fin 2))
        0 (1 : Matrix (Fin 2) (Fin 2) ℂ) = 1 := by simp [observedSquaredError]
    dsimp only
    rw [he, sub_self]
    exact le_max_left ..)

end Transformer.Grokking.FlatSpectrum.Training.Scope
