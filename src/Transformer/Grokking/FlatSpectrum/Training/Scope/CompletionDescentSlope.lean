module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDescent
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionSlope

/-!
# Stability of the common spectral descent direction

Source: `review/flat_spectrum.md`, *A common descent direction for the spectral budgets*.
A small nuclear perturbation of the table tangent preserves the negative
right slopes for every active spectral budget.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Filter Finset Matrix Set
open scoped Topology

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- The first-order change of the observed squared error. -/
noncomputable def observedErrorSlope (observed : Finset (m × n))
    (K X V : Matrix m n ℂ) : ℝ :=
  ∑ cell ∈ observed, 2 * (star ((X - K) cell.1 cell.2) * V cell.1 cell.2).re

omit [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] in
/-- The observed squared error differentiates entrywise along a table curve. -/
theorem hasDerivWithinAt_observedSquaredError (observed : Finset (m × n))
    (K : Matrix m n ℂ) {X : ℝ → Matrix m n ℂ} {V : Matrix m n ℂ}
    (hX : ∀ i j, HasDerivWithinAt (fun t => X t i j) (V i j) (Ioi 0) 0) :
    HasDerivWithinAt (fun t => observedSquaredError observed K (X t))
      (observedErrorSlope observed K (X 0) V) (Ioi 0) 0 := by
  unfold observedSquaredError observedErrorSlope
  apply HasDerivWithinAt.fun_sum
  intro cell _
  let z (t : ℝ) := (X t - K) cell.1 cell.2
  let v := V cell.1 cell.2
  have hz : HasDerivWithinAt z v (Ioi 0) 0 := (hX cell.1 cell.2).sub_const _
  have hr : HasDerivWithinAt (fun t => (z t).re) v.re (Ioi 0) 0 :=
    Complex.reCLM.hasFDerivAt.comp_hasDerivWithinAt 0 hz
  have hi : HasDerivWithinAt (fun t => (z t).im) v.im (Ioi 0) 0 :=
    Complex.imCLM.hasFDerivAt.comp_hasDerivWithinAt 0 hz
  change HasDerivWithinAt (fun t => ‖z t‖ ^ 2) (2 * (star (z 0) * v).re) (Ioi 0) 0
  simp only [Complex.sq_norm, Complex.normSq_apply]
  apply ((hr.mul hr).fun_add (hi.mul hi)).congr_deriv
  rw [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
  ring

/-- A nuclear error in the table tangent bounds the increase in the
observed squared error slope. Source: `review/flat_spectrum.md`,
*A common descent direction for the spectral budgets*. -/
theorem observedErrorSlope_sub_le (observed : Finset (m × n)) (K X V D : Matrix m n ℂ) :
    observedErrorSlope observed K X V - observedErrorSlope observed K X D ≤
      2 * nuclearNorm (V - D) * ∑ cell ∈ observed, ‖(X - K) cell.1 cell.2‖ := by
  unfold observedErrorSlope
  rw [← sum_sub_distrib, mul_sum]
  refine sum_le_sum fun cell _ => ?_
  let z := (X - K) cell.1 cell.2
  change 2 * (star z * V cell.1 cell.2).re - 2 * (star z * D cell.1 cell.2).re ≤
    2 * nuclearNorm (V - D) * ‖z‖
  rw [← mul_sub, ← Complex.sub_re, ← mul_sub, mul_assoc, mul_comm (nuclearNorm (V - D))]
  gcongr
  refine (Complex.re_le_norm _).trans ?_
  rw [norm_mul, norm_star]
  exact mul_le_mul_of_nonneg_left (norm_apply_le_nuclearNorm (V - D) cell.1 cell.2) (norm_nonneg _)

omit [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] in
private theorem observedErrorSlope_of_target (observed : Finset (m × n))
    (K X D : Matrix m n ℂ) (κ : ℝ)
    (hD : ∀ cell ∈ observed, D cell.1 cell.2 = κ • (K - X) cell.1 cell.2) :
    observedErrorSlope observed K X D = -(2 * κ) * observedSquaredError observed K X := by
  unfold observedErrorSlope observedSquaredError
  rw [mul_sum]
  refine sum_congr rfl fun cell hc => ?_
  change 2 * (star ((X - K) cell.1 cell.2) * D cell.1 cell.2).re =
    -(2 * κ) * ‖(X - K) cell.1 cell.2‖ ^ 2
  rw [hD cell hc, show (K - X) cell.1 cell.2 = -(X - K) cell.1 cell.2 by simp [neg_sub]]
  generalize (X - K) cell.1 cell.2 = z
  rw [Complex.real_smul, Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im,
    Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.neg_re,
    Complex.neg_im, Complex.sq_norm, Complex.normSq_apply]
  ring

/-- A neighborhood of table tangents makes every spectral score at or
above its positive budget strictly decreasing to first order. The curve
through the table can be any entrywise right-differentiable curve. -/
theorem exists_jointSpectralSlope_descent (observed : Finset (m × n)) (K X : Matrix m n ℂ)
    (errorBudget excessBudget : ℝ) (he : 0 < errorBudget) (hg : 0 < excessBudget) :
    ∃ (D : Matrix m n ℂ) (ε : ℝ), 0 < ε ∧
      ∀ {V : Matrix m n ℂ} {Y : ℝ → Matrix m n ℂ},
        Y 0 = X → nuclearNorm (V - D) < ε →
        (∀ i j, HasDerivWithinAt (fun t => Y t i j) (V i j) (Ioi 0) 0) →
        (errorBudget ≤ observedSquaredError observed K X →
          ∃ d < 0, HasDerivWithinAt (fun t => observedSquaredError observed K (Y t)) d (Ioi 0) 0) ∧
        (excessBudget ≤ nuclearCompletionExcess (↑observed) X →
          ∃ d < 0, HasDerivWithinAt (fun t => nuclearCompletionExcess (↑observed) (Y t)) d (Ioi 0) 0) := by
  let Ω : Set (m × n) := ↑observed
  let g := nuclearCompletionExcess Ω X
  let L := ∑ cell ∈ observed, ‖(X - K) cell.1 cell.2‖
  have hL : 0 ≤ L := sum_nonneg fun _ _ => norm_nonneg _
  obtain ⟨D, κ, hκ, _, hentry, hD⟩ := exists_jointSpectralDirection observed K X excessBudget hg
  let ε := min (κ * errorBudget / (L + 1)) (excessBudget / 4)
  have hε : 0 < ε := lt_min (div_pos (mul_pos hκ he) (by positivity)) (by positivity)
  refine ⟨D, ε, hε, fun {V Y} hY hnear hcurve => ⟨?_, ?_⟩⟩
  · intro hactive
    have hd := hasDerivWithinAt_observedSquaredError observed K hcurve
    rw [hY] at hd
    refine ⟨_, ?_, hd⟩
    have h := observedErrorSlope_sub_le observed K X V D
    rw [observedErrorSlope_of_target observed K X D κ hentry] at h
    have hδ := hnear.trans_le (min_le_left (κ * errorBudget / (L + 1)) (excessBudget / 4))
    have hδL := (lt_div_iff₀ (show 0 < L + 1 by positivity)).mp hδ
    change observedErrorSlope observed K X V - _ ≤ 2 * nuclearNorm (V - D) * L at h
    nlinarith only [h, hδL, nuclearNorm_nonneg (V - D), mul_le_mul_of_nonneg_left hactive hκ.le]
  · intro hactive
    have hactive' : excessBudget ≤ g := hactive
    let A (t : ℝ) := X + t • V
    have hA₀ : A 0 = X := by simp [A]
    have hA (i : m) (j : n) : HasDerivWithinAt (fun t => A t i j) (V i j) (Ioi 0) 0 := by
      change HasDerivWithinAt (fun t : ℝ => X i j + t • V i j) (V i j) (Ioi 0) 0
      simpa only [id_eq, one_smul] using
        ((hasDerivAt_id (0 : ℝ)).hasDerivWithinAt.smul_const (V i j)).const_add (X i j)
    obtain ⟨f, r, hf, hr, hd⟩ := hasDerivWithinAt_nuclearCompletionExcess Ω hcurve
    obtain ⟨f', r', hf', hr', hd'⟩ := hasDerivWithinAt_nuclearCompletionExcess Ω hA
    rw [hY] at hf hr
    rw [hA₀] at hf' hr'
    have hs : f - r = f' - r' := congrArg₂ Sub.sub (hf.unique hf') (hr.unique hr')
    refine ⟨f - r, ?_, hd⟩
    rw [hs]
    have hδ := hnear.trans_le (min_le_right (κ * errorBudget / (L + 1)) (excessBudget / 4))
    suffices h : f' - r' ≤ -(g / 2) + 2 * nuclearNorm (V - D) by
      linarith only [h, hδ, hactive']
    have hT := (hasDerivWithinAt_iff_tendsto_slope' (not_lt_of_ge le_rfl)).mp hd'
    apply le_of_tendsto hT
    filter_upwards [Ioc_mem_nhdsGT_of_mem (show (0 : ℝ) ∈ Set.Ico 0 1 by norm_num)] with t ht
    have ht₀ : 0 < t := ht.1
    have h := (hD t ht₀.le ht.2).2 V
    change nuclearCompletionExcess Ω (A t) ≤
      (1 - t) * g + t / 2 * max g excessBudget + 2 * t * nuclearNorm (V - D) at h
    rw [max_eq_left hactive'] at h
    change slope (fun t => nuclearCompletionExcess Ω (A t)) 0 t ≤ _
    rw [slope_def_field, sub_zero, hA₀, div_le_iff₀ ht₀]
    change nuclearCompletionExcess Ω (A t) - g ≤ _
    linarith only [h]

example := exists_jointSpectralSlope_descent ({(0, 0)} : Finset (Fin 2 × Fin 2))
  0 (1 : Matrix (Fin 2) (Fin 2) ℂ) 1 1 zero_lt_one zero_lt_one

end Transformer.Grokking.FlatSpectrum.Training.Scope
