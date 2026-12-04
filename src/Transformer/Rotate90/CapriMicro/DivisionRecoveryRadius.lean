module

public import Transformer.Rotate90.CapriMicro.DivisionZeroRecovery
public import Transformer.Rotate90.CapriMicro.DivisionAffineContinuation
public import Transformer.Rotate90.CapriMicro.DivisionColumnSpectrum

/-!
# Distance to a signed recovery boundary

Source: `review/flat_spectrum.md`, *Distance to a recovery boundary*.
For a nonzero answer, the distance from its ideal phase to the adjacent
comparison lines certifies all competitors from a phase error alone.
At a zero answer, the test also uses the principal probe.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A Euclidean radius for the nonzero comparison tests after projecting
onto the complex phase. -/
noncomputable def divisionRecoveryRadius : ℝ :=
  2 * (1 - divisionPhaseCap) * divisionPhaseSine /
    Real.sqrt ((3 * divisionPhaseSine) ^ 2 + (1 - divisionPhaseCap) ^ 2)

private theorem divisionPhaseCap_half_le : 1 / 2 ≤ divisionPhaseCap := by
  rw [divisionPhaseCap, ← Real.cos_pi_div_three]
  exact Real.cos_le_cos_of_nonneg_of_le_pi (by positivity) (by linarith [Real.pi_pos])
    (by linarith [Real.pi_pos])

/-- For a unit answer phase and a feasible principal mass, the Euclidean
phase error alone can ensure all three signed coordinate comparisons. -/
theorem division_phase_coordinates_of_probe_error {u : ℂ} (hu : ‖u‖ = 1)
    {x : ℂ × ℝ} (hM : x.2 ≤ 1) (hX : ‖x.1 - u‖ < divisionRecoveryRadius) :
    ∀ j, divisionFaceCoordinate u j x < divisionApexCoordinate u x := by
  let c := divisionPhaseCap
  let s := divisionPhaseSine
  let d := 1 - c
  let D := Real.sqrt ((3 * s) ^ 2 + d ^ 2)
  let z := star u * x.1
  have hs : 0 < s := divisionPhaseSine_pos
  have hd : 0 < d := sub_pos.mpr divisionPhaseCap_lt_one
  have hc : 1 / 2 ≤ c := divisionPhaseCap_half_le
  have hD : 3 * s ≤ D := (Real.le_sqrt (by positivity) (by positivity)).mpr
    (le_add_of_nonneg_right (sq_nonneg d))
  have hpos : 0 < D := (by positivity : 0 < 3 * s).trans_le hD
  have hself : star u * u = 1 := by
    rw [Complex.star_def, Complex.conj_mul', hu]
    norm_num
  have hrot : ‖z - 1‖ = ‖x.1 - u‖ := by
    change ‖star u * x.1 - 1‖ = _
    rw [← hself, ← mul_sub, norm_mul, norm_star, hu, one_mul]
  let a : ℂ := ⟨3 * s, -d⟩
  let b : ℂ := ⟨1 - z.re, |z.im|⟩
  have ha : ‖a‖ = D := by
    rw [Complex.norm_def, Complex.normSq_apply]
    dsimp only [a, D]
    congr 1
    ring
  have hb : ‖b‖ = ‖z - 1‖ := by
    rw [Complex.norm_def, Complex.norm_def, Complex.normSq_apply, Complex.normSq_apply,
      Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im, sub_zero]
    dsimp only [b]
    congr 1
    have h := sq_abs z.im
    nlinarith only [h]
  change ‖x.1 - u‖ < 2 * d * s / D at hX
  have hdot : 3 * s * (1 - z.re) + d * |z.im| < 2 * d * s := calc
    _ = (a * b).re := by simp only [Complex.mul_re, a, b]; ring
    _ ≤ ‖a * b‖ := (le_abs_self _).trans (Complex.abs_re_le_norm _)
    _ < _ := by
      rw [norm_mul, ha, hb, hrot, mul_comm D]
      exact (lt_div_iff₀ hpos).mp hX
  have hre : 1 - z.re < d := by
    have hbound : 1 - z.re ≤ ‖z - 1‖ := by
      simpa only [Complex.sub_re, Complex.one_re, neg_sub] using
        (neg_le_abs ((z - 1).re)).trans (Complex.abs_re_le_norm (z - 1))
    have hr : 2 * d * s / D ≤ d := (div_le_iff₀ hpos).mpr (by
      have h := mul_le_mul_of_nonneg_left hD hd.le
      nlinarith only [h, mul_nonneg hd.le hs.le])
    exact (hbound.trans_lt (hrot.trans_lt hX)).trans_le hr
  rw [division_phase_coordinates_iff, divisionApexCoordinate_apply]
  change 1 - x.2 < (z.re - c * x.2) / d ∧
    x.2 + |z.im| / s < 3 * ((z.re - c * x.2) / d)
  constructor
  · apply (lt_div_iff₀ hd).mpr
    have h := mul_nonneg (by linarith only [hc] : 0 ≤ 2 * c - 1) (sub_nonneg.mpr hM)
    dsimp only [d] at hre ⊢
    nlinarith only [h, hre]
  · rw [← mul_div_assoc, lt_div_iff₀ hd]
    apply (lt_of_mul_lt_mul_right ?_ hs.le)
    have h := mul_nonneg (by linarith only [hc] : 0 ≤ 1 + 2 * c)
      (mul_nonneg hs.le (sub_nonneg.mpr hM))
    rw [show (x.2 + |z.im| / s) * d * s = x.2 * d * s + d * |z.im| by
      rw [add_mul, add_mul, mul_right_comm (|z.im| / s), div_mul_cancel₀ _ hs.ne', mul_comm |z.im|]]
    dsimp only [d] at hdot ⊢
    nlinarith only [hdot, h]

private theorem division_probe_principal_le_one (χ : MulChar (ZMod 97) ℂ)
    {x : ℂ × ℝ} (hx : x ∈ convexHull ℝ (range (divisionProbeCode χ))) : x.2 ≤ 1 := by
  let f := LinearMap.snd ℝ ℂ ℝ
  change x ∈ {p | f p ≤ 1}
  apply convexHull_min _ (convex_halfSpace_le f.isLinear _) hx
  rintro _ ⟨q, rfl⟩
  change (divisionProbeCode χ q).2 ≤ 1
  by_cases hq : q = 0
  · rw [hq, divisionProbeCode_zero]
    exact zero_le_one
  · rw [divisionProbeCode_nonzero_snd χ hq]

/-- Per-entry bounds in the two probes certify all signed comparisons
at the supplied native weights. -/
theorem division_affineRecovery_of_probe_error (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (h : ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
      let x := divisionProbePair χ w cell
      if correct = 0 then 3 * x.2 + ‖x.1‖ < 2
      else ‖x.1 - divisionTargetFeature χ cell.1 cell.2‖ < divisionRecoveryRadius) :
    HasDivisionAffineRecovery χ observed w := by
  rw [division_affineRecovery_iff_phase_coordinates χ hfive]
  intro cell hcell
  specialize h cell hcell
  dsimp only at h ⊢
  split
  · rename_i hz
    rw [ite_eq_left hz] at h
    intro wrong hw
    rw [hz] at hw ⊢
    exact division_zero_avoids_comparisonHull_of_norm χ hw (x := divisionProbePair χ w cell) h
  · rename_i hc
    rw [ite_eq_right hc] at h
    exact division_phase_coordinates_of_probe_error (divisionProbeCode_nonzero_norm χ hc)
      (division_probe_principal_le_one χ (divisionProbePair_mem_convexHull χ w cell)) h

example := division_phase_coordinates_of_probe_error (u := 1) (by simp) (x := (1, 1)) le_rfl (by
  change ‖(1 : ℂ) - 1‖ < divisionRecoveryRadius
  rw [sub_self, norm_zero, divisionRecoveryRadius]
  have hs := divisionPhaseSine_pos
  have hd := sub_pos.mpr divisionPhaseCap_lt_one
  positivity)

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ Finset.univ w := by
  refine division_affineRecovery_of_probe_error χ hfive Finset.univ w ?_
  intro cell hcell
  simp only [Finset.mem_univ, not_true_eq_false] at hcell

/-- A reached native checkpoint can use the same phase error bounds
for the unit budgets and all nonzero signed comparisons. The zero
comparisons use the extra bound on the principal mass. -/
theorem division_adamW_limit_of_reached_probe_error {seed : UInt32} {rates : ℕ → ℝ}
    {n : ℕ} {state : DivisionAdamWState} (hstate : divisionAdamWContinuation rates n seed = some state)
    (hrates : ∀ t < n, 0 < rates t) (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0)
    (hseen : ∀ b, (r b, b) ∈ divisionObserved state.table)
    (E : Token → Fin 96 → ℝ) (D : Fin 96 → ℝ)
    (hE : ∀ a b, ‖divisionFeature χ state.weights a b - divisionTargetFeature χ a b‖ ≤ E a b)
    (hD : ∀ b, 0 ≤ D b ∧ 1 -
      (star (divisionTargetFeature χ (r b) b) * divisionFeature χ state.weights (r b) b).re ≤ D b)
    (hbudget : Grokking.FlatSpectrum.columnLengthSum E + ∑ b, D b < 1)
    (hrec : ∀ cell ∉ divisionObserved state.table,
      if division97Label cell.1 (divisionDenominator cell.2) = 0 then
        3 * (divisionFeature 1 state.weights cell.1 cell.2).re +
          E cell.1 cell.2 < 2
      else E cell.1 cell.2 < divisionRecoveryRadius) :
    ∃ (rate : ℕ → ℝ) (states : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < n, rate t = rates t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (states t)) ∧
      Tendsto (fun t => (states t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (states 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  apply division_adamW_limit_of_reached_affine hstate hrates χ
  · exact divisionStrictSpectralFeatureBounds_of_columns χ _ r hrow hseen _ E D hE hD hbudget
  · apply division_affineRecovery_of_probe_error χ hfive
    intro cell hc
    specialize hrec cell hc
    have he := hE cell.1 cell.2
    dsimp only
    split
    · rename_i hz
      rw [ite_eq_left hz] at hrec
      have hzero : divisionTargetFeature χ cell.1 cell.2 = 0 := by
        rw [divisionTargetFeature, hz]
        exact congrArg Prod.fst (divisionProbeCode_zero χ)
      rw [hzero, sub_zero] at he
      exact (add_le_add_right he _).trans_lt hrec
    · rename_i hn
      rw [ite_eq_right hn] at hrec
      exact he.trans_lt hrec

end Transformer.Rotate90.CapriMicro
