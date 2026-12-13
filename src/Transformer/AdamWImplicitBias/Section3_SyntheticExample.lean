module

public import Transformer.AdamWImplicitBias.Section3_ConvexRates
public import Transformer.AdamWImplicitBias.Section3_DiagonalQuadratic
public import Mathlib.NumberTheory.ZetaValues

/-!
# §3.1 A synthetic loss that is smoother under `ℓ∞` than under `ℓ2`

Xie and Li, arXiv:2404.04454, §3.1, the paragraph after Theorem 3.5, on the loss of eq. (3),
`g(x) = ∑_{i=1}^d (x_i − x*_i)²/i²`. Coordinates are indexed by `Fin d`, coordinate `i` standing
for the source's `i + 1`. `Fin d → ℝ` carries the `ℓ∞` norm and `EuclideanSpace ℝ (Fin d)` the
`ℓ2` norm.

* The Hessian of `g` is diagonal with entries `2/i²` (`syntheticLoss_hessian`).
* Under `ℓ2` the smoothness coefficient, the least `H` with `H`-lipschitz gradient, is `2`
  (`isLeast_smoothness_l2`); under `ℓ∞` it is `∑_{i=1}^d 2/i²` (`isLeast_smoothness_linfty`),
  at most `∑_{i≥1} 2/i² = π²/3` (`hasSum_two_div_sq`, `linftySmoothness_le`).
* Over the unit `ℓ∞` ball the largest `ℓ2` norm is `√d` (`isGreatest_norm_l2`).
* The source says this makes Theorem 3.5's bound for `ℓ2` "`d` times larger" than for `ℓ∞`.
  With `x_0` in both balls and the largest `λ` each norm allows (`1/√d` and `1`), the ratio of
  the bounds is `2d/∑_{i=1}^d 2/i²`, between `6d/π²` and `d`, and equal to `d` only for `d = 1`
  (`harmonicRateBound_ratio`).
-/

@[expose] public section

noncomputable section

open Real

namespace Transformer.AdamWImplicitBias

/-- Eq. (3): `g(x) = ∑_{i=1}^d (x_i − x*_i)²/i²`, coordinate `i : Fin d` standing for `i + 1`. -/
def syntheticLoss {d : ℕ} (xstar x : Fin d → ℝ) : ℝ :=
  ∑ i, (x i - xstar i) ^ 2 / (((i : ℕ) : ℝ) + 1) ^ 2

/-- `∑_{i=1}^d 2/i²`, the `ℓ∞` smoothness coefficient of eq. (3). -/
def linftySmoothness (d : ℕ) : ℝ :=
  ∑ i : Fin d, 2 / (((i : ℕ) : ℝ) + 1) ^ 2

/-- The gradient of eq. (3) at `y`: `∂_i g(y) = 2(y_i − x*_i)/i²`. -/
theorem fderiv_syntheticLoss {d : ℕ} (xstar y : Fin d → ℝ) :
    fderiv ℝ (syntheticLoss xstar) y =
      ∑ i, (2 * (y i - xstar i) / (((i : ℕ) : ℝ) + 1) ^ 2) • ContinuousLinearMap.proj i :=
  (hasFDerivAt_sum_sq_div (fun i => ContinuousLinearMap.proj i) xstar _ y).fderiv

/-- §3.1: the Hessian of eq. (3) is diagonal with entries `2/i²`. -/
theorem syntheticLoss_hessian {d : ℕ} (xstar x : Fin d → ℝ) (j k : Fin d) :
    fderiv ℝ (fun y => fderiv ℝ (syntheticLoss xstar) y (Pi.single j 1)) x (Pi.single k 1) =
      if j = k then 2 / (((j : ℕ) : ℝ) + 1) ^ 2 else 0 := by
  have h : (fun y => fderiv ℝ (syntheticLoss xstar) y (Pi.single j 1)) =
      fun y => (y j - xstar j) * (2 / (((j : ℕ) : ℝ) + 1) ^ 2) := by
    ext y
    simp [fderiv_syntheticLoss, Pi.single_apply]
    ring
  rw [h, (((hasFDerivAt_apply j x).sub_const (xstar j)).mul_const _).fderiv]
  simp [Pi.single_apply]

/-- The gradient of eq. (3) under `ℓ2`, on `EuclideanSpace ℝ (Fin d)`. -/
theorem fderiv_syntheticLoss_l2 {d : ℕ} (xstar : Fin d → ℝ) (y : EuclideanSpace ℝ (Fin d)) :
    fderiv ℝ (fun x : EuclideanSpace ℝ (Fin d) => syntheticLoss xstar (WithLp.ofLp x)) y =
      ∑ i, (2 * (y i - xstar i) / (((i : ℕ) : ℝ) + 1) ^ 2) • EuclideanSpace.proj (𝕜 := ℝ) i :=
  (hasFDerivAt_sum_sq_div (fun i => EuclideanSpace.proj (𝕜 := ℝ) i) xstar _ y).fderiv

/-- §3.1: under `ℓ2` the smoothness coefficient of eq. (3) is `2`, the largest eigenvalue of its
Hessian, for `d ≥ 1`. -/
theorem isLeast_smoothness_l2 {d : ℕ} (hd : 0 < d) (xstar : Fin d → ℝ) :
    IsLeast {H : ℝ | 0 ≤ H ∧ ∀ y z : EuclideanSpace ℝ (Fin d),
      ‖fderiv ℝ (fun x : EuclideanSpace ℝ (Fin d) => syntheticLoss xstar (WithLp.ofLp x)) y -
        fderiv ℝ (fun x : EuclideanSpace ℝ (Fin d) => syntheticLoss xstar (WithLp.ofLp x)) z‖ ≤
        H * ‖y - z‖} 2 := by
  have hsub (y z : EuclideanSpace ℝ (Fin d)) :
      fderiv ℝ (fun x : EuclideanSpace ℝ (Fin d) => syntheticLoss xstar (WithLp.ofLp x)) y -
        fderiv ℝ (fun x : EuclideanSpace ℝ (Fin d) => syntheticLoss xstar (WithLp.ofLp x)) z =
      ∑ i, (2 * (y i - z i) / (((i : ℕ) : ℝ) + 1) ^ 2) • EuclideanSpace.proj (𝕜 := ℝ) i := by
    rw [fderiv_syntheticLoss_l2, fderiv_syntheticLoss_l2, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← sub_smul]
    congr 1
    ring
  refine ⟨⟨by norm_num, fun y z => ?_⟩, fun H ⟨_, h⟩ => ?_⟩
  · rw [hsub]
    refine (norm_sum_smul_euclideanProj_le _).trans ?_
    rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, ← abs_two, ← Real.sqrt_sq_eq_abs,
      ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
    refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => ?_)
    have hq : (1 : ℝ) ≤ ((((i : ℕ) : ℝ) + 1) ^ 2) ^ 2 :=
      one_le_pow₀ (one_le_pow₀ (by linarith [(i : ℕ).cast_nonneg (α := ℝ)]))
    simp only [Real.norm_eq_abs, sq_abs, PiLp.sub_apply]
    rw [div_pow]
    calc (2 * (y i - z i)) ^ 2 / ((((i : ℕ) : ℝ) + 1) ^ 2) ^ 2 ≤ (2 * (y i - z i)) ^ 2 :=
          div_le_self (sq_nonneg _) hq
      _ = 2 ^ 2 * (y i - z i) ^ 2 := by ring
  · have h0 := h (EuclideanSpace.single ⟨0, hd⟩ 1) 0
    rw [hsub] at h0
    have h1 := (abs_le_norm_sum_smul_euclideanProj _ ⟨0, hd⟩).trans h0
    simpa using h1

example := isLeast_smoothness_l2 (d := 1) one_pos 0

/-- §3.1: under `ℓ∞` the smoothness coefficient of eq. (3) is `∑_{i=1}^d 2/i²`, the sum of the
diagonal entries of its Hessian. -/
theorem isLeast_smoothness_linfty {d : ℕ} (xstar : Fin d → ℝ) :
    IsLeast {H : ℝ | 0 ≤ H ∧ ∀ y z : Fin d → ℝ,
      ‖fderiv ℝ (syntheticLoss xstar) y - fderiv ℝ (syntheticLoss xstar) z‖ ≤ H * ‖y - z‖}
      (linftySmoothness d) := by
  have hsub (y z : Fin d → ℝ) :
      fderiv ℝ (syntheticLoss xstar) y - fderiv ℝ (syntheticLoss xstar) z =
      ∑ i, (2 * (y i - z i) / (((i : ℕ) : ℝ) + 1) ^ 2) • ContinuousLinearMap.proj i := by
    rw [fderiv_syntheticLoss, fderiv_syntheticLoss, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ext v
    simp only [sub_apply, smul_apply, smul_eq_mul, ContinuousLinearMap.proj_apply]
    ring
  refine ⟨⟨by unfold linftySmoothness; positivity, fun y z => ?_⟩, fun H ⟨hH, h⟩ => ?_⟩
  · rw [hsub, norm_sum_smul_proj, linftySmoothness, Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    have hi := norm_le_pi_norm (y - z) i
    rw [Real.norm_eq_abs, Pi.sub_apply] at hi
    rw [mul_div_right_comm, abs_mul, abs_of_pos (by positivity)]
    exact mul_le_mul_of_nonneg_left hi (by positivity)
  · have h0 := h (fun _ => 1) 0
    rw [hsub, norm_sum_smul_proj, sub_zero] at h0
    have hn : ‖(fun _ => 1 : Fin d → ℝ)‖ ≤ 1 :=
      pi_norm_le_iff_of_nonneg zero_le_one |>.2 fun _ => by simp
    calc linftySmoothness d = ∑ i : Fin d, |2 * (1 - 0) / (((i : ℕ) : ℝ) + 1) ^ 2| := by
          simp only [linftySmoothness, sub_zero, mul_one]
          exact Finset.sum_congr rfl fun i _ => (abs_of_pos (by positivity)).symm
      _ ≤ H * ‖(fun _ => 1 : Fin d → ℝ)‖ := by simpa using h0
      _ ≤ H := by nlinarith

/-- §3.1: `∑_{i=1}^∞ 2/i² = π²/3`. -/
theorem hasSum_two_div_sq : HasSum (fun n : ℕ => 2 / ((n : ℝ) + 1) ^ 2) (π ^ 2 / 3) := by
  have h := (hasSum_nat_add_iff' 1).2 hasSum_zeta_two
  simp only [Finset.range_one, Finset.sum_singleton, Nat.cast_zero, ne_eq,
    OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, div_zero, sub_zero,
    Nat.cast_add, Nat.cast_one] at h
  convert h.mul_left 2 using 1
  · ext n
    ring
  · ring

/-- §3.1: `∑_{i=1}^d 2/i² ≤ π²/3` for every `d`. -/
theorem linftySmoothness_le (d : ℕ) : linftySmoothness d ≤ π ^ 2 / 3 := by
  rw [linftySmoothness, Fin.sum_univ_eq_sum_range (fun i => 2 / ((i : ℝ) + 1) ^ 2) d]
  exact sum_le_hasSum _ (fun _ _ => by positivity) hasSum_two_div_sq

/-- The first term of `∑_{i=1}^d 2/i²` is `2`. -/
theorem two_le_linftySmoothness {d : ℕ} (hd : 0 < d) : 2 ≤ linftySmoothness d := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt hd
  rw [linftySmoothness, Fin.sum_univ_succ]
  simp only [Fin.val_zero, Nat.cast_zero, zero_add, one_pow, div_one, le_add_iff_nonneg_right]
  positivity

example := two_le_linftySmoothness (d := 3) (by norm_num)

/-- §3.1: over the unit `ℓ∞` ball, the largest `ℓ2` norm is `√d`. -/
theorem isGreatest_norm_l2 (d : ℕ) :
    IsGreatest {r : ℝ | ∃ xstar : Fin d → ℝ, ‖xstar‖ ≤ 1 ∧
      r = ‖(WithLp.toLp 2 xstar : EuclideanSpace ℝ (Fin d))‖} (√d) := by
  constructor
  · refine ⟨fun _ => 1, ?_, ?_⟩
    · exact pi_norm_le_iff_of_nonneg zero_le_one |>.2 fun _ => by simp
    · simp [EuclideanSpace.norm_eq]
  · rintro r ⟨xstar, hx, rfl⟩
    rw [EuclideanSpace.norm_eq]
    refine Real.sqrt_le_sqrt ?_
    calc ∑ i, ‖(WithLp.toLp 2 xstar : EuclideanSpace ℝ (Fin d)) i‖ ^ 2
        ≤ ∑ _i : Fin d, (1 : ℝ) := Finset.sum_le_sum fun i _ => by
          have := (norm_le_pi_norm xstar i).trans hx
          nlinarith [norm_nonneg (xstar i)]
      _ = d := by simp

/-- §3.1, last claims: with `x_0` in both unit balls, so that `B = 1/λ` in Theorem 3.5, and the
largest weight decays the two balls allow, `λ = 1/√d` for `ℓ2` (smoothness `2`) and `λ = 1` for
`ℓ∞` (smoothness `∑_{i=1}^d 2/i²`), the `ℓ2` bound of Theorem 3.5 is `2d/∑_{i=1}^d 2/i²` times the
`ℓ∞` one, for every `t`. The source calls this "`d` times larger"; the factor lies between
`6d/π²` and `d`, and is `d` only for `d = 1`. -/
theorem harmonicRateBound_ratio {d : ℕ} (hd : 0 < d) (t : ℕ) :
    harmonicRateBound 2 (√d)⁻¹ (√d) t / harmonicRateBound (linftySmoothness d) 1 1 t =
        2 * d / linftySmoothness d ∧
      6 * d / π ^ 2 ≤ 2 * d / linftySmoothness d ∧ 2 * d / linftySmoothness d ≤ d := by
  have hS := two_le_linftySmoothness hd
  have hSpos : 0 < linftySmoothness d := by linarith
  have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
  have hsq : √(d : ℝ) ^ 2 = d := Real.sq_sqrt hdpos.le
  have hs : 0 < √(d : ℝ) := Real.sqrt_pos.2 hdpos
  refine ⟨?_, ?_, ?_⟩
  · simp only [harmonicRateBound]
    field_simp
    rw [hsq]
  · rw [div_le_div_iff₀ (by positivity) hSpos]
    nlinarith [linftySmoothness_le d, Real.pi_pos]
  · rw [div_le_iff₀ hSpos]
    nlinarith

example := harmonicRateBound_ratio (d := 100) (by norm_num) 0

end Transformer.AdamWImplicitBias
