module

public import Transformer.Rotate90.CapriNanoVersionTwo.RadiusDrift
public import Mathlib.Analysis.InnerProductSpace.Continuous

/-!
# A necessary condition for any limit of the normalized GD parameters

Source: `experiments/capri_nano/normalized_limit.md`, equations (1)–(6).
For one raw group, write its weight as radius times effective vector.
The derivative is taken with respect to that effective vector, with all
uses of a tied table included. The update equation is raw unit-step GD
multiplied through by the radius before the step.

No descent inequality or bounded raw radius is needed. Convergence of the
effective vectors is an assumption. For Nano, joint convergence gives
convergence of the effective derivatives by continuity.

At a boundary point the raw gradient automatically vanishes in the
compact extension. The multiplier condition also controls its rescaling
by the radius, which need not vanish at an arbitrary fixed point.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space] [InnerProductSpace ℝ Space]

/-- Equation (2) of the normalized limit note. Taking the squared norm
of the rescaled GD equation gives the exact radial work. -/
theorem normalizedRadialWork {radius nextRadius offset : ℝ}
    {effective nextEffective derivative : Space}
    (positive : 0 < radius) (nextPositive : 0 < nextRadius)
    (current : radius ^ 2 * (1 - ‖effective‖ ^ 2) = offset)
    (next : nextRadius ^ 2 * (1 - ‖nextEffective‖ ^ 2) = offset)
    (update : (radius ^ 2) • effective - (radius * nextRadius) • nextEffective =
      derivative - inner ℝ effective derivative • effective) :
    radius ^ 2 * (nextRadius ^ 2 - radius ^ 2) =
      ‖derivative - inner ℝ effective derivative • effective‖ ^ 2 -
        2 * offset * inner ℝ effective derivative := by
  have step : (radius * nextRadius) • nextEffective =
      (radius ^ 2) • effective - (derivative - inner ℝ effective derivative • effective) := by
    rw [← update, sub_sub_cancel]
  have identity := congrArg (fun value : Space => ‖value‖ ^ 2) step
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (mul_pos positive nextPositive),
    norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos (sq_pos_of_pos positive),
    real_inner_smul_left, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
    at identity
  linear_combination identity + radius ^ 2 * next -
    (radius ^ 2 + 2 * inner ℝ effective derivative) * current

-- A nonstationary example takes one step from raw weight zero to minus one.
example : (1 : ℝ) ^ 2 * (Real.sqrt 2 ^ 2 - 1 ^ 2) =
    ‖(1 : ℝ) - inner ℝ (0 : ℝ) 1 • (0 : ℝ)‖ ^ 2 - 2 * 1 * inner ℝ (0 : ℝ) 1 := by
  apply normalizedRadialWork (nextEffective := -(Real.sqrt 2)⁻¹) (by norm_num) (by positivity)
  · norm_num
  · rw [Real.norm_eq_abs, sq_abs, neg_sq, inv_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  · simp only [smul_eq_mul]
    have nonzero : Real.sqrt 2 ≠ 0 := by positivity
    field_simp
    ring

/-- Equation (6) of the normalized limit note. Every converging normalized
group with converging derivative satisfies the stationarity conditions
for the closed unit ball and its raw gradient tends to zero.
Its radial multiplier fixes the exact coefficient
of linear growth of the fourth power of the raw normalization radius. -/
theorem normalizedGroupLimit {radius : ℕ → ℝ} {effective derivative : ℕ → Space}
    {offset : ℝ} {point limit : Space}
    (offsetPositive : 0 < offset) (positive : ∀ epoch, 0 < radius epoch)
    (normalized : ∀ epoch, radius epoch ^ 2 * (1 - ‖effective epoch‖ ^ 2) = offset)
    (update : ∀ epoch, (radius epoch ^ 2) • effective epoch -
        (radius epoch * radius (epoch + 1)) • effective (epoch + 1) =
      derivative epoch - inner ℝ (effective epoch) (derivative epoch) • effective epoch)
    (positions : Tendsto effective atTop (𝓝 point))
    (derivatives : Tendsto derivative atTop (𝓝 limit)) :
    ‖point‖ ^ 2 ≤ 1 ∧
    limit = inner ℝ point limit • point ∧
    inner ℝ point limit ≤ 0 ∧
    (1 - ‖point‖ ^ 2) * inner ℝ point limit = 0 ∧
    Tendsto (fun epoch => (radius epoch)⁻¹ • (derivative epoch -
      inner ℝ (effective epoch) (derivative epoch) • effective epoch)) atTop (𝓝 0) ∧
    Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ * radius epoch ^ 4) atTop
      (𝓝 (-4 * offset * inner ℝ point limit)) := by
  have feasible : ‖point‖ ^ 2 ≤ 1 := by
    refine le_of_tendsto_of_tendsto' (positions.norm.pow 2) tendsto_const_nhds fun epoch => ?_
    by_contra! outside
    have contradiction := mul_nonpos_of_nonneg_of_nonpos (sq_nonneg (radius epoch))
      (show 1 - ‖effective epoch‖ ^ 2 ≤ 0 by linarith)
    rw [normalized] at contradiction
    linarith
  have radial := positions.inner (𝕜 := ℝ) derivatives
  have forces := derivatives.sub (radial.smul positions)
  have works := (forces.norm.pow 2).sub (radial.const_mul (2 * offset))
  have fractions := (tendsto_const_nhds (x := (1 : ℝ))).sub (positions.norm.pow 2)
  have identity := fun epoch => normalizedRadialWork (positive epoch) (positive (epoch + 1))
    (normalized epoch) (normalized (epoch + 1)) (update epoch)
  obtain ⟨change, growth, sign⟩ := radiusDriftLimit (squared := fun epoch => radius epoch ^ 2)
    offsetPositive normalized identity fractions works
  have zero := rescaledGradientLimit positive update change positions forces
  have stationary := sub_eq_zero.mp zero
  rw [zero, norm_zero] at sign growth
  have nonpositive : inner ℝ point limit ≤ 0 := by
    by_contra! wrong
    nlinarith only [sign, mul_pos offsetPositive wrong]
  have complement : (1 - ‖point‖ ^ 2) * inner ℝ point limit = 0 := by
    have radialIdentity := congrArg (fun value => inner ℝ point value) stationary
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq] at radialIdentity
    linarith only [radialIdentity]
  refine ⟨feasible, stationary, nonpositive, complement, ?_, ?_⟩
  · have upper := forces.norm.const_mul (Real.sqrt offset)⁻¹
    rw [zero, norm_zero, mul_zero] at upper
    refine squeeze_zero_norm (fun epoch => ?_) upper
    have radiusLower : Real.sqrt offset ≤ radius epoch := by
      apply Real.sqrt_le_iff.mpr
      refine ⟨(positive epoch).le, ?_⟩
      have product := mul_nonneg (sq_nonneg (radius epoch)) (sq_nonneg ‖effective epoch‖)
      linarith only [product, normalized epoch]
    have inverse := inv_anti₀ (Real.sqrt_pos_of_pos offsetPositive) radiusLower
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (positive epoch).le)]
    exact mul_le_mul_of_nonneg_right inverse (norm_nonneg _)
  have exponent : ∀ value : ℝ, value ^ 4 = (value ^ 2) ^ 2 := fun value => pow_mul value 2 2
  have coefficient : -4 * offset * inner ℝ point limit =
      2 * ((0 : ℝ) ^ 2 - 2 * offset * inner ℝ point limit) := by ring
  simp only [exponent, coefficient]
  exact growth

-- Nonzero constant raw weight, zero effective derivative.
example : ‖(1 / 2 : ℝ)‖ ^ 2 ≤ 1 ∧
    (0 : ℝ) = inner ℝ (1 / 2 : ℝ) 0 • (1 / 2 : ℝ) ∧
    inner ℝ (1 / 2 : ℝ) 0 ≤ 0 ∧
    (1 - ‖(1 / 2 : ℝ)‖ ^ 2) * inner ℝ (1 / 2 : ℝ) 0 = 0 ∧
    Tendsto (fun _ : ℕ => (2 : ℝ)⁻¹ • ((0 : ℝ) -
      inner ℝ (1 / 2 : ℝ) 0 • (1 / 2 : ℝ))) atTop (𝓝 0) ∧
    Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ * (2 : ℝ) ^ 4) atTop
      (𝓝 (-4 * 3 * inner ℝ (1 / 2 : ℝ) 0)) := by
  apply normalizedGroupLimit (radius := fun _ => 2) (effective := fun _ => (1 / 2 : ℝ))
    (derivative := fun _ => 0) (by norm_num) (by intro epoch; norm_num)
  · intro epoch
    norm_num [Real.norm_eq_abs]
  · intro epoch
    norm_num
  · exact tendsto_const_nhds
  · exact tendsto_const_nhds

end Transformer.Rotate90.CapriNanoVersionTwo
