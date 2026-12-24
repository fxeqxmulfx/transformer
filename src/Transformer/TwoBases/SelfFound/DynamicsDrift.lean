module

public import Transformer.TwoBases.SelfFound.DynamicsMinimum

/-!
# The three sizes of a unit during training

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

The gradient pulls on the squared sizes of the three functions with the same force, apart from the
weight decay (`sum_weights_gradient`). So one step of gradient descent multiplies the difference of
two squared sizes by `1 - 2 · rate · decay`, up to an error of `rate² · ‖gradient‖²`
(`sub_roleSquare_gradientStep`).

`balancedRegion` holds the units whose loss and whose differences of squared sizes are bounded. It
is compact even without decay (`isCompact_balancedRegion`): a bounded loss bounds the product of
the three squared sizes, and three numbers with a bounded product and bounded differences are
bounded.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ}

/-- The weights whose loss is at most `level` and whose three sizes differ by at most `width`. -/
def balancedRegion (gain decay level width : ℝ) : Set (RoleWeights mode) :=
  {weights | modeLoss gain decay weights ≤ level ∧
    ∀ role other, |roleSquare weights role - roleSquare weights other| ≤ width}

/-- A bounded loss bounds the product of the three sizes. -/
lemma product_le_of_modeLoss_le (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    {weights : RoleWeights mode} {level : ℝ} (low : modeLoss gain decay weights ≤ level) :
    roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 ≤
      4 * |level| + 4 * gain ^ 2 := by
  have h := (meanSize_le_modeLoss gain_nonneg decay_nonneg weights).trans low
  rw [← meanSize_pow weights]
  nlinarith [sq_nonneg (meanSize weights ^ 3 - 2 * gain), le_abs_self level,
    mul_nonneg decay_nonneg (sq_nonneg (meanSize weights))]

/-- **Units with a bounded loss and bounded differences of sizes form a compact set.** -/
theorem isCompact_balancedRegion (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (level width : ℝ) :
    IsCompact (balancedRegion gain decay level width : Set (RoleWeights mode)) := by
  have hclosed : IsClosed (balancedRegion gain decay level width : Set (RoleWeights mode)) := by
    have hloss : IsClosed {weights : RoleWeights mode | modeLoss gain decay weights ≤ level} :=
      isClosed_le ((analyticOnNhd_modeLoss gain decay).contDiff (n := 1)).continuous
        continuous_const
    have hsizes : IsClosed (⋂ role, ⋂ other, {weights : RoleWeights mode |
        |roleSquare weights role - roleSquare weights other| ≤ width}) :=
      isClosed_iInter fun role => isClosed_iInter fun other => isClosed_le
        ((continuous_roleSquare role).sub (continuous_roleSquare other)).abs continuous_const
    convert hloss.inter hsizes using 1
    ext weights
    simp [balancedRegion]
  refine Metric.isCompact_of_isClosed_isBounded hclosed ?_
  rw [isBounded_iff_forall_norm_le]
  refine ⟨3 * (|width| + (4 * |level| + 4 * gain ^ 2) + 1) + 1, fun weights hweights => ?_⟩
  set bound := 4 * |level| + 4 * gain ^ 2 with hbound
  have hbound0 : 0 ≤ bound := by positivity
  have hproduct := product_le_of_modeLoss_le gain_nonneg decay_nonneg hweights.1
  have hsmall : ∀ role, roleSquare weights role ≤ |width| + bound + 1 := fun role => by
    by_contra hlarge
    push Not at hlarge
    have hall : ∀ other, bound + 1 < roleSquare weights other := fun other => by
      have h1 := (le_abs_self _).trans ((hweights.2 role other).trans (le_abs_self width))
      linarith
    have h01 : bound + 1 ≤ roleSquare weights 0 * roleSquare weights 1 := by
      nlinarith [hall 0, hall 1]
    nlinarith [hall 2, h01]
  have hsquare := norm_sq_eq_roleSquare weights
  have h0 := hsmall 0
  have h1 := hsmall 1
  have h2 := hsmall 2
  nlinarith [norm_nonneg weights, abs_nonneg width]

example := isCompact_balancedRegion (mode := Fin 2) one_pos.le le_rfl 1 1

section Step

variable [DecidableEq mode]

/-- The pull of the gradient on the size of one role: the same for the three roles, apart from the
weight decay. -/
lemma sum_weights_gradient (weights : RoleWeights mode) (role : Fin 3) :
    ∑ place, (conj (weights (role, place)) *
        gradient (modeLoss gain decay) weights (role, place)).re =
      roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 +
        decay * roleSquare weights role - gain * (∑ place, modeProduct weights place).re := by
  have h : ∀ place, (conj (weights (role, place)) *
      gradient (modeLoss gain decay) weights (role, place)).re =
      roleRate decay weights role * ‖weights (role, place)‖ ^ 2 -
        gain * (modeProduct weights place).re := fun place => by
    rw [gradient_modeLoss_apply, modeProduct_eq weights role place, Complex.sq_norm,
      Complex.normSq_apply]
    simp only [Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im, Complex.conj_re,
      Complex.conj_im, Complex.ofReal_re, Complex.ofReal_im]
    ring
  simp_rw [h]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Complex.re_sum]
  have hcycle : roleRate decay weights role * roleSquare weights role =
      roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 +
        decay * roleSquare weights role := by
    have h12 : (1 : Fin 3) + 1 = 2 := rfl
    have h13 : (1 : Fin 3) + 2 = 0 := rfl
    have h21 : (2 : Fin 3) + 1 = 0 := rfl
    have h22 : (2 : Fin 3) + 2 = 1 := rfl
    unfold roleRate
    fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, zero_add, h12, h13,
      h21, h22] <;> ring
  rw [← hcycle]
  rfl

/-- **One step of training on the size of one role.** -/
lemma roleSquare_gradientStep (rate : ℝ) (weights : RoleWeights mode) (role : Fin 3) :
    roleSquare (gradientStep (modeLoss gain decay) rate weights) role =
      roleSquare weights role - 2 * rate * (roleSquare weights 0 * roleSquare weights 1 *
        roleSquare weights 2 + decay * roleSquare weights role -
          gain * (∑ place, modeProduct weights place).re) +
        rate ^ 2 * roleSquare (gradient (modeLoss gain decay) weights) role := by
  rw [← sum_weights_gradient weights role]
  simp only [roleSquare, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun place _ => ?_
  rw [gradientStep, PiLp.sub_apply, PiLp.smul_apply]
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im,
    Complex.real_smul, Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
    Complex.conj_re, Complex.conj_im]
  ring

/-- **The difference of two squared sizes** shrinks by the weight decay and moves otherwise by at
most `rate² · ‖gradient‖²`. -/
lemma sub_roleSquare_gradientStep (rate : ℝ) (weights : RoleWeights mode) (role other : Fin 3) :
    |roleSquare (gradientStep (modeLoss gain decay) rate weights) role -
        roleSquare (gradientStep (modeLoss gain decay) rate weights) other -
        (1 - 2 * rate * decay) * (roleSquare weights role - roleSquare weights other)| ≤
      rate ^ 2 * ‖gradient (modeLoss gain decay) weights‖ ^ 2 := by
  have hbound : ∀ role, roleSquare (gradient (modeLoss gain decay) weights) role ≤
      ‖gradient (modeLoss gain decay) weights‖ ^ 2 := fun role => by
    rw [norm_sq_eq_roleSquare]
    have h0 := roleSquare_nonneg (gradient (modeLoss gain decay) weights) 0
    have h1 := roleSquare_nonneg (gradient (modeLoss gain decay) weights) 1
    have h2 := roleSquare_nonneg (gradient (modeLoss gain decay) weights) 2
    fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] <;> linarith
  have h1 := roleSquare_nonneg (gradient (modeLoss gain decay) weights) role
  have h2 := roleSquare_nonneg (gradient (modeLoss gain decay) weights) other
  rw [roleSquare_gradientStep, roleSquare_gradientStep,
    show ∀ firstSize secondSize firstSlope secondSlope product pull : ℝ,
      firstSize - 2 * rate * (product + decay * firstSize - pull) + rate ^ 2 * firstSlope -
        (secondSize - 2 * rate * (product + decay * secondSize - pull) + rate ^ 2 * secondSlope) -
        (1 - 2 * rate * decay) * (firstSize - secondSize) =
      rate ^ 2 * (firstSlope - secondSlope) from fun _ _ _ _ _ _ => by ring,
    abs_mul, abs_of_nonneg (sq_nonneg rate)]
  refine mul_le_mul_of_nonneg_left (abs_le.2 ⟨?_, ?_⟩) (sq_nonneg rate)
  · linarith [hbound other]
  · linarith [hbound role]

end Step

end Transformer.TwoBases.SelfFound
