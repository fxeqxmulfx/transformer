module

public import Transformer.Grokking.Protocol.AdamConvergence.RateCubic
public import Transformer.Grokking.Protocol.AdamConvergence.RateWeights

/-!
# In one coordinate the flip weight is the exact threshold

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). `RateModes` shows that a curvature above `flipWeight` gives a
mode with a factor below `-1`. Here is the converse for one coordinate with a positive curvature:
below `flipWeight` every mode of the linear part of the update, also every complex one, has a factor
of modulus below one (`norm_factor_lt_one`). So in one coordinate no other instability comes first,
neither an oscillation of the momentum nor one of the second moment, and the change of the second
moment is taken into account: it is what separates `flipWeight` at a gradient `g ≠ 0` from the
bound of the heavy ball.

A factor `z` is a root of `(z - ρ) (z - β₁) (z - β₂) + rate · H · z (a (z - β₂) - b (z - β₁))` with
`ρ = 1 - rate · decay`, `a = (1 - β₁) / s`, `b = |g| (1 - β₂) / s²` and `s = |g| + ε`, and `b ≤ a`
because `β₁ ≤ β₂`. By `RateCubic` a root outside the disk is real, and a real one needs a curvature
of at least `flipWeight` (`flipWeight_le_modeWeight`). For several coordinates the threshold of
`RateModes` is proved in one direction only.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {hyper : Hyper} {decay slope curvature : ℝ}

/-- **Faster flips need more curvature**: among the flipping modes the slowest, `z = -1`, has the
least weight. -/
theorem flipWeight_le_modeWeight (steady : SteadyHyper hyper) (decay_nonneg : 0 ≤ decay)
    (shrinks : hyper.rate * decay ≤ 1) (slope : ℝ) {speed : ℝ} (faster : 1 ≤ speed) :
    flipWeight hyper decay slope ≤ modeWeight hyper decay slope (-speed) := by
  have scale_pos := steady.scale_pos slope
  have rate_pos := steady.rate_pos
  have beta1_pos := steady.beta1_pos
  have beta2_pos := steady.beta2_pos
  have order := steady.beta1_le
  have beta2_lt := steady.beta2_lt
  set shrink := 1 - hyper.rate * decay with shrink_eq
  have shrink_nonneg : 0 ≤ shrink := by linarith
  have shrink_le : shrink ≤ 1 := by linarith [mul_nonneg rate_pos.le decay_nonneg]
  have single {beta : ℝ} (beta_pos : 0 < beta) : (speed + shrink) * filterGain beta (-1) -
      (1 + shrink) * filterGain beta (-speed) =
        (1 - beta) * (speed - 1) * (speed - shrink * beta) / ((1 + beta) * (speed + beta)) := by
    rw [filterGain_neg_one beta_pos.le, filterGain,
      show -speed * (1 - beta) / (-speed - beta) = speed * (1 - beta) / (speed + beta) by
        rw [← neg_div_neg_eq]
        congr 1 <;> ring]
    have : speed + beta ≠ 0 := by positivity
    field_simp
    ring
  have compared : (1 - hyper.beta2) * (speed - 1) * (speed - shrink * hyper.beta2) /
      ((1 + hyper.beta2) * (speed + hyper.beta2)) ≤ (1 - hyper.beta1) * (speed - 1) *
        (speed - shrink * hyper.beta1) / ((1 + hyper.beta1) * (speed + hyper.beta1)) := by
    have room : 0 ≤ speed - shrink * hyper.beta2 := by nlinarith
    have wide : 0 ≤ 1 - hyper.beta1 := by linarith
    have ahead : 0 ≤ speed - 1 := by linarith
    gcongr
    exact mul_nonneg (mul_nonneg wide ahead) (by nlinarith)
  have gains : (1 + shrink) * modeGain hyper slope (-speed) ≤
      (speed + shrink) * modeGain hyper slope (-1) := by
    rw [← sub_nonneg]
    have split : (speed + shrink) * modeGain hyper slope (-1) -
        (1 + shrink) * modeGain hyper slope (-speed) =
        ((|slope| + hyper.eps) * ((speed + shrink) * filterGain hyper.beta1 (-1) -
          (1 + shrink) * filterGain hyper.beta1 (-speed)) -
            |slope| * ((speed + shrink) * filterGain hyper.beta2 (-1) -
              (1 + shrink) * filterGain hyper.beta2 (-speed))) / (|slope| + hyper.eps) ^ 2 := by
      rw [modeGain, modeGain]
      field_simp
      ring
    rw [split, single beta1_pos, single beta2_pos]
    refine div_nonneg (sub_nonneg.2 ?_) (sq_nonneg _)
    exact mul_le_mul (by linarith [steady.eps_pos]) compared
      (div_nonneg (mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by nlinarith))
        (by positivity)) scale_pos.le
  have slow_pos := modeGain_pos (factor := -1) steady slope (by simp)
  have fast_pos := modeGain_pos (factor := -speed) steady slope (by
    rwa [abs_neg, abs_of_nonneg (by linarith)])
  rw [flipWeight, modeWeight, modeWeight, div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left gains rate_pos.le]

/-- **Below the flip weight every mode of one coordinate fades.** Let the curvature be positive and
less than `flipWeight`. If the numbers `params`, `first`, `root`, real or complex and not all zero,
are multiplied by `factor` in the linear part of an update (`linearUpdate` for one coordinate), then
`‖factor‖ < 1`. -/
theorem norm_factor_lt_one (steady : SteadyHyper hyper) (decay_nonneg : 0 ≤ decay)
    (shrinks : hyper.rate * decay ≤ 1) (positive : 0 < curvature)
    (below : curvature < flipWeight hyper decay slope) {factor params first root : ℂ}
    (nonzero : ¬(params = 0 ∧ first = 0 ∧ root = 0))
    (first_mode : hyper.beta1 * first + (1 - hyper.beta1) * (curvature * params) = factor * first)
    (root_mode : hyper.beta2 * root + (1 - hyper.beta2) * (slope / |slope| : ℝ) *
      (curvature * params) = factor * root)
    (params_mode : (1 - hyper.rate * decay) * params - hyper.rate *
      (factor * first / (|slope| + hyper.eps : ℝ) -
        slope * (factor * root) / (|slope| + hyper.eps : ℝ) ^ 2) = factor * params) :
    ‖factor‖ < 1 := by
  by_contra! outside
  have scale_pos := steady.scale_pos slope
  have rate_pos := steady.rate_pos
  have away {beta : ℝ} (nonneg : 0 ≤ beta) (less : beta < 1) : factor - beta ≠ 0 := fun zero => by
    rw [sub_eq_zero.1 zero, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg nonneg] at outside
    linarith
  have first_ne := away steady.beta1_pos.le steady.beta1_lt
  have second_ne := away steady.beta2_pos.le steady.beta2_lt
  have params_ne : params ≠ 0 := fun zero => nonzero ⟨zero, by
    rw [zero, mul_zero, mul_zero, add_zero] at first_mode
    exact (mul_eq_zero.1 (by linear_combination -first_mode : (factor - hyper.beta1) * first = 0)
      ).resolve_left first_ne, by
    rw [zero, mul_zero, mul_zero, add_zero] at root_mode
    exact (mul_eq_zero.1 (by linear_combination -root_mode : (factor - hyper.beta2) * root = 0)
      ).resolve_left second_ne⟩
  have scale_ne : ((|slope| + hyper.eps : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 scale_pos.ne'
  set scale := |slope| + hyper.eps with scale_eq
  have size : (slope : ℂ) * (slope / |slope| : ℝ) = (|slope| : ℝ) := by
    rw [← Complex.ofReal_mul, mul_div_assoc', ← sq, ← sq_abs, sq, mul_self_div_self]
  have cubic : (factor - (1 - hyper.rate * decay : ℝ)) * (factor - hyper.beta1) *
      (factor - hyper.beta2) + factor *
        ((hyper.rate * curvature * (1 - hyper.beta1) / scale : ℝ) * (factor - hyper.beta2) -
          (hyper.rate * curvature * (|slope| * (1 - hyper.beta2)) / scale ^ 2 : ℝ) *
            (factor - hyper.beta1)) = 0 := by
    refine (mul_eq_zero.1 (?_ : _ * params = 0)).resolve_right params_ne
    push_cast
    rw [← size]
    field_simp
    field_simp at params_mode
    linear_combination (-(factor - hyper.beta1) * (factor - hyper.beta2)) * params_mode +
      (hyper.rate * factor * scale * (factor - hyper.beta2)) * first_mode -
        (hyper.rate * factor * slope * (factor - hyper.beta1)) * root_mode
  have beta1_lt := steady.beta1_lt
  have beta2_lt := steady.beta2_lt
  have order := steady.beta1_le
  have slow_nonneg : 0 ≤ hyper.rate * curvature * (|slope| * (1 - hyper.beta2)) / scale ^ 2 := by
    have : 0 ≤ 1 - hyper.beta2 := by linarith
    positivity
  have slow_le : hyper.rate * curvature * (|slope| * (1 - hyper.beta2)) / scale ^ 2 ≤
      hyper.rate * curvature * (1 - hyper.beta1) / scale := by
    rw [div_le_div_iff₀ (by positivity) scale_pos]
    have inner : |slope| * (1 - hyper.beta2) ≤ scale * (1 - hyper.beta1) :=
      mul_le_mul (by linarith [steady.eps_pos]) (by linarith) (by linarith) scale_pos.le
    nlinarith [mul_le_mul_of_nonneg_left inner
      (mul_nonneg (mul_pos rate_pos positive).le scale_pos.le)]
  have imaginary := im_eq_zero_of_root (by linarith)
    (by linarith [mul_nonneg rate_pos.le decay_nonneg]) steady.beta1_pos.le order beta2_lt
    slow_nonneg slow_le outside cubic
  obtain ⟨value, rfl⟩ : ∃ value : ℝ, (value : ℂ) = factor :=
    ⟨factor.re, Complex.ext rfl (by simp [imaginary])⟩
  rw [Complex.norm_real, Real.norm_eq_abs] at outside
  have first_ne' : value - hyper.beta1 ≠ 0 := by exact_mod_cast first_ne
  have second_ne' : value - hyper.beta2 ≠ 0 := by exact_mod_cast second_ne
  have real_cubic : (value - (1 - hyper.rate * decay)) * (value - hyper.beta1) *
      (value - hyper.beta2) + value * (hyper.rate * curvature * (1 - hyper.beta1) / scale *
        (value - hyper.beta2) - hyper.rate * curvature * (|slope| * (1 - hyper.beta2)) / scale ^ 2 *
          (value - hyper.beta1)) = 0 := by exact_mod_cast cubic
  have balance : value - (1 - hyper.rate * decay) +
      hyper.rate * curvature * modeGain hyper slope value = 0 := by
    refine (mul_eq_zero.1 (?_ : _ * ((value - hyper.beta1) * (value - hyper.beta2)) = 0)
      ).resolve_right (mul_ne_zero first_ne' second_ne')
    rw [modeGain, filterGain, filterGain, ← scale_eq, ← real_cubic]
    field_simp
  have gain_pos := modeGain_pos steady slope outside
  have push : 0 < hyper.rate * curvature * modeGain hyper slope value := by positivity
  rcases le_neg_one_or_one_le outside with flips | drifts
  · have weight := flipWeight_le_modeWeight steady decay_nonneg shrinks slope (speed := -value)
      (by linarith)
    rw [neg_neg] at weight
    have less := below.trans_le weight
    rw [modeWeight, lt_div_iff₀ (by positivity)] at less
    linarith
  · linarith [mul_nonneg rate_pos.le decay_nonneg]

/-! The witnesses: the constants of the source without decay and gradient, the flip weight
`38 / 10⁵`, a tenth of that as the curvature, and the mode of the second moment alone, which is
multiplied by `β₂`. -/

example := flipWeight_le_modeWeight steadyHyper_source zero_le_one (by norm_num [Hyper.source]) 1
  one_le_two

example := norm_factor_lt_one (decay := 0) (slope := 0) (curvature := 38 / 10 ^ 6) (params := 0)
  (first := 0) (root := 1) (factor := (49 / 50 : ℝ)) steadyHyper_source le_rfl (by simp)
  (by norm_num) (by rw [flipWeight_zero_slope steadyHyper_source]; norm_num [Hyper.source])
  (by simp) (by simp) (by simp [Hyper.source]) (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
