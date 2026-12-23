module

public import Transformer.Grokking.Protocol.AdamConvergence.RateGain

/-!
# The curvature that a mode of AdamW needs

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). A mode of the linear part of an update that is multiplied by
`z` exists when `H d = modeWeight z · d` for the derivative `H` of the gradient, where in each
coordinate `modeWeight z = (1 - rate · decay - z) / (rate · modeGain z)`.

* The weights of the flipping modes `z = -y` are positive, those of the drifting modes `z = y` are
  negative, and both grow at least linearly in `y ≥ 1` (`le_modeWeight_neg`, `le_neg_modeWeight`).
* At `z = -1` the weight is `flipWeight`: the curvature above which a coordinate overshoots by more
  than it had. Where the gradient vanishes it is
  `(2 - rate · decay) (1 + β₁) ε / (rate (1 - β₁))` (`flipWeight_zero_slope`), the bound of the
  heavy ball: `38 ε / rate` for `β₁ = 0.9` without decay. A gradient `g ≠ 0` moves the second
  moment to first order and raises the bound, to at most
  `(2 - rate · decay) (1 + β₁) (|g| + ε)² / (rate (1 - β₁) ε)` (`flipWeight_le`).
* At `z = 1` the weight is `-decay (|g| + ε)² / ε` (`modeWeight_one`), whatever the rate: minus the
  second derivative of the penalty of item WD17 of `review/flat_spectrum.md` at a rest point.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- The weight of a mode: a mode with the factor `factor` satisfies `H d = modeWeight · d`, in a
coordinate with the decay `decay` and the gradient `slope`. -/
noncomputable def modeWeight (hyper : Hyper) (decay slope factor : ℝ) : ℝ :=
  (1 - hyper.rate * decay - factor) / (hyper.rate * modeGain hyper slope factor)

/-- **The largest curvature that does not flip**, in a coordinate with the decay `decay` and the
gradient `slope`: `(2 - rate · decay) / (rate (a₁ / s - |g| a₂ / s²))` with `s = |g| + ε` and
`aₖ = (1 - βₖ) / (1 + βₖ)` (`flipWeight_eq`). -/
noncomputable def flipWeight (hyper : Hyper) (decay slope : ℝ) : ℝ :=
  modeWeight hyper decay slope (-1)

variable {hyper : Hyper} {decay : ℝ}

lemma continuousOn_modeWeight (steady : SteadyHyper hyper) (decay slope : ℝ) :
    ContinuousOn (modeWeight hyper decay slope) {factor | 1 ≤ |factor|} :=
  ContinuousOn.div (by fun_prop) (continuousOn_const.mul (continuousOn_modeGain steady slope))
    fun _ outside => (mul_pos steady.rate_pos (modeGain_pos steady slope outside)).ne'

/-- **The weights of the flipping modes grow** at least like `ε / rate · (y + 1 - rate · decay)`. -/
theorem le_modeWeight_neg (steady : SteadyHyper hyper) (shrinks : hyper.rate * decay ≤ 1)
    (slope : ℝ) {speed : ℝ} (fast : 1 ≤ speed) :
    hyper.eps / hyper.rate * (speed + (1 - hyper.rate * decay)) ≤
      modeWeight hyper decay slope (-speed) := by
  have outside : 1 ≤ |(-speed)| := by rwa [abs_neg, abs_of_nonneg (by linarith)]
  have gain_pos := modeGain_pos steady slope outside
  have gain_le := modeGain_le steady slope outside
  rw [le_div_iff₀ steady.eps_pos] at gain_le
  have rate_pos := steady.rate_pos
  rw [modeWeight, div_mul_eq_mul_div, div_le_div_iff₀ rate_pos (by positivity)]
  have top : 0 ≤ speed + (1 - hyper.rate * decay) := by linarith
  nlinarith [mul_le_mul_of_nonneg_left gain_le (mul_nonneg top rate_pos.le)]

/-- **The weights of the drifting modes are negative and grow** at least like
`ε / rate · (y - 1 + rate · decay)`. -/
theorem le_neg_modeWeight (steady : SteadyHyper hyper) (decay_nonneg : 0 ≤ decay)
    (slope : ℝ) {speed : ℝ} (fast : 1 ≤ speed) :
    hyper.eps / hyper.rate * (speed - (1 - hyper.rate * decay)) ≤
      -modeWeight hyper decay slope speed := by
  have outside : 1 ≤ |speed| := by rwa [abs_of_nonneg (by linarith)]
  have gain_pos := modeGain_pos steady slope outside
  have gain_le := modeGain_le steady slope outside
  rw [le_div_iff₀ steady.eps_pos] at gain_le
  have rate_pos := steady.rate_pos
  rw [modeWeight, ← neg_div, div_mul_eq_mul_div, div_le_div_iff₀ rate_pos (by positivity)]
  have top : 0 ≤ speed - (1 - hyper.rate * decay) := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left gain_le (mul_nonneg top rate_pos.le)]

lemma filterGain_neg_one {beta : ℝ} (nonneg : 0 ≤ beta) :
    filterGain beta (-1) = (1 - beta) / (1 + beta) := by
  rw [filterGain, div_eq_div_iff (by linarith : (-1 : ℝ) - beta < 0).ne (by positivity)]
  ring

/-- **The flip weight in closed form.** -/
theorem flipWeight_eq (steady : SteadyHyper hyper) (decay slope : ℝ) :
    flipWeight hyper decay slope = (2 - hyper.rate * decay) / (hyper.rate *
      ((1 - hyper.beta1) / (1 + hyper.beta1) / (|slope| + hyper.eps) -
        |slope| * ((1 - hyper.beta2) / (1 + hyper.beta2)) / (|slope| + hyper.eps) ^ 2)) := by
  rw [flipWeight, modeWeight, modeGain, filterGain_neg_one steady.beta1_pos.le,
    filterGain_neg_one steady.beta2_pos.le]
  ring

/-- **The flip weight where the gradient vanishes**, the bound of the heavy ball. -/
theorem flipWeight_zero_slope (steady : SteadyHyper hyper) (decay : ℝ) :
    flipWeight hyper decay 0 =
      (2 - hyper.rate * decay) * (1 + hyper.beta1) * hyper.eps /
        (hyper.rate * (1 - hyper.beta1)) := by
  have rate_ne := steady.rate_pos.ne'
  have eps_ne := steady.eps_pos.ne'
  have room : 1 - hyper.beta1 ≠ 0 := by linarith [steady.beta1_lt]
  have more : 1 + hyper.beta1 ≠ 0 := by linarith [steady.beta1_pos]
  rw [flipWeight_eq steady]
  simp only [abs_zero, zero_add, zero_mul, zero_div, sub_zero]
  field_simp

/-- **A gradient raises the flip weight** by at most the factor `((|g| + ε) / ε)²`. -/
theorem flipWeight_le (steady : SteadyHyper hyper) (shrinks : hyper.rate * decay ≤ 2)
    (slope : ℝ) :
    flipWeight hyper decay slope ≤ (2 - hyper.rate * decay) * (1 + hyper.beta1) *
      (|slope| + hyper.eps) ^ 2 / (hyper.rate * (1 - hyper.beta1) * hyper.eps) := by
  have rate_pos := steady.rate_pos
  have eps_pos := steady.eps_pos
  have scale_pos := steady.scale_pos slope
  have room : 0 < 1 - hyper.beta1 := by linarith [steady.beta1_lt]
  have more : 0 < 1 + hyper.beta1 := by linarith [steady.beta1_pos]
  have order := filterGain_antitone (factor := -1) steady.beta1_pos.le steady.beta1_le
    steady.beta2_lt (by simp)
  have gain : (1 - hyper.beta1) / (1 + hyper.beta1) * hyper.eps / (|slope| + hyper.eps) ^ 2 ≤
      modeGain hyper slope (-1) := by
    rw [modeGain, ← filterGain_neg_one steady.beta1_pos.le, ← sub_nonneg]
    have split : filterGain hyper.beta1 (-1) / (|slope| + hyper.eps) -
        |slope| * filterGain hyper.beta2 (-1) / (|slope| + hyper.eps) ^ 2 -
        filterGain hyper.beta1 (-1) * hyper.eps / (|slope| + hyper.eps) ^ 2 =
        |slope| * (filterGain hyper.beta1 (-1) - filterGain hyper.beta2 (-1)) /
          (|slope| + hyper.eps) ^ 2 := by
      field_simp
      ring
    rw [split]
    exact div_nonneg (mul_nonneg (abs_nonneg _) (sub_nonneg.2 order)) (sq_nonneg _)
  calc flipWeight hyper decay slope ≤ (2 - hyper.rate * decay) / (hyper.rate *
        ((1 - hyper.beta1) / (1 + hyper.beta1) * hyper.eps / (|slope| + hyper.eps) ^ 2)) := by
        rw [flipWeight, modeWeight,
          show 1 - hyper.rate * decay - -1 = 2 - hyper.rate * decay by ring]
        gcongr
    _ = _ := by field_simp

/-- **The weight of a constant mode** is minus `decay (|g| + ε)² / ε`, and the rate is not in it. -/
theorem modeWeight_one (steady : SteadyHyper hyper) (decay slope : ℝ) :
    modeWeight hyper decay slope 1 = -(decay * ((|slope| + hyper.eps) ^ 2 / hyper.eps)) := by
  have rate_ne := steady.rate_pos.ne'
  have eps_ne := steady.eps_pos.ne'
  have scale_ne := (steady.scale_pos slope).ne'
  have first : 1 - hyper.beta1 ≠ 0 := by linarith [steady.beta1_lt]
  have second : 1 - hyper.beta2 ≠ 0 := by linarith [steady.beta2_lt]
  have gain : modeGain hyper slope 1 = hyper.eps / (|slope| + hyper.eps) ^ 2 := by
    rw [modeGain, filterGain, filterGain, one_mul, one_mul, div_self first, div_self second]
    field_simp
    ring
  rw [modeWeight, gain]
  field_simp
  ring

/-! The witnesses: the constants of the source, the decay `1` and the gradient `1`. At the rate
`1/1000`, `β₁ = 9/10` and `ε = 10⁻⁸` the flip weight without decay and gradient is
`38 ε / rate = 3.8 · 10⁻⁴`. -/

example := le_modeWeight_neg (decay := 1) steadyHyper_source (by norm_num [Hyper.source]) 1
  one_le_two

example := le_neg_modeWeight (decay := 1) steadyHyper_source zero_le_one 1 one_le_two

example := flipWeight_eq steadyHyper_source 1 1

example : flipWeight (Hyper.source 1) 0 0 = 38 / 10 ^ 5 := by
  rw [flipWeight_zero_slope steadyHyper_source]
  norm_num [Hyper.source]

example := flipWeight_le (decay := 1) steadyHyper_source (by norm_num [Hyper.source]) 1

example := modeWeight_one steadyHyper_source 1 1

example := continuousOn_modeWeight steadyHyper_source 1 1

example := filterGain_neg_one (beta := 9 / 10) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
