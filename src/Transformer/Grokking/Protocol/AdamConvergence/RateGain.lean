module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# The gain of a mode of AdamW

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares); openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step`. Near a rest point the moments and the parameters follow a linear map. A mode
of it is multiplied by one number `z`, its `factor`, at every update. A moving average with the
memory `β` answers a mode `z ^ t` with the gain `z (1 - β) / (z - β)` (`filterGain`): `1` at
`z = 1`, and only `(1 - β) / (1 + β)` at `z = -1`, where the signs alternate and cancel.

In a coordinate with the gradient `g` and the scale `s = |g| + ε` the direction `m / (√v + ε)` has
the derivative `dm / s - g d√v / s²`, and `√v` changes by `sign g` times an average of the changes
of the gradient. So a change `H dx` of the gradient enters the update with the gain
`gain₁ / s - |g| gain₂ / s²` (`modeGain`), with the gains of `β₁` and `β₂`.

For `0 < β₁ ≤ β₂ < 1` the gain is positive and at most `1 / ε` whenever `|z| ≥ 1`
(`modeGain_pos`, `modeGain_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- The conditions on the constants: a positive rate, `0 < β₁ ≤ β₂ < 1`, `ε > 0`, and a decay with
`0 ≤ rate · decay < 1`. The constants of the recorded runs satisfy them. -/
structure SteadyHyper (hyper : Hyper) : Prop where
  rate_pos : 0 < hyper.rate
  beta1_pos : 0 < hyper.beta1
  beta1_le : hyper.beta1 ≤ hyper.beta2
  beta2_lt : hyper.beta2 < 1
  eps_pos : 0 < hyper.eps
  decay_nonneg : 0 ≤ hyper.decay
  shrinks : hyper.rate * hyper.decay < 1

/-- The gain of a moving average with the memory `beta` on a mode that is multiplied by `factor` at
every update. -/
noncomputable def filterGain (beta factor : ℝ) : ℝ := factor * (1 - beta) / (factor - beta)

/-- The gain from a change of the gradient to a change of the direction `m / (√v + ε)`, in a
coordinate with the gradient `slope`, on a mode that is multiplied by `factor`. -/
noncomputable def modeGain (hyper : Hyper) (slope factor : ℝ) : ℝ :=
  filterGain hyper.beta1 factor / (|slope| + hyper.eps) -
    |slope| * filterGain hyper.beta2 factor / (|slope| + hyper.eps) ^ 2

variable {beta smaller larger factor : ℝ}

/-- The factors of the modes that do not fade are `≤ -1` or `≥ 1`. -/
lemma le_neg_one_or_one_le (outside : 1 ≤ |factor|) : factor ≤ -1 ∨ 1 ≤ factor :=
  (le_abs'.1 outside)

lemma filterGain_pos (nonneg : 0 ≤ beta) (less : beta < 1) (outside : 1 ≤ |factor|) :
    0 < filterGain beta factor := by
  rw [filterGain]
  rcases le_neg_one_or_one_le outside with flips | drifts
  · exact div_pos_of_neg_of_neg (by nlinarith) (by linarith)
  · exact div_pos (mul_pos (by linarith) (by linarith)) (by linarith)

/-- A gain is at most one. -/
lemma filterGain_le_one (nonneg : 0 ≤ beta) (less : beta < 1) (outside : 1 ≤ |factor|) :
    filterGain beta factor ≤ 1 := by
  rw [filterGain]
  rcases le_neg_one_or_one_le outside with flips | drifts
  · rw [div_le_one_of_neg (by linarith)]
    nlinarith
  · rw [div_le_one (by linarith)]
    nlinarith

/-- **A longer memory answers less** to a mode that does not fade. -/
lemma filterGain_antitone (nonneg : 0 ≤ smaller) (order : smaller ≤ larger) (less : larger < 1)
    (outside : 1 ≤ |factor|) : filterGain larger factor ≤ filterGain smaller factor := by
  rw [← sub_nonneg, filterGain, filterGain]
  have difference : factor * (1 - smaller) / (factor - smaller) -
      factor * (1 - larger) / (factor - larger) =
      factor * (factor - 1) * (larger - smaller) / ((factor - smaller) * (factor - larger)) := by
    rcases le_neg_one_or_one_le outside with flips | drifts
    · rw [div_sub_div _ _ (by linarith : factor - smaller < 0).ne
        (by linarith : factor - larger < 0).ne]
      ring
    · rw [div_sub_div _ _ (by linarith : 0 < factor - smaller).ne'
        (by linarith : 0 < factor - larger).ne']
      ring
  rw [difference]
  rcases le_neg_one_or_one_le outside with flips | drifts
  · exact div_nonneg (mul_nonneg (mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith))
      (by linarith)) (mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith))
  · exact div_nonneg (mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith))
      (mul_nonneg (by linarith) (by linarith))

variable {hyper : Hyper}

namespace SteadyHyper

lemma beta1_lt (steady : SteadyHyper hyper) : hyper.beta1 < 1 :=
  steady.beta1_le.trans_lt steady.beta2_lt

lemma beta2_pos (steady : SteadyHyper hyper) : 0 < hyper.beta2 :=
  steady.beta1_pos.trans_le steady.beta1_le

lemma scale_pos (steady : SteadyHyper hyper) (slope : ℝ) : 0 < |slope| + hyper.eps :=
  add_pos_of_nonneg_of_pos (abs_nonneg _) steady.eps_pos

end SteadyHyper

/-- **The gain is positive** at the modes that do not fade, by `β₁ ≤ β₂` and `|g| < |g| + ε`. -/
theorem modeGain_pos (steady : SteadyHyper hyper) (slope : ℝ) (outside : 1 ≤ |factor|) :
    0 < modeGain hyper slope factor := by
  have scale_pos := steady.scale_pos slope
  have first := filterGain_pos steady.beta1_pos.le steady.beta1_lt outside
  have order := filterGain_antitone steady.beta1_pos.le steady.beta1_le steady.beta2_lt outside
  have product : |slope| * filterGain hyper.beta2 factor <
      (|slope| + hyper.eps) * filterGain hyper.beta1 factor := by
    nlinarith [mul_le_mul_of_nonneg_left order (abs_nonneg slope), mul_pos steady.eps_pos first]
  rw [modeGain, sub_pos, div_lt_div_iff₀ (by positivity) scale_pos]
  nlinarith [mul_lt_mul_of_pos_right product scale_pos]

/-- The gain is at most `1 / ε`. -/
theorem modeGain_le (steady : SteadyHyper hyper) (slope : ℝ) (outside : 1 ≤ |factor|) :
    modeGain hyper slope factor ≤ 1 / hyper.eps := by
  have scale_pos := steady.scale_pos slope
  have second := filterGain_pos steady.beta2_pos.le steady.beta2_lt outside
  have less : 0 ≤ |slope| * filterGain hyper.beta2 factor / (|slope| + hyper.eps) ^ 2 := by
    positivity
  calc modeGain hyper slope factor ≤ filterGain hyper.beta1 factor / (|slope| + hyper.eps) :=
        sub_le_self _ less
    _ ≤ 1 / hyper.eps := div_le_div₀ zero_le_one
        (filterGain_le_one steady.beta1_pos.le steady.beta1_lt outside) steady.eps_pos
        (le_add_of_nonneg_left (abs_nonneg _))

/-- The gain, as a function of the factor, is continuous on the modes that do not fade. -/
lemma continuousOn_modeGain (steady : SteadyHyper hyper) (slope : ℝ) :
    ContinuousOn (modeGain hyper slope) {factor | 1 ≤ |factor|} := by
  have away {beta : ℝ} (nonneg : 0 ≤ beta) (less : beta < 1) :
      ∀ factor ∈ {factor : ℝ | 1 ≤ |factor|}, factor - beta ≠ 0 := fun factor outside => by
    rcases le_neg_one_or_one_le outside with flips | drifts
    · exact (by linarith : factor - beta < 0).ne
    · exact (by linarith : 0 < factor - beta).ne'
  have single {beta : ℝ} (nonneg : 0 ≤ beta) (less : beta < 1) :
      ContinuousOn (filterGain beta) {factor | 1 ≤ |factor|} :=
    ContinuousOn.div (by fun_prop) (by fun_prop) (away nonneg less)
  exact ((single steady.beta1_pos.le steady.beta1_lt).div_const _).sub
    ((continuousOn_const.mul (single steady.beta2_pos.le steady.beta2_lt)).div_const _)

/-! The witnesses: the constants of the source at the decay `1`, and the factor `-1`, on which a
moving average with the memory `9/10` has the gain `1/19`. -/

lemma steadyHyper_source : SteadyHyper (Hyper.source 1) := by
  constructor <;> norm_num [Hyper.source]

example : filterGain (9 / 10) (-1) = 1 / 19 := by norm_num [filterGain]

example := filterGain_antitone (smaller := 9 / 10) (larger := 49 / 50) (factor := -1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := modeGain_pos (factor := -1) steadyHyper_source 1 (by norm_num)

example := modeGain_le (factor := -1) steadyHyper_source 1 (by norm_num)

example := le_neg_one_or_one_le (factor := -2) (by norm_num)

example := filterGain_pos (beta := 9 / 10) (factor := -1) (by norm_num) (by norm_num) (by norm_num)

example := filterGain_le_one (beta := 9 / 10) (factor := -1) (by norm_num) (by norm_num)
  (by norm_num)

example := steadyHyper_source.scale_pos 0

example := continuousOn_modeGain steadyHyper_source 1

end Transformer.Grokking.Protocol.AdamConvergence
