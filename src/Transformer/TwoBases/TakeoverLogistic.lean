module

public import Transformer.TwoBases.Takeover
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# The clock takes over under the logistic loss

Source: `experiments/capri_milli_mixed/README.md`, § *The switch to the clock*, on the model of
`TakeoverLaw.lean`. The logistic loss `log (1 + e^(−m))` of a seen pair's margin `m` pulls by
`1 / (1 + e^m)`, a half at margin 0 and less at every larger one.

* `hasDerivAt_logistic`: this pull is minus the loss's derivative.
* `takeover_logistic`: for every decay above 0 and under the clock's gain, the table dies and the
  clock does not, whatever their starts, as long as the clock's is above 0.

The cross-entropy over 97 candidates is this loss when one rival counts. Capri's is of 96 rivals.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set Filter Topology

variable {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- The pull of the logistic loss `log (1 + e^(−m))` at the margin `m`. -/
noncomputable def logisticPull (m : ℝ) : ℝ := 1 / (1 + Real.exp m)

lemma continuous_logisticPull : Continuous logisticPull :=
  continuous_const.div (continuous_const.add Real.continuous_exp) fun m => by positivity

/-- The pull is minus the logistic loss's derivative. -/
lemma hasDerivAt_logistic (m : ℝ) :
    HasDerivAt (fun m => Real.log (1 + Real.exp (-m))) (-logisticPull m) m := by
  have hinner : HasDerivAt (fun m => 1 + Real.exp (-m)) (-Real.exp (-m)) m := by
    simpa using ((hasDerivAt_neg m).exp).const_add 1
  refine (hinner.log (by positivity)).congr_deriv ?_
  rw [logisticPull, Real.exp_neg]
  field_simp
  ring

/-- **Under the logistic loss the clock takes over**: for every decay above 0 and under the clock's
gain, the larger gain wins. The table goes to 0 and the clock stays above a positive bound. -/
theorem takeover_logistic (h : IsTakeover logisticPull clockGain tableGain decay clock table)
    (hdecay : 0 < decay) (hsmallDecay : decay < clockGain) (htableGain : 0 ≤ tableGain)
    (hgain : tableGain < clockGain) (hclock : 0 < clock 0) (htable : 0 ≤ table 0) :
    Tendsto table atTop (𝓝 0) ∧
      ∃ floor > 0, ∃ start, 0 ≤ start ∧ ∀ t, start ≤ t → floor ≤ clock t := by
  have hpos : 0 < clockGain := htableGain.trans_lt hgain
  have hdies := h.table_tendsto_zero continuous_logisticPull hdecay htableGain hgain hclock htable
    (large := Real.log (2 * clockGain / decay)) (fun m hm => by
      have hexp : 2 * clockGain / decay ≤ Real.exp m := by
        rwa [← Real.log_le_iff_le_exp (by positivity)]
      rw [div_le_iff₀ hdecay] at hexp
      rw [logisticPull, mul_one_div, div_lt_iff₀ (by positivity)]
      nlinarith)
  refine ⟨hdies, h.exists_clock_ge continuous_logisticPull hpos hclock hdies
    (small := Real.log (clockGain / decay))
    (Real.log_pos ((one_lt_div hdecay).mpr hsmallDecay)) fun m hm => ?_⟩
  have hexp : Real.exp m ≤ clockGain / decay := by
    rwa [← Real.le_log_iff_exp_le (by positivity)]
  rw [le_div_iff₀ hdecay] at hexp
  rw [logisticPull, mul_one_div, lt_div_iff₀ (by positivity)]
  nlinarith

/-- The flow under the logistic pull is the descent of the logistic loss with its penalty. -/
example (decay x y : ℝ) :
    HasDerivAt (fun x => penalized (fun m => Real.log (1 + Real.exp (-m))) 1 (1 / 2) decay x y)
      (-((2 * 1 * logisticPull (1 * x ^ 2 + 1 / 2 * y ^ 2) - decay) * x)) x :=
  (hasDerivAt_penalized hasDerivAt_logistic 1 (1 / 2) decay x y).1

/-- With the decay `2 / (1 + e)` a clock at 1 stands still alone, its margin 1. -/
lemma isTakeover_logistic :
    IsTakeover logisticPull 1 (1 / 2) (2 / (1 + Real.exp 1)) (fun _ => 1) (fun _ => 0) := by
  refine ⟨fun t _ => ?_, fun t _ => ?_⟩
  · refine (hasDerivAt_const t (1 : ℝ)).congr_deriv ?_
    norm_num [logisticPull]
    ring
  · simpa using hasDerivAt_const t (0 : ℝ)

example : ∃ floor > (0 : ℝ), ∃ start : ℝ, 0 ≤ start ∧ ∀ t, start ≤ t → floor ≤ (1 : ℝ) :=
  (takeover_logistic isTakeover_logistic (by positivity)
    (by rw [div_lt_one (by positivity)]; linarith [Real.add_one_lt_exp (one_ne_zero (α := ℝ))])
    (by norm_num) (by norm_num) one_pos le_rfl).2

end Transformer.TwoBases
