module

public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# A clock and a table that share one margin: the law of the two under weight decay

Source: `experiments/capri_milli_mixed/README.md`, § *The switch to the clock*. This is a model, not
the network: the clock and the table of the pairs are one number each, `x` and `y`, the factor of a
part of two equal factors, so that a seen pair's margin is `α x² + β y²`. Gradient flow on
`loss (margin) + decay / 2 · (x² + y²)` moves both by the same pull, `−loss'` at the margin. Capri's
AdamW, its other layers and what the parts of a clock do to one another are left out.

* `hasDerivAt_penalized`: the flow `IsTakeover` is the descent of that penalized loss.
* `exists_impulse`: both parts are exponentials of one impulse, the pull summed over time.
* `table_law`: so the pull cancels, whatever the loss, from
  `table t = table 0 · (clock t / clock 0) ^ (β / α) · exp (−decay (1 − β / α) t)`.
* `table_law_without_decay`, `table_monotoneOn`: without decay the table is a fixed power of the
  clock, and never falls.

`Takeover.lean` draws what follows with decay: the table dies and the clock does not.
-/

@[expose] public section

namespace Transformer.TwoBases

open Set MeasureTheory intervalIntegral Topology

/-- The flow of the clock and the table: each grows by its gain times the common pull at the margin
of a seen pair, and shrinks by the decay. -/
def IsTakeover (pull : ℝ → ℝ) (clockGain tableGain decay : ℝ) (clock table : ℝ → ℝ) : Prop :=
  (∀ t, 0 ≤ t → HasDerivAt clock ((2 * clockGain * pull (clockGain * clock t ^ 2 +
    tableGain * table t ^ 2) - decay) * clock t) t) ∧
  ∀ t, 0 ≤ t → HasDerivAt table ((2 * tableGain * pull (clockGain * clock t ^ 2 +
    tableGain * table t ^ 2) - decay) * table t) t

/-- The loss at a seen pair's margin, with the penalty whose gradient is the decay. -/
noncomputable def penalized (loss : ℝ → ℝ) (clockGain tableGain decay x y : ℝ) : ℝ :=
  loss (clockGain * x ^ 2 + tableGain * y ^ 2) + decay / 2 * (x ^ 2 + y ^ 2)

/-- **The flow is the descent of the penalized loss**, the pull being `−loss'`. -/
theorem hasDerivAt_penalized {loss pull : ℝ → ℝ} (hloss : ∀ m, HasDerivAt loss (-pull m) m)
    (clockGain tableGain decay x y : ℝ) :
    HasDerivAt (fun x => penalized loss clockGain tableGain decay x y)
      (-((2 * clockGain * pull (clockGain * x ^ 2 + tableGain * y ^ 2) - decay) * x)) x ∧
    HasDerivAt (fun y => penalized loss clockGain tableGain decay x y)
      (-((2 * tableGain * pull (clockGain * x ^ 2 + tableGain * y ^ 2) - decay) * y)) y := by
  have square : ∀ s : ℝ, HasDerivAt (fun s => s ^ 2) (2 * s) s := fun s => by
    simpa using hasDerivAt_pow 2 s
  constructor
  · have hmargin := ((square x).const_mul clockGain).add_const (tableGain * y ^ 2)
    have hpenalty := ((square x).add_const (y ^ 2)).const_mul (decay / 2)
    refine (((hloss _).comp x hmargin).add hpenalty).congr_deriv ?_
    ring
  · have hmargin := ((square y).const_mul tableGain).const_add (clockGain * x ^ 2)
    have hpenalty := ((square y).const_add (x ^ 2)).const_mul (decay / 2)
    refine (((hloss _).comp y hmargin).add hpenalty).congr_deriv ?_
    ring

/-- A solution of `f' = rate · f` from time 0 is an exponential of the rate's integral. -/
theorem eq_mul_exp_integral {f rate : ℝ → ℝ} (hrate : ContinuousOn rate (Ici 0))
    (hf : ∀ t, 0 ≤ t → HasDerivAt f (rate t * f t) t) {t : ℝ} (ht : 0 ≤ t) :
    f t = f 0 * Real.exp (∫ s in (0 : ℝ)..t, rate s) := by
  have hsub : Icc 0 t ⊆ Ici (0 : ℝ) := Icc_subset_Ici_self
  have hintegral : ContinuousOn (fun u => ∫ s in (0 : ℝ)..u, rate s) (Icc 0 t) := by
    have := continuousOn_primitive_interval (μ := volume) (f := rate) (a := 0) (b := t)
      (by rw [uIcc_of_le ht]; exact (hrate.mono hsub).integrableOn_Icc)
    rwa [uIcc_of_le ht] at this
  have hcontinuous : ContinuousOn (fun u => f u * Real.exp (-∫ s in (0 : ℝ)..u, rate s))
      (Icc 0 t) :=
    ContinuousOn.mul (fun u hu => (hf u hu.1).continuousAt.continuousWithinAt)
      (Real.continuous_exp.comp_continuousOn hintegral.neg)
  have hconstant := constant_of_has_deriv_right_zero hcontinuous (fun u hu => ?_) t
    (right_mem_Icc.mpr ht)
  · simp only [intervalIntegral.integral_same, neg_zero, Real.exp_zero, mul_one] at hconstant
    rw [← hconstant, mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
  · have hIci : Ici u ⊆ Ici (0 : ℝ) := Ici_subset_Ici.mpr hu.1
    have hprimitive : HasDerivWithinAt (fun u => ∫ s in (0 : ℝ)..u, rate s) (rate u) (Ici u) u := by
      refine integral_hasDerivWithinAt_right (t := Ioi u) ?_ ?_ ?_
      · exact ((hrate.mono (by rw [uIcc_of_le hu.1]; exact Icc_subset_Ici_self))).intervalIntegrable
      · exact (hrate.mono (Ioi_subset_Ici_self.trans hIci)).stronglyMeasurableAtFilter_nhdsWithin
          measurableSet_Ioi u
      · exact (hrate u hu.1).mono (Ioi_subset_Ici_self.trans hIci)
    refine ((hf u hu.1).hasDerivWithinAt.mul hprimitive.neg.exp).congr_deriv ?_
    ring

section Law

variable {pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- The pull along the flow is continuous. -/
lemma IsTakeover.continuousOn_pull (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) :
    ContinuousOn (fun t => pull (clockGain * clock t ^ 2 + tableGain * table t ^ 2)) (Ici 0) := by
  have hclock : ContinuousOn clock (Ici 0) := fun t ht =>
    (h.1 t ht).continuousAt.continuousWithinAt
  have htable : ContinuousOn table (Ici 0) := fun t ht =>
    (h.2 t ht).continuousAt.continuousWithinAt
  exact hpull.comp_continuousOn
    ((continuousOn_const.mul (hclock.pow 2)).add (continuousOn_const.mul (htable.pow 2)))

/-- **Both parts are exponentials of one impulse**, the pull summed over time. -/
theorem IsTakeover.exists_impulse (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) : ∃ impulse : ℝ → ℝ,
      (∀ t, impulse t = ∫ s in (0 : ℝ)..t, pull (clockGain * clock s ^ 2 + tableGain * table s ^ 2)) ∧
      ∀ t, 0 ≤ t → clock t = clock 0 * Real.exp (2 * clockGain * impulse t - decay * t) ∧
        table t = table 0 * Real.exp (2 * tableGain * impulse t - decay * t) := by
  have hcontinuous := h.continuousOn_pull hpull
  refine ⟨_, fun _ => rfl, fun t ht => ?_⟩
  have hintegrable : IntervalIntegrable
      (fun s => pull (clockGain * clock s ^ 2 + tableGain * table s ^ 2)) volume 0 t :=
    (hcontinuous.mono (by rw [uIcc_of_le ht]; exact Icc_subset_Ici_self)).intervalIntegrable
  have key : ∀ gain : ℝ, ∫ s in (0 : ℝ)..t, (2 * gain * pull (clockGain * clock s ^ 2 +
      tableGain * table s ^ 2) - decay) = 2 * gain * (∫ s in (0 : ℝ)..t,
        pull (clockGain * clock s ^ 2 + tableGain * table s ^ 2)) - decay * t := by
    intro gain
    rw [intervalIntegral.integral_sub (hintegrable.const_mul _) intervalIntegrable_const,
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const]
    simp [mul_comm]
  have hrate : ∀ gain : ℝ, ContinuousOn (fun s => 2 * gain * pull (clockGain * clock s ^ 2 +
      tableGain * table s ^ 2) - decay) (Ici 0) := fun gain =>
    (continuousOn_const.mul hcontinuous).sub continuousOn_const
  exact ⟨by rw [← key]; exact eq_mul_exp_integral (hrate _) h.1 ht,
    by rw [← key]; exact eq_mul_exp_integral (hrate _) h.2 ht⟩

/-- A clock that starts above 0 stays above 0. -/
theorem IsTakeover.clock_pos (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hclock : 0 < clock 0) {t : ℝ} (ht : 0 ≤ t) : 0 < clock t := by
  obtain ⟨impulse, -, hformula⟩ := h.exists_impulse hpull
  rw [(hformula t ht).1]
  positivity

/-- **The law of the two**: the pull, and the loss with it, cancels from the relation between the
table and the clock. -/
theorem IsTakeover.table_law (h : IsTakeover pull clockGain tableGain decay clock table)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < clock 0) {t : ℝ} (ht : 0 ≤ t) :
    table t = table 0 * (clock t / clock 0) ^ (tableGain / clockGain) *
      Real.exp (-(decay * (1 - tableGain / clockGain) * t)) := by
  obtain ⟨impulse, -, hformula⟩ := h.exists_impulse hpull
  rw [(hformula t ht).1, (hformula t ht).2, mul_div_cancel_left₀ _ hclock.ne', ← Real.exp_mul,
    mul_assoc (table 0), ← Real.exp_add]
  congr 2
  field_simp
  ring

/-- **Without decay the table is a fixed power of the clock.** -/
theorem IsTakeover.table_law_without_decay (h : IsTakeover pull clockGain tableGain 0 clock table)
    (hpull : Continuous pull) (hgain : 0 < clockGain) (hclock : 0 < clock 0) {t : ℝ} (ht : 0 ≤ t) :
    table t = table 0 * (clock t / clock 0) ^ (tableGain / clockGain) := by
  simpa using h.table_law hpull hgain hclock ht

/-- **Without decay the table never falls.** -/
theorem IsTakeover.table_monotoneOn (h : IsTakeover pull clockGain tableGain 0 clock table)
    (hpull : Continuous pull) (hnonneg : ∀ m, 0 ≤ pull m) (hgain : 0 ≤ tableGain)
    (htable : 0 ≤ table 0) : MonotoneOn table (Ici 0) := by
  obtain ⟨impulse, himpulse, hformula⟩ := h.exists_impulse hpull
  intro s hs t ht hst
  have hcontinuous := h.continuousOn_pull hpull
  have hle : impulse s ≤ impulse t := by
    rw [himpulse, himpulse]
    refine integral_mono_interval le_rfl hs hst (Filter.Eventually.of_forall fun _ => hnonneg _) ?_
    exact (hcontinuous.mono (by rw [uIcc_of_le ht]; exact Icc_subset_Ici_self)).intervalIntegrable
  rw [(hformula s hs).2, (hformula t ht).2]
  simp only [zero_mul, sub_zero]
  gcongr

end Law

/-- A constant pull of 1 without decay: the clock `e^{2t}` and the table `e^t`, its square root. -/
lemma isTakeover_exp : IsTakeover (fun _ => 1) 1 (1 / 2) 0 (fun t => Real.exp (2 * t)) Real.exp := by
  refine ⟨fun t _ => ?_, fun t _ => ?_⟩
  · refine ((hasDerivAt_const_mul (2 : ℝ)).exp).congr_deriv ?_
    ring
  · exact (Real.hasDerivAt_exp t).congr_deriv (by ring)

example : Real.exp 1 = Real.exp 0 * (Real.exp (2 * 1) / Real.exp (2 * 0)) ^ ((1 / 2 : ℝ) / 1) :=
  isTakeover_exp.table_law_without_decay continuous_const one_pos (Real.exp_pos _) zero_le_one

example : MonotoneOn Real.exp (Ici 0) :=
  isTakeover_exp.table_monotoneOn continuous_const (fun _ => zero_le_one) (by norm_num)
    (Real.exp_pos 0).le

end Transformer.TwoBases
