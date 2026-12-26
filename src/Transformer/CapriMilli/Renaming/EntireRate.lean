module

public import Mathlib.Analysis.Analytic.Order
public import Mathlib.Analysis.Complex.CauchyIntegral
public import Mathlib.MeasureTheory.Measure.CharacteristicFunction.Basic
public import Transformer.CapriMilli.Renaming.ExponentialMoments
public import Transformer.CapriMilli.Renaming.FirstStep

/-!
# The law after the first update of AdamW as a function of the rate

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial` and `adamw`. The theorems are not
in the source.

For a fixed start the weights after the first update are an affine function of the rate. So the
characteristic function of their law, at a fixed direction, is the mean of `exp (i (A - rate · B))`.
If the start has all exponential moments, as the program's has (`ExponentialMoments`), then this
mean is an entire function of the rate (`differentiable_rateCharacter`), for the steps are at most
`1`. The zeros of an entire function that is not zero everywhere are isolated. So if two programs
have different laws after the first update at one rate, then around every rate there is an interval
in which they have different laws, but perhaps at that rate itself (`eventually_firstUpdateLaw_ne`).
-/

@[expose] public section

open Complex Filter MeasureTheory ProbabilityTheory Topology

namespace Transformer.CapriMilli.Renaming

variable {index draws : Type*} [Fintype index] [Fintype draws] {law : Measure (index → ℝ)}
  [IsProbabilityMeasure law] {eps : ℝ} {decay : index → ℝ}
  {first second : draws → (index → ℝ) → index → ℝ}

/-- The sum over the draws of the characteristic functions of the weights after the first update, as
a function of the rate. -/
noncomputable def rateCharacter (law : Measure (index → ℝ)) (eps : ℝ) (decay : index → ℝ)
    (fields : draws → (index → ℝ) → index → ℝ) (functional : StrongDual ℝ (index → ℝ))
    (rate : ℂ) : ℂ :=
  ∑ draw, ∫ start, cexp ((functional start - rate * functional fun place =>
    decay place * start place + firstStep eps (fields draw start place)) * I) ∂law

omit [IsProbabilityMeasure law] in
/-- **The characteristic function is entire in the rate**, when the start has all exponential
moments. -/
theorem differentiable_rateCharacter (eps_pos : 0 < eps) (tails : ∀ functional :
      StrongDual ℝ (index → ℝ), Integrable (fun start => Real.exp (functional start)) law)
    (continuous : ∀ draw, Continuous (first draw)) (functional : StrongDual ℝ (index → ℝ)) :
    Differentiable ℂ (rateCharacter law eps decay first functional) := by
  have steps (draw : draws) : Continuous fun start : index → ℝ => fun place =>
      firstStep eps (first draw start place) :=
    continuous_pi fun place => (continuous_firstStep eps_pos).comp
      ((continuous_apply place).comp (continuous draw))
  let shrink : (index → ℝ) →L[ℝ] index → ℝ :=
    ContinuousLinearMap.pi fun place => decay place • ContinuousLinearMap.proj place
  have split (draw : draws) (start : index → ℝ) : functional (fun place =>
      decay place * start place + firstStep eps (first draw start place)) =
        functional (shrink start) +
          functional fun place => firstStep eps (first draw start place) :=
    (congrArg functional rfl).trans (map_add functional (shrink start) _)
  have measurable (draw : draws) : Measurable fun start => functional fun place =>
      decay place * start place + firstStep eps (first draw start place) := by
    rw [funext (split draw)]
    exact ((functional.continuous.comp shrink.continuous).add
      (functional.continuous.comp (steps draw))).measurable
  refine Differentiable.fun_sum fun draw _ => differentiable_integral_exp
    functional.continuous.measurable (measurable draw) fun size => ?_
  refine ((tails (size • functional.comp shrink)).mul_const
    (Real.exp (|size| * ‖functional‖))).mono'
      (((measurable draw).const_mul size).exp).aestronglyMeasurable (.of_forall fun start => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), split, mul_add, Real.exp_add]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le
  refine (le_abs_self _).trans ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_left ?_
    (abs_nonneg _)))
  refine (functional.le_opNorm _).trans (mul_le_of_le_one_right (norm_nonneg _)
    ((pi_norm_le_iff_of_nonneg zero_le_one).2 fun place => ?_))
  have rest := one_sub_abs_firstStep eps_pos (first draw start place)
  have : 0 < eps / (|first draw start place| + eps) := by positivity
  rw [Real.norm_eq_abs]
  linarith

/-- At a real rate this is the characteristic function of the weights. -/
theorem rateCharacter_ofReal (eps_pos : 0 < eps) (continuous : ∀ draw, Continuous (first draw))
    (functional : StrongDual ℝ (index → ℝ)) (rate : ℝ) :
    rateCharacter law eps decay first functional rate =
      charFunDual (firstUpdateLaw law eps decay first rate) functional := by
  have measurable : Measurable fun weights : index → ℝ => cexp (functional weights * I) := by
    fun_prop
  rw [charFunDual_apply, integral_firstUpdateLaw eps_pos continuous measurable.stronglyMeasurable
    fun draw => .of_forall fun start => (norm_exp_ofReal_mul_I _).le]
  refine Finset.sum_congr rfl fun draw _ => integral_congr_ae (.of_forall fun start => ?_)
  have update : firstUpdate rate eps decay (first draw start) start = start -
      rate • fun place => decay place * start place + firstStep eps (first draw start place) := rfl
  simp only [update, map_sub, map_smul, smul_eq_mul, ofReal_sub, ofReal_mul]

/-- **If the laws of the first updates differ at one rate, they differ near every rate**, but
perhaps at that rate itself. -/
theorem eventually_firstUpdateLaw_ne (eps_pos : 0 < eps) (tails : ∀ functional :
      StrongDual ℝ (index → ℝ), Integrable (fun start => Real.exp (functional start)) law)
    (first_continuous : ∀ draw, Continuous (first draw))
    (second_continuous : ∀ draw, Continuous (second draw)) {other : ℝ}
    (different : firstUpdateLaw law eps decay first other ≠
      firstUpdateLaw law eps decay second other) (rate : ℝ) :
    ∀ᶠ near in 𝓝[≠] rate, firstUpdateLaw law eps decay first near ≠
      firstUpdateLaw law eps decay second near := by
  obtain ⟨functional, unequal⟩ : ∃ functional : StrongDual ℝ (index → ℝ),
      rateCharacter law eps decay first functional other ≠
        rateCharacter law eps decay second functional other := by
    by_contra equal
    push Not at equal
    have finite (fields : draws → (index → ℝ) → index → ℝ) :
        IsFiniteMeasure (firstUpdateLaw law eps decay fields other) := by
      unfold firstUpdateLaw
      infer_instance
    refine different (Measure.ext_of_charFunDual (funext fun functional => ?_))
    rw [← rateCharacter_ofReal eps_pos first_continuous, equal,
      rateCharacter_ofReal eps_pos second_continuous]
  have entire := (differentiable_rateCharacter (decay := decay) eps_pos tails first_continuous
    functional).sub (differentiable_rateCharacter (decay := decay) eps_pos tails second_continuous
      functional)
  have isolated := AnalyticOnNhd.preimage_zero_mem_codiscrete
    (fun point _ => entire.analyticAt point) (sub_ne_zero.2 unequal)
  have close := mem_codiscreteWithin_iff_forall_mem_nhdsNE.1 isolated rate (Set.mem_univ _)
  have line : Tendsto (fun near : ℝ => (near : ℂ)) (𝓝[≠] rate) (𝓝[≠] (rate : ℂ)) :=
    tendsto_nhdsWithin_iff.2 ⟨(continuous_ofReal.tendsto rate).mono_left nhdsWithin_le_nhds,
      eventually_mem_nhdsWithin.mono fun near apart => ofReal_injective.ne apart⟩
  filter_upwards [line close] with near nonzero same
  refine nonzero.elim (fun apart => apart ?_) fun out => out (Set.mem_univ _)
  rw [Set.mem_singleton_iff, Pi.sub_apply, rateCharacter_ofReal eps_pos first_continuous,
    rateCharacter_ofReal eps_pos second_continuous, same, sub_self]

/-! The witness: a number that starts at `0`, without a slope and with the slope `1`. At the rate
`2` it is `0` after the update in the first case and `-1` in the second. -/

example (rate : ℝ) := eventually_firstUpdateLaw_ne (law := Measure.dirac (0 : Fin 1 → ℝ))
  (eps := 1) one_pos (fun _ => integrable_dirac (by simp)) (decay := 0)
  (first := fun (_ : Unit) _ _ => 0) (second := fun _ _ _ => 1) (fun _ => continuous_const)
  (fun _ => continuous_const) (other := 2) (fun same => by
    have origin := congrArg (fun law : Measure (Fin 1 → ℝ) => law {0}) same
    rw [firstUpdateLaw_apply _ one_pos _ (fun _ => continuous_const) _ (measurableSet_singleton _),
      firstUpdateLaw_apply _ one_pos _ (fun _ => continuous_const) _
        (measurableSet_singleton _)] at origin
    simp [firstUpdate, firstStep, funext_iff] at origin) rate

example := differentiable_rateCharacter (law := Measure.dirac (0 : Fin 1 → ℝ)) (eps := 1) one_pos
  (fun _ => integrable_dirac (by simp)) (decay := 0) (first := fun (_ : Unit) start => start)
  (fun _ => continuous_id) (ContinuousLinearMap.proj 0)

example (rate : ℝ) := rateCharacter_ofReal (law := Measure.dirac (0 : Fin 1 → ℝ)) (eps := 1) one_pos
  (decay := 0) (first := fun (_ : Unit) _ _ => 1) (fun _ => continuous_const)
  (ContinuousLinearMap.proj 0) rate

end Transformer.CapriMilli.Renaming
