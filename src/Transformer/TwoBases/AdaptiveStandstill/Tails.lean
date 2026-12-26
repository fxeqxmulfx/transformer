module

public import Transformer.TwoBases.AdaptiveStandstill.Noise
public import Mathlib.Analysis.Complex.Exponential
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# How seldom the noise is large

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. `HasTail`:
for slopes of at most `limit`, which the past may choose, the mean of `exp (slope * draw)` is at most
`exp ((slope * tail) ^ 2 / 2)`. For a normal draw `tail` is `1` and no limit is needed.

* `IsFreshNoise.hasTail`: a noise of at most `bound` has the tail `bound` for every slope
  (Hoeffding's lemma).
* `IsFreshNoise.hasTail_of_small`: for slopes with `limit * bound ≤ 1` it is nearly a normal one, with
  the tail `√(1 + limit * bound / 2)`. `Batch` makes the bound for the mean of many windows from it.

Both come from a parabola in the draw that lies above the exponential, `hasTail_of_parabola`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- Given the past, the mean of an exponential of the noise is at most that of a normal draw of the
standard deviation `tail`, for every slope of at most `limit`. The slope may be chosen by the past. -/
def HasTail (μ : Measure Ω) (past : Filtration ℕ space) (limit tail : ℝ) (noise : ℕ → Ω → ℝ) : Prop :=
  ∀ (time : ℕ) (event : Set Ω) (factor slope : Ω → ℝ) (most : ℝ),
    MeasurableSet[past time] event → StronglyMeasurable[past time] factor → (∀ ω, 0 ≤ factor ω) →
      (∀ ω ∈ event, |factor ω| ≤ most) → StronglyMeasurable[past time] slope →
        (∀ ω ∈ event, |slope ω| ≤ limit) →
          ∫ ω in event, factor ω * Real.exp (slope ω * noise time ω) ∂μ ≤
            ∫ ω in event, factor ω * Real.exp ((slope ω * tail) ^ 2 / 2) ∂μ

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound limit tail : ℝ} {noise : ℕ → Ω → ℝ}

/-- The chord of the exponential over an interval around `0` lies above it. -/
lemma exp_mul_le_chord {slope draw : ℝ} (wide : 0 < bound) (small : |draw| ≤ bound) :
    Real.exp (slope * draw) ≤
      Real.cosh (slope * bound) + draw * (Real.sinh (slope * bound) / bound) := by
  obtain ⟨low, high⟩ := abs_le.1 small
  have above : 0 ≤ (bound + draw) / (2 * bound) := div_nonneg (by linarith) (by linarith)
  have below : 0 ≤ (bound - draw) / (2 * bound) := div_nonneg (by linarith) (by linarith)
  have convex := convexOn_exp.2 (Set.mem_univ (slope * bound)) (Set.mem_univ (-(slope * bound)))
    above below (by field_simp; ring)
  simp only [smul_eq_mul] at convex
  have place : (bound + draw) / (2 * bound) * (slope * bound) +
      (bound - draw) / (2 * bound) * -(slope * bound) = slope * draw := by field_simp; ring
  rw [place] at convex
  refine convex.trans_eq ?_
  rw [Real.cosh_eq, Real.sinh_eq]
  field_simp
  ring

/-- For a small product of slope and draw the exponential is hardly more than its first terms. -/
lemma exp_mul_le_parabola {slope draw : ℝ} (slope_le : |slope| ≤ limit) (draw_le : |draw| ≤ bound)
    (small : limit * bound ≤ 1) :
    Real.exp (slope * draw) ≤
      1 + slope * draw + slope ^ 2 * (1 + limit * bound / 2) / 2 * draw ^ 2 := by
  have size : |slope * draw| ≤ limit * bound := by
    rw [abs_mul]
    exact mul_le_mul slope_le draw_le (abs_nonneg _) ((abs_nonneg _).trans slope_le)
  have close := (abs_le.1 (Real.exp_bound (size.trans small) (n := 3) (by norm_num))).2
  norm_num [Finset.sum_range_succ, Nat.factorial] at close
  rw [← abs_mul] at close
  have cube : |slope * draw| ^ 3 ≤ limit * bound * (slope * draw) ^ 2 := by
    rw [pow_succ', sq_abs]
    exact mul_le_mul_of_nonneg_right size (sq_nonneg _)
  have nonneg : 0 ≤ limit * bound * (slope * draw) ^ 2 := (by positivity : (0 : ℝ) ≤ _).trans cube
  nlinarith

namespace IsFreshNoise

variable [IsProbabilityMeasure μ] (fresh : IsFreshNoise μ past bound noise)

include fresh

/-- **A tail from a parabola above the exponential.** The draw has the mean `0` and the mean square
`1`, so the mean of the parabola is `base + bend`. -/
theorem hasTail_of_parabola {base lean bend : ℝ → ℝ} (base_continuous : Continuous base)
    (lean_continuous : Continuous lean) (bend_continuous : Continuous bend)
    (above : ∀ slope draw, |slope| ≤ limit → |draw| ≤ bound →
      Real.exp (slope * draw) ≤ base slope + lean slope * draw + bend slope * draw ^ 2)
    (mean_le : ∀ slope, |slope| ≤ limit → base slope + bend slope ≤
      Real.exp ((slope * tail) ^ 2 / 2)) :
    HasTail μ past limit tail noise := by
  intro time event factor slope most decided fixed nonneg small slope_fixed slope_small
  have within := past.le time
  have wide := within _ decided
  -- A continuous function of the slope is bounded, as the slope is.
  have part : ∀ function : ℝ → ℝ, Continuous function → ∃ height,
      StronglyMeasurable[past time] (fun ω => factor ω * function (slope ω)) ∧
        ∀ ω ∈ event, |factor ω * function (slope ω)| ≤ height := fun function continuous => by
    obtain ⟨height, high⟩ := (isCompact_Icc (a := -limit) (b := limit)).exists_bound_of_continuousOn
      continuous.continuousOn
    refine ⟨most * height, fixed.mul (continuous.comp_stronglyMeasurable slope_fixed),
      fun ω member => ?_⟩
    rw [abs_mul]
    exact mul_le_mul (small ω member) (high _ (_root_.abs_le.1 (slope_small ω member))) (abs_nonneg _)
      ((abs_nonneg _).trans (small ω member))
  obtain ⟨base_most, base_known, base_le⟩ := part base base_continuous
  obtain ⟨lean_most, lean_known, lean_le⟩ := part lean lean_continuous
  obtain ⟨bend_most, bend_known, bend_le⟩ := part bend bend_continuous
  obtain ⟨most_after, after_known, after_le⟩ := part (fun slope => Real.exp ((slope * tail) ^ 2 / 2))
    (by fun_prop)
  have first := integrableOn_of_abs_le (μ := μ) (base_known.mono within) wide base_le
  have still := integrableOn_of_abs_le (μ := μ) (bend_known.mono within) wide bend_le
  have second : IntegrableOn (fun ω => factor ω * lean (slope ω) * noise time ω) event μ :=
    integrableOn_of_abs_le ((lean_known.mono within).mul (fresh.measurable time)) wide
      (most := lean_most * bound) fun ω member => by
        rw [abs_mul]
        exact mul_le_mul (lean_le ω member) (fresh.abs_le time ω) (abs_nonneg _)
          ((abs_nonneg _).trans (lean_le ω member))
  have third : IntegrableOn (fun ω => factor ω * bend (slope ω) * noise time ω ^ 2) event μ :=
    integrableOn_of_abs_le ((bend_known.mono within).mul ((fresh.measurable time).pow 2)) wide
      (most := bend_most * bound ^ 2) fun ω member => by
        rw [abs_mul, abs_of_nonneg (sq_nonneg (noise time ω))]
        exact mul_le_mul (bend_le ω member) (fresh.sq_le time ω) (sq_nonneg _)
          ((abs_nonneg _).trans (bend_le ω member))
  have both : IntegrableOn (fun ω => factor ω * base (slope ω) +
      factor ω * lean (slope ω) * noise time ω) event μ := first.add second
  calc ∫ ω in event, factor ω * Real.exp (slope ω * noise time ω) ∂μ
      ≤ ∫ ω in event, (factor ω * base (slope ω) + factor ω * lean (slope ω) * noise time ω +
          factor ω * bend (slope ω) * noise time ω ^ 2) ∂μ := by
        refine integral_mono_of_nonneg (.of_forall fun ω => mul_nonneg (nonneg ω)
          (Real.exp_pos _).le) (both.add third) ((ae_restrict_iff' wide).2
            (.of_forall fun ω member => ?_))
        refine (mul_le_mul_of_nonneg_left (above _ _ (slope_small ω member)
          (fresh.abs_le time ω)) (nonneg ω)).trans_eq ?_
        ring
    _ = ∫ ω in event, (factor ω * base (slope ω) + factor ω * bend (slope ω)) ∂μ := by
        rw [integral_add both third, integral_add first second,
          fresh.setIntegral_mul decided lean_known lean_le,
          fresh.setIntegral_mul_sq decided bend_known bend_le, integral_add first still, add_zero]
    _ ≤ ∫ ω in event, factor ω * Real.exp ((slope ω * tail) ^ 2 / 2) ∂μ := by
        refine setIntegral_mono_on (first.add still) (integrableOn_of_abs_le
          (after_known.mono within) wide after_le) wide fun ω member => ?_
        rw [← mul_add]
        exact mul_le_mul_of_nonneg_left (mean_le _ (slope_small ω member)) (nonneg ω)

/-- **A bounded noise has a tail**, for every slope: Hoeffding's lemma. -/
theorem hasTail (limit : ℝ) : HasTail μ past limit bound noise :=
  fresh.hasTail_of_parabola (base := fun slope => Real.cosh (slope * bound))
    (lean := fun slope => Real.sinh (slope * bound) / bound) (bend := fun _ => 0) (by fun_prop)
    (by fun_prop) continuous_const
    (fun slope draw _ small => (exp_mul_le_chord (one_pos.trans_le fresh.one_le_bound)
      small).trans_eq (by ring))
    fun slope _ => by simpa using Real.cosh_le_exp_half_sq (slope * bound)

/-- **For small slopes it is nearly a normal one**, however far the draws reach. -/
theorem hasTail_of_small (small : limit * bound ≤ 1) (limit_nonneg : 0 ≤ limit) :
    HasTail μ past limit √(1 + limit * bound / 2) noise := by
  have product : 0 ≤ limit * bound :=
    mul_nonneg limit_nonneg (zero_le_one.trans fresh.one_le_bound)
  refine fresh.hasTail_of_parabola (base := fun _ => 1) (lean := fun slope => slope)
    (bend := fun slope => slope ^ 2 * (1 + limit * bound / 2) / 2) continuous_const continuous_id
    (by fun_prop) (fun slope draw slope_le draw_le => exp_mul_le_parabola slope_le draw_le small)
    fun slope _ => ?_
  rw [mul_pow, Real.sq_sqrt (by linarith)]
  linarith [Real.add_one_le_exp (slope ^ 2 * (1 + limit * bound / 2) / 2)]

end IsFreshNoise

end Transformer.TwoBases.AdaptiveStandstill
