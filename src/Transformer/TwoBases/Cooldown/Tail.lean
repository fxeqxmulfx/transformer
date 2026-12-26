module

public import Mathlib.Analysis.Real.Pi.Bounds
public import Transformer.Modes.Section4_Tail

/-!
# How often a normal draw passes a height

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The chance of a wrong answer*.
`tail height` is the probability that a standard normal draw is at least `height`.

* `mul_density_le_tail`, `tail_le_density_div`: Mills' bounds, from below and from above. `tail_le_exp` is a
  weaker one from above that holds at `0` too.

`TailPower` compares two heights.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory ProbabilityTheory Filter Topology Real

/-- The probability that a standard normal draw is at least `height`. -/
noncomputable def tail (height : ℝ) : ℝ := (gaussianReal 0 1).real (Set.Ici height)

/-- The density of a standard normal draw. -/
noncomputable def density (height : ℝ) : ℝ := gaussianPDFReal 0 1 height

lemma density_eq (height : ℝ) : density height = (√(2 * π))⁻¹ * exp (-height ^ 2 / 2) := by
  simp [density, gaussianPDFReal]

lemma density_pos (height : ℝ) : 0 < density height := gaussianPDFReal_pos _ _ _ one_ne_zero

lemma hasDerivAt_density (height : ℝ) : HasDerivAt density (-height * density height) height := by
  have form : density = fun place => (√(2 * π))⁻¹ * exp (-place ^ 2 / 2) := funext density_eq
  rw [form]
  have inner : HasDerivAt (fun place : ℝ => -place ^ 2 / 2) (-height) height := by
    have := ((hasDerivAt_pow 2 height).neg).div_const 2
    convert this using 1
    simp
    ring
  convert (inner.exp.const_mul (√(2 * π))⁻¹) using 1
  ring

lemma density_le_exp (height : ℝ) : density height ≤ exp (-height ^ 2 / 2) := by
  have constant : (√(2 * π))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by
    rw [one_le_sqrt]
    linarith [pi_gt_three])
  rw [density_eq]
  exact mul_le_of_le_one_left (exp_pos _).le constant

lemma continuous_density : Continuous density :=
  continuous_iff_continuousAt.2 fun height => (hasDerivAt_density height).continuousAt

lemma tail_eq_integral (height : ℝ) : tail height = ∫ place in Set.Ioi height, density place := by
  rw [tail, Measure.real, gaussianReal_apply_eq_integral _ one_ne_zero,
    ENNReal.toReal_ofReal (integral_nonneg fun _ => gaussianPDFReal_nonneg _ _ _),
    integral_Ici_eq_integral_Ioi]
  rfl

lemma tail_nonneg (height : ℝ) : 0 ≤ tail height := measureReal_nonneg

lemma tail_antitone : Antitone tail := fun _ _ order =>
  measureReal_mono (Set.Ici_subset_Ici.2 order) (measure_ne_top _ _)

lemma hasDerivAt_tail (height : ℝ) : HasDerivAt tail (-density height) height := by
  have integrable : Integrable density := integrable_gaussianPDFReal 0 1
  have form : tail = fun place => tail 0 - ∫ inner in (0 : ℝ)..place, density inner :=
    funext fun place => by
      have split := intervalIntegral.integral_interval_add_Ioi (a := 0) (b := place)
        integrable.integrableOn integrable.integrableOn
      rw [tail_eq_integral, tail_eq_integral]
      linarith
  rw [form]
  exact (intervalIntegral.integral_hasDerivAt_right (integrable.intervalIntegrable)
    (continuous_density.stronglyMeasurableAtFilter _ _)
    continuous_density.continuousAt).const_sub (tail 0)

lemma tail_le_exp {height : ℝ} (nonneg : 0 ≤ height) : tail height ≤ exp (-height ^ 2 / 2) :=
  ENNReal.toReal_le_of_le_ofReal (exp_pos _).le (Modes.gaussianReal_Ici_le nonneg)

lemma tendsto_exp_quadratic : Tendsto (fun height : ℝ => exp (-height ^ 2 / 2)) atTop (𝓝 0) := by
  have quadratic := (tendsto_pow_atTop (α := ℝ) two_ne_zero).atTop_div_const two_pos
  refine tendsto_exp_atBot.comp ((tendsto_neg_atTop_atBot.comp quadratic).congr fun height => ?_)
  simp only [Function.comp_apply, neg_div]

lemma tendsto_tail : Tendsto tail atTop (𝓝 0) := by
  refine squeeze_zero' (.of_forall tail_nonneg)
    ((eventually_ge_atTop 0).mono fun height nonneg => tail_le_exp nonneg) ?_
  exact tendsto_exp_quadratic

/-- **A normal draw is symmetric**: half of the draws are at least `0`. -/
lemma tail_zero : tail 0 = 1 / 2 := by
  have mirrored : (gaussianReal 0 1).real (Set.Iic (0 : ℝ)) = tail 0 := by
    have law := gaussianReal_map_neg (μ := 0) (v := 1)
    rw [neg_zero] at law
    have moved := map_measureReal_apply (μ := gaussianReal 0 1) (measurable_neg (G := ℝ))
      (measurableSet_Ici (a := (0 : ℝ)))
    rw [law] at moved
    rw [tail, moved]
    congr 1
    ext place
    simp
  have whole := probReal_compl_eq_one_sub (μ := gaussianReal 0 1) (measurableSet_Iio (a := (0 : ℝ)))
  rw [Set.compl_Iio] at whole
  have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
  rw [measureReal_congr Iio_ae_eq_Iic, mirrored] at whole
  change tail 0 = _ at whole
  linarith

/-- **Mills' bound from below.** -/
theorem mul_density_le_tail (height : ℝ) :
    height / (1 + height ^ 2) * density height ≤ tail height := by
  set gap : ℝ → ℝ := fun place => tail place - place / (1 + place ^ 2) * density place with gap_def
  have slope : ∀ place, HasDerivAt gap (-(2 / (1 + place ^ 2) ^ 2 * density place)) place :=
    fun place => by
      have below : HasDerivAt (fun inner : ℝ => 1 + inner ^ 2) (2 * place) place := by
        simpa using (hasDerivAt_pow 2 place).const_add 1
      have positive : (1 : ℝ) + place ^ 2 ≠ 0 := by positivity
      refine HasDerivAt.congr_deriv (f := gap) ((hasDerivAt_tail place).sub
        (((hasDerivAt_id place).div below positive).mul (hasDerivAt_density place))) ?_
      simp only [Pi.div_apply, id]
      field_simp
      ring
  have falls : Antitone gap := antitone_of_deriv_nonpos (fun place => (slope place).differentiableAt)
    fun place => by
      rw [(slope place).deriv, neg_nonpos]
      have := (density_pos place).le
      positivity
  have vanishes : Tendsto gap atTop (𝓝 0) := by
    have small : Tendsto (fun place => place / (1 + place ^ 2) * density place) atTop (𝓝 0) := by
      refine squeeze_zero' ((eventually_ge_atTop 0).mono fun place nonneg => ?_)
        ((eventually_ge_atTop 0).mono fun place nonneg => ?_)
        (g := fun place => exp (-place ^ 2 / 2)) ?_
      · have := (density_pos place).le
        positivity
      · have part : place / (1 + place ^ 2) ≤ 1 := by
          rw [div_le_one (by positivity)]
          nlinarith [sq_nonneg (place - 1)]
        exact (mul_le_of_le_one_left (density_pos place).le part).trans (density_le_exp place)
      · exact tendsto_exp_quadratic
    simpa using tendsto_tail.sub small
  have := falls.le_of_tendsto vanishes height
  exact sub_nonneg.1 this

/-- **Mills' bound from above.** -/
theorem tail_le_density_div {height : ℝ} (positive : 0 < height) :
    tail height ≤ density height / height := by
  set gap : ℝ → ℝ := fun place => density place / place - tail place with gap_def
  have slope : ∀ place, 0 < place → HasDerivAt gap (-(density place / place ^ 2)) place :=
    fun place place_pos => by
      refine HasDerivAt.congr_deriv (f := gap) (((hasDerivAt_density place).div (hasDerivAt_id place)
        place_pos.ne').sub (hasDerivAt_tail place)) ?_
      simp only [id]
      field_simp
      ring
  have falls : AntitoneOn gap (Set.Ioi 0) := antitoneOn_of_deriv_nonpos (convex_Ioi 0)
    (fun place member => (slope place member).continuousAt.continuousWithinAt)
    (fun place member => (slope place (by simpa using member)).differentiableAt.differentiableWithinAt)
    fun place member => by
      rw [(slope place (by simpa using member)).deriv, neg_nonpos]
      have := (density_pos place).le
      positivity
  have vanishes : Tendsto gap atTop (𝓝 0) := by
    have small : Tendsto (fun place => density place / place) atTop (𝓝 0) := by
      refine squeeze_zero' ((eventually_gt_atTop 0).mono fun place place_pos => ?_)
        ((eventually_ge_atTop 1).mono fun place place_ge => ?_)
        (g := fun place => exp (-place ^ 2 / 2)) tendsto_exp_quadratic
      · have := (density_pos place).le
        positivity
      · exact (div_le_self (density_pos place).le place_ge).trans (density_le_exp place)
    simpa using small.sub tendsto_tail
  exact sub_nonneg.1 (le_of_tendsto vanishes ((eventually_ge_atTop height).mono fun later after =>
    falls (Set.mem_Ioi.2 positive) (Set.mem_Ioi.2 (positive.trans_le after)) after))

lemma tail_pos (height : ℝ) : 0 < tail height := by
  have further := mul_density_le_tail (max height 1)
  have positive : 0 < max height 1 := lt_max_of_lt_right one_pos
  refine lt_of_lt_of_le ?_ (further.trans (tail_antitone (le_max_left height 1)))
  have := density_pos (max height 1)
  positivity

end Transformer.TwoBases.Cooldown
