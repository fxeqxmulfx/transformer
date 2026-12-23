module

public import Transformer.CapriMilli.Wide.GrowthTilt
public import Transformer.CapriMilli.Wide.GrowthTable

/-!
# A much wider Capri-Milli: Gaussian rows are nearly orthogonal and not short

A row of independent centered Gaussians of one variance has a random direction. The probabilities
are bounded through `GrowthTilt.lean` and Markov's inequality, for every number of channels:

* the squared cosine with a fixed unit vector exceeds `share` with probability at most
  `coneBound strength share channels` (`measure_cone_le`), and the same holds for the cosine with
  another independent row (`measure_prod_cone_le`);
* the squared length is at most the part `part` of its mean with probability at most
  `shortBound strength part channels` (`measure_short_le`).

The bounds hold for every `strength` that the theorems admit, but they are useful only for some.
`coneBound` falls exponentially with the number of channels if `0 < strength * share`. `shortBound`
does if `2 * strength * part < log (1 + 2 * strength)`: small `strength > 0` satisfy this for every
`part < 1`, and none does for `part ≥ 1`. The numbers for `128` channels are in `GrowthBlocks.lean`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory

namespace Transformer.CapriMilli.Wide

variable {channel : Type*} [Fintype channel]

/-- The bound of `measure_cone_le`, for a row of `channels` numbers. -/
noncomputable def coneBound (strength share : ℝ) (channels : ℕ) : ℝ :=
  (√(1 + 2 * (strength * share)))⁻¹ ^ channels *
    (√(1 - 2 * strength / (1 + 2 * (strength * share))))⁻¹

/-- The bound of `measure_short_le`, for a row of `channels` numbers. -/
noncomputable def shortBound (strength part : ℝ) (channels : ℕ) : ℝ :=
  Real.exp (strength * part * channels) * (√(1 + 2 * strength))⁻¹ ^ channels

/-- **A Gaussian row seldom points along a given unit vector**: the squared product exceeds the part
`share` of the squared length with at most the probability `coneBound`. -/
theorem measure_cone_le {variance : NNReal} (variance_pos : 0 < variance) {strength share : ℝ}
    (strength_nonneg : 0 ≤ strength) (share_nonneg : 0 ≤ share)
    (finite : 2 * strength < 1 + 2 * (strength * share)) {aim : channel → ℝ}
    (unit : ∑ index, aim index ^ 2 = 1) :
    Measure.pi (fun _ : channel => gaussianReal 0 variance)
        {row | share * ∑ index, row index ^ 2 < (∑ index, aim index * row index) ^ 2} ≤
      ENNReal.ofReal (coneBound strength share (Fintype.card channel)) := by
  have markov := mul_meas_ge_le_lintegral
    (μ := Measure.pi (fun _ : channel => gaussianReal 0 variance))
    (f := fun row => ENNReal.ofReal (Real.exp (strength / variance *
      ((∑ index, aim index * row index) ^ 2 - share * ∑ index, row index ^ 2)))) (by fun_prop) 1
  rw [one_mul, lintegral_cone variance_pos strength_nonneg share_nonneg finite unit] at markov
  refine (measure_mono fun row long => ?_).trans markov
  refine ENNReal.one_le_ofReal.2 (Real.one_le_exp (mul_nonneg (by positivity) ?_))
  exact sub_nonneg.2 (le_of_lt long)

/-- **A Gaussian row is seldom short**: its squared length is at most the part `part` of its mean
with at most the probability `shortBound`. -/
theorem measure_short_le {variance : NNReal} (variance_pos : 0 < variance) {strength : ℝ}
    (strength_nonneg : 0 ≤ strength) (part : ℝ) :
    Measure.pi (fun _ : channel => gaussianReal 0 variance)
        {row | ∑ index, row index ^ 2 ≤ part * Fintype.card channel * variance} ≤
      ENNReal.ofReal (shortBound strength part (Fintype.card channel)) := by
  have cast_pos : (0 : ℝ) < variance := by exact_mod_cast variance_pos
  have scaled : 1 + 2 * (strength / variance) * variance = 1 + 2 * strength := by field_simp
  have total := lintegral_tilt_row (channel := channel) variance_pos
    (quadratic := strength / variance) (by rw [scaled]; positivity) 0
  simp only [scaled, Pi.zero_apply, zero_mul, zero_sub, zero_pow two_ne_zero, Finset.sum_const_zero,
    zero_div, Real.exp_zero, mul_one, Finset.sum_neg_distrib, ← Finset.mul_sum] at total
  have markov := mul_meas_ge_le_lintegral
    (μ := Measure.pi (fun _ : channel => gaussianReal 0 variance))
    (f := fun row => ENNReal.ofReal (Real.exp (strength * part * Fintype.card channel)) *
      ENNReal.ofReal (Real.exp (-(strength / variance * ∑ index, row index ^ 2))))
      (by fun_prop) 1
  rw [one_mul, lintegral_const_mul _ (by fun_prop), total,
    ← ENNReal.ofReal_mul (Real.exp_pos _).le] at markov
  refine (measure_mono fun row short => ?_).trans markov
  change 1 ≤ ENNReal.ofReal _ * ENNReal.ofReal _
  rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  refine ENNReal.one_le_ofReal.2 (Real.one_le_exp ?_)
  have := mul_le_mul_of_nonneg_left (Set.mem_ofPred.1 short)
    (show 0 ≤ strength / variance by positivity)
  have cancel : strength / variance * (part * Fintype.card channel * variance) =
      strength * part * Fintype.card channel := by field_simp
  linarith

/-- The same for the product with a row that is drawn independently from any law. -/
theorem measure_prod_cone_le {variance : NNReal} (variance_pos : 0 < variance)
    {strength share : ℝ} (strength_nonneg : 0 ≤ strength) (share_nonneg : 0 ≤ share)
    (finite : 2 * strength < 1 + 2 * (strength * share)) (law : Measure (channel → ℝ))
    [IsProbabilityMeasure law] :
    (law.prod (Measure.pi (fun _ : channel => gaussianReal 0 variance)))
        {pair | share * ((∑ index, pair.1 index ^ 2) * ∑ index, pair.2 index ^ 2) <
          (∑ index, pair.1 index * pair.2 index) ^ 2} ≤
      ENNReal.ofReal (coneBound strength share (Fintype.card channel)) := by
  have measurable : MeasurableSet {pair : (channel → ℝ) × (channel → ℝ) |
      share * ((∑ index, pair.1 index ^ 2) * ∑ index, pair.2 index ^ 2) <
        (∑ index, pair.1 index * pair.2 index) ^ 2} :=
    (isOpen_lt (by fun_prop) (by fun_prop)).measurableSet
  rw [Measure.prod_apply measurable]
  refine (lintegral_mono (g := fun _ => ENNReal.ofReal (coneBound strength share
    (Fintype.card channel))) fun first => ?_).trans_eq (by simp)
  rcases eq_or_ne (∑ index, first index ^ 2) 0 with zero | nonzero
  · have vanishes (index : channel) : first index = 0 := by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).1 zero index
        (Finset.mem_univ index)
      simpa using this
    refine (measure_mono_null (t := ∅) (fun second member => ?_) measure_empty).trans_le zero_le
    simp [vanishes] at member
  · have size_pos : 0 < ∑ index, first index ^ 2 :=
      lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) nonzero.symm
    have root_sq := Real.sq_sqrt size_pos.le
    have root_pos := Real.sqrt_pos.2 size_pos
    have unit : ∑ index, (first index / √(∑ index, first index ^ 2)) ^ 2 = 1 := by
      simp only [div_pow, ← Finset.sum_div, root_sq, div_self nonzero]
    refine (measure_mono fun second member => ?_).trans
      (measure_cone_le variance_pos strength_nonneg share_nonneg finite unit)
    have long : share * ((∑ index, first index ^ 2) * ∑ index, second index ^ 2) <
      (∑ index, first index * second index) ^ 2 := member
    change share * ∑ index, second index ^ 2 < (∑ index, _ / _ * second index) ^ 2
    simp only [div_mul_eq_mul_div, ← Finset.sum_div, div_pow, root_sq]
    rw [lt_div_iff₀ size_pos]
    linarith

/-! The witnesses, for the variance `1` and rows of two channels. -/

example := measure_cone_le one_pos (strength := 1 / 2) (share := 1 / 2) (by norm_num) (by norm_num)
  (by norm_num) (aim := ![1, 0]) (by simp)

example := measure_short_le (channel := Fin 2) one_pos (strength := 1) zero_le_one (1 / 2)

example := measure_prod_cone_le (channel := Fin 2) one_pos (strength := 1 / 2) (share := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (Measure.pi fun _ => gaussianReal 0 1)

end Transformer.CapriMilli.Wide
