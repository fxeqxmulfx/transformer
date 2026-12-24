module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.Wide.GrowthPairs

/-!
# A much wider Capri-Milli: a very wide Gaussian table is balanced

`Balanced floor ceiling share raw` says that a table is spread (`Spread`, `GrowthPairs.lean`) and
that none of its rows is long: every mean square is between `floor` and `ceiling`. For a table of
independent centered Gaussians of one variance, the start of
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, a row is seldom long
(`measure_long_le`), by the same exponential bound as for the short rows in `GrowthCosine.lean`.

With the bounds `variance / 4` and `4 variance` and squared cosines up to `1 / 256` the probability
of the contrary is at most a sum of three multiples of powers of numbers below `1`, whose exponent
is the number of channels (`tableLaw_not_balanced_le`). The factors depend on the number of classes
only. So it tends to `0` as the table gets wider
(`exists_channels_balanced`), whatever the variance is. The upper bound is needed because `ε` in the
RMSNorm does not become smaller with the variance `1 / width` of the program: at a width far above
`1 / ε` the length of a normalized row is nearly proportional to the length of the row
(`GrowthWidth.lean`). The numbers `1 / 4`, `4` and `1 / 256` are chosen by hand.
-/

@[expose] public section

open Filter MeasureTheory ProbabilityTheory Topology

namespace Transformer.CapriMilli.Wide

variable {token channel : Type*} [Fintype token] [Fintype channel]

/-- The bound of `measure_long_le`, for a row of `channels` numbers. -/
noncomputable def longBound (strength part : ℝ) (channels : ℕ) : ℝ :=
  Real.exp (-(strength * part * channels)) * (√(1 - 2 * strength))⁻¹ ^ channels

/-- **A Gaussian row is seldom long**: its squared length is at least `part` times its mean with at
most the probability `longBound`. -/
theorem measure_long_le {variance : NNReal} (variance_pos : 0 < variance) {strength : ℝ}
    (strength_nonneg : 0 ≤ strength) (finite : 2 * strength < 1) (part : ℝ) :
    Measure.pi (fun _ : channel => gaussianReal 0 variance)
        {row | part * Fintype.card channel * variance ≤ ∑ index, row index ^ 2} ≤
      ENNReal.ofReal (longBound strength part (Fintype.card channel)) := by
  have cast_pos : (0 : ℝ) < variance := by exact_mod_cast variance_pos
  have scaled : 1 + 2 * (-(strength / variance)) * variance = 1 - 2 * strength := by
    field_simp
    ring
  have total := lintegral_tilt_row (channel := channel) variance_pos
    (quadratic := -(strength / variance)) (by rw [scaled]; linarith) 0
  simp only [scaled, Pi.zero_apply, zero_mul, zero_sub, zero_pow two_ne_zero, Finset.sum_const_zero,
    zero_div, Real.exp_zero, mul_one, neg_mul, neg_neg, ← Finset.mul_sum] at total
  have markov := mul_meas_ge_le_lintegral
    (μ := Measure.pi (fun _ : channel => gaussianReal 0 variance))
    (f := fun row => ENNReal.ofReal (Real.exp (-(strength * part * Fintype.card channel))) *
      ENNReal.ofReal (Real.exp (strength / variance * ∑ index, row index ^ 2))) (by fun_prop) 1
  rw [one_mul, lintegral_const_mul _ (by fun_prop), total,
    ← ENNReal.ofReal_mul (Real.exp_pos _).le] at markov
  refine (measure_mono fun row long => ?_).trans markov
  change 1 ≤ ENNReal.ofReal _ * ENNReal.ofReal _
  rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  refine ENNReal.one_le_ofReal.2 (Real.one_le_exp ?_)
  have := mul_le_mul_of_nonneg_left (Set.mem_ofPred.1 long)
    (show 0 ≤ strength / variance by positivity)
  have cancel : strength / variance * (part * Fintype.card channel * variance) =
      strength * part * Fintype.card channel := by field_simp
  linarith

/-- The table is spread, and every row has a mean square below `ceiling`. -/
def Balanced (floor ceiling share : ℝ) (raw : token → channel → ℝ) : Prop :=
  Spread floor share raw ∧ ∀ row, ∑ index, raw row index ^ 2 < ceiling * Fintype.card channel

/-- The probability that a table of `tokens` rows of `channels` numbers is not balanced. -/
noncomputable def unbalancedBound (tokens channels : ℕ) : ENNReal :=
  tokens * ENNReal.ofReal (shortBound (3 / 2) (1 / 4) channels) +
    tokens * (tokens * ENNReal.ofReal (coneBound (1 / 4) (1 / 256) channels)) +
    tokens * ENNReal.ofReal (longBound (1 / 4) 4 channels)

/-- **A Gaussian table is balanced**, except with at most the probability `unbalancedBound`. -/
theorem tableLaw_not_balanced_le {variance : NNReal} (variance_pos : 0 < variance) :
    tableLaw (fun (_ : token) (_ : channel) => variance)
        {raw | ¬ Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw} ≤
      unbalancedBound (Fintype.card token) (Fintype.card channel) := by
  have spread := tableLaw_not_spread_le (token := token) (channel := channel) variance_pos
    (strength := 1 / 4) (share := 1 / 256) (shortStrength := 3 / 2) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (1 / 4)
  have long (row : token) : tableLaw (fun (_ : token) (_ : channel) => variance)
      {raw | 4 * Fintype.card channel * variance ≤ ∑ index, raw row index ^ 2} ≤
        ENNReal.ofReal (longBound (1 / 4) 4 (Fintype.card channel)) :=
    ((measurePreserving_eval (fun _ : token => Measure.pi fun _ : channel =>
      gaussianReal 0 variance) row).measure_preimage
        (isClosed_le (by fun_prop) (by fun_prop)).measurableSet.nullMeasurableSet).trans_le
          (measure_long_le variance_pos (by norm_num) (by norm_num) 4)
  have covered : {raw : token → channel → ℝ |
      ¬ Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw} ⊆
      {raw | ¬ Spread (1 / 4 * variance) (1 / 256) raw} ∪
        ⋃ row, {raw | 4 * Fintype.card channel * variance ≤ ∑ index, raw row index ^ 2} := by
    intro raw apart
    by_contra outside
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists, Set.mem_ofPred_eq, not_le,
      not_not] at outside
    exact apart ⟨outside.1, fun row => (outside.2 row).trans_eq (mul_right_comm _ _ _)⟩
  refine (measure_mono covered).trans ((measure_union_le _ _).trans (add_le_add spread ?_))
  refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun row _ => long row).trans_eq
    ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **The probability tends to `0` as the table gets wider.** -/
theorem tendsto_unbalancedBound (tokens : ℕ) :
    Tendsto (unbalancedBound tokens) atTop (𝓝 0) := by
  have vanishes {bound : ℕ → ℝ} {base factor : ℝ} (base_nonneg : 0 ≤ base) (base_lt : base < 1)
      (form : ∀ channels, bound channels = base ^ channels * factor) :
      Tendsto (fun channels => (tokens : ENNReal) * ENNReal.ofReal (bound channels)) atTop
        (𝓝 0) := by
    have real : Tendsto bound atTop (𝓝 0) := by
      simpa [funext form] using
        (tendsto_pow_atTop_nhds_zero_of_lt_one base_nonneg base_lt).mul_const factor
    simpa using ENNReal.Tendsto.const_mul (ENNReal.tendsto_ofReal real)
      (.inr (ENNReal.natCast_ne_top tokens))
  have three : Real.exp (3 / 8) < 2 := by
    rw [← Real.lt_log_iff_exp_lt two_pos]
    linarith [Real.log_two_gt_d9]
  have short := vanishes (bound := shortBound (3 / 2) (1 / 4)) (base := Real.exp (3 / 8) * 2⁻¹)
    (factor := 1) (by positivity) (by linarith) fun channels => by
      have root : √(1 + 2 * (3 / 2) : ℝ) = 2 := by
        rw [show (1 + 2 * (3 / 2) : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq zero_le_two]
      rw [shortBound, root, mul_one, mul_pow, ← Real.exp_natCast_mul]
      ring_nf
  have cone := vanishes (bound := coneBound (1 / 4) (1 / 256))
    (base := (√(1 + 2 * (1 / 4 * (1 / 256))))⁻¹)
    (factor := (√(1 - 2 * (1 / 4) / (1 + 2 * (1 / 4 * (1 / 256)))))⁻¹) (by positivity)
    (inv_lt_one_of_one_lt₀ (Real.lt_sqrt_of_sq_lt (by norm_num))) fun channels => rfl
  have root_lt : (√(1 - 2 * (1 / 4) : ℝ))⁻¹ < 2 := by
    rw [inv_lt_comm₀ (Real.sqrt_pos.2 (by norm_num)) two_pos]
    exact Real.lt_sqrt_of_sq_lt (by norm_num)
  have two_lt : 2 < Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
  have long := vanishes (bound := longBound (1 / 4) 4)
    (base := Real.exp (-1) * (√(1 - 2 * (1 / 4)))⁻¹) (factor := 1) (by positivity)
    (by
      rw [Real.exp_neg, inv_mul_lt_one₀ (Real.exp_pos 1)]
      exact root_lt.trans two_lt) fun channels => by
      rw [longBound, mul_one, mul_pow, ← Real.exp_natCast_mul]
      ring_nf
  have pairs := ENNReal.Tendsto.const_mul cone (.inr (ENNReal.natCast_ne_top tokens))
  have total := (short.add pairs).add long
  rw [mul_zero, add_zero, add_zero] at total
  exact total

/-- For every probability `failure > 0` there is a number of channels from which on a table is
balanced except with at most that probability. -/
theorem exists_channels_balanced (tokens : ℕ) {failure : ENNReal} (failure_ne : failure ≠ 0) :
    ∃ least : ℕ, ∀ channels ≥ least, unbalancedBound tokens channels ≤ failure :=
  eventually_atTop.1 ((tendsto_unbalancedBound tokens).eventually_le_const
    (pos_iff_ne_zero.2 failure_ne))

/-! The witnesses, for two rows of two channels and the variance `1`. -/

example := measure_long_le (channel := Fin 2) one_pos (strength := 1 / 4) (by norm_num)
  (by norm_num) 4

example := tableLaw_not_balanced_le (token := Fin 2) (channel := Fin 2) one_pos

example := exists_channels_balanced 97 (failure := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
