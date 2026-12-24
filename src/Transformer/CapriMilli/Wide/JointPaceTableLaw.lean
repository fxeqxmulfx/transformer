module

public import Transformer.CapriMilli.Wide.GrowthPairs
public import Transformer.CapriMilli.Wide.JointPaceTable

/-!
# A much wider Capri-Milli, all weights trained together: a random table is small and even

A table of independent centered Gaussians of the variance `eps / 24`, with `eps` that of RMSNorm.
It is a `SmallTable` except with a probability that tends to `0` with the number of channels, for
any fixed number of rows (`exists_channels_smallTable`). The mean square of a row is then between
`8 / 9` and `8 / 7` of its mean, and the cosine of two rows is at most `1 / 10`. The rows are seldom
short or nearly parallel by `GrowthPairs.lean`; that they are seldom long is `measure_long_le`, the
same exponential inequality with the other sign.

The variance is chosen here. The program of `experiments/capri_milli_v2`, whose `initial` the
network of `experiments/capri_milli_v3` shares, starts the table with the variance `1 / 128`.
-/

@[expose] public section

open Filter MeasureTheory ProbabilityTheory Topology
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3 (rowEps_pos)

namespace Transformer.CapriMilli.Wide

variable {token channel : Type*} [Fintype token] [Fintype channel]

/-- The bound of `measure_long_le`, for a row of `channels` numbers. -/
noncomputable def longBound (strength part : ℝ) (channels : ℕ) : ℝ :=
  Real.exp (-(strength * part * channels)) * (√(1 - 2 * strength))⁻¹ ^ channels

/-- **A Gaussian row is seldom long**: its squared length is at least the part `part` of its mean
with at most the probability `longBound`. -/
theorem measure_long_le {variance : NNReal} (variance_pos : 0 < variance) {strength : ℝ}
    (strength_nonneg : 0 ≤ strength) (strength_lt : 2 * strength < 1) (part : ℝ) :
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

/-- A row of a Gaussian table is seldom long. -/
theorem tableLaw_long_le {variance : NNReal} (variance_pos : 0 < variance) {strength : ℝ}
    (strength_nonneg : 0 ≤ strength) (strength_lt : 2 * strength < 1) (part : ℝ) (row : token) :
    tableLaw (fun (_ : token) (_ : channel) => variance)
        {raw | part * Fintype.card channel * variance ≤ ∑ index, raw row index ^ 2} ≤
      ENNReal.ofReal (longBound strength part (Fintype.card channel)) := by
  have measurable : MeasurableSet {row : channel → ℝ |
      part * Fintype.card channel * variance ≤ ∑ index, row index ^ 2} :=
    (isClosed_le (by fun_prop) (by fun_prop)).measurableSet
  exact ((measurePreserving_eval (fun _ : token => Measure.pi fun _ : channel =>
    gaussianReal 0 variance) row).measure_preimage measurable.nullMeasurableSet).trans_le
      (measure_long_le variance_pos strength_nonneg strength_lt part)

/-- The probability that `rows` Gaussian rows of the variance `eps / 24` are not a small table is at
most this. -/
noncomputable def unevenBound (rows channels : ℕ) : ENNReal :=
  rows * ENNReal.ofReal (shortBound (1 / 20) (8 / 9) channels) +
    rows * (rows * ENNReal.ofReal (coneBound (1 / 2) (1 / 100) channels)) +
      rows * ENNReal.ofReal (longBound (1 / 20) (8 / 7) channels)

/-- **A random table is small and even**, except with the probability `unevenBound`. -/
theorem tableLaw_not_smallTable_le [Nonempty channel] {variance : NNReal}
    (variance_eq : (variance : ℝ) = rowEps / 24) :
    tableLaw (fun (_ : token) (_ : channel) => variance) {raw | ¬ SmallTable raw} ≤
      unevenBound (Fintype.card token) (Fintype.card channel) := by
  have eps_pos := rowEps_pos
  have variance_pos : 0 < variance := by
    rw [← NNReal.coe_pos, variance_eq]
    positivity
  have count : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have covered : {raw : token → channel → ℝ | ¬ SmallTable raw} ⊆
      {raw | ¬ Spread (8 / 9 * variance) (1 / 100) raw} ∪
        ⋃ row, {raw | 8 / 7 * Fintype.card channel * variance ≤ ∑ index, raw row index ^ 2} := by
    intro raw uneven
    by_contra outside
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists, Set.mem_ofPred_eq,
      not_le, not_not] at outside
    obtain ⟨⟨long, apart⟩, short⟩ := outside
    refine uneven ⟨fun row => ?_, fun row => ?_, fun row other different => ?_⟩
    · rw [Landscape.Neural.meanSquare, le_div_iff₀ count]
      refine (Eq.le ?_).trans (long row).le
      rw [variance_eq]
      ring
    · rw [Landscape.Neural.meanSquare, div_le_iff₀ count]
      refine (short row).le.trans_eq ?_
      rw [variance_eq]
      ring
    · simpa only [dotProduct, ← sq] using apart row other different.symm
  refine (measure_mono covered).trans ((measure_union_le _ _).trans (add_le_add
    (tableLaw_not_spread_le variance_pos (by norm_num) (by norm_num) (by norm_num) (by norm_num) _)
    ?_))
  refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun row _ => tableLaw_long_le
    variance_pos (strength := 1 / 20) (by norm_num) (by norm_num) _ row).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **The bound tends to `0` with the number of channels**, for a fixed number of rows. -/
theorem tendsto_unevenBound (rows : ℕ) : Tendsto (unevenBound rows) atTop (𝓝 0) := by
  have power {base : ℝ} (nonneg : 0 ≤ base) (small : base < 1) (factor : ℝ) :
      Tendsto (fun channels : ℕ => (rows : ENNReal) * ENNReal.ofReal (base ^ channels * factor))
        atTop (𝓝 0) := by
    have real := (tendsto_pow_atTop_nhds_zero_of_lt_one nonneg small).mul_const factor
    rw [zero_mul] at real
    have lifted := ENNReal.Tendsto.const_mul (a := (rows : ENNReal))
      (ENNReal.tendsto_ofReal real) (.inr (ENNReal.natCast_ne_top rows))
    rwa [ENNReal.ofReal_zero, mul_zero] at lifted
  have short : Real.exp (2 / 45) * (√(1 + 2 * (1 / 20)))⁻¹ < 1 := by
    rw [← div_eq_mul_inv, div_lt_one (by positivity)]
    refine Real.lt_sqrt_of_sq_lt ?_
    rw [← Real.exp_natCast_mul]
    have tangent := Real.add_one_le_exp (-(4 / 45))
    rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (Real.exp_pos _)] at tangent
    refine lt_of_le_of_lt (le_of_eq ?_) (tangent.trans_lt (by norm_num))
    norm_num
  have long : Real.exp (-(2 / 35)) * (√(1 - 2 * (1 / 20)))⁻¹ < 1 := by
    rw [← div_eq_mul_inv, div_lt_one (Real.sqrt_pos.2 (by norm_num))]
    refine Real.lt_sqrt_of_sq_lt ?_
    rw [← Real.exp_natCast_mul]
    have tangent := Real.add_one_le_exp (4 / 35)
    have value : Real.exp ((2 : ℕ) * -(2 / 35)) = (Real.exp (4 / 35))⁻¹ := by
      rw [← Real.exp_neg]
      norm_num
    rw [value]
    exact (inv_anti₀ (by norm_num) tangent).trans_lt (by norm_num)
  have cone : (√(1 + 2 * (1 / 2 * (1 / 100)) : ℝ))⁻¹ < 1 :=
    inv_lt_one_of_one_lt₀ (Real.lt_sqrt_of_sq_lt (by norm_num))
  have first := power (by positivity) short 1
  have second := ENNReal.Tendsto.const_mul (a := (rows : ENNReal)) (power (by positivity) cone
    (√(1 - 2 * (1 / 2) / (1 + 2 * (1 / 2 * (1 / 100)))))⁻¹) (.inr (ENNReal.natCast_ne_top rows))
  have third := power (by positivity) long 1
  have sum := (first.add second).add third
  rw [mul_zero, add_zero, add_zero] at sum
  refine sum.congr fun channels => ?_
  simp only [unevenBound, shortBound, coneBound, longBound, mul_one, mul_pow,
    ← Real.exp_natCast_mul]
  congr 4
  · ring_nf
  · ring_nf

/-- **With enough channels a random table is small and even with a probability as near to `1` as one
likes.** -/
theorem exists_channels_smallTable (rows : ℕ) {chance : ENNReal} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ channels ≥ channelBound, unevenBound rows channels < chance :=
  eventually_atTop.1 ((tendsto_unevenBound rows).eventually_lt_const chance_pos)

/-! The witnesses, for rows of two channels. -/

example := measure_long_le (channel := Fin 2) one_pos (strength := 1 / 4) (by norm_num)
  (by norm_num) 2

example := tableLaw_long_le (channel := Fin 2) one_pos (strength := 1 / 4) (by norm_num)
  (by norm_num) 2 (0 : Fin 2)

example := tableLaw_not_smallTable_le (token := Fin 2) (channel := Fin 2)
  (variance := ⟨rowEps / 24, by have := rowEps_pos; positivity⟩) rfl

example := exists_channels_smallTable 97 (chance := 1 / 100) (by simp)

end Transformer.CapriMilli.Wide
