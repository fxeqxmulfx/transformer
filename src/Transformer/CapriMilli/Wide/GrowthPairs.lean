module

public import Transformer.CapriMilli.Wide.GrowthCosine

/-!
# A much wider Capri-Milli: all rows of a Gaussian table are spread

`Spread floor share raw` says that no row of a table is short and no two of its rows point nearly
the same way or nearly opposite ways. For a table of independent centered Gaussians of one variance,
which is the start of `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, the probability of
the contrary is at most the sum over the rows and over the pairs of rows of the bounds of
`GrowthCosine.lean` (`tableLaw_not_spread_le`).
-/

@[expose] public section

open MeasureTheory ProbabilityTheory

namespace Transformer.CapriMilli.Wide

variable {token channel : Type*} [Fintype token] [Fintype channel]

/-- Every row has a mean square above `floor`, and the squared cosine between any two different rows
is at most `share`. -/
def Spread (floor share : ℝ) (raw : token → channel → ℝ) : Prop :=
  (∀ row, floor * Fintype.card channel < ∑ index, raw row index ^ 2) ∧
    ∀ row other, other ≠ row → (∑ index, raw row index * raw other index) ^ 2 ≤
      share * ((∑ index, raw row index ^ 2) * ∑ index, raw other index ^ 2)

/-- A row of a Gaussian table is seldom short. -/
theorem tableLaw_short_le {variance : NNReal} (variance_pos : 0 < variance) {strength : ℝ}
    (strength_nonneg : 0 ≤ strength) (part : ℝ) (row : token) :
    tableLaw (fun (_ : token) (_ : channel) => variance)
        {raw | ∑ index, raw row index ^ 2 ≤ part * Fintype.card channel * variance} ≤
      ENNReal.ofReal (shortBound strength part (Fintype.card channel)) := by
  have measurable : MeasurableSet {row : channel → ℝ |
      ∑ index, row index ^ 2 ≤ part * Fintype.card channel * variance} :=
    (isClosed_le (by fun_prop) (by fun_prop)).measurableSet
  exact ((measurePreserving_eval (fun _ : token => Measure.pi fun _ : channel =>
    gaussianReal 0 variance) row).measure_preimage measurable.nullMeasurableSet).trans_le
      (measure_short_le variance_pos strength_nonneg part)

/-- Two different rows of a Gaussian table seldom point the same way. -/
theorem tableLaw_cone_le {variance : NNReal} (variance_pos : 0 < variance) {strength share : ℝ}
    (strength_nonneg : 0 ≤ strength) (share_nonneg : 0 ≤ share)
    (finite : 2 * strength < 1 + 2 * (strength * share)) {row other : token}
    (different : other ≠ row) :
    tableLaw (fun (_ : token) (_ : channel) => variance)
        {raw | share * ((∑ index, raw row index ^ 2) * ∑ index, raw other index ^ 2) <
          (∑ index, raw row index * raw other index) ^ 2} ≤
      ENNReal.ofReal (coneBound strength share (Fintype.card channel)) := by
  set law : Measure (channel → ℝ) := Measure.pi fun _ => gaussianReal 0 variance
  have independent := (iIndepFun_pi (μ := fun _ : token => law) (X := fun _ => id)
    fun _ => aemeasurable_id).indepFun different.symm
  have pair : (Measure.pi fun _ : token => law).map (fun raw => (raw row, raw other)) =
      law.prod law := by
    refine ((indepFun_iff_map_prod_eq_prod_map_map (measurable_pi_apply row).aemeasurable
      (measurable_pi_apply other).aemeasurable).1 independent).trans ?_
    exact congrArg₂ _ (measurePreserving_eval (fun _ : token => law) row).map_eq
      (measurePreserving_eval (fun _ : token => law) other).map_eq
  have read := Measure.le_map_apply (μ := Measure.pi fun _ : token => law)
    (f := fun raw => (raw row, raw other)) (by fun_prop)
    {pair | share * ((∑ index, pair.1 index ^ 2) * ∑ index, pair.2 index ^ 2) <
      (∑ index, pair.1 index * pair.2 index) ^ 2}
  rw [pair] at read
  exact read.trans (measure_prod_cone_le variance_pos strength_nonneg share_nonneg finite law)

/-- **A Gaussian table is spread**, except with at most the sum of the probabilities of its short
rows and of its pairs of rows that point the same way. -/
theorem tableLaw_not_spread_le {variance : NNReal} (variance_pos : 0 < variance)
    {strength share shortStrength : ℝ} (strength_nonneg : 0 ≤ strength) (share_nonneg : 0 ≤ share)
    (finite : 2 * strength < 1 + 2 * (strength * share)) (shortStrength_nonneg : 0 ≤ shortStrength)
    (part : ℝ) :
    tableLaw (fun (_ : token) (_ : channel) => variance)
        {raw | ¬ Spread (part * variance) share raw} ≤
      Fintype.card token * ENNReal.ofReal (shortBound shortStrength part (Fintype.card channel)) +
        Fintype.card token * (Fintype.card token *
          ENNReal.ofReal (coneBound strength share (Fintype.card channel))) := by
  classical
  have covered : {raw : token → channel → ℝ | ¬ Spread (part * variance) share raw} ⊆
      (⋃ row, {raw | ∑ index, raw row index ^ 2 ≤ part * Fintype.card channel * variance}) ∪
        ⋃ row, ⋃ other, if other = row then ∅ else
          {raw | share * ((∑ index, raw row index ^ 2) * ∑ index, raw other index ^ 2) <
            (∑ index, raw row index * raw other index) ^ 2} := by
    intro raw apart
    by_contra outside
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists, Set.mem_ofPred_eq,
      not_le] at outside
    refine apart ⟨fun row => (mul_right_comm _ _ _).trans_lt (outside.1 row),
      fun row other different => ?_⟩
    simpa [different] using outside.2 row other
  refine (measure_mono covered).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun row _ =>
      tableLaw_short_le variance_pos shortStrength_nonneg part row).trans_eq ?_)
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  · refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun row _ =>
      (measure_iUnion_fintype_le _ _).trans (Finset.sum_le_sum fun other _ =>
        show _ ≤ ENNReal.ofReal (coneBound strength share (Fintype.card channel)) from ?_)).trans_eq
          ?_)
    · split_ifs with same
      · exact measure_empty.trans_le zero_le
      · exact tableLaw_cone_le variance_pos strength_nonneg share_nonneg finite same
    · simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-! The witnesses, for two rows of two channels and the variance `1`. -/

example := tableLaw_short_le (channel := Fin 2) one_pos (strength := 1) zero_le_one (1 / 2)
  (0 : Fin 2)

example := tableLaw_cone_le (channel := Fin 2) one_pos (strength := 1 / 2) (share := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (row := (0 : Fin 2)) (other := 1) (by decide)

example := tableLaw_not_spread_le (token := Fin 2) (channel := Fin 2) one_pos (strength := 1 / 2)
  (share := 1 / 2) (shortStrength := 1) (by norm_num) (by norm_num) (by norm_num) zero_le_one
  (1 / 2)

end Transformer.CapriMilli.Wide
