module

public import Transformer.CapriMilli.Wide.JointPaceVariance

/-!
# A much wider Capri-Milli, all weights trained together: most starts are prepared

`exists_prepared`: for every `chance` there is a number of channels from which on, in a network with
one block and at least one unit for each question, a start is prepared (`Prepared`) for some gap and
some size, except with a probability of at most `chance`. The start is that of the program,
independent centered Gaussians for the table and the matrices, offsets `0` and gains `1`, with
other variances:

* the numbers of the table have the variance `eps / 24`, with `eps` that of RMSNorm;
* the variances of the matrix of the values and those of `Out` have sums whose product is at most
  `eps chance² / 10000`;
* all other variances are positive and otherwise free.

The gap comes from T9a (`target_features`): the features are independent for almost every start. It
is not computed, and nothing is said of how fast it falls with `chance`.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares. The program has the variance `1 / 128` for the table and all
matrices, so the start here is not the recorded one.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- **Most starts are prepared**, with enough channels, at least one unit for each question and
small variances of the table, the values and `Out`. -/
theorem exists_prepared {chance : ℝ} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → channelBound ≤ shape.width →
      Fintype.card Question ≤ shape.projectedWidth → ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        rowEps * chance ^ 2 / 10000 →
      ∃ gap > 0, ∃ size : ℝ, initialLaw decays variance (undecayedStart (divisionShape shape))
        {weights | ¬ Prepared activationBound gap size weights} ≤ ENNReal.ofReal chance := by
  have part_pos : 0 < ENNReal.ofReal (chance / 5) := ENNReal.ofReal_pos.2 (by positivity)
  obtain ⟨channelBound, uneven⟩ := exists_channels_smallTable 97 part_pos
  refine ⟨channelBound, fun shape one_block wide units activationBound bound_pos variance
    variance_pos table little => ?_⟩
  have eps_pos := rowEps_pos
  obtain ⟨gap, gap_pos, apart⟩ := exists_gap one_block units bound_pos variance_pos part_pos
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have channels : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by
      rw [card_channel]
      exact Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos))
  obtain ⟨some_channel⟩ := channels
  have value_pos : 0 < valueVariance variance (lastBlock (divisionShape shape)) :=
    Finset.sum_pos (fun _ _ => Finset.sum_pos (fun _ _ => variance_pos _ rfl)
      ⟨some_channel, Finset.mem_univ _⟩) ⟨some_channel, Finset.mem_univ _⟩
  set size := 5 * (∑ place ∈ Finset.univ.filter fun place : Coordinate (divisionShape shape) =>
    decays place, (variance place : ℝ)) / chance + 1 with size_eq
  have sum_nonneg : 0 ≤ ∑ place ∈ Finset.univ.filter fun place : Coordinate (divisionShape shape) =>
    decays place, (variance place : ℝ) := Finset.sum_nonneg fun _ _ => NNReal.coe_nonneg _
  have size_pos : 0 < size := by positivity
  set valueBound := 5 * valueVariance variance (lastBlock (divisionShape shape)) / chance
    with valueBound_eq
  have valueBound_pos : 0 < valueBound := by positivity
  have table_event : law {weights | ¬ SmallTable fun (token : Token (divisionShape shape).toShape)
      channel => weights (.table token channel)} ≤ ENNReal.ofReal (chance / 5) := by
    have read := Measure.le_map_apply (μ := law) measurable_table.aemeasurable
      {raw | ¬ SmallTable raw}
    have same : (fun (token : Token (divisionShape shape).toShape)
        (channel : Channel (divisionShape shape).toShape) => variance (.table token channel)) =
        fun _ _ => (⟨rowEps / 24, by positivity⟩ : NNReal) :=
      funext fun token => funext fun channel => NNReal.eq (table token channel)
    rw [law_eq, initialLaw_map_table, same] at read
    refine (read.trans (tableLaw_not_smallTable_le rfl)).trans ?_
    rw [Fintype.card_fin, card_channel]
    exact (uneven _ wide).le
  have value_event := initialLaw_matrix_le variance (undecayedStart (divisionShape shape))
    (entry := fun output input => .projection (lastBlock (divisionShape shape)) 2 input output)
    (by rintro ⟨output, input⟩ ⟨other_output, other_input⟩ same; simpa [and_comm] using same)
    (fun _ _ => rfl) valueBound_pos
  have out_event := initialLaw_matrix_le variance (undecayedStart (divisionShape shape))
    (entry := fun output input => .out (lastBlock (divisionShape shape)) input output)
    (by rintro ⟨output, input⟩ ⟨other_output, other_input⟩ same; simpa [and_comm] using same)
    (fun _ _ => rfl) (bound := rowEps / (400 * valueBound)) (by positivity)
  have size_event := initialLaw_sum_sq_le (decayed := decays) variance
    (undecayedStart (divisionShape shape)) (places := Finset.univ.filter fun place => decays place)
    (fun place member => (Finset.mem_filter.1 member).2) size_pos
  have value_small : valueVariance variance (lastBlock (divisionShape shape)) / valueBound ≤
      chance / 5 := by
    rw [valueBound_eq]
    field_simp
    exact le_rfl
  have out_small : outVariance variance (lastBlock (divisionShape shape)) /
      (rowEps / (400 * valueBound)) ≤ chance / 5 := by
    rw [valueBound_eq, div_le_iff₀ (by positivity)]
    refine le_of_mul_le_mul_left ?_ value_pos
    refine little.trans_eq ?_
    field_simp
    ring
  have size_small : (∑ place ∈ Finset.univ.filter fun place : Coordinate (divisionShape shape) =>
      decays place, (variance place : ℝ)) / size ≤ chance / 5 := by
    rw [div_le_iff₀ size_pos, size_eq, mul_add]
    have : chance / 5 * (5 * (∑ place ∈ Finset.univ.filter
        fun place : Coordinate (divisionShape shape) => decays place, (variance place : ℝ)) /
          chance) = ∑ place ∈ Finset.univ.filter
            fun place : Coordinate (divisionShape shape) => decays place, (variance place : ℝ) := by
      field_simp
    linarith
  refine ⟨gap, gap_pos, size, ?_⟩
  have covered : {weights | ¬ Prepared activationBound gap size weights} ⊆
      {weights | ¬ SmallTable fun (token : Token (divisionShape shape).toShape) channel =>
        weights (.table token channel)} ∪
      ({weights | valueBound ≤ valueSquares weights (lastBlock _)} ∪
      ({weights | rowEps / (400 * valueBound) ≤ outSquares weights (lastBlock _)} ∪
      ({weights | HasGap gap (lastFeatures activationBound weights)}ᶜ ∪
        {weights | size ≤ ∑ place ∈ Finset.univ.filter fun place => decays place,
          weights place ^ 2}))) := by
    intro weights unprepared
    by_contra outside
    simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, Set.mem_compl_iff, not_not, not_le]
      at outside
    obtain ⟨even, short_value, short_out, has, bounded⟩ := outside
    refine unprepared ⟨even, ?_, has, ?_⟩
    · refine (mul_le_mul short_value.le short_out.le (Finset.sum_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _) valueBound_pos.le).trans_eq ?_
      field_simp
    · rw [← Finset.sum_filter]
      exact bounded.le
  have two := (measure_union_le _ _).trans
    (add_le_add apart.le (size_event.trans (ENNReal.ofReal_le_ofReal size_small)))
  have three := (measure_union_le _ _).trans
    (add_le_add (out_event.trans (ENNReal.ofReal_le_ofReal out_small)) two)
  have four := (measure_union_le _ _).trans
    (add_le_add (value_event.trans (ENNReal.ofReal_le_ofReal value_small)) three)
  refine (measure_mono covered).trans
    (((measure_union_le _ _).trans (add_le_add table_event four)).trans_eq ?_)
  rw [← ENNReal.ofReal_add, ← ENNReal.ofReal_add, ← ENNReal.ofReal_add, ← ENNReal.ofReal_add]
  · congr 1
    ring
  all_goals positivity

/-! The witness, for the probability `1 / 100`. -/

example := exists_prepared (chance := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
