module

public import Transformer.CapriMilli.Wide.JointPaceVariance
public import Transformer.CapriMilli.Wide.JointRateFit

/-!
# A much wider Capri-Milli at one learning rate: most starts are fit

`exists_channels_fit`: for every `chance` there is a number of channels from which on a random start
satisfies `Fit level`, except with a probability of at most `chance`, if

* the numbers of the table have the variance `level · eps`, with `eps` that of RMSNorm;
* the variances of the matrix of the values and those of `Out` have sums whose product is at most
  `level · eps · chance² / 18`.

The number of channels depends on `chance` alone: not on the level, on the units or on the other
variances.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the independent Gaussian draws. The variances are chosen by
hand: the program has `1 / 128` for the table and all matrices.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

/-- **Most starts are fit.** -/
theorem exists_channels_fit {chance : ℝ} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ shape : Shape, channelBound ≤ shape.width → ∀ level : ℝ, 0 < level →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, (variance (.table token channel) : ℝ) = level * rowEps) →
      0 < valueVariance variance (lastBlock _) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        level * rowEps * chance ^ 2 / 18 →
      initialLaw decays variance fixed {weights | ¬ Fit level weights} ≤ ENNReal.ofReal chance := by
  have part_pos : 0 < ENNReal.ofReal (chance / 3) := ENNReal.ofReal_pos.2 (by positivity)
  obtain ⟨channelBound, uneven⟩ := exists_channels_smallTable 97 part_pos
  refine ⟨channelBound, fun shape wide level level_pos variance fixed table value_pos little => ?_⟩
  have eps_pos := rowEps_pos
  have channels : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by
      rw [card_channel]
      exact Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos))
  set law := initialLaw decays variance fixed with law_eq
  set valueBound := 3 * valueVariance variance (lastBlock (divisionShape shape)) / chance
    with valueBound_eq
  have valueBound_pos : 0 < valueBound := by positivity
  have table_event : law {weights | ¬ LevelTable level fun
      (token : Token (divisionShape shape).toShape) channel => weights (.table token channel)} ≤
        ENNReal.ofReal (chance / 3) := by
    have read := Measure.le_map_apply (μ := law) measurable_table.aemeasurable
      {raw | ¬ LevelTable level raw}
    have same : (fun (token : Token (divisionShape shape).toShape)
        (channel : Channel (divisionShape shape).toShape) => variance (.table token channel)) =
        fun _ _ => (⟨level * rowEps, by positivity⟩ : NNReal) :=
      funext fun token => funext fun channel => NNReal.eq (table token channel)
    rw [law_eq, initialLaw_map_table, same] at read
    refine (read.trans (tableLaw_not_levelTable_le level_pos rfl)).trans ?_
    rw [Fintype.card_fin, card_channel]
    exact (uneven _ wide).le
  have value_event := initialLaw_matrix_le variance fixed
    (entry := fun output input => .projection (lastBlock (divisionShape shape)) 2 input output)
    (by rintro ⟨output, input⟩ ⟨other_output, other_input⟩ same; simpa [and_comm] using same)
    (fun _ _ => rfl) valueBound_pos
  have out_event := initialLaw_matrix_le variance fixed
    (entry := fun output input => .out (lastBlock (divisionShape shape)) input output)
    (by rintro ⟨output, input⟩ ⟨other_output, other_input⟩ same; simpa [and_comm] using same)
    (fun _ _ => rfl) (bound := level * rowEps / (2 * valueBound)) (by positivity)
  have value_small : valueVariance variance (lastBlock (divisionShape shape)) / valueBound ≤
      chance / 3 := by
    rw [valueBound_eq]
    field_simp
    exact le_rfl
  have out_small : outVariance variance (lastBlock (divisionShape shape)) /
      (level * rowEps / (2 * valueBound)) ≤ chance / 3 := by
    rw [valueBound_eq, div_le_iff₀ (by positivity)]
    refine le_of_mul_le_mul_left ?_ value_pos
    refine little.trans_eq ?_
    field_simp
    ring
  have covered : {weights | ¬ Fit level weights} ⊆
      {weights | ¬ LevelTable level fun (token : Token (divisionShape shape).toShape) channel =>
        weights (.table token channel)} ∪
      ({weights | valueBound ≤ valueSquares weights (lastBlock _)} ∪
        {weights | level * rowEps / (2 * valueBound) ≤ outSquares weights (lastBlock _)}) := by
    intro weights unfit
    by_contra outside
    simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, not_not, not_le] at outside
    obtain ⟨even, short_value, short_out⟩ := outside
    refine unfit ⟨even, ?_⟩
    refine (mul_lt_mul'' short_value short_out (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.sum_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _)).trans_eq ?_
    field_simp
  have two := (measure_union_le _ _).trans (add_le_add
    (value_event.trans (ENNReal.ofReal_le_ofReal value_small))
    (out_event.trans (ENNReal.ofReal_le_ofReal out_small)))
  refine (measure_mono covered).trans
    (((measure_union_le _ _).trans (add_le_add table_event two)).trans_eq ?_)
  rw [← ENNReal.ofReal_add, ← ENNReal.ofReal_add]
  · congr 1
    ring
  all_goals positivity

/-! The witness, for the probability `1 / 2`. `exists_groupWeights` has variances with all the
conditions. -/

example := exists_channels_fit (chance := 1 / 2) (by norm_num)

end Transformer.CapriMilli.Wide
