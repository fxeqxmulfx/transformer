module

public import Transformer.CapriMilli.Wide.JointRateMost

/-!
# A much wider Capri-Milli at one learning rate: a group of units is good at most starts

`exists_goodGroup`: with enough channels a network of `903264` units starts in a closed set of good
weights, except with a small probability, if the table and the attention start small as
`JointRateStartLaw.lean` says. Near this set every network has nearly orthogonal class rows and
features with one fixed gap.

`exists_of_seldom` turns such a bound into an example: what fails with a probability below `1` holds
somewhere. The examples apply the theorems about good groups to weights found in this way.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of the start. The
variances are chosen by hand.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {heads bands units : ℕ+}

/-- What fails with a probability below `1` holds somewhere. -/
theorem exists_of_seldom {space : Type*} [MeasurableSpace space] {law : Measure space}
    [IsProbabilityMeasure law] {holds : space → Prop} {chance : ℝ}
    (seldom : law {point | ¬ holds point} ≤ ENNReal.ofReal chance) (chance_lt : chance < 1) :
    ∃ point, holds point := by
  by_contra none
  rw [Set.eq_univ_of_forall (s := {point | ¬ holds point}) (not_exists.1 none), measure_univ]
    at seldom
  exact absurd seldom (not_le.2 (ENNReal.ofReal_lt_one.2 chance_lt))

theorem card_channel_widened : Fintype.card
    (Capri.Channel (divisionShape (widened heads bands units)).toShape) = channelsOf heads bands :=
  card_channel _

/-- The sum of one number over the entries of a square matrix. -/
theorem sum_channels (value : ℝ) :
    (∑ _output : Capri.Channel (divisionShape (widened heads bands units)).toShape,
      ∑ _input : Capri.Channel (divisionShape (widened heads bands units)).toShape, value) =
        (channelsOf heads bands : ℝ) ^ 2 * value := by
  rw [Finset.sum_const, Finset.sum_const, Finset.card_univ, card_channel_widened, nsmul_eq_mul,
    nsmul_eq_mul]
  ring

/-- **Most starts of one group are good**, in a closed set around which all weights are good. -/
theorem exists_goodGroup {chance : ℝ} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound → ∀ {level : ℝ}, 0 < level →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 72 →
      ∃ good : Set (Weights (divisionShape (widened heads bands groupSize))), IsClosed good ∧
        initialLaw decays (startVariance table attention out up 0)
          (undecayedStart (divisionShape (widened heads bands groupSize))) goodᶜ ≤
            ENNReal.ofReal chance ∧
        ∃ radius > 0, ∃ gap > 0, ∀ weights ∈ good, ∀ other,
          (∀ coordinate, |other coordinate - weights coordinate| ≤ radius) →
            Fit (shape := widened heads bands groupSize) level other ∧
              HasGap gap (lastFeatures (shape := widened heads bands groupSize) activationBound
                other) := by
  have part_pos : 0 < chance / 2 := half_pos chance_pos
  obtain ⟨channelBound, fits⟩ := exists_channels_fit part_pos
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos level level_pos
    table attention out up table_eq attention_pos out_pos up_pos little => ?_⟩
  have eps_pos := rowEps_pos
  have channels := channelsOf_pos heads bands
  have table_pos : 0 < table := by
    rw [← NNReal.coe_pos, table_eq]
    positivity
  have attention_real : (0 : ℝ) < attention := attention_pos
  have value_eq : valueVariance (startVariance (heads := heads) (bands := bands)
      (units := groupSize) table attention out up 0) (lastBlock _) =
        (channelsOf heads bands : ℝ) ^ 2 * attention :=
      sum_channels (heads := heads) (bands := bands) (units := groupSize) (attention : ℝ)
  have out_eq : outVariance (startVariance (heads := heads) (bands := bands)
      (units := groupSize) table attention out up 0) (lastBlock _) =
        (channelsOf heads bands : ℝ) ^ 2 * out :=
      sum_channels (heads := heads) (bands := bands) (units := groupSize) (out : ℝ)
  have fit := fits (widened heads bands groupSize) wide level level_pos
    (startVariance table attention out up 0)
    (undecayedStart (divisionShape (widened heads bands groupSize))) (fun _ _ => table_eq)
    (by rw [value_eq]; positivity) (by
      rw [value_eq, out_eq]
      linarith)
  have found := exists_good (heads := heads) (bands := bands) (few := groupSize) le_rfl bound_pos
    table_pos attention_pos out_pos up_pos part_pos fit
  rwa [mul_div_cancel₀ _ (two_ne_zero' ℝ)] at found

/-! The examples: one group with the level `1 / 8`, taken from its law. -/

/-- The only group of a layer of one group. -/
def firstGroup : Fin ((groupSize : ℕ) / groupSize) := ⟨0, Nat.div_pos le_rfl groupSize.pos⟩

/-- There is a group of units around which all weights are good. -/
theorem exists_groupWeights : ∃ heads : ℕ+, ∃ radius > 0, ∃ gap > 0,
    ∃ weights : Weights (divisionShape (widened heads 1 groupSize)), ∀ other,
      (∀ coordinate, |other coordinate - groupNetwork firstGroup weights coordinate| ≤ radius) →
        Fit (shape := widened heads 1 groupSize) (1 / 8) other ∧
          HasGap gap (lastFeatures (shape := widened heads 1 groupSize) 6 other) := by
  have eps_pos := rowEps_pos
  obtain ⟨channelBound, found⟩ := exists_goodGroup (chance := 1 / 2) (by norm_num)
  set heads : ℕ+ := ⟨channelBound + 1, Nat.succ_pos _⟩ with heads_eq
  have wide : channelBound ≤ channelsOf heads 1 := by
    change _ ≤ (channelBound + 1) * (2 * 1)
    omega
  have channels := channelsOf_pos heads 1
  set limit : ℝ := 1 / 8 * rowEps * (1 / 2) ^ 2 / 72 / (channelsOf heads 1 : ℝ) ^ 4
  have limit_pos : 0 < limit := by positivity
  obtain ⟨good, good_closed, seldom, radius, radius_pos, gap, gap_pos, near⟩ :=
    found heads 1 wide (activationBound := 6) (by norm_num) (level := 1 / 8) (by norm_num)
      ⟨1 / 8 * rowEps, by positivity⟩ 1 ⟨limit, limit_pos.le⟩ 1 rfl one_pos limit_pos one_pos
      (le_of_eq (by
        change (channelsOf heads 1 : ℝ) ^ 4 * (1 * limit) = _
        rw [one_mul]
        exact mul_div_cancel₀ _ (by positivity)))
  have := isProbabilityMeasure_initialLaw decays (startVariance (heads := heads) (bands := 1)
    (units := groupSize) ⟨1 / 8 * rowEps, by positivity⟩ 1 ⟨limit, limit_pos.le⟩ 1 0)
      (undecayedStart (divisionShape (widened heads 1 groupSize)))
  have moved := (congrArg (fun measure => measure goodᶜ) (startLaw_map_thinned
    (groupOf_injective_right firstGroup) ⟨1 / 8 * rowEps, by positivity⟩ 1 ⟨limit, limit_pos.le⟩ 1
      0)).trans_le seldom
  obtain ⟨weights, inside⟩ := exists_of_seldom
    (holds := fun weights => groupNetwork firstGroup weights ∈ good)
    ((le_of_eq (Measure.map_apply (measurable_thinned (groupOf firstGroup))
      good_closed.measurableSet.compl).symm).trans moved) (by norm_num)
  exact ⟨heads, radius, radius_pos, gap, gap_pos, weights, near _ inside⟩

example : ∃ heads : ℕ+, ∃ weights, EvenNetwork (shape := widened heads 1 groupSize)
    (4 / 5 * (1 / 8) * (divisionShape (widened heads 1 groupSize)).width) 6 weights := by
  obtain ⟨heads, radius, radius_pos, _, _, weights, good⟩ := exists_groupWeights
  exact ⟨heads, groupNetwork firstGroup weights, (good _ fun _ => by simpa using
    radius_pos.le).1.evenNetwork rfl rfl (by norm_num) le_rfl 6⟩

example : ∃ heads : ℕ+, ∃ gap > 0, ∃ weights, HasGap √(gap ^ 2 / (4 * 903264) * (groupSize : ℕ))
    (lastFeatures (shape := widened heads 1 groupSize) 6 weights) := by
  obtain ⟨heads, radius, radius_pos, gap, gap_pos, weights, good⟩ := exists_groupWeights
  exact ⟨heads, gap, gap_pos, weights, (near_of_groups (level := 1 / 8) le_rfl (by norm_num) le_rfl
    radius_pos.le gap_pos.le (chosen := {firstGroup})
    (by rw [Finset.card_singleton, Fintype.card_fin, Nat.div_self groupSize.pos]; norm_num)
    (fun each member => by rw [Finset.mem_singleton.1 member]; exact good)
    (fun _ => by simpa using radius_pos.le)).2⟩

end Transformer.CapriMilli.Wide
