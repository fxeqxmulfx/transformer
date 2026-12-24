module

public import Transformer.CapriMilli.Wide.Features
public import Transformer.CapriMilli.Wide.JointRateFitLaw
public import Transformer.CapriMilli.Wide.JointRateGap
public import Transformer.CapriMilli.Wide.JointRateLaw

/-!
# A much wider Capri-Milli at one learning rate: good groups of units

A network with one unit for each of the `903264` questions and random weights has, except with a
small probability, a small table, a quiet attention and features that are independent over the
questions (T9a). `exists_good` turns this into a set of such networks with one neighbourhood and one
gap for all of them: every network within `radius` of one of the set still is fit and has the gap
`gap`. The radius and the gap come from compactness and are not computed.

`JointRateCount.lean` counts how many groups of units of a wide network are in this set.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the independent Gaussian draws, the offsets `0` and the
gains `1`. The variances are chosen by hand.
-/

@[expose] public section

open MeasureTheory Metric
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {heads bands few units : ℕ+}

/-- The variances of the start: one number for the table, for the queries, keys and values, for
`Out`, for `Up` and for `Down`. -/
def startVariance (table attention out up down : NNReal) :
    Coordinate (divisionShape (widened heads bands units)) → NNReal
  | .table _ _ => table
  | .projection _ _ _ _ => attention
  | .out _ _ _ => out
  | .up _ _ _ => up
  | .down _ _ _ => down
  | _ => 0

theorem thinnedVariance_startVariance (chosen : Fin few → Fin units)
    (table attention out up down : NNReal) :
    thinnedVariance (heads := heads) (bands := bands) chosen
        (startVariance table attention out up down) =
      startVariance table attention out up 0 := by
  funext coordinate
  cases coordinate <;> rfl

theorem undecayedStart_groupPlace (chosen : Fin few → Fin units) :
    (fun coordinate => undecayedStart (divisionShape (widened heads bands units))
      (groupPlace chosen coordinate)) =
        undecayedStart (divisionShape (widened heads bands few)) := by
  funext coordinate
  cases coordinate <;> rfl

/-- **The law of a group of units**, whatever the wide network and its matrix `Down` are. -/
theorem startLaw_map_thinned {chosen : Fin few → Fin units} (different : Function.Injective chosen)
    (table attention out up down : NNReal) :
    (initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units)))).map (thinned chosen) =
      initialLaw decays (startVariance table attention out up 0)
        (undecayedStart (divisionShape (widened heads bands few))) := by
  rw [initialLaw_map_thinned different, thinnedVariance_startVariance, undecayedStart_groupPlace]

/-- Features that depend continuously on a parameter are independent on an open set. -/
theorem isOpen_independent_of_continuous {parameter question unit : Type*}
    [TopologicalSpace parameter] [Finite question] [Fintype unit]
    {features : parameter → question → unit → ℝ}
    (continuous : ∀ item input, Continuous fun point => features point item input) :
    IsOpen {point | LinearIndependent ℝ (features point)} :=
  isOpen_setOfPred_linearIndependent.preimage
    (continuous_pi fun item => continuous_pi fun input => continuous item input)

theorem isOpen_independent (activationBound : ℝ) :
    IsOpen {weights : Weights (divisionShape (widened heads bands few)) |
      LinearIndependent ℝ (lastFeatures (shape := widened heads bands few) activationBound
        weights)} :=
  isOpen_independent_of_continuous
    (continuous_lastFeatures (shape := widened heads bands few) rfl activationBound)

/-- Almost every start of a network with one unit for each question tells the questions apart, also
with the zero matrix `Down`. -/
theorem ae_independent_of_group (enough : 903264 ≤ (few : ℕ)) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {table attention out up : NNReal} (table_pos : 0 < table)
    (attention_pos : 0 < attention) (out_pos : 0 < out) (up_pos : 0 < up) :
    ∀ᵐ weights ∂initialLaw decays (startVariance table attention out up 0)
        (undecayedStart (divisionShape (widened heads bands few))),
      LinearIndependent ℝ (lastFeatures (shape := widened heads bands few) activationBound
        weights) := by
  rw [← startLaw_map_thinned (units := few) (chosen := id) Function.injective_id table attention out
    up 1, ae_map_iff (measurable_thinned _).aemeasurable
      (isOpen_independent activationBound).measurableSet]
  have own := target_features (shape := widened heads bands few) (card_question.trans_le enough)
    bound_pos (variance := startVariance table attention out up 1) fun coordinate decayed => by
      cases coordinate
      case table => exact table_pos
      case projection => exact attention_pos
      case out => exact out_pos
      case up => exact up_pos
      case down => exact one_pos
      case offset => exact absurd decayed Bool.false_ne_true
      case gain => exact absurd decayed Bool.false_ne_true
  refine own.mono fun weights independent => ?_
  have same : lastFeatures (shape := widened heads bands few) activationBound
      (thinned (units := few) id weights) =
        lastFeatures (shape := widened heads bands few) activationBound weights :=
    funext fun question => funext fun unit => lastFeatures_thinned id weights activationBound
      question unit
  rw [same]
  have features := independent (lastBlock (divisionShape (widened heads bands few)))
  unfold lastFeatures
  rw [lastStream_of_one_block rfl]
  exact features

/-- **One neighbourhood and one gap for most groups of units.** -/
theorem exists_good (enough : 903264 ≤ (few : ℕ)) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {table attention out up : NNReal} (table_pos : 0 < table)
    (attention_pos : 0 < attention) (out_pos : 0 < out) (up_pos : 0 < up) {level chance : ℝ}
    (chance_pos : 0 < chance)
    (fits : initialLaw decays (startVariance table attention out up 0)
      (undecayedStart (divisionShape (widened heads bands few)))
        {weights | ¬ Fit (shape := widened heads bands few) level weights} ≤
          ENNReal.ofReal chance) :
    ∃ good : Set (Weights (divisionShape (widened heads bands few))), IsClosed good ∧
      initialLaw decays (startVariance table attention out up 0)
        (undecayedStart (divisionShape (widened heads bands few))) goodᶜ ≤
          ENNReal.ofReal (2 * chance) ∧
      ∃ radius > 0, ∃ gap > 0, ∀ weights ∈ good, ∀ other,
        (∀ coordinate, |other coordinate - weights coordinate| ≤ radius) →
          Fit (shape := widened heads bands few) level other ∧
            HasGap gap (lastFeatures (shape := widened heads bands few) activationBound other) := by
  set law := initialLaw decays (startVariance table attention out up 0)
    (undecayedStart (divisionShape (widened heads bands few))) with law_eq
  have probability : IsProbabilityMeasure law := isProbabilityMeasure_initialLaw _ _ _
  set region := {weights : Weights (divisionShape (widened heads bands few)) |
    Fit (shape := widened heads bands few) level weights} ∩ {weights |
      LinearIndependent ℝ (lastFeatures (shape := widened heads bands few) activationBound
        weights)} with region_eq
  have region_open : IsOpen region := (isOpen_fit level).inter (isOpen_independent activationBound)
  have outside : law regionᶜ ≤ ENNReal.ofReal chance := by
    rw [region_eq, Set.compl_inter]
    refine (measure_union_le _ _).trans ?_
    have none := ae_iff.1 (ae_independent_of_group (heads := heads) (bands := bands) enough
      bound_pos table_pos attention_pos out_pos up_pos)
    exact (add_le_add fits none.le).trans_eq (add_zero _)
  obtain ⟨good, inside, compact, large⟩ : ∃ good ⊆ region, IsCompact good ∧
      1 - ENNReal.ofReal (2 * chance) ≤ law good := by
    rcases le_total 1 (ENNReal.ofReal (2 * chance)) with trivially | seldom
    · exact ⟨∅, Set.empty_subset _, isCompact_empty, by rw [tsub_eq_zero_of_le trivially]; simp⟩
    · have whole : 1 ≤ law region + ENNReal.ofReal chance := by
        rw [← measure_univ (μ := law), ← Set.union_compl_self region]
        exact (measure_union_le _ _).trans (add_le_add_right outside _)
      have more : 1 < law region + ENNReal.ofReal (2 * chance) :=
        whole.trans_lt (ENNReal.add_lt_add_left (measure_ne_top _ _)
          ((ENNReal.ofReal_lt_ofReal_iff (by positivity)).2 (by linarith)))
      obtain ⟨good, inside, compact, large⟩ :=
        region_open.exists_lt_isCompact (ENNReal.sub_lt_of_lt_add seldom more)
      exact ⟨good, inside, compact, large.le⟩
  obtain ⟨radius, radius_pos, near⟩ := compact.exists_cthickening_subset_open region_open inside
  obtain ⟨gap, gap_pos, has⟩ := exists_hasGap_of_isCompact
    (continuous_lastFeatures (shape := widened heads bands few) rfl activationBound)
    (region := cthickening radius good) compact.cthickening fun weights member => (near member).2
  refine ⟨good, compact.isClosed, ?_, radius, radius_pos, gap, gap_pos,
    fun weights member other close => ?_⟩
  · rw [prob_compl_eq_one_sub compact.isClosed.measurableSet]
    exact tsub_le_iff_left.2 (tsub_le_iff_right.1 large)
  · have inner : other ∈ cthickening radius good :=
      mem_cthickening_of_dist_le other weights radius good member
        ((dist_pi_le_iff radius_pos.le).2 fun coordinate => close coordinate)
    exact ⟨(near inner).1, has other inner⟩

/-! The witnesses: `903264` units, all variances `1`, and the trivial probability `1`. -/

example := startLaw_map_thinned (heads := 1) (bands := 1) (few := 2) (units := 2) (chosen := id)
  Function.injective_id 1 1 1 1 1

example := isOpen_independent_of_continuous (features := fun (point : ℝ) (_ _ : Fin 1) => point)
  fun _ _ => continuous_id

example := ae_independent_of_group (heads := 1) (bands := 1) (few := 903264) le_rfl
  (activationBound := 6) (by norm_num) (table := 1) (attention := 1) (out := 1) (up := 1) one_pos
  one_pos one_pos one_pos

example := exists_good (heads := 1) (bands := 1) (few := 903264) le_rfl (activationBound := 6)
  (by norm_num) (table := 1) (attention := 1) (out := 1) (up := 1) one_pos one_pos one_pos one_pos
  (level := 1) (chance := 1) one_pos (by
    have := isProbabilityMeasure_initialLaw decays (startVariance (heads := 1) (bands := 1)
      (units := 903264) 1 1 1 1 0) (undecayedStart (divisionShape (widened 1 1 903264)))
    rw [ENNReal.ofReal_one]
    exact prob_le_one)

end Transformer.CapriMilli.Wide
