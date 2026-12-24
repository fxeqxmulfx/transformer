module

public import Transformer.CapriMilli.Wide.JointPaceVariance

/-!
# A much wider Capri-Milli, all weights trained together: from the limit run to all small paces

A training depends on its paces and on its start. If at one choice of the paces, the `center`, the
pair of the paces and the start is in an open set for most starts, then so it is for all paces
within some `radius` of the center, for nearly as many starts (`exists_radius_measure_open`). The
radius is the same for all these starts. It comes from the compactness of the ball of paces and from
the continuity of the measure, and it is not computed.

`exists_radius_measure_compl_lt` is the case of continuous numbers that are below a level at
finitely many steps.

This is a statement about open sets and a finite measure. `JointAnswers.lean` applies it to the loss
of all weights of Capri-Milli v3 after a fixed number of steps, `JointBlocksNear.lean` to the
weights after all stages.
-/

@[expose] public section

open Filter MeasureTheory Metric Topology

namespace Transformer.CapriMilli.Wide

variable {paces starts : Type*} [PseudoMetricSpace paces] [ProperSpace paces]
  [TopologicalSpace starts] {value : ℕ → paces × starts → ℝ} {region : Set (paces × starts)}

/-- The starts that are in an open set together with all paces of a closed ball are an open set. -/
theorem isOpen_forall_closedBall (region_open : IsOpen region) (center : paces) (radius : ℝ) :
    IsOpen {start | ∀ pace ∈ closedBall center radius, (pace, start) ∈ region} := by
  refine isOpen_iff_mem_nhds.2 fun start inside => ?_
  refine (isCompact_closedBall center radius).eventually_forall_of_forall_eventually
    fun pace member => ?_
  exact continuous_swap.continuousAt.eventually_mem (region_open.mem_nhds (inside pace member))

/-- **What most starts reach at the center they reach at all paces near the center.** -/
theorem exists_radius_measure_open [MeasurableSpace starts] [OpensMeasurableSpace starts]
    {law : Measure starts} [IsFiniteMeasure law] (region_open : IsOpen region) (center : paces)
    {chance : ENNReal} (small : law {start | (center, start) ∈ region}ᶜ < chance) :
    ∃ radius > 0,
      law {start | ∀ pace ∈ closedBall center radius, (pace, start) ∈ region}ᶜ < chance := by
  set good : ℕ → Set starts := fun index => {start |
    ∀ pace ∈ closedBall center (1 / ((index : ℝ) + 1)), (pace, start) ∈ region} with good_eq
  have grows : Monotone good := fun first second le start inside pace member => inside pace
    (closedBall_subset_closedBall (one_div_le_one_div_of_le (by positivity) (by gcongr)) member)
  have covers : {start | (center, start) ∈ region} ⊆ ⋃ index, good index := fun start inside => by
    have near : ∀ᶠ pace in 𝓝 center, (pace, start) ∈ region :=
      (continuous_id.prodMk continuous_const).continuousAt.eventually_mem
        (region_open.mem_nhds inside)
    obtain ⟨radius, radius_pos, below⟩ := nhds_basis_closedBall.eventually_iff.1 near
    obtain ⟨index, index_lt⟩ := exists_nat_one_div_lt radius_pos
    exact Set.mem_iUnion.2 ⟨index, fun pace member =>
      below (closedBall_subset_closedBall index_lt.le member)⟩
  obtain ⟨index, found⟩ := exists_measure_compl_lt (law := law) grows
    (fun index => (isOpen_forall_closedBall region_open center _).measurableSet)
    ((measure_mono (Set.compl_subset_compl.2 covers)).trans_lt small)
  exact ⟨_, Nat.one_div_pos_of_nat, found⟩

/-- The same for continuous numbers that are below a level at finitely many steps. -/
theorem exists_radius_measure_compl_lt [MeasurableSpace starts] [OpensMeasurableSpace starts]
    {law : Measure starts} [IsFiniteMeasure law] (continuous : ∀ step, Continuous (value step))
    (center : paces) (level : ℝ) (steps : Finset ℕ) {chance : ENNReal}
    (small : law {start | ∀ step ∈ steps, value step (center, start) < level}ᶜ < chance) :
    ∃ radius > 0, law {start | ∀ pace ∈ closedBall center radius, ∀ step ∈ steps,
      value step (pace, start) < level}ᶜ < chance := by
  refine exists_radius_measure_open (region := {pair | ∀ step ∈ steps, value step pair < level})
    ?_ center small
  simp only [Set.ofPred_forall]
  exact isOpen_biInter_finset fun step _ => isOpen_lt (continuous step) continuous_const

/-! The witnesses: the number `pace * start`, which is `0` at the pace `0`, for the start `1`. -/

example := exists_radius_measure_open (paces := ℝ) (law := (Measure.dirac 1 : Measure ℝ))
  (region := {pair | pair.1 * pair.2 < 1})
  (isOpen_lt (continuous_fst.mul continuous_snd) continuous_const) 0 (chance := 1) (by simp)

example := exists_radius_measure_compl_lt (paces := ℝ) (law := (Measure.dirac 1 : Measure ℝ))
  (value := fun _ pair => pair.1 * pair.2) (fun _ => continuous_fst.mul continuous_snd) 0 1 {3}
  (chance := 1) (by simp)

end Transformer.CapriMilli.Wide
