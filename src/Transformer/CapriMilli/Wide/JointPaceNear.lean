module

public import Transformer.CapriMilli.Wide.JointPaceVariance

/-!
# A much wider Capri-Milli, all weights trained together: from the limit run to all small paces

A training depends on its paces and on its start. If at one choice of the paces, the `center`, some
continuous numbers are below a level at finitely many steps for most starts, then so they are for
all paces within some `radius` of the center, for nearly as many starts
(`exists_radius_measure_compl_lt`). The radius is the same for all these starts. It comes from the
compactness of the ball of paces and from the continuity of the measure, and it is not computed.

This is a statement about continuous functions and a finite measure. `JointAnswers.lean` applies it
to the loss of all weights of Capri-Milli v3 after a fixed number of steps.
-/

@[expose] public section

open Filter MeasureTheory Metric Topology

namespace Transformer.CapriMilli.Wide

variable {paces starts : Type*} [PseudoMetricSpace paces] [ProperSpace paces]
  [TopologicalSpace starts] {value : ℕ → paces × starts → ℝ}

/-- The starts at which the numbers are below the level for all paces of a closed ball are an open
set. -/
theorem isOpen_forall_closedBall (continuous : ∀ step, Continuous (value step)) (center : paces)
    (radius level : ℝ) (steps : Finset ℕ) :
    IsOpen {start | ∀ pace ∈ closedBall center radius, ∀ step ∈ steps,
      value step (pace, start) < level} := by
  refine isOpen_iff_mem_nhds.2 fun start inside => ?_
  refine (isCompact_closedBall center radius).eventually_forall_of_forall_eventually
    fun pace member => ?_
  refine (Finset.eventually_all steps).2 fun step chosen => ?_
  exact ((continuous step).comp continuous_swap).continuousAt.eventually_lt_const
    (inside pace member step chosen)

/-- **What most starts reach at the center they reach at all paces near the center.** -/
theorem exists_radius_measure_compl_lt [MeasurableSpace starts] [OpensMeasurableSpace starts]
    {law : Measure starts} [IsFiniteMeasure law] (continuous : ∀ step, Continuous (value step))
    (center : paces) (level : ℝ) (steps : Finset ℕ) {chance : ENNReal}
    (small : law {start | ∀ step ∈ steps, value step (center, start) < level}ᶜ < chance) :
    ∃ radius > 0, law {start | ∀ pace ∈ closedBall center radius, ∀ step ∈ steps,
      value step (pace, start) < level}ᶜ < chance := by
  set good : ℕ → Set starts := fun index => {start |
    ∀ pace ∈ closedBall center (1 / ((index : ℝ) + 1)), ∀ step ∈ steps,
      value step (pace, start) < level} with good_eq
  have grows : Monotone good := fun first second le start inside pace member => inside pace
    (closedBall_subset_closedBall (one_div_le_one_div_of_le (by positivity) (by gcongr)) member)
  have covers : {start | ∀ step ∈ steps, value step (center, start) < level} ⊆
      ⋃ index, good index := fun start inside => by
    have near : ∀ᶠ pace in 𝓝 center, ∀ step ∈ steps, value step (pace, start) < level :=
      (Finset.eventually_all steps).2 fun step chosen =>
        ((continuous step).comp (continuous_id.prodMk continuous_const)).continuousAt
          |>.eventually_lt_const (inside step chosen)
    obtain ⟨radius, radius_pos, below⟩ := nhds_basis_closedBall.eventually_iff.1 near
    obtain ⟨index, index_lt⟩ := exists_nat_one_div_lt radius_pos
    exact Set.mem_iUnion.2 ⟨index, fun pace member =>
      below (closedBall_subset_closedBall index_lt.le member)⟩
  obtain ⟨index, found⟩ := exists_measure_compl_lt (law := law) grows
    (fun index => (isOpen_forall_closedBall continuous center _ level steps).measurableSet)
    ((measure_mono (Set.compl_subset_compl.2 covers)).trans_lt small)
  exact ⟨_, Nat.one_div_pos_of_nat, found⟩

/-! The witness: the number `pace * start`, which is `0` at the pace `0`, for the start `1`. -/

example := exists_radius_measure_compl_lt (paces := ℝ) (law := (Measure.dirac 1 : Measure ℝ))
  (value := fun _ pair => pair.1 * pair.2) (fun _ => continuous_fst.mul continuous_snd) 0 1 {3}
  (chance := 1) (by simp)

end Transformer.CapriMilli.Wide
