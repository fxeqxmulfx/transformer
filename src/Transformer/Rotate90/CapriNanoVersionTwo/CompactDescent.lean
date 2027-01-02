module

public import Transformer.Rotate90.CapriNanoVersionTwo.DescentWindow
public import Mathlib.Topology.Order.MonotoneConvergence
public import Mathlib.Topology.Order.Compact
public import Mathlib.Topology.Sequences
public import Mathlib.Topology.MetricSpace.Pseudo.Constructions
public import Mathlib.Order.Filter.AtTopBot.Tendsto

/-!
# Qualitative multistep descent on a compact state space

Source: `experiments/capri_nano/compact_descent.md`, "Why does the gradient
vanish?". A finite lookahead and strict improvement somewhere in the window
suffice. There is no positive lower bound on the ratio of the decrease to
the gradient cost. Only the window minimum has to decrease monotonically.
The compact state for the model includes boundary points representing
unbounded raw groups. The improvement hypothesis on that space is open.

The proof uses the lag twice. First, equal limiting window minima give
a fixed point at the last index of the earlier window. Second, moving
the observed output back by that many indices makes every subsequence
subject to the fixed point test. This prevents an uncontrolled excursion
between consecutive visits to states of low loss.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {State Output : Type*} [TopologicalSpace State] [FirstCountableTopology State]
  [CompactSpace State] [PseudoMetricSpace Output] [Zero Output]
variable {energy loss : State → ℝ} {update : State → State} {gradient : State → Output}
  {lag : ℕ} {ceiling : ℝ} {initial : State}

/-- In the compact descent note, any accumulation point must have the
same energy as its image after a full window of shifts. If this forces
zero output at the preceding shift, the entire output tends to zero. -/
theorem compactLagLimit
    (energyContinuous : Continuous energy) (updateContinuous : Continuous update)
    (gradientContinuous : Continuous gradient)
    (starts : energy initial ≤ ceiling)
    (decreasing : Antitone (fun epoch => energy (update^[epoch] initial)))
    (rigid : ∀ state, energy state ≤ ceiling →
      energy (update^[lag + 1] state) = energy state → gradient (update^[lag] state) = 0) :
    Tendsto (fun epoch => gradient (update^[epoch] initial)) atTop (𝓝 0) := by
  let values := fun epoch : ℕ => energy (update^[epoch] initial)
  have bounded : BddBelow (Set.range values) := by
    obtain ⟨minimum, lower⟩ := isCompact_univ.bddBelow_image energyContinuous.continuousOn
    refine ⟨minimum, ?_⟩
    rintro _ ⟨epoch, rfl⟩
    exact lower ⟨update^[epoch] initial, Set.mem_univ _, rfl⟩
  have limit := tendsto_atTop_ciInf decreasing bounded
  apply (tendsto_add_atTop_iff_nat lag).mp
  rw [Metric.tendsto_nhds]
  intro radius positive
  by_contra missing
  let bad := {state | energy state ≤ ceiling} ∩
    {state | radius ≤ dist (gradient (update^[lag] state)) 0}
  have closed : IsClosed bad := by
    apply IsClosed.inter (isClosed_le energyContinuous continuous_const)
    exact isClosed_le continuous_const
      ((gradientContinuous.comp (updateContinuous.iterate lag)).dist continuous_const)
  have often : ∃ᶠ epoch : ℕ in atTop, update^[epoch] initial ∈ bad := by
    intro outside
    apply missing
    filter_upwards [outside] with epoch avoids
    rw [Nat.add_comm epoch lag, Function.iterate_add_apply]
    apply lt_of_not_ge
    intro large
    exact avoids ⟨le_trans (decreasing (Nat.zero_le epoch)) starts, large⟩
  obtain ⟨state, badState, indices, increasing, converges⟩ :=
    closed.isCompact.tendsto_subseq' often
  have first := tendsto_nhds_unique
    ((energyContinuous.tendsto state).comp converges) (limit.comp increasing.tendsto_atTop)
  have shifted := ((tendsto_add_atTop_iff_nat (lag + 1)).mpr limit).comp increasing.tendsto_atTop
  have later : Tendsto (fun index => energy (update^[lag + 1] (update^[indices index] initial)))
      atTop (𝓝 (⨅ epoch, values epoch)) := by
    simp only [Nat.add_comm _ (lag + 1), Function.iterate_add_apply] at shifted
    exact shifted
  have last := tendsto_nhds_unique
    (((energyContinuous.comp (updateContinuous.iterate (lag + 1))).tendsto state).comp converges)
    later
  have equal : energy (update^[lag + 1] state) = energy state := last.trans first.symm
  have far : radius ≤ dist (gradient (update^[lag] state)) 0 := badState.2
  rw [rigid state badState.1 equal, dist_self] at far
  linarith only [far, positive]

/-- The finite window criterion from the compact descent note. The loss
may rise inside a window and the improvement can be arbitrarily small.
Only moving states at or below the ceiling need a later strict decrease.
A fixed point must have zero gradient. -/
theorem compactWindowStationarity
    (lossContinuous : Continuous loss) (updateContinuous : Continuous update)
    (gradientContinuous : Continuous gradient)
    (fixed : ∀ state, update state = state → gradient state = 0)
    (starts : loss initial ≤ ceiling)
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state) :
    Tendsto (fun epoch => gradient (update^[epoch] initial)) atTop (𝓝 0) := by
  have initialWindow : windowMinimum loss update lag initial ≤ ceiling :=
    le_trans (windowAtMost loss update initial (Nat.zero_le lag)) starts
  apply compactLagLimit (lag := lag) (windowContinuous lossContinuous updateContinuous lag)
    updateContinuous gradientContinuous initialWindow (windowAntitone progress initialWindow)
  intro state below equal
  exact fixed _ (windowEquality progress below equal)

/-! ## Three-state instance

Start at state zero with loss one. A first update increases the loss
to two, then the second update takes it to zero permanently. The middle
state exceeds the ceiling. It still has to be accounted for in the limit.
The output measures distance in state numbers to the terminal state.
-/

section

local instance : TopologicalSpace (Fin 3) := ⊥
local instance : DiscreteTopology (Fin 3) := ⟨rfl⟩

private noncomputable def threeOutput (state : Fin 3) : ℝ := 2 - (state.val : ℝ)

/-- The only fixed state in the example has zero output. -/
private theorem threeFixed : ∀ state, threeUpdate state = state → threeOutput state = 0 := by
  intro state fixed
  fin_cases state
  · norm_num [threeUpdate] at fixed
  · norm_num [threeUpdate] at fixed
  · norm_num [threeOutput]

example := threeFixed 2 (by decide)

example : Tendsto (fun epoch => threeOutput (threeUpdate^[epoch] 0)) atTop (𝓝 0) := by
  have starts : windowMinimum threeLoss threeUpdate 1 0 ≤ 1 :=
    le_trans (windowAtMost threeLoss threeUpdate 0 (offset := 0) (by decide))
      (by norm_num [threeLoss])
  apply compactLagLimit (lag := 1)
    (windowContinuous continuous_of_discreteTopology continuous_of_discreteTopology 1)
    continuous_of_discreteTopology continuous_of_discreteTopology starts
    (windowAntitone threeProgress starts)
  intro state below equal
  exact threeFixed _ (windowEquality threeProgress below equal)

example : Tendsto (fun epoch => threeOutput (threeUpdate^[epoch] 0)) atTop (𝓝 0) :=
  compactWindowStationarity continuous_of_discreteTopology continuous_of_discreteTopology
    continuous_of_discreteTopology threeFixed (by norm_num [threeLoss]) threeProgress

end

end Transformer.Rotate90.CapriNanoVersionTwo
