module

public import Transformer.Rotate90.CapriNanoVersionTwo.CompactDescent
public import Mathlib.Analysis.Normed.Group.Continuity

/-!
# A uniform cost for a failure at the last state of a window

Source: `experiments/capri_nano/compact_descent.md`, "How can a deadline
enter?". A strict decrease somewhere in a bounded window leads to a
uniform cost for a failed last state, provided every fixed point below
the ceiling has strictly positive margin. The quantitative deadline uses
an explicit lower bound on the cost. Positivity alone gives no number.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {State : Type*} [TopologicalSpace State] [CompactSpace State]
variable {loss margin : State → ℝ} {update : State → State} {lag : ℕ} {ceiling : ℝ}

/-- When every low-loss fixed point is strictly correct, a failed last
state forces a uniform positive drop between adjacent window minima.
Compactness gives existence, with no prescribed lower bound. -/
theorem windowFailureGap
    (lossContinuous : Continuous loss) (updateContinuous : Continuous update)
    (marginContinuous : Continuous margin)
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state)
    (correct : ∀ state, loss state ≤ ceiling → update state = state → 0 < margin state) :
    ∃ gain : ℝ, 0 < gain ∧ ∀ state, windowMinimum loss update lag state ≤ ceiling →
      margin (update^[lag] state) ≤ 0 →
      gain ≤ windowMinimum loss update lag state -
        windowMinimum loss update lag (update^[lag + 1] state) := by
  let window := windowMinimum loss update lag
  let cost := fun state => window state - window (update^[lag + 1] state)
  let bad := {state | window state ≤ ceiling} ∩ {state | margin (update^[lag] state) ≤ 0}
  have continuousWindow : Continuous window := windowContinuous lossContinuous updateContinuous lag
  have closed : IsClosed bad :=
    (isClosed_le continuousWindow continuous_const).inter
      (isClosed_le (marginContinuous.comp (updateContinuous.iterate lag)) continuous_const)
  by_cases inhabited : bad.Nonempty
  · have continuousCost : Continuous cost :=
      continuousWindow.sub (continuousWindow.comp (updateContinuous.iterate (lag + 1)))
    obtain ⟨point, member, least⟩ := closed.isCompact.exists_isMinOn inhabited continuousCost.continuousOn
    refine ⟨cost point, ?_, fun state below failed => isMinOn_iff.mp least state ⟨below, failed⟩⟩
    have trend := windowAntitone progress (state := point) member.1
    by_contra missing
    have later : window (update^[lag + 1] point) ≤ window point := trend (Nat.zero_le _)
    have equal : window (update^[lag + 1] point) = window point := by
      unfold cost at missing
      linarith only [later, missing]
    have fixed := windowEquality progress member.1 equal
    obtain ⟨offset, _, attains⟩ := windowAttained loss update lag (update^[lag] point)
    rw [Function.iterate_fixed fixed] at attains
    have below : loss (update^[lag] point) ≤ ceiling := by
      rw [← attains]
      exact le_trans (trend (Nat.zero_le lag)) member.1
    exact not_lt_of_ge member.2 (correct _ below fixed)
  · exact ⟨1, by norm_num, fun state below failed => (inhabited ⟨state, below, failed⟩).elim⟩

variable {Output : Type*} [PseudoMetricSpace Output] [Zero Output]
  [FirstCountableTopology State] {gradient : State → Output}

/-- Both endpoints of the compact descent criterion. If every sampled
last state fails up to the inclusive deadline, the windows spend more
than the initial energy above its lower bound. The continued trajectory
is stationary in the limit independently of this finite cost estimate. -/
theorem windowSolution
    (lossContinuous : Continuous loss) (updateContinuous : Continuous update)
    (gradientContinuous : Continuous gradient)
    (fixed : ∀ state, update state = state → gradient state = 0)
    {initial : State} (starts : loss initial ≤ ceiling)
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state)
    {count deadline : ℕ} (fits : count * (lag + 1) ≤ deadline + 1)
    {lower gain : ℝ} (bounded : ∀ state, lower ≤ loss state)
    (expense : ∀ state, windowMinimum loss update lag state ≤ ceiling →
      margin (update^[lag] state) ≤ 0 →
      gain ≤ windowMinimum loss update lag state -
        windowMinimum loss update lag (update^[lag + 1] state))
    (budget : windowMinimum loss update lag initial - lower < count * gain) :
    (∃ epoch ≤ deadline, 0 < margin (update^[epoch] initial)) ∧
      Tendsto (fun epoch => gradient (update^[epoch] initial)) atTop (𝓝 0) := by
  refine ⟨?_, compactWindowStationarity lossContinuous updateContinuous gradientContinuous
    fixed starts progress⟩
  let window := windowMinimum loss update lag
  have begins : window initial ≤ ceiling :=
    le_trans (windowAtMost loss update initial (Nat.zero_le lag)) starts
  have trend := windowAntitone progress begins
  by_contra missing
  have spent : ∀ batches ≤ count, (batches : ℝ) * gain +
      window (update^[batches * (lag + 1)] initial) ≤ window initial := by
    intro batches
    induction batches with
    | zero => intro; simp
    | succ prior inductionHypothesis =>
      intro within
      let start := prior * (lag + 1)
      have inside : start + lag ≤ deadline := by
        have duration := le_trans (Nat.mul_le_mul_right (lag + 1) within) fits
        rw [Nat.succ_mul] at duration
        unfold start
        omega
      have failed : margin (update^[lag] (update^[start] initial)) ≤ 0 := by
        rw [← Function.iterate_add_apply, Nat.add_comm]
        exact le_of_not_gt (fun solved => missing ⟨_, inside, solved⟩)
      have below : window (update^[start] initial) ≤ ceiling :=
        le_trans (trend (Nat.zero_le start)) begins
      have paid := expense _ below failed
      have previous := inductionHypothesis (by omega)
      rw [Nat.cast_succ, Nat.succ_mul, Nat.add_comm (prior * (lag + 1)), Function.iterate_add_apply]
      change gain ≤ window (update^[start] initial) - window (update^[lag + 1] (update^[start] initial))
        at paid
      unfold start at paid
      linarith only [paid, previous]
  obtain ⟨offset, _, attains⟩ := windowAttained loss update lag (update^[count * (lag + 1)] initial)
  have total := spent count (Nat.le_refl count)
  unfold window at total
  rw [attains] at total
  linarith only [budget, total, bounded (update^[offset] (update^[count * (lag + 1)] initial))]

section

local instance : TopologicalSpace (Fin 3) := ⊥
local instance : DiscreteTopology (Fin 3) := ⟨rfl⟩

private noncomputable def threeMargin (state : Fin 3) : ℝ := if state = 2 then 1 else -1

example := windowFailureGap continuous_of_discreteTopology continuous_of_discreteTopology
  (continuous_of_discreteTopology (f := threeMargin)) threeProgress (by
    intro state _ fixed
    fin_cases state
    · norm_num [threeUpdate] at fixed
    · norm_num [threeUpdate] at fixed
    · norm_num [threeMargin])

/-- Two windows of length two cover the three-state example through
epoch three. The first window ends with a failure and costs one unit. -/
example : (∃ epoch ≤ 3, 0 < threeMargin (threeUpdate^[epoch] 0)) ∧
    Tendsto (fun epoch => threeLoss (threeUpdate^[epoch] 0)) atTop (𝓝 0) := by
  have first : windowMinimum threeLoss threeUpdate 1 0 = 1 := by
    have upper := windowAtMost threeLoss threeUpdate 0 (offset := 0) (lag := 1) (by decide)
    obtain ⟨offset, within, attains⟩ := windowAttained threeLoss threeUpdate 1 0
    have split : offset = 0 ∨ offset = 1 := by omega
    rcases split with rfl | rfl
    · exact attains.trans (by norm_num [threeLoss])
    · norm_num [threeLoss, threeUpdate] at upper attains
      linarith
  have last : windowMinimum threeLoss threeUpdate 1 2 = 0 := by
    obtain ⟨offset, _, attains⟩ := windowAttained threeLoss threeUpdate 1 2
    rw [attains, Function.iterate_fixed (show threeUpdate 2 = 2 by decide)]
    norm_num [threeLoss]
  refine windowSolution (lag := 1) (count := 2) (lower := 0) (gain := 1)
    continuous_of_discreteTopology continuous_of_discreteTopology continuous_of_discreteTopology
    ?_ (by norm_num [threeLoss]) threeProgress ?_ ?_ ?_ ?_
  · intro state fixed
    fin_cases state
    · norm_num [threeUpdate] at fixed
    · norm_num [threeUpdate] at fixed
    · norm_num [threeLoss]
  · decide
  · intro state
    fin_cases state <;> norm_num [threeLoss]
  · intro state _ failed
    fin_cases state
    · change 1 ≤ windowMinimum threeLoss threeUpdate 1 0 - windowMinimum threeLoss threeUpdate 1 2
      rw [first, last]
      norm_num
    · norm_num [threeMargin, threeUpdate] at failed
    · norm_num [threeMargin, threeUpdate] at failed
  · rw [first]
    norm_num

end

end Transformer.Rotate90.CapriNanoVersionTwo
