module

public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Data.Finset.Range
public import Mathlib.Analysis.Normed.Group.Real
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Linarith
public import Mathlib.Topology.Order.Lattice

/-!
# A finite window with no uniform payment per gradient

Source: `experiments/capri_nano/compact_descent.md`, "Sliding the window".
At any moving state with loss below a ceiling, some one of the next
`lag + 1` losses must be strictly smaller. The amount may depend arbitrarily
on the state. The minimum of the current loss and the next `lag` losses
cannot increase. Equality over `lag + 1` shifts forces a fixed point by the
end of the original window. Intermediate losses may exceed the ceiling.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {State : Type*} {loss : State → ℝ} {update : State → State} {lag : ℕ} {ceiling : ℝ}

/-- The least loss in a window containing the initial state and the next
`lag` states, as in the compact descent note. -/
noncomputable def windowMinimum (loss : State → ℝ) (update : State → State) (lag : ℕ)
    (state : State) : ℝ :=
  (Finset.range (lag + 1)).inf' (Finset.nonempty_range_iff.mpr (by omega))
    (fun offset => loss (update^[offset] state))

/-- Every included loss bounds the minimum above. -/
theorem windowAtMost (loss : State → ℝ) (update : State → State) (state : State)
    {offset : ℕ} (within : offset ≤ lag) :
    windowMinimum loss update lag state ≤ loss (update^[offset] state) := by
  exact Finset.inf'_le (fun index => loss (update^[index] state))
    (Finset.mem_range.mpr (by omega) : offset ∈ Finset.range (lag + 1))

example := windowAtMost (fun number : ℝ => number ^ 2) (fun number => number / 2) 3
  (lag := 5) (offset := 2) (by decide)

/-- A finite window has an attaining index, even when several losses tie. -/
theorem windowAttained (loss : State → ℝ) (update : State → State) (lag : ℕ) (state : State) :
    ∃ offset ≤ lag, windowMinimum loss update lag state = loss (update^[offset] state) := by
  obtain ⟨offset, within, attains⟩ := Finset.exists_mem_eq_inf'
    (Finset.nonempty_range_iff.mpr (show lag + 1 ≠ 0 by omega))
    (fun index => loss (update^[index] state))
  exact ⟨offset, Nat.lt_succ_iff.mp (Finset.mem_range.mp within), attains⟩

example := windowAttained (fun number : ℝ => number ^ 2) (fun number => number / 2) 5 3

/-- The window is continuous because it takes the minimum of a fixed
finite family of continuous functions. -/
theorem windowContinuous [TopologicalSpace State] (lossContinuous : Continuous loss)
    (updateContinuous : Continuous update) (lag : ℕ) :
    Continuous (windowMinimum loss update lag) := by
  exact Continuous.finset_inf'_apply (s := Finset.range (lag + 1))
    (f := fun index state => loss (update^[index] state))
    (Finset.nonempty_range_iff.mpr (by omega))
    (fun index _ => lossContinuous.comp (updateContinuous.iterate index))

example := windowContinuous (continuous_const (y := (1 : ℝ)))
  (continuous_const (y := (0 : ℝ))) 3

/-- Sliding by one discards only the first loss. If that loss attains
the minimum, strict improvement or a fixed point replaces it. -/
theorem windowShift
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state)
    {state : State} (initial : windowMinimum loss update lag state ≤ ceiling) :
    windowMinimum loss update lag (update state) ≤ windowMinimum loss update lag state := by
  obtain ⟨offset, within, attains⟩ := windowAttained loss update lag state
  cases offset with
  | zero =>
    rw [Function.iterate_zero_apply] at attains
    by_cases fixed : update state = state
    · rw [fixed]
    · obtain ⟨next, bound, smaller⟩ := progress state (by linarith) fixed
      rw [Function.iterate_succ_apply] at smaller
      exact le_trans (windowAtMost loss update (update state) bound) (by linarith)
  | succ prior =>
    rw [attains, Function.iterate_succ_apply]
    exact windowAtMost loss update (update state) (by omega)

/-- Monotonicity persists even if the raw loss leaves the sublevel.
The ceiling is imposed only on the window minimum at the start. -/
theorem windowAntitone
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state)
    {state : State} (initial : windowMinimum loss update lag state ≤ ceiling) :
    Antitone (fun epoch => windowMinimum loss update lag (update^[epoch] state)) := by
  have bounded (epoch : ℕ) : windowMinimum loss update lag (update^[epoch] state) ≤ ceiling := by
    induction epoch with
    | zero => exact initial
    | succ prior inductionHypothesis =>
      rw [Function.iterate_succ_apply']
      exact le_trans (windowShift progress inductionHypothesis) inductionHypothesis
  apply antitone_nat_of_succ_le
  intro epoch
  rw [Function.iterate_succ_apply']
  exact windowShift progress (bounded epoch)

/-- The equality case in "Sliding the window". A minimizer that moves
would force the following window strictly below the initial value. -/
theorem windowEquality
    (progress : ∀ state, loss state ≤ ceiling → update state ≠ state →
      ∃ offset ≤ lag, loss (update^[offset + 1] state) < loss state)
    {state : State} (initial : windowMinimum loss update lag state ≤ ceiling)
    (equal : windowMinimum loss update lag (update^[lag + 1] state) =
      windowMinimum loss update lag state) :
    update (update^[lag] state) = update^[lag] state := by
  obtain ⟨offset, within, attains⟩ := windowAttained loss update lag state
  have fixed : update (update^[offset] state) = update^[offset] state := by
    by_contra moving
    obtain ⟨next, bound, smaller⟩ := progress _ (by rw [← attains]; exact initial) moving
    rw [Function.iterate_succ_apply, ← Function.iterate_succ_apply' update offset] at smaller
    have decrease := lt_of_le_of_lt (windowAtMost loss update (update^[offset + 1] state) bound) smaller
    have later := windowAntitone progress initial (Nat.succ_le_succ within)
    change windowMinimum loss update lag (update^[lag + 1] state) ≤
      windowMinimum loss update lag (update^[offset + 1] state) at later
    linarith only [decrease, later, equal, attains]
  have reached : update^[lag] state = update^[offset] state := by
    have constant := Function.iterate_fixed fixed (lag - offset)
    rw [← Function.iterate_add_apply, Nat.sub_add_cancel within] at constant
    exact constant
  rw [reached, fixed]

/-! A loss sequence beginning 1, 2, 0, 0. It increases first, so the
lag of one is needed. The terminal state is fixed. -/

/-- Advance to the next state or stay at state two in the three-state example. -/
def threeUpdate (state : Fin 3) : Fin 3 := if state = 0 then 1 else 2

/-- A loss that initially increases in the three-state example. -/
noncomputable def threeLoss (state : Fin 3) : ℝ :=
  if state = 0 then 1 else if state = 1 then 2 else 0

/-- In the three-state example a loss of at most one needs at most
two updates for strict improvement unless the state is fixed. -/
theorem threeProgress : ∀ state, threeLoss state ≤ 1 → threeUpdate state ≠ state →
    ∃ offset ≤ 1, threeLoss (threeUpdate^[offset + 1] state) < threeLoss state := by
  intro state below moving
  fin_cases state
  · exact ⟨1, by decide, by norm_num [Function.iterate_succ_apply, threeUpdate, threeLoss]⟩
  · norm_num [threeLoss] at below
  · norm_num [threeUpdate] at moving

private theorem threeInitial : windowMinimum threeLoss threeUpdate 1 0 ≤ 1 :=
  le_trans (windowAtMost threeLoss threeUpdate 0 (offset := 0) (by decide))
    (by norm_num [threeLoss])

example := threeProgress 0 (by norm_num [threeLoss]) (by decide)

example := windowShift threeProgress threeInitial
example := windowAntitone threeProgress threeInitial
example := windowEquality threeProgress (state := 2)
  (le_trans (windowAtMost threeLoss threeUpdate 2 (offset := 0) (by decide))
    (by norm_num [threeLoss]))
  (by rw [Function.iterate_fixed (show threeUpdate 2 = 2 by decide)])

end Transformer.Rotate90.CapriNanoVersionTwo
