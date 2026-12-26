module

public import Transformer.TwoBases.Standstill.Mode
public import Transformer.TwoBases.Standstill.Ray
public import Transformer.TwoBases.Standstill.Standing

/-!
# The time to leave the standstill, from both sides

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
network of `Network`, along the ways out of `Mode`.

* `networkLoss_outMode`: along such a way the loss is `442320 - √97 · x ^ 6 + x ^ 12 / 2`, so its
  sixth derivative at the standstill is `-720 · √97` (`iteratedDeriv_networkLoss_outMode`). It is
  not a minimum, and the sixth order is reached.
* `network_leaves`: gradient flow of all weights from units of the mean size `start` along a mode
  reaches the size `finish` after a time between `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · √97)` and
  `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · (√97 - finish ^ 6))`.

For a small start the time is `1 / (4 · √97 · start ^ 4)` up to a factor near `1`: a power of the
start, and not a logarithm, because six parts have to grow together.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.SelfFound (AllWeights)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]
  {character : ZMod 96} {wave : ZMod 97}

/-- **The loss along a mode.** For each of the 95 nontrivial characters and 96 nonconstant waves it
is the same. -/
theorem networkLoss_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) (size : ℝ) : networkLoss 0 (size • outMode character wave first second) =
      442320 - √97 * size ^ 6 + 1 / 2 * size ^ 12 := by
  rw [networkLoss_eq, restLoss_ray inner_missedTable_pairScores unitTable_smul
    (inner_missedTable_outMode character_ne wave_ne first second)
    (norm_unitTable_outMode character_ne wave_ne first second), norm_sq_missedTable]
  norm_num

/-- **The sixth derivative of the loss at the standstill is not `0` along a mode.** All before it
are (`iteratedDeriv_networkLoss`). -/
theorem iteratedDeriv_networkLoss_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0)
    (first : k) (second : l) :
    iteratedDeriv 6 (fun size : ℝ => networkLoss 0 (size • outMode character wave first second)) 0 =
      -(720 * √97) := by
  rw [iteratedDeriv_networkLoss _ (by norm_num) le_rfl, ite_eq_left rfl,
    inner_missedTable_outMode character_ne wave_ne]
  ring

/-- **The time to leave the standstill, from both sides.** From `start` times a mode, gradient flow
of the units and the tables together keeps the tables at the standstill, grows along the mode, and
reaches `finish` times the mode, for each `finish` below `97 ^ (1 / 12) ≈ 1.46`, where the mode has
learned all it can. The time it takes lies between the two bounds; the lower one holds for every
start of this size (`network_time_ge`), so none is faster by more than the factor
`1 - finish ^ 6 / √97`.

The times are those of gradient flow on the squared error of all questions. The theorem does not say
that a random start turns to a mode, nor what AdamW does. -/
theorem network_leaves (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k) (second : l)
    {start finish : ℝ} (start_pos : 0 < start) (start_le : start ≤ finish)
    (below : finish ^ 6 < √97) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      IsJointFlow networkLoss duration (fun _ => (0 : PairTables))
        (fun time => path time • outMode character wave first second) ∧
      (start ^ 4)⁻¹ - (finish ^ 4)⁻¹ ≤ 4 * √97 * duration ∧
      4 * (√97 - finish ^ 6) * duration ≤ (start ^ 4)⁻¹ - (finish ^ 4)⁻¹ := by
  have long : ‖outMode character wave first second‖ ^ 2 = ((4 + 2 : ℕ) : ℝ) := by
    rw [norm_sq_outMode character_ne wave_ne]
    norm_num
  obtain ⟨path, duration, nonneg, begins, ends, flows, fast⟩ := exists_ray_power (power := 4)
    differentiable_unitTable inner_missedTable_pairScores inner_missedTable_unitTable_le
    norm_unitTable_le unitTable_smul long (inner_missedTable_outMode character_ne
    wave_ne first second)
    (norm_unitTable_outMode character_ne wave_ne first second)
    (inner_unitTable_outMode_pairScores character_ne wave_ne first second) start_pos start_le below
  have finish_pos := start_pos.trans_le start_le
  rw [← networkLoss_eq] at flows
  have mean {size : ℝ} (size_nonneg : 0 ≤ size) :
      partMean 6 (size • outMode character wave first second) = size :=
    partMean_smul (degree := 6) (by norm_num) long size_nonneg
  refine ⟨path, duration, nonneg, begins, ends, flows, ?_, by exact_mod_cast fast⟩
  exact network_time_ge flows rfl (by rw [begins, mean start_pos.le]) start_pos finish_pos
    (by rw [ends, mean finish_pos.le]) nonneg

example := networkLoss_outMode (character := 1) (wave := 1) (by decide) (by decide) (0 : Fin 2)
  (0 : Fin 3) (1 / 2)

example := iteratedDeriv_networkLoss_outMode (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3)

example := network_leaves (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3) (start := 1 / 10) (finish := 1) (by norm_num) (by norm_num)
  (by rw [one_pow]; exact Real.lt_sqrt_of_sq_lt (by norm_num))

end Transformer.TwoBases.Standstill
