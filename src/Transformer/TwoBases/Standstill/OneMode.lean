module

public import Transformer.TwoBases.Standstill.Mode
public import Transformer.TwoBases.Standstill.Ray
public import Transformer.TwoBases.Standstill.Standing

/-!
# The time in which one mode grows, from both sides

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
network of `Network`, along one mode of `Mode`: one character and one wave.

* `networkLoss_outMode`: along a mode the loss is `442320 - √97 · x ^ 6 + x ^ 12 / 2`, so its
  sixth derivative at the standstill is `-720 · √97` (`iteratedDeriv_networkLoss_outMode`). It is
  not a minimum, and the sixth order is reached.
* `networkLoss_outMode_ge`: a mode takes at most `48.5` of the 442,320, one part in 9,120. To learn
  the task takes all 9,120 modes.
* `network_mode_grows`: gradient flow of all weights from `start` times a mode reaches `finish`
  times the mode after a time between `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · √97)` and
  `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · (√97 - finish ^ 6))`.

For a small start the time is `1 / (4 · √97 · start ^ 4)` up to a factor near `1`: an inverse power
of the start, and not a logarithm, because six parts have to grow together. It is the time for one
mode to grow, and not for the loss or the number of right answers to leave the standstill. How soon
the loss can fall by a tenth, say, is bounded from below only (`network_fall_time_ge`).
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

/-- **One mode takes at most `97 / 2` of the loss of 442,320.** It takes so much at
`size ^ 6 = √97`. -/
theorem networkLoss_outMode_ge (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) (size : ℝ) :
    442320 - 97 / 2 ≤ networkLoss 0 (size • outMode character wave first second) := by
  rw [networkLoss_outMode character_ne wave_ne]
  nlinarith [sq_nonneg (√97 - size ^ 6), Real.sq_sqrt (show (0 : ℝ) ≤ 97 by norm_num)]

/-- **The sixth derivative of the loss at the standstill is not `0` along a mode.** All before it
are (`iteratedDeriv_networkLoss`). -/
theorem iteratedDeriv_networkLoss_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0)
    (first : k) (second : l) :
    iteratedDeriv 6 (fun size : ℝ => networkLoss 0 (size • outMode character wave first second)) 0 =
      -(720 * √97) := by
  rw [iteratedDeriv_networkLoss _ (by norm_num) le_rfl, ite_eq_left rfl,
    inner_missedTable_outMode character_ne wave_ne]
  ring

/-- **The time in which one mode grows, from both sides.** From `start` times a mode, gradient flow
of the units and the tables together keeps the tables at the standstill, grows along the mode, and
reaches `finish` times the mode, for each `finish` below `97 ^ (1 / 12) ≈ 1.46`, where the mode has
taken all it can of the loss (`networkLoss_outMode_ge`). The time it takes lies between the two
bounds; the lower one holds for every start of this size (`network_time_ge`), so none is faster by
more than the factor `1 - finish ^ 6 / √97`.

The times are those of gradient flow on the squared error, summed over all questions. The theorem
does not say that a random start turns to a mode, nor what AdamW does. -/
theorem network_mode_grows (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) {start finish : ℝ} (start_pos : 0 < start) (start_le : start ≤ finish)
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

example := networkLoss_outMode_ge (character := 1) (wave := 1) (by decide) (by decide) (0 : Fin 2)
  (0 : Fin 3) (1 / 2)

example := iteratedDeriv_networkLoss_outMode (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3)

example := network_mode_grows (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3) (start := 1 / 10) (finish := 1) (by norm_num) (by norm_num)
  (by rw [one_pow]; exact Real.lt_sqrt_of_sq_lt (by norm_num))

/-- A flow that satisfies the hypotheses of `network_stands_still` for a time that is not `0`: a
mode that grows from the size `1 / 10` to `1 / 5`, for which the theorem allows `21 / 100`. -/
example : ∃ (table : ℝ → PairTables) (weights : ℝ → AllWeights (Fin 1) (Fin 1)) (duration : ℝ),
    0 < duration ∧ partMean 6 (weights duration) ≤ 21 / 100 ∧
      442320 - √97 * (21 / 100) ^ 6 ≤ networkLoss (table duration) (weights duration) := by
  have root : (9 : ℝ) < √97 := Real.lt_sqrt_of_sq_lt (by norm_num)
  obtain ⟨path, duration, nonneg, begins, -, flows, low, high⟩ :=
    network_mode_grows (character := 1) (wave := 1) (by decide) (by decide) (0 : Fin 1) (0 : Fin 1)
      (start := 1 / 10) (finish := 1 / 5) (by norm_num) (by norm_num) (by linarith)
  have positive : 0 < duration := nonneg.lt_of_ne fun zero => by
    rw [← zero] at low
    norm_num at low
  refine ⟨_, _, duration, positive, network_stands_still flows rfl (start := 1 / 10) ?_
    (by norm_num) (by norm_num) ?_ nonneg⟩
  · simp only [begins]
    exact (partMean_smul (degree := 6) (by norm_num)
      (by rw [norm_sq_outMode (by decide) (by decide)]; norm_num) (by norm_num)).le
  · norm_num at high ⊢
    nlinarith

/-- The same flow satisfies the hypotheses of `network_fall_time_ge`, since in the end the loss has
fallen by more than `√97 · (19 / 100) ^ 6`, and the time that the theorem gives is not `0`. -/
example : ∃ duration : ℝ, 0 < (4 * √97) * duration ∧
    ((1 / 10 : ℝ) ^ 4)⁻¹ - ((19 / 100 : ℝ) ^ 4)⁻¹ ≤ 4 * √97 * duration := by
  have root : (9 : ℝ) < √97 := Real.lt_sqrt_of_sq_lt (by norm_num)
  have character_ne : (1 : ZMod 96) ≠ 0 := by decide
  have wave_ne : (1 : ZMod 97) ≠ 0 := by decide
  obtain ⟨path, duration, nonneg, begins, ends, flows, -, -⟩ :=
    network_mode_grows character_ne wave_ne (0 : Fin 1) (0 : Fin 1)
      (start := 1 / 10) (finish := 1 / 5) (by norm_num) (by norm_num) (by linarith)
  have least := network_fall_time_ge (start := 1 / 10) (finish := 19 / 100) flows rfl (by
      simp only [begins]
      exact (partMean_smul (degree := 6) (by norm_num)
        (by rw [norm_sq_outMode character_ne wave_ne]; norm_num) (by norm_num)).le)
    (by norm_num) (by norm_num) (by
      simp only [ends]
      rw [networkLoss_outMode character_ne wave_ne]
      norm_num
      linarith) nonneg
  refine ⟨duration, lt_of_lt_of_le ?_ least, least⟩
  norm_num

end Transformer.TwoBases.Standstill
