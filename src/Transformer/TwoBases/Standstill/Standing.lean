module

public import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
public import Transformer.TwoBases.Standstill.Floor
public import Transformer.TwoBases.Standstill.Network

/-!
# A network that knows all but the quotient stands still, from every start

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
network of `Network`: two layers of product units beside tables of any two of the numbers.

* `iteratedDeriv_networkLoss`: at the standstill, along every direction of the units, the first
  derivative of the loss that is not `0` is the sixth at the earliest: one order for each part that
  a way through the network multiplies. `networkLoss_ge` says it without derivatives, for all
  curves.
* `network_stands_still`, `network_time_ge`: from units of the mean size `start`, whatever they are,
  it takes at least the time `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · √97)` until they have the size
  `finish`. Up to then the loss is at least `442320 - √97 · finish ^ 6`.
* `lt_taskLoss_add_units`: the same flatness for the cross-entropy of training.

`Leave` shows that both bounds of the squared error are reached.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.SelfFound (AllWeights jointScores)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The standstill is flat to the sixth order.** Whatever the tables say, units of the mean size
`x` lower the loss by at most `√97 · x ^ 6` below the 442,320 of the standstill. The widths of the
layers do not matter. -/
theorem networkLoss_ge (table : PairTables) (weights : AllWeights k l) :
    442320 - √97 * partMean 6 weights ^ 6 ≤ networkLoss table weights := by
  have flat := restLoss_ge (degree := 6) inner_missedTable_pairScores inner_missedTable_unitTable_le
    table weights
  rw [norm_sq_missedTable] at flat
  rw [networkLoss_eq]
  linarith

/-- At the standstill the loss is 442,320. -/
theorem networkLoss_zero : networkLoss 0 (0 : AllWeights k l) = 442320 := by
  have nothing : unitTable (0 : AllWeights k l) = 0 := by
    simpa using unitTable_smul 0 (0 : AllWeights k l)
  rw [networkLoss_eq, restLoss, nothing, map_zero, add_zero, zero_sub, norm_neg,
    norm_sq_missedTable]
  norm_num

/-- **The order of the standstill.** Along every direction of the units, with the tables held, the
derivatives of the loss of the orders 1 to 5 are `0`, and the sixth is `-720` times the signal that
the direction holds. So there is no slope and no curvature to follow, in whatever proportion the
parts move. -/
theorem iteratedDeriv_networkLoss (weights : AllWeights k l) {order : ℕ} (order_pos : 0 < order)
    (order_le : order ≤ 6) :
    iteratedDeriv order (fun size : ℝ => networkLoss 0 (size • weights)) 0 =
      if order = 6 then -720 * ⟪missedTable, unitTable weights⟫_ℝ else 0 := by
  have curve : (fun size : ℝ => networkLoss 0 (size • weights)) = fun size : ℝ => 442320 +
      ((1 / 2 * ‖unitTable weights‖ ^ 2) * size ^ 12 +
        (-⟪missedTable, unitTable weights⟫_ℝ) * size ^ 6) := by
    funext size
    rw [networkLoss_eq, restLoss_eq inner_missedTable_pairScores, map_zero, zero_add,
      unitTable_smul, norm_smul, inner_smul_right, norm_sq_missedTable, Real.norm_eq_abs, mul_pow,
      sq_abs]
    ring
  rw [curve, iteratedDeriv_const_add order_pos, iteratedDeriv_fun_add (by fun_prop) (by fun_prop),
    iteratedDeriv_const_mul_field, iteratedDeriv_const_mul_field, iteratedDeriv_fun_pow_zero,
    iteratedDeriv_fun_pow_zero, ite_eq_right (by omega : order ≠ 12)]
  split_ifs
  · norm_num [Nat.factorial]
    ring
  · simp

variable {duration start finish : ℝ} {table : ℝ → PairTables} {weights : ℝ → AllWeights k l}

/-- **Every start near the standstill stays there for a fourth power of its size.** Let the tables
and both layers follow the gradient flow of the loss from tables at the standstill and units of the
mean size `start` at most. Up to the time `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · √97)` the units
have at most the mean size `finish`, and the loss is at least `442320 - √97 · finish ^ 6`.

The bound holds for every start and all widths. It is for gradient flow on the squared error of all
questions, and says nothing of AdamW, whose steps do not shrink with the slope. -/
theorem network_stands_still (flows : IsJointFlow networkLoss duration table weights)
    (rests : table 0 = 0) (small : partMean 6 (weights 0) ≤ start) (start_pos : 0 < start)
    (finish_pos : 0 < finish) (early : 4 * √97 * duration ≤ (start ^ 4)⁻¹ - (finish ^ 4)⁻¹)
    (duration_nonneg : 0 ≤ duration) :
    partMean 6 (weights duration) ≤ finish ∧
      442320 - √97 * finish ^ 6 ≤ networkLoss (table duration) (weights duration) := by
  rw [networkLoss_eq] at flows ⊢
  have begins : ‖weights 0‖ ^ 2 / ((4 + 2 : ℕ) : ℝ) + ‖table 0‖ ^ 2 ≤ start ^ 2 := by
    rw [rests, norm_zero]
    simpa using (Real.sqrt_le_iff.1 small).2
  obtain ⟨size, loss⟩ := stands_still_power (power := 4) (by norm_num) differentiable_unitTable
    unitTable_smul inner_missedTable_pairScores (Real.sqrt_nonneg 97) inner_missedTable_unitTable_le
    flows start_pos finish_pos begins (by exact_mod_cast early) duration_nonneg
  refine ⟨Real.sqrt_le_iff.2 ⟨finish_pos.le, (le_add_of_nonneg_right (sq_nonneg _)).trans size⟩, ?_⟩
  rw [norm_sq_missedTable] at loss
  linarith

/-- **The least time to leave the standstill.** A flow whose units grow from the mean size `start`
at most to `finish` at least, with the tables at the standstill in the beginning, takes at least the
time `(1 / start ^ 4 - 1 / finish ^ 4) / (4 · √97)`. Halving the start makes the wait 16 times as
long. -/
theorem network_time_ge (flows : IsJointFlow networkLoss duration table weights)
    (rests : table 0 = 0) (small : partMean 6 (weights 0) ≤ start) (start_pos : 0 < start)
    (finish_pos : 0 < finish) (large : finish ≤ partMean 6 (weights duration))
    (duration_nonneg : 0 ≤ duration) :
    (start ^ 4)⁻¹ - (finish ^ 4)⁻¹ ≤ 4 * √97 * duration := by
  by_contra! early
  set rest := (start ^ 4)⁻¹ - 4 * √97 * duration with rest_eq
  have rest_gt : (finish ^ 4)⁻¹ < rest := by linarith
  have rest_pos : 0 < rest := (inv_pos.2 (pow_pos finish_pos 4)).trans rest_gt
  have fourth : √√rest⁻¹ ^ 4 = rest⁻¹ := by
    rw [show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt (Real.sqrt_nonneg _),
      Real.sq_sqrt (inv_pos.2 rest_pos).le]
  have between := (network_stands_still flows rests small start_pos
    (Real.sqrt_pos.2 (Real.sqrt_pos.2 (inv_pos.2 rest_pos)))
      (by rw [fourth, inv_inv, rest_eq]; linarith) duration_nonneg).1
  have power := pow_le_pow_left₀ finish_pos.le (large.trans between) 4
  rw [fourth, le_inv_comm₀ (pow_pos finish_pos 4) rest_pos] at power
  exact power.not_gt rest_gt

/-- **The cross-entropy of training is as flat.** Let the scores be those of any function that does
not use `a`, `b` and `c` together, plus the real parts of the scores of the two layers, whose
weights have the mean size `x`. Then the mean cross-entropy over all questions is above
`96 / 97 · log 96 - √97 · x ^ 6 / 903264`. This bounds the loss and not the time: in cross-entropy
the other parts of the network move the units too. -/
theorem lt_taskLoss_add_units {scores : Question → ZMod 97 → ℝ} (lacks : LacksQuotient scores)
    (weights : AllWeights k l) :
    96 / 97 * Real.log 96 - √97 * partMean 6 weights ^ 6 / 903264 <
      taskLoss fun question candidate =>
        scores question candidate + (jointScores weights question candidate).re := by
  have total : signal (fun question candidate =>
      scores question candidate + (jointScores weights question candidate).re) =
        ⟪missedTable, unitTable weights⟫_ℝ := by
    have parts : signal (fun question candidate =>
        scores question candidate + (jointScores weights question candidate).re) = signal scores +
          signal fun question candidate => (jointScores weights question candidate).re := by
      simp only [signal, mul_add, sum_add_distrib]
    rw [parts, signal_eq_zero lacks, zero_add, inner_missedTable]
    simp [signal, unitTable, Complex.re_sum]
  rw [taskLoss_eq, total]
  have held := inner_missedTable_unitTable_le weights
  have above := floor_lt_guessLoss fun question candidate =>
    scores question candidate + (jointScores weights question candidate).re
  have scaled := div_le_div_of_nonneg_right held (by norm_num : (0 : ℝ) ≤ 903264)
  linarith

example (weights : AllWeights (Fin 2) (Fin 3)) :=
  lt_taskLoss_add_units (lacksQuotient_levelScores 8) weights

end Transformer.TwoBases.Standstill
