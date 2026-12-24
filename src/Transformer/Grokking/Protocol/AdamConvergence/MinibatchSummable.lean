module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath
public import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# AdamW with summable rates converges for every order of the batches

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; `partialAdamW_converges`, target
T7, which has a constant rate. Let the rates be nonnegative with a finite sum `S`, and let the
direction of every update in a coordinate have an absolute value at most `size`. A step is then at
most `rate · (|decay| · |x| + size)`, so

    |x t| + 1 ≤ (|x 0| + 1) · exp ((|decay| + size) S),

the steps have a finite sum and the coordinate converges (`exists_tendsto_of_directions_le`).
Nothing is asked of the batches or of their order. The bound of the directions comes from one of two
facts.

* If `β₁² < β₂`, as for `0.9` and `0.98`, the first moment is at most a constant times the root of
  the second, by Cauchy-Schwarz, whatever the gradients are
  (`native_initialized_direction_ceiling`). Then the run converges for all fields at all, not even
  bounded or continuous ones (`exists_tendsto_of_summable_rates`). For Capri-Milli's constants
  `size < 1.7`.
* For any `β₁`, `β₂` in `[0, 1)` the direction is at most `bound / ε` when the gradients seen are at
  most `bound` (`exists_tendsto_of_summable_rates_of_bounded`).

The limit depends on the order and on the rates, and need not be critical: `MinibatchBudget`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps size : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {coordinate : ι}

/-- One step is at most `rate · (|decay| · |x| + size)`. -/
lemma abs_step_le (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (step : ℕ)
    (direction_le : |historyDirection beta1 beta2 eps (seenGradient fields path coordinate)
      (step + 1)| ≤ size) :
    |path (step + 1) coordinate - path step coordinate| ≤
      rates (step + 1) * (|decays coordinate| * |path step coordinate| + size) := by
  rw [run step coordinate, sub_sub_cancel_left, abs_neg, abs_mul,
    abs_of_nonneg (rates_nonneg (step + 1)), ← abs_mul]
  exact mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (by gcongr)) (rates_nonneg (step + 1))

/-- The sum of the rates of the first `step` updates is at most the sum of all rates. -/
lemma sum_rates_le (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates)
    (step : ℕ) : ∑ past ∈ Finset.range step, rates (past + 1) ≤ ∑' update, rates update := by
  refine le_trans ?_ (summable.sum_le_tsum (Finset.range (step + 1)) fun update _ =>
    rates_nonneg update)
  rw [Finset.sum_range_succ']
  exact le_add_of_nonneg_right (rates_nonneg 0)

/-- **The coordinate stays bounded**: `|x t| + 1 ≤ (|x 0| + 1) exp ((|decay| + size) S)`, for the
sum `S` of the rates. -/
theorem abs_path_le_of_directions_le
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates)
    (directions_le : ∀ step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) (step : ℕ) :
    |path step coordinate| + 1 ≤ (|path 0 coordinate| + 1) *
      Real.exp ((|decays coordinate| + size) * ∑' update, rates update) := by
  have size_nonneg : 0 ≤ size := (abs_nonneg _).trans (directions_le 0)
  have speed_nonneg : 0 ≤ |decays coordinate| + size := add_nonneg (abs_nonneg _) size_nonneg
  have partially : |path step coordinate| + 1 ≤ (|path 0 coordinate| + 1) *
      Real.exp ((|decays coordinate| + size) * ∑ past ∈ Finset.range step, rates (past + 1)) := by
    induction step with
    | zero => simp
    | succ step previous =>
      have moved := abs_step_le run rates_nonneg step (directions_le step)
      have grown : |path (step + 1) coordinate| + 1 ≤ (|path step coordinate| + 1) *
          (rates (step + 1) * (|decays coordinate| + size) + 1) := by
        have triangle := abs_add_le (path (step + 1) coordinate - path step coordinate)
          (path step coordinate)
        rw [sub_add_cancel] at triangle
        have rate_nonneg := rates_nonneg (step + 1)
        nlinarith [mul_nonneg rate_nonneg (abs_nonneg (decays coordinate)),
          mul_nonneg (mul_nonneg rate_nonneg size_nonneg) (abs_nonneg (path step coordinate))]
      rw [Finset.sum_range_succ, mul_add, Real.exp_add, ← mul_assoc]
      refine grown.trans (mul_le_mul previous ?_ (by positivity [rates_nonneg (step + 1)])
        (by positivity))
      rw [mul_comm (|decays coordinate| + size)]
      exact Real.add_one_le_exp _
  refine partially.trans ?_
  gcongr
  exact sum_rates_le rates_nonneg summable step

/-- **With summable rates and bounded directions the coordinate converges**, and the sum of its
steps is finite. -/
theorem exists_tendsto_of_directions_le
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates)
    (directions_le : ∀ step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) :
    Summable (fun step => |path (step + 1) coordinate - path step coordinate|) ∧
      ∃ limit, Tendsto (fun step => path step coordinate) atTop (𝓝 limit) := by
  let height := (|path 0 coordinate| + 1) *
    Real.exp ((|decays coordinate| + size) * ∑' update, rates update)
  have steps : Summable fun step => |path (step + 1) coordinate - path step coordinate| := by
    refine Summable.of_nonneg_of_le (fun _ => abs_nonneg _) (fun step => ?_)
      (((summable_nat_add_iff 1).2 summable).mul_right (|decays coordinate| * height + size))
    refine (abs_step_le run rates_nonneg step (directions_le step)).trans ?_
    have bounded : |path step coordinate| ≤ height := (le_add_of_nonneg_right zero_le_one).trans
      (abs_path_le_of_directions_le run rates_nonneg summable directions_le step)
    have rate_nonneg := rates_nonneg (step + 1)
    gcongr
  refine ⟨steps, cauchySeq_tendsto_of_complete (cauchySeq_of_summable_dist ?_)⟩
  exact (summable_congr fun step => by rw [Real.dist_eq, abs_sub_comm]).2 steps

/-- **For `β₁² < β₂` a run with summable rates converges, whatever the updates see**: any order of
the batches, any fields, any start and any decays. -/
theorem exists_tendsto_of_summable_rates (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_lt : beta2 < 1) (gap : beta1 ^ 2 < beta2) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates) :
    ∃ limit, Tendsto path atTop (𝓝 limit) := by
  choose limit converges using fun coordinate => (exists_tendsto_of_directions_le
    (coordinate := coordinate) run rates_nonneg summable fun step =>
      native_initialized_direction_ceiling beta1 beta2 eps _ (step + 1) beta1_nonneg beta1_lt
        beta2_lt gap eps_pos (Nat.succ_pos step)).2
  exact ⟨limit, tendsto_pi_nhds.2 converges⟩

/-- **For any moment decays a run with summable rates converges if the gradients that it sees are
bounded.** -/
theorem exists_tendsto_of_summable_rates_of_bounded (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates) {bound : ℝ}
    (bounded : ∀ coordinate past, |seenGradient fields path coordinate past| ≤ bound) :
    ∃ limit, Tendsto path atTop (𝓝 limit) := by
  choose limit converges using fun coordinate => (exists_tendsto_of_directions_le
    (coordinate := coordinate) run rates_nonneg summable fun step =>
      history_direction_prefix_abs_bound beta1 beta2 eps bound _ (step + 1) beta1_nonneg beta1_lt
        eps_pos (Nat.succ_pos step) fun past _ => bounded coordinate past).2
  exact ⟨limit, tendsto_pi_nhds.2 converges⟩

/-! The witnesses: the rates `1 / 2 / 2 ^ t` with Capri-Milli's `0.9`, `0.98`, `10⁻⁸` and the decay
`0.01`, on the field `x ↦ (-1) ^ t t! x²`, and on the bounded field `(-1) ^ t`. -/

example (start : Fin 2 → ℝ) (step : ℕ) := abs_path_le_of_directions_le (coordinate := 0)
  (isMinibatchPath_scheduledAdamRun (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 100) (9 / 10)
    (49 / 50) (1 / 10 ^ 8) (fun step point => (-1) ^ step • point) start)
  (fun _ => by positivity) (summable_geometric_two' 1)
  (fun step => (native_original_direction_ceiling (1 / 10 ^ 8) _ (step + 1) (by norm_num)
    (Nat.succ_pos step)).le) step

example (start : Fin 2 → ℝ) := exists_tendsto_of_directions_le (coordinate := 0)
  (isMinibatchPath_scheduledAdamRun (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 100) (9 / 10)
    (49 / 50) (1 / 10 ^ 8) (fun step point => (-1) ^ step • point) start)
  (fun _ => by positivity) (summable_geometric_two' 1)
  fun step => (native_original_direction_ceiling (1 / 10 ^ 8) _ (step + 1) (by norm_num)
    (Nat.succ_pos step)).le

example (start : Fin 2 → ℝ) := exists_tendsto_of_summable_rates (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (isMinibatchPath_scheduledAdamRun
    (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun step point coordinate => (-1) ^ step * step.factorial * point coordinate ^ 2) start)
  (fun _ => by positivity) (summable_geometric_two' 1)

example (start : Fin 2 → ℝ) := exists_tendsto_of_summable_rates_of_bounded (bound := 1)
  (by norm_num) (by norm_num) (by norm_num) (isMinibatchPath_scheduledAdamRun
    (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 100) (9 / 10) 0 (1 / 10 ^ 8)
    (fun step _ _ => (-1) ^ step) start)
  (fun _ => by positivity) (summable_geometric_two' 1) fun _ _ => by simp [seenGradient]

example (step : ℕ) := sum_rates_le (fun _ => by positivity) (summable_geometric_two' 1) step

example (start : Fin 2 → ℝ) (step : ℕ) := abs_step_le (coordinate := 0)
  (isMinibatchPath_scheduledAdamRun (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 100) (9 / 10)
    (49 / 50) (1 / 10 ^ 8) (fun step point => (-1) ^ step • point) start)
  (fun _ => by positivity) step (native_original_direction_ceiling (1 / 10 ^ 8) _ (step + 1)
    (by norm_num) (Nat.succ_pos step)).le

end Transformer.Grokking.Protocol.AdamConvergence
