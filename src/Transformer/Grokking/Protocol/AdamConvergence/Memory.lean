module

public import Mathlib.Topology.MetricSpace.Basic
public import Mathlib.Topology.Instances.Real.Lemmas
public import Mathlib.Tactic

/-!
# The geometrically weighted memory of the past steps of a path

The bias-corrected moments of AdamW are averages of the gradients along the path with weights
`β ^ age`. Their distance to the gradient at the present point is at most a constant times the
steps made since, each weighted by a power of its age. `geometricMemory ratio path` is that
weighted sum, given by the recursion `memory (t + 1) = ratio · (memory t + ‖step t‖)` from `0`:

* it is `Σ_{s < t} ratio ^ (t - s) · dist (path (s + 1)) (path s)` (`geometricMemory_eq_sum`);
* steps of length at most `size` leave a memory of at most `size / (1 - ratio)`
  (`geometricMemory_le`).

The two facts are used for the moment errors of openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step`, in `Transformer.Grokking.Protocol.AdamConvergence.Interface`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {space : Type*} [PseudoMetricSpace space] {ratio : ℝ}

/-- The steps of a path so far, each weighted by `ratio` to the power of its age:
`memory 0 = 0` and `memory (t + 1) = ratio · (memory t + dist (path (t + 1)) (path t))`. -/
noncomputable def geometricMemory (ratio : ℝ) (path : ℕ → space) : ℕ → ℝ
  | 0 => 0
  | step + 1 => ratio * (geometricMemory ratio path step + dist (path (step + 1)) (path step))

lemma geometricMemory_nonneg (ratio_nonneg : 0 ≤ ratio) (path : ℕ → space) (step : ℕ) :
    0 ≤ geometricMemory ratio path step := by
  induction step with
  | zero => exact le_rfl
  | succ step previous => exact mul_nonneg ratio_nonneg (add_nonneg previous dist_nonneg)

/-- A larger ratio remembers more. -/
lemma geometricMemory_mono {smaller : ℝ} (smaller_nonneg : 0 ≤ smaller) (le_ratio : smaller ≤ ratio)
    (path : ℕ → space) (step : ℕ) :
    geometricMemory smaller path step ≤ geometricMemory ratio path step := by
  induction step with
  | zero => exact le_rfl
  | succ step previous =>
    exact mul_le_mul le_ratio (add_le_add_left previous _)
      (add_nonneg (geometricMemory_nonneg smaller_nonneg path step) dist_nonneg)
      (smaller_nonneg.trans le_ratio)

/-- **The memory is the weighted sum of the past steps.** -/
theorem geometricMemory_eq_sum (ratio : ℝ) (path : ℕ → space) (step : ℕ) :
    geometricMemory ratio path step = ∑ past ∈ Finset.range step,
      ratio ^ (step - past) * dist (path (past + 1)) (path past) := by
  induction step with
  | zero => simp [geometricMemory]
  | succ step previous =>
    rw [geometricMemory, previous, Finset.sum_range_succ, mul_add, Finset.mul_sum,
      Nat.add_sub_cancel_left, pow_one]
    refine congrArg (· + _) (Finset.sum_congr rfl fun past member => ?_)
    rw [Nat.succ_sub (Finset.mem_range.1 member).le, pow_succ']
    ring

/-- **The memory of short steps is small**: steps of length at most `size` leave a memory of at
most `size / (1 - ratio)`. -/
theorem geometricMemory_le (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1) {path : ℕ → space}
    {size : ℝ} (size_nonneg : 0 ≤ size) {step : ℕ}
    (short : ∀ past < step, dist (path (past + 1)) (path past) ≤ size) :
    geometricMemory ratio path step ≤ size / (1 - ratio) := by
  have room : 0 < 1 - ratio := by linarith
  induction step with
  | zero => exact div_nonneg size_nonneg room.le
  | succ step previous =>
    have shorter := previous fun past before => short past (before.trans (Nat.lt_succ_self step))
    have last := short step (Nat.lt_succ_self step)
    rw [le_div_iff₀ room] at shorter ⊢
    rw [geometricMemory]
    nlinarith [mul_le_mul_of_nonneg_left shorter ratio_nonneg,
      mul_le_mul_of_nonneg_left last (mul_nonneg ratio_nonneg room.le),
      mul_nonneg size_nonneg (sq_nonneg (1 - ratio))]

/-! The witnesses: the path `0, 1, 2, …` with the ratio `1/2`. Its steps have length `1`. -/

example (step : ℕ) := geometricMemory_nonneg (ratio := 1 / 2) (by norm_num)
  (fun step : ℕ => (step : ℝ)) step

example (step : ℕ) := geometricMemory_mono (smaller := 1 / 4) (ratio := 1 / 2) (by norm_num)
  (by norm_num) (fun step : ℕ => (step : ℝ)) step

example (step : ℕ) : geometricMemory (1 / 2) (fun step : ℕ => (step : ℝ)) step ≤
    1 / (1 - 1 / 2) :=
  geometricMemory_le (by norm_num) (by norm_num) zero_le_one fun past _ => by
    simp

end Transformer.Grokking.Protocol.AdamConvergence
