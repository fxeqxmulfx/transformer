module

public import Transformer.CapriMilli.Wide.JointBasin

/-!
# A much wider Capri-Milli, all weights trained together: a basin with memory

The basin of `JointBasin.lean` for updates that use a running mean of the gradients, as AdamW does.
Let `memory` bound the running mean and `size` be the norm of the decayed weights. While the run is
in a ball around the center, an update with the rate `r` obeys

`memory' ≤ keep memory + leak size`, `size' ≤ (1 - r decay) size + r gain memory'`,
`‖step‖ ≤ r decay size + r gain memory'`.

* At a constant rate and for a small `leak` the sum `size + weight memory` with the weight
  `2 r gain / (1 - keep)` never grows, and the step is at most three times what it loses
  (`memory_step_le`).
* Before that, while the rate still warms up, the distance to the center plus the memory grows by at
  most the factor `growth` at each update (`warm_step_le`).

`JointMemoryRun.lean` draws the conclusion for a whole run.

Source: a direct estimate, made here; the shape of the update is that of `adamw` in
`experiments/capri_milli_v2/capri_milli_v2.cu`.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

/-- The weight of the memory in the size that shrinks. -/
noncomputable def memoryWeight (gain keep : ℝ) : ℝ := 2 * gain / (1 - keep)

theorem memoryWeight_nonneg {gain keep : ℝ} (gain_nonneg : 0 ≤ gain) (keep_lt : keep < 1) :
    0 ≤ memoryWeight gain keep :=
  div_nonneg (by positivity) (sub_pos.2 keep_lt).le

/-- **One update with memory** at the full rate. -/
theorem memory_step_le {pull gain keep leak size next_size memory next_memory length : ℝ}
    (gain_nonneg : 0 ≤ gain) (keep_lt : keep < 1)
    (size_nonneg : 0 ≤ size) (memory_nonneg : 0 ≤ memory) (leak_nonneg : 0 ≤ leak)
    (leak_le : (gain + memoryWeight gain keep) * leak ≤ pull / 2)
    (memory_le : next_memory ≤ keep * memory + leak * size)
    (size_le : next_size ≤ (1 - pull) * size + gain * next_memory)
    (length_le : length ≤ pull * size + gain * next_memory) :
    pull / 2 * size ≤ (size + memoryWeight gain keep * memory) -
        (next_size + memoryWeight gain keep * next_memory) ∧
      length ≤ 3 * ((size + memoryWeight gain keep * memory) -
        (next_size + memoryWeight gain keep * next_memory)) := by
  set weight := memoryWeight gain keep with weight_eq
  have weight_nonneg : 0 ≤ weight := memoryWeight_nonneg gain_nonneg keep_lt
  have balance : weight * (1 - keep) = 2 * gain := by
    rw [weight_eq, memoryWeight, div_mul_cancel₀ _ (sub_pos.2 keep_lt).ne']
  have leaked := mul_le_mul_of_nonneg_right leak_le size_nonneg
  have remembered := mul_le_mul_of_nonneg_left memory_le (add_nonneg gain_nonneg weight_nonneg)
  have half : gain * memory ≤ weight * memory - (gain + weight) * keep * memory := by
    have identity : weight * memory - (gain + weight) * keep * memory - gain * memory =
        gain * (1 - keep) * memory := by
      linear_combination memory * balance
    have := mul_nonneg (mul_nonneg gain_nonneg (sub_pos.2 keep_lt).le) memory_nonneg
    linarith
  have loss : pull / 2 * size + gain * memory ≤ (size + weight * memory) -
      (next_size + weight * next_memory) := by
    nlinarith
  have memory_part := mul_nonneg gain_nonneg memory_nonneg
  refine ⟨by linarith, length_le.trans ?_⟩
  have kept : gain * keep * memory ≤ gain * memory := by nlinarith
  have spilled : gain * leak * size ≤ pull / 2 * size := by
    nlinarith [mul_nonneg (mul_nonneg weight_nonneg leak_nonneg) size_nonneg]
  nlinarith [mul_le_mul_of_nonneg_left memory_le gain_nonneg]

/-- How much a start may be enlarged by the run: `growth ^ warm` during `warm` updates of warmup,
and then the factor of the steps at the full rate. -/
noncomputable def memoryShare (top keep : ℝ) (warm : ℕ) : ℝ :=
  (4 + 3 * memoryWeight top keep) * (3 + top) ^ warm

theorem memoryShare_pos {top keep : ℝ} (top_nonneg : 0 ≤ top) (keep_lt : keep < 1) (warm : ℕ) :
    0 < memoryShare top keep warm := by
  have := memoryWeight_nonneg top_nonneg keep_lt
  unfold memoryShare
  positivity

/-- **One update during the warmup** enlarges the distance to the center plus the memory by at most
the factor `3 + top`, where `top` bounds the rate times the gain. -/
theorem warm_step_le {pull gain keep leak top size away next_away memory next_memory length : ℝ}
    (pull_le : pull ≤ 1) (gain_nonneg : 0 ≤ gain) (gain_le : gain ≤ top) (keep_le : keep ≤ 1)
    (leak_le : leak ≤ 1) (size_nonneg : 0 ≤ size) (size_le : size ≤ away)
    (memory_nonneg : 0 ≤ memory) (memory_le : next_memory ≤ keep * memory + leak * size)
    (length_le : length ≤ pull * size + gain * next_memory) (away_le : next_away ≤ away + length) :
    next_away + next_memory ≤ (3 + top) * (away + memory) := by
  have next_le : next_memory ≤ away + memory := by
    have first := mul_le_mul_of_nonneg_right keep_le memory_nonneg
    have second := mul_le_mul_of_nonneg_right leak_le size_nonneg
    linarith
  have pulled := mul_le_mul_of_nonneg_right pull_le size_nonneg
  have both : 0 ≤ away + memory := by linarith
  have gained : gain * next_memory ≤ top * (away + memory) :=
    (mul_le_mul_of_nonneg_left next_le gain_nonneg).trans (mul_le_mul_of_nonneg_right gain_le both)
  linarith

/-! The witnesses: numbers. -/

example := memory_step_le (pull := 1) (gain := 1) (keep := 0) (leak := 0) (size := 1)
  (next_size := 0) (memory := 0) (next_memory := 0) (length := 1) zero_le_one one_pos zero_le_one
  le_rfl le_rfl (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := warm_step_le (pull := 0) (gain := 1) (keep := 0) (leak := 1) (top := 1) (size := 1)
  (away := 1) (next_away := 2) (memory := 0) (next_memory := 1) (length := 1) zero_le_one
  zero_le_one le_rfl zero_le_one le_rfl zero_le_one le_rfl le_rfl (by norm_num) (by norm_num)
  (by norm_num)

example := memoryWeight_nonneg (gain := 1) (keep := 0) zero_le_one one_pos

example := memoryShare_pos (top := 1) (keep := 0) zero_le_one one_pos 10

end Transformer.CapriMilli.Wide
