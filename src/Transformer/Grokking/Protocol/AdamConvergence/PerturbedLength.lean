module

public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedEnergy
public import Mathlib.Analysis.MeanInequalitiesPow

/-!
# Finite length from a Łojasiewicz inequality with a memory

Write `value` for the corrected energy `energy + weight · memory²` above its limit. Near a limit
point the Łojasiewicz inequality bounds `|energy gap| ^ exponent` by a multiple of
`length + memory`. For an exponent in `[1/2, 1]` and a memory at most `1` the squared memory obeys
the same bound, `(memory²) ^ exponent ≤ memory`, so `value ^ exponent` does too
(`correctedGap_rpow_le`). The exponent `1/2` is the least for which this holds.

If moreover `value` falls by `margin · (length² + memory²)`, the concavity of
`v ↦ v ^ (1 - exponent)` bounds `length` by a multiple of the drop of `value ^ (1 - exponent)`
(`length_le_drop_rpow`). A path in a metric space whose steps from inside a ball are bounded by the
drops of a nonnegative sequence, and which starts close to the center, stays in the ball and is a
Cauchy sequence (`mem_ball_of_dist_le_drop`, `cauchySeq_of_dist_le_drop`).

This is Łojasiewicz's argument in the form of Absil, Mahony and Andrews, SIAM J. Optim. 16
(2005), Theorem 3.2, with the memory added. It is used for the convergence of full-batch
AdamW (`tendsto_of_perturbed_descent`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric

/-- **The Łojasiewicz bound for the corrected energy**: with `gap` the energy above its limit and
`0 ≤ gap + weight · memory²`, a bound `|gap| ^ exponent ≤ constant · (length + memory)` gives
`(gap + weight · memory²) ^ exponent ≤ (constant + weight ^ exponent) · (length + memory)` for
`memory ≤ 1` and an exponent in `[1/2, 1]`. -/
theorem correctedGap_rpow_le {gap weight memory length constant exponent : ℝ}
    (half_le : 1 / 2 ≤ exponent) (le_one : exponent ≤ 1) (weight_nonneg : 0 ≤ weight)
    (length_nonneg : 0 ≤ length) (memory_nonneg : 0 ≤ memory) (memory_le : memory ≤ 1)
    (value_nonneg : 0 ≤ gap + weight * memory ^ 2)
    (bound : |gap| ^ exponent ≤ constant * (length + memory)) :
    (gap + weight * memory ^ 2) ^ exponent ≤
      (constant + weight ^ exponent) * (length + memory) := by
  have exponent_nonneg : 0 ≤ exponent := by linarith
  have square_nonneg : 0 ≤ weight * memory ^ 2 := by positivity
  have memory_part : (weight * memory ^ 2) ^ exponent ≤ weight ^ exponent * memory := by
    rw [Real.mul_rpow weight_nonneg (sq_nonneg _), ← Real.rpow_natCast memory 2,
      ← Real.rpow_mul memory_nonneg]
    refine mul_le_mul_of_nonneg_left ?_ (Real.rpow_nonneg weight_nonneg _)
    exact Real.rpow_le_self_of_le_one memory_nonneg memory_le (by push_cast; linarith)
  calc (gap + weight * memory ^ 2) ^ exponent
      ≤ (|gap| + weight * memory ^ 2) ^ exponent :=
        Real.rpow_le_rpow value_nonneg (by linarith [le_abs_self gap]) exponent_nonneg
    _ ≤ |gap| ^ exponent + (weight * memory ^ 2) ^ exponent :=
        Real.rpow_add_le_add_rpow (abs_nonneg _) square_nonneg exponent_nonneg le_one
    _ ≤ (constant + weight ^ exponent) * (length + memory) := by
        nlinarith [mul_nonneg (Real.rpow_nonneg weight_nonneg exponent) length_nonneg]

/-- **A step is bounded by a drop of a power**: if `value` falls by at least
`margin · (length² + memory²)` and `value ^ exponent ≤ constant · (length + memory)`, then
`length ≤ 2 constant / (margin (1 - exponent)) · (value ^ (1 - exponent) - next ^ (1 - exponent))`.
The concavity of the power gives
`(1 - exponent) · drop ≤ value ^ exponent · (difference of the powers)`, and
`drop ≥ margin / 2 · (length + memory)²`. -/
theorem length_le_drop_rpow {value nextValue length memory margin constant exponent : ℝ}
    (margin_pos : 0 < margin) (constant_nonneg : 0 ≤ constant) (exponent_nonneg : 0 ≤ exponent)
    (exponent_lt : exponent < 1) (length_nonneg : 0 ≤ length) (memory_nonneg : 0 ≤ memory)
    (next_nonneg : 0 ≤ nextValue)
    (drop : nextValue ≤ value - margin * (length ^ 2 + memory ^ 2))
    (bound : value ^ exponent ≤ constant * (length + memory)) :
    length ≤ 2 * constant / (margin * (1 - exponent)) *
      (value ^ (1 - exponent) - nextValue ^ (1 - exponent)) := by
  have room : 0 < 1 - exponent := by linarith
  have squares_nonneg : 0 ≤ margin * (length ^ 2 + memory ^ 2) := by positivity
  have next_le : nextValue ≤ value := by linarith
  have value_nonneg : 0 ≤ value := next_nonneg.trans next_le
  have concave := Transformer.Landscape.SaddleAvoidance.mul_sub_le_rpow_mul_sub exponent_nonneg
    exponent_lt.le value_nonneg next_nonneg
  have difference_nonneg : 0 ≤ value ^ (1 - exponent) - nextValue ^ (1 - exponent) :=
    sub_nonneg.2 (Real.rpow_le_rpow next_nonneg next_le room.le)
  set difference := value ^ (1 - exponent) - nextValue ^ (1 - exponent)
  have total_nonneg : 0 ≤ length + memory := add_nonneg length_nonneg memory_nonneg
  have quadratic : (margin * (1 - exponent) / 2 * (length + memory)) * (length + memory) ≤
      (constant * difference) * (length + memory) :=
    calc (margin * (1 - exponent) / 2 * (length + memory)) * (length + memory)
        = (1 - exponent) * (margin * ((length + memory) ^ 2 / 2)) := by ring
      _ ≤ (1 - exponent) * (value - nextValue) := by
          refine mul_le_mul_of_nonneg_left ?_ room.le
          nlinarith [mul_nonneg margin_pos.le (sq_nonneg (length - memory))]
      _ ≤ value ^ exponent * difference := concave
      _ ≤ constant * (length + memory) * difference :=
          mul_le_mul_of_nonneg_right bound difference_nonneg
      _ = (constant * difference) * (length + memory) := by ring
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  rcases total_nonneg.eq_or_lt with vanishes | total_pos
  · have length_zero : length = 0 := by linarith
    rw [length_zero, zero_mul]
    positivity
  · have linear := le_of_mul_le_mul_right quadratic total_pos
    nlinarith [mul_nonneg (mul_nonneg margin_pos.le room.le) memory_nonneg]

variable {space : Type*} [PseudoMetricSpace space] {path : ℕ → space} {potential : ℕ → ℝ}

/-- **A trap**: if every step from inside a ball is at most the drop of a nonnegative `potential`,
and `dist (path 0) center + potential 0 < size`, the path never leaves the ball. -/
theorem mem_ball_of_dist_le_drop {center : space} {size : ℝ}
    (potential_nonneg : ∀ step, 0 ≤ potential step)
    (short : ∀ step, path step ∈ ball center size →
      dist (path (step + 1)) (path step) ≤ potential step - potential (step + 1))
    (close : dist (path 0) center + potential 0 < size) (step : ℕ) :
    path step ∈ ball center size := by
  suffices invariant : dist (path step) center + potential step < size from
    mem_ball.2 (by linarith [potential_nonneg step])
  induction step with
  | zero => exact close
  | succ step previous =>
    have inside := short step (mem_ball.2 (by linarith [potential_nonneg step]))
    linarith [dist_triangle (path (step + 1)) (path step) center]

/-- **Finite length**: a path whose every step is at most the drop of a nonnegative `potential` is
a Cauchy sequence. Its length is at most `potential 0`. -/
theorem cauchySeq_of_dist_le_drop (potential_nonneg : ∀ step, 0 ≤ potential step)
    (short : ∀ step, dist (path (step + 1)) (path step) ≤ potential step - potential (step + 1)) :
    CauchySeq path := by
  refine cauchySeq_of_summable_dist (summable_of_sum_range_le (c := potential 0)
    (fun _ => dist_nonneg) fun count => ?_)
  calc ∑ step ∈ Finset.range count, dist (path step) (path step.succ)
      ≤ ∑ step ∈ Finset.range count, (potential step - potential (step + 1)) :=
        Finset.sum_le_sum fun step _ => (dist_comm _ _).trans_le (short step)
    _ = potential 0 - potential count := Finset.sum_range_sub' potential count
    _ ≤ potential 0 := sub_le_self _ (potential_nonneg count)

/-! The witnesses: the gap `0` with the weight `1` and the memory `1/2`; a value that falls from
`1` to `1/4` in a step of length `1/2` with the memory `1/2`; and the path `(1/2) ^ step`, whose
steps are the drops of the same sequence, in the ball of radius `3` about `0`. -/

example := correctedGap_rpow_le (gap := 0) (weight := 1) (memory := 1 / 2) (length := 1 / 2)
  (constant := 0) (exponent := 1 / 2) le_rfl (by norm_num) zero_le_one (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by rw [abs_zero, Real.zero_rpow (by norm_num), zero_mul])

example := length_le_drop_rpow (value := 1) (nextValue := 1 / 4) (length := 1 / 2)
  (memory := 1 / 2) (margin := 1) (constant := 1) (exponent := 1 / 2) one_pos zero_le_one
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by rw [Real.one_rpow]; norm_num)

/-- The steps of `(1/2) ^ step` are the drops of the same sequence. -/
lemma dist_half_pow_succ (step : ℕ) : dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step) =
    (1 / 2) ^ step - (1 / 2) ^ (step + 1) := by
  have positive := pow_pos (show (0 : ℝ) < 1 / 2 by norm_num) step
  rw [Real.dist_eq, pow_succ, abs_of_neg (by linarith)]
  ring

example (step : ℕ) := mem_ball_of_dist_le_drop (path := fun step => (1 / 2 : ℝ) ^ step)
  (potential := fun step => (1 / 2 : ℝ) ^ step) (center := 0) (size := 3)
  (fun step => by positivity) (fun step _ => (dist_half_pow_succ step).le) (by norm_num) step

example := cauchySeq_of_dist_le_drop (path := fun step => (1 / 2 : ℝ) ^ step)
  (potential := fun step => (1 / 2 : ℝ) ^ step) (fun step => by positivity)
  fun step => (dist_half_pow_succ step).le

end Transformer.Grokking.Protocol.AdamConvergence
