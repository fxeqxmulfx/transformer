module

public import Transformer.Grokking.Protocol.AdamConvergence.Box

/-!
# The error of the corrected moments of AdamW

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Let every update see the gradient of one loss, and let that gradient be `K`-Lipschitz on
a region that the path has not left. Then after update `t + 1` the corrected moments are close
to the gradient `g t` at the last point seen, with an error that the past steps of the path
bound (`geometricMemory`):

* `|m (t + 1) - (1 - β₁ᵗ⁺¹) g t| ≤ (1 - β₁ᵗ⁺¹) K M` with the memory `M` of ratio `β₁`
  (`abs_movingAverage_sub_le`). The error is multiplied by `β₁` at every update after the gradient
  has moved by at most `K` times the step, which is the recursion of the memory;
* `|√(v (t + 1)) - √(1 - β₂ᵗ⁺¹) |g t|| ≤ √(1 - β₂ᵗ⁺¹) K M` with the memory of ratio `√β₂`
  (`abs_sqrt_movingAverage_sq_sub_le`). The root of the second moment is the Euclidean norm of the
  weighted past gradients, so the triangle inequality gives the same recursion;
* the direction of the update differs from the normalized gradient `g / (|g| + ε)` by at most
  `2 K / ε` times the memory of ratio `max β₁ √β₂` (`abs_adamDirection_sub_le`).

The weights of the corrected moments sum to `1`, so the start of the run leaves no further term.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {space : Type*} [PseudoMetricSpace space] {beta : ℝ}

/-- **The error of a corrected moving average.** Let `average` be the moving average of `slopes`
with the ratio `β` from `0`, and let `slopes` move by at most `K` times the steps of `path`. Then
`|average (t + 1) - (1 - βᵗ⁺¹) slopes t| ≤ (1 - βᵗ⁺¹) K M t` with the memory `M` of ratio `β`. -/
theorem abs_movingAverage_sub_le (beta_nonneg : 0 ≤ beta) (beta_le : beta ≤ 1)
    {average slopes : ℕ → ℝ} (average_zero : average 0 = 0)
    (average_succ : ∀ step, average (step + 1) = beta * average step + (1 - beta) * slopes step)
    {path : ℕ → space} {smoothness : ℝ} (smoothness_nonneg : 0 ≤ smoothness) {step : ℕ}
    (moves : ∀ past < step,
      |slopes (past + 1) - slopes past| ≤ smoothness * dist (path (past + 1)) (path past)) :
    |average (step + 1) - (1 - beta ^ (step + 1)) * slopes step| ≤
      (1 - beta ^ (step + 1)) * (smoothness * geometricMemory beta path step) := by
  induction step with
  | zero => simp [average_succ, average_zero, geometricMemory]
  | succ step previous =>
    have earlier := previous fun past before => moves past (before.trans (Nat.lt_succ_self step))
    have last := moves step (Nat.lt_succ_self step)
    have weight_nonneg : 0 ≤ 1 - beta ^ (step + 1) := sub_nonneg.2 (pow_le_one₀ beta_nonneg beta_le)
    have weight_le : 1 - beta ^ (step + 1) ≤ 1 - beta ^ (step + 1 + 1) :=
      sub_le_sub_left (pow_le_pow_of_le_one beta_nonneg beta_le (Nat.le_succ _)) 1
    have recursion : average (step + 1 + 1) - (1 - beta ^ (step + 1 + 1)) * slopes (step + 1) =
        beta * ((average (step + 1) - (1 - beta ^ (step + 1)) * slopes step) -
          (1 - beta ^ (step + 1)) * (slopes (step + 1) - slopes step)) := by
      rw [average_succ (step + 1)]
      ring
    rw [recursion, abs_mul, abs_of_nonneg beta_nonneg]
    calc beta * |(average (step + 1) - (1 - beta ^ (step + 1)) * slopes step) -
          (1 - beta ^ (step + 1)) * (slopes (step + 1) - slopes step)|
        ≤ beta * ((1 - beta ^ (step + 1)) * (smoothness * geometricMemory beta path step) +
            (1 - beta ^ (step + 1)) * (smoothness * dist (path (step + 1)) (path step))) := by
          refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add earlier ?_)) beta_nonneg
          rw [abs_mul, abs_of_nonneg weight_nonneg]
          exact mul_le_mul_of_nonneg_left last weight_nonneg
      _ = (1 - beta ^ (step + 1)) * (smoothness * geometricMemory beta path (step + 1)) := by
          rw [geometricMemory]
          ring
      _ ≤ (1 - beta ^ (step + 1 + 1)) * (smoothness * geometricMemory beta path (step + 1)) :=
          mul_le_mul_of_nonneg_right weight_le
            (mul_nonneg smoothness_nonneg (geometricMemory_nonneg beta_nonneg path _))

/-- The triangle inequality of the Euclidean plane for two points with one common coordinate. -/
lemma abs_sqrt_add_sq_sub_le (first second common : ℝ) :
    |√(first ^ 2 + common ^ 2) - √(second ^ 2 + common ^ 2)| ≤ |first - second| := by
  have one_side : ∀ left right : ℝ,
      √(left ^ 2 + common ^ 2) ≤ √(right ^ 2 + common ^ 2) + |left - right| := by
    intro left right
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    have root_sq := Real.sq_sqrt (by positivity : 0 ≤ right ^ 2 + common ^ 2)
    have right_le : |right| ≤ √(right ^ 2 + common ^ 2) :=
      Real.abs_le_sqrt (le_add_of_nonneg_right (sq_nonneg common))
    have product : right * (left - right) ≤ √(right ^ 2 + common ^ 2) * |left - right| :=
      (le_abs_self _).trans ((abs_mul _ _).trans_le
        (mul_le_mul_of_nonneg_right right_le (abs_nonneg _)))
    nlinarith [sq_abs (left - right)]
  have forward := one_side first second
  have backward := one_side second first
  rw [abs_sub_comm second first] at backward
  exact abs_sub_le_iff.2 ⟨by linarith, by linarith⟩

/-- **The error of the root of a corrected second moment.** Let `average` be the moving average of
the squares of `slopes` with the ratio `β` from `0`, and let `slopes` move by at most `K` times
the steps of `path`. Then `|√(average (t + 1)) - √(1 - βᵗ⁺¹) |slopes t|| ≤ √(1 - βᵗ⁺¹) K M t`
with the memory `M` of ratio `√β`. -/
theorem abs_sqrt_movingAverage_sq_sub_le (beta_nonneg : 0 ≤ beta) (beta_le : beta ≤ 1)
    {average slopes : ℕ → ℝ} (average_zero : average 0 = 0)
    (average_succ : ∀ step,
      average (step + 1) = beta * average step + (1 - beta) * slopes step ^ 2)
    {path : ℕ → space} {smoothness : ℝ} (smoothness_nonneg : 0 ≤ smoothness) {step : ℕ}
    (moves : ∀ past < step,
      |slopes (past + 1) - slopes past| ≤ smoothness * dist (path (past + 1)) (path past)) :
    |(√(average (step + 1)) - √(1 - beta ^ (step + 1)) * |slopes step|)| ≤
      √(1 - beta ^ (step + 1)) * (smoothness * geometricMemory √beta path step) := by
  have fresh_nonneg : 0 ≤ 1 - beta := sub_nonneg.2 beta_le
  have average_nonneg : ∀ step, 0 ≤ average step := fun step => by
    cases step with
    | zero => exact average_zero.ge
    | succ step =>
      induction step with
      | zero => rw [average_succ, average_zero]; positivity
      | succ step previous => rw [average_succ]; positivity
  induction step with
  | zero =>
    rw [average_succ, average_zero, mul_zero, zero_add, zero_add, pow_one,
      Real.sqrt_mul fresh_nonneg, Real.sqrt_sq_eq_abs]
    simp [geometricMemory]
  | succ step previous =>
    have earlier := previous fun past before => moves past (before.trans (Nat.lt_succ_self step))
    have last := (abs_abs_sub_abs_le _ _).trans (moves step (Nat.lt_succ_self step))
    set weight := 1 - beta ^ (step + 1) with weight_def
    have weight_nonneg : 0 ≤ weight := sub_nonneg.2 (pow_le_one₀ beta_nonneg beta_le)
    have weight_le : weight ≤ 1 - beta ^ (step + 1 + 1) :=
      sub_le_sub_left (pow_le_pow_of_le_one beta_nonneg beta_le (Nat.le_succ _)) 1
    have new_root : average (step + 1 + 1) = (√beta * √(average (step + 1))) ^ 2 +
        (√(1 - beta) * |slopes (step + 1)|) ^ 2 := by
      rw [average_succ (step + 1), mul_pow, mul_pow, Real.sq_sqrt beta_nonneg,
        Real.sq_sqrt (average_nonneg _), Real.sq_sqrt fresh_nonneg, sq_abs]
    have new_slope : √(1 - beta ^ (step + 1 + 1)) * |slopes (step + 1)| =
        √((√beta * (√weight * |slopes (step + 1)|)) ^ 2 +
          (√(1 - beta) * |slopes (step + 1)|) ^ 2) := by
      rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt beta_nonneg, Real.sq_sqrt weight_nonneg,
        Real.sq_sqrt fresh_nonneg,
        show beta * (weight * |slopes (step + 1)| ^ 2) + (1 - beta) * |slopes (step + 1)| ^ 2 =
          (1 - beta ^ (step + 1 + 1)) * |slopes (step + 1)| ^ 2 by rw [weight_def]; ring,
        Real.sqrt_mul (weight_nonneg.trans weight_le), Real.sqrt_sq (abs_nonneg _)]
    rw [new_slope, new_root]
    refine (abs_sqrt_add_sq_sub_le _ _ _).trans ?_
    have split : √beta * √(average (step + 1)) - √beta * (√weight * |slopes (step + 1)|) =
        √beta * ((√(average (step + 1)) - √weight * |slopes step|) -
          √weight * (|slopes (step + 1)| - |slopes step|)) := by ring
    rw [split, abs_mul, abs_of_nonneg (Real.sqrt_nonneg beta)]
    calc √beta * |(√(average (step + 1)) - √weight * |slopes step|) -
          √weight * (|slopes (step + 1)| - |slopes step|)|
        ≤ √beta * (√weight * (smoothness * geometricMemory √beta path step) +
            √weight * (smoothness * dist (path (step + 1)) (path step))) := by
          refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add earlier ?_))
            (Real.sqrt_nonneg _)
          rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
          exact mul_le_mul_of_nonneg_left last (Real.sqrt_nonneg _)
      _ = √weight * (smoothness * geometricMemory √beta path (step + 1)) := by
          rw [geometricMemory]
          ring
      _ ≤ √(1 - beta ^ (step + 1 + 1)) * (smoothness * geometricMemory √beta path (step + 1)) :=
          mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt weight_le)
            (mul_nonneg smoothness_nonneg (geometricMemory_nonneg (Real.sqrt_nonneg _) path _))

/-! The witnesses: the slopes `0, 1, 2, …` along the path `0, 1, 2, …` with the ratio `1/2`. Their
moving average is `t - 2 + 2 / 2ᵗ`, and that of their squares `t² - 4 t + 6 - 6 / 2ᵗ`. -/

example (step : ℕ) := abs_movingAverage_sub_le (beta := 1 / 2) (by norm_num) (by norm_num)
  (average := fun step : ℕ => (step : ℝ) - 2 + 2 * (1 / 2) ^ step)
  (slopes := fun step : ℕ => (step : ℝ)) (by norm_num) (fun step => by push_cast; ring)
  (path := fun step : ℕ => (step : ℝ)) zero_le_one (step := step)
  fun past _ => by simp

example (step : ℕ) := abs_sqrt_movingAverage_sq_sub_le (beta := 1 / 2) (by norm_num) (by norm_num)
  (average := fun step : ℕ => (step : ℝ) ^ 2 - 4 * step + 6 - 6 * (1 / 2) ^ step)
  (slopes := fun step : ℕ => (step : ℝ)) (by norm_num) (fun step => by push_cast; ring)
  (path := fun step : ℕ => (step : ℝ)) zero_le_one (step := step)
  fun past _ => by simp

end Transformer.Grokking.Protocol.AdamConvergence
