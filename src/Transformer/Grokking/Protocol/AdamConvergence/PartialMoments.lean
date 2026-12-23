module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentDirection
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# The moment error of a partially decayed AdamW on any Lipschitz field

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; `review/flat_spectrum.md`, items
WD13 and WD17. The moments of AdamW do not see the weight decay. So the bound
`abs_adamDirection_sub_le`, for `adamRun` on the gradient of a loss, holds in this form: let two
moving averages, of a sequence of slopes and of their squares, start at `0`, and let the slopes
move by at most `K` times the steps of a path. Then the quotient of the corrected averages is
within `2 K / ε` times the memory of the path of the normalized slope
(`abs_correctedQuotient_sub_le`).

For `partialAdamRun` on a field with `K`-Lipschitz coordinates this bounds the error of every
coordinate, decayed or not (`abs_partialAdamDirection_sub_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

/-- **The quotient of two corrected moments** near the normalized slope: with the averages `mean`
of the slopes and `square` of their squares from `0`, and slopes that move by at most `K` times
the steps of the path, the error is at most `2 K / ε` times the memory of ratio `max β₁ √β₂`. -/
theorem abs_correctedQuotient_sub_le {space : Type*} [PseudoMetricSpace space]
    {beta1 beta2 eps : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    {mean square slopes : ℕ → ℝ} (mean_zero : mean 0 = 0) (square_zero : square 0 = 0)
    (mean_succ : ∀ step, mean (step + 1) = beta1 * mean step + (1 - beta1) * slopes step)
    (square_succ : ∀ step,
      square (step + 1) = beta2 * square step + (1 - beta2) * slopes step ^ 2)
    {path : ℕ → space} {smoothness : ℝ} (smoothness_nonneg : 0 ≤ smoothness) {step : ℕ}
    (moves : ∀ past < step,
      |slopes (past + 1) - slopes past| ≤ smoothness * dist (path (past + 1)) (path past)) :
    |mean (step + 1) / (1 - beta1 ^ (step + 1)) /
        (√(square (step + 1)) / √(1 - beta2 ^ (step + 1)) + eps) -
      normalizedSlope eps (slopes step)| ≤
      2 * smoothness / eps * geometricMemory (momentMemoryRatio beta1 beta2) path step := by
  set memory := geometricMemory (momentMemoryRatio beta1 beta2) path step
  have weight1 := one_sub_pow_pos beta1_nonneg beta1_lt (Nat.succ_pos step)
  have weight2 := Real.sqrt_pos.2 (one_sub_pow_pos beta2_nonneg beta2_lt (Nat.succ_pos step))
  have mean_error : |mean (step + 1) / (1 - beta1 ^ (step + 1)) - slopes step| ≤
      smoothness * memory := by
    rw [div_sub' weight1.ne', abs_div, abs_of_pos weight1, div_le_iff₀' weight1]
    refine (abs_movingAverage_sub_le beta1_nonneg beta1_lt.le mean_zero mean_succ smoothness_nonneg
      moves).trans (mul_le_mul_of_nonneg_left ?_ weight1.le)
    exact mul_le_mul_of_nonneg_left (geometricMemory_mono beta1_nonneg (le_max_left _ _) path step)
      smoothness_nonneg
  have root_error : |(√(square (step + 1)) / √(1 - beta2 ^ (step + 1)) - |slopes step|)| ≤
      smoothness * memory := by
    rw [div_sub' weight2.ne', abs_div, abs_of_pos weight2, div_le_iff₀' weight2]
    refine (abs_sqrt_movingAverage_sq_sub_le beta2_nonneg beta2_lt.le square_zero square_succ
      smoothness_nonneg moves).trans (mul_le_mul_of_nonneg_left ?_ weight2.le)
    exact mul_le_mul_of_nonneg_left
      (geometricMemory_mono (Real.sqrt_nonneg _) (le_max_right _ _) path step) smoothness_nonneg
  refine (abs_div_sub_normalizedSlope_le eps_pos (div_nonneg (Real.sqrt_nonneg _)
    (Real.sqrt_nonneg _))).trans ?_
  rw [div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ eps_pos.le
  linarith

/-- **The moment error of the partially decayed AdamW.** While the path is in a region where every
coordinate of the field is `K`-Lipschitz, the direction of update `t + 1` differs from the
normalized field at the point before it by at most `2 K / ε` times the memory of the past
steps. -/
theorem abs_partialAdamDirection_sub_le {ι : Type*} [Fintype ι] {hyper : Hyper}
    (regular : hyper.Regular) {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ}
    {region : Set (EuclideanSpace ℝ ι)} {smoothness : ℝ≥0}
    (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate) region) {step : ℕ}
    (visited : ∀ past ≤ step, partialAdamPath hyper decays field start past ∈ region)
    (coordinate : ι) :
    |partialAdamDirection hyper decays field start (step + 1) coordinate -
        normalizedSlope hyper.eps (field (WithLp.ofLp
          (partialAdamPath hyper decays field start step)) coordinate)| ≤
      2 * smoothness / hyper.eps * geometricMemory (momentMemoryRatio hyper.beta1 hyper.beta2)
        (partialAdamPath hyper decays field start) step := by
  obtain ⟨-, beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ := regular
  exact abs_correctedQuotient_sub_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    (mean := fun past => (partialAdamRun hyper decays field start past).first coordinate)
    (square := fun past => (partialAdamRun hyper decays field start past).second coordinate)
    (slopes := fun past => field (WithLp.ofLp (partialAdamPath hyper decays field start past))
      coordinate) rfl rfl (fun _ => rfl) (fun _ => rfl) smoothness.coe_nonneg fun past before =>
        (lipschitz coordinate).dist_le_mul _ (visited _ before) _ (visited _ before.le)

/-! The witnesses: the slopes `0, 1, 2, …` along the path `0, 1, 2, …` with the ratios `1/2`, and
the field `x` on two coordinates of which the first is decayed, under the source's AdamW. -/

example (step : ℕ) := abs_correctedQuotient_sub_le (beta1 := 1 / 2) (beta2 := 1 / 2) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (mean := fun step : ℕ => (step : ℝ) - 2 + 2 * (1 / 2) ^ step)
  (square := fun step : ℕ => (step : ℝ) ^ 2 - 4 * step + 6 - 6 * (1 / 2) ^ step)
  (slopes := fun step : ℕ => (step : ℝ)) (by norm_num) (by norm_num)
  (fun step => by push_cast; ring) (fun step => by push_cast; ring)
  (path := fun step : ℕ => (step : ℝ)) zero_le_one (step := step) fun past _ => by simp

/-- A coordinate is `1`-Lipschitz. -/
lemma lipschitzOnWith_coordinate {ι : Type*} [Fintype ι] (coordinate : ι)
    (region : Set (EuclideanSpace ℝ ι)) :
    LipschitzOnWith 1 (fun point : EuclideanSpace ℝ ι => point coordinate) region :=
  LipschitzOnWith.of_dist_le_mul fun first _ second _ => by
    rw [NNReal.coe_one, one_mul, dist_eq_norm, dist_eq_norm]
    exact PiLp.norm_apply_le (first - second) coordinate

example (start : Fin 2 → ℝ) (step : ℕ) := abs_partialAdamDirection_sub_le
  (Hyper.source_regular 1) (decays := fun index : Fin 2 => index = 0) (field := id)
  (start := start) (fun coordinate => lipschitzOnWith_coordinate coordinate Set.univ)
  (step := step) (fun _ _ => trivial) 1

end Transformer.Grokking.Protocol.AdamConvergence
