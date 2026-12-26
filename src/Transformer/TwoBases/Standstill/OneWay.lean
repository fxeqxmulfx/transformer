module

public import Transformer.TwoBases.Standstill.Ray

/-!
# The smallest network with a standstill: one product of equal parts

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*; the witnesses of `Flow` and
`Ray`.

`oneWay degree weight` is the product of `degree` parts of the size `weight / √degree` each, against
the target `1`, with no tables. Its loss `(x ^ degree - 1) ^ 2 / 2` meets every hypothesis of `Flow`
and `Ray` with the gain `1`, for each degree. So the theorems there speak of something at every
order.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace

/-- One product of `degree` equal parts whose squares add up to `weight ^ 2`. -/
noncomputable def oneWay (degree : ℕ) (weight : ℝ) : ℝ := (weight / √degree) ^ degree

lemma oneWay_smul (degree : ℕ) (factor weight : ℝ) :
    oneWay degree (factor • weight) = factor ^ degree • oneWay degree weight := by
  simp only [oneWay, smul_eq_mul]
  ring

lemma norm_oneWay (degree : ℕ) (weight : ℝ) :
    ‖oneWay degree weight‖ = partMean degree weight ^ degree := by
  rw [oneWay, partMean, norm_pow, norm_div, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs,
    Real.sqrt_div (sq_nonneg _), Real.sqrt_sq_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]

lemma inner_oneWay_le (degree : ℕ) (weight : ℝ) :
    ⟪(1 : ℝ), oneWay degree weight⟫_ℝ ≤ 1 * partMean degree weight ^ degree := by
  rw [one_mul, ← norm_oneWay]
  simpa using le_abs_self (oneWay degree weight)

lemma differentiable_oneWay (degree : ℕ) : Differentiable ℝ (oneWay degree) := by
  unfold oneWay
  fun_prop

lemma oneWay_mode {degree : ℕ} (degree_pos : 0 < degree) : oneWay degree √degree = 1 := by
  rw [oneWay, div_self (Real.sqrt_pos.2 (Nat.cast_pos.2 degree_pos)).ne', one_pow]

lemma inner_oneWay_mode {degree : ℕ} (degree_pos : 0 < degree) :
    ⟪(1 : ℝ), oneWay degree √degree⟫_ℝ = 1 := by
  rw [oneWay_mode degree_pos]
  simp

lemma norm_oneWay_mode {degree : ℕ} (degree_pos : 0 < degree) : ‖oneWay degree √degree‖ = 1 := by
  rw [oneWay_mode degree_pos, norm_one]

lemma norm_sq_mode (degree : ℕ) : ‖√(degree : ℝ)‖ ^ 2 = degree := by
  rw [Real.norm_eq_abs, sq_abs, Real.sq_sqrt (Nat.cast_nonneg _)]

/-- **At every order from the third on the smallest network leaves in an inverse power of its
start.** -/
theorem oneWay_leaves (power : ℕ) {start finish : ℝ} (start_pos : 0 < start)
    (start_le : start ≤ finish) (below : finish < 1) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      IsJointFlow (restLoss (0 : ℝ →L[ℝ] ℝ) (oneWay (power + 2)) 1) duration (fun _ => 0)
        (fun time => path time • √((power + 2 : ℕ) : ℝ)) ∧
      power * (1 - finish ^ (power + 2)) * duration ≤ (start ^ power)⁻¹ - (finish ^ power)⁻¹ :=
  exists_ray_power (tables := (0 : ℝ →L[ℝ] ℝ)) (rest := (1 : ℝ)) (differentiable_oneWay _)
    (fun _ => by simp) (inner_oneWay_le _) (fun weight => (norm_oneWay _ weight).le) (oneWay_smul _)
    (norm_sq_mode _) (inner_oneWay_mode (Nat.succ_pos _)) (norm_oneWay_mode (Nat.succ_pos _))
    (fun _ => by simp) start_pos
    start_le (pow_lt_one₀ (start_pos.trans_le start_le).le below (by omega))

example := oneWay_leaves 4 (start := 1 / 10) (finish := 1 / 2) (by norm_num)
  (by norm_num) (by norm_num)

example (table weight : ℝ) :=
  restLoss_ge (degree := 6) (tables := (0 : ℝ →L[ℝ] ℝ)) (rest := (1 : ℝ)) (fun _ => by simp)
    (inner_oneWay_le 6) table weight

example (size : ℝ) :=
  restLoss_ray (degree := 6) (tables := (0 : ℝ →L[ℝ] ℝ)) (rest := (1 : ℝ)) (gain := 1)
    (fun _ => by simp) (oneWay_smul 6) (inner_oneWay_mode (by norm_num))
    (norm_oneWay_mode (by norm_num)) size

/-- A flow from `1 / 10` to `1 / 2` for three parts: `stands_still_power` holds it below `2`. -/
example : ∃ (path : ℝ → ℝ) (duration : ℝ), path duration = 1 / 2 ∧
    ‖path duration • √((3 : ℕ) : ℝ)‖ ^ 2 / (3 : ℕ) + ‖(0 : ℝ)‖ ^ 2 ≤ 2 ^ 2 := by
  obtain ⟨path, duration, nonneg, begins, ends, flows, fast⟩ := oneWay_leaves 1 (start := 1 / 10)
    (finish := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  refine ⟨path, duration, ends, ?_⟩
  exact (stands_still_power (power := 1) (gain := 1) one_pos (differentiable_oneWay _)
    (oneWay_smul _) (fun _ => by simp) zero_le_one (inner_oneWay_le _) flows (start := 1 / 10)
    (by norm_num) two_pos (by
      simp only [begins, norm_smul, mul_pow, norm_sq_mode]
      norm_num) (by norm_num at fast ⊢; linarith) nonneg).1

/-- The same for two parts, with `stands_still_log`. -/
example : ∃ (path : ℝ → ℝ) (duration : ℝ), path duration = 1 / 2 ∧
    ‖path duration • √((2 : ℕ) : ℝ)‖ ^ 2 / (2 : ℕ) + ‖(0 : ℝ)‖ ^ 2 ≤ 1 ^ 2 := by
  obtain ⟨path, duration, nonneg, begins, ends, flows, fast⟩ := exists_ray_log
    (tables := (0 : ℝ →L[ℝ] ℝ)) (rest := (1 : ℝ)) (gain := 1) (start := 1 / 10) (finish := 1 / 2)
    (differentiable_oneWay 2) (fun _ => by simp) (inner_oneWay_le 2)
    (fun weight => (norm_oneWay 2 weight).le) (oneWay_smul 2) (norm_sq_mode 2)
    (inner_oneWay_mode two_pos) (norm_oneWay_mode two_pos) (fun _ => by simp)
    (by norm_num) (by norm_num)
    (by norm_num)
  refine ⟨path, duration, ends, ?_⟩
  refine (stands_still_log (gain := 1) (differentiable_oneWay _) (oneWay_smul _) (fun _ => by simp)
    zero_le_one (inner_oneWay_le _) flows (start := 1 / 10) (by norm_num) one_pos (by
      simp only [begins, norm_smul, mul_pow, norm_sq_mode]
      norm_num) ?_ nonneg).1
  have five : 4 * Real.log 5 ≤ 3 * Real.log 10 := by
    have powers := Real.log_le_log (by norm_num) (by norm_num : (5 : ℝ) ^ 4 ≤ 10 ^ 3)
    simpa [Real.log_pow] using powers
  norm_num at fast ⊢
  linarith

end Transformer.TwoBases.Standstill
