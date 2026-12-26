module

public import Transformer.TwoBases.SelfFound.JointWell

/-!
# Several waves with one first layer: the inequalities between real numbers

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`). This file is about real numbers.

* `slack_le`: a mean of cubes from below with a square to spare, for one number.
* `sum_strength_le`: the same for the strengths of several units of the second layer.
* `level_le_mul`: what a lower bound of a sixth power says of a square.
* `mean_le`: the costs of the two layers together from below.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

/-- One number against its inverse cube, with a square to spare. -/
lemma slack_le {value share : ℝ} (value_pos : 0 < value) (share_eq : share * value ^ 3 = 1)
    (share_le : share ≤ 2) :
    1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2 ≤ value := by
  have cube : 1 / 2 ≤ value ^ 3 := by nlinarith [pow_pos value_pos 3]
  have low : 79 / 100 ≤ value := by
    by_contra less
    have := pow_lt_pow_left₀ (not_le.mp less) value_pos.le three_ne_zero
    norm_num at this
    linarith
  have rest : 0 ≤ 9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1 := by
    have h₂ : (79 / 100) ^ 2 ≤ value ^ 2 := pow_le_pow_left₀ (by norm_num) low 2
    have h₃ : (79 / 100) ^ 3 ≤ value ^ 3 := pow_le_pow_left₀ (by norm_num) low 3
    have split :
        9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1 =
        value ^ 2 * (9 * value ^ 3 - 3) + (5 * value ^ 4 + value ^ 3 - 2 * value - 1) := by ring
    have fourth : (79 / 100) ^ 3 * value ≤ value ^ 4 := by
      calc _ ≤ value ^ 3 * value := mul_le_mul_of_nonneg_right h₃ value_pos.le
        _ = _ := by ring
    have first : (79 / 100) ^ 2 * (3 / 2) ≤ value ^ 2 * (9 * value ^ 3 - 3) :=
      mul_le_mul h₂ (by linarith) (by norm_num) (sq_nonneg value)
    rw [split]
    norm_num at h₃ fourth first
    linarith
  have key : 0 ≤ value ^ 6 * (value - (1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2)) := by
    have expand : value ^ 6 * (value - (1 - (share - 1) / 3 + 1 / 9 * (share - 1) ^ 2)) =
        1 / 9 * ((value - 1) ^ 2 *
          (9 * value ^ 5 + 5 * value ^ 4 + value ^ 3 - 3 * value ^ 2 - 2 * value - 1)) := by
      linear_combination (5 / 9 * value ^ 3 - 1 / 9 * (share * value ^ 3 + 1)) * share_eq
    rw [expand]
    positivity
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right key (pow_pos value_pos 6))

/-- **Strengths of several units with a given sum of inverse cubes.** `mean` is the strength that
all would have if they were equal, and `share r` says how far unit `r` is from it. -/
lemma sum_strength_le {J : Type*} [Fintype J] {strength share : J → ℝ} {mean : ℝ}
    (mean_pos : 0 < mean) (strength_pos : ∀ r, 0 < strength r)
    (share_eq : ∀ r, share r * strength r ^ 3 = mean ^ 3) (share_le : ∀ r, share r ≤ 2)
    (total : ∑ r, share r = Fintype.card J) :
    mean * (Fintype.card J + 1 / 9 * ∑ r, (share r - 1) ^ 2) ≤ ∑ r, strength r := by
  have term (r : J) : mean * (1 - (share r - 1) / 3 + 1 / 9 * (share r - 1) ^ 2) ≤ strength r := by
    have h := slack_le (value := strength r / mean) (div_pos (strength_pos r) mean_pos)
      (by rw [div_pow, ← mul_div_assoc, share_eq, div_self (pow_pos mean_pos 3).ne']) (share_le r)
    calc _ ≤ mean * (strength r / mean) := mul_le_mul_of_nonneg_left h mean_pos.le
      _ = _ := mul_div_cancel₀ _ mean_pos.ne'
  refine le_trans (le_of_eq ?_) (sum_le_sum fun r _ => term r)
  rw [← mul_sum]
  congr 1
  rw [sum_add_distrib, sum_sub_distrib, ← sum_div, sum_sub_distrib, total, ← mul_sum]
  simp

/-- A square from a sixth power that is only nearly full. -/
lemma level_le_mul {root level defect product : ℝ} (defect_nonneg : 0 ≤ defect)
    (defect_le : defect ≤ 1)
    (product_nonneg : 0 ≤ product)
    (cube : root ^ 6 * level ^ 6 / (1 + 6 * defect) ≤ product ^ 3) :
    (root * level * (1 - defect)) ^ 2 ≤ product := by
  have full : (1 - defect) ^ 6 * (1 + 6 * defect) ≤ 1 := by
    have h₁ : 1 - defect ≤ Real.exp (-defect) := by linarith [Real.add_one_le_exp (-defect)]
    have h₂ : 1 + 6 * defect ≤ Real.exp (6 * defect) := by
      linarith [Real.add_one_le_exp (6 * defect)]
    calc _ ≤ Real.exp (-defect) ^ 6 * Real.exp (6 * defect) :=
          mul_le_mul (pow_le_pow_left₀ (by linarith) h₁ 6) h₂ (by positivity) (by positivity)
      _ = 1 := by
          rw [← Real.exp_natCast_mul, ← Real.exp_add]
          simp
  refine le_of_pow_le_pow_left₀ three_ne_zero product_nonneg (le_trans ?_ cube)
  rw [le_div_iff₀ (by positivity)]
  calc _ = root ^ 6 * level ^ 6 * ((1 - defect) ^ 6 * (1 + 6 * defect)) := by ring
    _ ≤ root ^ 6 * level ^ 6 * 1 := mul_le_mul_of_nonneg_left full (by positivity)
    _ = _ := mul_one _

/-- **The costs of the two layers** `288 * first` and `3 * count * second` add up to at least twice
the root of their product. -/
lemma mean_le {first second count reach : ℝ} (first_nonneg : 0 ≤ first)
    (second_nonneg : 0 ≤ second) (count_nonneg : 0 ≤ count)
    (product : reach ^ 2 ≤ first * second) :
    2 * (√(864 * count) * reach) ≤ 288 * first + 3 * count * second := by
  refine le_of_sq_le_sq ?_ (by positivity)
  have root : √(864 * count) ^ 2 = 864 * count := Real.sq_sqrt (by positivity)
  calc _ = 4 * √(864 * count) ^ 2 * reach ^ 2 := by ring
    _ = 4 * (864 * count) * reach ^ 2 := by rw [root]
    _ ≤ 4 * (864 * count) * (first * second) := by gcongr
    _ ≤ _ := by nlinarith [sq_nonneg (288 * first - 3 * count * second)]

/-- Two strengths, both `1`. -/
example := sum_strength_le (J := Fin 2) (strength := fun _ => 1) (share := fun _ => 1) (mean := 1)
  one_pos (fun _ => one_pos) (by simp) (by norm_num) (by simp)

end Transformer.TwoBases.SelfFound
