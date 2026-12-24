module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersAverage

/-!
# Averages of fading errors, and the change of the normalized direction

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. Two runs of AdamW are compared through
the gradients they have seen. The gradients at a past update may differ by a factor
`growth ^ age` more than at present, and the moments weigh them by `β ^ age`. When
`β · growth² ≤ fade²` with `fade < 1`, the memory wins:

* an error of at most `bound age · growth ^ age` at each age, with `fade ^ age · bound age ≤ size`,
  averages to at most `size / (1 - fade)` (`abs_weightedAverage_le_of_fade`), and the root of the
  average of its squares obeys the same bound when `bound` is the constant `size`
  (`rootAverage_le_of_fade`);
* the direction `average / (rootAverage + ε)` changes by at most a constant times the present
  size of the errors (`abs_direction_sub_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Finset

variable {beta growth fade : ℝ} {step : ℕ}

/-- A partial geometric sum over ages. -/
lemma sum_pow_age_le (nonneg : 0 ≤ fade) (less : fade < 1) (step : ℕ) :
    ∑ past ∈ range (step + 1), fade ^ (step - past) ≤ 1 / (1 - fade) := by
  have reflect := sum_range_reflect (fun age => fade ^ age) (step + 1)
  have same : ∑ past ∈ range (step + 1), fade ^ (step - past) =
      ∑ age ∈ range (step + 1), fade ^ (step + 1 - 1 - age) :=
    sum_congr rfl fun past _ => by rw [Nat.add_sub_cancel]
  rw [same, reflect, le_div_iff₀ (by linarith), geom_sum_mul_neg]
  linarith [pow_nonneg nonneg (step + 1)]

/-- `age · fade ^ age ≤ 1 / (1 - fade)`: the terms of the geometric sum decrease. -/
lemma age_mul_pow_le (nonneg : 0 ≤ fade) (less : fade < 1) (age : ℕ) :
    (age : ℝ) * fade ^ age ≤ 1 / (1 - fade) := by
  have terms : ∑ _ ∈ range (age + 1), fade ^ age ≤ ∑ past ∈ range (age + 1), fade ^ (age - past) :=
    sum_le_sum fun past _ => pow_le_pow_of_le_one nonneg less.le (Nat.sub_le _ _)
  have := terms.trans (sum_pow_age_le nonneg less age)
  simp only [sum_const, card_range, nsmul_eq_mul, Nat.cast_add, Nat.cast_one] at this
  linarith [pow_nonneg nonneg age]

/-- The weight of a moment and the growth of the errors: `β ^ age · growth ^ age ≤ fade ^ age ·
fade ^ age`, and the same with the squared growth. -/
lemma pow_mul_growth_le (beta_nonneg : 0 ≤ beta) (growth_ge : 1 ≤ growth)
    (memory : beta * growth ^ 2 ≤ fade ^ 2) (age : ℕ) :
    beta ^ age * (growth ^ age) ^ 2 ≤ fade ^ age * fade ^ age ∧
      beta ^ age * growth ^ age ≤ fade ^ age * fade ^ age := by
  have squared : beta ^ age * (growth ^ age) ^ 2 ≤ fade ^ age * fade ^ age := by
    calc beta ^ age * (growth ^ age) ^ 2 = (beta * growth ^ 2) ^ age := by
          rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm age 2]
      _ ≤ (fade ^ 2) ^ age := pow_le_pow_left₀ (by positivity) memory age
      _ = fade ^ age * fade ^ age := by rw [← pow_mul, two_mul, pow_add]
  refine ⟨squared, le_trans ?_ squared⟩
  have large := one_le_pow₀ (n := age) growth_ge
  exact mul_le_mul_of_nonneg_left (by nlinarith) (pow_nonneg beta_nonneg age)

/-- **Errors that fade average to little**: an error of at most `bound age · growth ^ age` with
`fade ^ age · bound age ≤ size` averages to at most `size / (1 - fade)`. -/
theorem abs_weightedAverage_le_of_fade (beta_nonneg : 0 ≤ beta) (beta_lt : beta < 1)
    (growth_ge : 1 ≤ growth) (fade_nonneg : 0 ≤ fade) (fade_lt : fade < 1)
    (memory : beta * growth ^ 2 ≤ fade ^ 2) {value bound : ℕ → ℝ} {size : ℝ}
    (bound_nonneg : ∀ age, 0 ≤ bound age) (fading : ∀ age, fade ^ age * bound age ≤ size)
    (below : ∀ past ≤ step, |value past| ≤ bound (step - past) * growth ^ (step - past)) :
    |weightedAverage beta step value| ≤ size / (1 - fade) := by
  refine (abs_weightedAverage_le beta_nonneg beta_lt below).trans ?_
  calc weightedAverage beta step (fun past => bound (step - past) * growth ^ (step - past))
      ≤ ∑ past ∈ range (step + 1), size * fade ^ (step - past) := by
        refine sum_le_sum fun past _ => ?_
        have weight := averageWeight_le_pow (step := step) beta_nonneg beta_lt past
        have grown := (pow_mul_growth_le beta_nonneg growth_ge memory (step - past)).2
        have factor : 0 ≤ bound (step - past) * growth ^ (step - past) :=
          mul_nonneg (bound_nonneg _) (by positivity)
        calc averageWeight beta step past * (bound (step - past) * growth ^ (step - past))
            ≤ beta ^ (step - past) * (bound (step - past) * growth ^ (step - past)) :=
              mul_le_mul_of_nonneg_right weight factor
          _ = beta ^ (step - past) * growth ^ (step - past) * bound (step - past) := by ring
          _ ≤ fade ^ (step - past) * fade ^ (step - past) * bound (step - past) :=
              mul_le_mul_of_nonneg_right grown (bound_nonneg _)
          _ = fade ^ (step - past) * bound (step - past) * fade ^ (step - past) := by ring
          _ ≤ size * fade ^ (step - past) :=
              mul_le_mul_of_nonneg_right (fading _) (pow_nonneg fade_nonneg _)
    _ ≤ size / (1 - fade) := by
        rw [← mul_sum, div_eq_mul_one_div]
        refine mul_le_mul_of_nonneg_left (sum_pow_age_le fade_nonneg fade_lt step) ?_
        exact (mul_nonneg (pow_nonneg fade_nonneg 0) (bound_nonneg 0)).trans (fading 0)

/-- **The root of the average of squared errors** that are at most `size · growth ^ age` is at
most `size / (1 - fade)`. -/
theorem rootAverage_le_of_fade (beta_nonneg : 0 ≤ beta) (beta_lt : beta < 1)
    (growth_ge : 1 ≤ growth) (fade_nonneg : 0 ≤ fade) (fade_lt : fade < 1)
    (memory : beta * growth ^ 2 ≤ fade ^ 2) {value : ℕ → ℝ} {size : ℝ} (size_nonneg : 0 ≤ size)
    (below : ∀ past ≤ step, |value past| ≤ size * growth ^ (step - past)) :
    rootAverage beta step value ≤ size / (1 - fade) := by
  have room : 0 < 1 - fade := by linarith
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  calc weightedAverage beta step (fun past => value past ^ 2)
      ≤ ∑ past ∈ range (step + 1), size ^ 2 * fade ^ (step - past) := by
        refine sum_le_sum fun past member => ?_
        have weight := averageWeight_le_pow (step := step) beta_nonneg beta_lt past
        have grown := (pow_mul_growth_le beta_nonneg growth_ge memory (step - past)).1
        have square : value past ^ 2 ≤ (size * growth ^ (step - past)) ^ 2 :=
          sq_le_sq' (abs_le.1 (below past (Nat.lt_succ_iff.1 (mem_range.1 member)))).1
            (abs_le.1 (below past (Nat.lt_succ_iff.1 (mem_range.1 member)))).2
        have shrink := pow_le_one₀ (n := step - past) fade_nonneg fade_lt.le
        have power := pow_nonneg fade_nonneg (step - past)
        calc averageWeight beta step past * value past ^ 2
            ≤ beta ^ (step - past) * (size * growth ^ (step - past)) ^ 2 :=
              mul_le_mul weight square (sq_nonneg _) (pow_nonneg beta_nonneg _)
          _ = size ^ 2 * (beta ^ (step - past) * (growth ^ (step - past)) ^ 2) := by ring
          _ ≤ size ^ 2 * fade ^ (step - past) :=
              mul_le_mul_of_nonneg_left (grown.trans (by nlinarith)) (sq_nonneg _)
    _ ≤ size ^ 2 * (1 / (1 - fade)) := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_pow_age_le fade_nonneg fade_lt step) (sq_nonneg _)
    _ ≤ (size / (1 - fade)) ^ 2 := by
        have larger : 1 ≤ 1 / (1 - fade) := by
          rw [le_div_iff₀ room]
          linarith
        rw [div_eq_mul_one_div size, mul_pow]
        exact mul_le_mul_of_nonneg_left (by nlinarith) (sq_nonneg _)

/-- The difference of two directions `m / (s + ε)`. -/
lemma direction_sub_eq {eps : ℝ} (eps_pos : 0 < eps) {first second root other : ℝ}
    (root_nonneg : 0 ≤ root) (other_nonneg : 0 ≤ other) :
    first / (root + eps) - second / (other + eps) = (first - second) / (root + eps) -
      second * (root - other) / ((root + eps) * (other + eps)) := by
  have root_ne : root + eps ≠ 0 := by positivity
  have other_ne : other + eps ≠ 0 := by positivity
  field_simp
  ring

/-- **The direction of AdamW changes by at most a constant times the change of its moments**: with
the denominators at least `ε`. -/
theorem abs_direction_sub_le {eps : ℝ} (eps_pos : 0 < eps) {first second root other bound change : ℝ}
    (root_nonneg : 0 ≤ root) (other_nonneg : 0 ≤ other) (second_le : |second| ≤ bound)
    (moment : |first - second| ≤ change) (roots : |root - other| ≤ change) :
    |first / (root + eps) - second / (other + eps)| ≤ (1 / eps + bound / eps ^ 2) * change := by
  have change_nonneg := (abs_nonneg _).trans moment
  have bound_nonneg := (abs_nonneg _).trans second_le
  rw [direction_sub_eq eps_pos root_nonneg other_nonneg, add_mul (1 / eps)]
  refine (abs_sub _ _).trans (add_le_add ?_ ?_)
  · rw [abs_div, abs_of_pos (by positivity : 0 < root + eps), one_div_mul_eq_div]
    exact div_le_div₀ change_nonneg moment eps_pos (by linarith)
  · rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < (root + eps) * (other + eps)),
      div_mul_eq_mul_div]
    refine div_le_div₀ (by positivity) (mul_le_mul second_le roots (abs_nonneg _) bound_nonneg)
      (by positivity) ?_
    nlinarith

/-! The witnesses: `β = 1/8`, `growth = 2` and `fade = 3/4`. -/

example := abs_weightedAverage_le_of_fade (beta := 1 / 8) (growth := 2) (fade := 3 / 4) (step := 5)
  (value := fun _ => 1) (bound := fun _ => 1) (size := 1) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (fun _ => zero_le_one)
  (fun age => by simpa using pow_le_one₀ (n := age) (by norm_num : (0 : ℝ) ≤ 3 / 4) (by norm_num))
  fun past _ => by simpa using one_le_pow₀ (n := 5 - past) (one_le_two (α := ℝ))

example := rootAverage_le_of_fade (beta := 1 / 8) (growth := 2) (fade := 3 / 4) (step := 5)
  (value := fun _ => 1) (size := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) zero_le_one
  fun past _ => by simpa using one_le_pow₀ (n := 5 - past) (one_le_two (α := ℝ))

example := abs_direction_sub_le (eps := 1) one_pos (first := 1) (second := 0) (root := 1)
  (other := 0) (bound := 0) (change := 1) zero_le_one le_rfl (by simp) (by simp) (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
