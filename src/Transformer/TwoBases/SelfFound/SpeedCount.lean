module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.SelfFound.SpeedStage

/-!
# How many steps make up for the growth from unit to unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed.

Every unit may take the layer `growthOf reach` times farther from an exact residual than the units
before it did. Over the `97 + 97` units of the two layers this is less than `growthOf reach ^ 196`.
`shrink_pow_le`: let `total` bound the sums of the three squared sizes of all starts, and let `own`
be this sum for one unit. With `W` for `total + 5` and `w` for `own + 5`, at least
`600 * w * W * (number + 1) / featureMass` steps after a quarter is missing make the rest so small
that this growth does no harm. The growth is less than `exp (11 / 10 * W)` per unit
(`growth_sq_le`), and the steps win a factor of more than `exp (- 450 * W)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

variable {featureMass mass own total rate : ℝ}

lemma growth_facts (total_nonneg : 0 ≤ total) : 186 ≤ growthOf (reachOf total 5) ∧
    reachOf total 5 ^ 3 ≤ growthOf (reachOf total 5) := by
  obtain ⟨-, -, large⟩ := reach_facts total_nonneg
  unfold growthOf
  constructor <;> linarith

/-- **The growth per unit** is less than an exponential of the size of the starts. -/
lemma growth_sq_le (total_nonneg : 0 ≤ total) :
    growthOf (reachOf total 5) ^ 2 ≤ Real.exp (11 / 5 * (total + 5)) := by
  have square := (reach_facts total_nonneg).1
  have own : growthOf (reachOf total 5) ^ 2 = 288 * (total + 5) ^ 3 := by
    rw [growthOf, mul_pow, ← pow_mul, show 3 * 2 = 2 * 3 from rfl, pow_mul, square]
    ring
  have eleven : (36000 : ℝ) ≤ Real.exp 11 := by
    have h := pow_le_pow_left₀ (by norm_num) (show (27 / 10 : ℝ) ≤ Real.exp 1 by
      linarith [Real.exp_one_gt_d9]) 11
    rw [← Real.exp_natCast_mul] at h
    norm_num at h ⊢
    linarith
  have rest : (1 + total / 5) ^ 3 ≤ Real.exp (11 / 5 * total) := by
    have h := pow_le_pow_left₀ (by positivity) (show 1 + total / 5 ≤ Real.exp (11 / 15 * total) by
      linarith [Real.add_one_le_exp (11 / 15 * total)]) 3
    rw [← Real.exp_natCast_mul] at h
    refine h.trans_eq (congrArg _ ?_)
    push_cast
    ring
  rw [own, show 11 / 5 * (total + 5) = 11 + 11 / 5 * total by ring, Real.exp_add]
  refine le_trans (le_of_eq ?_) (mul_le_mul eleven rest (by positivity) (by positivity))
  ring

/-- **Enough steps make up for the growth over all units.** -/
lemma shrink_pow_le (numbers : LayerNumbers featureMass mass) (own_nonneg : 0 ≤ own)
    (total_nonneg : 0 ≤ total) {number steps : ℕ}
    (small : 64 * featureMass * (own + 5) ^ 2 ≤ number + 1)
    (enough : 600 * (own + 5) * (total + 5) * (number + 1) ≤ featureMass * steps) :
    5 * ((1 - shrinkOf featureMass mass (reachOf own 5) (1 / ((number : ℝ) + 1))) ^ steps *
      (featureMass * mass / 8)) ≤ (1 / growthOf (reachOf total 5) ^ 196) ^ 2 := by
  have number_pos : 0 < (number : ℝ) + 1 := by positivity
  have wide : 0 < total + 5 := by linarith
  have wide_own : 0 < own + 5 := by linarith
  have gain_pos : 0 < featureMass := by linarith [numbers.one_le]
  have mass_pos : 0 < mass := by linarith [numbers.mass_ge]
  obtain ⟨shrink_pos, shrink_le⟩ := numbers.shrink_mem (rate := 1 / ((number : ℝ) + 1)) own_nonneg
    (by positivity) (by
      rw [mul_one_div]
      exact div_le_one_of_le₀ small number_pos.le)
  set shrink := shrinkOf featureMass mass (reachOf own 5) (1 / ((number : ℝ) + 1)) with shrink_eq
  have growth_pos : 0 < growthOf (reachOf total 5) := by linarith [(growth_facts total_nonneg).1]
  have many : 450 * (total + 5) ≤ steps * shrink := by
    have value : steps * shrink =
        mass * (featureMass * steps) / (128 * (own + 5) * ((number : ℝ) + 1)) := by
      rw [shrink_eq, shrinkOf, (reach_facts own_nonneg).1]
      field_simp
      ring
    rw [value, le_div_iff₀ (by positivity)]
    have one := mul_le_mul numbers.mass_ge enough (by positivity) mass_pos.le
    refine le_trans (le_of_eq ?_) one
    ring
  have decay : (1 - shrink) ^ steps ≤ Real.exp (-(450 * (total + 5))) := by
    refine (pow_le_pow_left₀ (by linarith) (Real.one_sub_le_exp_neg shrink) steps).trans ?_
    rw [← Real.exp_natCast_mul]
    exact Real.exp_le_exp.mpr (by linarith)
  have nine : 5 * (featureMass * mass / 8) ≤ Real.exp 9 := by
    have h := pow_le_pow_left₀ (by norm_num) (show (27 / 10 : ℝ) ≤ Real.exp 1 by
      linarith [Real.exp_one_gt_d9]) 9
    rw [← Real.exp_natCast_mul] at h
    norm_num at h
    have := mul_le_mul numbers.le numbers.mass_le mass_pos.le (by norm_num)
    linarith
  have growth := pow_le_pow_left₀ (by positivity) (growth_sq_le total_nonneg) 196
  rw [← Real.exp_natCast_mul, ← pow_mul] at growth
  have inverse : Real.exp (-(((196 : ℕ) : ℝ) * (11 / 5 * (total + 5)))) ≤
      (1 / growthOf (reachOf total 5) ^ 196) ^ 2 := by
    rw [Real.exp_neg, div_pow, one_pow, ← pow_mul, ← one_div]
    exact one_div_le_one_div_of_le (by positivity) growth
  refine le_trans ?_ inverse
  calc _ = (1 - shrink) ^ steps * (5 * (featureMass * mass / 8)) := by ring
    _ ≤ Real.exp (-(450 * (total + 5))) * Real.exp 9 :=
        mul_le_mul decay nine (by positivity) (Real.exp_nonneg _)
    _ ≤ _ := by
        rw [← Real.exp_add]
        refine Real.exp_le_exp.mpr ?_
        push_cast
        linarith

end Transformer.TwoBases.SelfFound
