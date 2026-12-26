module

public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Products of parts against the mean of their squares

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*. A way through a network of
product units multiplies several parts. `partSize` is the Euclidean size of a part, and
`sum_mul_three_le` bounds the products of three parts, summed over the units of a layer, by the
third power of the root mean square of the sizes. The number of units does not enter: a sum of cubes
is at most the cube of the sum.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset

/-- The Euclidean size of a part. -/
noncomputable def partSize {index : Type*} [Fintype index] (part : index → ℂ) : ℝ :=
  √(∑ place, ‖part place‖ ^ 2)

section Size

variable {index other : Type*} [Fintype index] [Fintype other]

lemma partSize_nonneg (part : index → ℂ) : 0 ≤ partSize part := Real.sqrt_nonneg _

lemma sq_partSize (part : index → ℂ) : partSize part ^ 2 = ∑ place, ‖part place‖ ^ 2 :=
  Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)

/-- The size of a part that is `0` but at one place. -/
lemma partSize_single [DecidableEq index] (here : index) (value : ℂ) :
    partSize (fun place => if place = here then value else 0) = ‖value‖ := by
  have single (place : index) : ‖if place = here then value else 0‖ ^ 2 =
      if place = here then ‖value‖ ^ 2 else 0 := by
    split_ifs <;> simp
  rw [partSize, sum_congr rfl fun place _ => single place, sum_ite_eq' univ here,
    ite_eq_left (mem_univ _), Real.sqrt_sq (norm_nonneg _)]

/-- The size of a product of two functions is the product of their sizes. -/
lemma partSize_mul (first : index → ℂ) (second : other → ℂ) :
    √(∑ place, ∑ next, ‖first place * second next‖ ^ 2) = partSize first * partSize second := by
  rw [partSize, partSize, ← Real.sqrt_mul (sum_nonneg fun _ _ => sq_nonneg _), sum_mul_sum]
  simp only [norm_mul, mul_pow]

lemma norm_sum_mul_le_partSize (first second : index → ℂ) :
    ‖∑ place, first place * second place‖ ≤ partSize first * partSize second :=
  calc _ ≤ ∑ place, ‖first place‖ * ‖second place‖ :=
        (norm_sum_le _ _).trans_eq (sum_congr rfl fun _ _ => norm_mul _ _)
    _ ≤ _ := Real.sum_mul_le_sqrt_mul_sqrt _ _ _

/-- The mean of three squares bounds the product of the three numbers. -/
lemma mul_three_le {first second third : ℝ} (first_nonneg : 0 ≤ first) (second_nonneg : 0 ≤ second)
    (third_nonneg : 0 ≤ third) :
    first * second * third ≤ √((first ^ 2 + second ^ 2 + third ^ 2) / 3) ^ 3 := by
  have means {one two three : ℝ} (one_nonneg : 0 ≤ one) (two_nonneg : 0 ≤ two)
      (three_nonneg : 0 ≤ three) : one * two * three ≤ ((one + two + three) / 3) ^ 3 := by
    nlinarith [mul_nonneg one_nonneg (sq_nonneg (two - three)),
      mul_nonneg two_nonneg (sq_nonneg (three - one)),
      mul_nonneg three_nonneg (sq_nonneg (one - two)),
      mul_nonneg one_nonneg (sq_nonneg (one - two)),
      mul_nonneg one_nonneg (sq_nonneg (three - one)),
      mul_nonneg two_nonneg (sq_nonneg (one - two)),
      mul_nonneg two_nonneg (sq_nonneg (two - three)),
      mul_nonneg three_nonneg (sq_nonneg (three - one)),
      mul_nonneg three_nonneg (sq_nonneg (two - three))]
  refine (pow_le_pow_iff_left₀ (by positivity) (by positivity) two_ne_zero).1 ?_
  rw [← pow_mul, mul_comm 3 2, pow_mul, Real.sq_sqrt (by positivity), mul_pow, mul_pow]
  exact means (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)

/-- The same for a sum over the units of a layer. -/
lemma sum_mul_three_le {first second third : index → ℝ} (first_nonneg : ∀ unit, 0 ≤ first unit)
    (second_nonneg : ∀ unit, 0 ≤ second unit) (third_nonneg : ∀ unit, 0 ≤ third unit) :
    ∑ unit, first unit * second unit * third unit ≤
      √(∑ unit, (first unit ^ 2 + second unit ^ 2 + third unit ^ 2) / 3) ^ 3 := by
  set share := fun unit => (first unit ^ 2 + second unit ^ 2 + third unit ^ 2) / 3
  have share_nonneg (unit : index) : 0 ≤ share unit := by positivity
  have total_nonneg : 0 ≤ ∑ unit, share unit := sum_nonneg fun unit _ => share_nonneg unit
  have cube {value : ℝ} (nonneg : 0 ≤ value) : √value ^ 3 = value * √value := by
    rw [pow_succ, Real.sq_sqrt nonneg]
  calc _ ≤ ∑ unit, share unit * √(∑ unit, share unit) := sum_le_sum fun unit _ => by
        refine (mul_three_le (first_nonneg unit) (second_nonneg unit) (third_nonneg unit)).trans ?_
        rw [cube (share_nonneg unit)]
        exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt
          (single_le_sum (fun unit _ => share_nonneg unit) (mem_univ unit))) (share_nonneg unit)
    _ = _ := by rw [← sum_mul, cube total_nonneg]

end Size

example : ∑ _unit : Fin 2, (1 : ℝ) * 2 * 3 ≤
    √(∑ _unit : Fin 2, ((1 : ℝ) ^ 2 + 2 ^ 2 + 3 ^ 2) / 3) ^ 3 :=
  sum_mul_three_le (fun _ => zero_le_one) (fun _ => zero_le_two) fun _ => zero_le_three

end Transformer.TwoBases.Standstill
