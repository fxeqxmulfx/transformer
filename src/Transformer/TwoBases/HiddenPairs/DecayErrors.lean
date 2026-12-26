module

public import Transformer.TwoBases.HiddenPairs.FewSeen
public import Transformer.TwoBases.HiddenPairs.Trade

/-!
# The seen pairs with one answer, read with a test function

Source: the bookkeeping of `DecayLevels`, for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*.

* `sum_units_test`: the units of a layer, summed over the seen pairs with the answer `z` and read with a
  test function of the candidates, give the number of these pairs times the value of the test function at
  `z`, and what the errors of the layer give.
* `norm_sum_seenOn_le`, `norm_sum_error_test_le`: Cauchy–Schwarz for one unit and for the errors.
* `sum_sqrt_lineMisfit_le`: the errors of all answers together, against the misfit.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]

/-- What a unit makes of the seen pairs with one answer, against the squares of its products there. -/
lemma norm_sum_seenOn_le (seen : Finset (G × G)) (first second : G → ℂ) (z : G) :
    ‖∑ pair ∈ seenOn seen 2 z, first pair.1 * second pair.2‖ ≤
      √(#(seenOn seen 2 z)) * √(∑ x, ‖first x * second (z - x)‖ ^ 2) := by
  rw [← Real.sqrt_mul (Nat.cast_nonneg _)]
  refine Real.le_sqrt_of_sq_le ?_
  have few : ∑ pair ∈ seenOn seen 2 z, ‖first pair.1 * second pair.2‖ ^ 2 ≤
      ∑ x, ‖first x * second (z - x)‖ ^ 2 := by
    rw [← sum_onLine_two fun pair => ‖first pair.1 * second pair.2‖ ^ 2]
    exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _
  refine (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2).trans ?_
  exact sq_sum_le_card_mul_sum_sq.trans (mul_le_mul_of_nonneg_left few (Nat.cast_nonneg _))

/-- The squared errors of the seen pairs with one answer. -/
noncomputable def lineMisfit (seen : Finset (G × G)) (left right out : k → G → ℂ) (z : G) : ℝ :=
  ∑ pair ∈ seenOn seen 2 z, ∑ w, ‖error left right out pair.1 pair.2 w‖ ^ 2

/-- The roots of the squared errors, answer by answer. -/
lemma sum_sqrt_lineMisfit_le (seen : Finset (G × G)) (left right out : k → G → ℂ) :
    ∑ z, √(lineMisfit seen left right out z) ≤
      √(Fintype.card G) * √(misfit seen left right out) := by
  have nonneg (z : G) : 0 ≤ lineMisfit seen left right out z :=
    sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have total : ∑ z, lineMisfit seen left right out z = misfit seen left right out := by
    simp only [lineMisfit, seenOn, sum_filter]
    rw [sum_lines 2, ← sum_filter, filter_mem_eq_inter, univ_inter, misfit]
  have bound := Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ : G => (1 : ℝ))
    fun z => √(lineMisfit seen left right out z)
  simpa only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one, Real.sq_sqrt (nonneg _),
    total] using bound

/-- The seen pairs with one answer, read with a test function, are the units read with it, less what the
errors give. -/
lemma sum_units_test (seen : Finset (G × G)) (left right out : k → G → ℂ) (test : G → ℂ) (z : G) :
    ∑ j, (∑ pair ∈ seenOn seen 2 z, left j pair.1 * right j pair.2) * ∑ w, out j w * test w =
      #(seenOn seen 2 z) * test z +
        ∑ pair ∈ seenOn seen 2 z, ∑ w, error left right out pair.1 pair.2 w * test w := by
  have pair_value (pair : G × G) (mem : pair ∈ seenOn seen 2 z) :
      ∑ j, left j pair.1 * right j pair.2 * ∑ w, out j w * test w =
        test z + ∑ w, error left right out pair.1 pair.2 w * test w := by
    have answer : pair.1 + pair.2 = z := mem_onLine.mp (mem_filter.mp mem).1
    calc _ = ∑ w, unitScores left right out pair.1 pair.2 w * test w := by
          simp only [unitScores, mul_sum, sum_mul]
          rw [sum_comm]
          exact sum_congr rfl fun w _ => sum_congr rfl fun j _ => by ring
      _ = _ := by
          simp only [error, sub_mul, sum_sub_distrib, answer, ite_mul, one_mul, zero_mul, sum_ite_eq',
            mem_univ, ite_true]
          ring
  simp only [sum_mul]
  rw [sum_comm, sum_congr rfl pair_value, sum_add_distrib, sum_const, nsmul_eq_mul]

/-- What the errors of one answer give with a test function of size at most `1`. -/
lemma norm_sum_error_test_le (seen : Finset (G × G)) (left right out : k → G → ℂ) {test : G → ℂ}
    (test_size : ∑ w, ‖test w‖ ^ 2 ≤ 1) (z : G) :
    ‖∑ pair ∈ seenOn seen 2 z, ∑ w, error left right out pair.1 pair.2 w * test w‖ ≤
      √(#(seenOn seen 2 z)) * √(lineMisfit seen left right out z) := by
  have one (pair : G × G) : ‖∑ w, error left right out pair.1 pair.2 w * test w‖ ≤
      √(∑ w, ‖error left right out pair.1 pair.2 w‖ ^ 2) := by
    have bound := norm_sum_star_mul_le univ
      (fun w => star (error left right out pair.1 pair.2 w)) test
    simp only [star_star, norm_star] at bound
    exact bound.trans (mul_le_of_le_one_right (Real.sqrt_nonneg _) (Real.sqrt_le_one.mpr test_size))
  refine (norm_sum_le _ _).trans ((sum_le_sum fun pair _ => one pair).trans ?_)
  have bound := Real.sum_mul_le_sqrt_mul_sqrt (seenOn seen 2 z) (fun _ => (1 : ℝ))
    fun pair => √(∑ w, ‖error left right out pair.1 pair.2 w‖ ^ 2)
  simpa only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one, lineMisfit,
    Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)] using bound

end Transformer.TwoBases.HiddenPairs
