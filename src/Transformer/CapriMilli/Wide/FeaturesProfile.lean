module

public import Transformer.CapriMilli.Wide.FeaturesTail

/-!
# Stretched copies of the activation are linearly independent

Part of target T9a. Source of the activation: `experiments/capri_milli_v3/capri_milli_v3.cu`,
`f(x) = c tanh(x / c) σ(x)`.

A unit that reads a question as the number `slope · time` gives `f(slope · time)`. For different
slopes, none of them zero, these functions of `time` are linearly independent
(`linearIndependent_boundedSilu`), so units can be chosen that tell any finite set of questions
apart (`FeaturesUnits.lean`).

The activation mixes the growths of positive and negative slopes, so its odd part
`c tanh(x / c) / 2` and its even part `c tanh(x / c) tanh(x / 2) / 2` are used one after the other:
by `FeaturesTail.lean` the first gives that the difference and the second that the sum of the
coefficients of `slope` and `-slope` is zero.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Transformer.CapriMilli.V3 (boundedSilu tanh_eq_sigmoid)

variable {index : Type*} [Fintype index]

/-- **Stretched copies of the activation are linearly independent**: for different slopes, none of
them zero, no combination of the functions `f (slope · time)` vanishes for all `time`. -/
theorem linearIndependent_boundedSilu {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {slope : index → ℝ} (different : Function.Injective slope) (nonzero : ∀ item, slope item ≠ 0) :
    LinearIndependent ℝ fun (item : index) (time : ℝ) =>
      boundedSilu activationBound (slope item * time) := by
  refine Fintype.linearIndependent_iff.2 fun coefficient relation chosen => ?_
  have vanishes (time : ℝ) : ∑ item, coefficient item *
      boundedSilu activationBound (slope item * time) = 0 := by
    simpa using congrFun relation time
  have speed_pos (item : index) : 0 < |slope item| := abs_pos.2 (nonzero item)
  have flipped (item : index) (time : ℝ) : Real.sigmoid (slope item * -time) =
      1 - Real.sigmoid (slope item * time) := by rw [mul_neg, Real.sigmoid_neg]
  have turned (item : index) (time : ℝ) : Real.tanh (slope item * -time / activationBound) =
      -Real.tanh (slope item * time / activationBound) := by
    rw [mul_neg, neg_div, Real.tanh_neg]
  have direction (item : index) (width time : ℝ) : Real.tanh (slope item * time / width) =
      slope item / |slope item| * Real.tanh (|slope item| * time / width) := by
    rcases abs_cases (slope item) with ⟨same, _⟩ | ⟨same, _⟩
    · rw [same, div_self (nonzero item), one_mul]
    · rw [same, div_neg, div_self (nonzero item), neg_mul (slope item), neg_div, Real.tanh_neg,
        neg_mul_neg, one_mul]
  have odd := fiber_sum_eq_zero_of_tail (div_pos two_pos bound_pos) two_ne_zero
    (tendsto_tanh_tail bound_pos) speed_pos
    (coefficient := fun item => coefficient item * (slope item / |slope item|)) (fun time => by
      have difference := (congrArg₂ (· - ·) (vanishes time) (vanishes (-time))).trans (sub_self 0)
      rw [← mul_right_inj' bound_pos.ne', mul_zero, ← difference, ← Finset.sum_sub_distrib,
        Finset.mul_sum]
      refine Finset.sum_congr rfl fun item _ => ?_
      rw [boundedSilu, boundedSilu, flipped, turned, mul_assoc (coefficient item), ← direction]
      ring) chosen
  obtain ⟨size, size_ne, tail⟩ := tendsto_product_tail bound_pos
  have even := fiber_sum_eq_zero_of_tail (lt_min (div_pos two_pos bound_pos) one_pos) size_ne tail
    speed_pos (coefficient := coefficient) (fun time => by
      have total := (congrArg₂ (· + ·) (vanishes time) (vanishes (-time))).trans (add_zero 0)
      rw [← mul_right_inj' bound_pos.ne', mul_zero, ← total, ← Finset.sum_add_distrib,
        Finset.mul_sum]
      refine Finset.sum_congr rfl fun item _ => ?_
      have square : (slope item / |slope item|) * (slope item / |slope item|) = 1 := by
        rw [div_mul_div_comm, abs_mul_abs_self,
          div_self (mul_ne_zero (nonzero item) (nonzero item))]
      have half := direction item 2 time
      rw [tanh_eq_sigmoid, show 2 * (slope item * time / 2) = slope item * time by ring] at half
      rw [boundedSilu, boundedSilu, flipped, turned, direction item activationBound]
      linear_combination (-coefficient item * activationBound * (slope item / |slope item|) *
        Real.tanh (|slope item| * time / activationBound)) * half + (-coefficient item *
        activationBound * Real.tanh (|slope item| * time / activationBound) *
        Real.tanh (|slope item| * time / 2)) * square) chosen
  have both : ∑ item with |slope item| = |slope chosen|, coefficient item *
      (1 + slope item / |slope item| * (slope chosen / |slope chosen|)) = 0 := by
    calc _ = ∑ item with |slope item| = |slope chosen|, coefficient item +
          (∑ item with |slope item| = |slope chosen|, coefficient item *
            (slope item / |slope item|)) * (slope chosen / |slope chosen|) := by
          rw [Finset.sum_mul, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun item _ => by ring
      _ = 0 := by rw [odd, even, zero_mul, add_zero]
  rw [Finset.sum_eq_single_of_mem chosen (by simp)] at both
  · rw [div_mul_div_comm, abs_mul_abs_self,
      div_self (mul_ne_zero (nonzero chosen) (nonzero chosen))] at both
    linarith
  · intro item member other
    have opposite : slope item = -slope chosen :=
      (abs_eq_abs.1 (Finset.mem_filter.1 member).2).resolve_left fun same => other (different same)
    rw [opposite, abs_neg, neg_div, neg_mul, div_mul_div_comm, abs_mul_abs_self,
      div_self (mul_ne_zero (nonzero chosen) (nonzero chosen))]
    ring

/-! The witnesses, with the two slopes `1` and `-1`, whose growths coincide. -/

example := linearIndependent_boundedSilu (activationBound := 6) (by norm_num) (slope := ![1, -1])
  (fun first second same => by
    fin_cases first <;> fin_cases second <;> first | rfl | norm_num at same)
  (fun item => by fin_cases item <;> norm_num)

end Transformer.CapriMilli.Wide
