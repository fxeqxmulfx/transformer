module

public import Transformer.TwoBases.SelfFound.TrainingAlternate

/-!
# A round of training is a best answer

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
round `alternate` of `TrainingDefs`. That file says that a round sets each function to the best one
while the other two are held. This file proves it, for every table.

* `correlation_le_answer`, `correlation_le_left`, `correlation_le_right`: each update of a round is
  the best function of size at most `1` for the other two.
* `correlation_le_alternate`: so a round never lowers the correlation of the unit with the table.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

section Any

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

omit [Fintype B] [Fintype C] in
lemma norm_pairing_le (first second : A → ℂ) :
    ‖∑ x, conj (first x) * second x‖ ≤ size first * size second := by
  refine (norm_sum_le _ _).trans ?_
  simp only [norm_mul, RCLike.norm_conj]
  exact Real.sum_mul_le_sqrt_mul_sqrt _ _ _

omit [Fintype B] [Fintype C] in
lemma pairing_normalized (function : A → ℂ) :
    (∑ x, conj (function x) * normalized function x).re = size function := by
  have h := star_dotProduct_self function
  simp only [dotProduct, Pi.star_apply, RCLike.star_def] at h
  simp only [normalized, Pi.smul_apply, smul_eq_mul, mul_left_comm _ ((size function : ℂ)⁻¹),
    ← mul_sum]
  rw [h, ← Complex.ofReal_inv, ← Complex.ofReal_mul, Complex.ofReal_re, sq, ← mul_assoc]
  exact inv_mul_mul_self _

omit [Fintype B] [Fintype C] in
lemma size_normalized_le (function : A → ℂ) : size (normalized function) ≤ 1 := by
  rw [normalized, size_smul, norm_inv, Complex.norm_real, Real.norm_of_nonneg (size_nonneg _)]
  exact inv_mul_le_one

omit [Fintype B] [Fintype C] in
lemma size_normalized {function : A → ℂ} (nonzero : function ≠ 0) :
    size (normalized function) = 1 := by
  rw [normalized, size_smul, norm_inv, Complex.norm_real, Real.norm_of_nonneg (size_nonneg _)]
  exact inv_mul_cancel₀ (size_pos nonzero).ne'

omit [Fintype B] [Fintype C] in
/-- The best function of size at most `1` for a pairing is the other one, scaled to size `1`. -/
lemma pairing_le_normalized (function : A → ℂ) {other : A → ℂ} (other_le : size other ≤ 1) :
    (∑ x, conj (function x) * other x).re ≤
      (∑ x, conj (function x) * normalized function x).re := by
  rw [pairing_normalized]
  exact (Complex.re_le_norm _).trans ((norm_pairing_le _ _).trans
    (mul_le_of_le_one_right (size_nonneg _) other_le))

variable (table : A → B → C → ℂ) (left : A → ℂ) (right : B → ℂ) (out : C → ℂ)

lemma correlation_eq_answer : correlation table (left, right, out) =
    (∑ c, conj (pullAnswer table left right c) * out c).re := by
  simp only [correlation, pullAnswer, map_sum, map_mul, Complex.conj_conj, sum_mul]
  refine congrArg _ (((sum_congr rfl fun i _ => ?_).trans sum_comm))
  rw [sum_comm]
  exact sum_congr rfl fun c _ => sum_congr rfl fun b _ => by ring

lemma correlation_eq_left : correlation table (left, right, out) =
    (∑ i, conj (pullLeft table right out i) * left i).re := by
  simp only [correlation, pullLeft, map_sum, map_mul, Complex.conj_conj, sum_mul]
  exact congrArg _ (sum_congr rfl fun i _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => by
    ring)

lemma correlation_eq_right : correlation table (left, right, out) =
    (∑ b, conj (pullRight table left out b) * right b).re := by
  simp only [correlation, pullRight, map_sum, map_mul, Complex.conj_conj, sum_mul]
  rw [sum_comm]
  exact congrArg _ (sum_congr rfl fun b _ => sum_congr rfl fun i _ => sum_congr rfl fun c _ => by
    ring)

variable {left right out}

/-- **The new function of the answer is the best one** for the other two functions. -/
theorem correlation_le_answer (out_le : size out ≤ 1) : correlation table (left, right, out) ≤
    correlation table (left, right, normalized (pullAnswer table left right)) := by
  rw [correlation_eq_answer, correlation_eq_answer]
  exact pairing_le_normalized _ out_le

example := correlation_le_answer (fun _ _ _ : Fin 2 => 1) (left := fun _ => 1) (right := fun _ => 1)
  (size_normalized_le fun _ : Fin 2 => 1)

/-- **The new function of the first input is the best one** for the other two functions. -/
theorem correlation_le_left (left_le : size left ≤ 1) : correlation table (left, right, out) ≤
    correlation table (normalized (pullLeft table right out), right, out) := by
  rw [correlation_eq_left, correlation_eq_left]
  exact pairing_le_normalized _ left_le

example := correlation_le_left (fun _ _ _ : Fin 2 => 1) (right := fun _ => 1) (out := fun _ => 1)
  (size_normalized_le fun _ : Fin 2 => 1)

/-- **The new function of the second input is the best one** for the other two functions. -/
theorem correlation_le_right (right_le : size right ≤ 1) : correlation table (left, right, out) ≤
    correlation table (left, normalized (pullRight table left out), out) := by
  rw [correlation_eq_right, correlation_eq_right]
  exact pairing_le_normalized _ right_le

example := correlation_le_right (fun _ _ _ : Fin 2 => 1) (left := fun _ => 1) (out := fun _ => 1)
  (size_normalized_le fun _ : Fin 2 => 1)

/-- **A round never lowers the correlation** of a unit of size at most `1`. -/
theorem correlation_le_alternate {unit : ProductUnit A B C} (left_le : size unit.1 ≤ 1)
    (right_le : size unit.2.1 ≤ 1) (out_le : size unit.2.2 ≤ 1) :
    correlation table unit ≤ correlation table (alternate table unit) :=
  ((correlation_le_answer table out_le).trans (correlation_le_left table left_le)).trans
    (correlation_le_right table right_le)

example :=
  let one := normalized fun _ : Fin 2 => 1
  have one_le : size one ≤ 1 := size_normalized_le _
  correlation_le_alternate (fun _ _ _ : Fin 2 => 1) (unit := (one, one, one)) one_le one_le one_le

end Any

end Transformer.TwoBases.SelfFound
