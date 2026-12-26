module

public import Transformer.TwoBases.TablePrice.Pairing

/-!
# What one unit gets out of weighed pairs

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; the bounds that `Pairing.lean`
asks for.

* `norm_weighedPairing_le`: a unit gets at most its sizes times the root of the largest sum of the
  squares of the weights, over the pairs with one answer whose `x` the unit reads.
* `onSeen`: the weight `1` on every seen pair.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

section Pairs

variable {G : Type*} [DecidableEq G]

/-- The weight `1` on every seen pair. -/
def onSeen (seen : Finset (G × G)) (pair : G × G) : ℝ := if pair ∈ seen then 1 else 0

lemma sum_onSeen [Fintype G] (seen : Finset (G × G)) : ∑ pair, onSeen seen pair = #seen := by
  simp [onSeen]

lemma onSeen_nonneg (seen : Finset (G × G)) (pair : G × G) : 0 ≤ onSeen seen pair := by
  unfold onSeen
  split_ifs <;> norm_num

lemma onSeen_sq_le (seen : Finset (G × G)) (pair : G × G) : onSeen seen pair ^ 2 ≤ 1 := by
  unfold onSeen
  split_ifs <;> norm_num

lemma onSeen_hidden (seen : Finset (G × G)) : ∀ pair ∉ seen, onSeen seen pair = 0 :=
  fun _ outside => ite_eq_right outside

end Pairs

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The pairing sorted by the answer. -/
lemma weighedPairing_eq_sum (weight : G × G → ℝ) (left right out : G → ℂ) :
    weighedPairing weight left right out =
      ∑ answer, (∑ x, weight (x, answer - x) * (left x * right (answer - x))) * out answer := by
  simp only [weighedPairing, Fintype.sum_prod_type, sum_mul]
  rw [Finset.sum_comm (s := (univ : Finset G)) (t := (univ : Finset G))
    (f := fun answer x =>
      (weight (x, answer - x) : ℂ) * (left x * right (answer - x)) * out answer)]
  refine sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp (Equiv.addLeft x) fun answer =>
    (weight (x, answer - x) : ℂ) * (left x * right (answer - x)) * out answer]
  refine sum_congr rfl fun c _ => ?_
  simp only [Equiv.coe_addLeft, add_sub_cancel_left]
  ring

/-- `x` and `c` may trade places. -/
lemma weighedPairing_swap (weight : G × G → ℝ) (left right out : G → ℂ) :
    weighedPairing (fun pair => weight pair.swap) right left out =
      weighedPairing weight left right out := by
  rw [weighedPairing, weighedPairing, ← Equiv.sum_comp (Equiv.prodComm G G)]
  refine sum_congr rfl fun pair _ => ?_
  simp only [Equiv.prodComm_apply, Prod.swap_swap, Prod.fst_swap, Prod.snd_swap]
  rw [add_comm pair.2, mul_comm (right _)]

open Classical in
/-- **What a unit gets out of the weighed pairs**: at most the root of the largest sum of the
squares of the weights over the pairs with one answer whose `x` it reads, times its sizes. -/
theorem norm_weighedPairing_le {weight : G × G → ℝ} {left right out : G → ℂ} {limit : ℝ}
    (line : ∀ answer, ∑ x with left x ≠ 0, weight (x, answer - x) ^ 2 ≤ limit) :
    ‖weighedPairing weight left right out‖ ≤
      √limit * (size left * size right * size out) := by
  set products : G → ℂ := fun answer =>
    ∑ x, weight (x, answer - x) * (left x * right (answer - x)) with products_def
  have limit_nonneg : 0 ≤ limit := (sum_nonneg fun _ _ => sq_nonneg _).trans (line 0)
  have square : ∀ answer, ‖products answer‖ ^ 2 ≤
      limit * ∑ x, ‖left x * right (answer - x)‖ ^ 2 := fun answer => by
    have reads : products answer = ∑ x with left x ≠ 0,
        weight (x, answer - x) * (left x * right (answer - x)) :=
      (sum_filter_of_ne (p := fun x => left x ≠ 0) fun x _ nonzero (zero : left x = 0) =>
        nonzero (by rw [zero]; ring)).symm
    calc ‖products answer‖ ^ 2
        ≤ (∑ x with left x ≠ 0, |weight (x, answer - x)| * ‖left x * right (answer - x)‖) ^ 2 := by
          rw [reads]
          refine pow_le_pow_left₀ (norm_nonneg _) ((norm_sum_le _ _).trans_eq ?_) 2
          exact sum_congr rfl fun x _ => by rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ (∑ x with left x ≠ 0, |weight (x, answer - x)| ^ 2) *
          ∑ x with left x ≠ 0, ‖left x * right (answer - x)‖ ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
      _ ≤ limit * ∑ x, ‖left x * right (answer - x)‖ ^ 2 := by
          refine mul_le_mul ?_ (sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _)
            (sum_nonneg fun _ _ => sq_nonneg _) limit_nonneg
          simpa only [sq_abs] using line answer
  have total : √(∑ answer, ‖products answer‖ ^ 2) ≤ √limit * (size left * size right) := by
    have sizes := mul_nonneg (zero_le_size left) (zero_le_size right)
    rw [Real.sqrt_le_left (by positivity), mul_pow, Real.sq_sqrt limit_nonneg, mul_pow,
      ← sum_meeting_squares, mul_sum]
    exact sum_le_sum fun answer _ => square answer
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun answer => star (products answer)) out
  simp only [star_star, norm_star] at h
  rw [weighedPairing_eq_sum]
  calc _ ≤ √limit * (size left * size right) * size out :=
        h.trans (mul_le_mul_of_nonneg_right total (zero_le_size out))
    _ = _ := by ring

/-! The witness: one unit on the group of one element, at its only pair. -/

example : (1 - 1 / (Fintype.card (ZMod 1) : ℝ)) * ∑ _pair : ZMod 1 × ZMod 1, (1 : ℝ) ≤
    √(Fintype.card (ZMod 1) : ℝ) * (Layer.ofUnits (k := Unit) (fun _ => 1) (fun _ => 1)
      (fun _ => 1) : Layer (ZMod 1)).price :=
  Layer.Leads.weight_le_price (seen := univ) (weight := fun _ => 1)
    (fun _ _ answer wrong => (wrong (Subsingleton.elim _ _)).elim) (fun _ => zero_le_one)
    (fun pair outside => (outside (mem_univ pair)).elim) fun j =>
      (Complex.re_le_norm _).trans ((norm_weighedPairing_le (limit := Fintype.card (ZMod 1))
        fun _ => by
          simp only [one_pow, sum_const, nsmul_eq_mul, mul_one]
          exact_mod_cast card_le_univ _).trans (mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (size_centered_le _)
              (mul_nonneg (zero_le_size _) (zero_le_size _))) (Real.sqrt_nonneg _)))

end Transformer.TwoBases.TablePrice
