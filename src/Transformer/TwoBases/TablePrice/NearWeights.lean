module

public import Transformer.TwoBases.TablePrice.HiddenLift

/-!
# A lower bound from weights that are nearly one number at the hidden pairs

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The seen pairs have weights that are not negative, and the hidden ones a weight `-sunk` up to a
small error. What a layer lifts is then paid as if the hidden weights were `-sunk`, but for the
error times `√|G|` in the factor of the price.

* `sum_mul_lift_le`: what any weights get out of the lifts of a layer, by their largest square.
* `seen_weight_le_price_add`: the bound for the lifts of the seen answers, for any layer.
* `Layer.Leads.weight_le_price_add`: the bound for a layer that leads by `1` at the seen pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The weighed lifts of a layer, unit by unit. -/
lemma sum_re_weighedPairing (layer : Layer G) (weight : G × G → ℝ) :
    ∑ j, (weighedPairing weight (layer.left j) (layer.right j) (centered (layer.out j))).re =
      ∑ pair, weight pair * layer.lift pair := by
  have h := congrArg Complex.re (sum_weighedPairing layer weight)
  rw [Complex.re_sum, Complex.re_sum] at h
  simp only [Complex.re_ofReal_mul] at h
  exact h

/-- What one unit gets out of the weighed pairs, by the lifts that it gives alone. -/
lemma re_weighedPairing_eq_sum_lift (weight : G × G → ℝ) (left right out : G → ℂ) :
    (weighedPairing weight left right (centered out)).re = ∑ pair, weight pair *
      (Layer.ofUnits (k := Unit) (fun _ => left) (fun _ => right) fun _ => out).lift pair := by
  rw [← sum_re_weighedPairing]
  exact ((Equiv.sum_comp (Fintype.equivFin Unit).symm fun _ =>
    (weighedPairing weight left right (centered out)).re).trans (by simp)).symm

/-- Weights of absolute value at most `most` get at most `√|G|` times it times the price out of
the lifts of a layer. -/
lemma sum_mul_lift_le (layer : Layer G) {weight : G × G → ℝ} {most : ℝ} (most_nonneg : 0 ≤ most)
    (small : ∀ pair, |weight pair| ≤ most) :
    ∑ pair, weight pair * layer.lift pair ≤ √(Fintype.card G : ℝ) * most * layer.price := by
  classical
  have root : √(Fintype.card G * most ^ 2 : ℝ) = √(Fintype.card G : ℝ) * most := by
    rw [Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq most_nonneg]
  rw [← sum_re_weighedPairing, Layer.price, mul_sum, ← root]
  refine sum_le_sum fun j _ => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_weighedPairing_le fun answer => ?_)
  refine (sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _).trans ((sum_le_card_nsmul _ _ (most ^ 2)
    fun x _ => ?_).trans_eq ?_)
  · rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (small _) 2
  · rw [card_univ, nsmul_eq_mul]

variable [DecidableEq G] {seen : Finset (G × G)} {layer : Layer G}

/-- The lifts of some of the answers are at most `√|G|` times the price. -/
lemma sum_lift_mem_le (layer : Layer G) (some : Finset (G × G)) :
    ∑ pair ∈ some, layer.lift pair ≤ √(Fintype.card G : ℝ) * layer.price := by
  have h := sum_mul_lift_le layer (weight := fun pair => if pair ∈ some then 1 else 0) zero_le_one
    fun pair => by split_ifs <;> simp
  simpa only [ite_mul, one_mul, zero_mul, sum_ite_mem, univ_inter, mul_one] using h

omit [DecidableEq G] in
/-- What a layer that leads by `1` lifts the seen answers by, each with its weight. -/
lemma Layer.Leads.weight_le_sum_seen (leads : layer.Leads seen) {weight : G × G → ℝ}
    (nonneg : ∀ pair ∈ seen, 0 ≤ weight pair) : (1 - 1 / (Fintype.card G : ℝ)) *
      ∑ pair ∈ seen, weight pair ≤ ∑ pair ∈ seen, weight pair * layer.lift pair := by
  rw [mul_sum]
  refine sum_le_sum fun pair member => ?_
  rw [mul_comm]
  exact mul_le_mul_of_nonneg_left (leads.le_lift member) (nonneg pair member)

/-- **What any layer pays for its lifts, by weights that are nearly `-sunk` at the hidden pairs.**
`units` sums up that no unit gets more than `bound` times its sizes out of the weights. The layer
need not lead at a single pair. -/
theorem seen_weight_le_price_add (layer : Layer G) {weight : G × G → ℝ} {sunk error bound : ℝ}
    (error_nonneg : 0 ≤ error) (near : ∀ pair ∉ seen, |weight pair + sunk| ≤ error)
    (units : ∑ pair, weight pair * layer.lift pair ≤ bound * layer.price) :
    ∑ pair ∈ seen, weight pair * layer.lift pair ≤
      (bound + √(Fintype.card G : ℝ) * error) * layer.price +
        sunk * ∑ pair ∈ seenᶜ, layer.lift pair := by
  set wrong : G × G → ℝ := fun pair => if pair ∈ seen then 0 else -(weight pair + sunk)
    with wrong_def
  have on_seen : ∀ pair ∈ seen, wrong pair = 0 := fun pair member => ite_eq_left member
  have on_hidden : ∀ pair ∈ seenᶜ, wrong pair = -(weight pair + sunk) := fun pair member =>
    ite_eq_right (mem_compl.mp member)
  have errors := sum_mul_lift_le layer error_nonneg (weight := wrong) fun pair => by
    by_cases member : pair ∈ seen
    · rw [on_seen pair member, abs_zero]
      exact error_nonneg
    · rw [on_hidden pair (mem_compl.mpr member), abs_neg]
      exact near pair member
  have hidden_lifts : ∑ pair ∈ seenᶜ, weight pair * layer.lift pair =
      -(∑ pair, wrong pair * layer.lift pair) - sunk * ∑ pair ∈ seenᶜ, layer.lift pair := by
    have none : ∑ pair ∈ seen, wrong pair * layer.lift pair = 0 :=
      sum_eq_zero fun pair member => by rw [on_seen pair member, zero_mul]
    rw [← sum_add_sum_compl seen fun pair => wrong pair * layer.lift pair, none, zero_add, mul_sum,
      ← sum_neg_distrib, ← sum_sub_distrib]
    refine sum_congr rfl fun pair member => ?_
    rw [on_hidden pair member]
    ring
  rw [← sum_add_sum_compl seen, hidden_lifts] at units
  linarith

omit [AddCommGroup G] in
/-- What weights that are nearly `-sunk` at the hidden pairs sum to at the seen ones. -/
lemma abs_sum_seen_weight_sub_le {weight : G × G → ℝ} {sunk error : ℝ}
    (near : ∀ pair ∉ seen, |weight pair + sunk| ≤ error) :
    |∑ pair ∈ seen, weight pair - (∑ pair, weight pair + sunk * #seenᶜ)| ≤ error * #seenᶜ := by
  have total := sum_add_sum_compl seen weight
  have same : ∑ pair ∈ seen, weight pair - (∑ pair, weight pair + sunk * #seenᶜ) =
      -∑ pair ∈ seenᶜ, (weight pair + sunk) := by
    rw [sum_add_distrib, sum_const, nsmul_eq_mul]
    linarith
  rw [same, abs_neg]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ error fun pair member =>
    near pair (mem_compl.mp member)).trans_eq ?_)
  rw [nsmul_eq_mul, mul_comm]

/-- **What a layer that leads at the seen pairs pays, by weights that are nearly `-sunk` at the
hidden ones.** -/
theorem Layer.Leads.weight_le_price_add (leads : layer.Leads seen) {weight : G × G → ℝ}
    {sunk error bound : ℝ} (error_nonneg : 0 ≤ error) (nonneg : ∀ pair ∈ seen, 0 ≤ weight pair)
    (near : ∀ pair ∉ seen, |weight pair + sunk| ≤ error)
    (units : ∑ pair, weight pair * layer.lift pair ≤ bound * layer.price) :
    (1 - 1 / (Fintype.card G : ℝ)) * (∑ pair, weight pair + (sunk - error) * #seenᶜ) ≤
      (bound + √(Fintype.card G : ℝ) * error) * layer.price +
        sunk * ∑ pair ∈ seenᶜ, layer.lift pair := by
  have least : (0 : ℝ) ≤ 1 - 1 / (Fintype.card G : ℝ) := by
    rw [sub_nonneg, div_le_one (by exact_mod_cast Fintype.card_pos)]
    exact_mod_cast Fintype.card_pos
  refine (mul_le_mul_of_nonneg_left ?_ least).trans ((leads.weight_le_sum_seen nonneg).trans
    (seen_weight_le_price_add layer error_nonneg near units))
  linarith [(abs_le.mp (abs_sum_seen_weight_sub_le near)).1]

/-- With the pair `(0, 0)` hidden from the clock modulo 5: the weights are `1` and `-1` there. -/
example := (leads_clockLayer (univ : Finset (ZMod 5)) |> fun leads =>
  show (clockLayer (univ : Finset (ZMod 5))).Leads {(0, 0)}ᶜ from fun pair _ =>
    leads pair (by simp)).weight_le_price_add
  (weight := fun pair => if pair = (0, 0) then -1 else 1) (sunk := 1) (error := 0)
  (bound := √(Fintype.card (ZMod 5) : ℝ) * 1) le_rfl
  (fun pair member => by rw [ite_eq_right (by simpa using member)]; norm_num)
  (fun pair outside => by rw [ite_eq_left (by simpa using outside)]; norm_num)
  (sum_mul_lift_le _ zero_le_one fun pair => by split_ifs <;> simp)

end Transformer.TwoBases.TablePrice
