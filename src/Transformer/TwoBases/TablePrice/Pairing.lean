module

public import Transformer.TwoBases.TablePrice.Defs

/-!
# Weights on the seen pairs bound the price from below

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. All lower bounds of this folder
are drawn here, by duality. Give every seen pair a weight, and pair each unit with the table of the
answers so weighed.

* `weighedPairing` is that pairing, `centered` a function less its mean.
* `Layer.Leads.weight_le_price`: if no unit gets more out of the weighed pairs than `bound` times
  the product of its sizes, a layer that leads by `1` at the seen pairs has
  `(1 - 1 / |G|) · (the sum of the weights) ≤ bound · price`.
* `norm_weighedPairing_le`: `bound` may be the root of the largest sum of the squares of the weights
  over the pairs with one answer whose `x` the unit reads.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- A function less its mean. -/
noncomputable def centered (function : G → ℂ) (x : G) : ℂ :=
  function x - (∑ y, function y) / Fintype.card G

/-- A unit against the answers of the pairs, each pair with a weight. -/
def weighedPairing (weight : G × G → ℝ) (left right out : G → ℂ) : ℂ :=
  ∑ pair : G × G, weight pair * (left pair.1 * right pair.2 * out (pair.1 + pair.2))

omit [AddCommGroup G] in
/-- The label of one value less its mean. -/
lemma centered_single [DecidableEq G] (place other : G) :
    centered (Pi.single place 1 : G → ℂ) other =
      (if other = place then 1 else 0) - (Fintype.card G : ℂ)⁻¹ := by
  rw [centered, Fintype.sum_pi_single', Pi.single_apply, one_div]

omit [AddCommGroup G] in
/-- Taking the mean out does not make a function larger. -/
lemma size_centered_sq [Nonempty G] (function : G → ℂ) :
    size (centered function) ^ 2 =
      size function ^ 2 - ‖∑ x, function x‖ ^ 2 / Fintype.card G := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have h := card_mul_sum_sub_norm_sum_sq function
  rw [size_sq_eq_sum, size_sq_eq_sum]
  simp only [centered]
  rw [eq_sub_iff_add_eq]
  refine mul_left_cancel₀ card_ne ?_
  rw [mul_add, mul_div_cancel₀ _ card_ne]
  linarith

lemma size_centered_le (function : G → ℂ) : size (centered function) ≤ size function := by
  refine le_of_sq_le_sq ?_ (zero_le_size _)
  rw [size_centered_sq]
  exact sub_le_self _ (by positivity)

/-- The centered scores of a layer, unit by unit. -/
lemma sum_weighedPairing (layer : Layer G) (weight : G × G → ℝ) :
    ∑ j, weighedPairing weight (layer.left j) (layer.right j) (centered (layer.out j)) =
      ∑ pair : G × G, weight pair *
        centered (layer.scores pair.1 pair.2) (pair.1 + pair.2) := by
  simp only [weighedPairing]
  rw [Finset.sum_comm]
  refine sum_congr rfl fun pair _ => ?_
  rw [← mul_sum]
  congr 1
  have mean : ∑ q, layer.scores pair.1 pair.2 q =
      ∑ j, layer.left j pair.1 * layer.right j pair.2 * ∑ q, layer.out j q := by
    simp only [Layer.scores, unitScores, mul_sum]
    exact Finset.sum_comm
  simp only [centered]
  rw [mean, sum_div]
  simp only [Layer.scores, unitScores, mul_sub, ← sum_sub_distrib, mul_div_assoc]

/-- An answer that leads every candidate by `1` leads their mean by `1 - 1 / |G|`. -/
lemma Layer.Leads.le_centered {layer : Layer G} {seen : Finset (G × G)} (leads : layer.Leads seen)
    {pair : G × G} (member : pair ∈ seen) :
    1 - 1 / (Fintype.card G : ℝ) ≤
      (centered (layer.scores pair.1 pair.2) (pair.1 + pair.2)).re := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have total : ∑ q, (if q = pair.1 + pair.2 then (0 : ℝ) else 1) ≤
      ∑ q, ((layer.scores pair.1 pair.2 (pair.1 + pair.2)).re -
        (layer.scores pair.1 pair.2 q).re) := sum_le_sum fun q _ => by
    split_ifs with same
    · rw [same, sub_self]
    · linarith [leads pair member q same]
  have count : ∑ q, (if q = pair.1 + pair.2 then (0 : ℝ) else 1) = Fintype.card G - 1 := by
    have h : ∀ q, (if q = pair.1 + pair.2 then (0 : ℝ) else 1) =
        1 - if q = pair.1 + pair.2 then 1 else 0 := fun q => by split_ifs <;> norm_num
    simp [h, sum_sub_distrib]
  rw [count, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul] at total
  rw [centered, Complex.sub_re, Complex.div_natCast_re, Complex.re_sum,
    show 1 - 1 / (Fintype.card G : ℝ) = (Fintype.card G - 1) / Fintype.card G by field_simp,
    div_le_iff₀ card_pos, sub_mul, div_mul_cancel₀ _ card_pos.ne']
  linarith

/-- The units of a layer that leads by `1` get at least `1 - 1 / |G|` of the weights together. -/
theorem Layer.Leads.weight_le_sum {layer : Layer G} {seen : Finset (G × G)}
    (leads : layer.Leads seen) {weight : G × G → ℝ} (nonneg : ∀ pair, 0 ≤ weight pair)
    (hidden : ∀ pair ∉ seen, weight pair = 0) :
    (1 - 1 / (Fintype.card G : ℝ)) * ∑ pair, weight pair ≤
      ∑ j, (weighedPairing weight (layer.left j) (layer.right j) (centered (layer.out j))).re := by
  have h := congrArg Complex.re (sum_weighedPairing layer weight)
  rw [Complex.re_sum, Complex.re_sum] at h
  rw [h, mul_comm, sum_mul]
  refine sum_le_sum fun pair _ => ?_
  rw [Complex.re_ofReal_mul]
  by_cases member : pair ∈ seen
  · exact mul_le_mul_of_nonneg_left (leads.le_centered member) (nonneg pair)
  · simp [hidden pair member]

/-- **Weights on the seen pairs bound the price from below.** -/
theorem Layer.Leads.weight_le_price {layer : Layer G} {seen : Finset (G × G)}
    (leads : layer.Leads seen) {weight : G × G → ℝ} (nonneg : ∀ pair, 0 ≤ weight pair)
    (hidden : ∀ pair ∉ seen, weight pair = 0) {bound : ℝ}
    (unit_le : ∀ j, (weighedPairing weight (layer.left j) (layer.right j)
      (centered (layer.out j))).re ≤
        bound * (size (layer.left j) * size (layer.right j) * size (layer.out j))) :
    (1 - 1 / (Fintype.card G : ℝ)) * ∑ pair, weight pair ≤ bound * layer.price := by
  rw [Layer.price]
  exact (leads.weight_le_sum nonneg hidden).trans
    ((sum_le_sum fun j _ => unit_le j).trans_eq (mul_sum _ _ _).symm)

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

end Transformer.TwoBases.TablePrice
