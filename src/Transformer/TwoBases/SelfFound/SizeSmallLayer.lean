module

public import Transformer.TwoBases.SelfFound.SizeFourier
public import Transformer.TwoBases.SelfFound.SizeSmallDecay

/-!
# With small weight decay the minima of one layer come close to characters

Source: the question whether weight decay makes product units find their bases by themselves, for
one operation. The objective is the squared error against the plain labels plus `rate` times the
weight decay.

* `isBounded_weightDecay`, `continuous_weightDecay`: the weight decay as a function of all weights.
* `characters_of_small_decay`: at every width of at least `|G|` and for every distance there is a
  bound on `rate` below which each global minimum of the objective is, in every weight, within that
  distance of a layer with one character in each unit, each character once, and zero in the units
  left over.

The convergence is that of the global minima as `rate` goes to zero. Whether gradient descent
reaches a global minimum is another question, and it is not answered here. What is built in: units
that multiply, complex weights, and a loss that sees the whole table.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

section Weights

variable {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]

lemma norm_le_of_size_sq_le {D : Type*} [Fintype D] {function : D → ℂ} {level : ℝ}
    (bound : size function ^ 2 ≤ level) : ‖function‖ ≤ √level :=
  (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr fun x => Real.le_sqrt_of_sq_le <|
    (Finset.single_le_sum (f := fun x => ‖function x‖ ^ 2) (fun _ _ => sq_nonneg _)
      (mem_univ x)).trans ((size_sq_eq_sum function).symm.trans_le bound)

/-- The weight decay bounds every weight. -/
lemma isBounded_weightDecay (level : ℝ) : Bornology.IsBounded
    {weights : (k → A → ℂ) × (k → B → ℂ) × (k → C → ℂ) |
      weightDecay weights.1 weights.2.1 weights.2.2 ≤ level} := by
  refine (Metric.isBounded_closedBall (x := (0 : (k → A → ℂ) × (k → B → ℂ) × (k → C → ℂ)))
    (r := √level)).subset fun weights h => ?_
  have hunit : ∀ j, size (weights.1 j) ^ 2 + size (weights.2.1 j) ^ 2 +
      size (weights.2.2 j) ^ 2 ≤ level := fun j =>
    (Finset.single_le_sum (f := fun j => size (weights.1 j) ^ 2 + size (weights.2.1 j) ^ 2 +
      size (weights.2.2 j) ^ 2) (fun _ _ => by positivity) (mem_univ j)).trans h
  rw [Metric.mem_closedBall, dist_zero_right, norm_prod_le_iff, norm_prod_le_iff,
    pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _), pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _),
    pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)]
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_⟩ <;>
  · refine norm_le_of_size_sq_le ?_
    linarith [hunit j, sq_nonneg (size (weights.1 j)), sq_nonneg (size (weights.2.1 j)),
      sq_nonneg (size (weights.2.2 j))]

lemma continuous_weightDecay : Continuous
    fun weights : (k → A → ℂ) × (k → B → ℂ) × (k → C → ℂ) =>
      weightDecay weights.1 weights.2.1 weights.2.2 := by
  simp only [weightDecay, size_sq_eq_sum]
  fun_prop

/-- Weights at a small distance differ little in every entry. -/
lemma norm_sub_lt_of_dist_lt {first second : (k → A → ℂ) × (k → B → ℂ) × (k → C → ℂ)}
    {distance : ℝ} (close : dist first second < distance) :
    (∀ j a, ‖first.1 j a - second.1 j a‖ < distance) ∧
      (∀ j b, ‖first.2.1 j b - second.2.1 j b‖ < distance) ∧
      ∀ j c, ‖first.2.2 j c - second.2.2 j c‖ < distance := by
  rw [Prod.dist_eq, max_lt_iff, Prod.dist_eq, max_lt_iff] at close
  simp only [← dist_eq_norm]
  exact ⟨fun j a => ((dist_le_pi_dist _ _ a).trans (dist_le_pi_dist _ _ j)).trans_lt close.1,
    fun j b => ((dist_le_pi_dist _ _ b).trans (dist_le_pi_dist _ _ j)).trans_lt close.2.1,
    fun j c => ((dist_le_pi_dist _ _ c).trans (dist_le_pi_dist _ _ j)).trans_lt close.2.2⟩

end Weights

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]

/-- The squared error of a layer against the plain labels of the sum, over all cells. -/
noncomputable def labelLoss (left right out : k → G → ℂ) : ℝ :=
  ∑ x, ∑ y, ∑ z, ‖unitScores left right out x y z - if z = x + y then 1 else 0‖ ^ 2

lemma labelLoss_nonneg (left right out : k → G → ℂ) : 0 ≤ labelLoss left right out := by
  unfold labelLoss
  positivity

lemma labelLoss_eq_zero_iff {left right out : k → G → ℂ} :
    labelLoss left right out = 0 ↔ FitsLabels left right out := by
  simp only [labelLoss, FitsLabels]
  rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity]
  refine ⟨fun h x y z => ?_, fun h x _ => ?_⟩
  · have hx := h x (mem_univ x)
    rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at hx
    have hy := hx y (mem_univ y)
    rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at hy
    have hz := hy z (mem_univ z)
    rwa [sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at hz
  · simp [h _ _ _]

lemma continuous_labelLoss : Continuous fun weights : (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ) =>
    labelLoss weights.1 weights.2.1 weights.2.2 := by
  unfold labelLoss unitScores
  fun_prop

/-- **With small weight decay the minima come close to single characters.** At every width of at
least `|G|` and for every `distance` there is a `small` such that, at a `rate` below `small`, each
global minimum of the squared error plus `rate` times the weight decay is within `distance`, in
every weight, of a layer with one unit for each character of `G` and zero in the other units. -/
theorem characters_of_small_decay (width : Fintype.card G ≤ Fintype.card k) {distance : ℝ}
    (distance_pos : 0 < distance) : ∃ small > 0, ∀ rate > 0, rate < small →
      ∀ left right out : k → G → ℂ, (∀ left' right' out' : k → G → ℂ,
        labelLoss left right out + rate * weightDecay left right out ≤
          labelLoss left' right' out' + rate * weightDecay left' right' out') →
      ∃ (left' right' out' : k → G → ℂ) (unit : AddChar G ℂ ↪ k),
        FitsLabels left' right' out' ∧
        (∀ character, IsCharacterUnit left' right' out' (unit character) character) ∧
        (∀ j ∉ Set.range unit, left' j = 0 ∧ right' j = 0 ∧ out' j = 0) ∧
        (∀ j x, ‖left j x - left' j x‖ < distance) ∧
        (∀ j x, ‖right j x - right' j x‖ < distance) ∧
        ∀ j x, ‖out j x - out' j x‖ < distance := by
  obtain ⟨small, small_pos, h⟩ := near_cheapest_fit
    (E := (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ)) continuous_labelLoss continuous_weightDecay
    (fun _ => labelLoss_nonneg _ _ _) isBounded_weightDecay
    (least := 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))
    (fun _ hfit => least_decay (labelLoss_eq_zero_iff.mp hfit))
    (fun _ => Finset.sum_nonneg fun _ _ => by positivity) distance_pos
  refine ⟨small, small_pos, fun rate rate_pos rate_small left right out minimal => ?_⟩
  obtain ⟨best, best', best'', hbest, hleast⟩ := exists_least_decay (G := G) width
  have hobjective := minimal best best' best''
  rw [labelLoss_eq_zero_iff.mpr hbest, hleast, zero_add] at hobjective
  obtain ⟨fit, hfit, hdecay, hclose⟩ := h rate rate_pos rate_small (left, right, out)
    (hobjective.trans (mul_le_mul_of_nonneg_left (by linarith) rate_pos.le))
  have hlabels := labelLoss_eq_zero_iff.mp hfit
  obtain ⟨unit, hrest, hunit⟩ := spectrum_of_least_decay hlabels hdecay
  exact ⟨fit.1, fit.2.1, fit.2.2, unit, hlabels, fun character => (hunit character).1, hrest,
    norm_sub_lt_of_dist_lt hclose⟩

example := characters_of_small_decay (G := ZMod 5) (k := Fin 8) (by simp) one_pos

/-- The objective has a global minimum at every positive `rate`. -/
theorem exists_minimum_layer {rate : ℝ} (rate_pos : 0 < rate) :
    ∃ left right out : k → G → ℂ, ∀ left' right' out' : k → G → ℂ,
      labelLoss left right out + rate * weightDecay left right out ≤
        labelLoss left' right' out' + rate * weightDecay left' right' out' := by
  obtain ⟨weights, h⟩ := exists_minimum (E := (k → G → ℂ) × (k → G → ℂ) × (k → G → ℂ))
    continuous_labelLoss continuous_weightDecay (fun _ => labelLoss_nonneg _ _ _)
    isBounded_weightDecay rate_pos
  exact ⟨weights.1, weights.2.1, weights.2.2, fun left' right' out' => h (left', right', out')⟩

example := exists_minimum_layer (G := ZMod 5) (k := Fin 8) one_pos

end Transformer.TwoBases.SelfFound
