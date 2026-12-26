module

public import Transformer.TwoBases.TablePrice.Pairing

/-!
# What `n` seen pairs cost at least

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. A layer of product units leads
by `1` at `n` seen pairs, over a group of `|G|` values. Every seen pair is given the weight `1`.

* `Layer.Leads.card_le_of_lines`: if at most `most` seen pairs have one answer, any layer at all has
  `(1 - 1 / |G|) · n ≤ √most · price`.
* `Layer.Leads.card_le_of_reads`: if every unit reads at most `count` values of `x`, or at most
  `count` values of `c`, then `(1 - 1 / |G|) · n ≤ √count · price`. With one value for each unit the
  price grows on a line with `n`. The saving of units that read all values is `√|G|`.
* `Layer.Leads.table_price_ge`: a table, whose units read one pair each, costs at least
  `√(1 - 1 / |G|) · n`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The weight `1` on every seen pair. -/
def onSeen (seen : Finset (G × G)) (pair : G × G) : ℝ := if pair ∈ seen then 1 else 0

omit [AddCommGroup G] in
lemma sum_onSeen (seen : Finset (G × G)) : ∑ pair, onSeen seen pair = #seen := by
  simp [onSeen]

omit [AddCommGroup G] [Fintype G] in
lemma onSeen_nonneg (seen : Finset (G × G)) (pair : G × G) : 0 ≤ onSeen seen pair := by
  unfold onSeen
  split_ifs <;> norm_num

omit [AddCommGroup G] [Fintype G] in
lemma onSeen_sq_le (seen : Finset (G × G)) (pair : G × G) : onSeen seen pair ^ 2 ≤ 1 := by
  unfold onSeen
  split_ifs <;> norm_num

omit [AddCommGroup G] [Fintype G] in
lemma onSeen_hidden (seen : Finset (G × G)) : ∀ pair ∉ seen, onSeen seen pair = 0 :=
  fun _ outside => ite_eq_right outside

namespace Layer

variable {layer : Layer G} {seen : Finset (G × G)}

omit [DecidableEq G] in
/-- A bound for the centered units is one for the units. -/
lemma re_centered_le {weight : G × G → ℝ} {left right out : G → ℂ} {bound : ℝ}
    (bound_nonneg : 0 ≤ bound) (le : ‖weighedPairing weight left right (centered out)‖ ≤
      bound * (size left * size right * size (centered out))) :
    (weighedPairing weight left right (centered out)).re ≤
      bound * (size left * size right * size out) := by
  refine (Complex.re_le_norm _).trans (le.trans (mul_le_mul_of_nonneg_left ?_ bound_nonneg))
  exact mul_le_mul_of_nonneg_left (size_centered_le out)
    (mul_nonneg (zero_le_size left) (zero_le_size right))

/-- **What any layer pays** that leads by `1` at `n` seen pairs of which at most `most` have the
same answer: `(1 - 1 / |G|) · n ≤ √most · price`. -/
theorem Leads.card_le_of_lines (leads : layer.Leads seen) {most : ℕ}
    (lines : ∀ answer, #{pair ∈ seen | pair.1 + pair.2 = answer} ≤ most) :
    (1 - 1 / (Fintype.card G : ℝ)) * #seen ≤ √most * layer.price := by
  rw [← sum_onSeen]
  refine leads.weight_le_price (onSeen_nonneg seen) (onSeen_hidden seen) fun j =>
    re_centered_le (Real.sqrt_nonneg _) (norm_weighedPairing_le fun answer => ?_)
  calc _ ≤ ∑ x, onSeen seen (x, answer - x) ^ 2 :=
        sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
    _ = #{x | (x, answer - x) ∈ seen} := by simp [onSeen, ite_pow]
    _ ≤ most := by
        refine Nat.cast_le.mpr (le_trans ?_ (lines answer))
        refine card_le_card_of_injOn (fun x => (x, answer - x)) (fun x member => ?_)
          fun _ _ _ _ same => congrArg Prod.fst same
        simpa using member

/-- **What a layer pays whose units read few values**: if each unit reads at most `count` values of
`x`, or at most `count` values of `c`, then `(1 - 1 / |G|) · n ≤ √count · price`. -/
theorem Leads.card_le_of_reads (leads : layer.Leads seen) {count : ℕ}
    (reads : layer.ReadsAtMost count) :
    (1 - 1 / (Fintype.card G : ℝ)) * #seen ≤ √count * layer.price := by
  classical
  rw [← sum_onSeen]
  have few : ∀ (function : G → ℂ) (pair : G → G × G), #{x | function x ≠ 0} ≤ count →
      ∑ x with function x ≠ 0, onSeen seen (pair x) ^ 2 ≤ count := fun function pair small =>
    (sum_le_card_nsmul _ _ 1 fun x _ => onSeen_sq_le seen (pair x)).trans (by
      rw [nsmul_eq_mul, mul_one]
      exact_mod_cast small)
  refine leads.weight_le_price (onSeen_nonneg seen) (onSeen_hidden seen) fun j =>
    re_centered_le (Real.sqrt_nonneg _) ?_
  rcases reads j with small | small
  · refine norm_weighedPairing_le fun answer => ?_
    convert few _ (fun x => (x, answer - x)) small
  · rw [← weighedPairing_swap, mul_comm (size (layer.left j))]
    refine norm_weighedPairing_le fun answer => ?_
    simp only [Prod.swap_prod_mk]
    convert few _ (fun c => (answer - c, c)) small

omit [AddCommGroup G] [DecidableEq G] in
lemma norm_le_size (function : G → ℂ) (x : G) : ‖function x‖ ≤ size function := by
  refine Real.le_sqrt_of_sq_le ?_
  exact single_le_sum (f := fun x => ‖function x‖ ^ 2) (fun _ _ => sq_nonneg _) (mem_univ x)

omit [AddCommGroup G] in
/-- The squared size of the unit vector at `x` less its mean. -/
lemma size_centered_single_sq (x : G) :
    size (centered (Pi.single x 1)) ^ 2 = 1 - 1 / (Fintype.card G : ℝ) := by
  have : Nonempty G := ⟨x⟩
  have one : size (Pi.single x 1 : G → ℂ) ^ 2 = 1 := by
    rw [size_sq_eq_sum, Fintype.sum_eq_single x fun y other => by simp [other]]
    simp
  rw [size_centered_sq, one]
  simp

omit [AddCommGroup G] in
/-- **A value stands out from the mean by at most `√(1 - 1 / |G|)` of the size.** -/
lemma norm_centered_le (function : G → ℂ) (x : G) :
    ‖centered function x‖ ≤ √(1 - 1 / (Fintype.card G : ℝ)) * size function := by
  have value : centered function x =
      ∑ y, star (centered (Pi.single x 1) y) * function y := by
    have entry : ∀ y, star (centered (Pi.single x 1 : G → ℂ) y) * function y =
        (if y = x then function y else 0) - function y / Fintype.card G := fun y => by
      rw [centered_single]
      split_ifs <;> simp [sub_mul, div_eq_inv_mul]
    rw [sum_congr rfl fun y _ => entry y, sum_sub_distrib, sum_ite_eq', ite_eq_left (mem_univ x),
      ← sum_div, centered]
  rw [value, ← size_centered_single_sq x, Real.sqrt_sq (zero_le_size _)]
  exact Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ _ _

omit [DecidableEq G] in
/-- `√(1 - 1 / |G|)` is the root of a number that is not negative. -/
lemma root_mul_root : √(1 - 1 / (Fintype.card G : ℝ)) * √(1 - 1 / (Fintype.card G : ℝ)) =
    1 - 1 / (Fintype.card G : ℝ) := Real.mul_self_sqrt (by
  rw [sub_nonneg, div_le_one (by exact_mod_cast Fintype.card_pos)]
  exact_mod_cast Fintype.card_pos)

/-- **What a table pays for one pair**: if unit `j` reads the pair `pairs j` only, the units that
read a seen pair cost at least `√(1 - 1 / |G|)` together. -/
theorem Leads.table_pair_ge (leads : layer.Leads seen) {pairs : Fin layer.width → G × G}
    (reads : ∀ j, (∀ x, x ≠ (pairs j).1 → layer.left j x = 0) ∧
      ∀ c, c ≠ (pairs j).2 → layer.right j c = 0) {pair : G × G} (member : pair ∈ seen) :
    √(1 - 1 / (Fintype.card G : ℝ)) ≤
      ∑ j with pairs j = pair, size (layer.left j) * size (layer.right j) * size (layer.out j) := by
  set root := √(1 - 1 / (Fintype.card G : ℝ)) with root_def
  have alone : layer.Leads {pair} := fun other same =>
    leads other (mem_singleton.mp same ▸ member)
  have h := alone.weight_le_sum (onSeen_nonneg {pair}) (onSeen_hidden {pair})
  rw [sum_onSeen, card_singleton, Nat.cast_one, mul_one, ← root_mul_root, ← root_def] at h
  have unit : ∀ j, (weighedPairing (onSeen {pair}) (layer.left j) (layer.right j)
      (centered (layer.out j))).re ≤ if pairs j = pair then
        root * (size (layer.left j) * size (layer.right j) * size (layer.out j)) else 0 :=
    fun j => by
      have value : weighedPairing (onSeen {pair}) (layer.left j) (layer.right j)
          (centered (layer.out j)) = layer.left j pair.1 * layer.right j pair.2 *
            centered (layer.out j) (pair.1 + pair.2) := by
        rw [weighedPairing, Fintype.sum_eq_single pair fun other different => by
          simp [onSeen, different]]
        simp [onSeen]
      rw [value]
      split_ifs with same
      · refine (Complex.re_le_norm _).trans ?_
        rw [norm_mul, norm_mul]
        calc _ ≤ size (layer.left j) * size (layer.right j) * (root * size (layer.out j)) :=
              mul_le_mul (mul_le_mul (norm_le_size _ _) (norm_le_size _ _) (norm_nonneg _)
                (zero_le_size _)) (norm_centered_le _ _) (norm_nonneg _)
                (mul_nonneg (zero_le_size _) (zero_le_size _))
          _ = _ := by ring
      · have zero : layer.left j pair.1 * layer.right j pair.2 = 0 := by
          by_cases first : pair.1 = (pairs j).1
          · rw [(reads j).2 _ fun second => same (Prod.ext first.symm second.symm), mul_zero]
          · rw [(reads j).1 _ first, zero_mul]
        simp [zero]
  replace h := h.trans (sum_le_sum fun j _ => unit j)
  rw [← sum_filter, ← mul_sum] at h
  rcases (Real.sqrt_nonneg (1 - 1 / (Fintype.card G : ℝ))).eq_or_lt with zero | positive
  · rw [root_def, ← zero]
    exact sum_nonneg fun j _ => mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _))
      (zero_le_size _)
  · exact le_of_mul_le_mul_left h positive

omit [AddCommGroup G] in
/-- A sum over the units of a table is at least the one over the units that read seen pairs. -/
lemma sum_pairs_le {width : ℕ} (pairs : Fin width → G × G) {cost : Fin width → ℝ}
    (nonneg : ∀ j, 0 ≤ cost j) (seen : Finset (G × G)) :
    ∑ pair ∈ seen, ∑ j with pairs j = pair, cost j ≤ ∑ j, cost j := by
  rw [← sum_fiberwise univ pairs cost]
  exact sum_le_univ_sum_of_nonneg fun _ => sum_nonneg fun j _ => nonneg j

/-- **A table costs at least `√(1 - 1 / |G|)` for each seen pair.** -/
theorem Leads.table_price_ge (leads : layer.Leads seen) (table : layer.IsTable) :
    √(1 - 1 / (Fintype.card G : ℝ)) * #seen ≤ layer.price := by
  choose pairs reads using table
  calc _ = ∑ _pair ∈ seen, √(1 - 1 / (Fintype.card G : ℝ)) := by
        rw [sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ _ := sum_le_sum fun pair member => leads.table_pair_ge reads member
    _ ≤ _ := sum_pairs_le pairs (fun _ => mul_nonneg (mul_nonneg (zero_le_size _)
        (zero_le_size _)) (zero_le_size _)) seen

end Layer

end Transformer.TwoBases.TablePrice
