module

public import Transformer.TwoBases.TablePrice.Turn
public import Transformer.TwoBases.TablePrice.UnitBound

/-!
# Weights on the seen pairs that make the clock the cheapest of all layers

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Let every seen pair have a
weight `1 + extra pair` and every hidden pair the weight `0`, where `extra` is balanced and small
(`UnitBound.lean`).

* `isLeast_of_extra`: then the least price of any layer that leads by `1` at the seen pairs is
  `(|G| - 1) √|G|`, that of the clock.
* `isClock_of_extra`: and every layer of that price is a clock. It leads by `1` at the hidden pairs
  too, of which nothing was asked.
* `isClock_of_attained`: the reason, without the leads. Units that get all that their sizes allow
  out of the weighed pairs are single characters, and together they write a clock.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

variable [DecidableEq G] {seen : Finset (G × G)} {extra : G × G → ℝ}

omit [DecidableEq G] in
/-- The weights of the pairs sum to their number. -/
lemma sum_one_add (balanced : IsBalanced extra) :
    ∑ pair, (1 + extra pair) = (Fintype.card G : ℝ) * Fintype.card G := by
  rw [sum_add_distrib, Fintype.sum_prod_type extra, sum_congr rfl fun x _ => balanced.2.1 x]
  simp

/-- **The clock is the cheapest of all layers** that lead by `1` at the seen pairs, if the pairs
have such weights. -/
theorem isLeast_of_extra (balanced : IsBalanced extra) (small : IsSmall extra)
    (nonneg : ∀ pair, 0 ≤ 1 + extra pair) (hidden : ∀ pair ∉ seen, 1 + extra pair = 0) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen})
      ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) := by
  refine ⟨⟨clockLayer univ, fun pair _ => leads_clockLayer univ pair (by simp),
    by simpa using price_clockLayer (univ : Finset G)⟩, ?_⟩
  rintro _ ⟨layer, leads, rfl⟩
  refine le_of_root_mul_le (Nat.cast_nonneg _) layer.price_nonneg ?_
  have h := leads.weight_le_price nonneg hidden fun j => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_one_add_pairing_le balanced small _ _ _).1
  rwa [sum_one_add balanced] at h

omit [DecidableEq G] in
/-- **A layer whose every unit gets the most out of the weighed pairs is a clock.** Nothing is asked
of its scores. The bound of `norm_one_add_pairing_le` is added up over the units, and the layer
reaches it. -/
theorem isClock_of_attained (balanced : IsBalanced extra) (small : IsSmall extra) {layer : Layer G}
    (reached : √(Fintype.card G : ℝ) * layer.price ≤ ∑ j, (weighedPairing
      (fun pair => 1 + extra pair) (layer.left j) (layer.right j) (centered (layer.out j))).re) :
    layer.IsClock := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have unit_le := fun j => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_one_add_pairing_le balanced small (layer.left j) (layer.right j)
      (centered (layer.out j))).1
  have total : ∑ j, (weighedPairing (fun pair => 1 + extra pair) (layer.left j) (layer.right j)
      (centered (layer.out j))).re = ∑ j, √(Fintype.card G : ℝ) *
        (size (layer.left j) * size (layer.right j) * size (layer.out j)) :=
    le_antisymm (sum_le_sum fun j _ => unit_le j) (by rwa [← mul_sum, ← Layer.price])
  have attained := fun j =>
    (sum_eq_sum_iff_of_le fun j _ => unit_le j).mp total j (mem_univ j)
  have units : ∀ j, ∃ (character : AddChar G ℂ) (scale : ℂ), ∀ x c q,
      layer.left j x * layer.right j c * layer.out j q = scale * character (q - x - c) :=
    fun j => by
      by_cases zero : size (layer.left j) * size (layer.right j) * size (layer.out j) = 0
      · refine ⟨0, 0, fun x c q => ?_⟩
        rw [zero_mul]
        rcases mul_eq_zero.mp zero with h | h
        · rcases mul_eq_zero.mp h with h | h
          · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
          · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
        · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
      have inputs_pos : 0 < size (layer.left j) * size (layer.right j) :=
        (mul_nonneg (zero_le_size _) (zero_le_size _)).lt_of_ne' (left_ne_zero_of_mul zero)
      have bound := norm_one_add_pairing_le balanced small (layer.left j) (layer.right j)
        (centered (layer.out j))
      have reached := (attained j).ge.trans (Complex.re_le_norm _)
      -- the mean of `out` is zero, for taking it out would make the unit smaller
      have full : size (centered (layer.out j)) = size (layer.out j) := by
        refine le_antisymm (size_centered_le _) (le_of_mul_le_mul_left ?_ inputs_pos)
        exact le_of_mul_le_mul_left (reached.trans bound.1) root_pos
      have mean : ∑ x, layer.out j x = 0 := by
        have h := size_centered_sq (layer.out j)
        rw [full, eq_sub_iff_add_eq, add_eq_left, div_eq_zero_iff] at h
        simpa using h.resolve_right card_pos.ne'
      have same : centered (layer.out j) = layer.out j := funext fun x => by
        rw [centered, mean, zero_div, sub_zero]
      rw [same] at bound reached
      exact bound.2 reached zero
  choose character scale value using units
  exact ⟨fun distance => ∑ j, scale j * character j distance,
    fun x c q => by simp only [Layer.scores, unitScores, value]⟩

omit [DecidableEq G] in
/-- **Every layer of the least price is a clock**, and leads by `1` at the hidden pairs too. -/
theorem isClock_of_extra (balanced : IsBalanced extra) (small : IsSmall extra)
    (nonneg : ∀ pair, 0 ≤ 1 + extra pair) (hidden : ∀ pair ∉ seen, 1 + extra pair = 0)
    (nonempty : seen.Nonempty) {layer : Layer G} (leads : layer.Leads seen)
    (cheapest : layer.price = (Fintype.card G - 1) * √(Fintype.card G : ℝ)) :
    layer.IsClock ∧ layer.Leads univ := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have clock := isClock_of_attained balanced small
    (le_trans (le_of_eq (by
      rw [cheapest, sum_one_add balanced]
      field_simp
      linear_combination (Fintype.card G - 1 : ℝ) * root)) (leads.weight_le_sum nonneg hidden))
  exact ⟨clock, clock.leads_univ nonempty leads⟩

/-! The witness: all pairs of remainders modulo 5 are seen, without extra weights. `FewHidden.lean`
has weights for hidden pairs. -/

example := isLeast_of_extra (seen := (univ : Finset (ZMod 5 × ZMod 5))) isBalanced_zero isSmall_zero
  (fun _ => by simp) fun pair outside => (outside (mem_univ pair)).elim

example := isClock_of_extra (seen := (univ : Finset (ZMod 5 × ZMod 5))) isBalanced_zero isSmall_zero
  (fun _ => by simp) (fun pair outside => (outside (mem_univ pair)).elim) univ_nonempty
  (fun pair _ => leads_clockLayer univ pair (by simp))
  (by simpa using price_clockLayer (univ : Finset (ZMod 5)))

end Transformer.TwoBases.TablePrice
