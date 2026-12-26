module

public import Mathlib.LinearAlgebra.Complex.FiniteDimensional
public import Transformer.TwoBases.LeadsByDecay.AllSeen

/-!
# More than `2 |G|³` units are never needed

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The notes speak of the
layer of least weight decay for the seen pairs, of any width. That there is one is shown in `LeastLayer`, and
this file has the step that bounds the width.

* `exists_fewer_units`: a layer with more than `2 |G|³` units has one with the same scores and fewer units beside
  it, at no higher price. The tables that the units write are linearly dependent then. Along a dependence the
  price is a concave function, so in one of the two directions it does not rise until a unit is gone.
* `exists_few_units`: so there is one with at most `2 |G|³` units.

Real weights stay real. The bound is a crude one: the layers that the searches found have a few units.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [Fintype G]

/-- **With more units than there are independent tables one can be spared.** -/
lemma exists_fewer_units (layer : Layer G) (many : 2 * Fintype.card G ^ 3 < layer.width) :
    ∃ other : Layer G, other.width < layer.width ∧ (∀ x c q, other.scores x c q = layer.scores x c q) ∧
      (layer.IsReal → other.IsReal) ∧ other.rootSum ≤ layer.rootSum := by
  set table : Fin layer.width → G → G → G → ℂ := fun unit x c q =>
    layer.left unit x * layer.right unit c * layer.out unit q with table_def
  set root : Fin layer.width → ℝ := fun unit => layer.unitPrice unit ^ (2 / 3 : ℝ) with root_def
  have root_nonneg (unit : Fin layer.width) : 0 ≤ root unit := Real.rpow_nonneg (layer.unitPrice_nonneg unit) _
  have dependent : ¬ LinearIndependent ℝ table := fun independent => by
    have few := independent.fintype_card_le_finrank
    simp only [Module.finrank_pi_fintype, Complex.finrank_real_complex, sum_const, card_univ, smul_eq_mul,
      Fintype.card_fin] at few
    refine absurd many (not_lt.mpr (few.trans_eq ?_))
    ring
  obtain ⟨first, first_zero, unit, unit_ne⟩ := Fintype.not_linearIndependent_iff.mp dependent
  -- One of the two directions along the dependence does not raise the price, and it ends at some unit.
  obtain ⟨change, zero, falls, some_unit⟩ : ∃ change : Fin layer.width → ℝ,
      ∑ unit, change unit • table unit = 0 ∧ 0 ≤ ∑ unit, root unit * change unit ∧ ∃ unit, 0 < change unit := by
    have turned_zero : ∑ unit, (-first unit) • table unit = 0 := by
      simp only [neg_smul, sum_neg_distrib, first_zero, neg_zero]
    have turned_sum : ∑ unit, root unit * -first unit = -∑ unit, root unit * first unit := by
      simp only [mul_neg, sum_neg_distrib]
    by_cases some_unit : ∃ unit, 0 < first unit
    · rcases le_total 0 (∑ unit, root unit * first unit) with up | down
      · exact ⟨first, first_zero, up, some_unit⟩
      by_cases other_unit : ∃ unit, first unit < 0
      · exact ⟨fun unit => -first unit, turned_zero, by rw [turned_sum]; linarith,
          other_unit.imp fun _ => neg_pos.mpr⟩
      · push Not at other_unit
        exact ⟨first, first_zero, sum_nonneg fun unit _ => mul_nonneg (root_nonneg unit) (other_unit unit),
          some_unit⟩
    · push Not at some_unit
      exact ⟨fun unit => -first unit, turned_zero, sum_nonneg fun unit _ => mul_nonneg (root_nonneg unit)
        (neg_nonneg.mpr (some_unit unit)), unit, neg_pos.mpr ((some_unit unit).lt_of_ne unit_ne)⟩
  obtain ⟨top, -, top_ge⟩ := exists_max_image univ change ⟨some_unit.choose, mem_univ _⟩
  have top_pos : 0 < change top := some_unit.choose_spec.trans_le (top_ge _ (mem_univ _))
  set factor : Fin layer.width → ℝ := fun unit => 1 - change unit / change top with factor_def
  have factor_nonneg (unit : Fin layer.width) : 0 ≤ factor unit :=
    sub_nonneg.mpr ((div_le_one top_pos).mpr (top_ge unit (mem_univ _)))
  have factor_top : factor top = 0 := by
    change 1 - change top / change top = 0
    rw [div_self top_pos.ne', sub_self]
  refine ⟨.ofUnits (k := {unit // unit ≠ top}) (fun unit => layer.left unit) (fun unit => layer.right unit)
    fun unit q => (factor unit : ℂ) * layer.out unit q, ?_, fun x c q => ?_, fun real unit x => ?_, ?_⟩
  · exact (Fintype.card_subtype_lt (p := (· ≠ top)) (x := top) (not_not.mpr rfl)).trans_eq (Fintype.card_fin _)
  · have kept : ∑ unit, (factor unit : ℂ) * table unit x c q = ∑ unit, table unit x c q := by
      have none := congrFun (congrFun (congrFun zero x) c) q
      simp only [Finset.sum_apply, Pi.smul_apply, Complex.real_smul, Pi.zero_apply] at none
      have ratio (unit : Fin layer.width) : (factor unit : ℂ) * table unit x c q =
          table unit x c q - (change top : ℂ)⁻¹ * ((change unit : ℂ) * table unit x c q) := by
        rw [factor_def]
        push_cast
        ring
      simp only [ratio, sum_sub_distrib, ← mul_sum, none, mul_zero, sub_zero]
    rw [Layer.scores_ofUnits, Layer.scores, unitScores, ← kept,
      ← Fintype.sum_subtype_add_sum_subtype (· ≠ top)]
    rw [show ∑ unit : {unit // ¬ unit ≠ top}, (factor unit : ℂ) * table unit x c q = 0 from
      sum_eq_zero fun unit _ => by rw [not_not.mp unit.2, factor_top, Complex.ofReal_zero, zero_mul], add_zero]
    exact sum_congr rfl fun unit _ => by rw [table_def]; ring
  · obtain ⟨left, right, out⟩ := real ((Fintype.equivFin {unit // unit ≠ top}).symm unit) x
    exact ⟨left, right, by simp [Layer.ofUnits, out]⟩
  · have price (unit : Fin layer.width) : (size (layer.left unit) * size (layer.right unit) *
        size (fun q => (factor unit : ℂ) * layer.out unit q)) ^ (2 / 3 : ℝ) =
          factor unit ^ (2 / 3 : ℝ) * root unit := by
      rw [Layer.smul_size _ (factor_nonneg unit), root_def, ← Real.mul_rpow (factor_nonneg unit)
        (layer.unitPrice_nonneg unit), Layer.unitPrice]
      congr 1
      ring
    have concave (unit : Fin layer.width) : factor unit ^ (2 / 3 : ℝ) * root unit ≤
        root unit - 2 / 3 * (change top)⁻¹ * (root unit * change unit) := by
      have bound := rpow_one_add_le_one_add_mul_self (s := -(change unit / change top)) (p := 2 / 3)
        (by linarith [factor_nonneg unit]) (by norm_num) (by norm_num)
      rw [← sub_eq_add_neg] at bound
      refine (mul_le_mul_of_nonneg_right bound (root_nonneg unit)).trans_eq ?_
      ring
    rw [Layer.rootSum_ofUnits, sum_congr rfl fun unit _ => price unit.1]
    calc _ ≤ ∑ unit, factor unit ^ (2 / 3 : ℝ) * root unit := by
          rw [← Fintype.sum_subtype_add_sum_subtype (· ≠ top) fun unit => factor unit ^ (2 / 3 : ℝ) * root unit]
          exact le_add_of_nonneg_right (sum_nonneg fun unit _ =>
            mul_nonneg (Real.rpow_nonneg (factor_nonneg _) _) (root_nonneg _))
      _ ≤ _ := sum_le_sum fun unit _ => concave unit
      _ = layer.rootSum - 2 / 3 * (change top)⁻¹ * ∑ unit, root unit * change unit := by
          rw [sum_sub_distrib, mul_sum]
          rfl
      _ ≤ _ := sub_le_self _ (mul_nonneg (by positivity) falls)

/-- A layer with the same scores and at most `2 |G|³` units, at no higher price. -/
lemma exists_few_units (layer : Layer G) : ∃ other : Layer G, other.width ≤ 2 * Fintype.card G ^ 3 ∧
    (∀ x c q, other.scores x c q = layer.scores x c q) ∧ (layer.IsReal → other.IsReal) ∧
      other.rootSum ≤ layer.rootSum := by
  induction width : layer.width using Nat.strong_induction_on generalizing layer with
  | _ width_value hypothesis =>
    subst width
    rcases le_or_gt layer.width (2 * Fintype.card G ^ 3) with few | many
    · exact ⟨layer, few, fun _ _ _ => rfl, id, le_rfl⟩
    · obtain ⟨next, fewer, same, real, price⟩ := exists_fewer_units layer many
      obtain ⟨last, few, last_same, last_real, last_price⟩ := hypothesis _ fewer next rfl
      exact ⟨last, few, fun x c q => (last_same x c q).trans (same x c q), last_real ∘ real,
        last_price.trans price⟩

/-- Three units of ones on the group of one element: more than two are never needed there. -/
example := exists_fewer_units (.ofUnits (G := ZMod 1) (k := Fin 3) (fun _ => 1) (fun _ => 1) fun _ => 1)
  (by simp [Layer.ofUnits])

end Transformer.TwoBases.LeadsByDecay
