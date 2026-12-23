module

public import Mathlib.LinearAlgebra.Matrix.Gershgorin
public import Transformer.TwoBases.SelfFound.ForcedUnits

/-!
# A layer close to the labels: every unit almost moves with the operation

Source: the claims T8a and T8c of the question whether product units find their bases by themselves,
for scores that only come within some precision `δ` of the labels. The constants are derived and
written out; none comes from compactness.

* `exists_dual`: if `2 |A| δ ≤ 1` and the layer has `|A|` units, the functions `out` still have a
  dual family. The table at the second input `base` is the identity up to `δ` in each entry, so its
  diagonal outweighs each row.
* `norm_dual_le`: the dual function is at most twice as large as `left j · right j base`.
* `unit_nearly_moves`: hence `left j (target a b) · right j base` and `left j a · right j b` differ
  by at most `4 |A| δ` times the largest `left j · right j base`.
* `unit_not_small`: some `left j a · right j base` is at least `1 / (2 |A| r)` when `out j` is at
  most `r`. A unit of a layer of least width cannot fade away.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

section Example

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

omit [DecidableEq G] in
/-- The weights of the explicit layer are at most `1`. -/
lemma characterLayer_bounded (character : AddChar G ℂ) (x : G) :
    ‖character x‖ ≤ 1 ∧ ‖character x‖ ≤ 1 ∧ ‖conj (character x) / (Fintype.card G : ℂ)‖ ≤ 1 := by
  refine ⟨(AddChar.norm_apply character x).le, (AddChar.norm_apply character x).le, ?_⟩
  rw [norm_div, RCLike.norm_conj, AddChar.norm_apply, Complex.norm_natCast]
  exact div_le_one_of_le₀ (Nat.one_le_cast.mpr Fintype.card_pos) (Nat.cast_nonneg _)

/-- The scores of the explicit layer are within every precision of the labels. -/
lemma characterLayer_near {precision : ℝ} (nonneg : 0 ≤ precision) (x y q : G) :
    ‖unitScores (fun character : AddChar G ℂ => ⇑character) (fun character => ⇑character)
      (fun character y => conj (character y) / Fintype.card G) x y q -
        (if q = x + y then 1 else 0)‖ ≤ precision := by
  rwa [characterLayer_fits, sub_self, norm_zero]

end Example

variable {A B k : Type*} [Fintype A] [DecidableEq A] [Fintype k] [DecidableEq k]
  {target : A → B → A} {base : B} {left : k → A → ℂ} {right : k → B → ℂ} {out : k → A → ℂ}
  {precision : ℝ}

/-- Scores within the precision `δ` of the labels, with `2 |A| δ ≤ 1` and `|A|` units: the functions
of the answer have a dual family. -/
theorem exists_dual (width : Fintype.card k = Fintype.card A) (unmoved : ∀ a, target a base = a)
    (small : 2 * Fintype.card A * precision ≤ 1)
    (near : ∀ a b y, ‖∑ j, left j a * right j b * out j y -
      (if y = target a b then 1 else 0)‖ ≤ precision) :
    ∃ dual : A → k → ℂ, ∀ i j, ∑ y, out i y * dual y j = if i = j then 1 else 0 := by
  set table : Matrix A A ℂ := (Matrix.of fun a j => left j a * right j base) * Matrix.of out
    with htable
  have hentry : ∀ a y, ‖table a y - if y = a then 1 else 0‖ ≤ precision := fun a y => by
    have h := near a base y
    rwa [unmoved] at h
  have hdet : table.det ≠ 0 := by
    refine det_ne_zero_of_sum_row_lt_diag fun a => ?_
    have hoff : ∑ y ∈ univ.erase a, ‖table a y‖ ≤ (Fintype.card A - 1) * precision := by
      calc ∑ y ∈ univ.erase a, ‖table a y‖ ≤ ∑ _y ∈ univ.erase a, precision :=
            Finset.sum_le_sum fun y hy => by
              have h := hentry a y
              rwa [ite_eq_right (Finset.ne_of_mem_erase hy), sub_zero] at h
        _ = (Fintype.card A - 1) * precision := by
            rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ a), nsmul_eq_mul,
              Finset.card_univ, Nat.cast_sub (Fintype.card_pos_iff.mpr ⟨a⟩), Nat.cast_one]
    have hdiagonal : 1 - precision ≤ ‖table a a‖ := by
      have h := hentry a a
      rw [ite_eq_left rfl, norm_sub_rev] at h
      have := norm_sub_norm_le (1 : ℂ) (table a a)
      rw [norm_one] at this
      linarith
    linarith
  have hunit : IsUnit table.det := isUnit_iff_ne_zero.mpr hdet
  have hinverse : table⁻¹ * (Matrix.of fun a j => left j a * right j base) * Matrix.of out = 1 := by
    rw [Matrix.mul_assoc, ← htable, Matrix.nonsing_inv_mul _ hunit]
  have h := (Matrix.mul_eq_one_comm_of_card_eq k A ℂ width).mpr hinverse
  refine ⟨table⁻¹ * (Matrix.of fun a j => left j a * right j base), fun i j => ?_⟩
  have hij := congrFun (congrFun h i) j
  rwa [Matrix.mul_apply, Matrix.one_apply] at hij

example := exists_dual (target := fun x y : ZMod 97 => x + y) (base := 0) (precision := 1 / 1000)
  AddChar.card_eq add_zero (by rw [ZMod.card]; norm_num)
  (characterLayer_near (by norm_num))

/-- The products of a unit, read through the dual family: the dual function at the answer, plus the
errors of the scores weighed by the dual function. -/
lemma product_eq_dual {dual : A → k → ℂ}
    (duality : ∀ i j, ∑ y, out i y * dual y j = if i = j then 1 else 0) (j : k) (a : A) (b : B) :
    left j a * right j b = dual (target a b) j +
      ∑ y, (∑ i, left i a * right i b * out i y - if y = target a b then 1 else 0) * dual y j := by
  have h : ∑ y, (∑ i, left i a * right i b * out i y) * dual y j = left j a * right j b := by
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    simp_rw [mul_assoc (_ * _) (out _ _), ← Finset.mul_sum, duality]
    simp
  simp_rw [sub_mul, Finset.sum_sub_distrib, h]
  simp

omit [DecidableEq A] [Fintype k] [DecidableEq k] in
/-- A sum of errors weighed by a bounded function. -/
lemma norm_errors_le {error weight : A → ℂ} {errorBound weightBound : ℝ}
    (error_le : ∀ y, ‖error y‖ ≤ errorBound) (weight_le : ∀ y, ‖weight y‖ ≤ weightBound) :
    ‖∑ y, error y * weight y‖ ≤ Fintype.card A * (errorBound * weightBound) := by
  refine (norm_sum_le _ _).trans ?_
  rw [← nsmul_eq_mul, ← Finset.card_univ, ← Finset.sum_const]
  refine Finset.sum_le_sum fun y _ => ?_
  rw [norm_mul]
  exact mul_le_mul (error_le y) (weight_le y) (norm_nonneg _) ((norm_nonneg _).trans (error_le y))

/-- **The dual function is at most twice as large as the products of its unit.** -/
theorem norm_dual_le {dual : A → k → ℂ} (unmoved : ∀ a, target a base = a)
    (duality : ∀ i j, ∑ y, out i y * dual y j = if i = j then 1 else 0)
    (small : 2 * Fintype.card A * precision ≤ 1)
    (near : ∀ a b y, ‖∑ j, left j a * right j b * out j y -
      (if y = target a b then 1 else 0)‖ ≤ precision) {j : k} {columnBound : ℝ}
    (bounded : ∀ a, ‖left j a * right j base‖ ≤ columnBound) (y : A) :
    ‖dual y j‖ ≤ 2 * columnBound := by
  obtain ⟨largest, -, hlargest⟩ :=
    Finset.exists_max_image Finset.univ (fun y => ‖dual y j‖) ⟨y, Finset.mem_univ y⟩
  have h := product_eq_dual (target := target) (left := left) (right := right)
    duality j largest base
  rw [unmoved] at h
  have herror := norm_errors_le (weight := fun y => dual y j)
    (fun y => (unmoved largest ▸ near largest base y)) fun y => hlargest y (Finset.mem_univ y)
  have htriangle : ‖dual largest j‖ ≤ ‖left j largest * right j base‖ +
      Fintype.card A * (precision * ‖dual largest j‖) := by
    refine le_trans ?_ (add_le_add_right herror _)
    rw [h]
    exact norm_le_add_norm_add _ _
  have hhalf := mul_le_mul_of_nonneg_right small (norm_nonneg (dual largest j))
  have := bounded largest
  have := hlargest y (Finset.mem_univ y)
  linarith

example (character : AddChar (ZMod 97) ℂ) :=
  norm_dual_le (target := fun x y : ZMod 97 => x + y) (base := 0) (precision := 1 / 1000)
  (dual := fun y character => character y * character 0) (j := character) (columnBound := 1)
  add_zero (table_dual (target := fun x y : ZMod 97 => x + y) (base := 0) AddChar.card_eq add_zero
  characterLayer_fits) (by rw [ZMod.card]; norm_num) (characterLayer_near (by norm_num)) (by simp)

/-- **Every unit almost moves with the operation**: the two products differ by at most `4 |A| δ`
times the largest product of the unit at the second input `base`. -/
theorem unit_nearly_moves (width : Fintype.card k = Fintype.card A)
    (unmoved : ∀ a, target a base = a) (small : 2 * Fintype.card A * precision ≤ 1)
    (near : ∀ a b y, ‖∑ j, left j a * right j b * out j y -
      (if y = target a b then 1 else 0)‖ ≤ precision) {j : k} {columnBound : ℝ}
    (bounded : ∀ a, ‖left j a * right j base‖ ≤ columnBound) (a : A) (b : B) :
    ‖left j (target a b) * right j base - left j a * right j b‖ ≤
      4 * Fintype.card A * precision * columnBound := by
  obtain ⟨dual, duality⟩ := exists_dual width unmoved small near
  have hdual := norm_dual_le unmoved duality small near bounded
  have hfirst := norm_errors_le (near (target a b) base) hdual
  have hsecond := norm_errors_le (near a b) hdual
  rw [product_eq_dual (target := target) duality j (target a b) base,
    product_eq_dual (target := target) duality j a b, unmoved, add_sub_add_left_eq_sub]
  refine (norm_sub_le _ _).trans ?_
  rw [unmoved] at hfirst
  linarith

example (character : AddChar (ZMod 97) ℂ) :=
  unit_nearly_moves (target := fun x y : ZMod 97 => x + y) (base := 0) (precision := 1 / 1000)
  (j := character) (columnBound := 1) AddChar.card_eq add_zero (by rw [ZMod.card]; norm_num)
  (characterLayer_near (by norm_num)) fun x => by simp

/-- **No unit fades away**: some product of the unit is at least `1 / (2 |A| r)`. -/
theorem unit_not_small (width : Fintype.card k = Fintype.card A)
    (unmoved : ∀ a, target a base = a) (small : 2 * Fintype.card A * precision ≤ 1)
    (near : ∀ a b y, ‖∑ j, left j a * right j b * out j y -
      (if y = target a b then 1 else 0)‖ ≤ precision) {j : k} {outBound : ℝ}
    (bounded : ∀ y, ‖out j y‖ ≤ outBound) :
    ∃ a, 1 ≤ 2 * Fintype.card A * outBound * ‖left j a * right j base‖ := by
  obtain ⟨dual, duality⟩ := exists_dual width unmoved small near
  have hone := duality j j
  rw [ite_eq_left rfl] at hone
  have hnonempty : (Finset.univ : Finset A).Nonempty :=
    Finset.univ.eq_empty_or_nonempty.resolve_left fun h => by simp [h] at hone
  obtain ⟨largest, -, hlargest⟩ :=
    Finset.exists_max_image Finset.univ (fun a => ‖left j a * right j base‖) hnonempty
  refine ⟨largest, ?_⟩
  have h := norm_errors_le (weight := fun y => dual y j) bounded
    (norm_dual_le unmoved duality small near fun a => hlargest a (Finset.mem_univ a))
  rw [hone, norm_one] at h
  linarith

example (character : AddChar (ZMod 97) ℂ) :=
  unit_not_small (target := fun x y : ZMod 97 => x + y) (base := 0) (precision := 1 / 1000)
  (j := character) (outBound := 1) AddChar.card_eq add_zero (by rw [ZMod.card]; norm_num)
  (characterLayer_near (by norm_num)) fun y => (characterLayer_bounded character y).2.2

end Transformer.TwoBases.SelfFound
