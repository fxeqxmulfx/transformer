module

public import Transformer.TwoBases.TablePrice.Lower

/-!
# The cheapest table and the cheapest clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Two layers of product units
with their prices.

* `tableLayer seen` has one unit for each seen pair, which writes `1` at the answer, less the mean.
  It leads by `1` at the seen pairs, is `0` at the hidden ones, and costs `√(1 - 1 / |G|)` for each
  pair (`price_tableLayer`), the least that a table can.
* `clockLayer summands` has one unit for each character of `G` but the trivial one, and reads only
  the summands in the given set. It leads by `1` at every pair with such a summand and costs
  `(|G| - 1) √|summands|` (`price_clockLayer`). With all summands it is a clock.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

omit [AddCommGroup G] in
/-- The label of an answer less its mean leads each other candidate by `1`. -/
lemma re_centered_single (answer candidate : G) :
    (centered (Pi.single answer 1 : G → ℂ) candidate).re =
      (if candidate = answer then 1 else 0) - 1 / (Fintype.card G : ℝ) := by
  rw [centered_single, Complex.sub_re, ← Complex.ofReal_natCast, ← Complex.ofReal_inv,
    Complex.ofReal_re, one_div]
  split_ifs <;> simp

/-- The distance from the answer is zero at the answer. -/
lemma sub_sub_eq_zero {H : Type*} [AddCommGroup H] {first second answer : H} :
    answer - first - second = 0 ↔ answer = first + second := by
  rw [sub_sub, sub_eq_zero]

/-! ## The table -/

/-- One unit for each seen pair: it reads the pair and writes the answer, less the mean. -/
noncomputable def tableLayer (seen : Finset (G × G)) : Layer G :=
  .ofUnits (k := seen) (fun pair => Pi.single pair.1.1 1) (fun pair => Pi.single pair.1.2 1)
    fun pair => centered (Pi.single (pair.1.1 + pair.1.2) 1)

lemma scores_tableLayer (seen : Finset (G × G)) (first second answer : G) :
    (tableLayer seen).scores first second answer =
      if (first, second) ∈ seen then centered (Pi.single (first + second) 1) answer else 0 := by
  have unit : ∀ pair : seen, (Pi.single pair.1.1 1 : G → ℂ) first *
      (Pi.single pair.1.2 1 : G → ℂ) second * centered (Pi.single (pair.1.1 + pair.1.2) 1) answer =
      if pair.1 = (first, second) then centered (Pi.single (first + second) 1) answer else 0 :=
    fun ⟨⟨x, c⟩, _⟩ => by
      simp only [Pi.single_apply, Prod.mk.injEq]
      by_cases hx : first = x
      · by_cases hc : second = c
        · simp [hx, hc]
        · simp [hc, Ne.symm hc]
      · simp [hx, Ne.symm hx]
  rw [tableLayer, Layer.scores_ofUnits, sum_congr rfl fun pair _ => unit pair]
  split_ifs with member
  · rw [Fintype.sum_eq_single ⟨_, member⟩ fun other different =>
      ite_eq_right fun same => different (Subtype.ext same)]
    exact ite_eq_left rfl
  · exact sum_eq_zero fun pair _ => ite_eq_right fun same : pair.1 = (first, second) =>
      member (same ▸ pair.2)

lemma isTable_tableLayer (seen : Finset (G × G)) : (tableLayer seen).IsTable := fun j =>
  ⟨((Fintype.equivFin seen).symm j).1, fun _ other => Pi.single_eq_of_ne other _,
    fun _ other => Pi.single_eq_of_ne other _⟩

lemma isReal_tableLayer (seen : Finset (G × G)) : (tableLayer seen).IsReal := by
  have single : ∀ x y : G, ((Pi.single x 1 : G → ℂ) y).im = 0 := fun x y => by
    rw [Pi.single_apply]
    split_ifs <;> simp
  refine fun j y => ⟨single _ y, single _ y, ?_⟩
  simp only [tableLayer, Layer.ofUnits, centered_single]
  split_ifs <;> simp

lemma leads_tableLayer (seen : Finset (G × G)) : (tableLayer seen).Leads seen :=
  fun pair member answer wrong => by
    simp only [scores_tableLayer, Prod.mk.eta, member, ite_true, re_centered_single, wrong,
      ite_false]
    linarith

omit [AddCommGroup G] in
lemma size_single (x : G) : size (Pi.single x 1 : G → ℂ) = 1 := by
  rw [size, Fintype.sum_eq_single x fun y other => by simp [other]]
  simp

/-- **The table costs `√(1 - 1 / |G|)` for each seen pair.** -/
theorem price_tableLayer (seen : Finset (G × G)) :
    (tableLayer seen).price = √(1 - 1 / (Fintype.card G : ℝ)) * #seen := by
  have unit : ∀ x : G, size (centered (Pi.single x 1)) = √(1 - 1 / (Fintype.card G : ℝ)) :=
    fun x => by rw [← Layer.size_centered_single_sq x, Real.sqrt_sq (zero_le_size _)]
  rw [tableLayer, Layer.price_ofUnits]
  simp only [size_single, unit, one_mul, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  ring

/-! ## The clock -/

open Classical in
/-- One unit for each character but the trivial one, reading only the summands of a given set. -/
noncomputable def clockLayer (summands : Finset G) : Layer G :=
  .ofUnits (k := AddChar G ℂ) (fun character x => conj (character x))
    (fun character c => if c ∈ summands then conj (character c) else 0)
    fun character q => if character = 0 then 0 else (Fintype.card G : ℂ)⁻¹ * character q

/-- The mean of the characters but the trivial one is the label less its mean. -/
lemma sum_nontrivial_characters (distance : G) :
    open Classical in ∑ character : AddChar G ℂ,
      (if character = 0 then 0 else (Fintype.card G : ℂ)⁻¹ * character distance) =
        (if distance = 0 then 1 else 0) - (Fintype.card G : ℂ)⁻¹ := by
  classical
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have term : ∀ character : AddChar G ℂ,
      (if character = 0 then 0 else (Fintype.card G : ℂ)⁻¹ * character distance) =
        (Fintype.card G : ℂ)⁻¹ * character distance -
          if character = 0 then (Fintype.card G : ℂ)⁻¹ else 0 := fun character => by
    split_ifs with trivial
    · simp [trivial]
    · simp
  simp only [term, sum_sub_distrib, ← mul_sum, AddChar.sum_apply_eq_ite, sum_ite_eq', mem_univ,
    ite_true]
  split_ifs <;> simp [card_ne]

lemma scores_clockLayer (summands : Finset G) (first second answer : G) :
    (clockLayer summands).scores first second answer =
      if second ∈ summands then centered (Pi.single (first + second) 1) answer else 0 := by
  classical
  rw [clockLayer, Layer.scores_ofUnits]
  split_ifs with member
  · have h := sum_nontrivial_characters (answer - first - second)
    rw [if_congr sub_sub_eq_zero rfl rfl] at h
    rw [centered_single, ← h]
    refine sum_congr rfl fun character _ => ?_
    split_ifs
    · ring
    · rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
        AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
      ring
  · simp

open Classical in
/-- The product of the sizes of one unit of the clock. -/
lemma clock_unit_price (summands : Finset G) (character : AddChar G ℂ) :
    size (fun x => conj (character x)) *
      size (fun c => if c ∈ summands then conj (character c) else 0) *
      size (fun q => if character = 0 then 0 else (Fintype.card G : ℂ)⁻¹ * character q) =
        if character = 0 then 0 else √(#summands : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have left : size (fun x => conj (character x)) = √(Fintype.card G : ℝ) := by
    simp [size]
  have right : size (fun c => if c ∈ summands then conj (character c) else 0) =
      √(#summands : ℝ) := by
    rw [size, sum_congr rfl fun c _ => show ‖if c ∈ summands then conj (character c) else 0‖ ^ 2 =
      if c ∈ summands then 1 else 0 by split_ifs <;> simp]
    simp
  split_ifs with trivial
  · simp [size]
  · have out : size (fun q => (Fintype.card G : ℂ)⁻¹ * character q) =
        (Fintype.card G : ℝ)⁻¹ * √(Fintype.card G : ℝ) := by
      rw [size, sum_congr rfl fun q _ => show ‖(Fintype.card G : ℂ)⁻¹ * character q‖ ^ 2 =
        ((Fintype.card G : ℝ)⁻¹) ^ 2 by simp]
      rw [sum_const, card_univ, nsmul_eq_mul, Real.sqrt_mul card_pos.le,
        Real.sqrt_sq (by positivity), mul_comm]
    have root := Real.mul_self_sqrt card_pos.le
    rw [left, right, out]
    field_simp
    linear_combination √(#summands : ℝ) * root

omit [DecidableEq G] in
/-- A number for each character but the trivial one. -/
lemma sum_nontrivial_const (value : ℝ) : open Classical in
    ∑ character : AddChar G ℂ, (if character = 0 then 0 else value) =
      (Fintype.card G - 1) * value := by
  classical
  have term : ∀ character : AddChar G ℂ, (if character = 0 then 0 else value) =
      value - if character = 0 then value else 0 := fun character => by
    split_ifs <;> simp
  simp only [term, sum_sub_distrib, sum_const, card_univ, AddChar.card_eq, nsmul_eq_mul,
    sum_ite_eq', mem_univ, ite_true]
  ring

/-- **The clock costs `(|G| - 1) √|summands|`**, and with all summands `(|G| - 1) √|G|`. -/
theorem price_clockLayer (summands : Finset G) :
    (clockLayer summands).price = (Fintype.card G - 1) * √(#summands : ℝ) := by
  classical
  rw [clockLayer, Layer.price_ofUnits, sum_congr rfl fun character _ =>
    clock_unit_price summands character, sum_nontrivial_const]

lemma leads_clockLayer (summands : Finset G) :
    (clockLayer summands).Leads (univ ×ˢ summands) := fun pair member answer wrong => by
  simp only [scores_clockLayer, (mem_product.mp member).2, ite_true, re_centered_single, wrong,
    ite_false]
  linarith

lemma isClock_clockLayer : (clockLayer (univ : Finset G)).IsClock :=
  ⟨centered (Pi.single 0 1), fun x c q => by
    rw [scores_clockLayer, ite_eq_left (mem_univ c), centered_single, centered_single,
      if_congr sub_sub_eq_zero rfl rfl]⟩

end Transformer.TwoBases.TablePrice
