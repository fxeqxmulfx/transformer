module

public import Transformer.TwoBases.TableAtRest.EqualUnits

/-!
# A table of equal units whose lifts sum to nothing

Source: the hypotheses of `recorded_sunk_share`. One unit for each seen pair, and eighteen for each
hidden pair that each take from its answer what a unit gives a seen one. With 500 pairs of 9,409
hidden the hidden answers lose `18 · 500 = 9,000` where the seen ones gain `8,909`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- Eighteen like units for each of some pairs. -/
noncomputable def manyUnits (pairs : Finset (G × G)) : Layer G :=
  .ofUnits (k := Fin 18 × pairs) (fun unit => Pi.single unit.2.1.1 1)
    (fun unit => Pi.single unit.2.1.2 1)
    fun unit => centered (Pi.single (unit.2.1.1 + unit.2.1.2) 1)

lemma scores_manyUnits (pairs : Finset (G × G)) (x c q : G) :
    (manyUnits pairs).scores x c q = 18 * (tableLayer pairs).scores x c q := by
  rw [manyUnits, tableLayer, Layer.scores_ofUnits, Layer.scores_ofUnits, Fintype.sum_prod_type]
  simp

/-- The table of the witness. -/
noncomputable def sunkTable (seen : Finset (G × G)) : Layer G :=
  (tableLayer seen).less (manyUnits seenᶜ)

lemma unitPrice_sunkTable (seen : Finset (G × G)) (j : Fin (sunkTable seen).width) :
    (sunkTable seen).unitPrice j = √(1 - 1 / (Fintype.card G : ℝ)) := by
  have unit : ∀ x : G, size (centered (Pi.single x 1)) = √(1 - 1 / (Fintype.card G : ℝ)) :=
    fun x => by rw [← Layer.size_centered_single_sq x, Real.sqrt_sq (zero_le_size _)]
  have turned : ∀ function : G → ℂ, size (fun q => -function q) = size function :=
    fun function => by simp [size]
  simp only [Layer.unitPrice, sunkTable, Layer.less, Layer.ofUnits]
  generalize (Fintype.equivFin
    (Fin (tableLayer seen).width ⊕ Fin (manyUnits seenᶜ).width)).symm j = place
  rcases place with place | place
  · change size (Pi.single _ 1) * size (Pi.single _ 1) * size (centered (Pi.single _ 1)) = _
    rw [size_single, size_single, unit, one_mul, one_mul]
  · change size (Pi.single _ 1) * size (Pi.single _ 1) *
      size (fun q => -centered (Pi.single _ 1) q) = _
    rw [size_single, size_single, turned, unit, one_mul, one_mul]

lemma card_le_width_sunkTable (seen : Finset (G × G)) : #seen ≤ (sunkTable seen).width := by
  change _ ≤ Fintype.card (Fin (tableLayer seen).width ⊕ Fin (manyUnits seenᶜ).width)
  rw [Fintype.card_sum, Fintype.card_fin, Fintype.card_fin]
  change _ ≤ Fintype.card seen + _
  rw [Fintype.card_coe]
  exact Nat.le_add_right _ _

lemma scores_sunkTable (seen : Finset (G × G)) (pair : G × G) (q : G) :
    (sunkTable seen).scores pair.1 pair.2 q =
      ((if pair ∈ seen then 1 else -18 : ℝ) : ℂ) * centered (Pi.single (pair.1 + pair.2) 1) q := by
  rw [sunkTable, Layer.scores_less, scores_manyUnits, scores_tableLayer, scores_tableLayer]
  by_cases member : pair ∈ seen <;> simp [member]

lemma leads_sunkTable (seen : Finset (G × G)) : (sunkTable seen).Leads seen :=
  fun pair member answer wrong => by
    simp only [scores_sunkTable, ite_eq_left member, Complex.re_ofReal_mul, re_centered_single,
      ite_true, ite_eq_right wrong]
    linarith

lemma sum_lift_sunkTable (seen : Finset (G × G)) : ∑ pair, (sunkTable seen).lift pair =
    (#seen - 18 * #seenᶜ) * (1 - 1 / (Fintype.card G : ℝ)) := by
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (scores_sunkTable seen pair), ← sum_mul,
    ← sum_add_sum_compl seen, sum_congr rfl fun pair member => ite_eq_left member,
    sum_congr rfl fun pair member => ite_eq_right (mem_compl.mp member), sum_const, sum_const,
    nsmul_eq_mul, nsmul_eq_mul]
  ring

/-- On the split of seed 4 the table of the witness satisfies all hypotheses. -/
example := recorded_sunk_share (seed := 4) (leads_sunkTable _)
  (by rw [sum_lift_sunkTable, card_hidden, recorded_card, cast_card_97]; norm_num)
  (le_trans (by rw [recorded_card]; norm_num) (card_le_width_sunkTable _))
  fun first second => by rw [unitPrice_sunkTable, unitPrice_sunkTable]

end Transformer.TwoBases.TableAtRest
