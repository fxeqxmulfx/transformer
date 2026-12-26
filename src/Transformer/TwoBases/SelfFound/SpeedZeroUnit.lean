module

public import Transformer.TwoBases.SelfFound.SpeedLateLayer
public import Transformer.TwoBases.SelfFound.TrainingRead

/-!
# One table and one unit that satisfy the conditions on the number of steps

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed.

The table is the part of the division that asks whether the numerator is `0`: the label is `1` at
the answer `0` for the numerator `0`, for all `96` denominators, and `0` elsewhere. `zeroUnit` fits
it exactly. It stays where it is (`iterate_zeroUnit`), so its run is constant, and it misses nothing
(`missing_zeroUnit`). `SpeedExamples` puts it into the theorems.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

/-- The unit that answers `0` to the numerator `0`, whatever the denominator is. -/
def zeroUnit : ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97) :=
  (Pi.single 0 1, fun _ => 1, Pi.single 0 1)

/-- The characters of the denominators. -/
noncomputable def denominators (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) : ℂ :=
  conj (character (denominator : ZMod 97))

/-- The part of the division at the numerator `0`: one dimension, with the trivial character. -/
noncomputable def zeroPart : MulChar (ZMod 97) ℂ → Matrix (ZMod 97) (ZMod 97) ℂ :=
  Pi.single 1 (lineOf zeroUnit.1)

lemma zeroUnit_ne : zeroUnit.1 ≠ 0 := by simp [zeroUnit]

lemma isParts_zero : IsParts zeroPart := isParts_single zeroUnit_ne 1

lemma isOrthogonal_denominators : IsOrthogonal denominators 96 := isOrthogonal_denominator

lemma lineOf_zeroUnit : lineOf zeroUnit.1 = Matrix.single 0 0 1 := by
  ext a c
  simp only [lineOf, zeroUnit, Pi.star_single, star_one, dotProduct_single, Pi.single_eq_same,
    mul_one, inv_one, one_smul, vecMulVec_apply, Matrix.single_apply, Pi.single_apply, eq_comm]
  split_ifs <;> simp_all

lemma sum_trace_zero : ∑ character, (zeroPart character).trace = (1 : ℕ) := by
  rw [sum_eq_single 1 (fun character _ other => by
    rw [zeroPart, Pi.single_eq_of_ne other, trace_zero]) (by simp), zeroPart, Pi.single_eq_same,
    lineOf_zeroUnit]
  simp [Matrix.trace]

lemma formTable_zero (first : ZMod 97) (second : (ZMod 97)ˣ) (answer : ZMod 97) :
    formTable denominators zeroPart first second answer =
      if first = 0 ∧ answer = 0 then 1 else 0 := by
  rw [formTable, sum_eq_single 1 (fun character _ other => by
    rw [zeroPart, Pi.single_eq_of_ne other]; simp) (by simp), zeroPart, Pi.single_eq_same,
    lineOf_zeroUnit, denominators, MulChar.one_apply_coe, map_one, one_mul, Matrix.single_apply]
  simp only [eq_comm]

lemma singleWave_zero : SingleWave denominators zeroPart 1 zeroUnit where
  within := by
    rw [zeroPart, Pi.single_eq_same, lineOf_zeroUnit]
    ext place
    simp [zeroUnit, Matrix.single_apply, Pi.single_apply, eq_comm]
  nonzero := zeroUnit_ne
  right := ⟨1, one_ne_zero, by
    funext denominator
    simp [zeroUnit, denominators, MulChar.one_apply_coe]⟩
  out := ⟨1, one_ne_zero, by simp [zeroUnit]⟩

lemma card_denominators : Fintype.card (ZMod 97)ˣ = 96 := by
  rw [ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]

lemma size_zeroUnit : size zeroUnit.1 ^ 2 = 1 ∧ size zeroUnit.2.1 ^ 2 = 96 ∧
    size zeroUnit.2.2 ^ 2 = 1 := by
  have place : size (Pi.single 0 1 : ZMod 97 → ℂ) ^ 2 = 1 := by
    rw [size, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), sum_eq_single 0
      (fun other _ differ => by rw [Pi.single_eq_of_ne differ]; simp) (by simp)]
    simp
  refine ⟨place, ?_, place⟩
  rw [size, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
  simp only [zeroUnit, norm_one, one_pow, sum_const, card_univ, card_denominators, nsmul_eq_mul,
    mul_one, Nat.cast_ofNat]

lemma totalSize_zeroUnit : totalSize zeroUnit = 98 := by
  obtain ⟨one, two, three⟩ := size_zeroUnit
  rw [totalSize, Fin.sum_univ_three]
  change size zeroUnit.1 ^ 2 + size zeroUnit.2.1 ^ 2 + size zeroUnit.2.2 ^ 2 = 98
  linarith

/-- The unit is at rest. -/
lemma rest_zeroUnit :
    dataGradient numeratorInput (formData numeratorInput denominators zeroPart) zeroUnit = 0 := by
  obtain ⟨one, two, three⟩ := size_zeroUnit
  have count : Nat.totient 97 = 96 := Nat.totient_prime (by decide)
  rw [dataGradient_formData isOrthogonal_numeratorInput, unitGradient, one, two, three]
  refine smul_eq_zero_of_right _ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> funext place
  · by_cases zero : place = 0 <;>
      simp [pullLeft, formTable_zero, zeroUnit, Pi.single_apply, zero, count]
  · simp [pullRight, formTable_zero, zeroUnit, Pi.single_apply, ite_and]
  · by_cases zero : place = 0 <;>
      simp [pullAnswer, formTable_zero, zeroUnit, Pi.single_apply, zero, count]

lemma missing_zeroUnit : missing denominators zeroPart 96 zeroUnit = 0 :=
  missing_eq_zero isOrthogonal_denominators isOrthogonal_numeratorInput isParts_zero singleWave_zero
    rest_zeroUnit

lemma layerNumbers_one : LayerNumbers (1 : ℝ) 96 :=
  ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩

lemma isOrthogonal_numerators : IsOrthogonal (fun i d => numeratorInput d i) (1 : ℝ) := by
  simpa only [Nat.cast_one] using isOrthogonal_numeratorInput

/-- The run of the unit is constant. -/
lemma iterate_zeroUnit (rate : ℝ) (step : ℕ) : (dataDescend rate numeratorInput
    (formData numeratorInput denominators zeroPart))^[step] zeroUnit = zeroUnit :=
  Function.iterate_fixed (by rw [dataDescend, rest_zeroUnit, smul_zero, sub_zero]) step

lemma within_zeroUnit : Within (reachOf 98 5) (vectorsOf zeroUnit) := by
  have reach_nonneg : 0 ≤ reachOf 98 5 := Real.sqrt_nonneg _
  refine (within_iff_lengths reach_nonneg).mpr fun role => ?_
  rw [reachOf_sq (by norm_num) (by norm_num), lengths_vectorsOf]
  have le := single_le_sum (f := roleSize zeroUnit) (fun role _ => roleSize_nonneg _ role)
    (mem_univ role)
  have total := totalSize_zeroUnit
  rw [totalSize] at total
  linarith

lemma isNear_zero : IsNear numeratorInput numeratorInput
    (formData numeratorInput denominators zeroPart) (formData numeratorInput denominators zeroPart)
      0 0 :=
  ⟨by rw [sub_self]; simp [featureSize], by rw [sub_self]; exact norm_le_zero_iff.mpr rfl⟩

lemma isSlight_zero (reach : ℝ) : IsSlight 0 0 reach := ⟨le_rfl, le_rfl, by simp [slackOf]⟩

end Transformer.TwoBases.SelfFound
