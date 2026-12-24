module

public import Transformer.CapriMilli.V3.ExistsNorm
public import Transformer.CapriMilli.V3.Basic
public import Transformer.CapriMilli.Wide.Defs
public import Mathlib.LinearAlgebra.Basis.VectorSpace

/-!
# A much wider Capri-Milli: tables whose rows can be told apart

A nearly best write is compared in `GrowthSuffice.lean` with a `direction` that has a larger product
with the row of the right class than with every other row. `Separated gap rows` says that every
class has such a direction of mean square at most `1`, with the difference at least `gap`.

* Linearly independent rows are separated by some gap (`exists_separated`): take a linear function
  that is `1` at the row of the class and `0` at the others, and scale its vector to mean square
  below `1`.
* RMSNorm multiplies each row by a positive number and so keeps the rows independent
  (`linearIndependent_rmsNorm`).
* The tables whose normalized rows are separated by more than a given number are an open set
  (`isOpen_strictlySeparated`), so their probability makes sense.

The rows are those of the table of `experiments/capri_milli_v3/capri_milli_v3.cu`, which reads the
token in and the answer off.
-/

@[expose] public section

open Transformer.Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm rmsNorm_radicand_pos)
open Transformer.CapriMilli.V3 (continuous_rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel]

/-- Every class has a `direction` of mean square at most `1` whose product with the row of the class
exceeds its products with the other rows by at least `gap`. -/
def Separated (gap : ℝ) (rows : category → channel → ℝ) : Prop :=
  ∀ target, ∃ direction : channel → ℝ, meanSquare direction ≤ 1 ∧
    ∀ answer ≠ target, gap ≤ ∑ index, direction index * (rows target index - rows answer index)

theorem Separated.mono {gap smaller : ℝ} {rows : category → channel → ℝ}
    (separated : Separated gap rows) (le : smaller ≤ gap) : Separated smaller rows :=
  fun target =>
    let ⟨direction, direction_le, separates⟩ := separated target
    ⟨direction, direction_le, fun answer other => le.trans (separates answer other)⟩

/-- A linear function that is `1` at one of several independent rows and `0` at the others. -/
theorem exists_dual_row [DecidableEq category] {rows : category → channel → ℝ}
    (independent : LinearIndependent ℝ rows) (target : category) :
    ∃ direction : channel → ℝ, ∀ answer,
      ∑ index, direction index * rows answer index = if answer = target then 1 else 0 := by
  classical
  obtain ⟨extended, agrees⟩ := LinearMap.exists_extend
    ((FunLike.evalLinearMap ℝ (category →₀ ℝ) target).comp independent.repr)
  refine ⟨fun index => extended fun other => if index = other then 1 else 0, fun answer => ?_⟩
  have value : extended (rows answer) = if answer = target then 1 else 0 := by
    have member : rows answer ∈ Submodule.span ℝ (Set.range rows) :=
      Submodule.subset_span ⟨answer, rfl⟩
    have := LinearMap.congr_fun agrees ⟨rows answer, member⟩
    simp only [LinearMap.comp_apply, Submodule.subtype_apply] at this
    rw [this, FunLike.evalLinearMap_apply, independent.repr_eq_single answer _ rfl,
      Finsupp.single_apply]
    simp only [eq_comm]
  rw [← value, LinearMap.pi_apply_eq_sum_univ extended (rows answer)]
  exact Finset.sum_congr rfl fun index _ => mul_comm _ _

/-- **Independent rows are separated by some gap.** -/
theorem exists_separated [Finite category] {rows : category → channel → ℝ}
    (independent : LinearIndependent ℝ rows) : ∃ gap > 0, Separated gap rows := by
  classical
  have each (target : category) : ∃ gap > 0, ∃ direction : channel → ℝ,
      meanSquare direction ≤ 1 ∧ ∀ answer ≠ target,
        gap ≤ ∑ index, direction index * (rows target index - rows answer index) := by
    obtain ⟨dual, value⟩ := exists_dual_row independent target
    have size_pos : 0 < 1 + meanSquare dual := rmsNorm_radicand_pos one_pos dual
    refine ⟨1 / √(1 + meanSquare dual), by positivity, rmsNorm 1 dual,
      (V3.meanSquare_rmsNorm_lt one_pos dual).le, fun answer other => Eq.le ?_⟩
    have product : ∑ index, dual index * (rows target index - rows answer index) = 1 := by
      rw [Finset.sum_congr rfl fun index _ => mul_sub _ _ _, Finset.sum_sub_distrib, value, value,
        ite_eq_left rfl, ite_eq_right other, sub_zero]
    simp only [rmsNorm, div_mul_eq_mul_div, ← Finset.sum_div, product]
  choose gaps gaps_pos separates using each
  rcases isEmpty_or_nonempty category with none | some
  · exact ⟨1, one_pos, none.elim⟩
  obtain ⟨least, least_le⟩ := Finite.exists_min gaps
  exact ⟨gaps least, gaps_pos least, fun target =>
    let ⟨direction, direction_le, far⟩ := separates target
    ⟨direction, direction_le, fun answer other => (least_le target).trans (far answer other)⟩⟩

/-- RMSNorm multiplies a row by a positive number, so it keeps independent rows independent. -/
theorem linearIndependent_rmsNorm {eps : ℝ} (eps_pos : 0 < eps) {rows : category → channel → ℝ}
    (independent : LinearIndependent ℝ rows) :
    LinearIndependent ℝ fun answer => rmsNorm eps (rows answer) := by
  have scale_ne (answer : category) : (√(eps + meanSquare (rows answer)))⁻¹ ≠ 0 :=
    (inv_pos.2 (Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos _))).ne'
  convert independent.units_smul fun answer => Units.mk0 _ (scale_ne answer) using 1
  funext answer index
  simp [rmsNorm, div_eq_inv_mul]

/-- The tables whose normalized rows are separated by more than `gap` are an open set. -/
theorem isOpen_strictlySeparated [Finite category] {eps : ℝ} (eps_pos : 0 < eps) (gap : ℝ) :
    IsOpen {raw : category → channel → ℝ | ∀ target, ∃ direction : channel → ℝ,
      meanSquare direction ≤ 1 ∧ ∀ answer ≠ target, gap < ∑ index, direction index *
        (rmsNorm eps (raw target) index - rmsNorm eps (raw answer) index)} := by
  have row (answer : category) (index : channel) :
      Continuous fun raw : category → channel → ℝ => rmsNorm eps (raw answer) index :=
    (continuous_apply index).comp ((continuous_rmsNorm eps_pos).comp (continuous_apply answer))
  simp only [Set.ofPred_forall, Set.ofPred_exists, Set.ofPred_and]
  refine isOpen_iInter_of_finite fun target => isOpen_iUnion fun direction =>
    isOpen_const.inter (isOpen_iInter_of_finite fun answer => isOpen_iInter_of_finite fun _ => ?_)
  exact isOpen_lt continuous_const (continuous_finsetSum _ fun index _ =>
    continuous_const.mul ((row target index).sub (row answer index)))

/-! The witnesses: the two unit rows of two channels. -/

theorem linearIndependent_unit_rows :
    LinearIndependent ℝ fun (row channel : Fin 2) => (Pi.single row 1 : Fin 2 → ℝ) channel := by
  convert (Pi.basisFun ℝ (Fin 2)).linearIndependent using 1
  funext row
  simp

example := exists_dual_row linearIndependent_unit_rows 0

example := exists_separated linearIndependent_unit_rows

example := let ⟨_, gap_pos, separated⟩ := exists_separated linearIndependent_unit_rows
  separated.mono gap_pos.le

example := linearIndependent_rmsNorm (one_pos (α := ℝ)) linearIndependent_unit_rows

example := isOpen_strictlySeparated (channel := Fin 2) (category := Fin 2) (eps := 1) one_pos 1

end Transformer.CapriMilli.Wide
