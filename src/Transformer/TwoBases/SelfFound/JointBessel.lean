module

public import Mathlib.Analysis.InnerProductSpace.Continuous
public import Mathlib.Analysis.Complex.Basic

/-!
# Bessel's inequality near orthogonal vectors

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is general.

* `eventually_bessel`: near a family of orthogonal vectors of the same size every vector has nearly
  the bound of Bessel's inequality.
* `eventually_weighted_bessel`: the same when each vector carries a weight that also moves.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] {J : Type*} [Fintype J]

local notation "⟪" x ", " y "⟫" => inner ℂ x y

/-- **Bessel's inequality survives a small change of the family.** -/
lemma eventually_bessel [DecidableEq J] {X : Type*} [TopologicalSpace X] {point : X}
    {family : X → J → V} (continuous : ∀ j, ContinuousAt (fun x => family x j) point)
    {square bound : ℝ} (square_nonneg : 0 ≤ square) (less : square < bound)
    (orthogonal : ∀ i j, ⟪family point i, family point j⟫ = if i = j then (square : ℂ) else 0) :
    ∀ᶠ x in 𝓝 point, ∀ v, ∑ j, ‖⟪v, family x j⟫‖ ^ 2 ≤ bound * ‖v‖ ^ 2 := by
  let defect : X → J × J → ℂ := fun x pair =>
    ⟪family x pair.1, family x pair.2⟫ - if pair.1 = pair.2 then (square : ℂ) else 0
  have small : ∀ᶠ x in 𝓝 point, ∑ pair, ‖defect x pair‖ ^ 2 < (bound - square) ^ 2 := by
    have h : ContinuousAt (fun x => ∑ pair, ‖defect x pair‖ ^ 2) point :=
      tendsto_finsetSum _ fun pair _ => (((ContinuousAt.inner (𝕜 := ℂ) (continuous pair.1)
        (continuous pair.2)).sub continuousAt_const).norm.pow 2)
    refine h.eventually_lt_const ?_
    have zero : ∀ pair, defect point pair = 0 := fun pair => by
      simp only [defect, orthogonal, sub_self]
    simp only [zero, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      sum_const_zero]
    exact pow_pos (sub_pos.mpr less) 2
  filter_upwards [small] with x hx v
  set amount : J → ℂ := fun j => ⟪family x j, v⟫ with hamount
  set total : ℝ := ∑ j, ‖amount j‖ ^ 2 with htotal
  have total_nonneg : 0 ≤ total := sum_nonneg fun _ _ => sq_nonneg _
  have symmetric : ∑ j, ‖⟪v, family x j⟫‖ ^ 2 = total :=
    sum_congr rfl fun j _ => by rw [hamount, norm_inner_symm]
  set mixture : V := ∑ j, amount j • family x j with hmixture
  have meets : ⟪mixture, v⟫ = (total : ℂ) := by
    rw [hmixture, sum_inner, htotal, Complex.ofReal_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [inner_smul_left, Complex.ofReal_pow, ← Complex.conj_mul']
  have length : ‖mixture‖ ^ 2 ≤ bound * total := by
    have expand : ((‖mixture‖ ^ 2 : ℝ) : ℂ) = square * total +
        ∑ pair : J × J, conj (amount pair.1) * amount pair.2 * defect x pair := by
      have h : ((‖mixture‖ ^ 2 : ℝ) : ℂ) = ⟪mixture, mixture⟫ := by
        rw [inner_self_eq_norm_sq_to_K]; norm_cast
      rw [h, hmixture, sum_inner, Fintype.sum_prod_type]
      simp only [inner_sum, inner_smul_left, inner_smul_right, defect, mul_sub, sum_sub_distrib,
        mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
      have diagonal : ∑ j, conj (amount j) * amount j * (square : ℂ) = square * total := by
        rw [htotal, Complex.ofReal_sum, mul_sum]
        refine sum_congr rfl fun j _ => ?_
        rw [Complex.ofReal_pow, ← Complex.conj_mul']
        ring
      rw [diagonal, add_sub_cancel]
      exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    have cross : ‖∑ pair : J × J, conj (amount pair.1) * amount pair.2 * defect x pair‖ ≤
        total * (bound - square) := by
      refine (norm_sum_le _ _).trans ?_
      simp only [norm_mul, RCLike.norm_conj]
      refine (Real.sum_mul_le_sqrt_mul_sqrt univ (fun pair : J × J => ‖amount pair.1‖ *
        ‖amount pair.2‖) fun pair => ‖defect x pair‖).trans ?_
      have squares : ∑ pair : J × J, (‖amount pair.1‖ * ‖amount pair.2‖) ^ 2 = total ^ 2 := by
        rw [Fintype.sum_prod_type, sq total, htotal, sum_mul_sum]
        simp only [mul_pow]
      rw [squares, Real.sqrt_sq total_nonneg]
      exact mul_le_mul_of_nonneg_left
        ((Real.sqrt_le_sqrt hx.le).trans_eq (Real.sqrt_sq (sub_pos.mpr less).le)) total_nonneg
    have real := congrArg Complex.re expand
    rw [Complex.ofReal_re, Complex.add_re, ← Complex.ofReal_mul, Complex.ofReal_re] at real
    have := (Complex.re_le_norm _).trans cross
    linarith
  rw [symmetric]
  have product : total ≤ ‖mixture‖ * ‖v‖ := by
    have h := norm_inner_le_norm (𝕜 := ℂ) mixture v
    rwa [meets, Complex.norm_real, Real.norm_of_nonneg total_nonneg] at h
  have squared : total * total ≤ bound * ‖v‖ ^ 2 * total := by
    calc total * total ≤ ‖mixture‖ * ‖v‖ * (‖mixture‖ * ‖v‖) :=
          mul_self_le_mul_self total_nonneg product
      _ = ‖mixture‖ ^ 2 * ‖v‖ ^ 2 := by ring
      _ ≤ bound * total * ‖v‖ ^ 2 := mul_le_mul_of_nonneg_right length (sq_nonneg _)
      _ = _ := by ring
  rcases total_nonneg.eq_or_lt with h | h
  · rw [← h]
    exact mul_nonneg (square_nonneg.trans less.le) (sq_nonneg _)
  · exact le_of_mul_le_mul_right squared h

/-- Bessel's inequality for vectors that carry weights, near orthogonal ones. -/
lemma eventually_weighted_bessel {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V]
    {J X : Type*} [Fintype J] [DecidableEq J] [TopologicalSpace X] {point : X}
    {share : X → J → ℝ} {family : X → J → V} (share_nonneg : ∀ x j, 0 ≤ share x j)
    (shareContinuous : ∀ j, ContinuousAt (fun x => share x j) point)
    (continuous : ∀ j, ContinuousAt (fun x => family x j) point) {square bound : ℝ}
    (square_nonneg : 0 ≤ square) (less : square < bound)
    (orthogonal : ∀ i j, (share point i : ℂ) * ⟪family point i, family point j⟫ =
      if i = j then (square : ℂ) else 0) (same : ∀ i j, share point i = share point j) :
    ∀ᶠ x in 𝓝 point, ∀ v, ∑ j, share x j * ‖⟪v, family x j⟫‖ ^ 2 ≤ bound * ‖v‖ ^ 2 := by
  have h := eventually_bessel (point := point)
    (family := fun x j => ((√(share x j) : ℝ) : ℂ) • family x j)
    (fun j => (Complex.continuous_ofReal.continuousAt.comp (shareContinuous j).sqrt).smul
      (continuous j)) square_nonneg less fun i j => by
      rw [inner_smul_left, inner_smul_right, Complex.conj_ofReal, ← orthogonal i j, same j i,
        ← mul_assoc, ← Complex.ofReal_mul, Real.mul_self_sqrt (share_nonneg _ _)]
  filter_upwards [h] with x hx v
  refine le_of_eq_of_le (sum_congr rfl fun j _ => ?_) (hx v)
  rw [inner_smul_right, norm_mul, mul_pow, Complex.norm_real,
    Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt (share_nonneg _ _)]
/-- One vector on the complex line that moves through `1`. -/
example := eventually_bessel (V := ℂ) (J := Fin 1) (X := ℂ) (point := 1) (family := fun x _ => x)
  (fun _ => continuousAt_id) (square := 1) (bound := 2) zero_le_one (by norm_num) (by simp)

end Transformer.TwoBases.SelfFound
