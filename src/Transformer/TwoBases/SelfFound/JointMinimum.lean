module

public import Transformer.TwoBases.SelfFound.JointRead

/-!
# One wave with a table of the denominators: the loss near it

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `NearTable`: what is needed of weights near the network `tableNetwork`. The units of the table
  keep their weights, their numerators and their partners are nearly orthogonal, and their products
  have nearly the size at which the network rests.
* `NearTable.le_livingLoss`: then the loss of the units of the table is at least its value at rest.

The lines of a table are not singled out by one wave. The partners of any orthonormal functions of
`b` are orthonormal again (`inner_partner`), and the inequality `sum_product_le` behind this file
sees only such inner products, so any such functions do as well (`JointBasis`). This freedom ends
when the same units serve a second wave whose ratio to the first generates the nonzero residues
(`character_of_two_waves` in `JointTwoWaves`). `EndsShared` has what is left of it for other waves.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

variable {k l : Type*} {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l) {wave : AddChar (ZMod 97) ℂ}

/-- What the inequality of the local minimum needs of the weights near the table. -/
structure NearTable (wave : AddChar (ZMod 97) ℂ) (depth : ℝ) (weights : AllWeights k l) : Prop where
  /-- No unit of the table has lost its bond, its numerators or its denominators. -/
  alive : ∀ b, bond place unit weights b ≠ 0 ∧ numeratorVector place weights b ≠ 0 ∧
    partnerVector place wave weights b ≠ 0
  /-- No other wave has a larger amount. -/
  leads : ∀ other : AddChar (ZMod 97) ℂ,
    ‖∑ pair : Pair, livingRead place unit weights pair *
      conj (other (pair.1 / (pair.2 : ZMod 97)))‖ ≤
    ‖∑ pair : Pair, livingRead place unit weights pair *
      conj (wave (pair.1 / (pair.2 : ZMod 97)))‖
  /-- The numerators and the partners of the denominators are nearly orthogonal. -/
  bessel : ∃ bound, size (summands weights unit) * size (outs weights unit) * bound ≤ √97 ∧
    (∀ v, ∑ b, ‖bond place unit weights b‖ * ‖partnerVector place wave weights b‖ /
      ‖numeratorVector place weights b‖ * ‖⟪v, numeratorVector place weights b⟫‖ ^ 2 ≤
        bound * ‖v‖ ^ 2) ∧
    ∀ v, ∑ b, ‖bond place unit weights b‖ * ‖numeratorVector place weights b‖ /
      ‖partnerVector place wave weights b‖ * ‖⟪v, partnerVector place wave weights b⟫‖ ^ 2 ≤
        bound * ‖v‖ ^ 2
  /-- Each unit is near the bottom of its well. -/
  shallow : ∀ b, (√(firstSquares weights (place b) / 3) * √(secondSquares weights unit / 3)) ^ 3 ≤
    √97
  deep : ∀ b, well √97 depth depth ≤
    well √97 depth (√(firstSquares weights (place b) / 3) * √(secondSquares weights unit / 3))

/-- **The loss of the chosen units near the table** is at least that of the wells. -/
lemma NearTable.le_livingLoss [Nonempty living] {depth decay : ℝ} (wave_ne : wave ≠ 1)
    {weights : AllWeights k l} (near : NearTable place unit wave depth weights)
    (decay_eq : decay = √living.card * (depth ^ 2 * (√97 - depth ^ 3))) (decay_nonneg : 0 ≤ decay) :
    903264 / 2 + living.card * well √97 depth depth ≤ livingLoss place unit decay weights := by
  obtain ⟨bound, small, firstBessel, secondBessel⟩ := near.bessel
  set scale := size (summands weights unit) * size (outs weights unit) with hscale
  have scale_nonneg : 0 ≤ scale := mul_nonneg (zero_le_size _) (zero_le_size _)
  have matrix := sum_product_le (fun b => (near.alive b).1) (fun b => (near.alive b).2.1)
    (fun b => (near.alive b).2.2) scale_nonneg small firstBessel secondBessel
  rw [← sum_norm_sq_livingRead place unit wave_ne] at matrix
  have labels := (Complex.re_le_norm _).trans (norm_labelPairing_le
    (summand := summands weights unit) (out := outs weights unit) (norm_nonneg _) near.leads)
  rw [sum_livingRead_conj, norm_mul, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]
    at labels
  have wells := sum_well_le (J := living) (cost := fun b => firstSquares weights (place b) / 3)
    (product := sixSizes place unit wave weights) (common := secondSquares weights unit / 3)
    (fun b => div_nonneg (firstSquares_nonneg _ _) (by norm_num))
    (div_nonneg (secondSquares_nonneg _ _) (by norm_num)) (sixSizes_le place unit wave_ne weights)
    near.shallow near.deep (decay := decay) (by rw [decay_eq, Fintype.card_coe]) decay_nonneg
  rw [Fintype.card_coe] at wells
  have cost : ∑ b, 3 * (firstSquares weights (place b) / 3) + 3 * (secondSquares weights unit / 3) =
      ∑ b, firstSquares weights (place b) + secondSquares weights unit := by
    congr 1
    · exact sum_congr rfl fun b _ => by ring
    · ring
  rw [cost] at wells
  rw [livingLoss_eq]
  simp only [sixSizes, ← hscale] at wells
  have square : size (summands weights unit) ^ 2 * size (outs weights unit) ^ 2 = scale ^ 2 := by
    rw [hscale]; ring
  rw [square]
  linarith

section AtTable

variable {first second : Fin 3 → ℂ}

lemma inner_numeratorVector_table (wave_ne : wave ≠ 1) (i j : living) :
    ⟪numeratorVector place (tableNetwork wave place unit first second) i,
      numeratorVector place (tableNetwork wave place unit first second) j⟫ =
        if i = j then ((‖first 0‖ ^ 2 : ℝ) : ℂ) else 0 := by
  simp only [numeratorVector, PiLp.inner_apply, RCLike.inner_apply, numerators_table]
  have term (a : ZMod 97) : first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / (((j : (ZMod 97)ˣ)) :
      ZMod 97))) * conj (first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / (((i : (ZMod 97)ˣ)) :
        ZMod 97)))) = first 0 * conj (first 0) * (((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹) *
      (conj (wave (a / (((i : (ZMod 97)ˣ)) : ZMod 97))) *
        wave (a / (((j : (ZMod 97)ˣ)) : ZMod 97))) := by
    simp only [map_mul, map_inv₀, Complex.conj_ofReal]
    ring
  simp only [term, ← mul_sum, sum_wave_quotients wave_ne, Subtype.coe_inj]
  have root : ((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ * 97 = 1 := by
    rw [← sqrt_ninety_seven_sq]
    field_simp [sqrt_ninety_seven_ne]
  split_ifs
  · rw [mul_assoc, root, Complex.mul_conj']
    push_cast
    ring
  · simp

lemma inner_partnerVector_table (wave_ne : wave ≠ 1) (i j : living) :
    ⟪partnerVector place wave (tableNetwork wave place unit first second) i,
      partnerVector place wave (tableNetwork wave place unit first second) j⟫ =
        if i = j then ((‖first 1‖ ^ 2 : ℝ) : ℂ) else 0 := by
  simp only [partnerVector, inner_partner wave_ne, denominators_table, apply_ite conj, map_zero,
    ite_mul, zero_mul, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true, Subtype.coe_inj]
  split_ifs
  · rw [Complex.mul_conj']
    norm_cast
  · rfl

/-- The table shares nothing with any other wave. -/
lemma sum_livingRead_table_conj (other : AddChar (ZMod 97) ℂ) :
    ∑ pair : Pair, livingRead place unit (tableNetwork wave place unit first second) pair *
        conj (other (pair.1 / (pair.2 : ZMod 97))) =
      if other = wave then living.card * (((√97 : ℝ) : ℂ) *
        (second 0 * first 2 * first 0 * first 1)) else 0 := by
  have line (b : (ZMod 97)ˣ) : ∑ a : ZMod 97, conj (other (a / (b : ZMod 97))) *
      wave (a / (b : ZMod 97)) = if other = wave then 97 else 0 := by
    refine (Equiv.sum_comp (Equiv.divRight₀ (b : ZMod 97) b.ne_zero)
      fun x => conj (other x) * wave x).trans ?_
    rw [sum_conj_mul_character, ZMod.card]
    norm_num
  simp only [livingRead_table, ite_mul, zero_mul]
  rw [Fintype.sum_prod_type_right]
  have cell (b : (ZMod 97)ˣ) : ∑ a : ZMod 97, (if b ∈ living then second 0 * first 2 * first 0 *
      first 1 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / (b : ZMod 97))) *
        conj (other (a / (b : ZMod 97))) else 0) =
      if b ∈ living then second 0 * first 2 * first 0 * first 1 * ((√97 : ℝ) : ℂ)⁻¹ *
        (if other = wave then 97 else 0) else 0 := by
    rw [← line b]
    split_ifs
    · rw [mul_sum]
      exact sum_congr rfl fun a _ => by ring
    · simp
  simp only [cell, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
  have root : ((√97 : ℝ) : ℂ)⁻¹ * 97 = ((√97 : ℝ) : ℂ) := by
    rw [← sqrt_ninety_seven_sq]
    field_simp [sqrt_ninety_seven_ne]
  split_ifs
  · linear_combination (living.card * (second 0 * first 2 * first 0 * first 1) : ℂ) * root
  · simp

end AtTable

end Transformer.TwoBases.SelfFound
