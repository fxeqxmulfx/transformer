module

public import Transformer.TwoBases.SelfFound.EndsContinuity

/-!
# Weights with the same table at every wave

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `EvenTables`: the table of each of several waves is the same multiple of the identity, the readers
  have one strength, and none reads anything of what is missed at the waves of the others.
* `EvenTables.near_lt`, `EvenTables.steep_lt`: with matching sizes such weights are where the bound
  `le_jointLoss_of_near` holds, with room to spare.

`EvenTables` is what `EndsRest` uses of the network in `EndsNetwork`. It does not say that the
gradient is zero there. The tables see only the products of the numerators, the denominators and
what the first layer writes. Twice the numerators and half the denominators leave them as they are,
and in general change the weight decay. Nor does it say what the units of the first layer hold.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

/-- **The same table at every wave**: `depth ^ 3` times the identity, with readers of the strength
`height`. -/
structure EvenTables (depth height : ℝ) (point : AllWeights k l) : Prop where
  table : ∀ r, tableAt reader point r = ((depth ^ 3 : ℝ) : ℂ) • 1
  strength : ∀ r, strengthAt reader point r = height
  aside : ∀ (r : waves) (wave : AddChar (ZMod 97) ℂ), waveAt r ≠ wave →
    ∑ pair : Pair, conj (missed reader point wave pair) * layerRead point (reader r) pair = 0

namespace EvenTables

variable {reader} [Nonempty waves] {depth height : ℝ} {point : AllWeights k l}
  (tables : EvenTables reader depth height point) (depth_pos : 0 < depth) (height_pos : 0 < height)

include tables

omit [Nonempty waves] in
lemma thinness_eq : thinness (strengthAt reader point) = waves.card * (height ^ 3)⁻¹ := by
  simp only [thinness, tables.strength, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]

include height_pos

omit [Nonempty waves] in
lemma strengthAt_pos (r : waves) : 0 < strengthAt reader point r := by
  rw [tables.strength]; exact height_pos

lemma meanTable_eq : meanTable (tableAt reader point) (strengthAt reader point) =
    ((depth ^ 3 : ℝ) : ℂ) • 1 := by
  have height_ne : (((height ^ 3)⁻¹ : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (inv_ne_zero (pow_pos height_pos 3).ne')
  have card_ne : (waves.card : ℂ) ≠ 0 := by exact_mod_cast (card_waves_pos (waves := waves)).ne'
  simp only [meanTable, tables.thinness_eq, tables.strength, tables.table, sum_const, card_univ,
    Fintype.card_coe, ← Nat.cast_smul_eq_nsmul ℂ, smul_smul]
  congr 1
  push_cast at height_ne ⊢
  field_simp

lemma evenShare_eq (r : waves) : evenShare (strengthAt reader point) r = 1 := by
  have := card_waves_pos (waves := waves)
  have := (pow_pos height_pos 3).ne'
  rw [evenShare, tables.thinness_eq, tables.strength]
  field_simp

lemma meanStrength_eq : meanStrength (strengthAt reader point) = height := by
  have strengths := tables.strengthAt_pos height_pos
  refine (pow_left_inj₀ (meanStrength_pos strengths).le height_pos.le three_ne_zero).mp ?_
  rw [meanStrength_cube strengths, tables.thinness_eq]
  have := card_waves_pos (waves := waves)
  have := (pow_pos height_pos 3).ne'
  field_simp

lemma meanDiagonal_eq :
    meanDiagonal (meanTable (tableAt reader point) (strengthAt reader point)) = depth ^ 3 := by
  rw [tables.meanTable_eq height_pos, meanDiagonal, Matrix.trace_smul, Matrix.trace_one,
    smul_eq_mul, Complex.re_ofReal_mul, Complex.natCast_re, mul_div_assoc, div_self, mul_one]
  rw [card_nonzero]
  norm_num

include depth_pos

lemma unevenness_eq :
    unevenness (meanTable (tableAt reader point) (strengthAt reader point)) = 0 := by
  rw [unevenness, tables.meanDiagonal_eq height_pos, tables.meanTable_eq height_pos, smul_smul,
    inv_mul_cancel₀, one_smul, sub_self]
  exact Complex.ofReal_ne_zero.mpr (pow_pos depth_pos 3).ne'

lemma levelAt_eq : levelAt reader point = depth := by
  rw [levelAt, tables.meanDiagonal_eq height_pos, ← Real.rpow_natCast,
    ← Real.rpow_mul depth_pos.le]
  norm_num

/-- The mean table is as near to the identity as `Balanced` asks for. -/
lemma near_lt {decay : ℝ} (deep : 5 < 6 * depth ^ 3) (shallow : depth ^ 3 < 1)
    (pace : decay * height = 9312 * (depth ^ 3 * (1 - depth ^ 3))) :
    97 * frobeniusSq (1 - meanTable (tableAt reader point) (strengthAt reader point)) <
      decay * meanStrength (strengthAt reader point) / 3 := by
  have card : (Fintype.card (ZMod 97)ˣ : ℝ) = 96 := by rw [card_nonzero]; norm_num
  have diagonal_eq := tables.meanDiagonal_eq height_pos
  rw [frobeniusSq_one_sub (by rw [diagonal_eq]; exact (pow_pos depth_pos 3).ne'),
    tables.unevenness_eq depth_pos height_pos, diagonal_eq, tables.meanStrength_eq height_pos, pace,
    card]
  simp only [frobeniusSq, Matrix.zero_apply, norm_zero, ne_eq, OfNat.ofNat_ne_zero,
    not_false_eq_true, zero_pow, sum_const_zero, mul_zero, add_zero]
  nlinarith [mul_pos (sub_pos.mpr shallow) (by linarith : 0 < depth ^ 3 - 3 * (1 - depth ^ 3))]

/-- The weight decay is as small against the waves as `Balanced` asks for. -/
lemma steep_lt {root decay : ℝ} (deep : 5 < 6 * depth ^ 3)
    (rests : decay * (√(864 * waves.card) * root) =
      9312 * waves.card * (3 * (depth ^ 2 * (1 - depth ^ 3)))) :
    decay * (√(864 * waves.card) * root * levelAt reader point) * (5 / 576) <
      97 * waves.card / 2 * (levelAt reader point ^ 3) ^ 2 := by
  rw [tables.levelAt_eq depth_pos height_pos, ← mul_assoc, rests]
  have := mul_pos (mul_pos (card_waves_pos (waves := waves)) (pow_pos depth_pos 3))
    (by linarith : 0 < depth ^ 3 - 5 * (1 - depth ^ 3))
  nlinarith

end EvenTables

end Transformer.TwoBases.SelfFound
