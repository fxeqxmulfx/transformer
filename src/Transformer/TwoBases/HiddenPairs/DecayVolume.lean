module

public import Transformer.TwoBases.HiddenPairs.DecayPowers
public import Transformer.TwoBases.HiddenPairs.Least
public import Transformer.TwoBases.SelfFound.SizeUnits

/-!
# The volume of what the units read and write, against their weight decay

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units.

`SelfFound.least_decay` follows the volume of `|G|` columns through the whole table of a layer. When
pairs are hidden, the table is not known there. Here the pairs with one answer are first added up with
weights that vanish on the hidden pairs, so that each unit gives one number `reads j z` for each answer
`z`. What is left is a square table with a row for each answer and a column for each candidate
(`readTable`), and with balanced weights it is known.

* `volume_readTable_le`: when no unit reads more than `√|G|` times the product of the sizes of its two
  inputs, the volume of this table is at most `(|G| (decay / (3 |G|)) ^ 3) ^ |G|`.
* `cost_le_of_volume`: a layer with the weight decay `3 |G| ^ (4/3)` whose table has the volume
  `|G| ^ (2 |G|)`, the most that the bound allows, has at most the cost `|G| ^ (3/2)` of the clock.

`DecayLeast` draws the conclusion.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out reads : k → G → ℂ}

/-- What the units read at each answer, times what they write for each candidate. -/
def readTable (reads out : k → G → ℂ) : Matrix G G ℂ :=
  Matrix.of fun answer candidate => ∑ j, reads j answer * out j candidate

omit [DecidableEq G] in
/-- What each unit reads, with `√|G|` and the size of `left` taken out. -/
noncomputable def unitReads (left reads : k → G → ℂ) : Matrix G k ℂ :=
  Matrix.of fun answer j => ((√(Fintype.card G) * size (left j) : ℝ) : ℂ)⁻¹ * reads j answer

/-- The squared volume of a square table is the squared norm of its determinant. -/
lemma volume_eq_norm_det (table : Matrix G G ℂ) : volume table = ‖table.det‖ ^ 2 := by
  have square := volume_eq_det table
  rw [det_mul, det_conjTranspose, Complex.star_def, Complex.conj_mul'] at square
  exact_mod_cast square

lemma volume_smul (scale : ℝ) (table : Matrix G G ℂ) :
    volume ((scale : ℂ) • table) = (scale ^ 2) ^ Fintype.card G * volume table := by
  rw [volume_eq_norm_det, volume_eq_norm_det, det_smul, norm_mul, norm_pow, Complex.norm_real,
    mul_pow, ← pow_mul, mul_comm (Fintype.card G) 2, pow_mul, Real.norm_eq_abs, sq_abs]

lemma volume_one : volume (1 : Matrix G G ℂ) = 1 := by
  rw [volume_eq_norm_det, det_one, norm_one, one_pow]

lemma injective_of_volume_ne_zero {table : Matrix G G ℂ} (some_volume : volume table ≠ 0) :
    Function.Injective table.mulVec := by
  refine mulVec_injective_of_isUnit ((isUnit_iff_isUnit_det table).mpr (isUnit_iff_ne_zero.mpr ?_))
  rintro none
  exact some_volume (by rw [volume_eq_norm_det, none, norm_zero, zero_pow two_ne_zero])

variable [Nonempty G]

omit [DecidableEq G] in
/-- The table as a product of three matrices. -/
lemma readTable_eq_mul [DecidableEq k] (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j))) : readTable reads out =
    ((√(Fintype.card G) : ℝ) : ℂ) • (unitReads left reads * (unitSizes left * Matrix.of out)) := by
  have root_ne : ((√(Fintype.card G) : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (Real.sqrt_pos.mpr (Nat.cast_pos.mpr Fintype.card_pos)).ne'
  rw [← Matrix.mul_assoc]
  ext answer candidate
  simp only [readTable, of_apply, Matrix.smul_apply, Matrix.mul_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single j (fun i _ other => by simp [unitSizes, diagonal_apply_ne _ other])
    (by simp)]
  simp only [unitReads, unitSizes, diagonal_apply_eq, of_apply]
  by_cases none : left j = 0
  · have silent : reads j = 0 := by
      refine not_ne_iff.mp (mt size_ne_zero.mpr (not_ne_iff.mpr ?_))
      refine le_antisymm ((bounded j).trans_eq ?_) (zero_le_size _)
      simp [none, size]
    simp [silent]
  · have size_ne : (size (left j) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (size_ne_zero.mpr none)
    push_cast
    field_simp

omit [DecidableEq G] [Nonempty G] in
/-- The squared norms of the three matrices add up to at most the weight decay. -/
lemma frobeniusSq_reads_le [DecidableEq k] (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j))) :
    frobeniusSq (unitReads left reads) + frobeniusSq (unitSizes left) + frobeniusSq (Matrix.of out) ≤
      weightDecay left right out := by
  have reads_le : frobeniusSq (unitReads left reads) ≤ ∑ j, size (right j) ^ 2 := by
    rw [frobeniusSq, Finset.sum_comm]
    refine Finset.sum_le_sum fun j _ => ?_
    have scaled : ∑ answer, ‖unitReads left reads answer j‖ ^ 2 =
        ((√(Fintype.card G) * size (left j))⁻¹ * size (reads j)) ^ 2 := by
      simp only [unitReads, of_apply, norm_mul, norm_inv, Complex.norm_real, mul_pow,
        Real.norm_eq_abs, inv_pow, sq_abs, ← Finset.mul_sum, ← size_sq_eq_sum]
    have product_nonneg : 0 ≤ √(Fintype.card G) * size (left j) :=
      mul_nonneg (Real.sqrt_nonneg _) (zero_le_size _)
    rw [scaled]
    refine pow_le_pow_left₀ (mul_nonneg (inv_nonneg.mpr product_nonneg) (zero_le_size _)) ?_ 2
    refine (mul_le_mul_of_nonneg_left (bounded j) (inv_nonneg.mpr product_nonneg)).trans ?_
    rw [← mul_assoc (√(Fintype.card G)), ← mul_assoc]
    exact mul_le_of_le_one_left (zero_le_size _) inv_mul_le_one
  have sizes : frobeniusSq (unitSizes left) = ∑ j, size (left j) ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ other => by simp [unitSizes, diagonal_apply_ne _ other.symm])
      (by simp)]
    simp [unitSizes]
  have writes : frobeniusSq (Matrix.of out) = ∑ j, size (out j) ^ 2 :=
    Finset.sum_congr rfl fun j _ => (size_sq_eq_sum (out j)).symm
  rw [weightDecay, Finset.sum_add_distrib, Finset.sum_add_distrib, sizes, writes]
  linarith

/-- **The volume of what the units read and write is bounded by their weight decay.** -/
theorem volume_readTable_le (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j))) :
    volume (readTable reads out) ≤ (Fintype.card G *
      (weightDecay left right out / (3 * Fintype.card G)) ^ 3) ^ Fintype.card G := by
  classical
  have card_nonneg : (0 : ℝ) ≤ Fintype.card G := Nat.cast_nonneg _
  have decay_nonneg : 0 ≤ weightDecay left right out :=
    Finset.sum_nonneg fun j _ => by positivity
  rw [readTable_eq_mul bounded, volume_smul, Real.sq_sqrt card_nonneg, mul_pow]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  by_cases none : volume (unitReads left reads * (unitSizes left * Matrix.of out)) = 0
  · rw [none]
    positivity
  have independent := injective_of_volume_ne_zero none
  have bound := (volume_three_le (unitReads left reads) (unitSizes left) (Matrix.of out)
    (frame := (1 : Matrix G G ℂ)) (by rwa [Matrix.mul_one]) (frobeniusSq_reads_le bounded)).1
  rwa [Matrix.mul_one, volume_one, one_mul] at bound

end Transformer.TwoBases.HiddenPairs
