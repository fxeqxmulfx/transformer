module

public import Transformer.TwoBases.HiddenPairs.DecayVolume

/-!
# When the bound of the volume is attained, the layer has the cost of the clock

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units.

`DecayVolume` bounds the volume of what the units read and write by their weight decay. Here the bound is
attained.

* `sizes_of_volume`: then every `left` that is not zero has one squared size, a third of the weight decay
  for each answer, and at least `|G|` of them are not zero.
* `cost_le_of_volume`: so with the weight decay `3 |G| ^ (4/3)` the sum of the products of the three sizes,
  the `cost` of `Defs`, is at most `|G| ^ (3/2)`.

`Least` says what a layer of this cost is, and `DecayLeast` joins the two.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [Fintype G] [DecidableEq G] [Nonempty G] {k : Type*} [Fintype k]
  {left right out reads : k → G → ℂ}

/-- When the bound is attained, the squared size of every `left` that is not zero is a third of the
weight decay for each answer, and at least `|G|` of them are not zero. -/
lemma sizes_of_volume (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j)))
    (some_decay : 0 < weightDecay left right out)
    (attained : (Fintype.card G * (weightDecay left right out / (3 * Fintype.card G)) ^ 3) ^
      Fintype.card G ≤ volume (readTable reads out)) :
    (∀ j, size (left j) ≠ 0 → size (left j) ^ 2 = weightDecay left right out / (3 * Fintype.card G)) ∧
      Fintype.card G * (weightDecay left right out / (3 * Fintype.card G)) ≤
        ∑ j, size (left j) ^ 2 := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  set rate := weightDecay left right out / (3 * Fintype.card G) with rate_eq
  have rate_pos : 0 < rate := by positivity
  have large : (rate ^ 3) ^ Fintype.card G ≤
      volume (unitReads left reads * (unitSizes left * Matrix.of out)) := by
    rw [readTable_eq_mul bounded, volume_smul, Real.sq_sqrt card_pos.le, mul_pow] at attained
    exact le_of_mul_le_mul_left attained (by positivity)
  have some_volume : volume (unitReads left reads * (unitSizes left * Matrix.of out)) ≠ 0 :=
    ((by positivity : 0 < (rate ^ 3) ^ Fintype.card G).trans_le large).ne'
  have independent := injective_of_volume_ne_zero some_volume
  obtain ⟨⟨combination, spans⟩, -, stretch⟩ := (volume_three_le (unitReads left reads)
    (unitSizes left) (Matrix.of out) (frame := (1 : Matrix G G ℂ)) (by rwa [Matrix.mul_one])
    (frobeniusSq_reads_le bounded)).2 (by rwa [Matrix.mul_one, volume_one, one_mul])
  rw [Matrix.mul_one, conjTranspose_unitSizes] at spans
  rw [Matrix.mul_one, ← rate_eq] at stretch
  have fourth : unitSizes left * (unitSizes left * (unitSizes left * unitSizes left)) =
      (rate : ℂ) • (unitSizes left * unitSizes left) := by
    have adjoint : unitSizes left = combinationᴴ * (Matrix.of out)ᴴ := by
      rw [← conjTranspose_mul, ← spans, conjTranspose_unitSizes]
    calc _ = combinationᴴ * ((unitSizes left * Matrix.of out)ᴴ *
          (unitSizes left * Matrix.of out)) * combination := by
          rw [conjTranspose_mul, conjTranspose_unitSizes]
          simp only [Matrix.mul_assoc]
          rw [← spans, ← Matrix.mul_assoc combinationᴴ, ← adjoint]
      _ = _ := by
          rw [stretch, Matrix.mul_smul, Matrix.smul_mul]
          simp only [Matrix.mul_assoc]
          rw [← spans, ← Matrix.mul_assoc, ← adjoint]
  have alive (j : k) (some_size : size (left j) ≠ 0) : size (left j) ^ 2 = rate := by
    have entry := congrFun (congrFun fourth j) j
    simp only [unitSizes, diagonal_mul_diagonal, Matrix.smul_apply, diagonal_apply_eq, smul_eq_mul] at entry
    norm_cast at entry
    refine mul_right_cancel₀ (mul_ne_zero some_size some_size) ?_
    linarith
  refine ⟨alive, ?_⟩
  have count : Fintype.card G ≤ Fintype.card {j // (size (left j) : ℂ) ≠ 0} := by
    rw [← rank_diagonal, ← rank_of_isUnit _ (mulVec_injective_iff_isUnit.mp independent)]
    exact (rank_mul_le_right _ _).trans (rank_mul_le_left _ _)
  rw [Fintype.card_subtype] at count
  refine (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr count) rate_pos.le).trans ?_
  rw [← nsmul_eq_mul, ← Finset.sum_const, Finset.sum_congr rfl fun j mem =>
    (alive j (by exact_mod_cast (Finset.mem_filter.mp mem).2)).symm]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _

/-- **At the least weight decay the cost is that of the clock**: a layer with the weight decay
`3 |G| ^ (4/3)` whose table of readings has the volume `(|G| ^ 2) ^ |G|`. -/
theorem cost_le_of_volume (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j)))
    (decay : weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))
    (attained : ((Fintype.card G : ℝ) ^ 2) ^ Fintype.card G ≤ volume (readTable reads out)) :
    ∑ j, size (left j) * size (right j) * size (out j) ≤ √(Fintype.card G) * Fintype.card G := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  have cube := rpow_third_cube card_pos.le
  rw [rpow_four_thirds card_pos] at decay
  set root := (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)
  have rate : weightDecay left right out / (3 * Fintype.card G) = root := by
    rw [decay]
    field_simp
  obtain ⟨alive, many⟩ := sizes_of_volume bounded (by rw [decay]; positivity)
    (by rwa [rate, cube, ← sq])
  rw [rate] at many
  have square := Real.sq_sqrt root_pos.le
  have nonneg := Real.sqrt_nonneg root
  have unit (j : k) : size (left j) * size (right j) * size (out j) ≤
      √root / 2 * (size (right j) ^ 2 + size (out j) ^ 2) := by
    have right_nonneg := zero_le_size (right j)
    have out_nonneg := zero_le_size (out j)
    have small : size (left j) ≤ √root := by
      by_cases none : size (left j) = 0
      · rw [none]
        exact nonneg
      · exact Real.le_sqrt_of_sq_le (by rw [alive j none, rate])
    calc _ ≤ √root * (size (right j) * size (out j)) := by
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_right small (mul_nonneg right_nonneg out_nonneg)
      _ ≤ _ := by nlinarith [mul_nonneg nonneg (sq_nonneg (size (right j) - size (out j)))]
  refine (Finset.sum_le_sum fun j _ => unit j).trans ?_
  have split : weightDecay left right out = ∑ j, size (left j) ^ 2 +
      ∑ j, (size (right j) ^ 2 + size (out j) ^ 2) := by
    rw [weightDecay, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => add_assoc _ _ _
  have three_halves : √root * root = √(Fintype.card G) := by
    refine ((Real.sqrt_eq_iff_mul_self_eq card_pos.le (by positivity)).mpr ?_).symm
    rw [← cube]
    linear_combination -(root ^ 2) * square
  rw [← Finset.mul_sum, ← three_halves]
  have rest : ∑ j, (size (right j) ^ 2 + size (out j) ^ 2) ≤ 2 * (Fintype.card G * root) := by
    linarith
  exact (mul_le_mul_of_nonneg_left rest (by positivity)).trans_eq (by ring)

end Transformer.TwoBases.HiddenPairs
