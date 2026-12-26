module

public import Transformer.TwoBases.SelfFound.EndsShared

/-!
# The weight decay of the network whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `firstSquares_shared`, `secondSquares_shared`: the three functions of a unit have one size in
  each layer.
* `norm_sq_shared`: the weight decay of the network.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (place : (ZMod 97)ˣ ↪ k)
  (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ} {first second : ℝ}

local notation "network" => sharedNetwork place reader line turn first second

omit [Fintype k] in
/-- The squared sizes of the functions of a unit of the first layer. -/
lemma firstSquares_shared (lines : SharedLines waves line turn) [Nonempty waves] (i : (ZMod 97)ˣ) :
    firstSquares network (place i) = 3 * first ^ 2 := by
  have own : size (line i) ^ 2 = 1 := by
    have h := lines.orthonormal i i
    rw [ite_eq_left rfl] at h
    simp only [Complex.mul_conj'] at h
    rw [size_sq_eq_sum]
    exact_mod_cast h
  have numerator : size (numerators network (place i)) ^ 2 = first ^ 2 := by
    have value : numerators network (place i) = fun a =>
        (first : ℂ) * partner ZMod.stdAddChar (line i) a :=
      funext fun a => numerators_shared place reader line turn first second i a
    have square := norm_partner stdAddChar_ne (line i)
    rw [value, size_sq_mul, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    have : size (fun a => partner ZMod.stdAddChar (line i) a) = size (line i) := by
      rw [← square, EuclideanSpace.norm_eq]; rfl
    rw [this, own, mul_one]
  have denominator : size (denominators network (place i)) ^ 2 = first ^ 2 := by
    have value : denominators network (place i) = fun b => (first : ℂ) * line i b :=
      funext fun b => denominators_shared place reader line turn first second i b
    rw [value, size_sq_mul, Complex.norm_real, Real.norm_eq_abs, sq_abs, own, mul_one]
  have write : size (writes network (place i)) ^ 2 = first ^ 2 := by
    have value : writes network (place i) = fun channel => (first : ℂ) *
        (((√waves.card : ℝ) : ℂ)⁻¹ * turnWrite waves turn i channel) :=
      funext fun channel => writes_shared place reader line turn first second i channel
    have channels : ∑ channel, ‖turnWrite waves turn i channel‖ ^ 2 = waves.card := by
      rw [← Fintype.sum_of_injective (fun r : waves => ((r : (ZMod 97)ˣ) : ZMod 97))
        (Units.val_injective.comp Subtype.val_injective) (fun _ => (1 : ℝ)) _
        (fun channel outside => ?_) fun r => ?_]
      · simp
      · have none (r : waves) : ((r : (ZMod 97)ˣ) : ZMod 97) ≠ channel := fun same =>
          outside ⟨r, same⟩
        simp [turnWrite, none]
      · rw [turnWrite_at, RCLike.norm_conj, lines.norm_turn i r.2, one_pow]
    rw [value, size_sq_mul, size_sq_mul, size_sq_eq_sum, channels, Complex.norm_real,
      Real.norm_eq_abs, sq_abs, norm_inv, Complex.norm_real,
      Real.norm_of_nonneg (Real.sqrt_nonneg _), inv_pow, Real.sq_sqrt (Nat.cast_nonneg _),
      inv_mul_cancel₀ card_waves_pos.ne', mul_one]
  rw [firstSquares, numerator, denominator, write]
  ring

omit [Fintype k] in
/-- The squared sizes of the functions of a unit of the second layer. -/
lemma secondSquares_shared (r : waves) :
    secondSquares network (reader r) = 3 * second ^ 2 := by
  have unimodular (r : waves) (c : ZMod 97) : ‖waveAt r c‖ = 1 := AddChar.norm_apply _ _
  have square : ((√97 : ℝ)⁻¹) ^ 2 * 97 = 1 := by
    rw [inv_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have reading : size (reads network (reader r)) ^ 2 = second ^ 2 := by
    simp only [size_sq_eq_sum, reads_shared, apply_ite norm, Complex.norm_real, Real.norm_eq_abs,
      norm_zero, ite_pow, sq_abs, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      sum_ite_eq, mem_univ, ite_true]
  have summand : size (summands network (reader r)) ^ 2 = second ^ 2 := by
    simp only [size_sq_eq_sum, summands_shared, norm_mul, norm_inv, Complex.norm_real,
      Real.norm_eq_abs, unimodular, mul_one, mul_pow, sq_abs, sum_const, card_univ, ZMod.card,
      nsmul_eq_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
    push_cast
    linear_combination second ^ 2 * square
  have out : size (outs network (reader r)) ^ 2 = second ^ 2 := by
    simp only [size_sq_eq_sum, outs_shared, norm_mul, norm_inv, Complex.norm_real,
      Real.norm_eq_abs, RCLike.norm_conj, unimodular, mul_one, mul_pow, sq_abs, sum_const,
      card_univ, ZMod.card, nsmul_eq_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
    push_cast
    linear_combination second ^ 2 * square
  rw [secondSquares, reading, summand, out]
  ring

/-- **The weight decay of the network.** -/
lemma norm_sq_shared [Fintype l] (lines : SharedLines waves line turn) [Nonempty waves] :
    ‖(network : AllWeights k l)‖ ^ 2 = 288 * first ^ 2 + 3 * waves.card * second ^ 2 := by
  have firstLayer : ∑ j, firstSquares network j = ∑ i, firstSquares network (place i) :=
    (Fintype.sum_of_injective place place.injective _ _ (fun j outside => by
      simp [firstSquares, size, numerators, denominators, writes,
        first_shared_eq_zero place reader line turn first second outside]) fun _ => rfl).symm
  have secondLayer : ∑ u, secondSquares network u = ∑ r, secondSquares network (reader r) :=
    (Fintype.sum_of_injective reader reader.injective _ _ (fun u outside => by
      simp [secondSquares, size, reads, summands, outs,
        second_shared_eq_zero place reader line turn first second outside]) fun _ => rfl).symm
  rw [norm_sq_weights, firstLayer, secondLayer]
  simp only [firstSquares_shared place reader lines, secondSquares_shared, sum_const, card_univ,
    card_nonzero, Fintype.card_coe, nsmul_eq_mul]
  push_cast
  ring

end Transformer.TwoBases.SelfFound
