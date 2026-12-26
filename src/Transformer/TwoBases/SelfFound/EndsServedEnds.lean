module

public import Transformer.TwoBases.SelfFound.EndsServedLayer
public import Transformer.TwoBases.SelfFound.EndsSharedDecay

/-!
# The first layer of the known ends has no excess

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the local minima of `EndsMinimum`.

* `excess_shared`: the first layer of a `sharedNetwork` delivers its waves with the least path size,
  whatever its lines are, and `pathSize_shared` is the path size of each of its units. So
  `characters_of_layer` can be used at weights of the size of a whole network, and its right side
  is `0` there.
* `characters_of_shared`: each unit holds only characters that agree at all ratios of the waves.
  This is no fruit of the excess. It follows from `characters_agree` and the definition of
  `SharedLines`, by which each wave turns each line by a constant.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} {waves : Finset (ZMod 97)ˣ} (place : (ZMod 97)ˣ ↪ k)
  (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ} {first second : ℝ}

local notation "network" => sharedNetwork place reader line turn first second

lemma SharedLines.size_line (lines : SharedLines waves line turn) (i : (ZMod 97)ˣ) :
    size (line i) = 1 := by
  have h := lines.orthonormal i i
  rw [ite_eq_left rfl] at h
  simp only [Complex.mul_conj'] at h
  refine (pow_eq_one_iff_of_nonneg (zero_le_size _) two_ne_zero).mp ?_
  rw [size_sq_eq_sum]
  exact_mod_cast h

lemma size_mul_of_nonneg {X : Type*} [Fintype X] {factor : ℝ} (nonneg : 0 ≤ factor)
    (function : X → ℂ) : size (fun x => (factor : ℂ) * function x) = factor * size function := by
  refine (pow_left_inj₀ (zero_le_size _) (mul_nonneg nonneg (zero_le_size _)) two_ne_zero).mp ?_
  rw [size_sq_mul, Complex.norm_real, Real.norm_of_nonneg nonneg, mul_pow]

lemma takes_shared (i : (ZMod 97)ˣ) (r : waves) : takes reader network (place i) r =
    ((second * (first * (√waves.card)⁻¹) : ℝ) : ℂ) * conj (turn i r) := by
  simp only [takes, reads_shared, ite_mul, zero_mul, sum_ite_eq, mem_univ, ite_true, writes_shared,
    turnWrite_at]
  push_cast
  ring

/-- The path size of each unit of the network. -/
lemma pathSize_shared [Nonempty waves] (lines : SharedLines waves line turn)
    (first_nonneg : 0 ≤ first) (second_nonneg : 0 ≤ second) (i : (ZMod 97)ˣ) :
    pathSize reader network (place i) = second * first ^ 3 := by
  have card_pos := card_waves_pos (waves := waves)
  have numerator : size (numerators network (place i)) = first := by
    have value : numerators network (place i) = fun a =>
        (first : ℂ) * partner ZMod.stdAddChar (line i) a :=
      funext fun a => numerators_shared place reader line turn first second i a
    have whole : size (fun a => partner ZMod.stdAddChar (line i) a) = size (line i) := by
      rw [← norm_partner stdAddChar_ne (line i), EuclideanSpace.norm_eq, size]
    rw [value, size_mul_of_nonneg first_nonneg, whole, lines.size_line, mul_one]
  have denominator : size (denominators network (place i)) = first := by
    have value : denominators network (place i) = fun b => (first : ℂ) * line i b :=
      funext fun b => denominators_shared place reader line turn first second i b
    rw [value, size_mul_of_nonneg first_nonneg, lines.size_line, mul_one]
  have taken : size (takes reader network (place i)) = second * first := by
    have turns : size (fun r : waves => conj (turn i r)) = √waves.card := by
      simp only [size, RCLike.norm_conj]
      rw [sum_congr rfl fun r _ => by rw [lines.norm_turn i r.2, one_pow], sum_const, card_univ,
        Fintype.card_coe, nsmul_eq_mul, mul_one]
    rw [show takes reader network (place i) = _ from funext (takes_shared place reader i),
      size_mul_of_nonneg (by positivity), turns]
    have : √(waves.card : ℝ) ≠ 0 := (Real.sqrt_pos.mpr card_pos).ne'
    field_simp
  rw [pathSize, numerator, denominator, taken]
  ring

variable [Fintype k]

/-- **The first layer of the known ends has the least path size** for what it delivers, whatever its
lines are. -/
theorem excess_shared [Nonempty waves] (lines : SharedLines waves line turn)
    (first_nonneg : 0 ≤ first) (second_nonneg : 0 ≤ second) : excess reader network = 0 := by
  have card_pos := card_waves_pos (waves := waves)
  have paths : ∑ j, pathSize reader network j = 96 * (second * first ^ 3) := by
    rw [← Fintype.sum_of_injective place place.injective
      (fun _ => second * first ^ 3) _ (fun j outside => ?_) fun i =>
        (pathSize_shared place reader lines first_nonneg second_nonneg i).symm]
    · rw [sum_const, card_univ, card_nonzero, nsmul_eq_mul]
      norm_num
    · have empty : numerators network j = 0 := funext fun a =>
        first_shared_eq_zero place reader line turn first second outside (.inl a)
      rw [pathSize, empty]
      simp [size]
  have whole : delivered reader network = waves.card * (9312 * (second * first ^ 3 *
      ((√waves.card)⁻¹ * (√97)⁻¹))) := by
    have own (r : waves) : ∑ pair : Pair, layerRead network (reader r) pair *
        conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) =
          ((9312 * (second * first ^ 3 * ((√waves.card)⁻¹ * (√97)⁻¹)) : ℝ) : ℂ) := by
      have term (pair : Pair) : layerRead network (reader r) pair *
          conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) = ((second * first ^ 3 *
            ((√waves.card)⁻¹ * (√97)⁻¹) : ℝ) : ℂ) *
              (conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) *
                waveAt r (pair.1 / (pair.2 : ZMod 97))) := by
        rw [layerRead_shared place reader first second lines]
        push_cast
        ring
      simp only [term, ← mul_sum]
      rw [sum_pair_waves, ite_eq_left rfl]
      push_cast
      ring
    rw [delivered, sum_congr rfl fun r _ => by rw [own r, Complex.norm_real,
      Real.norm_of_nonneg (by positivity)], sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  rw [excess, paths, whole, Real.sqrt_mul (by norm_num)]
  have wave_root : √(waves.card : ℝ) ^ 2 = waves.card := Real.sq_sqrt card_pos.le
  have root : √(97 : ℝ) ^ 2 = 97 := Real.sq_sqrt (by norm_num)
  have wave_root_ne : √(waves.card : ℝ) ≠ 0 := (Real.sqrt_pos.mpr card_pos).ne'
  have root_ne : √(97 : ℝ) ≠ 0 := by positivity
  field_simp
  rw [wave_root, root]
  ring

omit [Fintype k] in
/-- **Every unit of the networks `sharedNetwork` holds characters that agree at all ratios of the
waves.** These are the networks at which `exists_sharedNetwork_minimum` has its local minima.

**What it does not say.** This is by construction: `SharedLines` asks that each wave turns each line
by a constant, and `characters_agree` does the rest. It speaks of these networks themselves, not of
the points near them at which a run can end, nor of other local minima. -/
theorem characters_of_shared (lines : SharedLines waves line turn) (i : (ZMod 97)ˣ)
    {character another : MulChar (ZMod 97) ℂ}
    (share : characterPart (denominators network (place i)) character ≠ 0)
    (also : characterPart (denominators network (place i)) another ≠ 0) :
    AgreeOn waves character another := by
  have value : denominators network (place i) = fun b => (first : ℂ) * line i b :=
    funext fun b => denominators_shared place reader line turn first second i b
  rw [value] at share also
  refine fun r hr s hs => characters_agree (r := r / s) ⟨turn i r * conj (turn i s), fun b => ?_⟩
    (right_ne_zero_of_mul share) (right_ne_zero_of_mul also)
  have one := lines.turned i r hr (s⁻¹ * b)
  have two := lines.turned i s hs (s⁻¹ * b)
  rw [mul_inv_cancel_left] at two
  rw [div_eq_mul_inv, mul_assoc, one, two]
  linear_combination -(first * turn i r * line i (s⁻¹ * b)) * lines.conj_turn_mul i hs

/-- The waves of the squares with the even mixtures of two characters: no excess, and `96` units
with the path size `1`, as `characters_of_small_excess` and `characters_of_no_excess` ask. -/
example : squares.Nonempty ∧ ∀ weights, weights = sharedNetwork (Function.Embedding.refl _)
      (Function.Embedding.refl squares) (mixedLine (fun _ => √(1 / 2)) fun _ => √(1 / 2))
        (fun i r => characterOf i (r : ZMod 97)) 1 1 →
    excess (Function.Embedding.refl squares) weights = 0 ∧
      ∀ j, pathSize (Function.Embedding.refl squares) weights j = 1 := by
  have nonempty : squares.Nonempty := card_pos.mp (by rw [card_squares]; norm_num)
  have : Nonempty squares := nonempty.to_subtype
  have lines := sharedLines_mixed proportions_even
  refine ⟨nonempty, ?_⟩
  rintro weights rfl
  exact ⟨excess_shared _ _ lines zero_le_one zero_le_one, fun j =>
    (pathSize_shared (Function.Embedding.refl _) _ lines zero_le_one zero_le_one j).trans
      (by norm_num)⟩

/-- A unit of this network has a share of a character and of its product with the Legendre symbol,
which agree at the ratios of the squares by `characters_of_shared`. -/
example (i : (ZMod 97)ˣ) : AgreeOn squares (characterOf i) (characterOf i * legendre) := by
  classical
  have whole : (√96 : ℝ) ≠ 0 := by positivity
  have sign : side (characterOf i) ≠ 0 := fun zero => by
    have h := side_mul_self (characterOf i)
    rw [zero, zero_mul] at h
    exact zero_ne_one h
  have differs := mul_legendre_ne (characterOf i)
  refine characters_of_shared (place := Function.Embedding.refl (ZMod 97)ˣ)
    (reader := Function.Embedding.refl squares) (first := 1) (second := 1)
      (sharedLines_mixed proportions_even) i ?_ ?_ <;>
    simp only [characterPart, denominators_shared, Complex.ofReal_one, one_mul,
      sum_mixedLine_conj]
  · simp [differs, whole]
  · simp [differs.symm, whole, sign]

end Transformer.TwoBases.SelfFound
