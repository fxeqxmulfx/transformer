module

public import Transformer.TwoBases.SelfFound.EndsNetwork
public import Transformer.TwoBases.SelfFound.EndsServed

/-!
# The units of the known ends hold characters that agree

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the local minima of `EndsMinimum`.

* `characters_of_shared`: each unit of a `sharedNetwork` holds only characters that agree at all
  ratios of the waves. This does not need the service or the excess. It follows from
  `characters_agree` and the definition of `SharedLines`, by which each wave turns each line by a
  constant.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {waves : Finset (ZMod 97)ˣ} (place : (ZMod 97)ˣ ↪ k)
  (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ} {first second : ℝ}

local notation "network" => sharedNetwork place reader line turn first second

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

/-- A unit of the network with the even mixtures has a share of a character and of its product with
the Legendre symbol, which agree at the ratios of the squares by `characters_of_shared`. -/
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
