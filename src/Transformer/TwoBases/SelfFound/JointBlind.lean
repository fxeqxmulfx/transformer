module

public import Transformer.TwoBases.SelfFound.JointSlope

/-!
# What a blind direction changes in the read values

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `sum_error_product`: what a product of three functions shares with the error of another one.
* `sum_conj_readChange`: along a blind direction the change of what the unit of the second layer
  reads has no amount of the wave of `a / b`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- A product of three functions shares with the error of another one what it shares with that
product, less what it shares with the labels. -/
lemma sum_error_product (read change : Pair → ℂ) (summand out summand' out' : ZMod 97 → ℂ) :
    ∑ question : Question, ∑ candidate : ZMod 97,
      conj (read question.1 * summand question.2 * out candidate -
        if candidate = answer question then 1 else 0) *
          (change question.1 * summand' question.2 * out' candidate) =
      (∑ pair : Pair, conj (read pair) * change pair) * (∑ c, conj (summand c) * summand' c) *
        (∑ q, conj (out q) * out' q) - labelPairing change summand' out' := by
  have term (question : Question) : ∑ candidate : ZMod 97,
      conj (read question.1 * summand question.2 * out candidate -
        if candidate = answer question then 1 else 0) *
          (change question.1 * summand' question.2 * out' candidate) =
      conj (read question.1) * change question.1 * (conj (summand question.2) *
        summand' question.2) * (∑ q, conj (out q) * out' q) -
      change question.1 * summand' question.2 * out' (answer question) := by
    simp only [map_sub, sub_mul, sum_sub_distrib, apply_ite conj, map_one, map_zero, ite_mul,
      one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true, map_mul]
    refine congrArg (· - _) ?_
    rw [mul_sum]
    exact sum_congr rfl fun q _ => by ring
  simp only [term, sum_sub_distrib]
  have product : ∑ question : Question, conj (read question.1) * change question.1 *
      (conj (summand question.2) * summand' question.2) =
        (∑ pair : Pair, conj (read pair) * change pair) * ∑ c, conj (summand c) * summand' c := by
    rw [Fintype.sum_prod_type, sum_mul]
    exact sum_congr rfl fun pair _ => by rw [mul_sum]
  have labels : ∑ question : Question, change question.1 * summand' question.2 *
      out' (answer question) = labelPairing change summand' out' := Fintype.sum_prod_type _
  rw [← sum_mul, product, labels]

omit [Fintype k] [Fintype l] in
/-- The change of what the unit reads along a blind direction has no amount of the wave, whatever
the denominators outside the table count for. -/
lemma sum_conj_readChange (wave_ne : wave ≠ 1) {direction : AllWeights k l}
    (blind : IsBlind wave place unit direction) (first second : Fin 3 → ℂ)
    {count : (ZMod 97)ˣ → ℂ} (count_eq : ∀ b ∈ living, count b = 1) :
    ∑ pair : Pair, count pair.2 * conj (wave (pair.1 / (pair.2 : ZMod 97))) *
      readChange wave place unit first second direction pair = 0 := by
  have line (b : (ZMod 97)ˣ) (b' : (ZMod 97)ˣ) := sum_wave_quotients wave_ne b b'
  have root : ((√97 : ℝ) : ℂ)⁻¹ * 97 = ((√97 : ℝ) : ℂ) := by
    rw [← sqrt_ninety_seven_sq]
    field_simp [sqrt_ninety_seven_ne]
  have each (b : living) : ∑ pair : Pair, count pair.2 *
      conj (wave (pair.1 / (pair.2 : ZMod 97))) *
        (((reads direction unit 0 * first 2 + second 0 * writes direction (place b) 0) *
          (first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / ((b : (ZMod 97)ˣ) : ZMod 97)))) *
            (if (b : (ZMod 97)ˣ) = pair.2 then first 1 else 0) +
        second 0 * first 2 * (numerators direction (place b) pair.1 *
            (if (b : (ZMod 97)ˣ) = pair.2 then first 1 else 0) +
          first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / ((b : (ZMod 97)ˣ) : ZMod 97))) *
            denominators direction (place b) pair.2))) =
      second 0 * first 0 * first 1 * ((√97 : ℝ) : ℂ) * writes direction (place b) 0 +
        second 0 * first 2 * first 1 * (∑ a, conj (wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) *
          numerators direction (place b) a) +
        second 0 * first 2 * first 0 * ((√97 : ℝ) : ℂ) * denominators direction (place b) b := by
    have one : count b = 1 := count_eq b b.2
    have split (a : ZMod 97) (b' : (ZMod 97)ˣ) : count b' * conj (wave (a / (b' : ZMod 97))) *
        (((reads direction unit 0 * first 2 + second 0 * writes direction (place b) 0) *
          (first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97)))) *
            (if (b : (ZMod 97)ˣ) = b' then first 1 else 0) +
        second 0 * first 2 * (numerators direction (place b) a *
            (if (b : (ZMod 97)ˣ) = b' then first 1 else 0) +
          first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) *
            denominators direction (place b) b'))) =
        (if (b : (ZMod 97)ˣ) = b' then count b' * (second 0 * writes direction (place b) 0 *
            first 0 * first 1 * ((√97 : ℝ) : ℂ)⁻¹ * (conj (wave (a / (b' : ZMod 97))) *
              wave (a / ((b : (ZMod 97)ˣ) : ZMod 97)))) +
          count b' * (second 0 * first 2 * first 1 * (conj (wave (a / (b' : ZMod 97))) *
            numerators direction (place b) a)) else 0) +
        count b' * (second 0 * first 2 * first 0 * ((√97 : ℝ) : ℂ)⁻¹ *
          denominators direction (place b) b') * (conj (wave (a / (b' : ZMod 97))) *
            wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) := by
      rw [blind.reads]
      split_ifs <;> ring
    rw [Fintype.sum_prod_type]
    simp only [split, sum_add_distrib, sum_ite_eq, mem_univ, ite_true, one, one_mul]
    rw [sum_comm (s := (univ : Finset (ZMod 97))) (t := (univ : Finset (ZMod 97)ˣ))]
    simp only [← mul_sum, line, ite_true, mul_ite, mul_zero, sum_ite_eq', mem_univ, one, one_mul]
    linear_combination (second 0 * writes direction (place b) 0 * first 0 * first 1 +
      second 0 * first 2 * first 0 * denominators direction (place b) b) * root
  simp only [readChange, mul_sum]
  rw [sum_comm]
  simp only [each, sum_add_distrib, ← mul_sum, blind.numerators, blind.denominators, blind.writes,
    mul_zero, add_zero]

end Transformer.TwoBases.SelfFound
