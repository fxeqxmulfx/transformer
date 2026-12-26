module

public import Transformer.TwoBases.TwoRoads.RealCharacter

/-!
# A character with real weights, in nine units of three phases

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by
characters. A tool of `RealPrices`.

A real row can hold a character turned by a phase and cut to its real part. One product of three
such rows holds more than the wanted product of the characters, but over the three third roots of
unity in two of the rows the rest falls out.

* `sum_phases`: so nine products of three real parts add up to `9 / 4` of the real part of the
  product.
* `sum_turned_sq`: a row of this kind has the square 48, whatever the phase is.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_zero sum_chi_mul_conj)
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (sum_units)

attribute [local instance] fact97

/-- The three phases: the third roots of unity. -/
noncomputable def phase (turn : ZMod 3) : ℂ := ZMod.stdAddChar turn

lemma norm_phase (turn : ZMod 3) : ‖phase turn‖ = 1 := AddChar.norm_apply _ _

lemma phase_add (first second : ZMod 3) : phase (first + second) = phase first * phase second :=
  AddChar.map_add_eq_mul _ _ _

lemma conj_phase (turn : ZMod 3) : conj (phase turn) = phase (-turn) :=
  (AddChar.map_neg_eq_conj _ _).symm

lemma sum_phase_double : ∑ turn, phase (turn + turn) = 0 := by
  have total := AddChar.sum_mulShift (2 : ZMod 3) (ZMod.isPrimitive_stdAddChar 3)
  rw [ite_eq_right (by decide)] at total
  refine (sum_congr rfl fun turn _ => ?_).trans (total.trans Nat.cast_zero)
  rw [phase, mul_two]

/-- Two real parts over the three phases, turned against each other. -/
lemma sum_two_phases (first second : ℂ) :
    ∑ turn, (phase turn * first).re * (phase (-turn) * second).re =
      3 / 2 * (first * second).re := by
  have term (turn : ZMod 3) : (phase turn * first).re * (phase (-turn) * second).re =
      1 / 2 * (first * second).re + 1 / 2 * (phase (turn + turn) * (first * conj second)).re := by
    have one : phase turn * phase (-turn) = 1 := by
      rw [← phase_add, add_neg_cancel]
      exact AddChar.map_zero_eq_one _
    have product (left right : ℂ) : left.re * right.re =
        1 / 2 * (left * right).re + 1 / 2 * (left * conj right).re := by
      simp only [Complex.mul_re, Complex.conj_re, Complex.conj_im]
      ring
    rw [product, map_mul, conj_phase, neg_neg, phase_add]
    refine congrArg₂ (fun left right : ℂ => 1 / 2 * left.re + 1 / 2 * right.re) ?_ ?_
    · linear_combination (first * second) * one
    · ring
  rw [sum_congr rfl fun turn _ => term turn, sum_add_distrib, sum_const, card_univ, ZMod.card,
    ← mul_sum, ← Complex.re_sum, ← sum_mul, sum_phase_double, zero_mul, Complex.zero_re, mul_zero,
    add_zero, nsmul_eq_mul]
  push_cast
  ring

/-- **Nine products of three real parts** give the real part of the product. -/
theorem sum_phases (first second third : ℂ) : ∑ turn, ∑ other, (phase turn * first).re *
    (phase other * second).re * (phase (-(turn + other)) * third).re =
      9 / 4 * (first * second * third).re := by
  have inner (turn : ZMod 3) : ∑ other, (phase turn * first).re * (phase other * second).re *
      (phase (-(turn + other)) * third).re = 3 / 2 * ((phase turn * first).re *
        (phase (-turn) * (second * third)).re) := by
    have pair := sum_two_phases second (phase (-turn) * third)
    have shift (other : ZMod 3) : phase (-(turn + other)) * third =
        phase (-other) * (phase (-turn) * third) := by
      rw [neg_add_rev, phase_add]
      ring
    simp only [shift, mul_assoc ((phase turn * first).re)]
    rw [← mul_sum, pair]
    rw [show second * (phase (-turn) * third) = phase (-turn) * (second * third) by ring]
    ring
  rw [sum_congr rfl fun turn _ => inner turn, ← mul_sum, sum_two_phases, mul_assoc first]
  ring

/-- **A turned character, cut to its real part, has the square 48**, if it is not a real one. -/
theorem sum_turned_sq {character : ZMod 96} (not_real : character + character ≠ 0)
    (turn : ZMod 3) : ∑ number, (phase turn * chi character number).re ^ 2 = 48 := by
  have term (number : ZMod 97) : (phase turn * chi character number).re ^ 2 =
      1 / 2 * (chi character number * conj (chi character number)).re +
        1 / 2 * (phase (turn + turn) * (chi character number *
          conj (chi (-character) number))).re := by
    have one : phase turn * conj (phase turn) = 1 := by
      rw [Complex.mul_conj', norm_phase]
      norm_num
    rw [← conj_chi, Complex.conj_conj, phase_add]
    have square (value : ℂ) : value.re ^ 2 =
        1 / 2 * (value * conj value).re + 1 / 2 * (value * value).re := by
      simp only [Complex.mul_re, Complex.conj_re, Complex.conj_im]
      ring
    rw [square, map_mul]
    refine congrArg₂ (fun left right : ℂ => 1 / 2 * left.re + 1 / 2 * right.re) ?_ ?_
    · linear_combination (chi character number * conj (chi character number)) * one
    · ring
  have apart : character ≠ -character := fun same => not_real (by
    nth_rewrite 1 [same]
    exact neg_add_cancel _)
  rw [sum_congr rfl fun number _ => term number, sum_add_distrib, ← mul_sum, ← mul_sum,
    ← Complex.re_sum, ← Complex.re_sum, ← mul_sum, sum_chi_mul_conj, sum_chi_mul_conj,
    ite_eq_left rfl, ite_eq_right apart, mul_zero, Complex.zero_re]
  norm_num

/-- The same over the nonzero numbers. -/
lemma sum_turned_sq_units {character : ZMod 96} (not_real : character + character ≠ 0)
    (turn : ZMod 3) :
    ∑ number : (ZMod 97)ˣ, (phase turn * chi character number).re ^ 2 = 48 := by
  rw [sum_units (function := fun number => (phase turn * chi character number).re ^ 2)
    (by simp [chi_zero]), sum_turned_sq not_real]

example := sum_turned_sq (character := 1) (by decide) 2

end Transformer.TwoBases.TwoRoads
