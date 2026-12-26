module

public import Transformer.TwoBases.Standstill.Defs

/-!
# The signal that a product can hold is at most `√97` times its size

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: how flat the loss is where
the network has no part of the quotient.

What the guess of the standstill misses is a table of `a`, `b`, `c` and the candidate. Read it as a
matrix from the pairs `(b, c)` to the pairs `(a, candidate)`. It lengthens no function of `(b, c)`
by more than `√97` (`sum_sq_missed_le`): `missed` is what the labels make of a function that adds up
to `0` over `b`, two different `b` do not meet on it, and one `b` permutes the 97 values of `c` once
for each `a`.

* `norm_sum_missed_mul_le`: so a product of a function of `(a, candidate)` and one of `(b, c)` holds
  a signal of at most `√97` times the two sizes.

A character for the quotient and a wave for `c` and the candidate reach `√97` (`Mode`), so no choice
of the parts has a steeper way out of the standstill.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

attribute [local instance] fact97

/-- What a function of `(b, c)` has beyond its mean over `b`. -/
noncomputable def beyondMean (table : (ZMod 97)ˣ → ZMod 97 → ℝ) (denominator : (ZMod 97)ˣ)
    (summand : ZMod 97) : ℝ :=
  table denominator summand - (∑ other, table other summand) / 96

lemma sum_beyondMean (table : (ZMod 97)ˣ → ZMod 97 → ℝ) (summand : ZMod 97) :
    ∑ denominator, beyondMean table denominator summand = 0 := by
  simp only [beyondMean, sum_sub_distrib, sum_const, card_univ, card_units, nsmul_eq_mul]
  ring

/-- Taking the mean off shortens a function. -/
lemma sum_sq_beyondMean_le (table : (ZMod 97)ˣ → ZMod 97 → ℝ) :
    ∑ denominator, ∑ summand, beyondMean table denominator summand ^ 2 ≤
      ∑ denominator, ∑ summand, table denominator summand ^ 2 := by
  rw [sum_comm, sum_comm (f := fun denominator summand => table denominator summand ^ 2)]
  refine sum_le_sum fun summand _ => ?_
  set total := ∑ other, table other summand with total_eq
  have expand : ∑ denominator, beyondMean table denominator summand ^ 2 =
      ∑ denominator, table denominator summand ^ 2 - total ^ 2 / 96 := by
    simp only [beyondMean, ← total_eq, sub_sq, sum_add_distrib, sum_sub_distrib,
      sum_const, card_univ, card_units, nsmul_eq_mul, ← sum_mul, ← mul_sum]
    push_cast
    ring
  rw [expand]
  exact sub_le_self _ (by positivity)

/-- The labels read a function of `(b, c)` at the `c` that a candidate needs. -/
lemma sum_label_mul (table : (ZMod 97)ˣ → ZMod 97 → ℝ) (numerator candidate : ZMod 97) :
    ∑ denominator, ∑ summand, label ((numerator, denominator), summand) candidate *
        table denominator summand =
      ∑ denominator : (ZMod 97)ˣ,
        table denominator (candidate - numerator / (denominator : ZMod 97)) := by
  refine sum_congr rfl fun denominator _ => ?_
  have only (summand : ZMod 97) : candidate = numerator / (denominator : ZMod 97) + summand ↔
      summand = candidate - numerator / (denominator : ZMod 97) := by
    rw [eq_sub_iff_add_eq, add_comm, eq_comm]
  simp [label, answer, only]

/-- What the guess misses reads only what a function has beyond its mean over `b`. -/
lemma sum_missed_mul (table : (ZMod 97)ˣ → ZMod 97 → ℝ) (numerator candidate : ZMod 97) :
    ∑ denominator, ∑ summand, missed ((numerator, denominator), summand) candidate *
        table denominator summand =
      ∑ denominator : (ZMod 97)ˣ,
        beyondMean table denominator (candidate - numerator / (denominator : ZMod 97)) := by
  have guessed : ∑ denominator, ∑ summand, guess ((numerator, denominator), summand) candidate *
      table denominator summand =
        ∑ denominator : (ZMod 97)ˣ, ∑ summand, label ((numerator, denominator), summand) candidate *
          ((∑ other, table other summand) / 96) := by
    rw [sum_comm, sum_comm (f := fun (denominator : (ZMod 97)ˣ) summand =>
      label ((numerator, denominator), summand) candidate * ((∑ other, table other summand) / 96))]
    refine sum_congr rfl fun summand _ => ?_
    rw [← sum_mul, sum_label_denominator]
    change ∑ denominator, guess ((numerator, 1), summand) candidate * table denominator summand = _
    rw [← mul_sum]
    ring
  simp only [missed, sub_mul, sum_sub_distrib]
  rw [guessed, sum_label_mul, sum_label_mul (fun _ summand => (∑ other, table other summand) / 96),
    ← sum_sub_distrib]
  rfl

/-- Two readings of the same function at two denominators, summed over `a` and the candidate. -/
lemma sum_two_denominators (table : (ZMod 97)ˣ → ZMod 97 → ℝ) (first second : (ZMod 97)ˣ) :
    ∑ numerator : ZMod 97, ∑ candidate : ZMod 97,
        table first (candidate - numerator / (first : ZMod 97)) *
          table second (candidate - numerator / (second : ZMod 97)) =
      if first = second then 97 * ∑ summand, table first summand ^ 2
      else (∑ summand, table first summand) * ∑ summand, table second summand := by
  have shifted (numerator : ZMod 97) : ∑ candidate : ZMod 97,
      table first (candidate - numerator / (first : ZMod 97)) *
        table second (candidate - numerator / (second : ZMod 97)) =
      ∑ summand, table first summand * table second
        (summand + numerator * ((first : ZMod 97)⁻¹ - (second : ZMod 97)⁻¹)) := by
    rw [← Equiv.sum_comp (Equiv.addRight (numerator / (first : ZMod 97)))]
    refine sum_congr rfl fun summand _ => ?_
    simp only [Equiv.coe_addRight, add_sub_cancel_right]
    congr 2
    ring
  simp only [shifted]
  by_cases same : first = second
  · subst same
    simp only [sub_self, mul_zero, add_zero, ite_true, sum_const, card_univ,
      ZMod.card, nsmul_eq_mul, sq]
    norm_num
  · have apart : (first : ZMod 97)⁻¹ - (second : ZMod 97)⁻¹ ≠ 0 := fun zero =>
      same (Units.ext (inv_injective (sub_eq_zero.1 zero)))
    rw [ite_eq_right same, sum_comm, sum_mul]
    refine sum_congr rfl fun summand _ => ?_
    rw [← mul_sum]
    congr 1
    exact Equiv.sum_comp ((Equiv.mulRight₀ _ apart).trans (Equiv.addLeft summand)) (table second)

/-- **What the guess misses lengthens no function of `(b, c)` by more than `√97`.** -/
theorem sum_sq_missed_le (table : (ZMod 97)ˣ → ZMod 97 → ℝ) :
    ∑ numerator, ∑ candidate, (∑ denominator, ∑ summand,
        missed ((numerator, denominator), summand) candidate * table denominator summand) ^ 2 ≤
      97 * ∑ denominator, ∑ summand, table denominator summand ^ 2 := by
  set rest := beyondMean table with rest_eq
  set total := fun denominator => ∑ summand, rest denominator summand with total_eq
  have expand : ∑ numerator, ∑ candidate, (∑ denominator, ∑ summand,
      missed ((numerator, denominator), summand) candidate * table denominator summand) ^ 2 =
        ∑ first, ∑ second, if first = second then 97 * ∑ summand, rest first summand ^ 2
          else total first * total second := by
    simp only [sum_missed_mul, ← rest_eq, sq, sum_mul_sum]
    simp only [total_eq, ← sq, ← sum_two_denominators]
    rw [sum_congr rfl fun numerator _ => sum_comm, sum_comm]
    refine sum_congr rfl fun first _ => ?_
    rw [sum_congr rfl fun numerator _ => sum_comm, sum_comm]
  have split (first second : (ZMod 97)ˣ) :
      (if first = second then 97 * ∑ summand, rest first summand ^ 2
        else total first * total second) = total first * total second +
          if first = second then 97 * ∑ summand, rest first summand ^ 2 - total first ^ 2
            else 0 := by
    by_cases same : first = second
    · subst same
      simp only [ite_true]
      ring
    · simp [same]
  have nothing : ∑ denominator, total denominator = 0 := by
    rw [total_eq, sum_comm]
    exact sum_eq_zero fun summand _ => sum_beyondMean table summand
  rw [expand]
  simp only [split, sum_add_distrib, ← mul_sum, nothing, mul_zero, zero_add,
    sum_ite_eq, mem_univ, ite_true, sum_sub_distrib]
  calc _ ≤ 97 * ∑ denominator, ∑ summand, rest denominator summand ^ 2 :=
        sub_le_self _ (sum_nonneg fun _ _ => sq_nonneg _)
    _ ≤ _ := mul_le_mul_of_nonneg_left (sum_sq_beyondMean_le table) (by norm_num)

/-- **A product of a function of `(a, candidate)` and a function of `(b, c)` holds a signal of at
most `√97` times the two sizes.** -/
theorem norm_sum_missed_mul_le (first : ZMod 97 → ZMod 97 → ℂ) (second : (ZMod 97)ˣ → ZMod 97 → ℂ) :
    ‖∑ question, ∑ candidate, (missed question candidate : ℂ) *
        (first question.1.1 candidate * second question.1.2 question.2)‖ ≤
      √97 * (√(∑ numerator, ∑ candidate, ‖first numerator candidate‖ ^ 2) *
        √(∑ denominator, ∑ summand, ‖second denominator summand‖ ^ 2)) := by
  set read := fun numerator candidate => ∑ denominator, ∑ summand,
    (missed ((numerator, denominator), summand) candidate : ℂ) * second denominator summand
    with read_eq
  have regroup : ∑ question : Question, ∑ candidate, (missed question candidate : ℂ) *
      (first question.1.1 candidate * second question.1.2 question.2) =
        ∑ place : ZMod 97 × ZMod 97, first place.1 place.2 * read place.1 place.2 := by
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine sum_congr rfl fun numerator _ => ?_
    simp only [read_eq, mul_sum]
    rw [sum_congr rfl fun denominator _ => sum_comm, sum_comm]
    exact sum_congr rfl fun candidate _ => sum_congr rfl fun denominator _ =>
      sum_congr rfl fun summand _ => mul_left_comm _ _ _
  have longer : ∑ place : ZMod 97 × ZMod 97, ‖read place.1 place.2‖ ^ 2 ≤
      97 * ∑ denominator, ∑ summand, ‖second denominator summand‖ ^ 2 := by
    have parts (value : ℂ) : ‖value‖ ^ 2 = value.re ^ 2 + value.im ^ 2 := by
      rw [Complex.sq_norm, Complex.normSq_apply]
      ring
    have real := sum_sq_missed_le fun denominator summand => (second denominator summand).re
    have imaginary := sum_sq_missed_le fun denominator summand => (second denominator summand).im
    rw [Fintype.sum_prod_type]
    simp only [parts, read_eq, Complex.re_sum, Complex.im_sum, Complex.re_ofReal_mul,
      Complex.im_ofReal_mul, sum_add_distrib]
    linarith
  rw [regroup]
  calc _ ≤ ∑ place : ZMod 97 × ZMod 97, ‖first place.1 place.2‖ * ‖read place.1 place.2‖ :=
        (norm_sum_le _ _).trans_eq (sum_congr rfl fun _ _ => norm_mul _ _)
    _ ≤ √(∑ place : ZMod 97 × ZMod 97, ‖first place.1 place.2‖ ^ 2) *
        √(∑ place : ZMod 97 × ZMod 97, ‖read place.1 place.2‖ ^ 2) :=
      Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ ≤ √(∑ place : ZMod 97 × ZMod 97, ‖first place.1 place.2‖ ^ 2) *
        √(97 * ∑ denominator, ∑ summand, ‖second denominator summand‖ ^ 2) :=
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt longer) (Real.sqrt_nonneg _)
    _ = _ := by
      rw [Real.sqrt_mul (by norm_num), Fintype.sum_prod_type]
      ring

end Transformer.TwoBases.Standstill
