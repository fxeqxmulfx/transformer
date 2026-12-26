module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Orientation
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Quotients

/-!
# To turn a summand over, two real units have to pass a high loss

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`. The model is that of
`Wave` at the width `2`. The statements are not there.

Where the determinant `turnOf` of a summand is `0`, all outputs of this summand are on one real line
through `0` (`exists_normal_of_turn`). Two waves that are a quarter of a turn apart cannot both be near
one line (`one_sub_le_of_unit`). `24` of the `97` steps of the wave are nearly a quarter turn, and every
quotient has `96` denominators. So if the summand is seen with some quotient `x` and with `x + 24`, the
summed loss is at least `47` there (`loss_ge_of_turn_eq_zero`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- The direction across a complex number that is not `0`. -/
lemma exists_unit_across {base : ℂ} (base_ne : base ≠ 0) : ∃ normal : ℂ, ‖normal‖ = 1 ∧
    ∀ value : ℂ, base.re * value.im - base.im * value.re = 0 → (star normal * value).re = 0 := by
  have length : ‖base‖ ≠ 0 := norm_ne_zero_iff.2 base_ne
  refine ⟨Complex.I * base / ‖base‖, by simp [length], fun value flat => ?_⟩
  have form : (star (Complex.I * base / ‖base‖) * value).re =
      (base.re * value.im - base.im * value.re) / ‖base‖ := by
    simp only [star_div₀, star_mul', div_mul_eq_mul_div, Complex.star_def, Complex.conj_ofReal,
      Complex.div_ofReal_re]
    simp [Complex.mul_re, Complex.mul_im]
  rw [form, flat, zero_div]

/-- **Where the determinant of a summand is `0`, its outputs are on one real line.** -/
lemma exists_normal_of_turn {weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ} {summand : ZMod 97}
    (flat : turnOf weights summand = 0) : ∃ normal : ℂ, ‖normal‖ = 1 ∧
      ∀ pair, (star normal * realOutput weights pair summand).re = 0 := by
  obtain ⟨first, first_eq⟩ : ∃ first : ℂ, first =
      ⟨weights (.inl ((summand, 0), false)), weights (.inl ((summand, 0), true))⟩ := ⟨_, rfl⟩
  obtain ⟨second, second_eq⟩ : ∃ second : ℂ, second =
      ⟨weights (.inl ((summand, 1), false)), weights (.inl ((summand, 1), true))⟩ := ⟨_, rfl⟩
  have output (pair : Pair) : realOutput weights pair summand =
      weights (.inr (pair, 0)) * first + weights (.inr (pair, 1)) * second := by
    apply Complex.ext <;> simp [realOutput, Fin.sum_univ_two, first_eq, second_eq] <;> ring
  have area : first.re * second.im - first.im * second.re = 0 := by
    rw [turnOf] at flat
    rw [first_eq, second_eq]
    linarith
  by_cases first_ne : first = 0
  · by_cases second_ne : second = 0
    · exact ⟨1, norm_one, fun pair => by simp [output, first_ne, second_ne]⟩
    · obtain ⟨normal, unit, across⟩ := exists_unit_across second_ne
      refine ⟨normal, unit, fun pair => across _ ?_⟩
      rw [output, first_ne]
      simp
      ring
  · obtain ⟨normal, unit, across⟩ := exists_unit_across first_ne
    refine ⟨normal, unit, fun pair => across _ ?_⟩
    rw [output]
    simp only [Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
      Complex.ofReal_im]
    linear_combination weights (.inr (pair, 1)) * area

/-- Two unit numbers together have at least `1 - |cos|` of their squares across a line, with the cosine
of the angle between them. -/
lemma one_sub_le_of_unit {normal first second : ℂ} (normal_unit : ‖normal‖ = 1)
    (first_unit : ‖first‖ = 1) (second_unit : ‖second‖ = 1) :
    1 - |(star first * second).re| ≤
      (star normal * first).re ^ 2 + (star normal * second).re ^ 2 := by
  have squares (value : ℂ) (unit : ‖value‖ = 1) : value.re ^ 2 + value.im ^ 2 = 1 := by
    have := Complex.sq_norm value
    rw [unit, Complex.normSq_apply] at this
    linarith
  have base := squares normal normal_unit
  have one := squares first first_unit
  have two := squares second second_unit
  simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im] at *
  obtain ⟨along, along_eq⟩ : ∃ along, along = (normal.re * first.im - normal.im * first.re) *
      (normal.re * second.im - normal.im * second.re) := ⟨_, rfl⟩
  obtain ⟨across, across_eq⟩ : ∃ across, across = (normal.re * first.re + normal.im * first.im) *
      (normal.re * second.re + normal.im * second.im) := ⟨_, rfl⟩
  obtain ⟨cosine, cosine_eq⟩ : ∃ cosine, cosine = first.re * second.re + first.im * second.im :=
    ⟨_, rfl⟩
  have split : along + across = cosine := by
    rw [along_eq, across_eq, cosine_eq]
    linear_combination (first.re * second.re + first.im * second.im) * base
  have small : |along - across| ≤ 1 := by
    have length : (along - across) ^ 2 ≤ 1 := by
      have cauchy : (along - across) ^ 2 + ((normal.re * first.im - normal.im * first.re) *
          (normal.re * second.re + normal.im * second.im) + (normal.re * first.re +
            normal.im * first.im) * (normal.re * second.im - normal.im * second.re)) ^ 2 = 1 := by
        have expand : (along - across) ^ 2 + ((normal.re * first.im - normal.im * first.re) *
            (normal.re * second.re + normal.im * second.im) + (normal.re * first.re +
              normal.im * first.im) * (normal.re * second.im - normal.im * second.re)) ^ 2 =
            (normal.re ^ 2 + normal.im ^ 2) ^ 2 * (first.re ^ 2 + first.im ^ 2) *
              (second.re ^ 2 + second.im ^ 2) := by
          rw [along_eq, across_eq]
          ring
        rw [expand, base, one, two]
        norm_num
      nlinarith [sq_nonneg ((normal.re * first.im - normal.im * first.re) *
          (normal.re * second.re + normal.im * second.im) + (normal.re * first.re +
            normal.im * first.im) * (normal.re * second.im - normal.im * second.re))]
    exact abs_le_one_iff_mul_self_le_one.2 (by nlinarith)
  have total : (normal.re * first.re - -normal.im * first.im) ^ 2 +
      (normal.re * second.re - -normal.im * second.im) ^ 2 = 1 - cosine * (along - across) := by
    have firstWhole : (normal.re * first.re + normal.im * first.im) ^ 2 +
        (normal.re * first.im - normal.im * first.re) ^ 2 = 1 := by
      linear_combination (first.re ^ 2 + first.im ^ 2) * base + one
    have secondWhole : (normal.re * second.re + normal.im * second.im) ^ 2 +
        (normal.re * second.im - normal.im * second.re) ^ 2 = 1 := by
      linear_combination (second.re ^ 2 + second.im ^ 2) * base + two
    rw [← split, along_eq, across_eq]
    linear_combination (normal.re * second.im - normal.im * second.re) ^ 2 * firstWhole +
      (1 - (normal.re * first.re + normal.im * first.im) ^ 2) * secondWhole
  rw [total, show first.re * second.re - -first.im * second.im = cosine by rw [cosine_eq]; ring]
  have product := abs_mul cosine (along - across)
  have := mul_le_mul_of_nonneg_left small (abs_nonneg cosine)
  linarith [le_abs_self (cosine * (along - across))]

/-- `24` steps of the wave are nearly a quarter turn. -/
lemma abs_re_quarter_le : |(ZMod.stdAddChar (24 : ZMod 97) : ℂ).re| ≤ 1 / 50 := by
  have small := Real.pi_lt_d2
  have positive := Real.pi_pos
  have angle : (2 * Real.pi * ((24 : ZMod 97).val : ℝ) / (97 : ℕ) : ℝ) =
      Real.pi / 2 - Real.pi / 194 := by
    rw [show (24 : ZMod 97).val = 24 by rfl]
    push_cast
    ring
  rw [stdAddChar_eq_exp, Complex.exp_ofReal_mul_I_re, angle, Real.cos_pi_div_two_sub,
    abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi (by positivity) (by linarith))]
  exact (Real.sin_le (by positivity)).trans (by linarith)

/-- **Where the determinant of a summand is `0`, the summed loss is at least `47`**, if the summand is
seen with two quotients that are `24` apart. -/
theorem loss_ge_of_turn_eq_zero {asked : Set (ZMod 97 × ZMod 97)}
    {weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ} {quotient summand : ZMod 97}
    (flat : turnOf weights summand = 0) (first : (quotient, summand) ∈ asked)
    (second : (quotient + 24, summand) ∈ asked) :
    47 ≤ fitLoss (askedQuestions asked) answerKernel (realOutput weights) := by
  classical
  obtain ⟨normal, unit, across⟩ := exists_normal_of_turn flat
  set errors := mask (askedQuestions asked) (realOutput weights - answerKernel) with errors_def
  have single (chosen : ZMod 97) (member : (chosen, summand) ∈ asked) (denominator : (ZMod 97)ˣ) :
      (star normal * ZMod.stdAddChar (chosen + summand)).re ^ 2 ≤
        ∑ column, ‖errors (chosen * denominator, denominator) column‖ ^ 2 := by
    have seen : ((chosen * (denominator : ZMod 97), denominator), summand) ∈ askedQuestions asked := by
      simpa [askedQuestions] using member
    have entry : errors (chosen * denominator, denominator) summand =
        realOutput weights (chosen * denominator, denominator) summand -
          ZMod.stdAddChar (chosen + summand) := by
      rw [errors_def, mask, of_apply, ite_eq_left seen, Matrix.sub_apply]
      simp [answerKernel, answer]
    refine le_trans ?_ (Finset.single_le_sum (f := fun column =>
      ‖errors (chosen * denominator, denominator) column‖ ^ 2) (fun _ _ => sq_nonneg _)
        (Finset.mem_univ summand))
    have part : (star normal * errors (chosen * denominator, denominator) summand).re =
        -(star normal * ZMod.stdAddChar (chosen + summand)).re := by
      rw [entry, mul_sub, Complex.sub_re, across, zero_sub]
    have bound := Complex.abs_re_le_norm (star normal * errors (chosen * denominator, denominator)
      summand)
    rw [part, abs_neg, norm_mul, norm_star, unit, one_mul] at bound
    exact sq_le_sq' (abs_le.1 bound).1 (abs_le.1 bound).2
  have couple (denominator : (ZMod 97)ˣ) : 49 / 50 ≤
      ∑ numerator, ∑ column, ‖errors (numerator, denominator) column‖ ^ 2 := by
    have apart : quotient * (denominator : ZMod 97) ≠ (quotient + 24) * denominator := by
      rw [Ne, mul_left_inj' denominator.ne_zero, left_eq_add]
      decide
    refine le_trans ?_ (Finset.sum_le_univ_sum_of_nonneg (s := {quotient * denominator,
      (quotient + 24) * (denominator : ZMod 97)}) fun _ => by positivity)
    rw [Finset.sum_pair apart]
    refine le_trans ?_ (add_le_add (single quotient first denominator)
      (single (quotient + 24) second denominator))
    refine le_trans ?_ (one_sub_le_of_unit unit (AddChar.norm_apply _ _) (AddChar.norm_apply _ _))
    have turn : star (ZMod.stdAddChar (quotient + summand) : ℂ) *
        ZMod.stdAddChar (quotient + 24 + summand) = ZMod.stdAddChar (24 : ZMod 97) := by
      rw [show quotient + 24 + summand = (quotient + summand) + 24 by ring, AddChar.map_add_eq_mul _
        (quotient + summand), ← mul_assoc, Complex.star_def, Complex.conj_mul', AddChar.norm_apply]
      simp
    rw [turn]
    linarith [abs_re_quarter_le]
  rw [fitLoss, frobeniusSq, ← errors_def, Fintype.sum_prod_type_right]
  have total := Finset.sum_le_sum fun denominator (_ : denominator ∈ Finset.univ) => couple denominator
  rw [Finset.sum_const, Finset.card_univ, ZMod.card_units_eq_totient,
    Nat.totient_prime (by decide), nsmul_eq_mul] at total
  norm_num at total
  linarith

/-- The empty network has the determinant `0` at every summand. -/
example := loss_ge_of_turn_eq_zero (asked := Set.univ) (weights := 0) (quotient := 0) (summand := 0)
  (by simp [turnOf]) (Set.mem_univ _) (Set.mem_univ _)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
