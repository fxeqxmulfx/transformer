module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisAnswersPowers
public import Transformer.Grokking.FlatSpectrum.WeightedPhases

/-!
# Two layers for `a / b + c`: what a decayed minimum of the second loss fits

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the model of `TwoBasisDefs`. The
output `z` of the first layer is within `δ ≤ 1/96` of `χ (a / b)` at every pair.

Suppose a vector `v` converts the powers of `χ` to the additive wave, `ψ x = ∑ₖ χ x ^ k · v k`.
Then the second layer `M* = v k · ψ c` (`conversionLayer`) answers `a / b + c` with the exact
features, since `ψ (x + c) = ψ x · ψ c`. This file compares a decayed minimum with it. With
`‖v‖` the largest modulus of an entry of `v`:

* on the near features `M*` is within `18624 δ ‖v‖` of the table at every question
  (`norm_output_conversionLayer_sub_le`), so its loss is at most
  `903264 · (18624 δ ‖v‖)² / 2`, one term for each question;
* its nuclear norm is `‖v‖₂ · √97 ≤ 97 ‖v‖` (`nuclearNorm_conversionLayer_le`);
* a second layer whose weight-decayed loss is at most that of `M*` has at every seen question a
  squared error at most `903264 · (18624 δ ‖v‖)² + 194 · decay · ‖v‖`
  (`norm_output_sub_sq_le_of_seen`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- The entry of the output: the powers of the feature of the pair against the column of the
summand. -/
lemma output_apply_eq_sum_pow (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ)
    (second : Matrix (Fin 97) (ZMod 97) ℂ) (pair : Pair) (summand : ZMod 97) :
    output first second pair summand =
      ∑ power : Fin 97, first pair.1 pair.2 ^ (power : ℕ) * second power summand := by
  simp only [output, powerFeatures, Matrix.mul_apply, of_apply]

/-- The second layer `v k · ψ c` made of a conversion `v` of the two bases. -/
noncomputable def conversionLayer (conversion : Fin 97 → ℂ) : Matrix (Fin 97) (ZMod 97) ℂ :=
  vecMulVec conversion fun summand => ZMod.stdAddChar summand

/-- The nuclear norm of `v k · ψ c` is `‖v‖₂ · √97`, at most `97` times the largest modulus of an
entry of `v`. -/
lemma nuclearNorm_conversionLayer_le (conversion : Fin 97 → ℂ) :
    nuclearNorm (conversionLayer conversion) ≤ 97 * ‖conversion‖ := by
  have waves : ∑ summand : ZMod 97, ‖(ZMod.stdAddChar summand : ℂ)‖ ^ 2 = 97 := by
    simp [AddChar.norm_apply, ZMod.card]
  have entries : ∑ power, ‖conversion power‖ ^ 2 ≤ 97 * ‖conversion‖ ^ 2 := by
    refine (Finset.sum_le_card_nsmul _ _ (‖conversion‖ ^ 2) fun power _ =>
      pow_le_pow_left₀ (norm_nonneg _) (norm_le_pi_norm conversion power) 2).trans_eq ?_
    rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  rw [conversionLayer, nuclearNorm_vecMulVec, waves, ← Real.sqrt_mul' _ (by norm_num)]
  refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  nlinarith

variable {Ω : Set Question} {χ : MulChar (ZMod 97) ℂ} {conversion : Fin 97 → ℂ}
  {first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ} {tolerance decay : ℝ}

/-- A conversion has an entry of modulus at least `1 / 97`: its reading at the quotient `0` is
`ψ 0 = 1`, a sum of `97` terms of modulus at most `‖v‖`. -/
lemma one_le_mul_norm_conversion
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient) : 1 ≤ 97 * ‖conversion‖ := by
  have unit : ‖∑ power : Fin 97, χ 0 ^ (power : ℕ) * conversion power‖ = 1 := by
    rw [converts, AddChar.norm_apply]
  rw [← unit]
  refine (norm_sum_le_of_le (n := fun _ => ‖conversion‖) _ fun power _ => ?_).trans
    (le_of_eq (by rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]; norm_num))
  rw [norm_mul, norm_pow, ← one_mul ‖conversion‖]
  exact mul_le_mul (pow_le_one₀ (norm_nonneg _) (DirichletCharacter.norm_le_one χ 0))
    (norm_le_pi_norm conversion power) (norm_nonneg _) zero_le_one

example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  (exists_conversion_bounded_below faithful).imp fun _ properties =>
    one_le_mul_norm_conversion properties.1

/-- **On near features the conversion layer is near the table at every question**, hidden pairs
included: within `18624 δ ‖v‖`. -/
theorem norm_output_conversionLayer_sub_le
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient)
    (near : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
      ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤ tolerance)
    (small : tolerance ≤ 1 / 96) (pair : Pair) (summand : ZMod 97) :
    ‖output first (conversionLayer conversion) pair summand - answerKernel pair summand‖ ≤
      18624 * tolerance * ‖conversion‖ := by
  have factored : output first (conversionLayer conversion) pair summand -
      answerKernel pair summand =
      (∑ power : Fin 97, first pair.1 pair.2 ^ (power : ℕ) * conversion power -
        ∑ power : Fin 97, χ (pair.1 / (pair.2 : ZMod 97)) ^ (power : ℕ) * conversion power) *
          ZMod.stdAddChar summand := by
    rw [converts, output_apply_eq_sum_pow, answerKernel_eq_vecMulVec, vecMulVec_apply, sub_mul,
      Finset.sum_mul]
    simp only [conversionLayer, vecMulVec_apply, mul_assoc]
  rw [factored, norm_mul, AddChar.norm_apply, mul_one]
  exact norm_sum_pow_sub_pow_mul_le (near pair.1 pair.2) (DirichletCharacter.norm_le_one χ _)
    small conversion

/-- With the exact features the conversion layer is the table. -/
example : ∃ (χ : MulChar (ZMod 97) ℂ) (conversion : Fin 97 → ℂ), ∀ pair summand,
    ‖output (Matrix.of fun numerator denominator => χ (numerator / (denominator : ZMod 97)))
      (conversionLayer conversion) pair summand - answerKernel pair summand‖ ≤
        18624 * 0 * ‖conversion‖ := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  obtain ⟨conversion, converts, -⟩ := exists_conversion_bounded_below faithful
  exact ⟨χ, conversion, norm_output_conversionLayer_sub_le converts
    (fun _ _ => by rw [of_apply, sub_self, norm_zero]) (by norm_num)⟩

/-- The squared error of a seen question is at most twice the loss. -/
lemma norm_output_sub_sq_le_secondLoss (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ)
    (second : Matrix (Fin 97) (ZMod 97) ℂ) {question : Question} (seen : question ∈ Ω) :
    ‖output first second question.1 question.2 - answerKernel question.1 question.2‖ ^ 2 ≤
      2 * secondLoss first Ω second := by
  have entry : output first second question.1 question.2 - answerKernel question.1 question.2 =
      mask Ω (output first second - answerKernel) question.1 question.2 := by
    rw [mask, of_apply, ite_eq_left seen, Matrix.sub_apply]
  rw [entry, secondLoss, fitLoss, mul_div_cancel₀ _ two_ne_zero]
  exact (Real.le_sqrt (norm_nonneg _) (frobeniusSq_nonneg _)).mp
    (norm_apply_le_sqrt_frobeniusSq _ question.1 question.2)

example := norm_output_sub_sq_le_secondLoss 0 0 (Set.mem_univ (((0, 1), 0) : Question))

/-- An error at most `error` at each of the `903264` questions keeps the loss at most
`903264 · error² / 2`, whichever questions are seen. -/
lemma secondLoss_le_of_norm_output_sub_le {second : Matrix (Fin 97) (ZMod 97) ℂ} {error : ℝ}
    (bound : ∀ pair summand,
      ‖output first second pair summand - answerKernel pair summand‖ ≤ error) :
    2 * secondLoss first Ω second ≤ 903264 * error ^ 2 := by
  rw [secondLoss, fitLoss, mul_div_cancel₀ _ two_ne_zero]
  refine (frobeniusSq_mask_le Ω _).trans ?_
  rw [frobeniusSq, ← Fintype.sum_prod_type']
  refine (Finset.sum_le_card_nsmul _ _ (error ^ 2) fun question _ =>
    pow_le_pow_left₀ (norm_nonneg _) (bound question.1 question.2) 2).trans_eq ?_
  rw [Finset.card_univ, card_question, nsmul_eq_mul]
  norm_num

/-- The zero second layer has the error `1` at every question. -/
example := secondLoss_le_of_norm_output_sub_le (Ω := fewPairs) (first := 0) (second := 0)
  (error := 1) fun pair summand => by
    rw [output, Matrix.mul_zero, Matrix.zero_apply, zero_sub, norm_neg, answerKernel, of_apply,
      AddChar.norm_apply]

/-- **What a decayed minimum fits**: a second layer whose weight-decayed loss is at most that of
the conversion layer has at every seen question a squared error at most
`903264 · (18624 δ ‖v‖)² + 194 · decay · ‖v‖`. -/
theorem norm_output_sub_sq_le_of_seen
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient)
    (near : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
      ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤ tolerance)
    (small : tolerance ≤ 1 / 96) (decay_nonneg : 0 ≤ decay)
    {second : Matrix (Fin 97) (ZMod 97) ℂ}
    (compared : secondLoss first Ω second + decay * nuclearNorm second ≤
      secondLoss first Ω (conversionLayer conversion) +
        decay * nuclearNorm (conversionLayer conversion))
    {question : Question} (seen : question ∈ Ω) :
    ‖output first second question.1 question.2 - answerKernel question.1 question.2‖ ^ 2 ≤
      903264 * (18624 * tolerance * ‖conversion‖) ^ 2 + 194 * decay * ‖conversion‖ := by
  have fitted := norm_output_sub_sq_le_secondLoss first second seen
  have competitor := secondLoss_le_of_norm_output_sub_le (Ω := Ω)
    (norm_output_conversionLayer_sub_le converts near small)
  have weights := mul_le_mul_of_nonneg_left (nuclearNorm_conversionLayer_le conversion)
    decay_nonneg
  linarith [mul_nonneg decay_nonneg (nuclearNorm_nonneg second)]

/-- The conversion layer over the exact features, against itself. -/
example := (exists_injective_mulChar (p := 97)).imp fun χ faithful =>
  (exists_conversion_bounded_below faithful).imp fun conversion properties =>
    norm_output_sub_sq_le_of_seen (Ω := fewPairs) (tolerance := 0) (decay := 1)
      (first := Matrix.of fun numerator denominator => χ (numerator / (denominator : ZMod 97)))
      properties.1 (fun _ _ => by rw [of_apply, sub_self, norm_zero]) (by norm_num) zero_le_one
      (second := conversionLayer conversion) le_rfl (question := ((0, 1), 0)) (Or.inl rfl)

end Transformer.Grokking.FlatSpectrum.DivisionSum
