module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisAnswersNear

/-!
# Two layers for `a / b + c`: a decayed minimum answers every question, hidden pairs included

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the model of `TwoBasisDefs`: the first
layer writes the quotient in the basis of Dirichlet characters, the second one converts it to the
basis of additive waves and adds the summand.

The first layer is frozen within `δ` of `χ (a / b)` at every pair, and the second layer has the
least weight-decayed squared loss on the seen questions. By `norm_output_sub_answerKernel_lt` the
output is within `r` of the table `ψ (a / b + c)` at every question, for a `δ` and a bound on the
weight decay written down there. Take `r = sin (π/97)`, half a side of the 97-gon of the codewords.
Then the right candidate has the strictly largest score at every question
(`answers_of_near_first_of_second_min`).

The two bounds are written in `lower` and `‖v‖`, two numbers of the character: neither the seen
questions nor the layers enter. So the bound on the weight decay is fixed before the first layer is
trained, as `exists_tolerance_decayBound_answers` states. The second layers that answer every
question form an open set (`isOpen_setOf_answers_output`), so all layers near a minimum answer
every question too, and so does a run that converges to it, from some step on.

The hypotheses are `QuotientCovered`, that every quotient is seen with every summand by some pair,
and two facts about the powers `χ x ^ 0, …, χ x ^ 96`: `v` converts them to `ψ x`, and they bound
every vector from below. An injective `χ` has both (`exists_conversion_bounded_below`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

variable {Ω : Set Question} {χ : MulChar (ZMod 97) ℂ} {conversion : Fin 97 → ℂ} {lower : ℝ}

/-- For a frozen first layer the second layers that answer every question form an open set. -/
theorem isOpen_setOf_answers_output (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) :
    IsOpen {second | ∀ question, Answers (output first second) question} := by
  have continuous_reading (question : Question) (candidate : ZMod 97) :
      Continuous fun second => score (output first second question.1 question.2) candidate :=
    Complex.continuous_re.comp (continuous_const.mul
      ((continuous_const.matrix_mul continuous_id).matrix_elem question.1 question.2))
  simp only [Answers, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun candidate =>
    isOpen_iInter_of_finite fun _ =>
      isOpen_lt (continuous_reading question candidate) (continuous_reading question _)

example := isOpen_setOf_answers_output 0

/-- Half a side of the 97-gon is positive. -/
lemma sin_pi_div_ninetySeven_pos : 0 < Real.sin (Real.pi / 97) :=
  Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [Real.pi_pos])

/-- **Both layers answer every question, with the bounds written out**: the first layer is within
`firstTolerance` of `χ (a / b)` at every pair, the weight decay is below `secondDecayTolerance`,
both at the radius `sin (π/97)`, every quotient is seen with every summand, and the second layer has
the least weight-decayed loss on the seen questions. The pairs that were never seen are included. -/
theorem answers_of_near_first_of_second_min (covered : QuotientCovered Ω)
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient)
    (lower_pos : 0 < lower)
    (bounded_below : ∀ vector : Fin 97 → ℂ, lower * ∑ power, ‖vector power‖ ^ 2 ≤
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2)
    {first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ}
    (near : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
      ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤
        firstTolerance (Real.sin (Real.pi / 97)) (readoutGain lower) ‖conversion‖)
    {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (decay_lt : decay < secondDecayTolerance (Real.sin (Real.pi / 97)) ‖conversion‖)
    {second : Matrix (Fin 97) (ZMod 97) ℂ}
    (minimum : ∀ other, secondLoss first Ω second + decay * nuclearNorm second ≤
      secondLoss first Ω other + decay * nuclearNorm other) (question : Question) :
    Answers (output first second) question :=
  answers_of_norm_sub_lt_sin (norm_output_sub_answerKernel_lt covered converts lower_pos
    bounded_below sin_pi_div_ninetySeven_pos (Real.sin_le_one _) near decay_nonneg decay_lt
    (minimum _) question.1 question.2)

/-- Over the exact features the conversion layer has the loss `0`, so without weight decay it is a
minimum. It answers `2 / 5 + 3` although only the pairs `(x, 1)` and `(a, a)` were seen. -/
example : ∃ (χ : MulChar (ZMod 97) ℂ) (conversion : Fin 97 → ℂ), Answers
    (output (Matrix.of fun numerator denominator => χ (numerator / (denominator : ZMod 97)))
      (conversionLayer conversion)) ((2, ZMod.unitOfCoprime 5 (by decide)), 3) := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  obtain ⟨conversion, converts, lower, lower_pos, bounded_below⟩ :=
    exists_conversion_bounded_below faithful
  have size_pos : 0 < ‖conversion‖ := by linarith [one_le_mul_norm_conversion converts]
  have exact_features (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :
      ‖(Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
        χ (numerator / (denominator : ZMod 97))) numerator denominator -
          χ (numerator / (denominator : ZMod 97))‖ ≤ 0 := by
    rw [of_apply, sub_self, norm_zero]
  refine ⟨χ, conversion, answers_of_near_first_of_second_min (Ω := fewPairs) (decay := 0)
    (fun _ _ => ⟨1, Or.inl rfl⟩) converts lower_pos bounded_below
    (fun numerator denominator => (exact_features numerator denominator).trans
      (firstTolerance_pos sin_pi_div_ninetySeven_pos (Real.sqrt_pos.mpr (by positivity))
        size_pos).le)
    le_rfl (secondDecayTolerance_pos sin_pi_div_ninetySeven_pos size_pos) (fun other => ?_) _⟩
  have fits := secondLoss_le_of_norm_output_sub_le (Ω := fewPairs)
    (norm_output_conversionLayer_sub_le converts exact_features (by norm_num))
  rw [zero_mul, zero_mul, add_zero, add_zero]
  exact (by linarith : secondLoss _ fewPairs (conversionLayer conversion) ≤ 0).trans
    (fitLoss_nonneg _ _ _)

/-- **A second layer of least decayed loss answers every question, hidden pairs included, and so
does every layer near it.** Let `v` convert the powers of `χ` to the additive wave, let the powers
bound every vector from below, and let every quotient be seen with every summand. Then there are a
`tolerance > 0` and a `decayBound > 0`, chosen before the first layer, such that for every first
layer within `tolerance` of `χ (a / b)` at every pair and every weight decay below `decayBound`,
the second layers that answer every question form an open set that contains every minimum of the
weight-decayed loss on the seen questions. -/
theorem exists_tolerance_decayBound_answers (covered : QuotientCovered Ω)
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient)
    (lower_pos : 0 < lower)
    (bounded_below : ∀ vector : Fin 97 → ℂ, lower * ∑ power, ‖vector power‖ ^ 2 ≤
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2) :
    ∃ tolerance > 0, ∃ decayBound > 0, ∀ first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ,
      (∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
        ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤ tolerance) →
      ∀ decay, 0 < decay → decay < decayBound → ∀ second : Matrix (Fin 97) (ZMod 97) ℂ,
        (∀ other, secondLoss first Ω second + decay * nuclearNorm second ≤
          secondLoss first Ω other + decay * nuclearNorm other) →
        IsOpen {second | ∀ question, Answers (output first second) question} ∧
          second ∈ {second | ∀ question, Answers (output first second) question} := by
  have size_pos : 0 < ‖conversion‖ := by linarith [one_le_mul_norm_conversion converts]
  exact ⟨_, firstTolerance_pos sin_pi_div_ninetySeven_pos (Real.sqrt_pos.mpr (by positivity))
    size_pos, _, secondDecayTolerance_pos sin_pi_div_ninetySeven_pos size_pos,
    fun first near decay decay_pos decay_lt second minimum => ⟨isOpen_setOf_answers_output first,
      answers_of_near_first_of_second_min covered converts lower_pos bounded_below near
        decay_pos.le decay_lt minimum⟩⟩

/-- An injective character and the pairs `(x, 1)` and `(a, a)` satisfy every hypothesis. -/
example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  (exists_conversion_bounded_below faithful).imp fun _ ⟨converts, _, lower_pos, bounded_below⟩ =>
    exists_tolerance_decayBound_answers (Ω := fewPairs) (fun _ _ => ⟨1, Or.inl rfl⟩) converts
      lower_pos bounded_below

end Transformer.Grokking.FlatSpectrum.DivisionSum
