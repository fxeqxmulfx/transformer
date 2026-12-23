module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisAnswersFit

/-!
# Two layers for `a / b + c`: a decayed minimum is near the table, on hidden pairs too

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the model of `TwoBasisDefs`. The first
layer is within `δ` of `χ (a / b)` at every pair, and the second layer `M` has the least
weight-decayed squared loss on the seen questions. Two facts about `χ` are hypotheses: a vector `v`
converts its powers to the additive wave, `ψ x = ∑ₖ χ x ^ k · v k`, and the powers bound a vector
from below, `lower · ∑ₖ |u k|² ≤ ∑ₓ |∑ₖ χ x ^ k · u k|²` with `lower > 0`. Every quotient is seen
with every summand (`QuotientCovered`).

Write `γ = √(lower / 97)` (`readoutGain`), `η = 18624 δ`, `‖·‖` for the largest modulus of an
entry, and let `0 < r ≤ 1`. The second layer comes within `r` of the table at every question once
`η ≤ min (γ r / 8) (r / (2689 ‖v‖))` and the weight decay is below `r² / (1552 ‖v‖)`:

* on the seen questions the squared error is at most
  `903264 (η ‖v‖)² + 194 · decay · ‖v‖ < r² / 8 + r² / 8`, so the error is below `r / 2`. Here
  `2689² ≥ 8 · 903264` and `1552 = 8 · 194`;
* each quotient `x` is seen with each summand `c`, at some pair. Exact features in place of near
  ones move the output there by at most `η ‖M c‖`, with `M c` the column of the summand. So
  `|∑ₖ χ x ^ k · M k c - ψ (x + c)| < r / 2 + η ‖M c‖` for every `x`, without the pair;
* the powers bound the column: `γ ‖M c‖ ≤ 1 + r / 2 + η ‖M c‖`, so `γ ‖M c‖ ≤ 12 / 7` and
  `η ‖M c‖ ≤ r / 4`;
* back at the near features of any pair, seen or hidden, the error is below
  `r / 2 + r / 4 + r / 4 = r` (`norm_output_sub_answerKernel_lt`).

So the error of both layers is as small as wanted, once the first layer is near enough and the
weight decay small enough. `TwoBasisAnswers` takes `r = sin (π/97)` and reads off the answers.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- The factor `√(lower / 97)` by which `97` readings of a vector bound its largest entry. -/
noncomputable def readoutGain (lower : ℝ) : ℝ := √(lower / 97)

/-- The error allowed to the first layer for the final error `radius`: `18624` times it is at most
`gain · radius / 8` and `radius / (2689 · size)`. -/
noncomputable def firstTolerance (radius gain size : ℝ) : ℝ :=
  min (gain * radius / 8) (radius / (2689 * size)) / 18624

/-- The weight decay allowed to the second layer for the final error `radius`. -/
noncomputable def secondDecayTolerance (radius size : ℝ) : ℝ := radius ^ 2 / (1552 * size)

lemma firstTolerance_pos {radius gain size : ℝ} (radius_pos : 0 < radius) (gain_pos : 0 < gain)
    (size_pos : 0 < size) : 0 < firstTolerance radius gain size :=
  div_pos (lt_min (by positivity) (by positivity)) (by norm_num)

example := firstTolerance_pos one_pos one_pos one_pos

lemma secondDecayTolerance_pos {radius size : ℝ} (radius_pos : 0 < radius) (size_pos : 0 < size) :
    0 < secondDecayTolerance radius size := by
  unfold secondDecayTolerance
  positivity

example := secondDecayTolerance_pos one_pos one_pos

variable {Ω : Set Question} {χ : MulChar (ZMod 97) ℂ} {conversion : Fin 97 → ℂ} {lower : ℝ}

/-- **`97` readings bounded by `bound` bound the largest entry of the vector**:
`√(lower / 97) ‖u‖ ≤ bound`, as `lower ‖u‖² ≤ lower ∑ₖ |u k|² ≤ 97 bound²`. -/
lemma readoutGain_mul_norm_le (lower_pos : 0 < lower)
    (bounded_below : ∀ vector : Fin 97 → ℂ, lower * ∑ power, ‖vector power‖ ^ 2 ≤
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2)
    {vector : Fin 97 → ℂ} {bound : ℝ}
    (readings : ∀ quotient, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ≤ bound) :
    readoutGain lower * ‖vector‖ ≤ bound := by
  have bound_nonneg : 0 ≤ bound := (norm_nonneg _).trans (readings 0)
  have entries : ‖vector‖ ≤ √(∑ power, ‖vector power‖ ^ 2) :=
    (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr fun power =>
      Real.le_sqrt_of_sq_le (Finset.single_le_sum (f := fun power => ‖vector power‖ ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ power))
  have squares : ‖vector‖ ^ 2 ≤ ∑ power, ‖vector power‖ ^ 2 :=
    (Real.le_sqrt (norm_nonneg _) (by positivity)).mp entries
  have total : ∑ quotient : ZMod 97,
      ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2 ≤ 97 * bound ^ 2 := by
    refine (Finset.sum_le_card_nsmul _ _ (bound ^ 2) fun quotient _ =>
      pow_le_pow_left₀ (norm_nonneg _) (readings quotient) 2).trans_eq ?_
    rw [Finset.card_univ, ZMod.card, nsmul_eq_mul]
    norm_num
  refine le_of_sq_le_sq ?_ bound_nonneg
  rw [mul_pow, readoutGain, Real.sq_sqrt (by positivity)]
  linarith [bounded_below vector, mul_le_mul_of_nonneg_left squares lower_pos.le]

/-- The readings `χ x ^ 0` of the vector `(1, 0, …, 0)` have the modulus `1`. -/
example : ∃ lower > 0, readoutGain lower * ‖(Pi.single 0 1 : Fin 97 → ℂ)‖ ≤ 1 := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  obtain ⟨_, _, lower, lower_pos, bounded_below⟩ := exists_conversion_bounded_below faithful
  exact ⟨lower, lower_pos, readoutGain_mul_norm_le lower_pos bounded_below fun _ => by
    simp [Pi.single_apply]⟩

/-- **The two layers come within `radius` of the table at every question, hidden pairs included.**
The first layer is within `firstTolerance` of `χ (a / b)`, the weight decay is below
`secondDecayTolerance`, every quotient is seen with every summand, and the weight-decayed loss of
the second layer is at most that of the conversion layer. -/
theorem norm_output_sub_answerKernel_lt (covered : QuotientCovered Ω)
    (converts : ∀ quotient, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion power =
      ZMod.stdAddChar quotient)
    (lower_pos : 0 < lower)
    (bounded_below : ∀ vector : Fin 97 → ℂ, lower * ∑ power, ‖vector power‖ ^ 2 ≤
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2)
    {radius : ℝ} (radius_pos : 0 < radius) (radius_le : radius ≤ 1)
    {first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ}
    (near : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
      ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤
        firstTolerance radius (readoutGain lower) ‖conversion‖)
    {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (decay_lt : decay < secondDecayTolerance radius ‖conversion‖)
    {second : Matrix (Fin 97) (ZMod 97) ℂ}
    (compared : secondLoss first Ω second + decay * nuclearNorm second ≤
      secondLoss first Ω (conversionLayer conversion) +
        decay * nuclearNorm (conversionLayer conversion))
    (pair : Pair) (summand : ZMod 97) :
    ‖output first second pair summand - answerKernel pair summand‖ < radius := by
  have size_ge := one_le_mul_norm_conversion converts
  have size_pos : 0 < ‖conversion‖ := by linarith
  have gain_pos : 0 < readoutGain lower := Real.sqrt_pos.mpr (by positivity)
  have tolerance_pos := firstTolerance_pos radius_pos gain_pos size_pos
  have scaled : 18624 * firstTolerance radius (readoutGain lower) ‖conversion‖ =
      min (readoutGain lower * radius / 8) (radius / (2689 * ‖conversion‖)) :=
    mul_div_cancel₀ _ (by norm_num)
  have gain_side := scaled.trans_le (min_le_left _ _)
  have size_side := scaled.trans_le (min_le_right _ _)
  rw [le_div_iff₀ (by positivity)] at size_side
  rw [secondDecayTolerance, lt_div_iff₀ (by positivity)] at decay_lt
  generalize firstTolerance radius (readoutGain lower) ‖conversion‖ = tolerance at *
  have small : tolerance ≤ 1 / 96 := by nlinarith
  -- the error on the seen questions
  have fitted {question : Question} (seen : question ∈ Ω) :
      ‖output first second question.1 question.2 - answerKernel question.1 question.2‖ <
        radius / 2 := by
    have fit := norm_output_sub_sq_le_of_seen converts near small decay_nonneg compared seen
    have moved : 18624 * tolerance * ‖conversion‖ ≤ radius / 2689 := by linarith
    have moved_sq := pow_le_pow_left₀ (by positivity) moved 2
    exact lt_of_pow_lt_pow_left₀ 2 (by positivity) (by nlinarith)
  -- exact features in place of near ones
  have moved (pair : Pair) := norm_sum_pow_sub_pow_mul_le (near pair.1 pair.2)
    (DirichletCharacter.norm_le_one χ _) small fun power => second power summand
  generalize column_eq : (fun power => second power summand) = column at moved
  have entry (power : Fin 97) : second power summand = column power := congrFun column_eq power
  simp only [entry] at moved
  have exact_reading (quotient : ZMod 97) :
      ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * column power -
        ZMod.stdAddChar (quotient + summand)‖ < radius / 2 + 18624 * tolerance * ‖column‖ := by
    obtain ⟨denominator, seen⟩ := covered quotient summand
    have cell := fitted seen
    have shift := moved (quotient * denominator, denominator)
    rw [output_apply_eq_sum_pow, answerKernel, of_apply, answer] at cell
    simp only [entry, mul_div_cancel_right₀ _ denominator.ne_zero] at cell shift
    rw [norm_sub_rev] at shift
    linarith [norm_sub_le_norm_sub_add_norm_sub
      (∑ power : Fin 97, χ quotient ^ (power : ℕ) * column power)
      (∑ power : Fin 97, first (quotient * denominator) denominator ^ (power : ℕ) * column power)
      (ZMod.stdAddChar (quotient + summand) : ℂ)]
  -- the powers bound the column
  have column_le := readoutGain_mul_norm_le (vector := column)
    (bound := 1 + (radius / 2 + 18624 * tolerance * ‖column‖)) lower_pos bounded_below
    fun quotient => by
      have unit : ‖(ZMod.stdAddChar (quotient + summand) : ℂ)‖ = 1 := AddChar.norm_apply _ _
      linarith [exact_reading quotient, norm_le_norm_add_norm_sub'
        (∑ power : Fin 97, χ quotient ^ (power : ℕ) * column power)
        (ZMod.stdAddChar (quotient + summand) : ℂ)]
  have weighted := mul_le_mul_of_nonneg_right gain_side (norm_nonneg column)
  have column_size : 0 ≤ readoutGain lower * ‖column‖ := by positivity
  have gained : readoutGain lower * ‖column‖ ≤ 12 / 7 := by nlinarith
  have absorbed : 18624 * tolerance * ‖column‖ ≤ radius / 4 := by nlinarith
  -- back to the near features of the pair
  have reading := exact_reading (pair.1 / (pair.2 : ZMod 97))
  rw [output_apply_eq_sum_pow, answerKernel, of_apply, answer]
  simp only [entry]
  linarith [moved pair, norm_sub_le_norm_sub_add_norm_sub
    (∑ power : Fin 97, first pair.1 pair.2 ^ (power : ℕ) * column power)
    (∑ power : Fin 97, χ (pair.1 / (pair.2 : ZMod 97)) ^ (power : ℕ) * column power)
    (ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97) + summand) : ℂ)]

/-- The conversion layer over the exact features, without weight decay, for the pairs `(x, 1)` and
`(a, a)`. -/
example := (exists_injective_mulChar (p := 97)).imp fun χ faithful =>
  (exists_conversion_bounded_below faithful).imp fun conversion
    ⟨converts, _, lower_pos, bounded_below⟩ =>
    have size_pos : 0 < ‖conversion‖ := by linarith [one_le_mul_norm_conversion converts]
    norm_output_sub_answerKernel_lt (Ω := fewPairs) (fun _ _ => ⟨1, Or.inl rfl⟩) converts lower_pos
      bounded_below one_pos le_rfl
      (first := Matrix.of fun numerator denominator => χ (numerator / (denominator : ZMod 97)))
      (fun _ _ => by
        rw [of_apply, sub_self, norm_zero]
        exact (firstTolerance_pos one_pos (Real.sqrt_pos.mpr (by positivity)) size_pos).le)
      le_rfl (secondDecayTolerance_pos one_pos size_pos)
      (second := conversionLayer conversion) le_rfl

end Transformer.Grokking.FlatSpectrum.DivisionSum
