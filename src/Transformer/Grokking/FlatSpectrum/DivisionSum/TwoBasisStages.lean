module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisAnswers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisConversion
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisFewPairs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisSecondLayer

/-!
# Two layers for `a / b + c`: the two stages of training

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), for the model of `TwoBasisDefs`, and
`review/flat_spectrum.md`, items WD7 and WD10, for the training of one matrix. The model is trained
in two stages, and this file proves what each stage gives.

* **Stage one learns the division** (`exists_decayBound_ae_first_near`). On pair-learnable
  questions the table `χ (a / b)` is the only matrix of least nuclear norm that fits the seen
  pairs. So for every `tolerance > 0` there is a bound on the weight decay below which almost every
  run of small rate converges, and from some step on the first layer is within `tolerance` of
  `χ (a / b)` at every pair, seen or hidden.
* **Stage two learns the conversion and the sum** (`exists_rateBound_ae_second_answers`). Over any
  first layer that is near enough, and for any small enough weight decay, almost every run of small
  rate converges, and from some step on both layers answer every question.

"Near enough" and "small enough" are numbers. The conversion of the powers of an injective `χ` to
the additive wave has the largest coefficient `97 / 96` (`norm_conversion`), and the powers bound a
vector from below with the constant `96 / 193` (`le_sum_norm_sq_sum_pow`). Put into the bounds of
`TwoBasisAnswers` at the radius `s = sin (π/97)`, half a side of the 97-gon of the codewords, they
give

* the error `s / 50601602` for the first layer (`firstTolerance_conversion`). The smaller of the two
  numbers in `firstTolerance` is `s / (2689 · 97/96)`, and `2689 · 97/96 · 18624 = 50601602`;
* the weight decay `6 s² / 97²` for the second one (`secondDecayTolerance_conversion`), as
  `1552 · 97/96 = 97² / 6`.

Neither number depends on the questions, on `χ` or on the first run, so both are known before the
training starts.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

variable {Ω : Set Question} {χ : MulChar (ZMod 97) ℂ}

/-- The largest coefficient of the conversion is that of the power `96`, of modulus `97 / 96`. -/
theorem norm_conversion (faithful : Function.Injective χ) : ‖conversion χ‖ = 97 / 96 := by
  refine le_antisymm ((pi_norm_le_iff_of_nonneg (by norm_num)).mpr (norm_conversion_le faithful))
    (le_of_eq_of_le ?_ (norm_le_pi_norm (conversion χ) (Fin.last 96)))
  rw [conversion_last]
  norm_num

example := (exists_injective_mulChar (p := 97)).imp fun _ => norm_conversion

/-- **The error allowed to the first layer is `sin (π/97) / 50601602`**, for every injective
character. -/
theorem firstTolerance_conversion (faithful : Function.Injective χ) :
    firstTolerance (Real.sin (Real.pi / 97)) (readoutGain (96 / 193)) ‖conversion χ‖ =
      Real.sin (Real.pi / 97) / 50601602 := by
  have gain : 768 / 260833 ≤ readoutGain (96 / 193) :=
    Real.le_sqrt_of_sq_le (by norm_num)
  rw [firstTolerance, norm_conversion faithful, min_eq_right]
  · ring
  · calc Real.sin (Real.pi / 97) / (2689 * (97 / 96))
        = 768 / 260833 * Real.sin (Real.pi / 97) / 8 := by ring
      _ ≤ _ := by have := sin_pi_div_ninetySeven_pos; gcongr

example := (exists_injective_mulChar (p := 97)).imp fun _ => firstTolerance_conversion

/-- **The weight decay allowed to the second layer is `6 sin² (π/97) / 97²`**, for every injective
character. -/
theorem secondDecayTolerance_conversion (faithful : Function.Injective χ) :
    secondDecayTolerance (Real.sin (Real.pi / 97)) ‖conversion χ‖ =
      6 * Real.sin (Real.pi / 97) ^ 2 / 97 ^ 2 := by
  rw [secondDecayTolerance, norm_conversion faithful]
  ring

example := (exists_injective_mulChar (p := 97)).imp fun _ => secondDecayTolerance_conversion

/-- **Stage one: the first layer comes as near to `χ (a / b)` as wanted, on hidden pairs too.** Let
the seen questions be pair-learnable and `χ` injective. For every `tolerance > 0` there is a bound
on the weight decay such that for every weight decay below it and every level there is a bound on
the rate such that for every rate below that and almost every start of weight-decayed loss at most
the level, gradient descent with weight decay on the factors of the first layer converges, and from
some step on its product is within `tolerance` of `χ (a / b)` at every pair. -/
theorem exists_decayBound_ae_first_near (seen : PairLearnable Ω) (faithful : Function.Injective χ)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) {k : Type} [Fintype k]
    (width : 96 ≤ Fintype.card k) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((ZMod 97 ⊕ (ZMod 97)ˣ) × k),
          flatLoss (questionLoss χ Ω) decay start ≤ level →
            let run := decayRun (questionGradient χ Ω) rate decay (factors start).1
              (factors start).2
            (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
            ∀ᶠ stop in atTop, ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
              ‖product run stop numerator denominator -
                χ (numerator / (denominator : ZMod 97))‖ ≤ tolerance := by
  have recovery := (forall_isMinOn_quotientKernel_iff χ Ω).mpr seen
  let target : Set (Matrix (ZMod 97) (ZMod 97)ˣ ℂ) := {X | ∀ numerator denominator,
    ‖X numerator denominator - quotientKernel χ numerator denominator‖ < tolerance}
  have target_open : IsOpen target := by
    simp only [target, Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun numerator => isOpen_iInter_of_finite fun denominator =>
      isOpen_lt ((continuous_id.matrix_elem numerator denominator).sub continuous_const).norm
        continuous_const
  have nonneg (X) : 0 ≤ questionLoss χ Ω X := by
    rw [questionLoss_eq_weightedLoss]
    exact weightedLoss_nonneg (seenCount_nonneg Ω) _ X
  obtain ⟨nearBound, nearBound_pos, near⟩ := exists_decayBound_mul_conjTranspose_mem
    (by rw [questionLoss_eq_weightedLoss]; exact continuous_weightedLoss _ _) nonneg
    questionLoss_eq_zero_iff recovery target_open
    (fun numerator denominator => by simpa using tolerance_pos)
  obtain ⟨runBound, runBound_pos, runs⟩ := hiddenPairs_of_recovery recovery faithful width
  refine ⟨min nearBound runBound, lt_min nearBound_pos runBound_pos,
    fun decay decay_pos decay_lt level => ?_⟩
  obtain ⟨rateBound, rateBound_pos, converges⟩ :=
    runs decay decay_pos (decay_lt.trans_le (min_le_right _ _)) level
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start reaches below
  obtain ⟨U, V, limit, minimum, -⟩ := reaches below
  refine ⟨⟨(U, V), limit⟩, ?_⟩
  filter_upwards [((continuous_mul_conjTranspose.tendsto (U, V)).comp limit).eventually
    (target_open.mem_nhds (near decay decay_pos (decay_lt.trans_le (min_le_left _ _)) U V
      minimum))] with stop close numerator denominator
  exact (close numerator denominator).le

/-- Width `96` and the pairs `(x, 1)` and `(a, a)`: every pair is learned within `1 / 1000`. -/
example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  exists_decayBound_ae_first_near (k := Fin 96) (tolerance := 1 / 1000) pairLearnable_fewPairs
    faithful (by norm_num) (Fintype.card_fin 96).ge

/-- **Stage two: over a near first layer the second run converges and both layers answer every
question, hidden pairs included.** Let every quotient be seen with every summand, let `χ` be
injective, let the frozen first layer be within `sin (π/97) / 50601602` of `χ (a / b)` at every
pair, and let the weight decay be below `6 sin² (π/97) / 97²`. Then for every level and every width
at least `97` there is a bound on the rate such that for every rate below it and almost every start
of weight-decayed loss at most the level, gradient descent with weight decay on the factors of the
second layer converges, and from some step on the right answer has the strictly largest score at
every question. -/
theorem exists_rateBound_ae_second_answers (covered : QuotientCovered Ω)
    (faithful : Function.Injective χ) {first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ}
    (near : ∀ (numerator : ZMod 97) (denominator : (ZMod 97)ˣ),
      ‖first numerator denominator - χ (numerator / (denominator : ZMod 97))‖ ≤
        Real.sin (Real.pi / 97) / 50601602)
    {l : Type*} [Fintype l] (width : 97 ≤ Fintype.card l) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : decay < 6 * Real.sin (Real.pi / 97) ^ 2 / 97 ^ 2) (level : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : EuclideanSpace ℂ ((Fin 97 ⊕ ZMod 97) × l),
        flatLoss (secondLoss first Ω) decay start ≤ level →
          let run := decayRun (secondGradient first Ω) rate decay (factors start).1
            (factors start).2
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
          ∀ᶠ step in atTop, ∀ question, Answers (output first (product run step)) question := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ :=
    exists_rateBound_secondRun first Ω width decay_pos level
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start reaches below
  obtain ⟨U, V, limit, minimum⟩ := reaches below
  refine ⟨⟨(U, V), limit⟩, ((continuous_mul_conjTranspose.tendsto (U, V)).comp limit).eventually
    ((isOpen_setOf_answers_output first).mem_nhds ?_)⟩
  exact answers_of_near_first_of_second_min covered (sum_pow_mul_conversion faithful)
    (by norm_num) (le_sum_norm_sq_sum_pow faithful)
    (by rwa [firstTolerance_conversion faithful]) decay_pos.le
    (by rwa [secondDecayTolerance_conversion faithful])
    (secondLoss_add_nuclearNorm_le decay_pos.le minimum)

/-- The exact table `χ (a / b)` as the first layer, the pairs `(x, 1)` and `(a, a)`, width `97` and
half of the allowed weight decay. -/
example := (exists_injective_mulChar (p := 97)).imp fun χ faithful =>
  exists_rateBound_ae_second_answers (l := Fin 97) (first := quotientKernel χ)
    (decay := 6 * Real.sin (Real.pi / 97) ^ 2 / 97 ^ 2 / 2) quotientCovered_fewPairs faithful
    (fun numerator denominator => by
      rw [quotientKernel, of_apply, sub_self, norm_zero]
      exact div_nonneg sin_pi_div_ninetySeven_pos.le (by norm_num))
    (Fintype.card_fin 97).ge
    (by have := sin_pi_div_ninetySeven_pos; positivity)
    (half_lt_self (by have := sin_pi_div_ninetySeven_pos; positivity)) 1

end Transformer.Grokking.FlatSpectrum.DivisionSum
