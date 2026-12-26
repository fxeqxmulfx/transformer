module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Quotients

/-!
# Two real matrices of width 128 come to answer every seen question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
the width `128`, `ε = 10⁻⁸` and the decay `10⁻⁴` of `experiments/capri_milli_v2/capri_milli_v2.cu`;
the task `(a / b + c) mod 97` and the `8909` of the `9409` pairs `(a / b, c)` that the runs of
`experiments/capri_milli_convergence/task.md` see. The statements are not there.

These constants come from different runs. The recorded runs that hide `500` pairs whole
(`experiments/capri_milli_mixed`, `hidden-pairs`) have the decays `0`, `0.01`, `0.1` and `1`; the decay
`10⁻⁴` is that of `capri_milli_v2.cu`, whose runs see a random half of the triples.

`AdamRecorded` has the width `128` in complex numbers, where the `97` summands leave `31` dimensions
of the width free. In real numbers a summand has two rows, `194` in all, and they leave none. The
dimensions come from the other side here. If the seen questions are given by the quotient `a / b` and
the summand `c`, then at a limit all pairs with one quotient have one code (`Rank`), the codes span
at most `97` dimensions, and `97 + 31 = 128`.

* `realRunAnswers_of_kinds`: any set of questions, for a width of at least the number of the kinds of
  pairs and `31` more. The kind of a pair is its quotient and the summands it is seen with.
* `realRunAnswers_of_quotients`: from the real width `128` on, for a set given by `a / b` and `c`.
  Both ask for `85 · decay ≤ count · ε` and two mild bounds.
* `realRunAnswers_recorded`: `ε = 10⁻⁸`, the decay `10⁻⁴`, and the mean over all triples of a set of
  at least `8855` of the `9409` pairs `(a / b, c)`.
* `exists_rateBound_real_answers_or_rank`: any set of questions and any width; the run ends at right
  answers or at codes of a rank above `width - 31`.

What this leaves open.

* The decay `0.01` at the recorded `ε`, that of the runs that hide pairs whole. There `count · ε / decay`
  is at most `0.91` and not `85`, and the inequality `RealRowsFit` of this proof fails for `31`
  dimensions, on a grid by a factor above `1000`. So another argument is needed, or a wrong limit.
* The width. At `2` the statement is false for some seen sets, at both decays (`TwoUnits`). A numerical
  search for wrong limits is in `experiments/capri_milli_convergence/tracks/real-factors.md`: at the
  modulus `7` and the decay `0.01` it finds them at the widths `2` and `3`, and none at `4`, `5`, `6` and
  `8`.
* A random half of the triples at the width `128`. There two pairs with one quotient are seen with
  different summands, and their codes need not be equal.
* The hidden questions, a value of the bound on the rate, minibatches, and `97` free logits with the
  cross-entropy: the target is the wave `ψ(a / b + c)` at one fixed frequency.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {width : Type*} [Fintype width]

/-- Every pair `(a / b, c)` is asked in `96` triples, one for each denominator. -/
theorem ncard_askedQuestions (asked : Set (ZMod 97 × ZMod 97)) :
    (askedQuestions asked).ncard = 96 * asked.ncard := by
  have image : askedQuestions asked =
      (fun place : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ =>
        (((place.1.1 * place.2, place.2), place.1.2) : Question)) '' (asked ×ˢ Set.univ) := by
    ext ⟨⟨numerator, denominator⟩, summand⟩
    simp only [askedQuestions, Set.mem_ofPred_eq, Set.mem_image, Set.mem_prod, Set.mem_univ, and_true]
    constructor
    · intro member
      exact ⟨((numerator / (denominator : ZMod 97), summand), denominator), member, by simp⟩
    · rintro ⟨⟨⟨quotient, other⟩, unit⟩, member, same⟩
      simp only [Prod.mk.injEq] at same
      obtain ⟨⟨rfl, rfl⟩, rfl⟩ := same
      simpa using member
  have injective : Function.Injective (fun place : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ =>
      (((place.1.1 * place.2, place.2), place.1.2) : Question)) := by
    rintro ⟨⟨first, summand⟩, unit⟩ ⟨⟨second, other⟩, denominator⟩ same
    simp only [Prod.mk.injEq] at same
    obtain ⟨⟨product, rfl⟩, rfl⟩ := same
    simpa using product
  rw [image, Set.ncard_image_of_injective _ injective, Set.ncard_prod, Set.ncard_univ,
    Nat.card_eq_fintype_card, ZMod.card_units_eq_totient, Nat.totient_prime (by decide), mul_comm]

/-- **At the recorded `ε = 10⁻⁸` and the decay `10⁻⁴` two real matrices of width `128` come to answer
every question they are trained on.** The seen questions are all triples of a set `asked` of at least
`8855` of the `9409` pairs `(a / b, c)`, and the loss is half the mean over them. For all
`0 ≤ β₁, β₂ < 1`, every warmup and every box of starts inside `decay · |x i| < 1` there is a bound such
that at every rate below it almost every start of the box has a run of full-batch AdamW that
converges to weights that answer every seen question.

Not promised: the hidden questions; a value of the bound on the rate; minibatches; the decay `0.01`; a
random half of the triples; the cross-entropy over `97` free logits. The model is a product of two
real matrices with two rows for a summand, and its target is one given wave `ψ(a / b + c)`. -/
theorem realRunAnswers_recorded (asked : Set (ZMod 97 × ZMod 97)) (many : 8855 ≤ asked.ncard)
    (wide : 128 ≤ Fintype.card width) :
    RealRunAnswers (askedQuestions asked) (askedQuestions asked) (askedQuestions asked).ncard
      (1 / 10 ^ 8) (1 / 10 ^ 4) width := by
  have most : asked.ncard ≤ 9409 := by
    refine (Set.ncard_le_ncard (Set.subset_univ asked)).trans_eq ?_
    rw [Set.ncard_univ, Nat.card_eq_fintype_card, Fintype.card_prod, ZMod.card]
  have many' : (8855 : ℝ) ≤ asked.ncard := by exact_mod_cast many
  have most' : (asked.ncard : ℝ) ≤ 9409 := by exact_mod_cast most
  rw [ncard_askedQuestions]
  push_cast
  exact realRunAnswers_of_quotients asked (by linarith) (by norm_num) (by norm_num) (by linarith)
    (by norm_num) (by linarith) wide

/-- **Any set of questions and any width: the run ends at right answers or at codes of a rank above
`width - 31`.** The constants are those of `realRunAnswers_of_kinds`.

Not promised: which of the two comes, or that the answers are wrong in the second case. For a width of
at most `30` the second case always holds, and the theorem says no more than that the run converges. For
the random half of the triples at the width `128` no bound of the rank is proved. In the search of
`tracks/real-factors.md` at the modulus `7` the codes of such a half came to a rank of `3` to `7` at the
widths `10` and `16`; before they settled it was `15` or `16` at the width `16`. -/
theorem exists_rateBound_real_answers_or_rank (Ω : Set Question) {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 85 * decay ≤ count * eps) (decay_le : decay ≤ 1 / 1000)
    (strength_le : count * eps * decay ≤ 1 / 10 ^ 5) {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (warmup : ℕ) {size : ℝ}
    (size_lt : decay * size < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : RealPlace (ZMod 97) Pair width → ℝ, (∀ place, |start place| ≤ size) →
        ∃ limit, Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
            (fun _ => lossField (realWaveLoss Ω count)) start step).params) atTop (𝓝 limit) ∧
          ((∀ question ∈ Ω, Answers (realOutput limit) question) ∨
            Fintype.card width < (codeOf limit).rank + 31) := by
  rw [realWaveLoss_eq]
  refine exists_rateBound_of_real_second_order count_pos eps_pos decay_pos
    (margin := count * eps * decay / 100) (by positivity) (fun weights limit curved => ?_)
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size_lt
  refine (le_or_gt ((codeOf weights).rank + 31) (Fintype.card width)).imp_left
    fun room question member => ?_
  rw [realOutput_eq]
  exact answers_of_rank_code decay_pos ratio decay_le strength_le room limit curved member

/-- The set of all pairs `(a / b, c)` with `a ≠ 0`, `9312` of the `9409`, and the width `128`. -/
example : RealRunAnswers (askedQuestions {pair | pair.1 ≠ 0}) (askedQuestions {pair | pair.1 ≠ 0})
    (askedQuestions {pair | pair.1 ≠ 0}).ncard (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 128) := by
  refine realRunAnswers_recorded _ ?_ (by simp)
  have product : {pair : ZMod 97 × ZMod 97 | pair.1 ≠ 0} = {0}ᶜ ×ˢ Set.univ := by
    ext pair
    simp
  rw [product, Set.ncard_prod, Set.ncard_univ, Set.ncard_compl, Set.ncard_singleton,
    Nat.card_eq_fintype_card, ZMod.card]
  norm_num

/-- The half split of the runs is a set of questions like any other; the width `128`, the loss divided
by `903264`, the `β` of openai/grok and starts in `|x i| ≤ 1`. -/
example (Ω : Set Question) := exists_rateBound_real_answers_or_rank Ω (width := Fin 128)
  (count := 903264) (eps := 1 / 10 ^ 8) (decay := 1 / 10 ^ 4) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) 10 (size := 1) (by norm_num)

/-- Trained weights of the width `128` satisfy the hypotheses of `answers_of_quotients`. -/
example (asked : Set (ZMod 97 × ZMod 97)) : ∃ weights : RealPlace (ZMod 97) Pair (Fin 128) → ℝ,
    ∀ question ∈ askedQuestions asked, Answers (realOutput weights) question := by
  obtain ⟨weights, limit, curved⟩ := exists_real_second_order_limit
    (Prod.swap ⁻¹' askedQuestions asked) waveTable (Fin 128) (eps := 9 / 1000)
    (decay := 1 / 10 ^ 4) (margin := 9 / 1000 * (1 / 10 ^ 4) / 100) (by norm_num) (by norm_num)
    (by norm_num)
  refine ⟨weights, fun question member => ?_⟩
  rw [realOutput_eq]
  exact answers_of_quotients (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by simp)
    (fun _ _ => Iff.rfl) limit curved member

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
