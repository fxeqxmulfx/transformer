module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamRecordedLimits

/-!
# At the recorded `ε` and decay a model of complex width `128` answers every seen question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
the `ε = 10⁻⁸` and the decays `10⁻⁴` and `0.01` of `experiments/capri_milli_v2/capri_milli_v2.cu`
and of the README of `experiments/capri_milli_v3`; the task `(a / b + c) mod 97`;
`review/flat_spectrum.md`, items WD10 and WD20.

`AdamWideSeen` has the answers to the seen questions from the width `9410` on for the decay `10⁻⁴`
and from `100000` on for `0.01`. Here the widths go down to `98` and to `128`
(`meanRunAnswers_seen_recorded_narrow`), for every set `Ω` of seen questions and the loss over `Ω`
divided by `count`, with `count` between `451632`, the half splits of the runs, and `903264`, all
questions. `meanRunAnswers_seen_of_ratio` has the width `98` for all constants with
`45 · decay ≤ count · ε` and two mild bounds. `exists_rateBound_answers_or_rank` is about every
width at the decay `0.01`.

Why it holds. `AnswersNarrow` asks for `80 ‖K‖_S1² decay ≤ slack² · count · ε`, which the recorded
constants miss by a factor above `10⁶`. That condition comes from one bound on all weights together.
The table is `ψ(a / b) ψ(c)`, and for such a table the energy of a row of `U` is at most the size of
one number, its reading (`AnswersPhases`). Of a row of the energy `E`, in the units of the penalty,
the part in the kernel of `V` has a square of at most `4 / 27 · E²` (`AnswersEscape`), and the
kernel has at least `width - 97` dimensions over which the second-order form can be summed. This
makes the readings small, and with them the errors on `Ω` (`exists_errors_le`). At the decay `10⁻⁴`
one dimension is enough, at `0.01` the argument uses `31`.

The widths `98` and `128` are what this argument needs to exclude bad limits, and not what the table
needs: factors of the width `1` have the table as their product
(`exists_width_one_eq_answerKernel`).

What this leaves open.

* The widths `98` to `127` at the decay `0.01`, for limits whose `V` has a rank above `width - 31`.
  At the ratio `0.451632` of the half split the main inequality of the proof is false for `20` or
  fewer dimensions (`not_rowsFit_of_le_twenty`); for a larger `count` nothing is proved about fewer
  than `31`. Whether a limit of such a width can answer a seen question wrongly is not known.
* It is about the *seen* questions. `AdamWideHidden` is about the others, at widths that are not
  computed.
* The width counts complex numbers. A row of `U` or `V` has `128` of them, `256` real numbers, where
  the programs have the width `128` in real numbers. A product of two real matrices of that width is
  another model: see `RealFactors`, for the decay `10⁻⁴` and sets given by `a / b` and `c`.
* The target is the wave `ψ(a / b + c)` at one fixed frequency, one complex number for a question,
  and the answer is read off as the nearest of its `97` values. The programs have `97` free logits
  and the cross-entropy, and a network that is not a product of two matrices. Only `ε`, the decay
  and the number of the questions are theirs. `FreeLogits` has free logits, for other constants.
* The rate is below a bound that is chosen after the box of the starts and is not computed; the
  batch is all of `Ω`; every number is decayed.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **From the width `98` on a decay up to `count · ε / 45` is small enough.** Where
`Learnable.exists_adamW_answers_mean` asks for `decay < threshold · (count · ε)` with a threshold
that is not computed, for the seen questions these three conditions do: `45 · decay ≤ count · ε`,
`decay ≤ 1 / 50` and `count · ε · decay ≤ 1 / 400`. The set `Ω` is any, and `count` is the number
that the loss over `Ω` is divided by.

Not promised: anything about a question outside `Ω`; a value of the bound on the rate; that the
three numbers are the best. The wave `ψ(a / b + c)` is given with the loss. -/
theorem meanRunAnswers_seen_of_ratio (Ω : Set Question) {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 45 * decay ≤ count * eps) (decay_le : decay ≤ 1 / 50)
    (strength_le : count * eps * decay ≤ 1 / 400) {k : Type u} [Fintype k]
    (wide : 98 ≤ Fintype.card k) : MeanRunAnswers Ω Ω count eps decay k := by
  refine meanRunAnswers_of_second_order count_pos eps_pos decay_pos
    (margin := count * eps * decay / 100) (by positivity) fun U V limit curved =>
      answers_of_rank_lt decay_pos ratio decay_le strength_le ?_ limit curved
  have := V.rank_le_card_height
  rw [ZMod.card] at this
  omega

/-- **At the recorded `ε = 10⁻⁸` and decays `10⁻⁴` and `0.01` the complex width `128` answers every
seen question.** The loss is half the sum of the squared errors over any set `Ω`, divided by a
number `count` between `451632`, the size of the half splits of `experiments/capri_milli_v3`, and
`903264`. It is half the mean over `Ω` when `Ω` has `count` questions; the mean over a set of fewer
than `451632` questions is not covered. For the decay `10⁻⁴` the width is at least `98`, for the
decay `0.01` at least `128`, in complex numbers. For all `0 ≤ β₁, β₂ < 1`, every warmup and every
box of starts inside `decay · |x i| < 1` there is a bound such that at every rate below it almost
every start of the box has a run of full-batch AdamW that converges to a product of two matrices of
this width that answers every question of `Ω`; from some step on the model does.

Not promised: the unseen questions; one bound on the rate for all boxes, or a comparison of it with
the recorded rate; minibatches; the widths `98` to `127` at the decay `0.01`; real factors; and
nothing about the network of the programs, whose width `128` counts real numbers. The model is a
product of two complex matrices, its target is one given wave `ψ(a / b + c)` with the squared error,
and the answer is the nearest of the `97` values of that wave. -/
theorem meanRunAnswers_seen_recorded_narrow (Ω : Set Question) {count : ℝ}
    (half_le : 451632 ≤ count) (count_le : count ≤ 903264) {k : Type u} [Fintype k] :
    (98 ≤ Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 10 ^ 4) k) ∧
      (128 ≤ Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 100) k) := by
  have count_pos : 0 < count := by linarith
  constructor <;> intro wide
  · exact meanRunAnswers_seen_of_ratio Ω count_pos (by norm_num) (by norm_num) (by linarith)
      (by norm_num) (by linarith) wide
  · refine meanRunAnswers_of_second_order count_pos (by norm_num) (by norm_num)
      (margin := count * (1 / 10 ^ 8) * (1 / 100) / 100) (by positivity) fun U V limit curved =>
        answers_of_rank_add_le (by linarith) (by linarith) ?_ limit curved
    have := V.rank_le_card_height
    rw [ZMod.card] at this
    omega

/-- **At the decay `0.01` a run at any width ends at right answers or at a `V` whose rank is above
`width - 31`**: the loss, the constants and the runs are those of
`meanRunAnswers_seen_recorded_narrow`, and the complex width is any. For every box of starts there
is a bound on the rate, and below it almost every start of the box has a run that converges to
factors of one of the two kinds: they answer every question of `Ω`, or the rank of `V` is above
`width - 31`. From the width `128` on the second kind cannot be, because `V` has `97` rows.

Not promised: which of the two kinds comes at a smaller width, or that factors of the second kind
answer wrongly. Small singular values that are not zero count in the rank, so the second kind need
not be rare; and below the width `31` it is no condition. -/
theorem exists_rateBound_answers_or_rank (Ω : Set Question) {count : ℝ} (half_le : 451632 ≤ count)
    (count_le : count ≤ 903264) {k : Type u} [Fintype k] {beta1 beta2 : ℝ}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (warmup : ℕ) {size : ℝ} (size_lt : 1 / 100 * size < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ, (∀ position, |start position| ≤ size) →
        ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
          Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, 1 / 10 ^ 8, 1 / 100⟩
            (fun _ => lossField (coordsLoss fun X => fitLoss Ω answerKernel X / count))
              start step).params) atTop (𝓝 (pairCoords U V)) ∧
          ((∀ question ∈ Ω, Answers (U * Vᴴ) question) ∨ Fintype.card k < V.rank + 31) := by
  have count_pos : 0 < count := by linarith
  refine exists_rateBound_of_second_order count_pos (by norm_num) (by norm_num)
    (margin := count * (1 / 10 ^ 8) * (1 / 100) / 100) (by positivity) (fun U V limit curved => ?_)
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size_lt
  exact (le_or_gt (V.rank + 31) (Fintype.card k)).imp_left fun room =>
    answers_of_rank_add_le (by linarith) (by linarith) room limit curved

/-- The table is a product of two factors of the width `1`. -/
theorem exists_width_one_eq_answerKernel :
    ∃ (U : Matrix Pair (Fin 1) ℂ) (V : Matrix (ZMod 97) (Fin 1) ℂ), U * Vᴴ = answerKernel := by
  refine ⟨of fun pair _ => ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)),
    of fun summand _ => star (ZMod.stdAddChar summand : ℂ), ?_⟩
  rw [answerKernel_eq_vecMulVec]
  ext pair summand
  simp [Matrix.mul_apply, vecMulVec_apply]

/-- The complex width `128`, the half split, `ε = 10⁻⁸` and the decay `0.01`. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 451632 (1 / 10 ^ 8) (1 / 100) (Fin 128) :=
  (meanRunAnswers_seen_recorded_narrow Ω le_rfl (by norm_num)).2 (by simp)

/-- Other constants: `ε = 10⁻⁷` and decay `0.001` with the loss divided by `903264`. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 903264 (1 / 10 ^ 7) (1 / 10 ^ 3) (Fin 98) :=
  meanRunAnswers_seen_of_ratio Ω (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by simp)

/-- The smallest width at the decay `10⁻⁴`. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 451632 (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 98) :=
  (meanRunAnswers_seen_recorded_narrow Ω le_rfl (by norm_num)).1 (by simp)

/-- The width `98` at the decay `0.01`, with the `β` of openai/grok and starts in `|x i| ≤ 1`. -/
example (Ω : Set Question) := exists_rateBound_answers_or_rank.{0} Ω (count := 451632) le_rfl
  (by norm_num) (k := Fin 98) (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) 10 (size := 1) (by norm_num)

/-- Trained factors of the width `128` satisfy the hypotheses of `answers_of_rank_add_le`. -/
example (Ω : Set Question) : ∃ (U : Matrix Pair (Fin 128) ℂ) (V : Matrix (ZMod 97) (Fin 128) ℂ),
    ∀ question ∈ Ω, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, limit, curved⟩ := exists_second_order_limit Ω (count := 451632) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (margin := 451632 * (1 / 10 ^ 8) * (1 / 100) / 100) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (Fin 128)
  exact ⟨U, V, answers_of_rank_add_le (by norm_num) (by norm_num)
    ((add_le_add_left V.rank_le_card_height 31).trans (by simp)) limit curved⟩

/-- Trained factors of the width `98` satisfy those of `answers_of_rank_lt` at the decay `10⁻⁴`. -/
example (Ω : Set Question) : ∃ (U : Matrix Pair (Fin 98) ℂ) (V : Matrix (ZMod 97) (Fin 98) ℂ),
    ∀ question ∈ Ω, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, limit, curved⟩ := exists_second_order_limit Ω (count := 451632) (eps := 1 / 10 ^ 8)
    (decay := 1 / 10 ^ 4) (margin := 451632 * (1 / 10 ^ 8) * (1 / 10 ^ 4) / 100) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (Fin 98)
  exact ⟨U, V, answers_of_rank_lt (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (V.rank_le_card_height.trans_lt (by simp)) limit curved⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
