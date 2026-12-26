module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamRecordedFits
public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayLower
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSeen

/-!
# At the recorded `ε` and decay a model of complex width `128` answers every seen question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
the `ε = 10⁻⁸` and the decays `10⁻⁴` and `0.01` of `experiments/capri_milli_v2/capri_milli_v2.cu`
and of the README of `experiments/capri_milli_v3`; the task `(a / b + c) mod 97`;
`review/flat_spectrum.md`, items WD10 and WD20.

`AdamWideSeen` has the answers to the seen questions from the width `9410` on for the decay `10⁻⁴`
and from `100000` on for `0.01`. Here the widths go down to `98` and to `128`
(`meanRunAnswers_seen_recorded_narrow`), for every set `Ω` of seen questions and the mean over
`count` of them, with `count` between `451632`, the half splits of the runs, and `903264`, all
questions. `meanRunAnswers_seen_of_ratio` has the width `98` for all constants with
`45 · decay ≤ count · ε` and two mild bounds.

Why it holds. `AnswersNarrow` asks for `80 ‖K‖_S1² decay ≤ slack² · count · ε`, which the recorded
constants miss by a factor above `10⁶`. That condition comes from one bound on all weights together.
The table is `ψ(a / b) ψ(c)`, and for such a table the energy of a row of `U` is at most the size of
one number, its reading (`AnswersPhases`). Of a row of the energy `E`, in the units of the penalty,
the part in the kernel of `V` has a square of at most `4 / 27 · E²` (`AnswersEscape`), and the kernel
has at least `width - 97` dimensions over which the second-order form can be summed. This makes the
readings small, and with them the errors on `Ω` (`exists_errors_le`). At the decay `10⁻⁴` one
dimension is enough, at `0.01` the argument uses `31`.

What this leaves open.

* The widths `98` to `127` at the decay `0.01`. The proof uses `31` dimensions, and for `20` or fewer
  its main inequality is false (`not_rowsFit_of_le_twenty`). Whether a limit of such a width can
  answer a seen question wrongly is not known.
* It is about the *seen* questions. `AdamWideHidden` is about the others, at widths that are not
  computed.
* The width counts complex numbers. A row of `U` or `V` has `128` of them, `256` real numbers, where
  the programs have the width `128` in real numbers. Real factors of that width are another model, and
  it is not covered.
* The target is the wave `ψ(a / b + c)` at one fixed frequency, one complex number for a question,
  and the answer is read off as the nearest of its `97` values. The programs have `97` free logits
  and the cross-entropy, and a network that is not a product of two matrices. Only `ε`, the decay and
  the number of the questions are theirs.
* The rate is below a bound that is not computed; the batch is all of `Ω`; every number is decayed.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **From `RowsFit` to the answers.** Let the width be at least `97 + vectors`, let `RowsFit` hold
for the ratio `count · ε / decay`, and let the last inequality of `exists_errors_le` leave only
errors below `sin (π / 97)`. Then the runs of AdamW on the mean loss end at factors that answer every
seen question. -/
theorem meanRunAnswers_of_rowsFit (Ω : Set Question) {count eps decay gain share bound level : ℝ}
    {vectors : ℕ} (vectors_pos : 0 < vectors) (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (gain_pos : 0 < gain) (share_pos : 0 < share) {k : Type u} [Fintype k]
    (wide : 97 + vectors ≤ Fintype.card k)
    (fits : RowsFit 97 vectors (count * eps / decay) gain)
    (bound_ge : 97 / 4 ≤ count * eps / decay * bound) (level_pos : 0 < level)
    (level_ge : costLevel vectors share (bound ^ 2 + 2 * bound) ≤ level)
    (small : ∀ largest : ℝ, 4 * (vectors : ℝ) ^ 2 * largest ≤
        level * (8 * 97 * decay / (27 * gain * (count * eps)) + 1) *
          (4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50 * vectors) * (count * eps * decay) ^ 2) →
      largest < (3237 / 100000) ^ 2) :
    MeanRunAnswers Ω Ω count eps decay k := by
  have unit_pos := mul_pos count_pos eps_pos
  refine meanRunAnswers_of_second_order count_pos eps_pos decay_pos
    (margin := count * eps * decay / 100) (by positivity) fun U V limit curved question seen => ?_
  rw [answerKernel_eq_vecMulVec] at limit curved
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (n := ZMod 97) (by rwa [ZMod.card]) V
  have columns : ((Fintype.card (ZMod 97) : ℕ) : ℝ) = 97 := by
    rw [ZMod.card]
    norm_num
  have rows : ((Fintype.card Pair : ℕ) : ℝ) = 9312 := by
    rw [card_pair]
    norm_num
  have indices : ((Fintype.card (Fin vectors) : ℕ) : ℝ) = vectors := by rw [Fintype.card_fin]
  obtain ⟨largest, errors_le, closed⟩ := exists_errors_le isFrame
    (by rwa [Fintype.card_fin]) unit_pos decay_pos gain_pos share_pos (by simp) (by simp) limit
    curved (by rwa [columns, indices]) (by rwa [columns]) level_pos (by rwa [indices])
  rw [columns, rows, indices] at closed
  have error := errors_le question seen
  rw [← answerKernel_eq_vecMulVec] at error
  have entry : answerKernel question.1 question.2 = ZMod.stdAddChar (answer question) := rfl
  refine answers_of_norm_sub_lt_mul_sin (size := 1) ?_
  rw [Complex.ofReal_one, one_mul, one_mul, ← entry]
  refine lt_trans (lt_of_pow_lt_pow_left₀ 2 (by norm_num) (error.trans_lt (small largest closed))) ?_
  exact lt_of_eq_of_lt (by norm_num) sin_pi_div_bounds.1

/-- **From the width `98` on a decay up to `count · ε / 45` is small enough.** Where
`Learnable.exists_adamW_answers_mean` asks for `decay < threshold · (count · ε)` with a threshold that
is not computed, for the seen questions these three conditions do: `45 · decay ≤ count · ε`,
`decay ≤ 1 / 50` and `count · ε · decay ≤ 1 / 400`. The set `Ω` is any.

Not promised: anything about a question outside `Ω`; a value of the bound on the rate; that the three
numbers are the best. The wave `ψ(a / b + c)` is given with the loss. -/
theorem meanRunAnswers_seen_of_ratio (Ω : Set Question) {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 45 * decay ≤ count * eps) (decay_le : decay ≤ 1 / 50)
    (strength_le : count * eps * decay ≤ 1 / 400) {k : Type u} [Fintype k]
    (wide : 98 ≤ Fintype.card k) : MeanRunAnswers Ω Ω count eps decay k := by
  have ratio_ge : 45 ≤ count * eps / decay := by rwa [le_div_iff₀ decay_pos]
  refine meanRunAnswers_of_rowsFit Ω (vectors := 1) (gain := 1 / 10) (share := 1)
    (bound := 27 / 50) (level := 7) one_pos count_pos eps_pos decay_pos (by norm_num) one_pos wide
    ?_ ?_ (by norm_num) (by norm_num [costLevel]) fun largest closed => ?_
  · rw [Nat.cast_one]
    exact rowsFit_of_large_ratio ratio_ge
  · linarith
  · exact largest_lt_of_large_ratio (mul_pos count_pos eps_pos) decay_pos ratio decay_le strength_le
      (by simpa using closed)

/-- **At the recorded `ε = 10⁻⁸` and decays `10⁻⁴` and `0.01` the complex width `128` answers every
seen question.** The loss is the mean over `count` questions, between `451632`, the size of the half
splits of `experiments/capri_milli_v3`, and `903264`; the set `Ω` is any. For the decay `10⁻⁴` the
width is at least `98`, for the decay `0.01` at least `128`, in complex numbers. For all
`0 ≤ β₁, β₂ < 1`, every warmup, every box of starts inside `decay · |x i| < 1` and every rate below a
bound, almost every start of the box has a run of full-batch AdamW that converges to a product of
two matrices of this width that answers every question of `Ω`; from some step on the model does.

Not promised: the unseen questions; the recorded rate, which is not compared with the bound;
minibatches; the widths `98` to `127` at the decay `0.01`; real factors; and nothing about the
network of the programs, whose width `128` counts real numbers. The model is a product of two complex
matrices, its target is one given wave `ψ(a / b + c)` with the squared error, and the answer is the
nearest of the `97` values of that wave. -/
theorem meanRunAnswers_seen_recorded_narrow (Ω : Set Question) {count : ℝ}
    (half_le : 451632 ≤ count) (count_le : count ≤ 903264) {k : Type u} [Fintype k] :
    (98 ≤ Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 10 ^ 4) k) ∧
      (128 ≤ Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 100) k) := by
  have count_pos : 0 < count := by linarith
  constructor <;> intro wide
  · exact meanRunAnswers_seen_of_ratio Ω count_pos (by norm_num) (by norm_num) (by linarith)
      (by norm_num) (by linarith) wide
  · refine meanRunAnswers_of_rowsFit Ω (vectors := 31) (gain := 1 / 20) (share := 1 / 7)
      (bound := 54) (level := 3953) (by norm_num) count_pos (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) wide ?_ ?_ (by norm_num) (by norm_num [costLevel])
      fun largest closed => ?_
    · rw [Nat.cast_ofNat]
      exact rowsFit_of_half_ratio (by linarith)
    · linarith
    · have unit : count * (1 / 10 ^ 8) = count / 10 ^ 6 / 100 := by ring
      rw [unit, Nat.cast_ofNat] at closed
      exact largest_lt_of_half_ratio (by linarith) (by linarith) closed

/-- The complex width `128`, the half split, `ε = 10⁻⁸` and the decay `0.01`. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 451632 (1 / 10 ^ 8) (1 / 100) (Fin 128) :=
  (meanRunAnswers_seen_recorded_narrow Ω le_rfl (by norm_num)).2 (by simp)

/-- Other constants: `ε = 10⁻⁷` and decay `0.001` with the mean over all questions. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 903264 (1 / 10 ^ 7) (1 / 10 ^ 3) (Fin 98) :=
  meanRunAnswers_seen_of_ratio Ω (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by simp)

/-- The smallest width at the decay `10⁻⁴`. -/
example (Ω : Set Question) : MeanRunAnswers Ω Ω 451632 (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 98) :=
  (meanRunAnswers_seen_recorded_narrow Ω le_rfl (by norm_num)).1 (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum
