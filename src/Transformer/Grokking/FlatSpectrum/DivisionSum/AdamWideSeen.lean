module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayLower
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWideFit

/-!
# At the recorded `ε` and decay a wide model answers every seen question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss);
the `ε = 10⁻⁸` and the decays `10⁻⁴` and `0.01` of `experiments/capri_milli_v2/capri_milli_v2.cu`
and of the README of `experiments/capri_milli_v3`; the task `(a / b + c) mod 97`;
`review/flat_spectrum.md`, items WD10 and WD20.

`Learnable.exists_adamW_answers_mean` needs `decay < threshold · (count · ε)` with a threshold that
is not computed, so it does not say whether a recorded decay is allowed. For a model wider than
`9409 = 9312 + 97` no such condition is needed (`AnswersWide`). For every set `Ω` of seen questions
and the loss over them divided by `count`, almost every start of a box has at every rate below some
bound a run that converges to factors that answer all questions of `Ω`:

* if `wideSlope (count · ε) decay 2328 share 0 (width - 9409) < sin (π / 97)` for some `share > 0`
  (`meanRunAnswers_seen`), and that holds at every large width when
  `count · ε · decay < sin (π / 97)`, as it is for all recorded decays
  (`exists_widthBound_meanRunAnswers_seen`);
* so at `ε = 10⁻⁸`, for `count` between `451632`, the half splits of the runs, and `903264`, all
  questions: with decay `10⁻⁴` at every width above `9409`, and with decay `0.01` at every width
  from `100000` on (`meanRunAnswers_seen_recorded`).

What this leaves open.

* It is about the *seen* questions: the model fits what it is trained on. `AdamWideHidden` is about
  the others.
* The target is the wave `ψ(a / b + c)` at one fixed frequency, one complex number for a question,
  and the answer is read off as the nearest of its `97` values. The programs have `97` free logits
  and the cross-entropy. So the wave is given here and not found.
* No width of a program is near `9409`. That bound is one of this argument: `AdamRecorded` has the
  same conclusion from the width `98` on for the decay `10⁻⁴` and from `128` on for `0.01`, by a
  proof that uses that the table is `ψ(a / b) ψ(c)`.
* The rate is below a bound that is not computed; the batch is all of `Ω`; every number is decayed.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **A wide model answers every seen question**, for every set `Ω`, learnable or not. The width is
above `9409` and `wideSlope (count · ε) decay 2328 share 0 (width - 9409) < sin (π / 97)`, half the
side of the `97`-gon of the answers. Some `share` does for every large width as soon as
`count · ε · decay < sin (π / 97)` (`exists_widthBound_meanRunAnswers_seen`).

Not promised: anything about a question outside `Ω`; a value of the bound on the rate; minibatches;
the cross-entropy over `97` free logits. The table of the wave `ψ(a / b + c)` is given with the
loss. -/
theorem meanRunAnswers_seen (Ω : Set Question) {count eps decay share : ℝ} (count_pos : 0 < count)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (share_pos : 0 < share) {k : Type u} [Fintype k]
    (wide : 9409 < Fintype.card k)
    (small : wideSlope (count * eps) decay 2328 share 0 (Fintype.card k - 9409) <
      Real.sin (Real.pi / 97)) :
    MeanRunAnswers Ω Ω count eps decay k := by
  set gap := Real.sin (Real.pi / 97) - wideSlope (count * eps) decay 2328 share 0
    (Fintype.card k - 9409) with gap_def
  have gap_pos : 0 < gap := sub_pos.2 small
  refine meanRunAnswers_of_second_order count_pos eps_pos decay_pos (half_pos gap_pos)
    fun U V limit curved question seen => ?_
  have fits := norm_sub_le_of_wide Ω answerKernel (mul_pos count_pos eps_pos) decay_pos share_pos
    (by rw [card_pair, ZMod.card]; exact wide) energy_answerKernel.1 energy_answerKernel.2 limit
    curved seen
  refine answers_of_norm_sub_lt_mul_sin (size := 1) ?_
  rw [card_pair, ZMod.card] at fits
  have room : (Fintype.card k : ℝ) - (9312 : ℕ) - (97 : ℕ) = Fintype.card k - 9409 := by
    push_cast
    ring
  rw [room] at fits
  have split : wideSlope (count * eps) decay 2328 share (gap / 2) (Fintype.card k - 9409) =
      wideSlope (count * eps) decay 2328 share 0 (Fintype.card k - 9409) + gap / 2 := by
    unfold wideSlope
    ring
  rw [split] at fits
  rw [Complex.ofReal_one, one_mul, one_mul]
  refine lt_of_le_of_lt fits ?_
  linarith

/-- **For constants with `count · ε · decay < sin (π / 97) = 0.0323…` every large width answers
every seen question.** The recorded `ε = 10⁻⁸` with the decays `1`, `0.01` and `10⁻⁴` and a mean
over at most `903264` questions are such constants. The bound on the width depends on them and is
not computed here; `meanRunAnswers_seen` has the inequality. -/
theorem exists_widthBound_meanRunAnswers_seen (Ω : Set Question) {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (small : count * eps * decay < Real.sin (Real.pi / 97)) :
    ∃ widthBound : ℕ, ∀ (k : Type u) [Fintype k], widthBound ≤ Fintype.card k →
      MeanRunAnswers Ω Ω count eps decay k := by
  have unit_pos := mul_pos count_pos eps_pos
  have strength_pos := mul_pos unit_pos decay_pos
  set strength := count * eps * decay
  obtain ⟨near, near_pos, between⟩ : 
      ∃ near > 0, strength * (1 + near) < Real.sin (Real.pi / 97) := by
    refine ⟨(Real.sin (Real.pi / 97) - strength) / (2 * strength), div_pos (sub_pos.2 small)
      (by positivity), ?_⟩
    have value : strength * (1 + (Real.sin (Real.pi / 97) - strength) / (2 * strength)) =
        (Real.sin (Real.pi / 97) + strength) / 2 := by
      field_simp
      ring
    linarith
  obtain ⟨share, share_pos, margin, margin_pos, least, -, bounded⟩ :=
    exists_room_wideSlope_le unit_pos decay_pos (by norm_num : (0 : ℝ) ≤ 2328) near_pos
  refine ⟨9410 + ⌈least⌉₊, fun k _ wide => meanRunAnswers_seen Ω count_pos eps_pos decay_pos
    share_pos (by omega) ?_⟩
  have room : least ≤ (Fintype.card k : ℝ) - 9409 := by
    have ceiling := Nat.le_ceil least
    have := (Nat.cast_le (α := ℝ)).2 wide
    push_cast at this
    linarith
  have total := bounded _ room
  unfold wideSlope at total ⊢
  linarith

/-- `wideSlope` at `share = 1` in numbers: with `count · ε ≥ least` and `room ≥ far`. -/
lemma wideSlope_one_le {strength decay least most room far : ℝ} (least_pos : 0 < least)
    (least_le : least ≤ strength) (le_most : strength ≤ most) (decay_pos : 0 < decay)
    (far_pos : 0 < far) (far_le : far ≤ room) :
    wideSlope strength decay 2328 1 0 room ≤ 2 * (most * decay) +
      2 * ((decay ^ 3 * 2328 ^ 2 / least + 2 * decay ^ 2 * 2328) / far) := by
  have strength_pos : 0 < strength := least_pos.trans_le least_le
  have first : decay ^ 3 * 2328 ^ 2 / strength ≤ decay ^ 3 * 2328 ^ 2 / least := by gcongr
  have second : strength * decay ≤ most * decay := by gcongr
  have third : (decay ^ 3 * 2328 ^ 2 / strength + 2 * decay ^ 2 * 2328) / room ≤
      (decay ^ 3 * 2328 ^ 2 / least + 2 * decay ^ 2 * 2328) / far := by gcongr
  have value : wideSlope strength decay 2328 1 0 room = 2 * (strength * decay) +
      2 * ((decay ^ 3 * 2328 ^ 2 / strength + 2 * decay ^ 2 * 2328) / room) := by
    unfold wideSlope
    ring
  linarith

/-- **At the recorded `ε = 10⁻⁸` and decays `10⁻⁴` and `0.01` a wide model answers every seen
question.** The loss is half the sum of the squared errors over any set `Ω`, divided by a number
`count` between `451632`, the size of the half splits of `experiments/capri_milli_v3`, and `903264`;
it is half the mean over `Ω` when `Ω` has `count` questions. The width is above `9409` for the decay
`10⁻⁴` and at least `100000` for the decay `0.01`.

Not promised: that these widths are needed, and they are not
(`meanRunAnswers_seen_recorded_narrow`); the unseen questions; the recorded rate, which is not
compared with the bound; the network and the loss of the programs. -/
theorem meanRunAnswers_seen_recorded (Ω : Set Question) {count : ℝ} (half_le : 451632 ≤ count)
    (count_le : count ≤ 903264) {k : Type u} [Fintype k] :
    (9409 < Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 10 ^ 4) k) ∧
      (100000 ≤ Fintype.card k → MeanRunAnswers Ω Ω count (1 / 10 ^ 8) (1 / 100) k) := by
  have sine := sin_pi_div_bounds.1
  have count_pos : 0 < count := by linarith
  have least_le : (451632 / 10 ^ 8 : ℝ) ≤ count * (1 / 10 ^ 8) := by linarith
  have le_most : count * (1 / 10 ^ 8) ≤ (903264 / 10 ^ 8 : ℝ) := by linarith
  constructor <;> intro wide
  · have room : (1 : ℝ) ≤ (Fintype.card k : ℝ) - 9409 := by
      have : (9410 : ℝ) ≤ Fintype.card k := by exact_mod_cast wide
      linarith
    refine meanRunAnswers_seen Ω count_pos (by norm_num) (by norm_num) one_pos wide
      ((wideSlope_one_le (by norm_num) least_le le_most (by norm_num) one_pos room).trans_lt
        (lt_trans ?_ sine))
    norm_num
  · have room : (90591 : ℝ) ≤ (Fintype.card k : ℝ) - 9409 := by
      have : (100000 : ℝ) ≤ Fintype.card k := by exact_mod_cast wide
      linarith
    refine meanRunAnswers_seen Ω count_pos (by norm_num) (by norm_num) one_pos (by omega)
      ((wideSlope_one_le (by norm_num) least_le le_most (by norm_num) (by norm_num) room).trans_lt
        (lt_trans ?_ sine))
    norm_num

/-- The mean over `451632` questions, `share = 1` and the decay `1` of the paper's runs of
openai/grok with decay: the same argument asks for a width of the order `10¹¹`. -/
example (Ω : Set Question) :
    MeanRunAnswers Ω Ω 451632 (1 / 10 ^ 8) 1 (Fin (2 * 10 ^ 11)) := by
  have room : (19 * 10 ^ 10 : ℝ) ≤ (Fintype.card (Fin (2 * 10 ^ 11)) : ℝ) - 9409 := by
    rw [Fintype.card_fin]
    norm_num
  refine meanRunAnswers_seen Ω (by norm_num) (by norm_num) one_pos one_pos
    (by rw [Fintype.card_fin]; norm_num)
    ((wideSlope_one_le (least := 451632 / 10 ^ 8) (by norm_num) (by norm_num) le_rfl one_pos
      (by norm_num) room).trans_lt (lt_trans ?_ sin_pi_div_bounds.1))
  norm_num

example := exists_widthBound_meanRunAnswers_seen.{0} {question | answer question ≠ 0}
  (count := 893952) (eps := 1 / 10 ^ 8) (decay := 1) (by norm_num) (by norm_num) one_pos
  (lt_trans (by norm_num) sin_pi_div_bounds.1)

example (Ω : Set Question) := (meanRunAnswers_seen_recorded.{0} Ω le_rfl (by norm_num)
  (k := Fin 9410)).1 (by simp)

example (Ω : Set Question) := (meanRunAnswers_seen_recorded.{0} Ω (by norm_num) le_rfl
  (k := Fin 100000)).2 (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum
