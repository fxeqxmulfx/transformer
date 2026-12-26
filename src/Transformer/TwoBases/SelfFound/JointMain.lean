module

public import Transformer.TwoBases.SelfFound.JointEnds
public import Transformer.TwoBases.SelfFound.JointWrong
import Mathlib.Analysis.Real.Pi.Bounds

/-!
# Both layers at once: right answers without the characters, and ends that know a part

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. Here all units of both layers are trained at once, by gradient descent with weight decay on
the squared error against the labels of all questions (`jointLoss`), and nothing tells the network
to divide first.

* `joint_descent_finds_right_answers`: for an open set of starts of positive volume, which can be
  chosen so that every one of the `903264` answers is wrong, the run ends with all of them right.
  The division is a table of the `96` denominators, and no unit of the first layer is near a
  Dirichlet character.
* `joint_descent_stops_at_a_part`: for every nonempty set of denominators there are such runs that
  end in a local minimum which answers right for these denominators and wrong, for some `a`,
  for every other one.

So two claims are false for this training, at every width with room for the table and every small
weight decay: that almost every run which does not lose all its weights ends with the two bases, and
that almost every such run ends with all answers right.

**What kind of ends these are.** They use one additive wave, and the loss there is still between
`446976` and `451632`, the loss without any weights. A run that is below `446976` at some step does
not end like this (`joint_descent_keeps_many_units` in `JointLevel`). With one wave the Dirichlet
characters do as well as the table, at the same loss (`one_wave_ends_with_table_or_characters` in
`JointCharacters`). Runs that end with the two bases have an open set of starts too
(`joint_descent_can_end_in_two_bases` in `JointTwoBases`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **Both layers at once: all answers right, without the characters.** At any widths of at least
`96` and `1`, for an additive wave that is not constant, a `shift` at which its real part is
positive, a weight decay below the explicit bound `decay_lt`, every small constant rate and every
`tolerance` there is an open set of starts of positive volume with these properties.

* At the start the network answers `a / b + c + shift` to every question. For `shift ≠ 0` every
  answer is wrong, and the run turns this one wrong phase.
* Gradient descent on all weights of both layers converges to a local minimum of the loss, and from
  some step on the network answers each of the `903264` questions right, for ever.
* At the end the network is, up to `tolerance`, one wave with a table of the `96` denominators: each
  unit of the first layer that has weights answers to one of them (`IsOneWaveTable`). No unit is
  near a Dirichlet character. A unit that is a multiple of one has `96` in place of
  `(1 + 95 * tolerance) ^ 2` in the last inequality.

**How little this fits.** The loss at the end is at least `446976`, against `451632` without any
weights, and at each question the right answer leads some wrong one by less than `2.2 / 10 ^ 5`,
where the labels ask for `1`. The answers are right because only their order counts.

**What it does not say.** These starts are near networks that have the wave and the table and a
wrong phase, so neither is found by the run. The theorem gives no lower bound for the probability of
the starts, and none for the rate or the number of steps. It does not say what a run from a usual
random start does. Nor does it say that the table is better than the characters: with one wave they
give the same scores at the same loss (`JointCharacters`). All questions are in the training
data. -/
theorem joint_descent_finds_right_answers (width : 96 ≤ Fintype.card k) [Nonempty l]
    {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {shift : ZMod 97}
    (forward : 0 < (wave shift).re) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : 6 * decay * (√97 * (wave shift).re) ^ (1 / 3 : ℝ) <
      √96 * (97 * (wave shift).re ^ 2)) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, (∀ question, PicksFirst start question (answer question + shift)) ∧
        (∀ᶠ step in atTop, ∀ question,
          PicksFirst ((gradientStep (jointLoss decay) rate)^[step] start) question
            (answer question)) ∧
        ∃ limit, Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          446976 ≤ jointLoss decay limit ∧ jointLoss decay limit < 451632 ∧
          (∀ question, PicksFirst limit question (answer question) ∧
            ∃ candidate ≠ answer question, (jointScores limit question (answer question)).re -
              (jointScores limit question candidate).re < 2.2 / 10 ^ 5) ∧
          IsOneWaveTable tolerance univ wave limit ∧
          ∀ (j : k) (character : MulChar (ZMod 97) ℂ),
            ‖∑ b : (ZMod 97)ˣ, denominators limit j b * conj (character (b : ZMod 97))‖ ^ 2 ≤
              (1 + 95 * tolerance) ^ 2 * size (denominators limit j) ^ 2 := by
  obtain ⟨living, listed, card, whole⟩ : ∃ living : Finset (ZMod 97)ˣ, (∀ b, b ∈ living) ∧
      living.card = 96 ∧ living = univ := ⟨univ, by simp, by rw [card_univ, card_nonzero], rfl⟩
  obtain ⟨largest, largest_pos, runs⟩ := joint_descent_ends_in_a_table (k := k) (l := l)
    (living := living) ⟨1, listed 1⟩ (by rwa [card]) wave_ne forward decay_pos
    (by rw [card]; exact_mod_cast decay_lt)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt tolerance tolerance_pos
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨wrong, limit, tends, minimum, high, low, right, faint, -, table⟩ := ends start member
  have right_all (question : Question) := right question (listed _)
  exact ⟨fun question => wrong question (listed _),
    tends.eventually (eventually_all.mpr fun question =>
      eventually_picksFirst (right_all question)),
    limit, tends, minimum, high, low, fun question => ⟨right_all question, (faint question).2⟩,
    by rw [← whole]; exact table, table.character_share_le⟩

/-- **Both layers at once: ends that know a part of the division.** For every nonempty set `living`
of denominators, at any widths with room for it, for a small weight decay and every small rate there
is an open set of starts of positive volume with these properties.

* At the start every question with a denominator in `living` is answered right already.
* The run converges to a local minimum of the loss, below the loss of the network without weights,
  and these answers are right there too.
* For every denominator `b` that is not in `living`, and every `c`, some question `a / b + c` does
  not get the strictly largest score for its right answer at the end; a tie counts as wrong. All
  scores for such `b` are below `tolerance`, where the label asks for `1` at the right one.

So for every set that is not whole such a run keeps what it had and never gains the rest. Additional
units do not change this when they start close to `0`, where weight decay takes all their weights,
and in these starts they do. Of additional units that start at a usual size nothing is said.

**What it does not say.** As in `joint_descent_ends_in_a_table`, the starts are near the networks in
which the runs end, and the end has a single wave and a loss of at least `446976`. -/
theorem joint_descent_stops_at_a_part {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (width : living.card ≤ Fintype.card k) [Nonempty l] {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : 6 * decay * √97 ^ (1 / 3 : ℝ) < √living.card * 97) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts,
          (∀ question, question.1.2 ∈ living → PicksFirst start question (answer question)) ∧
          ∃ limit,
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          jointLoss decay limit < jointLoss decay (0 : AllWeights k l) ∧
          (∀ question, question.1.2 ∈ living → PicksFirst limit question (answer question)) ∧
          (∀ question, question.1.2 ∉ living → ∀ candidate,
            ‖jointScores limit question candidate‖ < tolerance) ∧
          ∀ b ∉ living, ∀ c, ∃ a, ¬ PicksFirst limit ((a, b), c) (answer ((a, b), c)) := by
  obtain ⟨largest, largest_pos, runs⟩ := joint_descent_ends_in_a_table (k := k) (l := l) nonempty
    width stdAddChar_ne (shift := 0) (by simp) decay_pos (by simpa using decay_lt)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (min tolerance (1 / 400)) (lt_min tolerance_pos (by norm_num))
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨before, limit, tends, minimum, -, lower, right, -, silent, table⟩ := ends start member
  exact ⟨fun question listed => by simpa using before question listed, limit, tends, minimum,
    by rw [jointLoss_zero]; linarith, right,
    fun question unlisted candidate =>
      (silent question unlisted candidate).trans_le (min_le_left _ _),
    fun b unlisted c => table.exists_wrong (min_le_right _ _) stdAddChar_ne unlisted c⟩

/-- Widths `97` and `97` as in `two_bases_found`, weight decay `1`, the first wave, and answers that
are all too large by `1` at the start. -/
example : ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
    ∃ starts : Set (AllWeights (Fin 97) (Fin 97)), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
      ∀ start ∈ starts, (∀ question, PicksFirst start question (answer question + 1)) ∧
        ∀ᶠ step in atTop, ∀ question,
          PicksFirst ((gradientStep (jointLoss 1) rate)^[step] start) question
            (answer question) := by
  have half := re_stdAddChar_one
  have angle : (2 * Real.pi / 97) ^ 2 / 2 < 1 / 2 := by nlinarith [Real.pi_pos, Real.pi_lt_d2]
  set real := (ZMod.stdAddChar (1 : ZMod 97)).re with hreal
  have real_le : real ≤ 1 := (Complex.re_le_norm _).trans_eq (AddChar.norm_apply _ _)
  have root_high : √(97 : ℝ) < 10 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have root_low : 9 < √(97 : ℝ) := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have other_low : 9 < √(96 : ℝ) := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have power : (√97 * real) ^ (1 / 3 : ℝ) ≤ 10 := by
    calc _ ≤ (√97 * real) ^ (1 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le (by nlinarith) (by norm_num)
      _ = √97 * real := Real.rpow_one _
      _ ≤ 10 := by nlinarith
  obtain ⟨largest, largest_pos, runs⟩ := joint_descent_finds_right_answers (k := Fin 97)
    (l := Fin 97) (by simp) (wave := ZMod.stdAddChar)
    stdAddChar_ne (shift := 1) (by linarith) (decay := 1) one_pos (by
      have square : 1 / 4 < real ^ 2 := by nlinarith
      have right : 9 * (97 * (1 / 4)) < √96 * (97 * real ^ 2) := by
        have : 97 * (1 / 4) < 97 * real ^ 2 := by linarith
        exact mul_lt_mul'' other_low this (by norm_num) (by norm_num)
      linarith)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt 1 one_pos
  exact ⟨starts, starts_open, positive, fun start member =>
    ⟨(ends start member).1, (ends start member).2.1⟩⟩

/-- One denominator, one unit in each layer and weight decay `1`: the run ends knowing `a / 1 + c`
only. -/
example := joint_descent_stops_at_a_part (k := Fin 1) (l := Fin 1) (living := {1})
  (singleton_nonempty _) (by simp) (decay := 1) one_pos (decay_one_lt (singleton_nonempty 1))

end Transformer.TwoBases.SelfFound
