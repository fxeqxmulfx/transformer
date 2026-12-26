module

public import Transformer.TwoBases.SelfFound.JointEnds
public import Transformer.TwoBases.SelfFound.JointWrong
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Both layers at once: right answers without the characters, and ends that know a part

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. Here all units of both layers are trained at once, by gradient descent with weight decay on
the squared error against the labels of all questions (`jointLoss`), and nothing tells the network
to divide first.

* `joint_descent_finds_right_answers`: for an open set of starts of positive volume, at which every
  one of the `903264` answers is wrong, the run ends with all of them right. No unit of the first
  layer has a Dirichlet character at the end: the division is a table of the `96` denominators.
* `joint_descent_stops_at_a_part`: for every nonempty set of denominators there are such runs that
  end in a local minimum which answers right for these denominators and wrong, for some `a`,
  for every other one.

So two claims are false for this training, at every width with room for the table and every small
weight decay: that almost every run which does not lose all its weights ends with the two bases, and
that almost every such run ends with all answers right.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **Both layers at once: from no right answer to all of them, without the characters.** At any
widths of at least `96` and `1`, for an additive wave that is not constant, a `shift` at which its
real part is positive, a weight decay below the explicit bound `decay_lt` and every small constant
rate there is an open set of starts of positive volume with these properties.

* At the start the network answers `a / b + c + shift` to every question. For `shift ≠ 0` every
  answer is wrong.
* Gradient descent on all weights of both layers converges to a local minimum of the loss, and from
  some step on the network answers each of the `903264` questions right, for ever.
* At the end no unit of the first layer has a Dirichlet character. Each living one answers to one
  denominator (`joint_descent_learns_a_table`).

**What it does not say.** These starts are near networks with the right parts and a wrong phase. The
theorem gives no lower bound for their probability, and none for the rate or the number of steps. It
does not say what a run from a usual random start does. All questions are in the training data. -/
theorem joint_descent_finds_right_answers (width : 96 ≤ Fintype.card k) [Nonempty l]
    {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {shift : ZMod 97}
    (forward : 0 < (wave shift).re) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : 6 * decay * (√97 * (wave shift).re) ^ (1 / 3 : ℝ) <
      √96 * (97 * (wave shift).re ^ 2)) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, (∀ question, PicksFirst start question (answer question + shift)) ∧
        (∀ᶠ step in atTop, ∀ question,
          PicksFirst ((gradientStep (jointLoss decay) rate)^[step] start) question
            (answer question)) ∧
        ∃ limit, Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          (∀ question, PicksFirst limit question (answer question)) ∧
          ∀ (j : k) (character : MulChar (ZMod 97) ℂ) (scale : ℂ), scale ≠ 0 →
            ¬ ∀ b : (ZMod 97)ˣ, denominators limit j b = scale * character (b : ZMod 97) := by
  obtain ⟨living, listed, card⟩ : ∃ living : Finset (ZMod 97)ˣ, (∀ b, b ∈ living) ∧
      living.card = 96 := ⟨univ, by simp, by rw [card_univ, card_nonzero]⟩
  obtain ⟨largest, largest_pos, runs⟩ := joint_descent_learns_a_table (k := k) (l := l)
    (living := living) ⟨1, listed 1⟩ (by rwa [card]) wave_ne forward decay_pos
    (by rw [card]; exact_mod_cast decay_lt)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt 1 one_pos
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨wrong, limit, tends, minimum, -, right, -, table⟩ := ends start member
  have right_all (question : Question) := right question (listed _)
  exact ⟨fun question => wrong question (listed _),
    tends.eventually (eventually_all.mpr fun question =>
      eventually_picksFirst (right_all question)),
    limit, tends, minimum, right_all,
    fun j character scale scale_ne => table.no_character le_rfl j character scale_ne⟩

/-- **Both layers at once: ends that know a part of the division.** For every nonempty set `living`
of denominators, at any widths with room for it, for a small weight decay and every small rate there
is an open set of starts of positive volume from which the run converges to a local minimum of the
loss, below the loss of the network without weights, with these answers.

* Every question with a denominator in `living` is answered right.
* For every denominator `b` that is not in `living`, and every `c`, some question `a / b + c` is
  answered wrong: its right answer does not have the strictly largest score. All its scores are
  below `tolerance`, where the label asks for `1` at the right one.

So for every set that is not whole such a run has learned something and never learns the rest. More
units do not help: the widths may be as large as wanted, and the weights of the units that the table
does not use go to `0` (`joint_descent_learns_a_table`).

**What it does not say.** As in `joint_descent_learns_a_table`, the starts are near the networks in
which the runs end. -/
theorem joint_descent_stops_at_a_part {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (width : living.card ≤ Fintype.card k) [Nonempty l] {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : 6 * decay * √97 ^ (1 / 3 : ℝ) < √living.card * 97) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit,
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          jointLoss decay limit < jointLoss decay (0 : AllWeights k l) ∧
          (∀ question, question.1.2 ∈ living → PicksFirst limit question (answer question)) ∧
          (∀ question, question.1.2 ∉ living → ∀ candidate,
            ‖jointScores limit question candidate‖ < tolerance) ∧
          ∀ b ∉ living, ∀ c, ∃ a, ¬ PicksFirst limit ((a, b), c) (answer ((a, b), c)) := by
  obtain ⟨largest, largest_pos, runs⟩ := joint_descent_learns_a_table (k := k) (l := l) nonempty
    width stdAddChar_ne (shift := 0) (by simp) decay_pos (by simpa using decay_lt)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (min tolerance (1 / 400)) (lt_min tolerance_pos (by norm_num))
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨-, limit, tends, minimum, lower, right, silent, table⟩ := ends start member
  exact ⟨limit, tends, minimum, lower, right,
    fun question unlisted candidate =>
      (silent question unlisted candidate).trans_le (min_le_left _ _),
    fun b unlisted c => table.exists_wrong (min_le_right _ _) stdAddChar_ne unlisted c⟩

/-- The real part of the first wave at `1` is more than a half. -/
lemma half_lt_re_stdAddChar_one : 1 / 2 < (ZMod.stdAddChar (1 : ZMod 97)).re := by
  have value : ZMod.stdAddChar (1 : ZMod 97) = Complex.exp (((2 * Real.pi / 97 : ℝ) : ℂ) *
      Complex.I) := by
    have h := ZMod.stdAddChar_coe (N := 97) 1
    rw [Int.cast_one] at h
    rw [h]
    congr 1
    push_cast
    ring
  rw [value, Complex.exp_ofReal_mul_I_re]
  have cosine := Real.one_sub_sq_div_two_le_cos (x := 2 * Real.pi / 97)
  have small : 2 * Real.pi / 97 ≤ 1 / 10 := by linarith [Real.pi_lt_d2]
  nlinarith [Real.pi_pos, div_pos (mul_pos two_pos Real.pi_pos) (by norm_num : (0 : ℝ) < 97)]

/-- Widths `97` and `97` as in `two_bases_found`, weight decay `1`, the first wave, and answers that
are all too large by `1` at the start. -/
example : ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
    ∃ starts : Set (AllWeights (Fin 97) (Fin 97)), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
      ∀ start ∈ starts, (∀ question, PicksFirst start question (answer question + 1)) ∧
        ∀ᶠ step in atTop, ∀ question,
          PicksFirst ((gradientStep (jointLoss 1) rate)^[step] start) question
            (answer question) := by
  have half := half_lt_re_stdAddChar_one
  set real := (ZMod.stdAddChar (1 : ZMod 97)).re with hreal
  have real_le : real ≤ 1 := (Complex.re_le_norm _).trans_eq (AddChar.norm_apply _ _)
  have root_low : 9 < √(97 : ℝ) := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have root_high : √(97 : ℝ) < 10 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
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
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
  exact ⟨starts, starts_open, positive, fun start member =>
    ⟨(ends start member).1, (ends start member).2.1⟩⟩

/-- One denominator, one unit in each layer and weight decay `1`: the run ends knowing `a / 1 + c`
only. -/
example := joint_descent_stops_at_a_part (k := Fin 1) (l := Fin 1) (living := {1})
  (singleton_nonempty _) (by simp) (decay := 1) one_pos (by
    have root_high : √(97 : ℝ) < 10 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
    have root_low : 1 ≤ √(97 : ℝ) := by rw [Real.one_le_sqrt]; norm_num
    have power : √(97 : ℝ) ^ (1 / 3 : ℝ) ≤ √97 := by
      calc _ ≤ √(97 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le root_low (by norm_num)
        _ = _ := Real.rpow_one _
    simp only [card_singleton, Nat.cast_one, Real.sqrt_one]
    linarith)

end Transformer.TwoBases.SelfFound
