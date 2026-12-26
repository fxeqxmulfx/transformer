module

public import Transformer.TwoBases.SelfFound.SpeedNetwork

/-!
# Gradient descent on the plain labels of `a / b + c` finds the two bases

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, Dirichlet characters for the division and additive waves for the sum. In
`twoBasis_answers` (`Transformer.Grokking.FlatSpectrum.DivisionSum`) the characters stood in the
targets, and the powers of the first output were given. Here the data are the plain labels, `1` at
the right answer and `0` elsewhere. No character, wave or power stands in the model, in the labels,
in the training or in the starts. They appear in the conclusions only.

`two_bases_by_descent` is `two_bases_found` of `TrainingTwoBases` with gradient descent in place of
exact coordinate ascent. Every step moves all three functions of one unit against the gradient of
half the squared error on the data (`iterate_dataDescend`): the squared distances between the labels
and the scores of the layer built so far, summed over all data of the stage and all answers
(`dataError_leftOnData`). The rate is constant for a unit, `1 / (number + 1)`. There is no weight
decay, and no unit is rescaled. For almost every choice of the starts of all `194` units there are
rates, as small as wanted, with which

* the run of every unit converges;
* in the end every unit of the first layer has the conjugate of one Dirichlet character in `b`, a
  multiple of the same character in `a` off `a = 0`, and for the answer the conjugate of what it has
  in `a`. All `96` characters are found, the trivial one by two units and every other by one. For
  the trivial character the multiple may be `0`: one of its units may read only whether `a = 0`;
* every unit of the second layer has one additive wave in the channels that it reads, in `c` and in
  the answer, and all `97` waves are found, each by one unit;
* the network reproduces the labels of all questions;
* and some training of finitely many steps, as many as wanted, already gives the right answer the
  largest score at every one of the `903264` questions (`descent_answers_all`). There the second
  layer is trained on what the first one computes after its finitely many steps, by the gradient of
  its error on the data with these outputs, not with the exact ones.

**What is chosen by hand.**

* The split into two operations. The first layer is trained alone on the questions with `c = 0`,
  whose answers are the quotients `a / b`. Then it is frozen, and the second layer learns to add
  `c`. So the training finds the basis inside each operation, and not the split.
* The units multiply their inputs, and the weights are complex.
* The units are trained one after another, each on what the units before it left. There is no weight
  decay.
* The widths `97` and `97`. The table of every question is in the training data.

**Which rates are small enough.** Every choice of the rates works that fits the starts, and one rate
for all units does, as soon as it fits all starts: `two_bases_at_every_rate` of `SpeedNetwork`, from
which this theorem follows. `FitsRate` is the condition, a formula in the three sizes of a unit at
its start. It is enough, and a far larger rate fails when none of the functions is small. So no
rates that are chosen before the starts do for almost every start (`no_rates_for_almost_every_start`
of `SpeedLargeNetwork`).

**How many steps.** Here the stopping times exist, and nothing more is said. That one number of
steps for all units is enough, and every larger one, is `ae_right_from_some_step_on` of
`SpeedLateNetwork`. An explicit number of steps is in `right_after_enough_steps` of `SpeedSteps`. It
is counted from the step at which the unit has brought the error below that without the unit, by
four fifths of the most it can win.

**What is not said.** A null set of starts is left out, one for all choices of the rates, so nothing
is said about a start that is given in advance. It is not empty: `blindStart` of `SpeedBlindStart`
is written down with whole numbers, and no training from it gives the right answers, at any rates
and after any numbers of steps (`blindStart_never_right` of `SpeedBlindNetwork`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- **Gradient descent on the plain labels finds the two bases.** -/
theorem two_bases_by_descent :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer), ∀ floor : ℕ,
      ∃ number : (Fin 97 → ℕ) × (Fin 97 → ℕ),
        (∀ j, floor ≤ number.1 j) ∧ (∀ unit, floor ≤ number.2 unit) ∧
        let network := descentNetwork number start
        (∀ j, Tendsto (runOnData numeratorInput quotientLabels number.1 start.1 j) atTop
          (𝓝 (network.1 j))) ∧
        (∀ unit, Tendsto (runOnData (firstOutput network.1) allLabels number.2 start.2 unit) atTop
          (𝓝 (network.2 unit))) ∧
        (∃ character : Fin 97 → MulChar (ZMod 97) ℂ, Function.Surjective character ∧
          (∀ some, #{j | character j = some} = if some = 1 then 2 else 1) ∧ ∀ j,
          (∃ scale : ℂ, scale ≠ 0 ∧ ∀ b : (ZMod 97)ˣ,
            (network.1 j).2.1 b = scale * conj (character j (b : ZMod 97))) ∧
          (∃ scale : ℂ, (character j = 1 ∨ scale ≠ 0 ∧ (network.1 j).1 0 = 0) ∧
            ∀ a ≠ 0, (network.1 j).1 a = scale * character j a) ∧
          ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (network.1 j).2.2 q = scale * conj ((network.1 j).1 q)) ∧
        (∃ wave : Fin 97 ≃ AddChar (ZMod 97) ℂ, ∀ unit,
          (∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, (network.2 unit).1 x = scale * wave unit x) ∧
          (∃ scale : ℂ, scale ≠ 0 ∧ ∀ c, (network.2 unit).2.1 c = scale * wave unit c) ∧
          ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (network.2 unit).2.2 q = scale * conj (wave unit q)) ∧
        (∀ question candidate,
          network.scores question candidate = if candidate = answer question then 1 else 0) ∧
        ∀ late : ℕ, ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ),
          (∀ j, late ≤ stop.1 j) ∧ (∀ unit, late ≤ stop.2 unit) ∧
            (descentNetworkFor number stop start).RightFirst := by
  filter_upwards [two_bases_at_every_rate, ae_exists_floor] with start found ⟨least, fits⟩ floor
  exact ⟨(fun _ => max floor least, fun _ => max floor least), fun _ => le_max_left _ _,
    fun _ => le_max_left _ _,
    found _ (fits _ (fun _ => le_max_right _ _) fun _ => le_max_right _ _)⟩

/-- **Finitely many steps of gradient descent answer all `903264` questions.** For almost every
choice of the starts there are rates, as small as wanted, and numbers of steps, as large as wanted,
with which the right answer has the strictly largest score at every question. -/
theorem descent_answers_all :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer), ∀ floor : ℕ,
      ∃ number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ),
        (∀ j, floor ≤ number.1 j ∧ floor ≤ stop.1 j) ∧
        (∀ unit, floor ≤ number.2 unit ∧ floor ≤ stop.2 unit) ∧
        {question | ∀ candidate, candidate ≠ answer question →
          ((descentNetworkFor number stop start).scores question candidate).re <
            ((descentNetworkFor number stop start).scores question (answer question)).re}.ncard =
          903264 := by
  filter_upwards [two_bases_by_descent] with start found floor
  obtain ⟨number, first_small, second_small, -, -, -, -, -, finite⟩ := found floor
  obtain ⟨stop, first_late, second_late, right⟩ := finite floor
  refine ⟨number, stop, fun j => ⟨first_small j, first_late j⟩,
    fun unit => ⟨second_small unit, second_late unit⟩, ?_⟩
  rw [← card_question, ← Nat.card_eq_fintype_card, ← Set.eq_univ_iff_ncard,
    Set.eq_univ_iff_forall]
  exact right

/-- **Such starts exist**, for the measure on the starts is not zero. -/
theorem exists_start_descent : ∃ start, ∃ number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ),
    (descentNetworkFor number stop start).RightFirst := by
  have positive : (ae ((volume : Measure FirstLayer).prod (volume : Measure SecondLayer))).NeBot :=
    ae_neBot_of_entries volume_unit_ne_zero volume_unit_ne_zero 97
  obtain ⟨start, found⟩ := two_bases_by_descent.exists
  obtain ⟨number, -, -, -, -, -, -, -, finite⟩ := found 0
  obtain ⟨stop, -, -, right⟩ := finite 0
  exact ⟨start, number, stop, right⟩

end Transformer.TwoBases.SelfFound
