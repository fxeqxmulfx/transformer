module

public import Transformer.TwoBases.SelfFound.TrainingDivision

/-!
# The network for `a / b + c` and its two trainings

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the model `twoLayerScores` of `Defs` and the training of `TrainingDefs`.

* Stage one sees the questions with `c = 0` only. Their plain labels, `quotientLabels`, are the
  labels of `a / b`. Its units read the numerator from one channel for each remainder
  (`numeratorInput`).
* Its answers are frozen. They are 97 channels, one for each remainder (`firstOutput`), and stage
  two reads its first input from them. It sees all `903264` questions with their plain labels
  (`allLabels`).
* `ProductNetwork` holds the units of both layers and `ProductNetwork.scores` its scores, which are
  those of `twoLayerScores` (`scores_eq_twoLayerScores`). `ProductNetwork.RightFirst` asks that the
  right answer has the strictly largest real score at every question. It is an open condition at the
  exact labels (`eventually_rightFirst`), so a training of finite length can meet it.

No character, wave or power stands in any of these definitions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- The units of the first layer: they read a numerator and a denominator. -/
abbrev FirstLayer := Fin 97 → ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)

/-- The units of the second layer: they read the channels of the first layer and a summand. -/
abbrev SecondLayer := Fin 97 → ProductUnit (ZMod 97) (ZMod 97) (ZMod 97)

/-- The units of the two layers. -/
abbrev ProductNetwork := FirstLayer × SecondLayer

/-- The numerator, one channel for each remainder. -/
def numeratorInput (numerator channel : ZMod 97) : ℂ := if channel = numerator then 1 else 0

/-- The plain labels of the questions with `c = 0`: `1` at the right answer, `0` elsewhere. -/
def quotientLabels (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) (candidate : ZMod 97) : ℂ :=
  if candidate = answer ((numerator, denominator), 0) then 1 else 0

/-- The plain labels of all questions: `1` at the right answer, `0` elsewhere. -/
def allLabels (pair : Pair) (summand candidate : ZMod 97) : ℂ :=
  if candidate = answer (pair, summand) then 1 else 0

/-- What the first layer writes into the channel of a remainder. -/
def firstOutput (first : FirstLayer) (pair : Pair)
    (channel : ZMod 97) : ℂ :=
  ∑ j, (first j).1 pair.1 * (first j).2.1 pair.2 * (first j).2.2 channel

/-- The scores of the network: the units of the second layer read the outputs of the first. -/
def ProductNetwork.scores (network : ProductNetwork) (question : Question)
    (candidate : ZMod 97) : ℂ :=
  ∑ unit, contribution (firstOutput network.1) (network.2 unit) question.1 question.2 candidate

/-- The scores are those of the model `twoLayerScores`. -/
theorem scores_eq_twoLayerScores (network : ProductNetwork) (question : Question)
    (candidate : ZMod 97) :
    network.scores question candidate =
      twoLayerScores (fun j => (network.1 j).1) (fun j => (network.1 j).2.1)
        (fun j => (network.1 j).2.2) (fun unit => (network.2 unit).1)
        (fun unit => (network.2 unit).2.1) (fun unit => (network.2 unit).2.2) question
        candidate := rfl

/-- The right answer has the strictly largest real score at every question. -/
def ProductNetwork.RightFirst (network : ProductNetwork) : Prop :=
  ∀ question candidate, candidate ≠ answer question →
    (network.scores question candidate).re < (network.scores question (answer question)).re

lemma continuous_scores (question : Question) (candidate : ZMod 97) :
    Continuous fun network : ProductNetwork => network.scores question candidate := by
  unfold ProductNetwork.scores contribution firstOutput
  fun_prop

lemma continuous_firstOutput : Continuous firstOutput := by
  unfold firstOutput
  fun_prop

/-- The network whose units are found by the rules `first` and `second`: the first layer from the
questions with `c = 0`, and then, with the first layer frozen, the second from all questions. -/
noncomputable def trainNetwork
    (first : Fin 97 → (ZMod 97 → (ZMod 97)ˣ → ZMod 97 → ℂ) →
      ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97))
    (second : Fin 97 → (ZMod 97 → ZMod 97 → ZMod 97 → ℂ) →
      ProductUnit (ZMod 97) (ZMod 97) (ZMod 97)) : ProductNetwork :=
  let layer := trained numeratorInput quotientLabels first
  (layer, trained (firstOutput layer) allLabels second)

/-- Both layers trained to the end, unit after unit, from the given starts. -/
noncomputable def trainToTheEnd (start : ProductNetwork) : ProductNetwork :=
  trainNetwork (findLimit alternation start.1) (findLimit alternation start.2)

/-- Both layers trained for a finite time: unit `j` of the first layer for `stop.1 j` rounds, unit
`j` of the second for `stop.2 j` rounds. -/
noncomputable def trainFor (stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) (start : ProductNetwork) :
    ProductNetwork :=
  trainNetwork (findAfter alternation start.1 stop.1) (findAfter alternation start.2 stop.2)

section Tables

variable {A B D I : Type*} [DecidableEq A] [Fintype D]

omit [Fintype D] in
/-- Features with a single channel at `1` read the table at that channel. -/
lemma formData_place [Fintype A] [Fintype I] (place : D → A) (wave : I → B → ℂ)
    (part : I → Matrix A A ℂ) :
    formData (fun d i => if i = place d then 1 else 0) wave part = fun d b c =>
      formTable wave part (place d) b c := by
  funext d b c
  simp [formData]

/-- They are orthogonal and of one size when every channel is hit by as many data. -/
lemma isOrthogonal_place {place : D → A} {count : ℕ} (count_pos : 0 < count)
    (even : ∀ i, #{d | place d = i} = count) :
    IsOrthogonal (fun i d => if i = place d then (1 : ℂ) else 0) (count : ℝ) where
  mass_pos := Nat.cast_pos.mpr count_pos
  inner i j := by
    have h (d : D) : conj (if i = place d then (1 : ℂ) else 0) * (if j = place d then 1 else 0) =
        if i = j then if place d = i then 1 else 0 else 0 := by
      by_cases hi : i = place d <;> by_cases hj : j = place d <;> simp_all [eq_comm]
    simp only [h]
    split_ifs
    · rw [sum_boole, even]
      simp
    · simp

end Tables

end Transformer.TwoBases.SelfFound
