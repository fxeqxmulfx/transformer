module

public import Transformer.TwoBases.SelfFound.TrainingStages

/-!
# Two layers, trained in two stages on plain labels, find the two bases of `a / b + c`

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, Dirichlet characters for the division and additive waves for the sum. In
`twoBasis_answers` (`Transformer.Grokking.FlatSpectrum.DivisionSum`) the characters stood in the
targets, and the powers of the first output were given. Here the data are the plain labels, `1` at
the right answer and `0` elsewhere. No character, wave or power stands in the model, in the labels,
in the training or in the starts. They appear in the conclusions only.

`two_bases_found` holds for almost every choice of the starts of all `194` units.

* The run of every unit converges.
* In the end every unit of the first layer has the conjugate of one Dirichlet character in `b`, the
  same character in `a`, and for the answer the conjugate of what it has in `a`. All `96` characters
  are found. The numerator `0` stands outside the group. It takes a second unit with the trivial
  character, and only these two units are free at `a = 0`.
* Every unit of the second layer has one additive wave, in the channels that it reads, in `c` and
  in the answer. All `97` waves are found, each by one unit.
* The two layers together reproduce the labels of all questions.
* The limits are not needed. There are stopping times, as late as wanted, with which the training
  has finite length and the right answer has the largest score at every one of the `903264`
  questions (`finite_training_answers_all`). They depend on the starts, and no bound is given. That
  every longer training does as well is not claimed: the times are chosen from the last unit to the
  first.

**The split into two operations is given, not found.** The network is told to compute `a / b` first.
The first layer is trained alone, on the questions with `c = 0`, whose answers are the quotients
`a / b`; its `97` channels stand for the remainders because its labels do. It is never trained
through the second layer. Then it is frozen, and the second layer learns to add `c` to its output.
So nothing here says that a network would split `a / b + c` in this way by itself. What the training
finds is the basis inside each of the two operations.

**What else is chosen by hand.** The units multiply their inputs, and the weights are complex. The
units are trained one after another, each on what the units before it left, and each gets its best
scale before the next one starts. A round sets the three functions of a unit in turn to the best
ones of size `1` (`TrainingBest`); it is not a small step of gradient descent, for which see below.
Every question is in the training data, so nothing is said of hidden questions. The widths, `97` and
`97`, are the numbers of dimensions of the two tables of labels.

**Gradient descent.** `two_bases_by_descent` in `Main` is the same theorem for a training by small
steps of gradient descent on the squared error on the data, with a constant rate for each unit and
without rescaling.

**All units at once.** Then gradient descent with weight decay and a small enough rate, how small
depends on the loss at the start, converges to a critical point, from almost every start to one that
is not a strict saddle (`joint_descent_converges` in `TrainingJoint`). One such point is the network
without weights, and a whole ball of starts ends in it (`joint_descent_empties` in
`TrainingJointEmpty`), so there not almost every start finds the two bases. The other limits need
not have a single character in every unit either: `joint_descent_finds_right_answers` in `JointMain`
has an open set of starts whose runs end with all answers right and a table of the denominators.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- For almost every choice of the starts every unit of both layers can stop after a finite time. -/
lemma ae_canStop : ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
    (∀ j, CanStop numeratorInput quotientLabels alternation start.1 j) ∧
      ∀ unit, CanStop (firstOutput (trainToTheEnd start).1) allLabels alternation start.2 unit := by
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae ae_first_finds_dirichlet,
    Measure.quasiMeasurePreserving_snd.ae ae_second_finds_waves] with start first second
  have output : firstOutput (trainToTheEnd start).1 = exactOutput := first.2.2
  exact ⟨first.1, output ▸ second.1⟩

/-- For almost every choice of the starts the trained network reproduces the labels. -/
lemma ae_scores : ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
    ∀ question candidate, (trainToTheEnd start).scores question candidate =
      if candidate = answer question then 1 else 0 := by
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae ae_first_finds_dirichlet,
    Measure.quasiMeasurePreserving_snd.ae ae_second_finds_waves] with start first second question
    candidate
  have output : firstOutput (trainToTheEnd start).1 = exactOutput := first.2.2
  have layer : (trainToTheEnd start).2 =
      trained exactOutput allLabels (findLimit alternation start.2) := by
    rw [← output]; rfl
  have fits := congrFun (congrFun (congrFun second.2.2 question.1) question.2) candidate
  rw [ProductNetwork.scores, output, layer, ← allLabels, ← fits]
  simp

/-- **A network near one that reproduces the labels answers every question right.** -/
lemma eventually_rightFirst {network : ProductNetwork}
    (fits : ∀ question candidate,
      network.scores question candidate = if candidate = answer question then 1 else 0) :
    ∀ᶠ other in 𝓝 network, other.RightFirst := by
  refine eventually_all.mpr fun question => eventually_all.mpr fun candidate => ?_
  by_cases h : candidate = answer question
  · exact Eventually.of_forall fun _ wrong => absurd h wrong
  · have gap : (network.scores question candidate).re <
        (network.scores question (answer question)).re := by
      rw [fits, fits, ite_eq_right h, ite_eq_left rfl]
      norm_num
    filter_upwards [((Complex.continuous_re.comp (continuous_scores question candidate)).tendsto
      network).eventually_lt ((Complex.continuous_re.comp
        (continuous_scores question (answer question))).tendsto network) gap] with other hother _
      using hother

example : ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
    ∀ᶠ other in 𝓝 (trainToTheEnd start), other.RightFirst :=
  ae_scores.mono fun _ fits => eventually_rightFirst fits

/-- **Training of finite length comes as near to the limit as wanted.** -/
lemma exists_trainFor {start : ProductNetwork}
    (first : ∀ j, CanStop numeratorInput quotientLabels alternation start.1 j)
    (second : ∀ unit, CanStop (firstOutput (trainToTheEnd start).1) allLabels alternation start.2
      unit) {near : Set ProductNetwork} (near_mem : near ∈ 𝓝 (trainToTheEnd start)) (floor : ℕ) :
    ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ), (∀ j, floor ≤ stop.1 j) ∧ (∀ j, floor ≤ stop.2 j) ∧
      trainFor stop start ∈ near := by
  obtain ⟨firstNear, first_mem, secondNear, second_mem, inside⟩ := mem_nhds_prod_iff.mp near_mem
  obtain ⟨secondStop, second_late, all⟩ := exists_stop second second_mem floor
  have both := (continuous_firstOutput.continuousAt.eventually all).and first_mem
  obtain ⟨firstStop, first_late, good⟩ := exists_stop first both floor
  have h := good.self_of_nhds
  exact ⟨(firstStop, secondStop), first_late, second_late, inside ⟨h.2, h.1⟩⟩

example : ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
    ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ), (∀ j, 5 ≤ stop.1 j) ∧ (∀ j, 5 ≤ stop.2 j) ∧
      trainFor stop start ∈ Set.univ :=
  ae_canStop.mono fun _ canStop => exists_trainFor canStop.1 canStop.2 univ_mem 5

/-- **The two bases are found, not given.** -/
theorem two_bases_found :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      let network := trainToTheEnd start
      (∀ j, ∃ limit, Tendsto (alternation
        (meets numeratorInput quotientLabels alternation start.1 j) (start.1 j)) atTop (𝓝 limit)) ∧
      (∀ unit, ∃ limit, Tendsto (alternation
        (meets (firstOutput network.1) allLabels alternation start.2 unit) (start.2 unit)) atTop
          (𝓝 limit)) ∧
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
      ∀ floor, ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ), (∀ j, floor ≤ stop.1 j) ∧
        (∀ j, floor ≤ stop.2 j) ∧ (trainFor stop start).RightFirst := by
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae ae_first_finds_dirichlet,
    Measure.quasiMeasurePreserving_snd.ae ae_second_finds_waves, ae_canStop, ae_scores] with start
    first second canStop labels network
  obtain ⟨-, ⟨character, single, count⟩, output⟩ := first
  have layer : network.2 = trained exactOutput allLabels (findLimit alternation start.2) := by
    rw [← output]; rfl
  refine ⟨fun j => ⟨_, (canStop.1 j).tends⟩, fun unit => ⟨_, (canStop.2 unit).tends⟩,
    ⟨character, fun some => ?_, count, single⟩, by rw [layer]; exact second.2.1, labels,
    exists_trainFor canStop.1 canStop.2 (eventually_rightFirst labels)⟩
  have found : #{j | character j = some} ≠ 0 := by
    rw [count]
    split_ifs <;> norm_num
  obtain ⟨j, hj⟩ := card_ne_zero.mp found
  exact ⟨j, by simpa using hj⟩

/-- **A training of finite length answers all `903264` questions.** For almost every choice of the
starts there are stopping times, as late as wanted, with which the number of questions whose right
answer has the strictly largest score is `903264`, the number of all questions
(`card_question`). -/
theorem finite_training_answers_all :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer), ∀ floor,
      ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ),
      (∀ j, floor ≤ stop.1 j) ∧ (∀ j, floor ≤ stop.2 j) ∧
      {question | ∀ candidate, candidate ≠ answer question →
        ((trainFor stop start).scores question candidate).re <
          ((trainFor stop start).scores question (answer question)).re}.ncard = 903264 := by
  filter_upwards [two_bases_found] with start h floor
  obtain ⟨stop, first, second, right⟩ := h.2.2.2.2.2 floor
  refine ⟨stop, first, second, ?_⟩
  rw [← card_question, ← Nat.card_eq_fintype_card, ← Set.eq_univ_iff_ncard,
    Set.eq_univ_iff_forall]
  exact right

/-- **Such starts exist**, for the measure on the starts is not zero. -/
theorem exists_start_rightFirst : ∃ start, ∀ floor, ∃ stop : (Fin 97 → ℕ) × (Fin 97 → ℕ),
    (∀ j, floor ≤ stop.1 j) ∧ (∀ j, floor ≤ stop.2 j) ∧ (trainFor stop start).RightFirst :=
  have : (ae ((volume : Measure FirstLayer).prod (volume : Measure SecondLayer))).NeBot :=
    ae_neBot_of_entries volume_unit_ne_zero volume_unit_ne_zero 97
  (two_bases_found.mono fun _ found => found.2.2.2.2.2).exists

end Transformer.TwoBases.SelfFound
