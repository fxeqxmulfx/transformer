module

public import Transformer.TwoBases.SelfFound.TrainingStages

/-!
# A network that finds the two bases of `a / b + c` by itself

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
  questions (`finite_training_answers_all`). How long is enough depends on the starts, and no bound
  is given.

**What is still chosen by hand.** The units multiply their inputs, and the weights are complex. The
units are trained one after another, each on what the units before it left, and each gets its best
scale before the next one starts. A round sets the three functions of a unit in turn to the best
ones of size `1` (`TrainingBest`); it is not a small step of gradient descent. The first layer is
trained before the second, on the questions with `c = 0`, and frozen; its `97` channels have the
meaning of the remainders, for their labels are the answers. Every question is in the training data,
so nothing is said of hidden questions. The widths, `97` and `97`, are the numbers of dimensions of
the two tables of labels.

**Gradient descent.** For one unit on the full table of labels of a group the branch `tb-dynamics`
proves that gradient descent with small steps ends with one character. If the same holds on every
residual, a whole layer trained unit after unit finds its characters (`ae_layer_of_small_rates` in
`TrainingRates`, with the rules of `TrainingDescent`); on residuals it is not proved here.

**All units at once.** Then gradient descent with weight decay converges to a critical point, from
almost every start to one that is not a strict saddle (`joint_descent_converges` in
`TrainingJoint`). Whether such a point has a single character in every unit is open.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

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
  have firstAll := Measure.quasiMeasurePreserving_fst (μ := (volume : Measure FirstLayer))
    (ν := (volume : Measure SecondLayer)) |>.ae ae_first_finds_dirichlet
  have secondAll := Measure.quasiMeasurePreserving_snd (μ := (volume : Measure FirstLayer))
    (ν := (volume : Measure SecondLayer)) |>.ae ae_second_finds_waves
  filter_upwards [firstAll, secondAll] with start hfirst hsecond
  obtain ⟨firstStop, ⟨character, single, count⟩, exact⟩ := hfirst
  have output : firstOutput (trainToTheEnd start).1 = exactOutput := exact
  have layer : (trainToTheEnd start).2 =
      trained exactOutput allLabels (findLimit alternation start.2) := by
    rw [← output]; rfl
  obtain ⟨secondStop, waves, fits⟩ := hsecond
  have labels (question : Question) (candidate : ZMod 97) :
      (trainToTheEnd start).scores question candidate =
        if candidate = answer question then 1 else 0 := by
    have h := congrFun (congrFun (congrFun fits question.1) question.2) candidate
    rw [ProductNetwork.scores, output, layer, ← allLabels, ← h]
    simp
  intro network
  refine ⟨fun j => ⟨_, (firstStop j).tends⟩, fun unit => ?_,
    ⟨character, fun some => ?_, count, single⟩, ?_, labels, fun floor => ?_⟩
  · have h := (secondStop unit).tends
    rw [← output] at h
    exact ⟨_, h⟩
  · have h : #{j | character j = some} ≠ 0 := by
      rw [count]
      split_ifs <;> norm_num
    obtain ⟨j, hj⟩ := card_ne_zero.mp h
    exact ⟨j, by simpa using hj⟩
  · rw [layer]
    exact waves
  · refine exists_trainFor firstStop ?_ (eventually_rightFirst labels) floor
    rw [output]
    exact secondStop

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

end Transformer.TwoBases.SelfFound
