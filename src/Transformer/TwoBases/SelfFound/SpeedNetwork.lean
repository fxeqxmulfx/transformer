module

public import Transformer.TwoBases.SelfFound.SpeedLayer
public import Transformer.TwoBases.SelfFound.TrainingTwoBases

/-!
# Every choice of rates that fit the starts finds the two bases of `a / b + c`

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here which rates are small enough, for the training of `Main`: two layers of `97` product
units, one unit after another, each by gradient descent on the squared error on the data with a
constant rate of its own.

`two_bases_at_every_rate`: for almost every choice of the starts of all `194` units the following
holds. Every choice of `194` rates `1 / (number + 1)`, each small enough for the start of its own
unit (`RatesFit`), leads to the two bases and to the right labels. So

* every small enough choice of the rates works, and not only some;
* one rate for all units works, as soon as it fits all starts, and almost every start is fitted by
  every small enough rate (`ae_exists_floor`);
* how small is enough is said by a formula in the start of the unit alone, not in the data that it
  meets.

**The formula.** It is enough, and not shown to be needed. Let `total` be the sum of the squared
sizes of the three functions of the unit at its start, and `gap` the least difference between two of
these squared sizes. In the first layer `RatesFit` asks that `number + 1` is at least
`64 * (total + 5) ^ 2` and larger than `(total + 5) ^ 3 / gap`, in the second `96` times as much,
for `96` pairs share a quotient. For example the three squared sizes `1`, `2` and `3` are fitted by
`number ≥ 7743` in the first layer and by `number ≥ 743423` in the second.

**What is not said.** Where rates begin to fail: the numbers `64` and `5` are not the best ones, but
at a far larger rate a unit runs away none of whose functions is small (`run_doubles` of
`SpeedLarge`). So no rates that are chosen before the starts do for almost every start
(`no_rates_for_almost_every_start`). A null set of starts is left out, one for all choices of the
rates, so nothing is said about a start that is given in advance. It is not empty: whatever the
rates are, if they fit any start, they fit one that no training leads to the right answers
(`exists_blind_start` of `SpeedBlindNetwork`). The rates have the form `1 / (number + 1)`. The
numbers of steps in the last conclusion are chosen, not computed: `ae_right_from_some_step_on` of
`SpeedLateNetwork` has one number for all units, from which on every answer is right.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- Both layers trained to the end, unit after unit, by gradient descent on the squared error on the
data, each unit with its own constant rate: the first layer on the questions with `c = 0`, and then,
with the first layer frozen, the second on all questions. -/
noncomputable def descentNetwork (number : (Fin 97 → ℕ) × (Fin 97 → ℕ)) (start : ProductNetwork) :
    ProductNetwork :=
  let first := trainedOnData numeratorInput quotientLabels (descendToTheEnd number.1 start.1)
  (first, trainedOnData (firstOutput first) allLabels (descendToTheEnd number.2 start.2))

/-- The same training with finitely many steps: unit `j` of the first layer takes `stop.1 j` steps,
unit `j` of the second `stop.2 j` steps on what the first layer computes by then. -/
noncomputable def descentNetworkFor (number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ))
    (start : ProductNetwork) : ProductNetwork :=
  let first := trainedOnData numeratorInput quotientLabels (descendFor number.1 stop.1 start.1)
  (first, trainedOnData (firstOutput first) allLabels (descendFor number.2 stop.2 start.2))

/-- The rates of all units are small enough for their starts, by a condition that is not shown to be
needed. -/
structure RatesFit (number : (Fin 97 → ℕ) × (Fin 97 → ℕ)) (start : ProductNetwork) : Prop where
  /-- In the first layer, where every numerator has a channel of its own. -/
  first : ∀ j, FitsRate 1 5 (number.1 j) (start.1 j)
  /-- In the second layer, where `96` pairs share each quotient. -/
  second : ∀ unit, FitsRate 96 5 (number.2 unit) (start.2 unit)

/-- **Every choice of rates that fit the starts finds the two bases.** For almost every start and
every such choice the run of every unit converges, the first layer ends with the Dirichlet
characters, the second with the additive waves, the network reproduces the labels, and some training
of finitely many steps gives the right answer the largest score at every question. -/
theorem two_bases_at_every_rate :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      ∀ number, RatesFit number start →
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
  have one := ae_layer_by_every_rate isOrthogonal_denominator isOrthogonal_numeratorInput
    isParts_quotient sum_trace_quotientPart (margin := 5) (by norm_num) (by norm_num)
  have two := ae_layer_by_every_rate isOrthogonal_character isOrthogonal_exactOutput
    isParts_sum sum_trace_sumPart (margin := 5) (by norm_num) (by rw [ZMod.card]; norm_num)
  rw [← quotientLabels_eq] at one
  rw [← allLabels_eq] at two
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae one,
    Measure.quasiMeasurePreserving_snd.ae two] with start one two number fits
  obtain ⟨first_tends, first_found, first_near, -⟩ := one number.1 (by simpa using fits.first)
  obtain ⟨second_tends, second_found, second_near, -⟩ := two number.2 (by simpa using fits.second)
  obtain ⟨⟨character, single, count⟩, output⟩ := dirichlet_of_singleWave first_found
  obtain ⟨wave, waves, wave_count, sums⟩ := second_found
  intro network
  have frozen : firstOutput network.1 = exactOutput := output
  have layer : network.2 =
      trainedOnData exactOutput allLabels (descendToTheEnd number.2 start.2) := by
    rw [← frozen]; rfl
  have labels (question : Question) (candidate : ZMod 97) :
      network.scores question candidate = if candidate = answer question then 1 else 0 := by
    have value := congrFun (congrFun (congrFun sums question.1) question.2) candidate
    rw [ProductNetwork.scores, frozen, layer, ← allLabels, ← value]
    simp
  refine ⟨first_tends, by rw [layer, frozen]; exact second_tends,
    ⟨character, fun some => ?_, count, single⟩,
    by rw [layer]; exact waves_of_singleWave ⟨wave, waves, wave_count⟩, labels, fun late => ?_⟩
  · have found : #{j | character j = some} ≠ 0 := by
      rw [count]
      split_ifs <;> norm_num
    obtain ⟨j, hj⟩ := card_ne_zero.mp found
    exact ⟨j, by simpa using hj⟩
  · obtain ⟨firstNear, first_mem, secondNear, second_mem, inside⟩ :=
      mem_nhds_prod_iff.mp (eventually_rightFirst labels)
    obtain ⟨secondStop, second_late, all⟩ := second_near secondNear (layer ▸ second_mem) late
    rw [← frozen] at all
    obtain ⟨firstStop, first_late, good⟩ := first_near _
      ((continuous_firstOutput.continuousAt.eventually all).and first_mem) late
    have near := good.self_of_nhds
    exact ⟨(firstStop, secondStop), first_late, second_late, inside ⟨near.2, near.1⟩⟩

/-- **Almost every start is fitted by every choice of small enough rates**, with one number that is
large enough for all `194` units. -/
theorem ae_exists_floor :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer), ∃ floor : ℕ,
      ∀ number : (Fin 97 → ℕ) × (Fin 97 → ℕ), (∀ j, floor ≤ number.1 j) →
        (∀ unit, floor ≤ number.2 unit) → RatesFit number start := by
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae (ae_exists_floor_layer 1 5 97),
    Measure.quasiMeasurePreserving_snd.ae (ae_exists_floor_layer 96 5 97)] with start
      ⟨one, first⟩ ⟨two, second⟩
  exact ⟨max one two, fun number le le' =>
    ⟨fun j => first j _ ((le_max_left _ _).trans (le j)),
      fun unit => second unit _ ((le_max_right _ _).trans (le' unit))⟩⟩

end Transformer.TwoBases.SelfFound
