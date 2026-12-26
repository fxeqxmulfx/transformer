module

public import Transformer.TwoBases.SelfFound.SpeedLateLayer
public import Transformer.TwoBases.SelfFound.SpeedSteps

/-!
# One number of steps for all units, from which on every answer is right

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

`right_after_enough_steps` counts the steps from the crossing of each unit on and leaves open
whether the units cross. `ae_enough_steps` closes this gap for almost every start and all rates that
fit it: every unit crosses, after a number of steps that does not depend on how long the units are
trained. So there is a number `enough` such that every training in which all `194` units take the
same number of steps, `enough` or more, gives the right answer the largest score at all `903264`
questions (`ae_right_from_some_step_on`).

This is more than `two_bases_at_every_rate` says of finitely many steps. There the numbers of steps
are chosen for each unit after those of the units behind it, and it is not said whether a longer
training keeps the answers right.

**What is not said.** How large `enough` is. The part after the crossings is written down in
`EnoughForBoth`, the crossings are not. The number has to depend on the start, and no
formula that is continuous in the start gives it, at rates of `1 / 100000001` or less
(`no_continuous_number_of_steps` of `SpeedBlindNetwork`). Nothing is said about units that take
different numbers of steps, beyond `right_after_enough_steps`. And a null set of starts is left out.
It is not empty (`blindStart_never_right`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- The training in which all units of both layers take the same number of steps. -/
def sameSteps (step : ℕ) : (Fin 97 → ℕ) × (Fin 97 → ℕ) := (fun _ => step, fun _ => step)

/-- A number of steps is large enough for a layer when it is large. -/
lemma eventually_enough {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] {width : ℕ}
    {gain : ℝ} (gain_pos : 0 < gain) (total : ℝ) (number crossing : Fin width → ℕ)
    (start : Fin width → ProductUnit A B C) : ∀ᶠ step : ℕ in atTop, ∀ j,
      600 * (totalSize (start j) + 5) * (total + 5) * (number j + 1) ≤
        gain * ((step : ℝ) - (crossing j : ℝ)) := by
  refine eventually_all.mpr fun j => ?_
  have large : Tendsto (fun step : ℕ => gain * ((step : ℝ) - (crossing j : ℝ))) atTop atTop :=
    (tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop).const_mul_atTop gain_pos
  exact large.eventually_ge_atTop _

/-- **Every unit crosses.** For almost every start and all rates that fit it, one crossing for each
unit and one number of steps satisfy the condition of `right_after_enough_steps`, and so does every
larger number of steps with the same crossings. -/
theorem ae_enough_steps :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      ∀ number, RatesFit number start → ∃ total crossing, ∃ enough : ℕ, ∀ step ≥ enough,
        EnoughForBoth total number crossing (sameSteps step) start := by
  have one := ae_layer_by_every_rate isOrthogonal_denominator isOrthogonal_numeratorInput
    isParts_quotient sum_trace_quotientPart (margin := 5) (by norm_num) (by norm_num)
  have two := ae_layer_by_every_rate isOrthogonal_character isOrthogonal_exactOutput
    isParts_sum sum_trace_sumPart (margin := 5) (by norm_num) (by rw [ZMod.card]; norm_num)
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae one,
    Measure.quasiMeasurePreserving_snd.ae two] with start one two number fits
  obtain ⟨first_tends, -, -, first_single⟩ := one number.1 (by simpa using fits.first)
  obtain ⟨second_tends, -, -, second_single⟩ := two number.2 (by simpa using fits.second)
  obtain ⟨⟨first_crossing, first_crossed⟩, left⟩ :=
    layer_late (other := fun _ => numeratorInput) (gap := fun _ => 0) ⟨first_tends, first_single⟩
      isParts_quotient isOrthogonal_denominator isOrthogonal_numeratorInput layerNumbers_first
      sum_trace_quotientPart (fun j => by simpa using (fits.first j).small)
      (Eventually.of_forall fun _ => by rw [sub_self]; simp [featureSize]) (by simp)
  rw [← quotientLabels_eq] at first_crossed left
  set written := fun step : ℕ =>
    firstOutput (descentNetworkFor number (sameSteps step) start).1 with written_eq
  obtain ⟨⟨second_crossing, second_crossed⟩, -⟩ :=
    layer_late (other := written) (mass := 97)
      (gap := fun step => ‖tensorOf (leftAfter (fun _ => numeratorInput) quotientLabels number.1
        start.1 (Fin.last 97) step)‖) ⟨second_tends, second_single⟩ isParts_sum
      (by simpa only [ZMod.card, Nat.cast_ofNat] using isOrthogonal_character (G := ZMod 97))
      isOrthogonal_exactOutput layerNumbers_second sum_trace_sumPart
      (fun unit => by simpa using (fits.second unit).small)
      (Eventually.of_forall fun step => (featureSize_firstOutput _).le) left
  rw [← allLabels_eq] at second_crossed
  set total := ∑ j, totalSize (start.1 j) + ∑ unit, totalSize (start.2 unit)
  have first_nonneg : 0 ≤ ∑ j, totalSize (start.1 j) := sum_nonneg fun _ _ => totalSize_nonneg _
  have second_nonneg : 0 ≤ ∑ unit, totalSize (start.2 unit) :=
    sum_nonneg fun _ _ => totalSize_nonneg _
  have first_le (j : Fin 97) : totalSize (start.1 j) ≤ total :=
    (single_le_sum (f := fun j => totalSize (start.1 j)) (fun _ _ => totalSize_nonneg _)
      (mem_univ j)).trans (le_add_of_nonneg_right second_nonneg)
  have second_le (unit : Fin 97) : totalSize (start.2 unit) ≤ total :=
    (single_le_sum (f := fun unit => totalSize (start.2 unit)) (fun _ _ => totalSize_nonneg _)
      (mem_univ unit)).trans (le_add_of_nonneg_left first_nonneg)
  obtain ⟨enough, all⟩ := eventually_atTop.mp ((first_crossed.and second_crossed).and
    ((eventually_enough one_pos total number.1 first_crossing start.1).and
      (eventually_enough (show (0 : ℝ) < 96 by norm_num) total number.2 second_crossing start.2)))
  refine ⟨total, (first_crossing, second_crossing), enough, fun step le => ?_⟩
  obtain ⟨⟨first, second⟩, first_enough, second_enough⟩ := all step le
  refine ⟨⟨first_le, fun j => (fits.first j).small, fun j => ?_, first_enough⟩,
    ⟨second_le, fun unit => (fits.second unit).small, fun unit => ?_, second_enough⟩⟩
  · have h := first j
    rw [Nat.cast_one] at h
    exact h
  · have h := second unit
    rw [Nat.cast_ofNat] at h
    exact h

/-- **From some number of steps on every answer is right.** For almost every start and all rates
that fit it there is a number such that every training in which all `194` units take the same number
of steps, this one or a larger one, gives the right answer the strictly largest score at all
`903264` questions. The number depends on the start and on the rates, and is not written down. -/
theorem ae_right_from_some_step_on :
    ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      ∀ number, RatesFit number start → ∃ enough : ℕ, ∀ step ≥ enough,
        (descentNetworkFor number (sameSteps step) start).RightFirst := by
  filter_upwards [ae_enough_steps] with start all number fits
  obtain ⟨_, _, enough, good⟩ := all number fits
  exact ⟨enough, fun step le => right_after_enough_steps (good step le)⟩

/-- The condition of `right_after_enough_steps` is satisfied by some training. -/
example : ∃ total number crossing stop start, EnoughForBoth total number crossing stop start := by
  have positive : (ae ((volume : Measure FirstLayer).prod (volume : Measure SecondLayer))).NeBot :=
    ae_neBot_of_entries volume_unit_ne_zero volume_unit_ne_zero 97
  obtain ⟨start, all, floor, fits⟩ := (ae_enough_steps.and ae_exists_floor).exists
  obtain ⟨total, crossing, enough, good⟩ :=
    all (fun _ => floor, fun _ => floor) (fits _ (fun _ => le_rfl) fun _ => le_rfl)
  exact ⟨total, _, crossing, _, start, good enough le_rfl⟩

end Transformer.TwoBases.SelfFound
