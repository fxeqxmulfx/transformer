module

public import Mathlib.MeasureTheory.Constructions.Polish.StronglyMeasurable
public import Transformer.TwoBases.SelfFound.TrainingDefs

/-!
# The training is measurable in the starts

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

`TrainingStarts` goes from almost every start of one unit to almost every choice of the starts of
all units. The facts about measure that this needs stand here, and one more.

* `ae_of_forall_ae_update`: a measurable property of a tuple holds almost everywhere when it holds
  after almost every change of one entry.
* `ae_neBot_of_entries`: the measure on the starts is not zero, so what holds for almost every start
  holds for some start.
* `measurable_leftover`: what the units of a layer leave, each trained to the end, is a measurable
  function of all starts, as long as the rule that trains one unit is measurable.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate

section Fubini

variable {E : Type*} [MeasureSpace E] [SigmaFinite (volume : Measure E)] [Nonempty E] {width : ℕ}

/-- A measurable property holds for almost every tuple when it holds after almost every change of
one entry. -/
theorem ae_of_forall_ae_update {good : Set (Fin width → E)} (measurable : MeasurableSet good)
    (place : Fin width)
    (h : ∀ start : Fin width → E, ∀ᵐ entry : E, Function.update start place entry ∈ good) :
    ∀ᵐ start : Fin width → E, start ∈ good := by
  obtain _ | previous := width
  · exact place.elim0
  let split := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (previous + 1) => E) place
  have preimage : MeasurableSet {pair : E × (Fin previous → E) | split.symm pair ∈ good} :=
    split.symm.measurable measurable
  have all : ∀ᵐ pair : E × (Fin previous → E), split.symm pair ∈ good := by
    rw [Measure.volume_eq_prod, Measure.ae_prod_iff_ae_ae preimage, Measure.ae_ae_comm preimage]
    refine Eventually.of_forall fun rest => ?_
    obtain ⟨entry⟩ := ‹Nonempty E›
    filter_upwards [h (Fin.insertNth place entry rest)] with other hother
    rwa [Fin.update_insertNth] at hother
  have back := (volume_preserving_piFinSuccAbove (fun _ : Fin (previous + 1) => E) place
    ).quasiMeasurePreserving.ae all
  filter_upwards [back] with start hstart
  simpa [split] using hstart

/-- Almost every pair of numbers has a first entry that is not `0`. -/
example : ∀ᵐ start : Fin 2 → ℝ, start ∈ {start : Fin 2 → ℝ | start 0 ≠ 0} :=
  ae_of_forall_ae_update (isOpen_ne_fun (continuous_apply 0) continuous_const).measurableSet 0
    fun start => by simpa using Measure.ae_ne volume (0 : ℝ)

/-- The measure on pairs of tuples is not zero when the measures on the entries are not, so what
holds for almost every pair holds for some pair. -/
lemma ae_neBot_of_entries {E F : Type*} [MeasureSpace E] [SigmaFinite (volume : Measure E)]
    [MeasureSpace F] [SigmaFinite (volume : Measure F)]
    (first_ne : (volume : Measure E) Set.univ ≠ 0) (second_ne : (volume : Measure F) Set.univ ≠ 0)
    (width : ℕ) : (ae ((volume : Measure (Fin width → E)).prod
      (volume : Measure (Fin width → F)))).NeBot := by
  refine ae_neBot.mpr fun zero => ?_
  have total := Measure.prod_prod (μ := (volume : Measure (Fin width → E)))
    (ν := (volume : Measure (Fin width → F))) (Set.univ.pi fun _ => Set.univ)
    (Set.univ.pi fun _ => Set.univ)
  rw [zero, volume_pi_pi, volume_pi_pi] at total
  exact mul_ne_zero (prod_ne_zero_iff.mpr fun _ _ => first_ne)
    (prod_ne_zero_iff.mpr fun _ _ => second_ne) (total.symm.trans (by simp))

/-- The measure on the starts of one unit is not zero. -/
lemma volume_unit_ne_zero {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] :
    (volume : Measure (ProductUnit A B C)) Set.univ ≠ 0 := by
  have pair : (volume : Measure ((B → ℂ) × (C → ℂ))).IsOpenPosMeasure := by
    rw [Measure.volume_eq_prod]
    infer_instance
  have unit : (volume : Measure (ProductUnit A B C)).IsOpenPosMeasure := by
    rw [Measure.volume_eq_prod]
    infer_instance
  exact isOpen_univ.measure_ne_zero _ Set.univ_nonempty

example : (ae ((volume : Measure (Fin 3 → ProductUnit (Fin 2) (Fin 2) (Fin 2))).prod
    (volume : Measure (Fin 3 → ProductUnit (Fin 2) (Fin 2) (Fin 2))))).NeBot :=
  ae_neBot_of_entries volume_unit_ne_zero volume_unit_ne_zero 3

end Fubini

section Measurable

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

omit [Fintype A] [Fintype B] [Fintype C] in
lemma measurable_seen (features : D → A → ℂ) :
    Measurable (seen features : (D → B → C → ℂ) → A → B → C → ℂ) := by
  unfold seen
  fun_prop

/-- What a unit takes away is measurable in the residual and the unit. -/
lemma measurable_contribution_scaled (features : D → A → ℂ) (datum : D) (second : B) (answer : C) :
    Measurable fun input : (D → B → C → ℂ) × ProductUnit A B C =>
      contribution features (scaled features input.1 input.2) datum second answer := by
  have top : Measurable fun input : (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution features input.2 d b c) * input.1 d b c := by
    unfold contribution
    fun_prop
  have bottom : Measurable fun input : (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution features input.2 d b c) *
        contribution features input.2 d b c := by
    unfold contribution
    fun_prop
  have scale := top.div bottom
  have rest : Measurable fun input : (D → B → C → ℂ) × ProductUnit A B C =>
      (∑ i, input.2.1 i * features datum i) * input.2.2.1 second := by fun_prop
  have last : Measurable fun input : (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.2 answer := by fun_prop
  exact rest.mul (scale.mul last)

omit [Fintype A] [Fintype B] [Fintype C] in
/-- A rule that repeats a measurable step is measurable at every round. -/
lemma measurable_iterate {step : (A → B → C → ℂ) → ProductUnit A B C → ProductUnit A B C}
    (measurable : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      step input.1 input.2) (round : ℕ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      (step input.1)^[round] input.2 := by
  induction round with
  | zero => exact measurable_snd
  | succ round ih =>
    simp only [Function.iterate_succ_apply']
    exact measurable.comp (measurable_fst.prodMk ih)

/-- The residual is measurable in the starts of all units. -/
lemma measurable_leftover {rule : Rule A B C}
    (measurable : ∀ round, Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      rule input.1 input.2 round) (features : D → A → ℂ) (labels : D → B → C → ℂ) {width : ℕ}
    (i : Fin (width + 1)) : Measurable fun start : Fin width → ProductUnit A B C =>
      leftover features labels (findLimit rule start) i := by
  induction i using Fin.induction with
  | zero => exact measurable_const
  | succ j ih =>
    have table := (measurable_seen features).comp ih
    have limit : Measurable fun start : Fin width → ProductUnit A B C => findLimit rule start j
        (seen features (leftover features labels (findLimit rule start) j.castSucc)) :=
      (StronglyMeasurable.limUnder fun round => ((measurable round).comp
        (table.prodMk (measurable_pi_apply j))).stronglyMeasurable).measurable
    simp only [leftover_succ, trained]
    refine Measurable.of_eval fun d => Measurable.of_eval fun b => Measurable.of_eval fun c => ?_
    have before : Measurable fun start : Fin width → ProductUnit A B C =>
        leftover features labels (findLimit rule start) j.castSucc d b c :=
      (measurable_pi_apply c).comp ((measurable_pi_apply b).comp ((measurable_pi_apply d).comp ih))
    have pair : Measurable fun start : Fin width → ProductUnit A B C =>
        (leftover features labels (findLimit rule start) j.castSucc, findLimit rule start j
          (seen features (leftover features labels (findLimit rule start) j.castSucc))) :=
      ih.prodMk limit
    have taken := (measurable_contribution_scaled features d b c).comp pair
    exact before.sub taken

end Measurable

end Transformer.TwoBases.SelfFound
