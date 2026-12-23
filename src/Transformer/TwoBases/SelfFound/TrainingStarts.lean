module

public import Transformer.TwoBases.SelfFound.TrainingChain
public import Transformer.TwoBases.SelfFound.TrainingMeasurable

/-!
# Almost every start of all units at once

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

What a unit meets depends on the starts of the units before it. This file goes from one unit to a
whole layer. A rule `step` trains one unit on one table, and a set `ready` of pairs of a table and
a start is given: from a ready start the run ends with a single wave, and on every table of the
form that the residual has, almost every start is ready. Then for almost every choice of the starts
of all units together, every unit is ready for the table that it meets (`ae_all_ready`), so every
unit settles (`settles_of_ready`) and `trained_units` applies.

`TrainingReady` supplies such a set for the rule `alternate`. Any other rule for one unit, such as
gradient descent, may take its place once the same two facts are proved for it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {N : ℕ}
  {step : (A → B → A → ℂ) → ProductUnit A B A → ProductUnit A B A}
  {ready : Set ((A → B → A → ℂ) × ProductUnit A B A)}

/-- The table that unit `j` meets when all units before it were trained to the end. -/
noncomputable def meets (features : D → A → ℂ) (labels : D → B → A → ℂ)
    (step : (A → B → A → ℂ) → ProductUnit A B A → ProductUnit A B A)
    (start : Fin N → ProductUnit A B A) (j : Fin N) : A → B → A → ℂ :=
  seen features (leftover features labels (findLimit step start) j.castSucc)

omit [DecidableEq A] in
/-- A unit that is ready for the table that it meets settles. -/
lemma settles_of_ready {start : Fin N → ProductUnit A B A} {j : Fin N}
    (settle : ∀ part, IsParts part → ∀ start,
      (seen features (formData features wave part), start) ∈ ready → ∃ i unit,
        SingleWave wave part i unit ∧ Tendsto (fun round =>
          (step (seen features (formData features wave part)))^[round] start) atTop (𝓝 unit))
    (isReady : (meets features (formData features wave part) step start j, start j) ∈ ready) :
    Settles features wave (formData features wave part) (findLimit step start) j := by
  intro rest parts _ form
  rw [meets, form] at isReady
  obtain ⟨i, unit, single, tends⟩ := settle rest parts _ isReady
  exact ⟨i, by rwa [findLimit, tends.limUnder_eq]⟩

/-- **For almost every choice of all starts together, every unit is ready for the table that it
meets.** The labels are a table of `TrainingForm` with `N` dimensions in all, and there are `N`
units. -/
theorem ae_all_ready (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N)
    (measurable : Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      step input.1 input.2) (measurable_ready : MeasurableSet ready)
    (often : ∀ part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A,
      (seen features (formData features wave part), start) ∈ ready)
    (settle : ∀ part, IsParts part → ∀ start,
      (seen features (formData features wave part), start) ∈ ready → ∃ i unit,
        SingleWave wave part i unit ∧ Tendsto (fun round =>
          (step (seen features (formData features wave part)))^[round] start) atTop (𝓝 unit)) :
    ∀ᵐ start : Fin N → ProductUnit A B A, ∀ j,
      (meets features (formData features wave part) step start j, start j) ∈ ready := by
  have single (j : Fin N) : ∀ᵐ start : Fin N → ProductUnit A B A,
      start ∈ {start : Fin N → ProductUnit A B A |
        (∀ l < j, (meets features (formData features wave part) step start l, start l) ∈ ready) →
          (meets features (formData features wave part) step start j, start j) ∈ ready} := by
    have good (l : Fin N) : MeasurableSet {start : Fin N → ProductUnit A B A |
        (meets features (formData features wave part) step start l, start l) ∈ ready} :=
      (((measurable_seen features).comp (measurable_leftover measurable features _ _)).prodMk
        (measurable_pi_apply l)) measurable_ready
    refine ae_of_forall_ae_update ?_ j fun start => ?_
    · have all : MeasurableSet {start : Fin N → ProductUnit A B A | ∀ l < j,
          (meets features (formData features wave part) step start l, start l) ∈ ready} := by
        simp only [Set.ofPred_forall]
        exact MeasurableSet.iInter fun l => MeasurableSet.iInter fun _ => good l
      exact all.imp (good j)
    · have same (entry : ProductUnit A B A) (l : Fin N) (hl : l ≤ j) :
          meets features (formData features wave part) step (Function.update start j entry) l =
            meets features (formData features wave part) step start l := by
        refine congrArg (seen features) (leftover_congr fun m hm => ?_)
        have : m ≠ j := (lt_of_lt_of_le (by simpa using hm) hl).ne
        funext table
        rw [findLimit, findLimit, Function.update_of_ne this]
      by_cases before : ∀ l < j,
          (meets features (formData features wave part) step start l, start l) ∈ ready
      · obtain ⟨rest, restParts, rest_ne, form⟩ := exists_unfinished waves orthogonal parts
          dimensions j fun l hl => settles_of_ready settle (before l hl)
        filter_upwards [often rest restParts rest_ne] with entry hentry _
        rw [same entry j le_rfl, Function.update_self, meets, form]
        exact hentry
      · refine Eventually.of_forall fun entry h => absurd (fun l hl => ?_) before
        have := h l hl
        rwa [same entry l hl.le, Function.update_of_ne hl.ne] at this
  filter_upwards [ae_all_iff.mpr single] with start h j
  induction j using WellFoundedLT.induction with
  | ind j ih => exact h j ih

end Transformer.TwoBases.SelfFound
