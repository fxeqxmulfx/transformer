module

public import Transformer.TwoBases.SelfFound.TrainingChain
public import Transformer.TwoBases.SelfFound.TrainingMeasurable

/-!
# Almost every start of all units at once

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

What a unit meets depends on the starts of the units before it. This file goes from one unit to a
whole layer. A `rule` trains one unit on one table, and a set `ready` of pairs of a table and
a start is given: from a ready start the run ends with a single wave, and on every table of the
form that the residual has, almost every start is ready. Then for almost every choice of the starts
of all units together, every unit is ready for the table that it meets (`ae_all_ready`), so every
unit settles (`settles_of_ready`) and `trained_units` applies.

`TrainingReady` supplies such a set for the rule `alternation`, and `TrainingRule` for any rule with
a theorem on one unit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}
  {rule : Rule A B A}
  {ready : Set ((A → B → A → ℂ) × ProductUnit A B A)}
  {find : Fin width → (A → B → A → ℂ) → ProductUnit A B A}

/-- While units are left to train, the residual is a nonzero table of the same form. -/
lemma exists_unfinished (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) (j : Fin width)
    (settles : ∀ l < j, Settles features wave (formData features wave part) find l) :
    ∃ rest, IsParts rest ∧ rest ≠ 0 ∧
      leftover features (formData features wave part) find j.castSucc =
        formData features wave rest := by
  obtain ⟨rest, character, all⟩ := exists_parts (find := find) waves orthogonal parts dimensions
  obtain ⟨h, form, -, -, count, -⟩ := all j.castSucc fun l hl => settles l (by simpa using hl)
  refine ⟨rest j.castSucc, h, fun zero => ?_, form⟩
  rw [zero, Fin.val_castSucc] at count
  simp only [Pi.zero_apply, trace_zero, sum_const_zero] at count
  have : (width : ℂ) = (j : ℕ) := by linear_combination -count
  exact j.isLt.ne' (by exact_mod_cast this)

/-- The first of two units meets the diagonal table itself. -/
example := exists_unfinished (width := 2) (find := fun _ _ => diagonalUnit 0)
  (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2)) 0 fun l h => absurd h (Fin.not_lt_zero l)

/-- The table that unit `j` meets when all units before it were trained to the end. -/
noncomputable def meets (features : D → A → ℂ) (labels : D → B → A → ℂ)
    (rule : Rule A B A)
    (start : Fin width → ProductUnit A B A) (j : Fin width) : A → B → A → ℂ :=
  seen features (leftover features labels (findLimit rule start) j.castSucc)

omit [DecidableEq A] in
/-- A unit that is ready for the table that it meets settles. -/
lemma settles_of_ready {start : Fin width → ProductUnit A B A} {j : Fin width}
    (settle : ∀ part, IsParts part → ∀ start,
      (seen features (formData features wave part), start) ∈ ready → ∃ i unit,
        SingleWave wave part i unit ∧ Tendsto
          (rule (seen features (formData features wave part)) start) atTop (𝓝 unit))
    (isReady : (meets features (formData features wave part) rule start j, start j) ∈ ready) :
    Settles features wave (formData features wave part) (findLimit rule start) j := by
  intro rest parts _ form
  rw [meets, form] at isReady
  obtain ⟨i, unit, single, tends⟩ := settle rest parts _ isReady
  exact ⟨i, by rwa [findLimit, tends.limUnder_eq]⟩

/-- **For almost every choice of all starts together, every unit is ready for the table that it
meets.** The labels are a table of `TrainingForm` with `width` dimensions in all, and there are
`width` units. -/
lemma ae_all_ready (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width)
    (measurable : ∀ round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rule input.1 input.2 round) (measurable_ready : MeasurableSet ready)
    (often : ∀ part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A,
      (seen features (formData features wave part), start) ∈ ready)
    (settle : ∀ part, IsParts part → ∀ start,
      (seen features (formData features wave part), start) ∈ ready → ∃ i unit,
        SingleWave wave part i unit ∧ Tendsto
          (rule (seen features (formData features wave part)) start) atTop (𝓝 unit)) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ j,
      (meets features (formData features wave part) rule start j, start j) ∈ ready := by
  have single (j : Fin width) : ∀ᵐ start : Fin width → ProductUnit A B A,
      start ∈ {start : Fin width → ProductUnit A B A |
        (∀ l < j, (meets features (formData features wave part) rule start l, start l) ∈ ready) →
          (meets features (formData features wave part) rule start j, start j) ∈ ready} := by
    have good (l : Fin width) : MeasurableSet {start : Fin width → ProductUnit A B A |
        (meets features (formData features wave part) rule start l, start l) ∈ ready} :=
      (((measurable_seen features).comp (measurable_leftover measurable features _ _)).prodMk
        (measurable_pi_apply l)) measurable_ready
    refine ae_of_forall_ae_update ?_ j fun start => ?_
    · have all : MeasurableSet {start : Fin width → ProductUnit A B A | ∀ l < j,
          (meets features (formData features wave part) rule start l, start l) ∈ ready} := by
        simp only [Set.ofPred_forall]
        exact MeasurableSet.iInter fun l => MeasurableSet.iInter fun _ => good l
      exact all.imp (good j)
    · have same (entry : ProductUnit A B A) (l : Fin width) (hl : l ≤ j) :
          meets features (formData features wave part) rule (Function.update start j entry) l =
            meets features (formData features wave part) rule start l := by
        refine congrArg (seen features) (leftover_congr fun m hm => ?_)
        have : m ≠ j := (lt_of_lt_of_le (by simpa using hm) hl).ne
        funext table
        rw [findLimit, findLimit, Function.update_of_ne this]
      by_cases before : ∀ l < j,
          (meets features (formData features wave part) rule start l, start l) ∈ ready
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

/-- On the table with one place every start is ready for the rule that gives the unit of this place,
as long as the table is not zero. `TrainingLayer` applies the lemma to the rule `alternation`. -/
example := ae_all_ready (width := 1) (rule := fun _ _ _ => diagonalUnit (0 : Fin 1))
  (ready := {input | input.1 ≠ 0}) isOrthogonal_diagonal (features := fun d i => diagonalWave i d)
  isOrthogonal_diagonal isParts_diagonal (by simpa using sum_trace_diagonal (I := Fin 1))
  (fun _ => measurable_const) (isOpen_ne_fun continuous_fst continuous_const).measurableSet
  (fun part parts nonzero => Eventually.of_forall fun _ zero => by
    have value := congrFun (congrFun (congrFun zero 0) 0) 0
    rw [eq_diagonalPart parts nonzero, seen_formData isOrthogonal_diagonal] at value
    simp [formTable, diagonalWave, diagonalPart] at value)
  fun part parts _ nonzero => ⟨0, diagonalUnit 0, by
    rw [eq_diagonalPart parts fun zero => nonzero (by
      funext channel second answer
      simp [zero, seen, formData, formTable])]
    exact singleWave_diagonal 0, tendsto_const_nhds⟩

end Transformer.TwoBases.SelfFound
