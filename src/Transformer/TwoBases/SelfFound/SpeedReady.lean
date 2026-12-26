module

public import Transformer.TwoBases.SelfFound.DescentFinite

/-!
# Rates that are fixed beforehand

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the training of `TrainingDefs`.

`TrainingRates` chooses the number of the rule of a unit from the table that it meets and from its
start. Here the numbers of all units are given beforehand. `ae_ends_numbered`: suppose that on every
table of the form that the residual has, almost every start of one unit ends with a single wave
under the rule with the number of that unit. Then for almost every choice of the starts of all units
every unit ends with a single wave of the table that it meets.

There are countably many choices of the numbers, so almost every start does well for all of them at
once. `SpeedLayer` uses this.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

section Measurable

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] {width : ℕ}

/-- What the units of a layer leave is measurable in the starts, when every unit has a rule of its
own. -/
lemma measurable_leftover_numbered {rules : ℕ → Rule A B C}
    (measurable : ∀ number round, Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      rules number input.1 input.2 round) (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (number : Fin width → ℕ) (i : Fin (width + 1)) :
    Measurable fun start : Fin width → ProductUnit A B C =>
      leftover features labels (findNumbered rules number start) i := by
  induction i using Fin.induction with
  | zero => exact measurable_const
  | succ j ih =>
    have table := (measurable_seen features).comp ih
    have limit : Measurable fun start : Fin width → ProductUnit A B C =>
        findNumbered rules number start j (seen features (leftover features labels
          (findNumbered rules number start) j.castSucc)) :=
      (StronglyMeasurable.limUnder fun round => ((measurable (number j) round).comp
        (table.prodMk (measurable_pi_apply j))).stronglyMeasurable).measurable
    simp only [leftover_succ, trained]
    refine Measurable.of_eval fun d => Measurable.of_eval fun b => Measurable.of_eval fun c => ?_
    have before : Measurable fun start : Fin width → ProductUnit A B C =>
        leftover features labels (findNumbered rules number start) j.castSucc d b c :=
      (measurable_pi_apply c).comp ((measurable_pi_apply b).comp ((measurable_pi_apply d).comp ih))
    have pair : Measurable fun start : Fin width → ProductUnit A B C =>
        (leftover features labels (findNumbered rules number start) j.castSucc,
          findNumbered rules number start j (seen features (leftover features labels
            (findNumbered rules number start) j.castSucc))) := ih.prodMk limit
    have taken := (measurable_contribution_scaled features d b c).comp pair
    exact before.sub taken

end Measurable

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ} {rules : ℕ → Rule A B A}

/-- **With numbers given beforehand every unit ends with a single wave** of the table that it meets,
for almost every choice of the starts of all units. -/
theorem ae_ends_numbered (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width)
    (measurable : ∀ number round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rules number input.1 input.2 round) (number : Fin width → ℕ)
    (oneUnit : ∀ j part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A, ∃ i unit,
      SingleWave wave part i unit ∧ Tendsto
        (rules (number j) (seen features (formData features wave part)) start) atTop (𝓝 unit)) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ j, ∃ rest, IsParts rest ∧
      leftover features (formData features wave part) (findNumbered rules number start) j.castSucc =
        formData features wave rest ∧ ∃ i unit, SingleWave wave rest i unit ∧
          Tendsto (rules (number j) (seen features (formData features wave rest)) (start j)) atTop
            (𝓝 unit) := by
  have same (part : I → Matrix A A ℂ) := normalized_partOf waves orthogonal part
  let labels := formData features wave part
  let ready (start : Fin width → ProductUnit A B A) (j : Fin width) : Prop :=
    EndsWithWave wave ((featureMass * mass : ℝ) : ℂ)⁻¹ (rules (number j))
      (seen features (leftover features labels (findNumbered rules number start) j.castSucc))
      (start j)
  have ends {start : Fin width → ProductUnit A B A} {j : Fin width} (isReady : ready start j)
      {rest : I → Matrix A A ℂ} (form : leftover features labels (findNumbered rules number start)
        j.castSucc = formData features wave rest) : ∃ i unit, SingleWave wave rest i unit ∧
          Tendsto (rules (number j) (seen features (formData features wave rest)) (start j)) atTop
            (𝓝 unit) := by
    have h := isReady
    simp only [ready, form] at h
    simpa only [EndsWithWave, same] using h
  have unfinished (start : Fin width → ProductUnit A B A) (j : Fin width)
      (before : ∀ l < j, ready start l) : ∃ rest, IsParts rest ∧ rest ≠ 0 ∧
        leftover features labels (findNumbered rules number start) j.castSucc =
          formData features wave rest :=
    exists_unfinished waves orthogonal parts dimensions j fun l hl rest _ _ form => by
      obtain ⟨i, unit, single, tends⟩ := ends (before l hl) form
      exact ⟨i, by rwa [findNumbered, tends.limUnder_eq]⟩
  have good (l : Fin width) : MeasurableSet {start | ready start l} :=
    (((measurable_seen features).comp (measurable_leftover_numbered measurable features labels
      number l.castSucc)).prodMk (measurable_pi_apply l))
        (measurableSet_endsWithWave waves _ (measurable (number l)))
  have single (j : Fin width) : ∀ᵐ start : Fin width → ProductUnit A B A,
      start ∈ {start | (∀ l < j, ready start l) → ready start j} := by
    refine ae_of_forall_ae_update ?_ j fun start => ?_
    · have all : MeasurableSet {start | ∀ l < j, ready start l} := by
        simp only [Set.ofPred_forall]
        exact MeasurableSet.iInter fun l => MeasurableSet.iInter fun _ => good l
      exact all.imp (good j)
    · have unchanged (entry : ProductUnit A B A) (l : Fin width) (hl : l ≤ j) :
          leftover features labels (findNumbered rules number (Function.update start j entry))
            l.castSucc = leftover features labels (findNumbered rules number start) l.castSucc := by
        refine leftover_congr fun m hm => ?_
        have : m ≠ j := (lt_of_lt_of_le (by simpa using hm) hl).ne
        funext table
        rw [findNumbered, findNumbered, Function.update_of_ne this]
      by_cases before : ∀ l < j, ready start l
      · obtain ⟨rest, restParts, rest_ne, form⟩ := unfinished start j before
        filter_upwards [oneUnit j rest restParts rest_ne] with entry found _
        simp only [ready, unchanged entry j le_rfl, Function.update_self, form]
        simpa only [EndsWithWave, same] using found
      · refine Eventually.of_forall fun entry h => absurd (fun l hl => ?_) before
        have := h l hl
        simpa only [ready, unchanged entry l hl.le, Function.update_of_ne hl.ne] using this
  filter_upwards [ae_all_iff.mpr single] with start h j
  have all (j : Fin width) : ready start j := by
    induction j using WellFoundedLT.induction with
    | ind j ih => exact h j ih
  obtain ⟨rest, restParts, -, form⟩ := unfinished start j fun l _ => all l
  exact ⟨rest, restParts, form, ends (all j) form⟩

/-- The rule `alternation` needs no rate, so all numbered rules may be the same. -/
example := ae_ends_numbered (width := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2)) (rules := fun _ => alternation)
  (fun _ => measurable_alternation) (fun _ => 5)
  fun _ => one_unit_of_alternation isOrthogonal_diagonal isOrthogonal_diagonal

end Transformer.TwoBases.SelfFound
