module

public import Transformer.TwoBases.SelfFound.TrainingRule

/-!
# From a theorem on one unit to a whole layer, with rates small enough for the start

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

Gradient descent with a fixed rate leaves every bounded set from a start that is too large, so its
theorems say that almost every start ends well for every small enough rate, and how small depends
on the start. `ae_layer_of_small_rates` is `ae_layer_of_one_unit` of `TrainingRule` for this case.
The rules are numbered, as gradient descent with the rates `1 / (count + 1)` is, and each unit
takes the least number from which on all rules end with a single wave (`leastFrom`).

For gradient descent on the squared error of one unit, without weight decay, the hypothesis on one
unit is the theorem `almost_every_start_finds_character` of the branch `tb-dynamics` when the table
is the full table of labels of a finite commutative group, that is, for the first unit. For the
later units the residual lacks some of the characters; that case is assumed here and not proved.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {N : ℕ}

/-- The least number from which on a property of the numbers holds, `0` if there is none. -/
noncomputable def leastFrom (good : ℕ → Prop) : ℕ := sInf {count | ∀ later ≥ count, good later}

lemma good_leastFrom {good : ℕ → Prop} (h : ∀ᶠ count in atTop, good count) :
    good (leastFrom good) :=
  Nat.sInf_mem (s := {count | ∀ later ≥ count, good later}) (eventually_atTop.mp h) _ le_rfl

lemma measurable_leastFrom {X : Type*} [MeasurableSpace X] {good : X → ℕ → Prop}
    (measurable : ∀ count, MeasurableSet {x | good x count}) :
    Measurable fun x => leastFrom (good x) := by
  have tail (first : ℕ) : MeasurableSet {x | ∀ later ≥ first, good x later} := by
    simp only [Set.ofPred_forall]
    exact MeasurableSet.iInter fun later => MeasurableSet.iInter fun _ => measurable later
  refine measurable_to_countable' fun count => ?_
  have split : (fun x => leastFrom (good x)) ⁻¹' {count} =
      ({x | ∀ later ≥ count, good x later} ∩
        ⋂ first, ⋂ (_ : first < count), {x | ∀ later ≥ first, good x later}ᶜ) ∪
      ({x | count = 0} ∩ ⋂ first, {x | ∀ later ≥ first, good x later}ᶜ) := by
    ext x
    simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_union, Set.mem_inter_iff,
      Set.mem_iInter, Set.mem_compl_iff, Set.mem_ofPred_eq]
    constructor
    · rintro rfl
      by_cases some : ∃ first, ∀ later ≥ first, good x later
      · exact .inl ⟨Nat.sInf_mem (s := {first | ∀ later ≥ first, good x later}) some,
          fun first hfirst => Nat.notMem_of_lt_sInf hfirst⟩
      · refine .inr ⟨?_, fun first h => some ⟨first, h⟩⟩
        rw [leastFrom, Nat.sInf_eq_zero]
        exact .inr (Set.eq_empty_of_forall_notMem fun first h => some ⟨first, h⟩)
    · rintro (⟨own, below⟩ | ⟨rfl, none⟩)
      · refine le_antisymm (Nat.sInf_le own) (not_lt.mp fun h => below _ h ?_)
        exact Nat.sInf_mem (s := {first | ∀ later ≥ first, good x later}) ⟨count, own⟩
      · rw [leastFrom, Nat.sInf_eq_zero]
        exact .inr (Set.eq_empty_of_forall_notMem fun first h => none first h)
  rw [split]
  exact ((tail count).inter (MeasurableSet.iInter fun first => MeasurableSet.iInter fun _ =>
    (tail first).compl)).union ((MeasurableSet.const _).inter
      (MeasurableSet.iInter fun first => (tail first).compl))

/-- **From one unit to a layer, with rates that are small enough for the start.** Let the rules be
numbered, and on every table of the form that the residual has, let from almost every start all late
enough rules end with a single wave. Then the number of the rule can be chosen from the table that
a unit meets and its start, so that for almost every choice of the starts of all units the layer
finds the characters and reproduces the labels. -/
theorem ae_layer_of_small_rates (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N) {rules : ℕ → Rule A B A}
    (measurable : ∀ count round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rules count input.1 input.2 round)
    (oneUnit : ∀ part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A,
      ∀ᶠ count in atTop, ∃ i unit, SingleWave wave part i unit ∧ Tendsto
        (rules count (seen features (formData features wave part)) start) atTop (𝓝 unit)) :
    ∃ count : (A → B → A → ℂ) → ProductUnit A B A → ℕ, ∀ᵐ start : Fin N → ProductUnit A B A,
      let rule : Rule A B A := fun table start => rules (count table start) table start
      let layer := trained features (formData features wave part) (findLimit rule start)
      ∃ character : Fin N → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = formData features wave part := by
  let scale := ((featureMass * mass : ℝ) : ℂ)⁻¹
  let count (table : A → B → A → ℂ) (start : ProductUnit A B A) :=
    leastFrom fun number => EndsWithWave wave scale (rules number) table start
  have choice : Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      count input.1 input.2 :=
    measurable_leastFrom fun number => measurableSet_endsWithWave waves scale (measurable number)
  refine ⟨count, ae_layer_of_one_unit waves orthogonal parts dimensions (fun round => ?_)
    fun part parts nonzero => ?_⟩
  · have all : Measurable fun input : ℕ × ((A → B → A → ℂ) × ProductUnit A B A) =>
        rules input.1 input.2.1 input.2.2 round :=
      measurable_from_prod_countable_right fun number => measurable number round
    exact all.comp (choice.prodMk measurable_id)
  · have same := normalized_partOf waves orthogonal part
    filter_upwards [oneUnit part parts nonzero] with start hstart
    have good := good_leastFrom (good := fun number => EndsWithWave wave scale (rules number)
      (seen features (formData features wave part)) start) (by
        simpa only [EndsWithWave, scale, same] using hstart)
    simpa only [EndsWithWave, scale, same, count] using good

/-- The rule `alternation` needs no rate, so all numbered rules may be the same. -/
example := ae_layer_of_small_rates (N := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2)) (rules := fun _ => alternation)
  (fun _ => measurable_alternation) fun part parts nonzero => by
    filter_upwards [one_unit_of_alternation isOrthogonal_diagonal isOrthogonal_diagonal part parts
      nonzero] with start h using Eventually.of_forall fun _ => h

end Transformer.TwoBases.SelfFound
