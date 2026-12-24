module

public import Transformer.TwoBases.SelfFound.DescentLayer

/-!
# Constant rates for the units of a layer trained by gradient descent

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs` with gradient descent on each unit.

`ae_exists_rates`: for almost every choice of the starts of all units there are constant rates
`1 / (number j + 1)`, one for each unit and as small as wanted, with which every unit ends with a
single wave of the table that it meets.

`one_unit_of_descent` gives this for one unit on a given table, for almost every start. The units of
a layer meet tables that depend on the starts and the rates of the units before them. So the proof
first takes the rate as a measurable function of the table and the start (`ae_rates_of_choice`),
which is what the theorem on all starts together needs (`ae_all_end`), and then reads the numbers
off.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}

/-- For almost every choice of the starts every unit ends with a single wave of the table that it
meets, for any measurable rule that does so on every table for almost every start. -/
lemma ae_all_end (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) {rule : Rule A B A}
    (measurable : ∀ round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rule input.1 input.2 round)
    (oneUnit : ∀ part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A, ∃ i unit,
      SingleWave wave part i unit ∧
        Tendsto (rule (seen features (formData features wave part)) start) atTop (𝓝 unit)) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ j, ∃ rest, IsParts rest ∧
      leftover features (formData features wave part) (findLimit rule start) j.castSucc =
        formData features wave rest ∧ ∃ i unit, SingleWave wave rest i unit ∧
          Tendsto (rule (seen features (formData features wave rest)) (start j)) atTop
            (𝓝 unit) := by
  have same := normalized_partOf waves orthogonal (I := I) (A := A)
  have settle (part : I → Matrix A A ℂ) (_ : IsParts part) (start : ProductUnit A B A)
      (h : (seen features (formData features wave part), start) ∈
        {input : (A → B → A → ℂ) × ProductUnit A B A |
          EndsWithWave wave ((featureMass * mass : ℝ) : ℂ)⁻¹ rule input.1 input.2}) :
      ∃ i unit, SingleWave wave part i unit ∧
        Tendsto (rule (seen features (formData features wave part)) start) atTop (𝓝 unit) := by
    have h' := h.out
    simpa only [EndsWithWave, same] using h'
  filter_upwards [ae_all_ready waves orthogonal parts dimensions measurable
    (measurableSet_endsWithWave waves ((featureMass * mass : ℝ) : ℂ)⁻¹ measurable)
    (fun part parts nonzero => by
      filter_upwards [oneUnit part parts nonzero] with start hstart
      simpa only [EndsWithWave, same] using hstart) settle] with start allReady j
  obtain ⟨rest, restParts, -, form⟩ := exists_unfinished waves orthogonal parts dimensions j
    fun l _ => settles_of_ready settle (allReady l)
  have isReady := allReady j
  rw [meets, form] at isReady
  exact ⟨rest, restParts, form, settle rest restParts _ isReady⟩

omit [Fintype A] [DecidableEq A] [Fintype B] in
/-- A measurable choice among numbered rules is a measurable rule. -/
lemma measurable_rule_of_choice {C : Type*} {rules : ℕ → Rule A B C}
    (measurable : ∀ number round, Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      rules number input.1 input.2 round) {count : (A → B → C → ℂ) × ProductUnit A B C → ℕ}
    (choice : Measurable count) (round : ℕ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      rules (count input) input.1 input.2 round := by
  have all : Measurable fun input : ℕ × ((A → B → C → ℂ) × ProductUnit A B C) =>
      rules input.1 input.2.1 input.2.2 round :=
    measurable_from_prod_countable_right fun number => measurable number round
  exact all.comp (choice.prodMk measurable_id)

/-- For almost every choice of the starts there are rates with which every unit ends with a single
wave of the table that it meets. They are values of any given function above the threshold. -/
lemma ae_rates_of_choice (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width)
    {count : (A → B → A → ℂ) × ProductUnit A B A → ℕ} (choice : Measurable count)
    (late : ∀ input, leastFrom (fun number => EndsWithWave wave ((featureMass * mass : ℝ) : ℂ)⁻¹
      (descentRules number) input.1 input.2) ≤ count input) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∃ number : Fin width → ℕ,
      (∀ j, ∃ input, number j = count input) ∧ ∀ j, ∃ rest, IsParts rest ∧
        leftover features (formData features wave part) (descendToTheEnd number start) j.castSucc =
          formData features wave rest ∧ ∃ i unit, SingleWave wave rest i unit ∧
        Tendsto (descentRules (number j) (seen features (formData features wave rest)) (start j))
          atTop (𝓝 unit) := by
  have same (part : I → Matrix A A ℂ) := normalized_partOf waves orthogonal part
  filter_upwards [ae_all_end waves orthogonal parts dimensions
    (rule := fun table start => descentRules (count (table, start)) table start)
      (measurable_rule_of_choice measurable_descentRules choice)
      fun part parts nonzero => by
        filter_upwards [one_unit_of_descent waves orthogonal part parts nonzero] with start found
        have good := good_of_leastFrom_le (good := fun number => EndsWithWave wave
          ((featureMass * mass : ℝ) : ℂ)⁻¹ (descentRules number)
            (seen features (formData features wave part)) start)
          (by simpa only [EndsWithWave, same] using found)
          (late (seen features (formData features wave part), start))
        simpa only [EndsWithWave, same] using good] with start ends
  set find := findLimit (fun table start => descentRules (count (table, start)) table start) start
  let number : Fin width → ℕ := fun j =>
    count (seen features (leftover features (formData features wave part) find j.castSucc), start j)
  refine ⟨number, fun j => ⟨_, rfl⟩, fun j => ?_⟩
  obtain ⟨rest, restParts, form, i, unit, single, tends⟩ := ends j
  rw [leftover_eq_of_met (find := descendToTheEnd number start) (other := find) fun _ => rfl]
  refine ⟨rest, restParts, form, i, unit, single, ?_⟩
  simp only [number, form]
  exact tends

/-- The rates may be as small as wanted. -/
lemma ae_exists_rates (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) (floor : ℕ) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∃ number : Fin width → ℕ, (∀ j, floor ≤ number j) ∧
      ∀ j, ∃ rest, IsParts rest ∧
        leftover features (formData features wave part) (descendToTheEnd number start) j.castSucc =
          formData features wave rest ∧ ∃ i unit, SingleWave wave rest i unit ∧
        Tendsto (descentRules (number j) (seen features (formData features wave rest)) (start j))
          atTop (𝓝 unit) := by
  have choice := (measurable_leastFrom fun number => measurableSet_endsWithWave waves
    ((featureMass * mass : ℝ) : ℂ)⁻¹ (measurable_descentRules (A := A) (B := B) (C := A)
      number)).max (measurable_const (a := floor))
  filter_upwards [ae_rates_of_choice waves orthogonal parts dimensions choice
    fun _ => le_max_left _ _] with start ⟨number, values, ends⟩
  refine ⟨number, fun j => ?_, ends⟩
  obtain ⟨input, value⟩ := values j
  exact value ▸ le_max_right _ _

end Transformer.TwoBases.SelfFound
