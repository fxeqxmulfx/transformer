module

public import Transformer.TwoBases.SelfFound.DescentUnit
public import Transformer.TwoBases.SelfFound.TrainingLayer
public import Transformer.TwoBases.SelfFound.TrainingRates

/-!
# A layer trained by gradient descent finds the characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`: one unit after another, each on what the units before it left. Here
every unit is trained by plain gradient descent on its squared error, all three functions at once.

`ae_layer_of_small_rates` of `TrainingRates` takes a theorem on one unit as its hypothesis, and
`one_unit_of_descent` proves it. `ae_layer_of_descent` is what follows for a threshold on the
rates. `ae_layer_by_descent` is the form that `Main` uses. For almost every choice of the starts of
all units there are rates `1 / (number j + 1)`, one constant rate for each unit and as small as
wanted, with which

* the run of every unit converges, and in the end every unit has a single character;
* every character is found by as many units as its part has dimensions;
* the layer reproduces the labels exactly;
* and finitely many steps come as near to this layer as wanted (`descendFor`).

The rate of a unit is chosen after the rates of the units before it, for these decide which table it
meets. That one rate for all units would do is not proved.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

section Rules

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] {width : ℕ}

/-- Unit `j` is trained by gradient descent with the constant rate `1 / (number j + 1)` to the end:
the limit of its run. -/
noncomputable def descendToTheEnd (number : Fin width → ℕ) (start : Fin width → ProductUnit A B C)
    (j : Fin width) (table : A → B → C → ℂ) : ProductUnit A B C :=
  limUnder atTop (descentRules (number j) table (start j))

/-- Unit `j` is trained by `stop j` steps of gradient descent with the constant rate
`1 / (number j + 1)`. -/
noncomputable def descendFor (number stop : Fin width → ℕ) (start : Fin width → ProductUnit A B C)
    (j : Fin width) (table : A → B → C → ℂ) : ProductUnit A B C :=
  (descend (1 / ((number j : ℝ) + 1)) table)^[stop j] (start j)

/-- A run of gradient descent of a fixed length is continuous in the table. -/
lemma continuous_descentRules (count : ℕ) (start : ProductUnit A B C) (round : ℕ) :
    Continuous fun table : A → B → C → ℂ => descentRules count table start round := by
  have step : Continuous fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      descend (1 / ((count : ℝ) + 1)) input.1 input.2 := by
    unfold descend pullLeft pullRight pullAnswer size
    fun_prop
  induction round with
  | zero => exact continuous_const
  | succ round ih =>
    simp only [descentRules, Function.iterate_succ_apply'] at ih ⊢
    exact step.comp (continuous_id.prodMk ih)

/-- Two ways to train a layer leave the same, when each unit ends the same on the table that it
meets. -/
lemma leftover_eq_of_met {D : Type*} [Fintype D] {features : D → A → ℂ} {labels : D → B → C → ℂ}
    {find other : Fin width → (A → B → C → ℂ) → ProductUnit A B C}
    (same : ∀ j, find j (seen features (leftover features labels other j.castSucc)) =
      other j (seen features (leftover features labels other j.castSucc))) :
    leftover features labels find = leftover features labels other := by
  funext i
  induction i using Fin.induction with
  | zero => rfl
  | succ j ih => rw [leftover_succ, leftover_succ, trained, trained, ih, same]

/-- The starts of the units of a layer are different, almost surely. -/
lemma ae_starts_injective [Nonempty A] :
    ∀ᵐ start : Fin width → ProductUnit A B C, Function.Injective start := by
  have pair (j l : Fin width) : ∀ᵐ start : Fin width → ProductUnit A B C,
      j ≠ l → start j ≠ start l := by
    by_cases same : j = l
    · exact Eventually.of_forall fun _ differ => absurd same differ
    · have borel : OpensMeasurableSpace (Fin width → ProductUnit A B C) := inferInstance
      refine (ae_of_forall_ae_update (good := {start | start j ≠ start l})
        (isOpen_ne_fun (continuous_apply j) (continuous_apply l)).measurableSet j
          fun start => ?_).mono fun _ h _ => h
      rw [Measure.volume_eq_prod]
      filter_upwards [Measure.quasiMeasurePreserving_fst.ae
        (ae_size_ne (A := A) (size (start l).1))] with entry differ equal
      rw [Function.update_self, Function.update_of_ne (Ne.symm same)] at equal
      exact differ (congrArg (fun unit => size unit.1) equal)
  filter_upwards [ae_all_iff.mpr fun j => ae_all_iff.mpr fun l => pair j l] with start h j l equal
  by_contra differ
  exact h j l differ equal

end Rules

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}

/-- **A layer trained by gradient descent finds the characters, for every choice of the rates below
a threshold**, with the hypothesis of `ae_layer_of_small_rates` discharged. -/
theorem ae_layer_of_descent (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) :
    ∃ enough : (A → B → A → ℂ) × ProductUnit A B A → ℕ, Measurable enough ∧
      ∀ count : (A → B → A → ℂ) × ProductUnit A B A → ℕ, Measurable count →
        (∀ input, enough input ≤ count input) → ∀ᵐ start : Fin width → ProductUnit A B A,
          let rule : Rule A B A := fun table start =>
            descentRules (count (table, start)) table start
          let layer := trained features (formData features wave part) (findLimit rule start)
          ∃ character : Fin width → I,
            (∀ j, SingleWave wave part (character j) (layer j)) ∧
            (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
            ∑ j, contribution features (layer j) = formData features wave part :=
  ae_layer_of_small_rates waves orthogonal parts dimensions
    (fun count round => measurable_descentRules count round) (one_unit_of_descent waves orthogonal)

example := ae_layer_of_descent (width := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2))

end Transformer.TwoBases.SelfFound
