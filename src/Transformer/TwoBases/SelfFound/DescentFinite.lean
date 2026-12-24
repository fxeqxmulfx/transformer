module

public import Transformer.TwoBases.SelfFound.DescentRates

/-!
# A layer trained by gradient descent for finitely many steps

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs` with gradient descent on each unit.

`ae_layer_by_descent`: for almost every choice of the starts of all units there are constant rates
`1 / (number j + 1)`, as small as wanted, with which

* the run of every unit converges, and in the end every unit has a single character;
* every character is found by as many units as its part has dimensions;
* the layer reproduces the labels exactly;
* and finitely many steps of every unit, as many as wanted, come as near to this layer as wanted,
  for all features near the exact ones.

The numbers of steps are chosen from the last unit to the first (`exists_stop`). That every longer
training comes as near is not claimed.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}

/-- What unit `j` of a layer trained by gradient descent meets. -/
noncomputable def descentMeets (features : D → A → ℂ) (labels : D → B → A → ℂ)
    (number : Fin width → ℕ) (start : Fin width → ProductUnit A B A) (j : Fin width) :
    A → B → A → ℂ :=
  seen features (leftover features labels (descendToTheEnd number start) j.castSucc)

/-- **A layer trained by gradient descent finds the characters, with a constant rate for each unit,
and finitely many steps come as near to it as wanted.** -/
theorem ae_layer_by_descent (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ floor : ℕ, ∃ number : Fin width → ℕ,
      (∀ j, floor ≤ number j) ∧
      let labels := formData features wave part
      let layer := trained features labels (descendToTheEnd number start)
      (∀ j, ∃ limit, Tendsto (descentRules (number j) (descentMeets features labels number start j)
        (start j)) atTop (𝓝 limit)) ∧
      (∃ character : Fin width → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = labels) ∧
      ∀ near ∈ 𝓝 layer, ∀ late : ℕ, ∃ stop : Fin width → ℕ, (∀ j, late ≤ stop j) ∧
        ∀ᶠ other in 𝓝 features, trained other labels (descendFor number stop start) ∈ near := by
  have injective : ∀ᵐ start : Fin width → ProductUnit A B A, Function.Injective start := by
    obtain rfl | positive := Nat.eq_zero_or_pos width
    · exact Eventually.of_forall fun _ j => j.elim0
    · have nonempty : Nonempty A := by
        by_contra empty
        rw [not_nonempty_iff] at empty
        simp only [trace, univ_eq_empty, sum_empty, sum_const_zero] at dimensions
        exact positive.ne (by exact_mod_cast dimensions)
      exact ae_starts_injective
  filter_upwards [ae_all_iff.mpr fun floor => ae_exists_rates waves orthogonal parts dimensions
    floor, injective] with start rates injective floor
  obtain ⟨number, small, ends⟩ := rates floor
  refine ⟨number, small, ?_⟩
  intro labels layer
  have table_eq {rest other : I → Matrix A A ℂ}
      (h : formData features wave rest = formData features wave other) : rest = other := by
    rw [← normalized_partOf waves orthogonal rest, ← normalized_partOf waves orthogonal other, h]
  have limit_eq {j : Fin width} {rest : I → Matrix A A ℂ} {unit : ProductUnit A B A}
      (tends : Tendsto (descentRules (number j) (seen features (formData features wave rest))
        (start j)) atTop (𝓝 unit)) :
      descendToTheEnd number start j (seen features (formData features wave rest)) = unit :=
    tends.limUnder_eq
  refine ⟨fun j => ?_, trained_units waves orthogonal parts dimensions fun j => ?_,
    fun near near_mem late => ?_⟩
  · obtain ⟨rest, -, form, -, unit, -, tends⟩ := ends j
    exact ⟨unit, by rw [descentMeets, form]; exact tends⟩
  · intro other _ _ form
    obtain ⟨rest, -, own, i, unit, single, tends⟩ := ends j
    obtain rfl := table_eq (own.symm.trans form)
    exact ⟨i, by rwa [limit_eq tends]⟩
  · let rule : Rule A B A := fun table unit =>
      descentRules (Function.extend start number 0 unit) table unit
    have own (j : Fin width) : Function.extend start number 0 (start j) = number j :=
      injective.extend_apply number 0 j
    have toTheEnd : findLimit rule start = descendToTheEnd number start := by
      funext j table
      simp only [findLimit, rule, own, descendToTheEnd]
    have finite (stop : Fin width → ℕ) :
        findAfter rule start stop = descendFor number stop start := by
      funext j table
      simp only [findAfter, rule, own, descentRules, descendFor]
    have canStop (j : Fin width) : CanStop features labels rule start j := by
      obtain ⟨rest, -, form, i, unit, single, tends⟩ := ends j
      change leftover features labels _ _ = _ at form
      refine ⟨?_, ?_, fun round => ?_⟩
      · simp only [toTheEnd, form, limit_eq tends, rule, own]
        exact tends
      · rw [toTheEnd, form, limit_eq tends]
        exact single.writes waves orthogonal
      · simp only [rule, own]
        exact (continuous_descentRules (number j) (start j) round).continuousAt
    obtain ⟨stop, long, all⟩ := exists_stop canStop
      (near := near) (by rw [toTheEnd]; exact near_mem) late
    exact ⟨stop, long, by simpa only [finite] using all⟩

/-- A layer of two units on the diagonal table with two places. -/
example := ae_layer_by_descent (width := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2))

end Transformer.TwoBases.SelfFound
