module

public import Transformer.TwoBases.SelfFound.DescentOne
public import Transformer.TwoBases.SelfFound.DescentRates
public import Transformer.TwoBases.SelfFound.DescentStop
public import Transformer.TwoBases.SelfFound.TrainingLayer

/-!
# A layer trained by gradient descent on the data finds the characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `DescentLayer`: one unit after another, each by gradient descent on the squared error on
the data, without rescaling and without weight decay.

`ae_layer_by_descent`: let the features be orthogonal and of one size, and let the labels be a table
of `TrainingForm` with as many dimensions as there are units. Then for almost every choice of the
starts of all units there are constant rates `1 / (number j + 1)`, as small as wanted, with which

* the run of every unit converges, and in the end every unit has a single character;
* every character is found by as many units as its part has dimensions;
* the layer reproduces the labels exactly;
* and finitely many steps of every unit, as many as wanted, come as near to this layer as wanted,
  for all features near the exact ones, orthogonal or not.

Here the rate of a unit is chosen after the rates of the units before it, for these decide which
residual it gets. That every choice of the rates does that fits the starts, and so one rate for all
units, is `ae_layer_by_every_rate` of `SpeedLayer`. `layer_of_ends` is the part of the proof that
both share: what a layer is whose units have all ended with single characters.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}

/-- **What a layer is whose units have all ended.** Let every unit end with a single wave of the
residual that it gets, under constant rates that are given. Then the run of every unit converges to
the unit of the layer, the layer has the characters and reproduces the labels, finitely many steps
come as near to it as wanted, and before every unit the residual has the form of the labels. -/
theorem layer_of_ends (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) {scale : ℝ} (scale_pos : 0 < scale)
    (cube : scale ^ 3 = featureMass) {number : Fin width → ℕ}
    {start : Fin width → ProductUnit A B A}
    (ends : ∀ j, ∃ rest, IsParts rest ∧ leftover features (formData features wave part)
      (findNumbered (gatheredRules scale) number start) j.castSucc = formData features wave rest ∧
        ∃ i unit, SingleWave wave rest i unit ∧ Tendsto (gatheredRules scale (number j)
          (seen features (formData features wave rest)) (start j)) atTop (𝓝 unit)) :
    let labels := formData features wave part
    let layer := trainedOnData features labels (descendToTheEnd number start)
    (∀ j, Tendsto (runOnData features labels number start j) atTop (𝓝 (layer j))) ∧
      (∃ character : Fin width → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = labels) ∧
      (∀ near ∈ 𝓝 layer, ∀ late : ℕ, ∃ stop : Fin width → ℕ, (∀ j, late ≤ stop j) ∧
        ∀ᶠ other in 𝓝 features,
          trainedOnData other labels (descendFor number stop start) ∈ near) ∧
      ∀ j, ∃ rest, IsParts rest ∧ leftOnData features labels (descendToTheEnd number start)
        j.castSucc = formData features wave rest ∧ ∃ i, SingleWave wave rest i (layer j) := by
  have seenRun (number : ℕ) (residual : D → B → A → ℂ) (start : ProductUnit A B A) :=
    gatheredRules_seen orthogonal scale_pos.ne' cube number residual start
  intro labels layer
  have table_eq {rest other : I → Matrix A A ℂ}
      (h : formData features wave rest = formData features wave other) : rest = other := by
    rw [← normalized_partOf waves orthogonal rest, ← normalized_partOf waves orthogonal other, h]
  have settled (j : Fin width) : ∃ rest unit, IsParts rest ∧
      leftover features labels (findNumbered (gatheredRules scale) number start) j.castSucc =
        formData features wave rest ∧
      findNumbered (gatheredRules scale) number start j
        (seen features (formData features wave rest)) = unit ∧
      (∃ i, SingleWave wave rest i unit) ∧
      Tendsto (fun step => (dataDescend (1 / ((number j : ℝ) + 1)) features
        (formData features wave rest))^[step] (start j)) atTop (𝓝 unit) := by
    obtain ⟨rest, restParts, form, i, unit, single, tends⟩ := ends j
    exact ⟨rest, unit, restParts, form, tends.limUnder_eq, ⟨i, single⟩, by rwa [← seenRun]⟩
  obtain ⟨left_eq, layer_eq⟩ : leftOnData features labels (descendToTheEnd number start) =
      leftover features labels (findNumbered (gatheredRules scale) number start) ∧
      layer = trained features labels (findNumbered (gatheredRules scale) number start) := by
    refine trainedOnData_eq (fun j residual => ?_) (fun j => ?_) fun j => ?_
    · rw [descendToTheEnd, findNumbered, seenRun]
    · obtain ⟨rest, unit, -, form, ending, -, tends⟩ := settled j
      rw [form, ending]
      exact critical_of_tendsto (by positivity) tends
    · obtain ⟨rest, unit, -, form, ending, ⟨i, single⟩, -⟩ := settled j
      rw [form, ending]
      exact single.writes waves orthogonal
  have rests (j : Fin width) : ∃ rest, IsParts rest ∧
      leftOnData features labels (descendToTheEnd number start) j.castSucc =
        formData features wave rest ∧ (∃ i, SingleWave wave rest i (layer j)) ∧
      Tendsto (fun step => (dataDescend (1 / ((number j : ℝ) + 1)) features
        (formData features wave rest))^[step] (start j)) atTop (𝓝 (layer j)) := by
    obtain ⟨rest, unit, restParts, form, -, single, tends⟩ := settled j
    have own : layer j = unit := by
      change descendToTheEnd number start j features (leftOnData features labels _ j.castSucc) = _
      rw [left_eq, form]
      exact tends.limUnder_eq
    exact ⟨rest, restParts, by rw [left_eq, form], own ▸ single, own ▸ tends⟩
  have converges (j : Fin width) :
      Tendsto (runOnData features labels number start j) atTop (𝓝 (layer j)) := by
    obtain ⟨rest, -, form, -, tends⟩ := rests j
    unfold runOnData
    rw [form]
    exact tends
  refine ⟨converges, ?_, fun near near_mem late => exists_stop_on_data converges near_mem late,
    fun j => (rests j).imp fun rest h => ⟨h.1, h.2.1, h.2.2.1⟩⟩
  rw [layer_eq]
  refine trained_units waves orthogonal parts dimensions fun j other _ _ form => ?_
  obtain ⟨rest, unit, -, own, ending, single, -⟩ := settled j
  obtain rfl := table_eq (own.symm.trans form)
  rwa [ending]

/-- **A layer trained by gradient descent on the data finds the characters, with a constant rate for
each unit, and finitely many steps come as near to it as wanted.** -/
theorem ae_layer_by_descent (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ floor : ℕ, ∃ number : Fin width → ℕ,
      (∀ j, floor ≤ number j) ∧
      let labels := formData features wave part
      let layer := trainedOnData features labels (descendToTheEnd number start)
      (∀ j, Tendsto (runOnData features labels number start j) atTop (𝓝 (layer j))) ∧
      (∃ character : Fin width → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = labels) ∧
      ∀ near ∈ 𝓝 layer, ∀ late : ℕ, ∃ stop : Fin width → ℕ, (∀ j, late ≤ stop j) ∧
        ∀ᶠ other in 𝓝 features,
          trainedOnData other labels (descendFor number stop start) ∈ near := by
  obtain ⟨scale, scale_pos, cube⟩ := exists_scale orthogonal.mass_pos
  have seenRun (number : ℕ) (residual : D → B → A → ℂ) (start : ProductUnit A B A) :=
    gatheredRules_seen orthogonal scale_pos.ne' cube number residual start
  filter_upwards [ae_all_iff.mpr fun floor => ae_exists_rates waves orthogonal parts dimensions
    (measurable_gatheredRules scale) (fun part parts nonzero => by
      simpa only [seenRun] using one_unit_of_descent waves orthogonal part parts nonzero) floor]
    with start rates floor
  obtain ⟨number, small, ends⟩ := rates floor
  obtain ⟨tends, found, near, -⟩ :=
    layer_of_ends waves orthogonal parts dimensions scale_pos cube ends
  exact ⟨number, small, tends, found, near⟩

/-- A layer of one unit for eight data that share one channel. -/
example := ae_layer_by_descent (width := 1) (isOrthogonal_diagonal (J := Fin 1))
  (features := fun (_ : Fin 8) _ => 1) isOrthogonal_shared isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 1))

end Transformer.TwoBases.SelfFound
