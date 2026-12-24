module

public import Transformer.TwoBases.SelfFound.TrainingContinuity
public import Transformer.TwoBases.SelfFound.TrainingFinite

/-!
# Almost every training of a layer finds the characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs` with the rule `alternation`.

`ae_layer_finds_characters` joins the files before it. The labels are a table of `TrainingForm`,
and the layer has as many units as the parts of this table have dimensions. Then for almost every
choice of the starts of all units,

* the run of every unit converges, and the unit has a single character at the end;
* every character is found, by as many units as its part has dimensions;
* the units together reproduce the labels exactly;
* and every unit can stop after finitely many rounds (`CanStop`), so by `exists_stop` a training of
  finite length comes as near to this layer as wanted.

The model, the labels and the starts name no character. `TrainingSum` and `TrainingDivision` prove
that the labels of a sum and of a quotient are tables of this form.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {width : ℕ}

omit [Fintype I] in
/-- A unit with a single wave adds something to the scores. -/
lemma SingleWave.writes {i : I} {unit : ProductUnit A B A} (single : SingleWave wave part i unit)
    (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) : Writes features unit := by
  obtain ⟨rightScale, rightScale_ne, right⟩ := single.right
  obtain ⟨outScale, outScale_ne, out⟩ := single.out
  have size_ne := star_dotProduct_self_ne_zero single.nonzero
  have scales_ne := mul_ne_zero rightScale_ne outScale_ne
  rw [Writes]
  simp only [sum_contribution_mul_self waves _ right out, ← mul_sum]
  rw [sum_read orthogonal]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero ((map_ne_zero _).mpr scales_ne)
    (Complex.ofReal_ne_zero.mpr waves.mass_pos.ne')) (mul_ne_zero scales_ne size_ne))
    (mul_ne_zero (Complex.ofReal_ne_zero.mpr orthogonal.mass_pos.ne') size_ne)

/-- **Almost every training of a layer finds the characters and reproduces the labels.** -/
theorem ae_layer_finds_characters (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) :
    ∀ᵐ start : Fin width → ProductUnit A B A,
      let labels := formData features wave part
      let layer := trained features labels (findLimit alternation start)
      (∀ j, CanStop features labels alternation start j) ∧
      ∃ character : Fin width → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = labels := by
  have table (part : I → Matrix A A ℂ) := seen_formData orthogonal wave part
  have settle (part : I → Matrix A A ℂ) (parts : IsParts part) (start : ProductUnit A B A)
      (h : (seen features (formData features wave part), start) ∈
        {pair : (A → B → A → ℂ) × ProductUnit A B A | Ready wave pair.1 pair.2}) :
      ∃ i unit, SingleWave wave part i unit ∧ Tendsto
        (alternation (seen features (formData features wave part)) start) atTop (𝓝 unit) := by
    rw [table] at h ⊢
    exact Ready.settles h parts waves orthogonal.mass_pos
  have borel : OpensMeasurableSpace (A → B → A → ℂ) := inferInstance
  have countable : SecondCountableTopology (A → B → A → ℂ) := inferInstance
  have borelPair : OpensMeasurableSpace ((A → B → A → ℂ) × ProductUnit A B A) :=
    Prod.opensMeasurableSpace
  filter_upwards [ae_all_ready waves orthogonal parts dimensions measurable_alternation
    (isOpen_ready wave).measurableSet (fun part _ nonzero => by
      simp only [table]
      exact ae_ready waves orthogonal.mass_pos nonzero) settle] with start allReady
  have settles (j : Fin width) := settles_of_ready settle (allReady j)
  refine ⟨fun j => ?_, trained_units waves orthogonal parts dimensions settles⟩
  obtain ⟨rest, restParts, rest_ne, form⟩ := exists_unfinished waves orthogonal parts dimensions j
    fun l _ => settles l
  have isReady := allReady j
  rw [meets, form] at isReady
  obtain ⟨i, unit, single, tends⟩ := settle rest restParts _ isReady
  refine ⟨?_, ?_, fun round => ?_⟩
  · simp only [form]
    rwa [findLimit, tends.limUnder_eq]
  · rw [form, findLimit, tends.limUnder_eq]
    exact single.writes waves orthogonal
  · rw [form, table]
    rw [table] at isReady
    exact Ready.continuousAt_alternation isReady restParts waves orthogonal.mass_pos round

/-- A layer of two units on the diagonal table with two places. -/
example := ae_layer_finds_characters (width := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2))

end Transformer.TwoBases.SelfFound
