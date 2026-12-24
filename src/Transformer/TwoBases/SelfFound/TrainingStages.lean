module

public import Transformer.TwoBases.SelfFound.TrainingNetwork

/-!
# Each stage of the training finds one basis

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the two trainings of `TrainingNetwork` with the rule `alternation` of `TrainingDefs`.

* `ae_first_finds_dirichlet`: stage one, from almost every choice of the starts of its `97` units,
  ends with one Dirichlet character in the denominator of every unit. Every character is found: the
  trivial one twice, for the numerator `0` stands apart, and every other one once. The frozen
  outputs are exactly `1` in the channel of `a / b` and `0` elsewhere.
  `SingleWave.quotient` reads the three functions of such a unit.
* `ae_second_finds_waves`: stage two, from almost every choice of the starts of its `97` units,
  ends with one additive wave in every unit, each wave once, and reproduces the labels of all
  questions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Stages : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The output of an exact first layer: `1` in the channel of `a / b` and `0` elsewhere. -/
def exactOutput (pair : Pair) (channel : ZMod 97) : ℂ :=
  if channel = pair.1 / (pair.2 : ZMod 97) then 1 else 0

lemma isOrthogonal_numeratorInput :
    IsOrthogonal (fun (i : ZMod 97) numerator => numeratorInput numerator i) ((1 : ℕ) : ℝ) :=
  isOrthogonal_place (place := id) one_pos fun i => by simp [filter_eq']

lemma quotientLabels_eq : quotientLabels = formData numeratorInput
    (fun (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) =>
      conj (character (denominator : ZMod 97))) quotientPart := by
  refine Eq.trans ?_ (formData_place (id : ZMod 97 → ZMod 97) _ _).symm
  funext numerator denominator candidate
  rw [formTable_quotient, quotientLabels, answer, add_zero]
  rfl

lemma sum_trace_quotientPart : ∑ character, (quotientPart character).trace = (97 : ℕ) := by
  have h (x : ZMod 97) : ∑ character, quotientPart character x x = 1 := by
    have table := formTable_quotient x 1 x
    simpa [formTable] using table
  simp only [trace, diag_apply]
  rw [sum_comm]
  simp [h]

/-- Every quotient belongs to `96` pairs. -/
lemma card_quotient (quotient : ZMod 97) :
    #{pair : Pair | pair.1 / (pair.2 : ZMod 97) = quotient} = 96 := by
  have h : (univ.filter fun pair : Pair => pair.1 / (pair.2 : ZMod 97) = quotient) =
      univ.image fun denominator : (ZMod 97)ˣ => (quotient * denominator, denominator) := by
    ext ⟨numerator, denominator⟩
    simp only [mem_filter, mem_univ, true_and, mem_image, Prod.mk.injEq]
    rw [div_eq_iff denominator.ne_zero]
    constructor
    · exact fun h => ⟨denominator, h.symm, rfl⟩
    · rintro ⟨other, h, rfl⟩
      exact h.symm
  rw [h, card_image_of_injective _ fun first second h => (Prod.mk.inj h).2, card_univ,
    ZMod.card_units]

lemma isOrthogonal_exactOutput :
    IsOrthogonal (fun (i : ZMod 97) pair => exactOutput pair i) ((96 : ℕ) : ℝ) :=
  isOrthogonal_place (by norm_num) card_quotient

lemma allLabels_eq : allLabels = formData exactOutput
    (fun (wave : AddChar (ZMod 97) ℂ) (summand : ZMod 97) => wave summand) sumPart := by
  refine Eq.trans ?_ (formData_place (fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) _ _).symm
  funext pair summand candidate
  rw [formTable_sum, allLabels, answer]

/-- **What a unit with a single character of a quotient computes**: the conjugate of the character
in the denominator, the character in the numerator, and for the answer the conjugate of what it
computes for the numerator. Only the trivial character leaves the numerator `0` free. -/
lemma SingleWave.quotient {character : MulChar (ZMod 97) ℂ}
    {unit : ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)}
    (single : SingleWave (fun (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) =>
      conj (character (denominator : ZMod 97))) quotientPart character unit) :
    (∃ scale : ℂ, scale ≠ 0 ∧ ∀ denominator : (ZMod 97)ˣ,
      unit.2.1 denominator = scale * conj (character (denominator : ZMod 97))) ∧
    (∃ scale : ℂ, (character = 1 ∨ scale ≠ 0 ∧ unit.1 0 = 0) ∧
      ∀ numerator ≠ 0, unit.1 numerator = scale * character numerator) ∧
    ∃ scale : ℂ, scale ≠ 0 ∧ ∀ answer, unit.2.2 answer = scale * conj (unit.1 answer) := by
  refine ⟨?_, ⟨(96 : ℂ)⁻¹ * ∑ x, conj (character x) * unit.1 x, ?_⟩, ?_⟩
  · obtain ⟨scale, scale_ne, right⟩ := single.right
    exact ⟨scale, scale_ne, fun denominator => by rw [right]; rfl⟩
  · have values (numerator : ZMod 97) (nonzero : numerator ≠ 0) : unit.1 numerator =
        (96 : ℂ)⁻¹ * (∑ x, conj (character x) * unit.1 x) * character numerator := by
      rw [← congrFun single.within numerator]
      simp only [quotientPart, mulVec, dotProduct, of_apply, nonzero, false_and, and_false,
        ite_false, add_zero]
      rw [mul_assoc, sum_mul, mul_sum]
      exact sum_congr rfl fun x _ => by ring
    refine ⟨or_iff_not_imp_left.mpr fun nontrivial => ?_, values⟩
    have zero : unit.1 0 = 0 := by
      rw [← congrFun single.within 0]
      simp [quotientPart, mulVec, dotProduct, nontrivial, MulChar.map_zero]
    refine ⟨fun scale_zero => single.nonzero (funext fun numerator => ?_), zero⟩
    obtain rfl | nonzero := eq_or_ne numerator 0
    · exact zero
    · rw [values numerator nonzero, scale_zero, zero_mul]
      rfl
  · obtain ⟨scale, scale_ne, out⟩ := single.out
    exact ⟨scale, scale_ne, fun answer => by rw [out]; rfl⟩

/-- The second unit of the trivial character: it answers `0` when the numerator is `0`. -/
example := SingleWave.quotient (character := 1)
  (unit := (Pi.single 0 1, fun _ => 1, Pi.single 0 1))
  ⟨by
    rw [mulVec_single_one]
    funext numerator
    obtain rfl | h := eq_or_ne numerator 0 <;> simp [quotientPart, MulChar.map_zero, *],
    by simp, ⟨1, one_ne_zero, by funext denominator; simp⟩,
    ⟨1, one_ne_zero, by funext q; obtain rfl | h := eq_or_ne q 0 <;> simp [*]⟩⟩

/-- **Stage one finds the Dirichlet characters.** -/
theorem ae_first_finds_dirichlet :
    ∀ᵐ start : FirstLayer,
      let first := trained numeratorInput quotientLabels (findLimit alternation start)
      (∀ j, CanStop numeratorInput quotientLabels alternation start j) ∧
      (∃ character : Fin 97 → MulChar (ZMod 97) ℂ,
        (∀ j, (∃ scale : ℂ, scale ≠ 0 ∧ ∀ b : (ZMod 97)ˣ,
            (first j).2.1 b = scale * conj (character j (b : ZMod 97))) ∧
          (∃ scale : ℂ, (character j = 1 ∨ scale ≠ 0 ∧ (first j).1 0 = 0) ∧
            ∀ a ≠ 0, (first j).1 a = scale * character j a) ∧
          ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (first j).2.2 q = scale * conj ((first j).1 q)) ∧
        ∀ some, #{j | character j = some} = if some = 1 then 2 else 1) ∧
      firstOutput first = exactOutput := by
  have h := ae_layer_finds_characters isOrthogonal_denominator isOrthogonal_numeratorInput
    isParts_quotient sum_trace_quotientPart
  rw [← quotientLabels_eq] at h
  filter_upwards [h] with start hstart
  obtain ⟨canStop, character, single, count, fits⟩ := hstart
  refine ⟨canStop, ⟨character, fun j => (single j).quotient,
    fun some => ?_⟩, ?_⟩
  · have := count some
    rw [trace_quotientPart] at this
    split_ifs at this ⊢ <;> exact_mod_cast this
  · funext pair channel
    have value := congrFun (congrFun (congrFun fits pair.1) pair.2) channel
    rw [quotientLabels, answer, add_zero] at value
    rw [exactOutput, ← value, firstOutput]
    simp [contribution, numeratorInput]

/-- **Stage two finds the additive waves.** -/
theorem ae_second_finds_waves :
    ∀ᵐ start : SecondLayer,
      let second := trained exactOutput allLabels (findLimit alternation start)
      (∀ unit, CanStop exactOutput allLabels alternation start unit) ∧
      (∃ wave : Fin 97 ≃ AddChar (ZMod 97) ℂ, ∀ unit,
        (∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, (second unit).1 x = scale * wave unit x) ∧
        (∃ scale : ℂ, scale ≠ 0 ∧ ∀ c, (second unit).2.1 c = scale * wave unit c) ∧
        ∃ scale : ℂ, scale ≠ 0 ∧ ∀ q, (second unit).2.2 q = scale * conj (wave unit q)) ∧
      ∑ unit, contribution exactOutput (second unit) = allLabels := by
  have dimensions : ∑ wave : AddChar (ZMod 97) ℂ, (sumPart wave).trace = (97 : ℕ) := by
    simp [trace_sumPart, AddChar.card_eq]
  have h := ae_layer_finds_characters isOrthogonal_character isOrthogonal_exactOutput
    isParts_sum dimensions
  rw [← allLabels_eq] at h
  filter_upwards [h] with start hstart
  obtain ⟨canStop, wave, single, count, fits⟩ := hstart
  have surjective : Function.Surjective wave := fun some => by
    have := count some
    rw [trace_sumPart] at this
    have positive : #{j | wave j = some} ≠ 0 := by
      intro zero
      rw [zero] at this
      norm_num at this
    obtain ⟨j, hj⟩ := card_ne_zero.mp positive
    exact ⟨j, by simpa using hj⟩
  have bijective : Function.Bijective wave := (Fintype.bijective_iff_surjective_and_card wave).mpr
    ⟨surjective, by rw [AddChar.card_eq, ZMod.card, Fintype.card_fin]⟩
  exact ⟨canStop, ⟨Equiv.ofBijective wave bijective, fun unit => (single unit).sum⟩, fits⟩

end Transformer.TwoBases.SelfFound
