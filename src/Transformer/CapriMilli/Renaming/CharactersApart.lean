module

public import Mathlib.NumberTheory.DirichletCharacter.Bounds
public import Transformer.CapriMilli.Renaming.Characters

/-!
# Capri-Milli v3: what the symmetry of the waves leaves open for the characters

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`), item 5: "the map multiplies each character's part by a phase `χ(m)` and leaves
its size, so *which* characters there are, and how strong, is the same for a run and its image";
`experiments/capri_milli_convergence/tracks/characters.md` (commit `d9a5a7d85`, branch
`why-characters`), which counts a character "with its mirror". The theorems are not in the source.

When `b` has rows of its own (`Apart`), the renaming by `m` carries the task `a / b + c` to itself
and moves the quotient `x` to `m x`. All waves are then as likely. For the characters of `x` it
gives less:

* the part of the character `χ` in a function of `x` gets the phase `conj χ(m)`
  (`characterPart_moved`), so the law of this part, after every update, is kept when it is turned by
  such a phase (`chance_characterPart_apart`);
* the power of `χ` stays (`characterPower_moved`). So the symmetry carries no character to another
  one, and does not make two of them as likely.

The numbers of the network are real, and a real function of `x` has the same power at `χ` and at the
mirror `χ⁻¹` (`characterPower_inv`). So the choice is one among pairs `χ, χ⁻¹`. The symmetry does
not decide it: `turned_character_family` is a law of real functions of `x` that all multiplications
keep, and in which one given pair always has all the power. An uneven choice among the pairs would
not contradict the symmetry, and an uneven choice among the waves would. The family is written by
hand; that a training finds such functions is not said.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open ComplexConjugate
open Capri (Channel)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases (pairQuestion)

variable {shape : Shape} {position channel : Type*} [Fintype position] [Fintype channel]

/-- The part of a character in one number of a reading: `∑ x, conj χ(x) reading x`. The character is
`0` at `x = 0`. -/
noncomputable def characterPart (character : DirichletCharacter ℂ 97)
    (reading : ZMod 97 → channel → ℂ) (place : channel) : ℂ :=
  ∑ quotient, conj (character quotient) * reading quotient place

/-- The power of a character in a reading. -/
noncomputable def characterPower (character : DirichletCharacter ℂ 97)
    (reading : ZMod 97 → channel → ℂ) : ℝ :=
  ∑ place, ‖characterPart character reading place‖ ^ 2

omit [Fintype channel] in
/-- **When the quotients are multiplied by `m`, the part of `χ` is multiplied by `conj χ(m)`.** -/
theorem characterPart_moved (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ)
    {first second : ZMod 97 → channel → ℂ}
    (moved : ∀ quotient, second (multiplier * quotient) = first quotient) (place : channel) :
    characterPart character second place =
      conj (character multiplier) * characterPart character first place := by
  unfold characterPart
  rw [← Equiv.sum_comp (Units.mulLeft multiplier), Finset.mul_sum]
  refine Finset.sum_congr rfl fun quotient _ => ?_
  rw [Units.mulLeft_apply, moved, map_mul, map_mul, mul_assoc]

/-- **The power of every character stays.** -/
theorem characterPower_moved (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ)
    {first second : ZMod 97 → channel → ℂ}
    (moved : ∀ quotient, second (multiplier * quotient) = first quotient) :
    characterPower character second = characterPower character first := by
  refine Finset.sum_congr rfl fun place _ => ?_
  rw [characterPart_moved character multiplier moved, norm_mul, RCLike.norm_conj,
    character.unit_norm_eq_one, one_mul]

/-- With rows of its own for `b` the renaming by `m` moves the quotient `x` to `m x`. -/
theorem quotientReading_apart (multiplier : (ZMod 97)ˣ) (activation : ℝ → ℝ) (depth : ℕ)
    (place : Fin 3) (weights : Weights (apartShape shape)) (quotient : ZMod 97) :
    quotientReading activation apartLesson depth place (renamed (apartNames multiplier) weights)
        (multiplier * quotient) =
      quotientReading activation apartLesson depth place weights quotient := by
  refine quotientReading_moved ((Equiv.refl _).prodCongr (Units.mulLeft multiplier))
    (fun rest => ?_) activation depth place weights
  rw [← apartLesson_moved]
  refine congrArg _ (Prod.ext (Prod.ext ?_ (one_mul _).symm) rfl)
  change (multiplier : ZMod 97) * quotient * rest.1 =
    ((multiplier * 1 : (ZMod 97)ˣ) : ZMod 97) * (quotient * rest.1)
  rw [mul_one, mul_assoc]

/-- **What the symmetry gives for a character: its phase.** With rows of its own for `b`, after
every update and at every position, the part of `χ` in the function of the quotient has the law of
the same part turned by `conj χ(m)`, for every `m`. The theorem does not speak of its size, nor of
two characters. -/
theorem chance_characterPart_apart (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ)
    (recipe : Recipe position) (step depth : ℕ) (place : Fin 3)
    (channel : Channel (apartShape shape).toShape) (property : ℂ → Prop) :
    let part (weights : Weights (apartShape shape)) : ℂ := characterPart character
      (fun quotient other => (quotientReading recipe.activation apartLesson depth place weights
        quotient other : ℂ)) channel
    trainedChance recipe apartLesson step (fun weights => property (part weights)) =
      trainedChance recipe apartLesson step fun weights =>
        property (conj (character multiplier) * part weights) := by
  intro part
  have turned (weights : Weights (apartShape shape)) :
      part (renamed (apartNames multiplier) weights) =
        conj (character multiplier) * part weights :=
    characterPart_moved character multiplier (fun quotient => funext fun other =>
      congrArg (fun number : ℝ => (number : ℂ)) (congrFun (quotientReading_apart multiplier
        recipe.activation depth place weights quotient) other)) channel
  rw [trainedChance_renamed (apartNames multiplier) (pairOf_moved multiplier 1)
    (apartLesson_moved multiplier)]
  simp only [turned]

/-- **A real function has the same power at a character and at its mirror.** -/
theorem characterPower_inv (character : DirichletCharacter ℂ 97)
    (reading : ZMod 97 → channel → ℝ) :
    characterPower character⁻¹ (fun quotient place => (reading quotient place : ℂ)) =
      characterPower character fun quotient place => (reading quotient place : ℂ) := by
  refine Finset.sum_congr rfl fun place _ => congrArg (· ^ 2) ?_
  rw [← RCLike.norm_conj, characterPart, characterPart, map_sum]
  refine congrArg _ (Finset.sum_congr rfl fun quotient _ => ?_)
  rw [map_mul, RCLike.conj_conj, ← MulChar.star_apply', RCLike.star_def, Complex.conj_ofReal]

/-- **A law that all multiplications keep can have one pair of characters always.** Take the `96`
real functions `x ↦ Re χ(n x)`, each as likely. Multiplying `x` by any `m` permutes them, so every
property has the same number of them before and after. And yet in each of them `χ` has power, and
all characters but `χ` and its mirror `χ⁻¹` have none. -/
theorem turned_character_family (character : DirichletCharacter ℂ 97) :
    let family (turn : (ZMod 97)ˣ) : ZMod 97 → Unit → ℝ := fun quotient _ =>
      (character (turn * quotient)).re
    (∀ (multiplier : (ZMod 97)ˣ) (property : (ZMod 97 → Unit → ℝ) → Prop) [DecidablePred property],
      (Finset.univ.filter fun turn => property fun quotient =>
          family turn (multiplier * quotient)).card =
        (Finset.univ.filter fun turn => property (family turn)).card) ∧
      ∀ turn,
        0 < characterPower character (fun quotient place => (family turn quotient place : ℂ)) ∧
        ∀ other, other ≠ character → other ≠ character⁻¹ →
          characterPower other (fun quotient place => (family turn quotient place : ℂ)) = 0 := by
  intro family
  have product (other : DirichletCharacter ℂ 97) (turn : (ZMod 97)ˣ) :
      characterPart other (fun quotient place => (family turn quotient place : ℂ)) () =
        (character turn * ∑ quotient, (other⁻¹ * character) quotient +
          character⁻¹ turn * ∑ quotient, (other⁻¹ * character⁻¹) quotient) / 2 := by
    rw [characterPart, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.sum_div]
    refine Finset.sum_congr rfl fun quotient _ => ?_
    simp only [family, Complex.re_eq_add_conj, MulChar.mul_apply, map_mul, ← MulChar.star_apply',
      RCLike.star_def]
    ring
  refine ⟨fun multiplier property _ => ?_, fun turn => ⟨?_, fun other first second => ?_⟩⟩
  · refine Finset.card_equiv (Equiv.mulRight multiplier) fun turn => ?_
    have same : (fun quotient => family turn (multiplier * quotient)) =
        family (turn * multiplier) := by
      funext quotient _
      simp only [family, Units.val_mul, mul_assoc]
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, same, Equiv.coe_mulRight]
  · have whole : ∑ quotient, (1 : DirichletCharacter ℂ 97) quotient = 96 := by
      rw [MulChar.sum_one_eq_card_units, TwoBases.card_units97]
      norm_num
    have size := character.unit_norm_eq_one turn
    rw [characterPower, Fintype.sum_unique, PUnit.default_eq_unit, product, inv_mul_cancel, whole]
    refine pow_pos (norm_pos_iff.2 fun zero => ?_) 2
    have nonzero : character turn ≠ 0 := norm_pos_iff.1 (size ▸ one_pos)
    by_cases double : character⁻¹ * character⁻¹ = 1
    · rw [double, whole, inv_eq_of_mul_eq_one_left double |>.symm.trans (inv_inv _)] at zero
      exact nonzero (by linear_combination zero / 96)
    · rw [MulChar.sum_eq_zero_of_ne_one double] at zero
      exact nonzero (by linear_combination zero / 48)
  · have plain : other⁻¹ * character ≠ 1 := fun same => first (inv_mul_eq_one.1 same)
    have mirror : other⁻¹ * character⁻¹ ≠ 1 := fun same => second (inv_mul_eq_one.1 same)
    rw [characterPower, Fintype.sum_unique, PUnit.default_eq_unit, product,
      MulChar.sum_eq_zero_of_ne_one plain, MulChar.sum_eq_zero_of_ne_one mirror]
    norm_num

/-! The witnesses: the function that is `1` at the quotient `1` and `0` elsewhere, moved by `m`, and
the state at `b` before the last block, for the recorded blocks and recipe after the last update. -/

example (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ) :=
  characterPart_moved character multiplier
    (first := fun quotient (_ : Unit) => if quotient = 1 then (1 : ℂ) else 0)
    (second := fun quotient _ => if ↑multiplier⁻¹ * quotient = 1 then 1 else 0)
    (fun quotient => by simp only [Units.inv_mul_cancel_left]) ()

example (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ) :=
  characterPower_moved character multiplier
    (first := fun quotient (_ : Unit) => if quotient = 1 then (1 : ℂ) else 0)
    (second := fun quotient _ => if ↑multiplier⁻¹ * quotient = 1 then 1 else 0)
    fun quotient => by simp only [Units.inv_mul_cancel_left]

example (character : DirichletCharacter ℂ 97) (multiplier : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ)
    (channel : Channel (apartShape trainedShape).toShape) (property : ℂ → Prop) :=
  chance_characterPart_apart (shape := trainedShape) character multiplier (recordedRecipe places)
    441047 3 1 channel property

end Transformer.CapriMilli.Renaming
