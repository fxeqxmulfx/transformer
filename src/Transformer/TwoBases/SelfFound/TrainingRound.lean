module

public import Transformer.TwoBases.SelfFound.TrainingAlternate

/-!
# The run of one unit, solved in the coordinates of the characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

`growth` is the recurrence of one character: the component of the function of the first input is
multiplied by the square of the amount in the function of the second, and that amount by its own
square and the square of the component. `iterate_alternate` proves that the run is this recurrence
in every character apart, followed by scaling to size `1`: the directions and the phases of the
start stay for ever.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

/-- The two factors by which a component of size `first` in the function of the first input and an
amount of size `second` in the function of the second input have grown after a number of rounds,
up to a scale common to all characters. -/
def growth (first second : ℝ) : ℕ → ℝ × ℝ
  | 0 => (1, 1)
  | round + 1 =>
    let now := growth first second round
    (now.1 * (now.2 * second) ^ 2, now.2 * (now.2 * second) ^ 2 * (now.1 * first) ^ 2)

/-- The functions of a unit after the next round, before scaling to size `1`: components in the
directions `direction i`, phases `phase i`, and the factors `growth` so far. -/
noncomputable def nextUnit (wave : I → B → ℂ) (direction : I → A → ℂ) (phase : I → ℂ)
    (factor : I → ℝ × ℝ) : ProductUnit A B A :=
  (∑ i, (((factor i).1 * ((factor i).2 * ‖phase i‖) ^ 2 : ℝ) : ℂ) • direction i,
    ∑ i, ((((factor i).2 * ((factor i).2 * ‖phase i‖) ^ 2 *
      ((factor i).1 * size (direction i)) ^ 2 : ℝ) : ℂ) * phase i) • wave i,
    star (∑ i, ((((factor i).1 * (factor i).2 : ℝ) : ℂ) * phase i) • direction i))

/-- The unit has the given directions and phases, grown by the given factors, up to scale. -/
structure HasFactors (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (direction : I → A → ℂ)
    (phase : I → ℂ) (factor : I → ℝ × ℝ) (unit : ProductUnit A B A) : Prop where
  /-- The components of the function of the first input. -/
  left : ∃ scale : ℝ, 0 < scale ∧
    ∀ i, part i *ᵥ unit.1 = ((scale * (factor i).1 : ℝ) : ℂ) • direction i
  /-- The amounts in the function of the second input. -/
  right : ∃ scale : ℝ, 0 < scale ∧
    ∀ i, amount wave unit.2.1 i = ((scale * (factor i).2 : ℝ) : ℂ) * phase i

variable {direction : I → A → ℂ} {phase : I → ℂ} {factor : I → ℝ × ℝ} {unit : ProductUnit A B A}

/-- **One round multiplies each character apart.** -/
lemma alternate_eq (parts : IsParts part) (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain)
    (directions : ∀ i j, part i *ᵥ direction j = if i = j then direction j else 0)
    (factors : HasFactors wave part direction phase factor unit)
    {leader : I} (direction_ne : direction leader ≠ 0) (phase_ne : phase leader ≠ 0)
    (first_ne : (factor leader).1 ≠ 0) (second_ne : (factor leader).2 ≠ 0) :
    alternate ((gain : ℂ) • formTable wave part) unit =
        (normalized (nextUnit wave direction phase factor).1,
          normalized (nextUnit wave direction phase factor).2.1,
          normalized (nextUnit wave direction phase factor).2.2) ∧
      HasFactors wave part direction phase (fun i =>
        ((factor i).1 * ((factor i).2 * ‖phase i‖) ^ 2,
          (factor i).2 * ((factor i).2 * ‖phase i‖) ^ 2 *
            ((factor i).1 * size (direction i)) ^ 2))
        (alternate ((gain : ℂ) • formTable wave part) unit) ∧
      (nextUnit wave direction phase factor).1 ≠ 0 ∧
      (nextUnit wave direction phase factor).2.1 ≠ 0 ∧
      (nextUnit wave direction phase factor).2.2 ≠ 0 := by
  obtain ⟨leftScale, leftScale_pos, left⟩ := factors.left
  obtain ⟨rightScale, rightScale_pos, right⟩ := factors.right
  let combined : A → ℂ :=
    ∑ i, ((((factor i).1 * (factor i).2 : ℝ) : ℂ) * phase i) • direction i
  let newLeft := (nextUnit wave direction phase factor).1
  let newRight := (nextUnit wave direction phase factor).2.1
  have part_combined (i : I) : part i *ᵥ combined =
      ((((factor i).1 * (factor i).2 : ℝ) : ℂ) * phase i) • direction i :=
    mulVec_sum_direction directions _ i
  have part_left (i : I) : part i *ᵥ newLeft =
      (((factor i).1 * ((factor i).2 * ‖phase i‖) ^ 2 : ℝ) : ℂ) • direction i :=
    mulVec_sum_direction directions _ i
  have amount_right (i : I) : amount wave newRight i = _ * (mass : ℂ) :=
    amount_sum_wave waves _ i
  have phase_pos : 0 < ‖phase leader‖ := norm_pos_iff.mpr phase_ne
  have direction_pos : 0 < size (direction leader) := size_pos direction_ne
  have combined_ne : combined ≠ 0 := fun h => by
    have := part_combined leader
    rw [h, mulVec_zero] at this
    exact smul_ne_zero (mul_ne_zero (Complex.ofReal_ne_zero.mpr (mul_ne_zero first_ne second_ne))
      phase_ne) direction_ne this.symm
  have left_ne : newLeft ≠ 0 := fun h => by
    have := part_left leader
    rw [h, mulVec_zero] at this
    exact smul_ne_zero (Complex.ofReal_ne_zero.mpr (by positivity)) direction_ne this.symm
  have right_ne : newRight ≠ 0 := fun h => by
    have := amount_right leader
    rw [h] at this
    refine mul_ne_zero (mul_ne_zero (Complex.ofReal_ne_zero.mpr ?_) phase_ne)
      (Complex.ofReal_ne_zero.mpr waves.mass_pos.ne') (this.symm.trans (by simp [amount]))
    positivity
  have out : normalized (pullAnswer ((gain : ℂ) • formTable wave part) unit.1 unit.2.1) =
      star (normalized combined) := by
    have sum : ∑ i, amount wave unit.2.1 i • part i *ᵥ unit.1 =
        ((rightScale * leftScale : ℝ) : ℂ) • combined := by
      simp only [left, right, combined, smul_sum, smul_smul]
      refine sum_congr rfl fun i _ => ?_
      congr 1
      push_cast
      ring
    rw [pullAnswer_form parts, normalized_smul gain_pos, normalized_star, sum,
      normalized_smul (mul_pos rightScale_pos leftScale_pos)]
  have left_eq : normalized (pullLeft ((gain : ℂ) • formTable wave part) unit.2.1
      (star (normalized combined))) = normalized newLeft := by
    have sum : ∑ i, conj (amount wave unit.2.1 i) • part i *ᵥ normalized combined =
        ((rightScale * (size combined)⁻¹ : ℝ) : ℂ) • newLeft := by
      simp only [right, normalized, mulVec_smul, part_combined, newLeft, nextUnit, smul_sum,
        smul_smul]
      refine sum_congr rfl fun i _ => ?_
      congr 1
      have square := Complex.conj_mul' (phase i)
      simp only [map_mul, Complex.conj_ofReal]
      push_cast
      linear_combination (rightScale * (factor i).2 * (size combined : ℂ)⁻¹ * (factor i).1 *
        (factor i).2) * square
    rw [pullLeft_form, star_star, normalized_smul gain_pos, sum,
      normalized_smul (mul_pos rightScale_pos (inv_pos.mpr (size_pos combined_ne)))]
  have right_eq : normalized (pullRight ((gain : ℂ) • formTable wave part) (normalized newLeft)
      (star (normalized combined))) = normalized newRight := by
    have sum : ∑ i, (star (normalized newLeft) ⬝ᵥ part i *ᵥ normalized combined) • wave i =
        (((size newLeft)⁻¹ * (size combined)⁻¹ : ℝ) : ℂ) • newRight := by
      simp only [newRight, nextUnit, smul_sum, smul_smul]
      refine sum_congr rfl fun i _ => ?_
      rw [star_dotProduct_part parts, normalized, normalized, mulVec_smul, mulVec_smul,
        part_combined, part_left, smul_smul, smul_smul, star_smul, smul_dotProduct,
        dotProduct_smul, star_dotProduct_self]
      congr 1
      simp only [RCLike.star_def, map_mul, map_inv₀, Complex.conj_ofReal, smul_eq_mul]
      push_cast
      ring
    rw [pullRight_form, star_star, normalized_smul gain_pos, sum,
      normalized_smul (mul_pos (inv_pos.mpr (size_pos left_ne))
        (inv_pos.mpr (size_pos combined_ne)))]
  have all : alternate ((gain : ℂ) • formTable wave part) unit =
      (normalized newLeft, normalized newRight, star (normalized combined)) := by
    simp only [alternate, out, left_eq, right_eq]
  rw [all]
  refine ⟨by rw [← normalized_star]; rfl, ⟨?_, ?_⟩, left_ne, right_ne,
    fun h => combined_ne (star_eq_zero.mp h)⟩
  · refine ⟨(size newLeft)⁻¹, inv_pos.mpr (size_pos left_ne), fun i => ?_⟩
    rw [normalized, mulVec_smul, part_left, smul_smul]
    push_cast
    rfl
  · refine ⟨(size newRight)⁻¹ * mass,
      mul_pos (inv_pos.mpr (size_pos right_ne)) waves.mass_pos, fun i => ?_⟩
    have h : amount wave (normalized newRight) i =
        ((size newRight : ℂ)⁻¹) * amount wave newRight i := by
      simp only [amount, normalized, Pi.smul_apply, smul_eq_mul, mul_sum]
      exact sum_congr rfl fun b _ => by ring
    rw [h, amount_right]
    push_cast
    ring

/-- One round on a unit of the diagonal table that answers at one place. -/
example := alternate_eq (unit := diagonalUnit (0 : Fin 2)) (leader := 0) isParts_diagonal
  isOrthogonal_diagonal one_pos
  (direction := fun i => diagonalPart i *ᵥ (diagonalUnit (0 : Fin 2)).1)
  (phase := amount diagonalWave (diagonalUnit (0 : Fin 2)).2.1) (factor := fun _ => (1, 1))
  (isParts_diagonal.mulVec_component _) ⟨⟨1, one_pos, by simp⟩, ⟨1, one_pos, by simp⟩⟩
  (by rw [(singleWave_diagonal 0).within]; exact (singleWave_diagonal 0).nonzero)
  (by simp [amount, diagonalWave, diagonalUnit, Pi.single_apply]) one_ne_zero one_ne_zero

end Transformer.TwoBases.SelfFound
