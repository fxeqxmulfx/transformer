module

public import Transformer.TwoBases.SelfFound.SpeedDecay
public import Transformer.TwoBases.SelfFound.SpeedPiece

/-!
# What a unit that is trained for finitely many steps hands on

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer`.

`near_takeOut`: when at most a quarter is missing, what the unit leaves of its residual is near a
table of the same form, with one dimension less. `slack_next_le`: after enough steps the next unit
gets a residual whose distance from an exact one is at most `growthOf reach` times larger.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

/-- How much farther from an exact residual one unit takes the layer. -/
def growthOf (reach : ℝ) : ℝ := 6 * reach ^ 3

variable {featureMass mass gap error total rate : ℝ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {unit : ProductUnit A B A}

/-- **What a unit with little missing leaves** is near a table of the same form with one dimension
less. -/
lemma near_takeOut (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (near : IsNear features other (formData features wave part) residual gap error)
    (gap_nonneg : 0 ≤ gap) (quarter : missing wave part mass unit ≤ mass / 8) {rest : ℝ}
    (rest_nonneg : 0 ≤ rest) (won : 5 * (featureMass * missing wave part mass unit) ≤ rest ^ 2) :
    ∃ i function, part i *ᵥ function = function ∧ function ≠ 0 ∧
      IsNear features other (formData features wave (takeOut part i function))
        (residual - contribution other unit) gap (error + 3 / 2 * √mass * gap + rest) := by
  obtain ⟨i, led⟩ := isLed_of_missing parts waves quarter
  obtain ⟨nonzero, close⟩ := norm_sub_piece_sq_le parts waves orthogonal led
  refine ⟨i, part i *ᵥ unit.1, ?_, nonzero, near.features, ?_⟩
  · rw [mulVec_mulVec, parts.mul_self]
  set piece := formData features wave (Pi.single i (lineOf (part i *ᵥ unit.1))) with piece_eq
  have close_le : ‖tensorOf (contribution features unit) - tensorOf piece‖ ≤ rest :=
    le_of_abs_le (abs_le_of_sq_le_sq (close.trans won) rest_nonneg)
  have wrong : ‖tensorOf (contribution other unit) - tensorOf (contribution features unit)‖ ≤
      gap * volume3 unit := by
    have h := near.isTriple.norm_le (vectorsOf unit).1 (vectorsOf unit).2.1 (vectorsOf unit).2.2
    have same : tensorOf (contribution other unit) - tensorOf (contribution features unit) =
        formOf (other - features) (vectorsOf unit).1 (vectorsOf unit).2.1 (vectorsOf unit).2.2 := by
      rw [← formOf_vectorsOf, formOf_split features other, formOf_vectorsOf, add_sub_cancel_left]
    rw [same]
    exact h.trans_eq (congrArg _ (volumeOf_vectorsOf unit))
  have volume_le := mul_le_mul_of_nonneg_left led.volume_le gap_nonneg
  have split : tensorOf (residual - contribution other unit -
      formData features wave (takeOut part i (part i *ᵥ unit.1))) =
        tensorOf (residual - formData features wave part) -
          (tensorOf (contribution other unit) - tensorOf (contribution features unit)) -
            (tensorOf (contribution features unit) - tensorOf piece) := by
    rw [← formData_sub_piece, ← piece_eq]
    simp only [tensorOf_sub]
    abel
  rw [split]
  refine (norm_sub_le _ _).trans (add_le_add ((norm_sub_le _ _).trans
    (add_le_add near.residual (wrong.trans volume_le))) close_le) |>.trans_eq ?_
  ring

section Numbers

variable (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
  (slight : IsSlight gap error (reachOf total 5))

include numbers total_nonneg slight

/-- **How the distance from an exact residual grows from one unit to the next**, when `rest` bounds
what the steps have not yet won. -/
lemma slack_next_le {rest : ℝ} (rest_nonneg : 0 ≤ rest) :
    √(5 * floorOf mass gap error (reachOf total 5)) ≤
        28 / 5 * (reachOf total 5 ^ 3 * slackOf gap error (reachOf total 5)) ∧
      slackOf gap (error + 3 / 2 * √mass * gap + (rest + 28 / 5 *
          (reachOf total 5 ^ 3 * slackOf gap error (reachOf total 5)))) (reachOf total 5) + rest ≤
        growthOf (reachOf total 5) * (slackOf gap error (reachOf total 5) + rest) := by
  obtain ⟨-, positive, large⟩ := reach_facts total_nonneg
  obtain ⟨-, root_ge, root_le⟩ := numbers.root_mem
  have mass_pos : 0 < mass := by linarith [numbers.mass_ge]
  have gap_nonneg := slight.gap_nonneg
  have error_nonneg := slight.error_nonneg
  have slack_eq : slackOf gap error (reachOf total 5) = error + gap * reachOf total 5 ^ 3 := rfl
  set cube := reachOf total 5 ^ 3
  set slack := slackOf gap error (reachOf total 5)
  have wide : 0 ≤ gap * cube := mul_nonneg gap_nonneg (by linarith)
  have slack_nonneg : 0 ≤ slack := by linarith
  constructor
  · refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    have own : floorOf mass gap error (reachOf total 5) = 600 * (cube * slack) ^ 2 / mass := rfl
    rw [own, mul_div_assoc', div_le_iff₀ mass_pos]
    have := mul_le_mul_of_nonneg_left numbers.mass_ge (sq_nonneg (cube * slack))
    linarith [sq_nonneg (cube * slack)]
  · have one : √mass * gap ≤ 56 / 5 * gap := mul_le_mul_of_nonneg_right root_le gap_nonneg
    have two := mul_le_mul_of_nonneg_left large gap_nonneg
    have three := mul_le_mul_of_nonneg_right large slack_nonneg
    have four := mul_le_mul_of_nonneg_right large rest_nonneg
    have next : slackOf gap (error + 3 / 2 * √mass * gap + (rest + 28 / 5 * (cube * slack)))
        (reachOf total 5) =
      error + 3 / 2 * √mass * gap + (rest + 28 / 5 * (cube * slack)) + gap * cube := rfl
    have growth : growthOf (reachOf total 5) = 6 * cube := rfl
    rw [next, growth]
    linarith

end Numbers

end Transformer.TwoBases.SelfFound
