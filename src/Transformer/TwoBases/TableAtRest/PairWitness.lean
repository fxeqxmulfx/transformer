module

public import Transformer.TwoBases.SelfFound.SizeThree
public import Transformer.TwoBases.TableAtRest.Turn
public import Mathlib.Data.ZMod.Basic

/-!
# Two units that write the same at a local minimum, for the hypotheses

Source: the hypotheses of `slope_crossed_eq_zero` (`Turn.lean`). For two numbers, the loss
`(determinant − 2)²` of the scores of the candidate `0` and the decay `2`, two units of length one
whose reads stand at right angles are a local minimum, and both write a one at the candidate `0`.

* `determinant_le`: with two units the determinant of the scores of the candidate `0` is at most the
  cube of a sixth of the squares.
* `isLocalMin_twoUnits`: so the two units are at a local minimum.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

/-- The determinant of the scores of the candidate `0`, for two numbers. -/
def determinant (scores : Scores (ZMod 2)) : ℝ :=
  scores 0 0 0 * scores 1 1 0 - scores 0 1 0 * scores 1 0 0

/-- **The determinant is dear**: at most the cube of a sixth of the squares. -/
lemma determinant_le (weights : Weights (Fin 2) (ZMod 2)) :
    determinant (layerScores weights) ≤ (layerSquares weights / 6) ^ 3 := by
  have sum_two : ∀ function : ZMod 2 → ℝ, ∑ x, function x = function 0 + function 1 :=
    fun function => Fin.sum_univ_two function
  set left := weights.1
  set right := weights.2.1
  set out := weights.2.2
  have parts : determinant (layerScores weights) = (left 0 0 * left 1 1 - left 0 1 * left 1 0) *
      (right 0 0 * right 1 1 - right 0 1 * right 1 0) * (out 0 0 * out 1 0) := by
    simp only [determinant, layerScores, unitProduct, Fin.sum_univ_two]
    ring
  have half : ∀ a b c d : ℝ, |a * b - c * d| ≤ (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) / 2 :=
    fun a b c d => abs_le.mpr ⟨by nlinarith [sq_nonneg (a + b), sq_nonneg (c - d)],
      by nlinarith [sq_nonneg (a - b), sq_nonneg (c + d)]⟩
  have writes : |out 0 0 * out 1 0| ≤ (out 0 0 ^ 2 + out 1 0 ^ 2) / 2 := by
    simpa using half (out 0 0) (out 1 0) 0 0
  have first := half (left 0 0) (left 1 1) (left 0 1) (left 1 0)
  have second := half (right 0 0) (right 1 1) (right 0 1) (right 1 0)
  refine (le_abs_self _).trans ?_
  rw [parts, abs_mul, abs_mul]
  refine (mul_le_mul (mul_le_mul first second (abs_nonneg _) (by positivity)) writes
    (abs_nonneg _) (by positivity)).trans ((SelfFound.mul_le_mean_cube (by positivity)
      (by positivity) (by positivity)).trans (pow_le_pow_left₀ (by positivity) ?_ 3))
  have total : layerSquares weights = left 0 0 ^ 2 + right 0 0 ^ 2 + out 0 0 ^ 2 +
      (left 0 1 ^ 2 + right 0 1 ^ 2 + out 0 1 ^ 2) + (left 1 0 ^ 2 + right 1 0 ^ 2 + out 1 0 ^ 2 +
        (left 1 1 ^ 2 + right 1 1 ^ 2 + out 1 1 ^ 2)) := by
    simp only [layerSquares, unitSquares, Fin.sum_univ_two, sum_two]
    rfl
  rw [total]
  linarith [sq_nonneg (out 0 1), sq_nonneg (out 1 1)]

/-- Two units. The first reads `0` and `0`, the second `1` and `1`, and both write a one at the
candidate `0`. -/
def twoUnits : Weights (Fin 2) (ZMod 2) :=
  (fun unit x => if x.val = unit.val then 1 else 0,
    fun unit x => if x.val = unit.val then 1 else 0, fun _ q => if q = 0 then 1 else 0)

/-- **The two units are at a local minimum** of the loss `(determinant − 2)²` with the decay `2`. -/
theorem isLocalMin_twoUnits :
    IsLocalMin (objective (fun scores => (determinant scores - 2) ^ 2) 2) twoUnits := by
  have sum_two : ∀ function : ZMod 2 → ℝ, ∑ x, function x = function 0 + function 1 :=
    fun function => Fin.sum_univ_two function
  have zero : (0 : ZMod 2).val = 0 := rfl
  have one : (1 : ZMod 2).val = 1 := rfl
  have squares : layerSquares twoUnits = 6 := by
    norm_num [layerSquares, unitSquares, twoUnits, Fin.sum_univ_two, sum_two, zero, one]
  have value : determinant (layerScores twoUnits) = 1 := by
    norm_num [determinant, layerScores, unitProduct, twoUnits, Fin.sum_univ_two, zero, one]
  have near := (continuous_layerSquares (k := Fin 2) (G := ZMod 2)).tendsto twoUnits
  rw [squares] at near
  filter_upwards [near.eventually (lt_mem_nhds (show (5.9 : ℝ) < 6 by norm_num)),
    near.eventually (gt_mem_nhds (show (6 : ℝ) < 6.1 by norm_num))] with weights low high
  have dear := determinant_le weights
  rw [objective, objective, squares, value]
  set size := layerSquares weights / 6 with size_def
  have whole : layerSquares weights = 6 * size := by rw [size_def]; ring
  rw [whole] at low high ⊢
  have cube : size ^ 3 < 2 := by
    have h := pow_le_pow_left₀ (show 0 ≤ size by linarith) (show size ≤ 61 / 60 by linarith) 3
    linarith [show ((61 : ℝ) / 60) ^ 3 < 2 by norm_num]
  have loss : (size ^ 3 - 2) ^ 2 ≤ (determinant (layerScores weights) - 2) ^ 2 := by
    nlinarith
  have factor : 0 ≤ (size - 1) ^ 2 * (size ^ 4 + 2 * size ^ 3 + 3 * size ^ 2 - 3) := by
    refine mul_nonneg (sq_nonneg _) ?_
    have two := pow_le_pow_left₀ (show (0 : ℝ) ≤ 59 / 60 by norm_num)
      (show 59 / 60 ≤ size by linarith) 2
    have three := pow_le_pow_left₀ (show (0 : ℝ) ≤ 59 / 60 by norm_num)
      (show 59 / 60 ≤ size by linarith) 3
    have four : 0 ≤ size ^ 4 := by positivity
    norm_num at two three
    linarith
  linarith

/-- At that local minimum the loss has no slope along the product that crosses the two units. -/
example (direction : ZMod 2 → ℝ) :=
  slope_crossed_eq_zero (loss := fun scores => (determinant scores - 2) ^ 2) (decay := 2)
    (weights := twoUnits) (first := 0) (second := 1)
    (by unfold determinant; fun_prop) isLocalMin_twoUnits (by decide) rfl direction

end Transformer.TwoBases.TableAtRest
