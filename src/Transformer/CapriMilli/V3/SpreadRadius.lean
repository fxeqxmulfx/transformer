module

public import Transformer.CapriMilli.V3.SpreadDefs
public import Transformer.CapriMilli.V3.SpreadLater

/-!
# No row of a run is longer than `√width (1 + √(2 L R))`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, its opening comment on the scale
`γ = 1 / √(2 L R)` of the writes, and `struct Reference`. The bound is not in the source, which
speaks of the mean square of independent writes.

The stream starts at a normalized row of the table, of length below `√width`, and each of its
`2 L R` writes has length below `γ √width`. So every row of a run has length at most
`√width (1 + 2 L R γ) = √width (1 + √(2 L R))` (`norm_streamAfter_le`), for all weights and all
windows: at the shape of the recorded runs this is below `44`.

Hence any two rows are within twice this of each other, and the streams of a run stay in the region
`everywhere` with this reach (`staysInRegions_everywhere`). The bounds of `SpreadLater.lean` can so
be asked of any weights without any fact about their streams.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row Token rowEps)
open Landscape.Neural (rmsNorm)
open scoped NNReal

variable {shape : Shape} {length : ℕ}

/-- A scaled normalized write lengthens a row by at most `γ √width`. -/
theorem norm_addScaled_le (row write : Row shape.toShape ℝ) :
    ‖WithLp.toLp 2 (addScaled shape row (rmsNorm rowEps write))‖ ≤
      ‖WithLp.toLp 2 row‖ + writeScale shape * √shape.width := by
  have size : ‖WithLp.toLp 2 (rmsNorm rowEps write)‖ ≤ √shape.width :=
    Real.le_sqrt_of_sq_le (norm_sq_rmsNorm_lt write).le
  have split : WithLp.toLp 2 (addScaled shape row (rmsNorm rowEps write)) =
      WithLp.toLp 2 row + writeScale shape • WithLp.toLp 2 (rmsNorm rowEps write) := rfl
  rw [split]
  refine (norm_add_le _ _).trans (add_le_add le_rfl ?_)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (writeScale_pos shape)]
  exact mul_le_mul_of_nonneg_left size (writeScale_pos shape).le

/-- A visit lengthens a row by at most `2 γ √width`. -/
theorem norm_visit_le (activationBound : ℝ) (weights : Weights shape) (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) :
    ‖WithLp.toLp 2 (visit activationBound weights block rows position)‖ ≤
      ‖WithLp.toLp 2 (rows position)‖ + 2 * (writeScale shape * √shape.width) := by
  have attention : ‖WithLp.toLp 2 (afterAttention weights block rows position)‖ ≤ _ :=
    norm_addScaled_le (rows position) _
  have feedForward : ‖WithLp.toLp 2 (visit activationBound weights block rows position)‖ ≤ _ :=
    norm_addScaled_le (afterAttention weights block rows position) _
  linarith

/-- The bound `√width (1 + √(2 L R))` on the length of every row of a run. -/
noncomputable def streamRadius (shape : Shape) : ℝ≥0 :=
  ⟨√shape.width * (1 + √(2 * (shape.layers : ℕ) * (shape.passes : ℕ))), by positivity⟩

/-- `2 L R γ = √(2 L R)`. -/
theorem two_mul_writeScale (shape : Shape) : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) *
    writeScale shape = √(2 * (shape.layers : ℕ) * (shape.passes : ℕ)) := by
  rw [writeScale, mul_one_div, Real.div_sqrt]

/-- **No row of a run is longer than `√width (1 + √(2 L R))`**, for all weights, after any first
part of the visits. -/
theorem norm_streamAfter_le (activationBound : ℝ) (weights : Weights shape)
    {earlier later : List (Layer shape.toShape)} (order : visitOrder shape = earlier ++ later)
    (tokens : Fin length → Token shape.toShape) (position : Fin length) :
    ‖WithLp.toLp 2 (streamAfter activationBound weights earlier
      (fun place => tableRow weights (tokens place)) position)‖ ≤ streamRadius shape := by
  have steps (blocks : List (Layer shape.toShape)) (rows : Fin length → Row shape.toShape ℝ) :
      ‖WithLp.toLp 2 (streamAfter activationBound weights blocks rows position)‖ ≤
        ‖WithLp.toLp 2 (rows position)‖ +
          blocks.length * (2 * (writeScale shape * √shape.width)) := by
    induction blocks generalizing rows with
    | nil => simp [streamAfter]
    | cons block blocks step =>
      have onward := (step (visit activationBound weights block rows)).trans
        (add_le_add_left (norm_visit_le activationBound weights block rows position) _)
      rw [List.length_cons, Nat.cast_succ]
      refine onward.trans_eq ?_
      ring
  have count : (earlier.length : ℝ) ≤ (shape.layers : ℕ) * (shape.passes : ℕ) := by
    have total := congrArg List.length order
    rw [visitOrder, List.length_flatten, List.map_replicate, List.sum_replicate,
      List.length_finRange, List.length_append, smul_eq_mul] at total
    have below : earlier.length ≤ (shape.layers : ℕ) * (shape.passes : ℕ) := by
      rw [mul_comm]; omega
    exact_mod_cast below
  have table : ‖WithLp.toLp 2 (tableRow weights (tokens position))‖ ≤ √shape.width :=
    Real.le_sqrt_of_sq_le (norm_sq_answerRow_lt weights (tokens position)).le
  have writes := mul_le_mul_of_nonneg_right count (by
    have := writeScale_pos shape
    positivity : 0 ≤ 2 * (writeScale shape * √shape.width))
  refine (steps earlier _).trans ((add_le_add table writes).trans_eq ?_)
  change _ = √shape.width * (1 + √(2 * (shape.layers : ℕ) * (shape.passes : ℕ)))
  rw [← two_mul_writeScale]
  ring

/-- **For all weights the streams of a run stay in the region `everywhere`** with the reach
`2 √width (1 + √(2 L R))`, whatever part of the visits is left. -/
theorem staysInRegions_everywhere (activationBound : ℝ) (weights : Weights shape)
    {earlier later : List (Layer shape.toShape)} (order : visitOrder shape = earlier ++ later)
    (tokens : Fin length → Token shape.toShape) (position : Fin length) :
    StaysInRegions activationBound weights (fun _ => everywhere (2 * streamRadius shape)) position
      later (streamAfter activationBound weights earlier fun place =>
        tableRow weights (tokens place)) := by
  induction later generalizing earlier with
  | nil => trivial
  | cons block later step =>
    refine ⟨inRegion_everywhere _ _ _ fun other _ => ?_, ?_⟩
    · refine (norm_sub_le _ _).trans ((add_le_add
        (norm_streamAfter_le activationBound weights order tokens other)
        (norm_streamAfter_le activationBound weights order tokens position)).trans_eq ?_)
      rw [NNReal.coe_mul, NNReal.coe_ofNat, two_mul]
    · have onward := step (earlier := earlier ++ [block]) (by rw [order, List.append_assoc]; rfl)
      rwa [streamAfter, List.foldl_append] at onward

/-! The witnesses, at the trained shape, whose blocks are visited in the order `0, 1, 2, 3`. -/

theorem visitOrder_trained : visitOrder trainedShape = [0, 1, 2, 3] := rfl

example (weights : Weights trainedShape) (tokens : Fin 3 → Token trainedShape.toShape) :=
  norm_streamAfter_le (shape := trainedShape) 6 weights (earlier := [0, 1, 2]) (later := [3])
    visitOrder_trained tokens 2

example (weights : Weights trainedShape) (tokens : Fin 3 → Token trainedShape.toShape) :=
  staysInRegions_everywhere (shape := trainedShape) 6 weights (earlier := [0, 1, 2]) (later := [3])
    visitOrder_trained tokens 2

end Transformer.CapriMilli.V3
