module

public import Transformer.CapriMilli.V3.Activation
public import Transformer.CapriMilli.Wide.JointLevel

/-!
# Near the zero weights the activation has no effect on the loss

Source: `experiments/capri_milli_mixed/src/model.rs`, whose SiLU the ten seeds of
`experiments/capri_milli_convergence/task.md` have; `experiments/capri_milli_v3/capri_milli_v3.cu`,
`struct Reference`, in the real arithmetic of `V3.Activation`.

`JointFlat.lean`, `JointQuiet.lean` and `JointLevel.lean` show for the bounded SiLU that near
weights whose table and matrices are `0` the network is its table and nothing else, and that the
mean loss over the full table is `log 97 + o(‖step‖²)`. The proofs use of the activation only that
it is analytic and `0` at `0`. So the same holds for every such function
(`Silent.logitsWith_isLittleO`, `Silent.meanLossWith_isLittleO`), SiLU among them. The loss is
compared with that of the bounded SiLU: the cross-entropy moves by at most twice the sum of the
moves of the logits (`abs_crossEntropy_sub_le_sum`).
-/

@[expose] public section

open Asymptotics Filter Topology
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (analyticAt_dense analyticAt_parameter analyticAt_silu
  crossEntropy dense silu)

namespace Transformer.CapriMilli.Wide

/-- **The cross-entropy moves by at most twice the sum of the moves of the logits.** -/
theorem abs_crossEntropy_sub_le_sum {category : Type*} [Fintype category]
    (first second : category → ℝ) (target : category) :
    |crossEntropy first target - crossEntropy second target| ≤
      2 * ∑ entry, |first entry - second entry| := by
  have one_side (left right : category → ℝ) : crossEntropy left target -
      crossEntropy right target ≤ 2 * ∑ entry, |left entry - right entry| := by
    have convex := Grokking.FlatSpectrum.Training.crossEntropy_first_order left right target
    have mean : ∑ entry, Grokking.Geometry.probability left entry * (left entry - right entry) ≤
        ∑ entry, |left entry - right entry| := Finset.sum_le_sum fun entry _ =>
      (mul_le_mul_of_nonneg_left (le_abs_self _)
        (Grokking.Geometry.probability_pos left entry).le).trans
          (mul_le_of_le_one_left (abs_nonneg _) (Grokking.Geometry.probability_le_one left entry))
    have turned : ∑ entry, Grokking.Geometry.probability left entry * (right entry - left entry) =
        -∑ entry, Grokking.Geometry.probability left entry * (left entry - right entry) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    have single : |left target - right target| ≤ ∑ entry, |left entry - right entry| :=
      Finset.single_le_sum (f := fun entry => |left entry - right entry|)
        (fun _ _ => abs_nonneg _) (Finset.mem_univ target)
    linarith [neg_abs_le (left target - right target)]
  refine abs_sub_le_iff.2 ⟨one_side first second, ?_⟩
  simpa only [abs_sub_comm] using one_side second first

section Network

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate shape)} {length : ℕ}
  {activation : ℝ → ℝ}

/-- The write of a feed-forward layer is flat at silent weights, for an analytic activation that
is `0` at `0`. -/
theorem Silent.flatAt_feedForwardWriteWith (silent : Silent point)
    (smooth : ∀ value, AnalyticAt ℝ activation value) (zero : activation 0 = 0)
    (block : Layer shape.toShape) {row : EuclideanSpace ℝ (Coordinate shape) → Row shape.toShape ℝ}
    (analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) point)
    (channel : Channel shape.toShape) :
    FlatAt (fun other => feedForwardWriteWith activation (WithLp.ofLp other) block (row other)
      channel) point := by
  have units (unit : Inner shape.toShape) : AnalyticAt ℝ (fun other =>
      activation (dense (fun input output =>
        (WithLp.ofLp other) (.up block input output)) (row other) unit)) point :=
    (smooth _).comp (analyticAt_dense
      (fun input output => analyticAt_parameter (.up block input output) point) analytic unit)
  have units_zero (unit : Inner shape.toShape) : activation
      (dense (fun input output => (WithLp.ofLp point) (.up block input output)) (row point) unit) =
        0 := by
    simp [dense, silent (.up block _ _) rfl, zero]
  refine flatAt_rmsNorm rowEps_pos (fun output => ?_) (fun output => analyticAt_dense
    (fun input output => analyticAt_parameter (.down block input output) point) units output)
      channel
  exact flatAt_sum _ fun unit => flatAt_mul (units_zero unit) (units unit).differentiableAt
    (silent (.down block unit output) rfl)
      (analyticAt_parameter (.down block unit output) point).differentiableAt

/-- A block changes a row by a flat term. -/
theorem Silent.flatAt_visitWith_sub (silent : Silent point)
    (smooth : ∀ value, AnalyticAt ℝ activation value) (zero : activation 0 = 0)
    (block : Layer shape.toShape)
    {rows : EuclideanSpace ℝ (Coordinate shape) → Fin length → Row shape.toShape ℝ}
    (analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel) point)
    (position : Fin length) (channel : Channel shape.toShape) :
    FlatAt (fun other => visitWith activation (WithLp.ofLp other) block (rows other) position
      channel - rows other position channel) point := by
  have attention (channel : Channel shape.toShape) := silent.flatAt_attentionWrite block position
    (visible := fun other key => rows other (key.castLE position.isLt)) (fun _ => analytic _)
    channel
  have after (channel : Channel shape.toShape) : AnalyticAt ℝ (fun other =>
      afterAttention (WithLp.ofLp other) block (rows other) position channel) point :=
    (analytic position channel).fun_add <| analyticAt_const.fun_mul <|
      analyticAt_attentionWrite (weights := WithLp.ofLp) (analyticAt_parameter · point) block
        position (fun _ => analytic _) channel
  have units := silent.flatAt_feedForwardWriteWith smooth zero block after channel
  convert ((attention channel).const_mul (writeScale shape)).add
    (units.const_mul (writeScale shape)) using 2 with other
  simp only [visitWith, afterAttention, addScaled]
  ring

/-- **A logit is a product of two rows of the table**, up to `o(‖step‖²)`. -/
theorem Silent.logitsWith_isLittleO (silent : Silent point)
    (smooth : ∀ value, AnalyticAt ℝ activation value) (zero : activation 0 = 0)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (class_token : Token shape.toShape) :
    (fun other : EuclideanSpace ℝ (Coordinate shape) =>
      logitsWith activation (WithLp.ofLp other) tokens position class_token -
        tableRow (WithLp.ofLp other) (tokens position) ⬝ᵥ tableRow (WithLp.ofLp other) class_token)
      =o[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
  let start (other : EuclideanSpace ℝ (Coordinate shape)) (place : Fin length) :=
    tableRow (WithLp.ofLp other) (tokens place)
  let Close (rows : EuclideanSpace ℝ (Coordinate shape) → Fin length → Row shape.toShape ℝ) :=
    (∀ place channel, AnalyticAt ℝ (fun other => rows other place channel) point) ∧
      ∀ place channel, FlatAt (fun other => rows other place channel -
        start other place channel) point
  have one_block (block : Layer shape.toShape) {rows} (close : Close rows) :
      Close fun other => visitWith activation (WithLp.ofLp other) block (rows other) :=
    ⟨analyticAt_visitWith (weights := WithLp.ofLp) smooth (analyticAt_parameter · point) block
      close.1, fun place channel => by
        simpa only [sub_add_sub_cancel] using
          (silent.flatAt_visitWith_sub smooth zero block close.1 place channel).add
            (close.2 place channel)⟩
  have one_pass {rows} (close : Close rows) :
      Close fun other => passWith activation (WithLp.ofLp other) (rows other) := by
    unfold passWith
    induction List.finRange (shape.layers : ℕ) generalizing rows with
    | nil => exact close
    | cons block _ inductive_step => exact inductive_step (one_block block close)
  have all_passes (passes : ℕ) {rows} (close : Close rows) :
      Close fun other => (passWith activation (WithLp.ofLp other))^[passes] (rows other) := by
    induction passes generalizing rows with
    | zero => exact close
    | succ _ inductive_step => exact inductive_step (one_pass close)
  have flat := (all_passes shape.passes (rows := start) ⟨fun place => analyticAt_tableRow
    (weights := WithLp.ofLp) (analyticAt_parameter · point) (tokens place), fun _ _ => by
      simpa only [sub_self] using ⟨rfl, hasFDerivAt_const (0 : ℝ) point⟩⟩).2 position
  have term (channel : Channel shape.toShape) :
      (fun other : EuclideanSpace ℝ (Coordinate shape) =>
        ((passWith activation (WithLp.ofLp other))^[(shape.passes : ℕ)] (start other) position
          channel - tableRow (WithLp.ofLp other) (tokens position) channel) *
            tableRow (WithLp.ofLp other) class_token channel)
        =o[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
    simpa only [sq] using
      (flat channel).isLittleO.mul_isBigO (silent.tableRow_isBigO class_token channel)
  refine (IsLittleO.sum fun channel (_ : channel ∈ Finset.univ) => term channel).congr_left
    fun other => ?_
  simp only [Finset.sum_apply, logitsWith, Landscape.Neural.tiedReadout, dotProduct,
    ← Finset.sum_sub_distrib, sub_mul]
  rfl

end Network

/-! The witnesses: two scores, and SiLU at the zero weights of the trained shape. -/

example := abs_crossEntropy_sub_le_sum ![(1 : ℝ), -1] 0 0

example := (silent_zero trainedShape).flatAt_feedForwardWriteWith analyticAt_silu (by simp [silu]) 0
  (row := fun _ _ => 1) (fun _ => analyticAt_const) (0, 0, 0)

example := (silent_zero trainedShape).flatAt_visitWith_sub analyticAt_silu (by simp [silu]) 0
  (rows := fun _ (_ : Fin 2) _ => 1) (fun _ _ => analyticAt_const) 1 (0, 0, 0)

example := (silent_zero trainedShape).logitsWith_isLittleO analyticAt_silu (by simp [silu]) ![0, 1]
  1 0

end Transformer.CapriMilli.Wide
