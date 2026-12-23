module

public import Transformer.CapriMilli.Wide.JointFlat

/-!
# A much wider Capri-Milli, all weights trained together: the logits near the zero weights

At weights whose table and matrices are `0` (`Silent`) every logit is `0`, and near them the logit
of a class is the product of its row of the table with the row of `c`, up to `o(‖step‖²)`
(`Silent.logit_isLittleO`). This holds for every shape.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Asymptotics Filter Topology
open Transformer.Capri (Channel Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (analyticAt_parameter)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate shape)} {length : ℕ}

theorem Silent.flatAt_visit_sub (silent : Silent point) (activationBound : ℝ)
    (block : Layer shape.toShape)
    {rows : EuclideanSpace ℝ (Coordinate shape) → Fin length → Row shape.toShape ℝ}
    (analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel) point)
    (position : Fin length) (channel : Channel shape.toShape) :
    FlatAt (fun other => visit activationBound (WithLp.ofLp other) block (rows other) position
      channel - rows other position channel) point := by
  have attention (channel : Channel shape.toShape) := silent.flatAt_attentionWrite block position
    (visible := fun other key => rows other (key.castLE position.isLt)) (fun _ => analytic _)
    channel
  have after (channel : Channel shape.toShape) : AnalyticAt ℝ (fun other =>
      afterAttention (WithLp.ofLp other) block (rows other) position channel) point :=
    (analytic position channel).fun_add <| analyticAt_const.fun_mul <|
      analyticAt_attentionWrite (weights := WithLp.ofLp) (analyticAt_parameter · point) block
        position (fun _ => analytic _) channel
  have units := silent.flatAt_feedForwardWrite activationBound block after channel
  convert ((attention channel).const_mul (writeScale shape)).add
    (units.const_mul (writeScale shape)) using 2 with other
  simp only [visit, afterAttention, addScaled]
  ring

/-- **The stream is the row of the token up to a flat term.** -/
theorem Silent.flatAt_hidden_sub (silent : Silent point) (activationBound : ℝ)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (channel : Channel shape.toShape) :
    FlatAt (fun other => V3.hidden activationBound (WithLp.ofLp other) tokens position channel -
      tableRow (WithLp.ofLp other) (tokens position) channel) point := by
  let start (other : EuclideanSpace ℝ (Coordinate shape)) (position : Fin length) :=
    tableRow (WithLp.ofLp other) (tokens position)
  let Close (rows : EuclideanSpace ℝ (Coordinate shape) → Fin length → Row shape.toShape ℝ) :=
    (∀ position channel, AnalyticAt ℝ (fun other => rows other position channel) point) ∧
      ∀ position channel, FlatAt (fun other => rows other position channel -
        start other position channel) point
  have one_block (block : Layer shape.toShape) {rows} (close : Close rows) :
      Close fun other => visit activationBound (WithLp.ofLp other) block (rows other) :=
    ⟨analyticAt_visit (weights := WithLp.ofLp) activationBound (analyticAt_parameter · point) block
      close.1, fun position channel => by
        simpa only [sub_add_sub_cancel] using
          (silent.flatAt_visit_sub activationBound block close.1 position channel).add
            (close.2 position channel)⟩
  have one_pass {rows} (close : Close rows) :
      Close fun other => pass activationBound (WithLp.ofLp other) (rows other) := by
    unfold V3.pass
    induction List.finRange (shape.layers : ℕ) generalizing rows with
    | nil => exact close
    | cons block _ inductive_step => exact inductive_step (one_block block close)
  have all_passes (passes : ℕ) {rows} (close : Close rows) :
      Close fun other => (pass activationBound (WithLp.ofLp other))^[passes] (rows other) := by
    induction passes generalizing rows with
    | zero => exact close
    | succ _ inductive_step => exact inductive_step (one_pass close)
  exact (all_passes shape.passes (rows := start) ⟨fun position => analyticAt_tableRow
    (weights := WithLp.ofLp) (analyticAt_parameter · point) (tokens position), fun _ _ => by
      simpa only [sub_self] using ⟨rfl, hasFDerivAt_const (0 : ℝ) point⟩⟩).2 position channel

/-- A row of the table is of the order of the step from silent weights. -/
theorem Silent.tableRow_isBigO (silent : Silent point) (token : Token shape.toShape)
    (channel : Channel shape.toShape) :
    (fun other : EuclideanSpace ℝ (Coordinate shape) => tableRow (WithLp.ofLp other) token channel)
      =O[𝓝 point] fun other => ‖other - point‖ := by
  have derived := (analyticAt_tableRow (weights := WithLp.ofLp) (analyticAt_parameter · point) token
    channel).differentiableAt.isBigO_sub
  simp only [silent.tableRow_eq, Pi.zero_apply, sub_zero] at derived
  exact derived.norm_right

/-- **A logit is a product of two rows of the table**, up to `o(‖step‖²)`. -/
theorem Silent.logit_isLittleO (silent : Silent point) (activationBound : ℝ)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (class_token : Token shape.toShape) :
    (fun other : EuclideanSpace ℝ (Coordinate shape) =>
      logits activationBound (WithLp.ofLp other) tokens position class_token -
        tableRow (WithLp.ofLp other) (tokens position) ⬝ᵥ tableRow (WithLp.ofLp other) class_token)
      =o[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
  have term (channel : Channel shape.toShape) :
      (fun other : EuclideanSpace ℝ (Coordinate shape) =>
        (V3.hidden activationBound (WithLp.ofLp other) tokens position channel -
          tableRow (WithLp.ofLp other) (tokens position) channel) *
            tableRow (WithLp.ofLp other) class_token channel)
        =o[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
    have small := (silent.flatAt_hidden_sub activationBound tokens position channel).isLittleO
    simpa only [sq] using
      small.mul_isBigO (silent.tableRow_isBigO class_token channel)
  refine (IsLittleO.sum fun channel (_ : channel ∈ Finset.univ) => term channel).congr_left
    fun other => ?_
  simp only [Finset.sum_apply, logits, Landscape.Neural.tiedReadout, dotProduct,
    ← Finset.sum_sub_distrib, sub_mul]

/-! The witnesses: the zero weights of the trained shape and two tokens. -/

example := (silent_zero trainedShape).flatAt_visit_sub 6 0 (rows := fun _ (_ : Fin 2) _ => 1)
  (fun _ _ => analyticAt_const) 1 (0, 0, 0)

example := (silent_zero trainedShape).flatAt_hidden_sub 6 ![0, 1] 1 (0, 0, 0)

example := (silent_zero trainedShape).tableRow_isBigO 0 (0, 0, 0)

example := (silent_zero trainedShape).logit_isLittleO 6 ![0, 1] 1 0

end Transformer.CapriMilli.Wide
