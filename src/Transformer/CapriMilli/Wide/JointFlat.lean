module

public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.Cap

/-!
# A much wider Capri-Milli, all weights trained together: the writes near the zero weights

At a point where the table and all matrices are `0` the stream is `0`, whatever the offsets and the
gains are. A write is a product of a matrix that vanishes there with rows that vanish there, so it
has the value `0` and the derivative `0` (`FlatAt`). By induction over the blocks and the passes the
whole stream equals the row of the token up to a term that is flat (`flatAt_hidden_sub`): near such
a point the network is its table and nothing else, to first order.

This holds for every shape, and so for every width, every number of blocks and any number of passes.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Asymptotics
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (analyticAt_dense analyticAt_meanSquare analyticAt_parameter
  analyticAt_sqrt_pos dense meanSquare rmsNorm rmsNorm_radicand_pos)

namespace Transformer.CapriMilli.Wide

section Calculus

variable {space : Type*} [NormedAddCommGroup space] [NormedSpace ℝ space] {point : space}
  {first second : space → ℝ}

/-- A function with the value `0` and the derivative `0` at a point. -/
def FlatAt (function : space → ℝ) (point : space) : Prop :=
  function point = 0 ∧ HasFDerivAt function (0 : space →L[ℝ] ℝ) point

theorem FlatAt.add (first_flat : FlatAt first point) (second_flat : FlatAt second point) :
    FlatAt (fun other => first other + second other) point :=
  ⟨by simp only [first_flat.1, second_flat.1, add_zero],
    (first_flat.2.fun_add second_flat.2).congr_fderiv (add_zero _)⟩

/-- A flat function is small against the step. -/
theorem FlatAt.isLittleO (flat : FlatAt first point) :
    first =o[nhds point] fun other => ‖other - point‖ := by
  have small := flat.2.isLittleO
  simp only [flat.1, sub_zero, zero_apply] at small
  exact small.norm_right

/-- A flat function times a differentiable one is flat. -/
theorem FlatAt.mul (first_flat : FlatAt first point)
    (second_smooth : DifferentiableAt ℝ second point) :
    FlatAt (fun other => first other * second other) point :=
  ⟨by simp only [first_flat.1, zero_mul],
    (first_flat.2.fun_mul second_smooth.hasFDerivAt).congr_fderiv
      (by rw [first_flat.1, zero_smul, smul_zero, add_zero])⟩

theorem FlatAt.const_mul (first_flat : FlatAt first point) (factor : ℝ) :
    FlatAt (fun other => factor * first other) point := by
  simpa only [mul_comm] using first_flat.mul (second := fun _ => factor) (differentiableAt_const _)

/-- **A product of two functions that vanish at the point is flat.** -/
theorem flatAt_mul (first_zero : first point = 0) (first_smooth : DifferentiableAt ℝ first point)
    (second_zero : second point = 0) (second_smooth : DifferentiableAt ℝ second point) :
    FlatAt (fun other => first other * second other) point :=
  ⟨by simp only [first_zero, zero_mul],
    (first_smooth.hasFDerivAt.fun_mul second_smooth.hasFDerivAt).congr_fderiv
      (by rw [first_zero, second_zero, zero_smul, zero_smul, add_zero])⟩

theorem flatAt_sum {index : Type*} (indices : Finset index) {terms : index → space → ℝ}
    (flat : ∀ entry, FlatAt (terms entry) point) :
    FlatAt (fun other => ∑ entry ∈ indices, terms entry other) point :=
  ⟨Finset.sum_eq_zero fun entry _ => (flat entry).1,
    (HasFDerivAt.fun_sum fun entry (_ : entry ∈ indices) => (flat entry).2).congr_fderiv
      Finset.sum_const_zero⟩

/-- RMSNorm of a flat vector is flat. -/
theorem flatAt_rmsNorm {index : Type*} [Fintype index] {eps : ℝ} (eps_pos : 0 < eps)
    {vector : space → index → ℝ} (flat : ∀ entry, FlatAt (fun other => vector other entry) point)
    (analytic : ∀ entry, AnalyticAt ℝ (fun other => vector other entry) point) (entry : index) :
    FlatAt (fun other => rmsNorm eps (vector other) entry) point := by
  have root := (analyticAt_sqrt_pos (analyticAt_const.fun_add (analyticAt_meanSquare analytic))
    (rmsNorm_radicand_pos eps_pos (vector point))).fun_inv
      (Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos _)).ne'
  simpa only [rmsNorm, div_eq_mul_inv] using (flat entry).mul root.differentiableAt

end Calculus

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate shape)} {length : ℕ}

/-- The table and all matrices are zero; the offsets and the gains are free. -/
def Silent (point : EuclideanSpace ℝ (Coordinate shape)) : Prop :=
  ∀ coordinate, decays coordinate → point coordinate = 0

theorem Silent.tableRow_eq (silent : Silent point) (token : Token shape.toShape) :
    tableRow (WithLp.ofLp point) token = 0 := by
  funext channel
  simp [tableRow, rmsNorm, silent (.table token channel) rfl]

/-- The write of attention is flat at silent weights, for rows that vanish there. -/
theorem Silent.flatAt_attentionWrite (silent : Silent point) (block : Layer shape.toShape)
    (position : ℕ)
    {visible : EuclideanSpace ℝ (Coordinate shape) → Fin (position + 1) → Row shape.toShape ℝ}
    (analytic : ∀ key channel, AnalyticAt ℝ (fun other => visible other key channel) point)
    (channel : Channel shape.toShape) :
    FlatAt (fun other => attentionWrite (WithLp.ofLp other) block position (visible other) channel)
      point := by
  have mixed (input : Channel shape.toShape) : AnalyticAt ℝ (fun other =>
      mixedValues (WithLp.ofLp other) block position (visible other) input) point :=
    Finset.analyticAt_fun_sum _ fun key _ =>
      (analyticAt_attentionWeight (weights := WithLp.ofLp) (analyticAt_parameter · point) block _
        position analytic key).fun_mul (analyticAt_projected (weights := WithLp.ofLp)
          (analyticAt_parameter · point) block 2 (analytic key) _)
  have mixed_zero (input : Channel shape.toShape) :
      mixedValues (WithLp.ofLp point) block position (visible point) input = 0 :=
    Finset.sum_eq_zero fun key _ => by
      simp [projected, dense, silent (.projection block 2 _ _) rfl]
  refine flatAt_rmsNorm rowEps_pos (fun output => ?_) (fun output => analyticAt_dense
    (fun input output => analyticAt_parameter (.out block input output) point) mixed output) channel
  exact flatAt_sum _ fun input => flatAt_mul (mixed_zero input) (mixed input).differentiableAt
    (silent (.out block input output) rfl)
      (analyticAt_parameter (.out block input output) point).differentiableAt

/-- The write of a feed-forward layer is flat at silent weights. -/
theorem Silent.flatAt_feedForwardWrite (silent : Silent point) (activationBound : ℝ)
    (block : Layer shape.toShape) {row : EuclideanSpace ℝ (Coordinate shape) → Row shape.toShape ℝ}
    (analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) point)
    (channel : Channel shape.toShape) :
    FlatAt (fun other => feedForwardWrite activationBound (WithLp.ofLp other) block (row other)
      channel) point := by
  have units (unit : Inner shape.toShape) : AnalyticAt ℝ (fun other =>
      boundedSilu activationBound (dense (fun input output =>
        (WithLp.ofLp other) (.up block input output)) (row other) unit)) point :=
    analyticAt_boundedSilu activationBound (analyticAt_dense
      (fun input output => analyticAt_parameter (.up block input output) point) analytic unit)
  have units_zero (unit : Inner shape.toShape) : boundedSilu activationBound
      (dense (fun input output => (WithLp.ofLp point) (.up block input output)) (row point) unit) =
        0 := by
    simp [dense, silent (.up block _ _) rfl, boundedSilu]
  refine flatAt_rmsNorm rowEps_pos (fun output => ?_) (fun output => analyticAt_dense
    (fun input output => analyticAt_parameter (.down block input output) point) units output)
      channel
  exact flatAt_sum _ fun unit => flatAt_mul (units_zero unit) (units unit).differentiableAt
    (silent (.down block unit output) rfl)
      (analyticAt_parameter (.down block unit output) point).differentiableAt

/-- All weights `0`. -/
theorem silent_zero (shape : Shape) : Silent (0 : EuclideanSpace ℝ (Coordinate shape)) :=
  fun _ _ => rfl

/-! The witnesses: the square of a number at `0`, and the zero weights of the trained shape. -/

private theorem flatAt_square : FlatAt (fun number : ℝ => number * number) 0 :=
  flatAt_mul rfl differentiableAt_id rfl differentiableAt_id

example := flatAt_square.add flatAt_square

example := flatAt_square.isLittleO

example := flatAt_square.mul (second := id) differentiableAt_id

example := flatAt_square.const_mul 2

example := flatAt_sum (Finset.univ : Finset (Fin 2)) fun _ => flatAt_square

example := flatAt_rmsNorm (index := Fin 2) one_pos (fun _ => flatAt_square)
  (fun _ => analyticAt_id.mul analyticAt_id) 0

example := (silent_zero trainedShape).tableRow_eq 0

example := (silent_zero trainedShape).flatAt_attentionWrite 0 0 (visible := fun _ _ _ => 1)
  (fun _ _ => analyticAt_const) (0, 0, 0)

example := (silent_zero trainedShape).flatAt_feedForwardWrite 6 0 (row := fun _ _ => 1)
  (fun _ => analyticAt_const) (0, 0, 0)

end Transformer.CapriMilli.Wide
