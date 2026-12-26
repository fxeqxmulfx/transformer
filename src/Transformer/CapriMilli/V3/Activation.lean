module

public import Transformer.CapriMilli.V3.AnalyticLoss

/-!
# Capri-Milli v3 with another activation: SiLU, the network of the study

Source: `experiments/capri_milli_mixed/src/model.rs`, `trace`, `Shape::new` and `Activation`;
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The activation between Up and
Down is a choice of the programs. The recorded division runs of v3 have the bounded SiLU
`c tanh(x / c) σ(x)`, and `V3.Defs` has it for any real `c`. The ten seeds of
`experiments/capri_milli_convergence/task.md` have `silu`, `x σ(x)`, the default of
`capri_milli_mixed`, which is `c tanh(x / c) σ(x)` for no real `c`. Everything else of the forward
pass of the two programs is the same: the norms with `ε = 10⁻⁵` and `2⁻²³`, SSMax, LeRoPE, the
factor `1 / √(2 L R)` and the readout.

Here the network has any function `activation` in the place of the bounded SiLU (`logitsWith`,
`meanLossWith`). With `boundedSilu c` it is the network of `V3.Defs` by definition
(`meanLossWith_boundedSilu`). If the function is analytic on the line, then so is the mean loss at
every checkpoint (`analyticAt_meanLossWith`). SiLU is (`analyticAt_silu`). The theorems on training
that follow from this are in `ActivationTraining`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Layer Row Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (analyticAt_dense analyticAt_meanCrossEntropy analyticAt_parameter
  analyticAt_rmsNorm analyticAt_silu analyticAt_tiedReadout dense meanCrossEntropy rmsNorm silu
  tiedReadout)

variable {shape : Shape} {length : ℕ} (activation : ℝ → ℝ)

/-- `rms(Down · activation(Up · row))`. -/
noncomputable def feedForwardWriteWith (weights : Weights shape) (block : Layer shape.toShape)
    (row : Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  rmsNorm rowEps (dense (fun input output => weights (.down block input output)) fun unit =>
    activation (dense (fun input output => weights (.up block input output)) row unit))

/-- The stream after a block. -/
noncomputable def visitWith (weights : Weights shape) (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) : Row shape.toShape ℝ :=
  addScaled shape (afterAttention weights block rows position)
    (feedForwardWriteWith activation weights block (afterAttention weights block rows position))

/-- One pass through the blocks. -/
noncomputable def passWith (weights : Weights shape) (rows : Fin length → Row shape.toShape ℝ) :
    Fin length → Row shape.toShape ℝ :=
  (List.finRange (shape.layers : ℕ)).foldl
    (fun current block => visitWith activation weights block current) rows

/-- The logit of `answer` at `position`, as in `logits`. -/
noncomputable def logitsWith (weights : Weights shape) (tokens : Fin length → Token shape.toShape)
    (position : Fin length) (answer : Token shape.toShape) : ℝ :=
  tiedReadout (tableRow weights) ((passWith activation weights)^[(shape.passes : ℕ)]
    (fun place => tableRow weights (tokens place)) position) answer

/-- The logits of the classes for a triple, at the position of `c`. -/
noncomputable def questionLogitsWith (weights : Weights (divisionShape shape))
    (question : Question) : Token (divisionShape shape).toShape → ℝ :=
  logitsWith activation weights (questionTokens question) 2

/-- The mean cross-entropy over the seen triples. -/
noncomputable def meanLossWith (seen : Finset Question)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : ℝ :=
  meanCrossEntropy seen (questionLogitsWith activation (WithLp.ofLp parameters))
    fun question => residueToken (answer question)

/-- With the bounded SiLU these are the logits of `V3.Defs`. -/
theorem logitsWith_boundedSilu (activationBound : ℝ) (weights : Weights shape)
    (tokens : Fin length → Token shape.toShape) (position : Fin length) :
    logitsWith (boundedSilu activationBound) weights tokens position =
      logits activationBound weights tokens position := rfl

/-- With the bounded SiLU this is the training loss of `V3.Division`. -/
theorem meanLossWith_boundedSilu (activationBound : ℝ) (seen : Finset Question) :
    meanLossWith (shape := shape) (boundedSilu activationBound) seen =
      meanLoss activationBound seen := rfl

/-- **SiLU is the bounded SiLU without a bound**: the value at `x` tends to that of SiLU as `c`
grows. -/
theorem tendsto_boundedSilu_silu (value : ℝ) :
    Filter.Tendsto (fun activationBound => boundedSilu activationBound value) Filter.atTop
      (nhds (silu value)) := by
  have slope : HasDerivAt (fun time => Real.tanh (value * time)) value 0 := by
    have inner : HasDerivAt (fun time : ℝ => value * time) value 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul value
    have tanh := (Real.hasDerivAt_sinh (value * 0)).div (Real.hasDerivAt_cosh (value * 0))
      (Real.cosh_pos _).ne'
    rw [show Real.sinh / Real.cosh = Real.tanh from
      funext fun number => (Real.tanh_eq_sinh_div_cosh number).symm] at tanh
    exact (tanh.comp 0 inner).congr_deriv (by simp)
  have quotient := (hasDerivAt_iff_tendsto_slope_zero.1 slope).comp
    (tendsto_inv_atTop_nhdsGT_zero.mono_right
      (nhdsWithin_mono 0 fun _ positive => ne_of_gt positive))
  rw [silu, div_eq_mul_inv, ← Real.sigmoid_def]
  refine (quotient.congr fun activationBound => ?_).mul_const (Real.sigmoid value)
  simp [div_eq_mul_inv]

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] {point : P}
  {weights : P → Weights shape} {activation}

/-- The stream after a block is analytic, for an analytic activation. -/
theorem analyticAt_visitWith (smooth : ∀ value, AnalyticAt ℝ activation value)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) {rows : P → Fin length → Row shape.toShape ℝ}
    (rows_analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel)
      point) (position : Fin length) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      visitWith activation (weights other) block (rows other) position channel) point := by
  have after (channel : Channel shape.toShape) : AnalyticAt ℝ (fun other =>
      afterAttention (weights other) block (rows other) position channel) point :=
    (rows_analytic position channel).fun_add <| analyticAt_const.fun_mul <|
      analyticAt_attentionWrite analytic block position (fun _ => rows_analytic _) channel
  exact (after channel).fun_add <| analyticAt_const.fun_mul <|
    analyticAt_rmsNorm rowEps_pos (analyticAt_dense (fun _ _ => analytic _) fun unit =>
      (smooth _).comp (analyticAt_dense (fun _ _ => analytic _) after unit)) channel

/-- A pass is analytic: induction over the list of its blocks. -/
theorem analyticAt_passWith (smooth : ∀ value, AnalyticAt ℝ activation value)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    {rows : P → Fin length → Row shape.toShape ℝ}
    (rows_analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel)
      point) (position : Fin length) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      passWith activation (weights other) (rows other) position channel) point := by
  unfold passWith
  induction List.finRange (shape.layers : ℕ) generalizing rows with
  | nil => exact rows_analytic position channel
  | cons block _ inductive_step =>
    exact inductive_step (analyticAt_visitWith smooth analytic block rows_analytic)

/-- **The logits are analytic in all numbers of the network**, for an analytic activation. -/
theorem analyticAt_logitsWith (smooth : ∀ value, AnalyticAt ℝ activation value)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (category : Token shape.toShape) :
    AnalyticAt ℝ (fun other => logitsWith activation (weights other) tokens position category)
      point := by
  have streams (passes : ℕ) (rows : P → Fin length → Row shape.toShape ℝ)
      (rows_analytic : ∀ position channel, AnalyticAt ℝ
        (fun other => rows other position channel) point) (channel : Channel shape.toShape) :
      AnalyticAt ℝ (fun other =>
        (passWith activation (weights other))^[passes] (rows other) position channel) point := by
    induction passes generalizing rows with
    | zero => exact rows_analytic position channel
    | succ _ inductive_step =>
      exact inductive_step _ (analyticAt_passWith smooth analytic rows_analytic)
  exact analyticAt_tiedReadout (analyticAt_tableRow analytic) (streams _ _
    fun place => analyticAt_tableRow analytic (tokens place)) category

/-- **The training loss is analytic at every checkpoint**, for an analytic activation. -/
theorem analyticAt_meanLossWith (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (meanLossWith (shape := shape) activation seen) point :=
  analyticAt_meanCrossEntropy seen (fun question _ =>
    analyticAt_logitsWith smooth (analyticAt_parameter · point) (questionTokens question) 2) _

/-! The witnesses: SiLU at the trained shape, at the zero checkpoint. -/

example (block : Layer trainedShape.toShape) (tokens : Fin 3 → Token trainedShape.toShape) :=
  analyticAt_visitWith (weights := WithLp.ofLp) analyticAt_silu
    (analyticAt_parameter · (0 : EuclideanSpace ℝ (Coordinate trainedShape))) block
    fun position => analyticAt_tableRow (analyticAt_parameter · 0) (tokens position)

example (tokens : Fin 3 → Token trainedShape.toShape) :=
  analyticAt_passWith (weights := WithLp.ofLp) analyticAt_silu
    (analyticAt_parameter · (0 : EuclideanSpace ℝ (Coordinate trainedShape)))
    fun position => analyticAt_tableRow (analyticAt_parameter · 0) (tokens position)

example (tokens : Fin 3 → Token trainedShape.toShape) :=
  analyticAt_logitsWith (weights := WithLp.ofLp) analyticAt_silu
    (analyticAt_parameter · (0 : EuclideanSpace ℝ (Coordinate trainedShape))) tokens 2

example (seen : Finset Question) :=
  analyticAt_meanLossWith (shape := trainedShape) analyticAt_silu seen 0

end Transformer.CapriMilli.V3
