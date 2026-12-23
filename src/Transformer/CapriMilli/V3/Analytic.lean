module

public import Transformer.CapriMilli.V3.Defs
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# Capri-Milli v3: the parts of a block are analytic

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `V3.Defs`. The parameters are any family of checkpoints `weights : P → Weights shape` whose
numbers are analytic at a point, and the rows that a block reads may depend on the same point. Then
every map of a block is analytic there, with no condition on the point:

* the activation `c tanh(x / c) σ(x)`, for every real `c` (`analyticAt_boundedSilu`), as `cosh > 0`
  and the logistic function is analytic on the line;
* the normalized rows, heads and writes, as each root is of a number at least its `ε`, which is
  `10⁻⁵` or `2⁻²³` (`rowEps_pos`, `qkEps_pos`);
* the turn of a head by the angle `t · 10000 ^ (-2 band / headWidth) · exp(offset band)`;
* the softmax over the visible positions, whose denominator is a nonempty sum of exponentials.

So the zero row, the zero matrix and a tie of the scores are ordinary points.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Head HeadChannel Inner Layer Row Token qkEps rowEps ssmaxRowLog)
open Landscape.Neural (analyticAt_dense analyticAt_parameter analyticAt_rmsNorm)

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] {point : P}

theorem rowEps_pos : 0 < rowEps := by norm_num [rowEps]

theorem qkEps_pos : 0 < qkEps := by norm_num [qkEps]

/-- **The bounded SiLU is analytic**, for every bound `c`: `tanh = sinh / cosh` and `cosh > 0`. -/
theorem analyticAt_boundedSilu (activationBound : ℝ) {value : P → ℝ}
    (analytic : AnalyticAt ℝ value point) :
    AnalyticAt ℝ (fun other => boundedSilu activationBound (value other)) point := by
  have scaled : AnalyticAt ℝ (fun other => value other / activationBound) point :=
    analytic.div_const
  have tanh : AnalyticAt ℝ (fun other => Real.tanh (value other / activationBound)) point := by
    simp only [Real.tanh_eq_sinh_div_cosh]
    exact (Real.analyticAt_sinh.comp scaled).fun_div (Real.analyticAt_cosh.comp scaled)
      (Real.cosh_pos _).ne'
  exact (analyticAt_const.fun_mul tanh).fun_mul analytic.sigmoid'

variable {shape : Shape} {weights : P → Weights shape}

/-- The normalized rows of the table are analytic, a zero row included. -/
theorem analyticAt_tableRow
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (token : Token shape.toShape) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other => tableRow (weights other) token channel) point :=
  analyticAt_rmsNorm rowEps_pos (fun _ => analytic _) channel

/-- The queries, keys and values are analytic in the matrices and the row together. -/
theorem analyticAt_projected
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) (role : Fin 3) {row : P → Row shape.toShape ℝ}
    (row_analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) point)
    (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other => projected (weights other) block role (row other) channel) point :=
  analyticAt_dense (fun _ _ => analytic _) row_analytic channel

/-- The angle of a band is analytic in the offsets, through `exp(offset band)`. -/
theorem analyticAt_turnAngle
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (position : ℕ) (band : Capri.Band shape.toShape) :
    AnalyticAt ℝ (fun other => turnAngle (weights other) position band) point :=
  analyticAt_const.fun_mul (analytic (.offset band)).rexp'

/-- The normalized and turned queries and keys are analytic: `ε = 2⁻²³` keeps the root away from
zero, and `cos` and `sin` are entire. -/
theorem analyticAt_turnedHead
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) (role : Fin 3) (head : Head shape.toShape) (position : ℕ)
    {row : P → Row shape.toShape ℝ}
    (row_analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) point)
    (channel : HeadChannel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      turnedHead (weights other) block role head position (row other) channel) point := by
  obtain ⟨side, band⟩ := channel
  have part (channel : HeadChannel shape.toShape) := analyticAt_rmsNorm qkEps_pos
    (fun channel => analyticAt_projected analytic block role row_analytic (head, channel)) channel
  have angle := analyticAt_turnAngle analytic position band
  have cosine := Real.analyticAt_cos.comp angle
  have sine := Real.analyticAt_sin.comp angle
  by_cases first : side = 0
  · simp only [turnedHead, first, ↓reduceIte]
    exact ((part (0, band)).fun_mul cosine).fun_sub ((part (1, band)).fun_mul sine)
  · simp only [turnedHead, first, ↓reduceIte]
    exact ((part (1, band)).fun_mul cosine).fun_add ((part (0, band)).fun_mul sine)

/-- The scores are analytic in the gains, the matrices, the offsets and the visible rows. -/
theorem analyticAt_score
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) (head : Head shape.toShape) (position : ℕ)
    {visible : P → Fin (position + 1) → Row shape.toShape ℝ}
    (visible_analytic : ∀ key channel, AnalyticAt ℝ (fun other => visible other key channel) point)
    (key : Fin (position + 1)) :
    AnalyticAt ℝ (fun other => score (weights other) block head position (visible other) key)
      point :=
  ((analytic (.gain block head)).fun_mul analyticAt_const).div_const.fun_mul <|
    Finset.analyticAt_fun_sum _ fun channel _ =>
      (analyticAt_turnedHead analytic block 0 head position (visible_analytic _) channel).fun_mul
        (analyticAt_turnedHead analytic block 1 head key (visible_analytic key) channel)

/-- **The causal softmax is analytic**: its denominator is a sum of `position + 1` exponentials. -/
theorem analyticAt_attentionWeight
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) (head : Head shape.toShape) (position : ℕ)
    {visible : P → Fin (position + 1) → Row shape.toShape ℝ}
    (visible_analytic : ∀ key channel, AnalyticAt ℝ (fun other => visible other key channel) point)
    (key : Fin (position + 1)) :
    AnalyticAt ℝ (fun other =>
      attentionWeight (weights other) block head position (visible other) key) point :=
  have exponential (key : Fin (position + 1)) :=
    (analyticAt_score analytic block head position visible_analytic key).rexp'
  (exponential key).fun_div (Finset.analyticAt_fun_sum _ fun other _ => exponential other)
    (Landscape.Neural.sum_exp_pos _ key).ne'

/-- The normalized write of attention is analytic. -/
theorem analyticAt_attentionWrite
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) (position : ℕ)
    {visible : P → Fin (position + 1) → Row shape.toShape ℝ}
    (visible_analytic : ∀ key channel, AnalyticAt ℝ (fun other => visible other key channel) point)
    (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      attentionWrite (weights other) block position (visible other) channel) point :=
  analyticAt_rmsNorm rowEps_pos (analyticAt_dense (fun _ _ => analytic _) fun _ =>
    Finset.analyticAt_fun_sum _ fun key _ =>
      (analyticAt_attentionWeight analytic block _ position visible_analytic key).fun_mul
        (analyticAt_projected analytic block 2 (visible_analytic key) _)) channel

/-- The normalized write of the feed-forward network is analytic. -/
theorem analyticAt_feedForwardWrite (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) {row : P → Row shape.toShape ℝ}
    (row_analytic : ∀ channel, AnalyticAt ℝ (fun other => row other channel) point)
    (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      feedForwardWrite activationBound (weights other) block (row other) channel) point :=
  analyticAt_rmsNorm rowEps_pos (analyticAt_dense (fun _ _ => analytic _) fun unit =>
    analyticAt_boundedSilu activationBound
      (analyticAt_dense (fun _ _ => analytic _) row_analytic unit)) channel

/-! The witnesses, at every shape and every checkpoint: the variable point is the checkpoint itself,
and the rows read are rows of its table. -/

example := analyticAt_boundedSilu 6 (analyticAt_id (𝕜 := ℝ) (z := (0 : ℝ)))

section

variable (point : EuclideanSpace ℝ (Coordinate shape)) (token : Token shape.toShape)
  (block : Layer shape.toShape) (head : Head shape.toShape) (position : ℕ)

example := analyticAt_tableRow (weights := WithLp.ofLp) (analyticAt_parameter · point) token

example := analyticAt_projected (weights := WithLp.ofLp) (analyticAt_parameter · point) block 0
  (analyticAt_tableRow (analyticAt_parameter · point) token)

example := analyticAt_turnAngle (weights := WithLp.ofLp) (analyticAt_parameter · point) position

example := analyticAt_turnedHead (weights := WithLp.ofLp) (analyticAt_parameter · point) block 0
  head position (analyticAt_tableRow (analyticAt_parameter · point) token)

example := analyticAt_score (weights := WithLp.ofLp) (analyticAt_parameter · point) block head
  position fun _ => analyticAt_tableRow (analyticAt_parameter · point) token

example := analyticAt_attentionWeight (weights := WithLp.ofLp) (analyticAt_parameter · point) block
  head position fun _ => analyticAt_tableRow (analyticAt_parameter · point) token

example := analyticAt_attentionWrite (weights := WithLp.ofLp) (analyticAt_parameter · point) block
  position fun _ => analyticAt_tableRow (analyticAt_parameter · point) token

example := analyticAt_feedForwardWrite (weights := WithLp.ofLp) 6 (analyticAt_parameter · point)
  block (analyticAt_tableRow (analyticAt_parameter · point) token)

end

end Transformer.CapriMilli.V3
