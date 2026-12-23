module

public import Transformer.Capri.Block
public import Transformer.CapriCenti.V5.Activation
public import Transformer.CapriMilli.V3.Basic

/-!
# Capri-Milli v3: the parameters, and the parts shared with Capri

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `struct Layout`, and
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The number of parameters is
`V d + L (4 d² + 2 d H) + bands + L heads` (`card_coordinate`), the program's `Layout::total`.

Before its RMSNorm the write of attention is Capri's LeRoPE attention with SSMax
(`attentionWrite_eq_capri`), on the same weights in Capri's layout (`capriWeights`). At one pass
`γ` is Capri's gain (`writeScale_eq_gain`), and at `c = 6` the activation is that of Capri-Centi v5
(`boundedSilu_six`). It stays below `c` in size (`abs_boundedSilu_lt`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band Channel Head Inner Layer Row Token realOps rowEps)
open Landscape.Neural (dense rmsNorm)

/-- The parts of a checkpoint one after another. -/
def coordinateEquiv (shape : Shape) : Coordinate shape ≃
    (Token shape.toShape × Channel shape.toShape) ⊕
    (Layer shape.toShape × Fin 3 × Channel shape.toShape × Channel shape.toShape) ⊕
    (Layer shape.toShape × Channel shape.toShape × Channel shape.toShape) ⊕
    (Layer shape.toShape × Channel shape.toShape × Inner shape.toShape) ⊕
    (Layer shape.toShape × Inner shape.toShape × Channel shape.toShape) ⊕
    Band shape.toShape ⊕ (Layer shape.toShape × Head shape.toShape) where
  toFun
    | .table token channel => .inl (token, channel)
    | .projection block role input output => .inr (.inl (block, role, input, output))
    | .out block input output => .inr (.inr (.inl (block, input, output)))
    | .up block input output => .inr (.inr (.inr (.inl (block, input, output))))
    | .down block input output => .inr (.inr (.inr (.inr (.inl (block, input, output)))))
    | .offset band => .inr (.inr (.inr (.inr (.inr (.inl band)))))
    | .gain block head => .inr (.inr (.inr (.inr (.inr (.inr (block, head))))))
  invFun
    | .inl (token, channel) => .table token channel
    | .inr (.inl (block, role, input, output)) => .projection block role input output
    | .inr (.inr (.inl (block, input, output))) => .out block input output
    | .inr (.inr (.inr (.inl (block, input, output)))) => .up block input output
    | .inr (.inr (.inr (.inr (.inl (block, input, output))))) => .down block input output
    | .inr (.inr (.inr (.inr (.inr (.inl band))))) => .offset band
    | .inr (.inr (.inr (.inr (.inr (.inr (block, head)))))) => .gain block head
  left_inv coordinate := by cases coordinate <;> rfl
  right_inv place := by
    rcases place with _ | _ | _ | _ | _ | _ | _ <;> rfl

theorem card_channel (shape : Shape) : Fintype.card (Channel shape.toShape) = shape.width := by
  rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, Fintype.card_fin]
  rfl

/-- **The number of parameters**, `Layout::total`: a table of `V` rows, in each block a matrix of
`3 d²` entries, one of `d²` and two of `d H`, then an offset for each band and a gain for each head
of each block. -/
theorem card_coordinate (shape : Shape) : Fintype.card (Coordinate shape) =
    shape.vocab * shape.width +
      shape.layers * (4 * shape.width ^ 2 + 2 * shape.width * shape.projectedWidth) +
      shape.bands + shape.layers * shape.heads := by
  rw [Fintype.card_congr (coordinateEquiv shape)]
  simp only [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]
  have width : (shape.heads : ℕ) * (2 * shape.bands) = shape.width := rfl
  rw [width]
  ring

/-- The checkpoint in Capri's layout. Capri's relative biases, which LeRoPE attention never reads,
are zero. -/
def capriWeights {shape : Shape} (weights : Weights shape) : Capri.Weights shape.toShape
  | .embedding token channel => weights (.table token channel)
  | .matrix block role input output =>
    if short : role.val < 3 then weights (.projection block ⟨role, short⟩ input output)
    else weights (.out block input output)
  | .ffnUp block input output => weights (.up block input output)
  | .ffnDown block input output => weights (.down block input output)
  | .scoreScale block head => weights (.gain block head)
  | .frequency band => weights (.offset band)
  | .relativeProjection .. | .relativeScale .. | .distance .. => 0

variable {shape : Shape} (weights : Weights shape)

theorem project_eq_dense {index output : Type} [Fintype index] (row : index → ℝ)
    (matrix : index → output → ℝ) : Capri.project realOps row matrix = dense matrix row := rfl

theorem rms_eq_rmsNorm {index : Type} [Fintype index] (epsilon : ℝ) (vector : index → ℝ) :
    Capri.rms realOps epsilon vector = rmsNorm epsilon vector := by
  funext channel
  simp only [Capri.rms, Capri.dot, realOps, rmsNorm, Landscape.Neural.meanSquare, id, pow_two,
    add_comm]

/-- A turned head is Capri's, normalized and then turned by LeRoPE. -/
theorem positionedHead_eq_turnedHead (block : Layer shape.toShape) (role : Fin 3)
    (head : Head shape.toShape) (position : ℕ) (row : Row shape.toShape ℝ) :
    Capri.positionedHead realOps .leRoPE (capriWeights weights) position
      (fun channel => projected weights block role row (head, channel)) =
      turnedHead weights block role head position row := by
  funext channel
  obtain ⟨side, band⟩ := channel
  have angle : (position : ℝ) * (Capri.baseFrequency shape.toShape band *
      Real.exp (weights (.offset band))) = turnAngle weights position band := by
    rw [turnAngle, Capri.baseFrequency, mul_assoc, neg_mul]
  simp only [Capri.positionedHead, Capri.frequency, Capri.Position.bandCoordinate, capriWeights,
    turnedHead, rms_eq_rmsNorm]
  simp only [realOps, id, angle, Fin.ext_iff, Fin.val_zero]
  split_ifs <;> ring

/-- **The attention is Capri's**, with LeRoPE and SSMax's factor `ln (t + e)`, followed by the
RMSNorm of the write. -/
theorem attentionWrite_eq_capri (block : Layer shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    attentionWrite weights block position visible =
      rmsNorm rowEps (Capri.attention realOps .leRoPE (capriWeights weights) block position
        (visible (Fin.last position)) visible) := by
  have scores (head : Head shape.toShape) (key : Fin (position + 1)) :
      Capri.headScores realOps .leRoPE (capriWeights weights) block head position
        (visible (Fin.last position)) visible key =
        score weights block head position visible key := by
    unfold Capri.headScores score
    rw [ite_eq_right (by decide)]
    refine congrArg₂ (fun gain product => gain * product) rfl
      (Finset.sum_congr rfl fun channel _ => ?_)
    exact congrArg₂ (fun query other : Capri.HeadChannel shape.toShape → ℝ =>
      query channel * other channel)
      (positionedHead_eq_turnedHead weights block 0 head position (visible (Fin.last position)))
      (positionedHead_eq_turnedHead weights block 1 head key (visible key))
  unfold attentionWrite
  refine congrArg (rmsNorm rowEps) ?_
  refine congrArg (dense fun input output => weights (.out block input output)) ?_
  funext channel
  simp only [mixedValues, attentionWeight, ← scores]
  rfl

/-- At one pass `γ = 1 / √(2 L)`, the gain of Capri. -/
theorem writeScale_eq_gain (one_pass : shape.passes = 1) :
    writeScale shape = Capri.gain shape.toShape := by
  rw [writeScale, Capri.gain, one_pass, PNat.one_coe, Nat.cast_one, mul_one]

/-- At `c = 6` the activation is that of Capri-Centi v5. -/
theorem boundedSilu_six : boundedSilu 6 = CapriCenti.V5.boundedSilu := rfl

/-- `|f(x)| < c`. -/
theorem abs_boundedSilu_lt {activationBound : ℝ} (bound_pos : 0 < activationBound) (value : ℝ) :
    |boundedSilu activationBound value| < activationBound := by
  have positive := Real.sigmoid_pos value
  have below := Real.sigmoid_lt_one value
  have hyperbolic := Real.abs_tanh_lt_one (value / activationBound)
  rw [boundedSilu, abs_mul, abs_mul, abs_of_pos positive, abs_of_pos bound_pos, mul_assoc]
  refine mul_lt_of_lt_one_right bound_pos ?_
  calc |Real.tanh (value / activationBound)| * Real.sigmoid value
      ≤ |Real.tanh (value / activationBound)| := mul_le_of_le_one_right (abs_nonneg _) below.le
    _ < 1 := hyperbolic

example : writeScale ⟨⟨2, 1, 1, 4, 3, none⟩, 1⟩ = Capri.gain ⟨2, 1, 1, 4, 3, none⟩ :=
  writeScale_eq_gain rfl

example : |boundedSilu 6 1000| < 6 := abs_boundedSilu_lt (by norm_num) 1000

end Transformer.CapriMilli.V3
